//! Seismic v2 direct scheduling layer (`seismic_schedule::v2`).
//!
//! Consumes `seismic_loop_ir::v2::StmtV2` directly with zero AST reverse-engineering:
//! - [`contract`]: `ContractSpec` -> `ScheduledContractV2` + paired sibling contraction sharing
//! - [`reduce`]: `StmtV2::Reduce(CertifiedLaw)` -> `ScheduledReduceV2`
//! - [`scan`]: `StmtV2::Scan(RecurrenceLaw)` -> `ScheduledScanV2`
//! - [`protocol`]: `Publish` / `Ring*` -> acyclic `ProtocolGraphV2`

pub mod collective;
pub mod contract;
pub mod protocol;
pub mod reduce;
pub mod scan;

pub use collective::{
    schedule_collective_v2, CollectiveAlgorithm, CollectiveScheduleErrorV2, CollectiveTransport,
    LinkCurve, ScheduledCollectiveV2, TransportCurve,
};

pub use contract::{
    can_share_contract_input_transform, pair_sibling_contractions_v2, schedule_contract_v2,
    to_operand_transform_key, AbsorbedEpilogueV2, PairedContractionGroupV2, ScheduledContractV2,
    TileRegimeV2,
};
pub use protocol::{
    build_protocol_graph_v2, build_protocol_graph_v2_with_returns, verify_protocol_graph_acyclic,
    ProtocolEdgeKindV2, ProtocolEdgeV2, ProtocolGraphErrorV2, ProtocolGraphV2, ProtocolNodeIdV2,
    ProtocolNodeV2, ProtocolOpV2,
};
pub use reduce::{
    schedule_reduce_fields_v2, schedule_reduce_v2, ReduceScheduleErrorV2, ReduceScheduleKindV2,
    ScheduledReduceV2,
};
pub use scan::{
    schedule_scan_v2, ScanScheduleErrorV2, ScanScheduleKindV2, ScheduledScanV2, SerialScanReason,
    WyLawKind,
};

/// Result of direct `schedule::v2` dispatch over all first-class `StmtV2` nodes
/// in a [`seismic_loop_ir::v2::LoopProgramV2`].
#[derive(Clone, Debug, PartialEq)]
pub struct DirectScheduleV2Summary {
    pub paired_contracts: Vec<PairedContractionGroupV2>,
    pub reductions: Vec<ScheduledReduceV2>,
    pub scans: Vec<ScheduledScanV2>,
    pub collectives: Vec<ScheduledCollectiveV2>,
    pub protocol_graph: ProtocolGraphV2,
}

/// Dispatch all `StmtV2::{Contract, Reduce, Scan, Collective, Publish, Ring*}`
/// statements in `program_v2` directly through `schedule::v2::{contract, reduce,
/// scan, collective, protocol}` so none of them are unwired islands.
pub fn dispatch_program_v2_direct(
    program_v2: &seismic_loop_ir::v2::LoopProgramV2,
    backend: seismic_operand::BackendTarget,
    target: &crate::TargetContext,
    precision: &seismic_lang::precision::PrecisionContract,
    batch_rows: Option<u32>,
    link_curve: Option<&LinkCurve>,
) -> Result<DirectScheduleV2Summary, crate::ScheduleError> {
    let protocol_graph = build_protocol_graph_v2_with_returns(
        &program_v2.body,
        &program_v2.lease_params,
        &program_v2.lease_returns,
    )
    .map_err(|e| crate::ScheduleError::Protocol {
        detail: format!("v2 protocol graph invalid: {e:?}"),
    })?;
    verify_protocol_graph_acyclic(protocol_graph.nodes.len(), &protocol_graph.edges).map_err(
        |e| crate::ScheduleError::Protocol {
            detail: format!("v2 protocol graph cycle detected: {e:?}"),
        },
    )?;

    let mut contracts: Vec<seismic_loop_ir::v2::ContractSpec> = Vec::new();
    let mut reductions: Vec<ScheduledReduceV2> = Vec::new();
    let mut scans: Vec<ScheduledScanV2> = Vec::new();
    let mut collectives: Vec<ScheduledCollectiveV2> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn walk_block(
        block: &seismic_loop_ir::v2::BlockV2,
        program_v2: &seismic_loop_ir::v2::LoopProgramV2,
        target: &crate::TargetContext,
        precision: &seismic_lang::precision::PrecisionContract,
        batch_rows: Option<u32>,
        link_curve: Option<&LinkCurve>,
        contracts: &mut Vec<seismic_loop_ir::v2::ContractSpec>,
        reductions: &mut Vec<ScheduledReduceV2>,
        scans: &mut Vec<ScheduledScanV2>,
        collectives: &mut Vec<ScheduledCollectiveV2>,
    ) -> Result<(), crate::ScheduleError> {
        use seismic_loop_ir::v2::{RecurrenceLaw, StmtV2};
        for (_, stmt) in &block.stmts {
            match stmt {
                StmtV2::Contract(spec) => {
                    contracts.push(spec.clone());
                    if let Some(ep) = &spec.epilogue {
                        walk_block(
                            &ep.body,
                            program_v2,
                            target,
                            precision,
                            batch_rows,
                            link_curve,
                            contracts,
                            reductions,
                            scans,
                            collectives,
                        )?;
                    }
                }
                StmtV2::Reduce {
                    pre_prune_body,
                    element_body,
                    ..
                } => {
                    let sched = schedule_reduce_v2(
                        stmt,
                        target,
                        precision,
                        &program_v2.exact_floors,
                        &program_v2.provenance,
                        batch_rows,
                    )
                    .map_err(|e| crate::ScheduleError::PlanBuild {
                        detail: format!("v2 direct reduce scheduling failed: {e:?}"),
                    })?;
                    reductions.push(sched);
                    if let Some(pre) = pre_prune_body {
                        walk_block(
                            pre,
                            program_v2,
                            target,
                            precision,
                            batch_rows,
                            link_curve,
                            contracts,
                            reductions,
                            scans,
                            collectives,
                        )?;
                    }
                    walk_block(
                        element_body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                }
                StmtV2::Scan { law, .. } => {
                    let sched = schedule_scan_v2(
                        stmt,
                        target,
                        precision,
                        &program_v2.exact_floors,
                        &program_v2.provenance,
                    )
                    .map_err(|e| crate::ScheduleError::PlanBuild {
                        detail: format!("v2 direct scan scheduling failed: {e:?}"),
                    })?;
                    scans.push(sched);
                    if let RecurrenceLaw::OrderedStep { step_body, .. } = law {
                        walk_block(
                            step_body,
                            program_v2,
                            target,
                            precision,
                            batch_rows,
                            link_curve,
                            contracts,
                            reductions,
                            scans,
                            collectives,
                        )?;
                    }
                }
                StmtV2::Collective { ranks, .. } => {
                    let world_size = ranks.len().max(1) as u32;
                    let fallback_local;
                    let effective_curve = match link_curve {
                        Some(c) => c,
                        None if world_size <= 1 => {
                            fallback_local = LinkCurve::single_regime(
                                seismic_collectives::InterconnectKind::HostStaged,
                                0.0,
                                1e12,
                                0.0,
                            );
                            &fallback_local
                        }
                        None => {
                            return Err(crate::ScheduleError::Protocol {
                                detail: format!(
                                    "multi-rank StmtV2::Collective (world_size={world_size}) requires a measured LinkCurve"
                                ),
                            });
                        }
                    };
                    let sched = schedule_collective_v2(
                        stmt,
                        effective_curve,
                        world_size,
                        None,
                        precision,
                        &program_v2.exact_floors,
                    )
                    .map_err(|e| crate::ScheduleError::Protocol {
                        detail: format!("v2 direct collective scheduling failed: {e:?}"),
                    })?;
                    collectives.push(sched);
                }
                StmtV2::ParFor { body, .. }
                | StmtV2::SeqFor { body, .. }
                | StmtV2::ReduceByIndex { body, .. } => {
                    walk_block(
                        body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                }
                StmtV2::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    walk_block(
                        then_block,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                    walk_block(
                        else_block,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                }
                StmtV2::While {
                    cond_block, body, ..
                } => {
                    walk_block(
                        cond_block,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                    walk_block(
                        body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                }
                StmtV2::RingAwait {
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    ..
                } => {
                    walk_block(
                        &ready_arm.body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                    walk_block(
                        &timed_out_arm.body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                    walk_block(
                        &cancelled_arm.body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                }
                StmtV2::RingStream {
                    item_body,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    ..
                } => {
                    walk_block(
                        item_body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                    walk_block(
                        &ready_arm.body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                    walk_block(
                        &timed_out_arm.body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                    walk_block(
                        &cancelled_arm.body,
                        program_v2,
                        target,
                        precision,
                        batch_rows,
                        link_curve,
                        contracts,
                        reductions,
                        scans,
                        collectives,
                    )?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    walk_block(
        &program_v2.body,
        program_v2,
        target,
        precision,
        batch_rows,
        link_curve,
        &mut contracts,
        &mut reductions,
        &mut scans,
        &mut collectives,
    )?;

    let paired_contracts = pair_sibling_contractions_v2(
        &contracts,
        backend,
        target,
        precision,
        &program_v2.exact_floors,
        &program_v2.provenance,
    );

    Ok(DirectScheduleV2Summary {
        paired_contracts,
        reductions,
        scans,
        collectives,
        protocol_graph,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::registry::representation;
    use seismic_lang::types::DType;
    use seismic_lang::v2::{ExactFloorSet, LeaseState, NanPolicy, TieBreakLaw};
    use seismic_loop_ir::v2::{
        BlockV2, CertifiedLaw, ContractAxis, ContractEpilogue, ContractOperand, ContractSpec,
        InputTransform, InputTransformProfile, IterationDomain, LeaseValId, MemoryEffect,
        PruneCert, PrunePrecisionProfile, PruneRule, PublishScope, PvContractDesc, RecurrenceLaw,
        ReduceOutput, RingDrainingArm, RingId, RingReadyArm, SoftmaxHomomorphism,
        SoftmaxSummaryKind, StmtV2, TapeOutputDesc, CheckpointDesc,
    };
    use seismic_loop_ir::{
        AxisId, ControlScopeId, PureExpr, StmtId, SymExpr, TensorId, ValId, WorkDomainId,
    };
    use seismic_operand::{BackendTarget, MmaElem, MmaSpec};
    use crate::TargetContext;

    fn test_target_cuda() -> TargetContext {
        TargetContext {
            name: "test-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 96 * 1024,
            max_smem_bytes_per_sm: 128 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 256,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::BF16,
                b: MmaElem::BF16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        }
    }

    fn empty_block() -> BlockV2 {
        BlockV2 {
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
            precision_target: ObservableTarget::result(0),
        }
    }

    #[test]
    fn contract_pairs_siblings_only_on_exact_input_transform_match() {
        let target = test_target_cuda();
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

        let groups = pair_sibling_contractions_v2(
            &[gate, up, after_write],
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            &target,
            &std_prec,
            &floors,
            &prov,
        );
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].member_indices, vec![0, 1]);
        assert!(matches!(groups[0].scheduled[0].regime, TileRegimeV2::Mma { .. }));
        assert!(groups[0].scheduled[0].epilogue.is_some());
        assert_eq!(groups[1].member_indices, vec![2]);

        // Under Exact, regime drops to SerialExact and lossy i8 transform is not admitted.
        let exact_sched = schedule_contract_v2(
            &make_contract(TensorId(1), Some(shared_xform), false, false),
            BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            },
            &target,
            &PrecisionContract::Exact,
            &floors,
            &prov,
        );
        assert_eq!(exact_sched.regime, TileRegimeV2::SerialExact);
        assert!(exact_sched.lhs_transform.is_none());

        // Metal pre-M5 (Apple9) MUST NOT emit Nax; Metal M5 (Apple10) emits Nax.
        let m4_sched = schedule_contract_v2(
            &make_contract(TensorId(1), None, false, false),
            BackendTarget::Metal {
                gpu_family: 9,
                has_simdgroup_matrix: true,
                has_bf16: true,
                has_nax_int8: false,
            },
            &target,
            &std_prec,
            &floors,
            &prov,
        );
        assert!(matches!(m4_sched.regime, TileRegimeV2::Mma { .. }));

        let m5_sched = schedule_contract_v2(
            &make_contract(TensorId(1), None, false, false),
            BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_bf16: true,
                has_nax_int8: true,
            },
            &target,
            &std_prec,
            &floors,
            &prov,
        );
        assert!(matches!(m5_sched.regime, TileRegimeV2::Nax { .. }));

        // CPU MUST emit CpuSimd, never CUDA Mma/Mrw.
        let cpu_sched = schedule_contract_v2(
            &make_contract(TensorId(1), None, false, false),
            BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: true,
                has_avx512_vnni: false,
            },
            &target,
            &std_prec,
            &floors,
            &prov,
        );
        assert!(matches!(cpu_sched.regime, TileRegimeV2::CpuSimd { .. }));
    }

    #[test]
    fn reduce_selects_serial_flash_splitkv_and_tree_with_pre_prune() {
        let target = test_target_cuda();
        let std_prec = PrecisionContract::default_fidelity_margin();
        let prov = DeclaredProvenance::default();
        let iter = IterationDomain::Range {
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(1024),
            step: SymExpr::Const(1),
        };

        // OnlineSoftmaxMerge -> FlashAttentionTiled (prefill) vs SplitKvReduce (decode) vs SerialReduce (Exact)
        let softmax_stmt = StmtV2::Reduce {
            domain: WorkDomainId(0),
            iter_domain: iter.clone(),
            law: CertifiedLaw::OnlineSoftmaxMerge {
                pivot_dtype: DType::F32,
                accum_dtype: DType::F32,
                homomorphism: SoftmaxHomomorphism::Exp2,
                value_extents: vec![SymExpr::Const(128)],
                pv_value_map: Some(PvContractDesc {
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

        let multi_row = schedule_reduce_v2(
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
            ReduceScheduleKindV2::FlashAttentionTiled {
                pv_contract: Some(_),
                ..
            }
        ));

        let single_row = schedule_reduce_v2(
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
            ReduceScheduleKindV2::SplitKvReduce { split_count: 4, .. }
        ));

        // ExactFloorSet on Return forces SerialReduce even under Standard.
        let floor_return = ExactFloorSet {
            whole_entry: false,
            exact_targets: vec![ObservableTarget::result(0)],
        };
        let exact_reduce = schedule_reduce_v2(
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
            ReduceScheduleKindV2::SerialReduce {
                preserve_order: true
            }
        ));

        // ProductMonoid with pre_prune_body + GumbelPhiloxUpperBound -> SubgroupAndCtaTree
        let sample_stmt = StmtV2::Reduce {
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
                    max_noise_bits: 16.75f32.to_bits(),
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
        let tree = schedule_reduce_v2(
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
            ReduceScheduleKindV2::SubgroupAndCtaTree {
                block_threads,
                subgroup_size,
                has_pre_prune: true,
                prune: Some(_),
            } if block_threads > 0 && block_threads % subgroup_size == 0
        ));
    }

    #[test]
    fn scan_selects_serial_wy_and_ssd_preserving_tape_and_checkpoints() {
        let target = test_target_cuda();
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

        let gdn_scan = StmtV2::Scan {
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
        let wy = schedule_scan_v2(&gdn_scan, &target, &std_prec, &floors, &prov).unwrap();
        match wy.kind {
            ScanScheduleKindV2::WyChunkedScan {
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
        let mut cpu_target = target.clone();
        cpu_target.max_smem_bytes_per_cta = 0;
        let cpu_scan = schedule_scan_v2(&gdn_scan, &cpu_target, &std_prec, &floors, &prov).unwrap();
        assert!(matches!(
            cpu_scan.kind,
            ScanScheduleKindV2::SerialScan {
                reason: SerialScanReason::InsufficientSmem,
                ..
            }
        ));

        // Short static sequence (len == 1) -> SerialScan(ShortSequence)
        let mut short_scan = gdn_scan.clone();
        if let StmtV2::Scan {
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
        let short_res = schedule_scan_v2(&short_scan, &target, &std_prec, &floors, &prov).unwrap();
        assert!(matches!(
            short_res.kind,
            ScanScheduleKindV2::SerialScan {
                reason: SerialScanReason::ShortSequence,
                ..
            }
        ));

        // Exact -> SerialScan(ExactPrecision)
        let exact =
            schedule_scan_v2(&gdn_scan, &target, &PrecisionContract::Exact, &floors, &prov)
                .unwrap();
        assert!(matches!(
            exact.kind,
            ScanScheduleKindV2::SerialScan {
                reason: SerialScanReason::ExactPrecision,
                ..
            }
        ));

        // DiagonalAffine -> SsdChunkedScan
        let ssm_scan = StmtV2::Scan {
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
        let ssd = schedule_scan_v2(&ssm_scan, &target, &std_prec, &floors, &prov).unwrap();
        assert!(matches!(ssd.kind, ScanScheduleKindV2::SsdChunkedScan { .. }));
    }

    #[test]
    fn protocol_graph_pins_ring_peek_acquire_and_enforces_single_lease_drain() {
        let zero = PureExpr::Const(ReferenceScalar::U32(0));
        let ring = RingId(0);
        let l_flight = LeaseValId(1);
        let l_ready = LeaseValId(2);
        let l_to = LeaseValId(3);
        let l_cancel = LeaseValId(4);

        let block = BlockV2 {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![
                (
                    StmtId(0),
                    StmtV2::Publish {
                        scope: ControlScopeId(0),
                        tensors: vec![TensorId(0)],
                        publish_scope: PublishScope::BatchLocal,
                    },
                ),
                (
                    StmtId(1),
                    StmtV2::RingSignal {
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
                    StmtV2::RingPeek {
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
                    StmtV2::RingAwait {
                        scope: ControlScopeId(0),
                        ring,
                        lease_in: l_flight,
                        timeout_cycles: None,
                        ready_arm: RingReadyArm {
                            lease_out: l_ready,
                            ready_views: vec![TensorId(0)],
                            body: BlockV2 {
                                stmts: vec![(
                                    StmtId(4),
                                    StmtV2::RingRetire {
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
                            body: BlockV2 {
                                stmts: vec![(
                                    StmtId(5),
                                    StmtV2::RingDrain {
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
                            body: BlockV2 {
                                stmts: vec![(
                                    StmtId(6),
                                    StmtV2::RingDrain {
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

        let graph = build_protocol_graph_v2(&block, &[]).unwrap();
        assert_eq!(graph.topo_order.len(), graph.nodes.len());

        let peek = graph
            .nodes
            .iter()
            .find(|n| matches!(n.op, ProtocolOpV2::RingPeek { .. }))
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
                    ProtocolOpV2::RingDrain {
                        single_record_epoch: true,
                        ..
                    }
                )
            })
            .collect();
        assert_eq!(drains.len(), 2);

        // Draining a Ready lease must be rejected!
        let bad_drain_block = BlockV2 {
            stmts: vec![(
                StmtId(10),
                StmtV2::RingDrain {
                    scope: ControlScopeId(0),
                    ring,
                    lease_in: l_ready,
                },
            )],
            ..empty_block()
        };
        assert_eq!(
            build_protocol_graph_v2(&bad_drain_block, &[(l_ready, ring, LeaseState::Ready)]),
            Err(ProtocolGraphErrorV2::InvalidLeaseState {
                stmt_id: StmtId(10),
                lease: l_ready,
                expected: LeaseState::Draining,
                found: LeaseState::Ready,
            })
        );
    }

    #[test]
    fn collective_scheduler_derives_crossover_from_link_curve_and_honors_exact() {
        use seismic_lang::v2::{CollectiveOp, MemoryScope, RankId, ReduceOp};

        // Low-latency P2P (2 us, 20 GB/s) vs bulk Ring DMA (18 us, 200 GB/s).
        // Analytical crossover is derived from the curves, NEVER hardcoded to 128 KiB.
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
        let crossover = LinkCurve::transport_crossover_bytes(&p2p, &ring_dma)
            .expect("distinct latency/bw curves must intersect");
        assert!(crossover > 0);

        let curve = LinkCurve::from_transports(vec![p2p, ring_dma], 8);

        let make_coll = |elems: i64, exact_floor: bool| StmtV2::Collective {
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

        // Small payload (4 KiB): DirectP2p wins on latency
        let small = schedule_collective_v2(&make_coll(1024, false), &curve, 4, None, &std_prec, &floors)
            .expect("small collective schedules");
        assert_eq!(small.transport, CollectiveTransport::DirectP2p);
        assert_eq!(small.algorithm, CollectiveAlgorithm::DirectAllToAll);

        // Large payload (16 MiB): RingDma wins on bandwidth
        let large = schedule_collective_v2(
            &make_coll(4 * 1024 * 1024, false),
            &curve,
            4,
            None,
            &std_prec,
            &floors,
        )
        .expect("large collective schedules");
        assert_eq!(large.transport, CollectiveTransport::RingDma);
        assert!(matches!(
            large.algorithm,
            CollectiveAlgorithm::RecursiveHalvingDoubling | CollectiveAlgorithm::Ring
        ));

        // Exact floor on small payload MUST reject non-deterministic DirectP2p and pin deterministic transport!
        let exact_small =
            schedule_collective_v2(&make_coll(1024, true), &curve, 4, None, &std_prec, &floors)
                .expect("exact collective schedules deterministically");
        assert_eq!(exact_small.transport, CollectiveTransport::RingDma);
        assert!(exact_small.deterministic_order);

        // Protocol graph connects Publish -> Collective -> downstream ordering
        let block = BlockV2 {
            stmts: vec![
                (
                    StmtId(0),
                    StmtV2::Publish {
                        scope: ControlScopeId(0),
                        tensors: vec![TensorId(0)],
                        publish_scope: PublishScope::BatchLocal,
                    },
                ),
                (StmtId(1), make_coll(1024, false)),
            ],
            ..empty_block()
        };
        let pg = build_protocol_graph_v2(&block, &[]).expect("protocol graph with collective");
        assert_eq!(pg.nodes.len(), 2);
        assert!(pg
            .edges
            .iter()
            .any(|e| e.kind == ProtocolEdgeKindV2::PublishToConsumer(TensorId(0))));
    }

    #[test]
    fn non_ring_system_atomic_on_non_poll_target_fails_closed() {
        use seismic_lang::intrinsics::AtomicOp;
        use seismic_loop_ir::{
            Block, MemoryOrdering, PureExpr, Stmt, StmtId, StorageAccess, StorageId, SyncScope,
            TensorDecl, TensorRole, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };
        use seismic_operand::TargetCapabilities;

        let mut target = test_target_cuda();
        target.name = "test-vulkan-no-poll".into();
        target.supports_in_dispatch_host_poll = false;

        let u64_repr = representation("u64").unwrap();
        let non_ring_tensor = TensorId(42);
        let prog = seismic_loop_ir::LoopProgram {
            source_hash: 0xdead_beef,
            params: vec![seismic_loop_ir::RegionParam::Tensor(non_ring_tensor)],
            tensors: vec![TensorDecl {
                id: non_ring_tensor,
                view: seismic_loop_ir::PhysicalView {
                    storage: StorageId(0),
                    repr: u64_repr,
                    decoded_dtype: DType::U64,
                    extents: vec![SymExpr::Const(1)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    access: StorageAccess::DeviceReadWrite,
                    slab: None,
                },
                role: TensorRole::InOut,
            }],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(1),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(0),
                        dst_val: ValId(1),
                        op: AtomicOp::StoreReleaseU64,
                        tensor: non_ring_tensor,
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                        args: vec![PureExpr::Const(ReferenceScalar::U64(1))],
                        ordering: MemoryOrdering::Release,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: seismic_loop_ir::RegionValue::Scalar(
                PureExpr::Const(ReferenceScalar::I32(0)),
                DType::I32,
            ),
            use_edges: vec![],
            admit: seismic_loop_ir::AdmitContract::Standard,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: true,
                status: WorkDomainStatus::Unassigned,
            }],
        };

        let caps = TargetCapabilities {
            backend: BackendTarget::Vulkan {
                has_coop_mat: false,
                has_bf16: false,
                has_int_dot: true,
                has_int8_coop_mat: false,
                subgroup_size: 32,
            },
            batch_m: 1,
        };
        let err = crate::schedule_program_with_options(
            &prog,
            &target,
            caps,
            &crate::ScheduleProgramOptions::for_tests(),
        )
        .expect_err("non-ring SyncScope::System atomic on non-poll target must fail closed");
        assert!(
            matches!(err, crate::ScheduleError::Protocol { .. }),
            "expected Protocol error, got {err:?}"
        );
    }
}
