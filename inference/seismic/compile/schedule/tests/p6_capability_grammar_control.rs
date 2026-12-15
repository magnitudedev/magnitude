//! Claim `P6`: Production-wired closed capability grammar & real provider deletion
//! negative controls.
//!
//! Every [`ProviderCatalog`] and [`FamilyWitness::Reachable`] witness in this
//! suite is backed exclusively by the real authoritative [`ProductionProviderId`]
//! registry in `seismic_schedule::planning::providers` — zero synthetic per-family
//! provider IDs and zero `Devices::discover`.
//!
//! Covers:
//! 1. Real production registry coverage & honest open-gap detection across CUDA
//!    (Ampere SM86, Hopper SM90, Blackwell SM100, Consumer Blackwell SM120),
//!    Metal (Apple9 M4, Apple10 M5 NAX), Vulkan (cooperative matrix + subgroup
//!    modes + OpSDot), and CPU (x86_64 AVX-512/AMX, AArch64 NEON/SME2).
//! 2. Real production provider deletion negative controls:
//!    - Deleting [`ProductionProviderId::ContractTensorCoreMma`] strips real MMA
//!      candidates from `propose_contract_frontier_for_device_spec`, makes
//!      calibrated production search strictly slower, emits `FrontierCut::Provider`,
//!      causes `certify_active_production_menu` / `certify_completeness` to
//!      refuse certification with `CudaWarpMma` / `CudaCpAsync` residuals, and
//!      exposes the exact dual inequality violation when omitted from the dual.
//!    - Deleting [`ProductionProviderId::ScanMatrixChunkedWy`] strips real
//!      `MatrixChunkedWy` candidates from `propose_scan_frontier_for_stmt_with_fission`,
//!      forces production search onto strictly slower `TokenByToken`, emits
//!      `FrontierCut::Provider`, and refuses certification with `ScanMatrixChunkedWy`.
//!    - Deleting [`ProductionProviderId::ContractSplitK`] strips real Split-K
//!      multi-launch candidates from `propose_contract_frontier_for_device_spec`,
//!      emits `FrontierCut::Provider`, and refuses certification with
//!      `SplitKDecomposition`.
//!    - Deleting [`ProductionProviderId::ContractCpuMatrix`] strips real x86_64
//!      AMX candidates from `propose_contract_frontier_for_device_spec`, emits
//!      `FrontierCut::Provider`, and refuses certification with `CpuAmx`.
//! 3. Systematic single-provider deletion controls across representative targets
//!    (stale witness invalidation, rebuilt residual refusal, omitted witness refusal).
//! 4. Production Rust port of `provider_closure.py::cover()` (ordered DP vs
//!    exhaustive subset oracle + exact rational dual violation on omitted
//!    4-result atom).
//! 5. Valid mixed witnesses (`Reachable` + `PreservingTranslation` +
//!    `DualLowerBoundExcluded`) and structural rejection of malformed witnesses.
//! 6. Paired-Q8 binary-row exactness vs unrestricted-float counterexample.

use std::collections::{BTreeMap, BTreeSet};

use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::program::ExactFloorSet;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::{
    ContractAxis, ContractOperand, ContractSpec, IterationDomain, RecurrenceLaw, Statement,
    TapeOutputDesc,
};
use seismic_loop_ir::{
    AxisId, PureExpr, RegionParam, RegionValue, SymExpr, TensorId, ValId, WorkDomainId,
};
use seismic_operand::format::OperandFormat;
use seismic_operand::recipe::{
    ExecutionModeEdge, ExecutionModeKind, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleFormat, MatrixScaleSupport, PackedDotSignMode,
    PackedDotSpec, StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::views::NarrowingRangeProof;
use seismic_operand::{
    CpuArchKind, DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor,
    HardExecutionLimits, HostNode, MemoryBackingKind, MemoryLevelRole, MemoryLevelSpec,
    OnChipHierarchySpec, PhysicalIdentity, PhysicalService, ReportedResidency, ResidencyLimits,
};
use seismic_schedule::planner::evaluate_physical_candidates;
use seismic_schedule::{DispatchGrid, ResolvedLaunchPayload, TileAsyncLoadKind};
use seismic_schedule::planning::capability_grammar::{
    build_witness_table_from_catalog, certify_completeness, certify_menu_completeness,
    enumerate_legal_grammar_families, CapabilityGrammarFamily,
    DualLowerBoundWitness, DualWitnessError, ExactRational, FamilyWitness, OperationServiceRow,
    ProviderCatalog, TranslationOverheadBound, WitnessValidationError,
};
use seismic_schedule::planning::plan_graph::ScheduledOpKind;
use seismic_schedule::planning::providers::contract_map::{
    propose_contract_frontier_for_device_spec, ContractProviderRequest,
};
use seismic_schedule::planning::providers::scan_wy::propose_scan_frontier_for_stmt_with_fission;
use seismic_schedule::planning::providers::{
    active_production_provider_mask, certify_active_production_menu, certify_frontier_with_mask,
    scope_spawn_with_active_provider_mask, spawn_with_active_provider_mask, with_disabled_provider,
    ContractMapPayload, FeasibleFrontier, FrontierAlternative, FrontierCut,
    FrontierOptimalityScope, ProductionProviderId, ProductionProviderMask, ProviderPlanContext,
    ScanWyPayload, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{LayoutProvenanceFact, ValEquiv};
use seismic_schedule::planning::scan::{ScanScheduleKind, ScheduledScan, WyLawKind};

// ============================================================================
// Representative Target DeviceSpec & Calibrated DevicePhysics Builders
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn make_device_spec(
    id_byte: u8,
    subgroup: SubgroupContract,
    subgroup_ops: SubgroupOps,
    matrix_atoms: Vec<MatrixAtomSpec>,
    packed_dots: Vec<PackedDotSpec>,
    execution_mode_edges: Vec<ExecutionModeEdge>,
    storage_buffer_8bit: bool,
    max_threads_per_cta: u32,
    max_smem_bytes_per_cta: u32,
    num_execution_domains: u32,
    dialect_floor: DialectVersionFloor,
) -> DeviceSpec {
    let min_buffer_alignment_bytes = match dialect_floor {
        DialectVersionFloor::MetalMsl { .. } => 16_384,
        DialectVersionFloor::CudaPtx { .. } | DialectVersionFloor::VulkanSpirv { .. } => 256,
        DialectVersionFloor::CpuIsa { .. } => 64,
    };
    let residency = match dialect_floor {
        DialectVersionFloor::CpuIsa { .. } => ResidencyLimits::Cpu,
        _ => {
            let min_warp_width = subgroup.min_width().unwrap_or(1);
            let min_warps_for_one_cta = max_threads_per_cta.max(1).div_ceil(min_warp_width);
            ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48u32.max(min_warps_for_one_cta),
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            })
        }
    };
    let mut memory_levels = Vec::new();
    if max_smem_bytes_per_cta > 0 {
        memory_levels.push(MemoryLevelSpec {
            role: MemoryLevelRole::Workgroup,
            level_name: "workgroup".to_string(),
            backing: MemoryBackingKind::Dedicated,
            capacity_bytes: Some(u64::from(max_smem_bytes_per_cta)),
            shared_pool_id: None,
        });
    } else {
        memory_levels.push(MemoryLevelSpec {
            role: MemoryLevelRole::L1,
            level_name: "l1".to_string(),
            backing: MemoryBackingKind::CacheBacked,
            capacity_bytes: Some(128 * 1024),
            shared_pool_id: None,
        });
    }
    memory_levels.push(MemoryLevelSpec {
        role: MemoryLevelRole::L2,
        level_name: "l2".to_string(),
        backing: MemoryBackingKind::CacheBacked,
        capacity_bytes: Some(6 * 1024 * 1024),
        shared_pool_id: None,
    });
    memory_levels.push(MemoryLevelSpec {
        role: MemoryLevelRole::Dram,
        level_name: "dram".to_string(),
        backing: MemoryBackingKind::Dedicated,
        capacity_bytes: None,
        shared_pool_id: None,
    });
    let hierarchy = OnChipHierarchySpec {
        memory_levels,
        shared_pools: Vec::new(),
        host_numa_node: HostNode::Node(0),
        execution_domain_ids: (0..num_execution_domains.max(1)).collect(),
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([id_byte; 16]),
        DeviceCapabilities {
            subgroup,
            subgroup_ops,
            matrix_atoms,
            packed_dots,
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges,
        },
        HardExecutionLimits {
            max_threads_per_cta: max_threads_per_cta.max(1),
            max_subgroups_per_cta: None,
            max_local_size: [
                max_threads_per_cta.max(1),
                max_threads_per_cta.max(1),
                max_threads_per_cta.min(64).max(1),
            ],
            residency,
            max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: max_smem_bytes_per_cta,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes,
            supports_in_dispatch_host_poll: true,
        },
        dialect_floor,
        hierarchy,
    )
    .expect("test DeviceSpec must validate")
}

fn direct_s8_dot_spec() -> PackedDotSpec {
    PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![
            PackedDotSignMode::SignedSigned,
            PackedDotSignMode::MixedSignedness,
        ],
    }
}

/// CUDA Ampere SM86 (dense BF16/F16): every legal grammar family on this device
/// is genuinely covered by a real production provider in `providers/mod.rs`.
fn cuda_ampere_sm86_dense() -> DeviceSpec {
    make_device_spec(
        0x86,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        vec![
            MatrixAtomSpec::new_dense(
                16,
                8,
                16,
                MatrixElem::BF16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ),
            MatrixAtomSpec::new_dense(
                16,
                8,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ),
        ],
        vec![direct_s8_dot_spec()],
        vec![],
        false,
        1024,
        96 * 1024,
        84,
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
    )
}

fn calibrated_sm86_physics(spec: &DeviceSpec) -> DevicePhysics {
    DevicePhysics::test_fixture(spec, |service| {
        Ok(match service {
            PhysicalService::DramRead => 900.0,
            PhysicalService::L2Read => 3_600.0,
            PhysicalService::LoadStore | PhysicalService::WorkgroupMemory => 14_000.0,
            PhysicalService::WorkgroupBarrier => 25.0,
            PhysicalService::SubgroupBarrier => 10.0,
            PhysicalService::Launch => 3_500.0,
            PhysicalService::VectorF32 => 20_000.0,
            PhysicalService::Matrix(_) => 150_000.0,
            PhysicalService::GpuGroup => 10.0,
            PhysicalService::GpuFmaStep => 0.5,
            PhysicalService::GpuFmaWave => 312.5,
            _ => 1_000.0,
        })
    })
    .expect("valid calibrated SM86 DevicePhysics")
}

fn cuda_hopper_sm90(storage_buffer_8bit: bool) -> DeviceSpec {
    make_device_spec(
        0x90,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        vec![
            MatrixAtomSpec::new_dense(
                16,
                8,
                16,
                MatrixElem::BF16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ),
            MatrixAtomSpec::new_dense(
                64,
                64,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Warpgroup { warps: 4 },
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ),
        ],
        vec![direct_s8_dot_spec()],
        vec![],
        storage_buffer_8bit,
        1024,
        227 * 1024,
        132,
        DialectVersionFloor::CudaPtx {
            sm_arch: 90,
            ptx_major: 8,
            ptx_minor: 0,
        },
    )
}

fn cuda_blackwell_sm100() -> DeviceSpec {
    let mut nvfp4_atom = MatrixAtomSpec::new_dense(
        16,
        8,
        64,
        MatrixElem::NvFp4,
        MatrixElem::NvFp4,
        MatrixElem::F32,
        MatrixAtomScope::Subgroup,
        Some(32),
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    nvfp4_atom.scale_support = MatrixScaleSupport::BlockScaled {
        group_elems: 16,
        scale_vec_factor: 4,
        scale_format: MatrixScaleFormat::Ue4m3,
    };

    let mut mxfp8_atom = MatrixAtomSpec::new_dense(
        16,
        8,
        32,
        MatrixElem::MxFp8,
        MatrixElem::MxFp8,
        MatrixElem::F32,
        MatrixAtomScope::Subgroup,
        Some(32),
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    mxfp8_atom.scale_support = MatrixScaleSupport::BlockScaled {
        group_elems: 32,
        scale_vec_factor: 1,
        scale_format: MatrixScaleFormat::Ue8m0,
    };

    let tcgen05_atom = MatrixAtomSpec::new_dense(
        128,
        128,
        16,
        MatrixElem::BF16,
        MatrixElem::BF16,
        MatrixElem::F32,
        MatrixAtomScope::CtaGroup { ctas: 2 },
        Some(32),
        MatrixLayoutTransparency::OpaqueCooperative,
    );

    make_device_spec(
        0xA0,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        vec![
            MatrixAtomSpec::new_dense(
                16,
                8,
                16,
                MatrixElem::BF16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ),
            MatrixAtomSpec::new_dense(
                64,
                64,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Warpgroup { warps: 4 },
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ),
            tcgen05_atom,
            nvfp4_atom,
            mxfp8_atom,
        ],
        vec![direct_s8_dot_spec()],
        vec![],
        true,
        1024,
        227 * 1024,
        148,
        DialectVersionFloor::CudaPtx {
            sm_arch: 100,
            ptx_major: 8,
            ptx_minor: 6,
        },
    )
}

fn cuda_consumer_blackwell_sm120() -> DeviceSpec {
    let mut nvfp4_atom = MatrixAtomSpec::new_dense(
        16,
        8,
        64,
        MatrixElem::NvFp4,
        MatrixElem::NvFp4,
        MatrixElem::F32,
        MatrixAtomScope::Subgroup,
        Some(32),
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    nvfp4_atom.scale_support = MatrixScaleSupport::BlockScaled {
        group_elems: 16,
        scale_vec_factor: 4,
        scale_format: MatrixScaleFormat::Ue4m3,
    };

    make_device_spec(
        0xC0,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        vec![
            MatrixAtomSpec::new_dense(
                16,
                8,
                16,
                MatrixElem::BF16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ),
            nvfp4_atom,
        ],
        vec![direct_s8_dot_spec()],
        vec![],
        true,
        1024,
        99 * 1024,
        170,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
    )
}

fn metal_apple9_m4_dense() -> DeviceSpec {
    make_device_spec(
        0x49,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        vec![MatrixAtomSpec::new_dense(
            8,
            8,
            8,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        )],
        vec![],
        vec![],
        false,
        1024,
        32 * 1024,
        20,
        DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 3,
            msl_minor: 2,
        },
    )
}

fn metal_apple10_m5_nax_dense() -> DeviceSpec {
    make_device_spec(
        0x50,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        vec![
            MatrixAtomSpec::new_dense(
                8,
                8,
                8,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            ),
            MatrixAtomSpec::new_dense(
                32,
                32,
                32,
                MatrixElem::BF16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::OpaqueCooperative,
            ),
        ],
        vec![],
        vec![],
        false,
        1024,
        32 * 1024,
        20,
        DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        },
    )
}

fn vulkan_coop_mat_dense() -> DeviceSpec {
    make_device_spec(
        0x70,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        vec![MatrixAtomSpec::new_dense(
            16,
            16,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::OpaqueCooperative,
        )],
        vec![direct_s8_dot_spec()],
        vec![],
        false,
        1024,
        64 * 1024,
        64,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
    )
}

fn cpu_x86_avx512_amx(storage_buffer_8bit: bool) -> DeviceSpec {
    let mut amx_bf16 = MatrixAtomSpec::new_dense(
        16,
        16,
        32,
        MatrixElem::BF16,
        MatrixElem::BF16,
        MatrixElem::F32,
        MatrixAtomScope::Thread,
        None,
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    amx_bf16.mode_edge_index = Some(0);

    let mut amx_s8 = MatrixAtomSpec::new_dense(
        16,
        16,
        64,
        MatrixElem::S8,
        MatrixElem::S8,
        MatrixElem::S32,
        MatrixAtomScope::Thread,
        None,
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    amx_s8.mode_edge_index = Some(0);

    make_device_spec(
        0xE1,
        SubgroupContract::NoSubgroup,
        SubgroupOps::NONE,
        vec![amx_bf16, amx_s8],
        vec![direct_s8_dot_spec()],
        vec![ExecutionModeEdge {
            kind: ExecutionModeKind::TileConfig,
            enter_cost_ns: 40,
            exit_cost_ns: 20,
            clobbers_vector_regs: false,
            cluster_shared_unit: false,
        }],
        storage_buffer_8bit,
        64,
        0,
        16,
        DialectVersionFloor::CpuIsa {
            arch: CpuArchKind::X86_64,
            simd_lanes: 16,
        },
    )
}

fn cpu_aarch64_neon_sme2() -> DeviceSpec {
    let mut sme_f32 = MatrixAtomSpec::new_dense(
        16,
        16,
        4,
        MatrixElem::F32,
        MatrixElem::F32,
        MatrixElem::F32,
        MatrixAtomScope::Thread,
        None,
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    sme_f32.mode_edge_index = Some(0);

    make_device_spec(
        0xE2,
        SubgroupContract::NoSubgroup,
        SubgroupOps::NONE,
        vec![sme_f32],
        vec![direct_s8_dot_spec()],
        vec![ExecutionModeEdge {
            kind: ExecutionModeKind::StreamingMatrix,
            enter_cost_ns: 25,
            exit_cost_ns: 25,
            clobbers_vector_regs: true,
            cluster_shared_unit: true,
        }],
        true,
        64,
        0,
        16,
        DialectVersionFloor::CpuIsa {
            arch: CpuArchKind::Aarch64,
            simd_lanes: 4,
        },
    )
}

fn best_frontier_entry<'a>(
    frontier: &'a FeasibleFrontier,
    physics: &DevicePhysics,
) -> (&'a FrontierAlternative, f64) {
    let entries: Vec<&FrontierAlternative> = frontier.entries().collect();
    assert!(!entries.is_empty(), "frontier must contain at least one candidate");
    let mut best: Option<(&'a FrontierAlternative, f64)> = None;
    for entry in entries {
        let launch_payload = entry.alternative.launch_payloads().remove(0);
        let mut resolved = ResolvedLaunchPayload::from_owned(
            entry.alternative.clone(),
            launch_payload,
            entry.local_layout.clone(),
            entry.derived_fences.clone(),
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        );
        if let TypedOpExecutionPayload::ContractMap(
            ContractMapPayload::ContractTensorCoreMma { realization, .. },
        ) = &entry.alternative.payload
        {
            resolved = resolved.with_tile_pipeline(realization.tile_pipeline.clone());
        }
        resolved.resolve_matrix_service(physics.spec());
        let selected = evaluate_physical_candidates(
            std::slice::from_ref(&resolved.launch_payload.physical_spec),
            physics,
        )
        .expect("calibrated DevicePhysics must price every surviving production candidate");
        let cost_us = selected.cost.predicted_critical_path_us;
        assert!(
            cost_us.is_finite() && cost_us > 0.0,
            "predicted cost must be finite and positive, got {cost_us}"
        );
        if best.is_none_or(|(_, prev_us)| cost_us < prev_us) {
            best = Some((entry, cost_us));
        }
    }
    best.expect("non-empty frontier must have a best candidate")
}

fn make_dense_contract(m: i64, n: i64, k: i64, repr_name: &str) -> (ContractSpec, ValEquiv) {
    let repr = OperandFormat::from_registry_name(repr_name)
        .expect("valid dense operand format")
        .repr();
    let mut val_equiv = ValEquiv::default();
    for tid in [TensorId(0), TensorId(1)] {
        val_equiv.record_layout_fact(
            tid,
            LayoutProvenanceFact {
                contiguous: true,
                origin_align_bytes: 16,
                pitch_align_bytes: 16,
            },
        );
    }
    let spec = ContractSpec {
        domain: WorkDomainId(0),
        batch_axes: vec![],
        m_axes: vec![ContractAxis {
            axis: AxisId(0),
            extent: SymExpr::Const(m),
        }],
        n_axes: vec![ContractAxis {
            axis: AxisId(1),
            extent: SymExpr::Const(n),
        }],
        k_axes: vec![ContractAxis {
            axis: AxisId(2),
            extent: SymExpr::Const(k),
        }],
        lhs: ContractOperand {
            tensor: TensorId(0),
            use_repr: repr,
            access_map: vec![],
            aux_planes: vec![],
            input_transform: None,
            exact_floor: false,
        },
        rhs: ContractOperand {
            tensor: TensorId(1),
            use_repr: repr,
            access_map: vec![],
            aux_planes: vec![],
            input_transform: None,
            exact_floor: false,
        },
        accum_dtype: DType::F32,
        outputs: vec![(ValId(0), DType::F32)],
        epilogue: None,
        precision_target: Some(ObservableTarget::result(0)),
        exact_floor: false,
    };
    (spec, val_equiv)
}

// ============================================================================
// 1. Real Production Registry Coverage & Honest Open-Gap Reporting
// ============================================================================

#[test]
fn real_production_registry_certifies_complete_targets_and_exposes_real_open_gaps() {
    use CapabilityGrammarFamily::*;

    // Verify exact target-specific legal family membership across all architectures.
    let hopper = enumerate_legal_grammar_families(&cuda_hopper_sm90(true));
    assert!(hopper.contains(&CudaWarpMma));
    assert!(hopper.contains(&CudaHopperWgmma));
    assert!(hopper.contains(&CudaCpAsync));
    assert!(hopper.contains(&CudaTmaBulk2D));
    assert!(hopper.contains(&ScanMatrixChunkedWy));
    assert!(hopper.contains(&AttentionFa2Prefill));
    assert!(hopper.contains(&AttentionDecodeSplitKv));
    assert!(!hopper.contains(&CudaBlackwellTcgen05));
    assert!(!hopper.contains(&MetalNax));
    assert!(!hopper.contains(&CpuAmx));

    let sm100 = enumerate_legal_grammar_families(&cuda_blackwell_sm100());
    assert!(sm100.contains(&CudaBlackwellTcgen05));
    assert!(sm100.contains(&NativeNvFp4));
    assert!(sm100.contains(&NativeMxFp8));
    assert!(sm100.contains(&CudaHopperWgmma));
    assert!(sm100.contains(&CudaTmaBulk2D));

    // Consumer Blackwell SM120 must NOT inherit SM100 tcgen05 (`provider-closure.md`).
    let sm120 = enumerate_legal_grammar_families(&cuda_consumer_blackwell_sm120());
    assert!(sm120.contains(&CudaWarpMma));
    assert!(sm120.contains(&NativeNvFp4));
    assert!(!sm120.contains(&CudaBlackwellTcgen05));

    let m4 = enumerate_legal_grammar_families(&metal_apple9_m4_dense());
    assert!(m4.contains(&MetalSimdgroupMatrix));
    assert!(!m4.contains(&MetalNax));

    let m5 = enumerate_legal_grammar_families(&metal_apple10_m5_nax_dense());
    assert!(m5.contains(&MetalSimdgroupMatrix));
    assert!(m5.contains(&MetalNax));

    let vk = enumerate_legal_grammar_families(&vulkan_coop_mat_dense());
    assert!(vk.contains(&VulkanCooperativeMatrix));
    assert!(vk.contains(&VulkanSubgroupModes));
    assert!(vk.contains(&PackedQ8IntDot));
    assert!(!vk.contains(&CudaWarpMma));

    let x86 = enumerate_legal_grammar_families(&cpu_x86_avx512_amx(false));
    assert!(x86.contains(&CpuSimd));
    assert!(x86.contains(&CpuAmx));
    assert!(x86.contains(&PackedQ8IntDot));
    assert!(!x86.contains(&CpuSme));
    assert!(!x86.contains(&MultiRowWarpDecode));
    assert!(!x86.contains(&SharedTileStaging));
    assert!(!x86.contains(&ScanMatrixChunkedWy));

    let arm = enumerate_legal_grammar_families(&cpu_aarch64_neon_sme2());
    assert!(arm.contains(&CpuSimd));
    assert!(arm.contains(&CpuSme));
    assert!(!arm.contains(&CpuAmx));
    assert!(!arm.contains(&MultiRowWarpDecode));

    // A. Non-CUDA targets where every legal family IS covered by the real static
    //    production registry certify `CertifiedComplete` directly.
    let statically_complete_targets = [
        ("metal_apple9_m4_dense", metal_apple9_m4_dense()),
        ("metal_apple10_m5_nax_dense", metal_apple10_m5_nax_dense()),
        ("vulkan_coop_mat_dense", vulkan_coop_mat_dense()),
    ];
    for (name, device) in statically_complete_targets {
        let cert = certify_active_production_menu(&device);
        let complete = cert.complete_certificate().unwrap_or_else(|| {
            panic!("{name}: expected real production registry to certify complete, got {cert:?}")
        });
        assert_eq!(complete.legal_families.len(), complete.reachable_count);
        assert_eq!(complete.translated_count, 0);
        assert_eq!(complete.dual_excluded_count, 0);
    }

    // B. CUDA SM86 dense MUST NOT infer `CudaCpAsync` from `DeviceSpec` legality
    //    alone — before observing an emitted `TileAsyncLoadKind::CpAsync16`
    //    pipeline witness from a real provider frontier, `CudaCpAsync` stays open!
    let sm86_dev = cuda_ampere_sm86_dense();
    let sm86_static_report = certify_active_production_menu(&sm86_dev)
        .incomplete_report()
        .expect("SM86 static registry must NOT infer CudaCpAsync without an emitted CpAsync16 witness")
        .clone();
    let sm86_static_open: BTreeSet<_> = sm86_static_report.residuals.iter().map(|(f, _)| *f).collect();
    assert_eq!(
        sm86_static_open,
        BTreeSet::from([CudaCpAsync]),
        "SM86 static open residual must be strictly CudaCpAsync awaiting emitted CpAsync16 witness"
    );

    // C. Targets with genuine unimplemented hardware capabilities MUST NOT falsely
    //    self-certify — the real production registry honestly keeps every missing
    //    hardware family open as an explicit `FrontierResidual` matching `provider-closure.md`!
    let sm100_dev = cuda_blackwell_sm100();
    let sm100_report = certify_active_production_menu(&sm100_dev)
        .incomplete_report()
        .expect("Blackwell SM100 has unimplemented tcgen05/TMA/WGMMA/PairedQ8 and must NOT falsely certify")
        .clone();
    let sm100_open: BTreeSet<_> = sm100_report.residuals.iter().map(|(f, _)| *f).collect();
    assert_eq!(
        sm100_open,
        BTreeSet::from([
            CudaBlackwellTcgen05,
            CudaHopperWgmma,
            CudaCpAsync,
            CudaTmaBulk2D,
            PairedQ8Decoder,
        ]),
        "SM100 open residuals must match actual production gaps + unobserved CudaCpAsync"
    );

    let hopper_dev = cuda_hopper_sm90(true);
    let hopper_report = certify_active_production_menu(&hopper_dev)
        .incomplete_report()
        .expect("Hopper SM90 has unimplemented TMA/PairedQ8 and unobserved CudaCpAsync")
        .clone();
    let hopper_open: BTreeSet<_> = hopper_report.residuals.iter().map(|(f, _)| *f).collect();
    assert_eq!(
        hopper_open,
        BTreeSet::from([CudaCpAsync, CudaTmaBulk2D, PairedQ8Decoder]),
        "Hopper SM90 open residuals must match actual production gaps + unobserved CudaCpAsync"
    );

    let arm_dev = cpu_aarch64_neon_sme2();
    let arm_report = certify_active_production_menu(&arm_dev)
        .incomplete_report()
        .expect("AArch64 SME2 has unimplemented CpuSme/SplitK/PairedQ8 and must NOT falsely certify")
        .clone();
    let arm_open: BTreeSet<_> = arm_report.residuals.iter().map(|(f, _)| *f).collect();
    assert_eq!(
        arm_open,
        BTreeSet::from([CpuSme, SplitKDecomposition, PairedQ8Decoder]),
        "AArch64 SME2 open residuals must match actual production gaps"
    );
}

// ============================================================================
// 2. Real Production Provider Deletion Negative Controls
// ============================================================================

/// Real Negative Control A: Deleting `ProductionProviderId::ContractTensorCoreMma`
/// from the live production registry:
/// - With full catalog: certifies complete, `propose_contract_frontier_for_device_spec`
///   proposes real `ContractTensorCoreMma` candidates with zero cuts, and calibrated
///   search selects the floor-attaining Tensor Core MMA kernel.
/// - With `ContractTensorCoreMma` deleted: real `propose_contract_frontier_for_device_spec`
///   strips ALL MMA candidates, emits `FrontierCut::Provider`, forces production search
///   onto strictly slower non-MMA fallback, refuses `certify_active_production_menu` with
///   exact `CudaWarpMma` + `CudaCpAsync` residuals, invalidates stale witnesses with
///   `UnknownOrRemovedProvider`, and fails dual verification when the omitted MMA
///   operation is checked against the reduced menu's dual certificate!
#[test]
fn real_production_deletion_of_tensor_core_mma_makes_search_incomplete_and_slower() {
    let device = cuda_ampere_sm86_dense();
    let physics = calibrated_sm86_physics(&device);
    let (contract, val_equiv) = make_dense_contract(256, 1024, 128, "bf16");
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let req = ContractProviderRequest {
        guards: &[],
        contract_axes: &Default::default(),
        admit_quantized_act_i8: false,
        origin: "p6_real_mma_control",
        spec: &contract,
        precision: &precision,
        exact_floors: &exact_floors,
        provenance: &provenance,
        range_proof: NarrowingRangeProof::default(),
        lhs_storage: None,
        rhs_storage: None,
        output: None,
    };

    // 1. Before observing an emitted `CpAsync16` candidate, SM86 static menu
    //    keeps `CudaCpAsync` honestly open (no legality-only inference!).
    let static_cert = certify_active_production_menu(&device);
    let static_report = static_cert
        .incomplete_report()
        .expect("SM86 static menu must keep CudaCpAsync open without an emitted CpAsync16 witness");
    assert_eq!(
        static_report.residuals.iter().map(|(f, _)| *f).collect::<Vec<_>>(),
        vec![CapabilityGrammarFamily::CudaCpAsync]
    );

    // 2. Full live production registry: real contraction proposal emits BOTH
    //    Tensor Core MMA AND an actual `TileAsyncLoadKind::CpAsync16` pipeline,
    //    promoting `CertifiedFrontier` to `FrontierOptimalityScope::FullPhysicalFloor`!
    let full_result = propose_contract_frontier_for_device_spec(&ctx, &device, None, &req)
        .expect("full production contraction frontier must succeed");
    assert!(
        full_result.frontier.cuts.is_empty(),
        "full production frontier must have zero provider cuts, got {:?}",
        full_result.frontier.cuts
    );
    assert!(
        full_result.frontier.entries().any(|e| {
            matches!(
                &e.alternative.payload,
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
                    realization,
                    ..
                }) if realization.use_cp_async
                    && (matches!(realization.tile_pipeline.a_load, TileAsyncLoadKind::CpAsync16 { .. })
                        || matches!(realization.tile_pipeline.b_load, TileAsyncLoadKind::CpAsync16 { .. }))
            )
        }),
        "full SM86 prefill frontier must emit a real TileAsyncLoadKind::CpAsync16 pipeline witness"
    );
    let (full_winner, full_cost_us) = best_frontier_entry(&full_result.frontier, &physics);
    assert_eq!(
        full_winner.alternative.production_provider_id(),
        ProductionProviderId::ContractTensorCoreMma,
        "calibrated production search with full catalog must select floor-attaining Tensor Core MMA"
    );
    assert!(full_winner.alternative.physical_spec.uses_matrix_unit());

    let full_certified = ctx.certify_frontier(full_result.frontier);
    assert!(
        full_certified.is_full_physical_floor(),
        "SM86 frontier with observed CpAsync16 pipeline witness must certify FullPhysicalFloor, got {:?}",
        full_certified.scope
    );
    assert!(
        full_certified
            .catalog
            .has_emitted_witness(CapabilityGrammarFamily::CudaCpAsync),
        "CudaCpAsync must be backed by a real emitted CpAsync16 candidate witness"
    );
    let full_witnesses = build_witness_table_from_catalog(&device, &full_certified.catalog);

    // 2b. Contrast: an `exact_precision: true` contraction on the same SM86 device
    //     emits NO `CpAsync16` pipeline, so `certify` MUST classify it as
    //     `FrontierOptimalityScope::RestrictedMenu` with `CudaCpAsync` open!
    let exact_ctx = ProviderPlanContext {
        exact_precision: true,
        ..ctx
    };
    let exact_result = propose_contract_frontier_for_device_spec(&exact_ctx, &device, None, &req)
        .expect("exact-precision contraction frontier must build serial fallback");
    let exact_certified = exact_ctx.certify_frontier(exact_result.frontier);
    assert!(
        exact_certified.is_restricted_menu(),
        "frontier without emitted CpAsync16 pipeline must remain RestrictedMenu"
    );
    assert!(
        !exact_certified
            .catalog
            .has_emitted_witness(CapabilityGrammarFamily::CudaCpAsync)
    );
    assert!(
        exact_certified
            .scope
            .open_residuals()
            .iter()
            .any(|(f, _)| *f == CapabilityGrammarFamily::CudaCpAsync),
        "CudaCpAsync must stay explicitly open when no CpAsync16 candidate was emitted"
    );

    // 3. Delete the real `ContractTensorCoreMma` provider from live production search!
    let reduced_frontier_from_scope =
        with_disabled_provider(ProductionProviderId::ContractTensorCoreMma, || {
            // 3a. Real production proposal MUST strip every MMA/CpAsync16 candidate and emit a Provider cut.
            let reduced_result =
                propose_contract_frontier_for_device_spec(&ctx, &device, None, &req)
                    .expect("reduced frontier must still build with MRW/serial fallbacks");
            assert_eq!(
                reduced_result.frontier.provider_mask,
                ProductionProviderMask::ALL.with_disabled(ProductionProviderId::ContractTensorCoreMma)
            );
            assert!(
                reduced_result.frontier.entries().all(|e| {
                    e.alternative.production_provider_id()
                        != ProductionProviderId::ContractTensorCoreMma
                        && !e.alternative.physical_spec.uses_matrix_unit()
                }),
                "deleting ContractTensorCoreMma must remove ALL MMA candidates from production search"
            );
            assert!(
                reduced_result.frontier.cuts.iter().any(|cut| matches!(
                    cut,
                    FrontierCut::Provider { detail } if detail.contains("contract.tensor_core_mma")
                )),
                "production frontier must emit an explicit FrontierCut::Provider for contract.tensor_core_mma, got {:?}",
                reduced_result.frontier.cuts
            );

            // 3b. Production search MUST become strictly slower (loses the floor-attaining candidate).
            let (reduced_winner, reduced_cost_us) =
                best_frontier_entry(&reduced_result.frontier, &physics);
            assert_ne!(
                reduced_winner.alternative.production_provider_id(),
                ProductionProviderId::ContractTensorCoreMma
            );
            assert!(
                reduced_cost_us > full_cost_us,
                "deleting ContractTensorCoreMma must strictly slow production search: full={full_cost_us:.3}us vs reduced={reduced_cost_us:.3}us"
            );

            // 3c. Frontier scope MUST immediately report RestrictedMenu with exact uncovered families!
            let reduced_scope = reduced_result.frontier.optimality_scope(&device);
            assert!(reduced_scope.is_restricted_menu());
            let open: BTreeSet<_> = reduced_scope
                .open_residuals()
                .iter()
                .map(|(f, _)| *f)
                .collect();
            assert!(
                open.contains(&CapabilityGrammarFamily::CudaWarpMma),
                "CudaWarpMma must be reported as uncovered residual, got {open:?}"
            );
            assert!(
                open.contains(&CapabilityGrammarFamily::CudaCpAsync),
                "CudaCpAsync must be reported as uncovered residual, got {open:?}"
            );

            // 3d. Stale witness table from the full catalog MUST fail with UnknownOrRemovedProvider.
            let reduced_catalog = ProviderCatalog::from_active_production(&device)
                .with_observed_frontier(&device, &reduced_result.frontier);
            let stale_cert = certify_completeness(&device, &reduced_catalog, &full_witnesses);
            let stale_report = stale_cert
                .incomplete_report()
                .expect("stale full-catalog witnesses must fail after provider deletion");
            assert!(
                stale_report.invalid_witnesses.iter().any(|err| matches!(
                    err,
                    WitnessValidationError::UnknownOrRemovedProvider {
                        family: CapabilityGrammarFamily::CudaWarpMma,
                        provider_id: ProductionProviderId::ContractTensorCoreMma,
                    }
                )),
                "expected UnknownOrRemovedProvider for CudaWarpMma, got {:?}",
                stale_report.invalid_witnesses
            );

            // 3e. Exact dual witness negative control: a dual bound constructed strictly
            //     from the reduced non-MMA menu (e.g. 2 ticks on paired vector ops) is
            //     violated when the omitted 4-way MMA operation is tested (`4 * 1/2 = 2 > 1`),
            //     and `certify_completeness` rejects false dual exclusion!
            let mut dual_witnesses = build_witness_table_from_catalog(&device, &reduced_catalog);
            let non_mma_dual = DualLowerBoundWitness {
                obligation_prices: vec![ExactRational::new(1, 2).unwrap(); 4],
                obligation_demands: vec![ExactRational::ONE; 4],
                resource_weights: vec![ExactRational::ONE],
                resource_capacities: vec![ExactRational::ONE],
                family_operations: vec![
                    OperationServiceRow {
                        label: "reduced_non_mma_pair".to_string(),
                        coverage: vec![
                            ExactRational::ONE,
                            ExactRational::ONE,
                            ExactRational::ZERO,
                            ExactRational::ZERO,
                        ],
                        service: vec![ExactRational::ONE],
                    },
                    OperationServiceRow {
                        label: "omitted_tensor_core_mma_quad".to_string(),
                        coverage: vec![ExactRational::ONE; 4],
                        service: vec![ExactRational::ONE],
                    },
                ],
                incumbent_upper_bound: ExactRational::from_int(2),
            };
            dual_witnesses.insert(
                CapabilityGrammarFamily::CudaWarpMma,
                FamilyWitness::DualLowerBoundExcluded {
                    bound: ExactRational::from_int(2),
                    witness: non_mma_dual,
                },
            );
            let falsified_cert = certify_completeness(&device, &reduced_catalog, &dual_witnesses);
            let falsified_report = falsified_cert
                .incomplete_report()
                .expect("falsified dual witness omitting real MMA op must be rejected");
            assert!(
                falsified_report.invalid_witnesses.iter().any(|err| matches!(
                    err,
                    WitnessValidationError::InvalidDualWitness {
                        family: CapabilityGrammarFamily::CudaWarpMma,
                        error: DualWitnessError::DualInequalityViolated { .. },
                    }
                )),
                "expected DualInequalityViolated for omitted MMA op, got {:?}",
                falsified_report.invalid_witnesses
            );

            reduced_result.frontier
        });

    // 4. After scope exit, the RAII guard restores `ProductionProviderMask::ALL`,
    //    YET certifying the restricted frontier returned from the disabled scope
    //    (even with `ProductionProviderMask::ALL` passed explicitly!) MUST NEVER
    //    silently upgrade it to `FullPhysicalFloor`!
    assert_eq!(active_production_provider_mask(), ProductionProviderMask::ALL);
    let post_scope_cert =
        certify_frontier_with_mask(&device, reduced_frontier_from_scope, ProductionProviderMask::ALL);
    assert!(
        post_scope_cert.is_restricted_menu(),
        "a frontier stamped under a disabled provider mask must never widen to FullPhysicalFloor"
    );
    assert!(matches!(
        post_scope_cert.scope,
        FrontierOptimalityScope::RestrictedMenu { ref frontier_cuts, .. } if !frontier_cuts.is_empty()
    ));
}

/// Real Negative Control B: Deleting `ProductionProviderId::ScanMatrixChunkedWy`
/// from the live production registry:
/// - Full catalog: certifies complete, `propose_scan_frontier_for_stmt_with_fission`
///   proposes real `MatrixChunkedWy` + `TokenByToken` candidates with zero cuts, and
///   calibrated search selects `MatrixChunkedWy`.
/// - With `ScanMatrixChunkedWy` deleted: real `propose_scan_frontier_for_stmt_with_fission`
///   strips ALL `MatrixChunkedWy` candidates (leaving only `TokenByToken`), emits
///   `FrontierCut::Provider`, makes calibrated production search strictly slower, and
///   `certify_active_production_menu` immediately refuses certification with
///   `CapabilityGrammarFamily::ScanMatrixChunkedWy`.
#[test]
fn real_production_deletion_of_matrix_wy_scan_makes_search_incomplete_and_slower() {
    let device = cuda_ampere_sm86_dense();
    let physics = calibrated_sm86_physics(&device);
    let iter_domain = IterationDomain::Range {
        axis: AxisId(0),
        start: SymExpr::Const(0),
        end: SymExpr::Const(256),
        step: SymExpr::Const(1),
    };
    let tape_outputs = vec![TapeOutputDesc {
        tensor: TensorId(10),
        indices: vec![PureExpr::Axis(AxisId(0))],
        dtype: DType::F32,
        precision_target: Some(ObservableTarget::result(0)),
    }];
    let scan = ScheduledScan {
        domain: WorkDomainId(1),
        iter_domain: iter_domain.clone(),
        kind: ScanScheduleKind::WyChunkedScan {
            law_kind: WyLawKind::ScalarDecayRank1Affine,
            has_segment_reset: false,
            tape_outputs: tape_outputs.clone(),
            checkpoints: vec![],
        },
        exact_required: false,
    };
    let stmt = Statement::Scan {
        domain: WorkDomainId(1),
        iter_domain,
        law: RecurrenceLaw::Rank1Affine {
            key_dim: SymExpr::Const(128),
            value_dim: SymExpr::Const(128),
            state_dtype: DType::F32,
            per_channel_decay: false,
            q: TensorId(1),
            k: TensorId(2),
            v: TensorId(3),
            decay: TensorId(4),
            beta: TensorId(5),
        },
        segment_reset: None,
        state_in: vec![RegionValue::Tensor(TensorId(20))],
        state_out: vec![RegionParam::Tensor(TensorId(20))],
        tape_outputs,
        checkpoints: vec![],
        exact_floor: false,
        state_precision_target: Some(ObservableTarget::result(0)),
    };
    let op = ScheduledOpKind::Scan(scan);
    let outer = [SymExpr::Const(1), SymExpr::Const(32)];
    let facts = ValEquiv::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &facts,
        is_prefill: true,
        exact_precision: false,
    };

    // 1. Full live production catalog: Metal Apple10 NAX certifies FullPhysicalFloor
    //    for Matrix WY scan (no CUDA CpAsync requirement), while SM86 selects
    //    MatrixChunkedWy and tracks `ScanMatrixChunkedWy` as an emitted witness.
    let metal_dev = metal_apple10_m5_nax_dense();
    assert!(certify_active_production_menu(&metal_dev).is_certified_complete());
    let full_frontier =
        propose_scan_frontier_for_stmt_with_fission(&op, &stmt, true, &outer, &ctx)
            .expect("full production scan frontier must succeed");
    assert!(full_frontier.cuts.is_empty());
    assert!(full_frontier.entries().any(|e| matches!(
        e.alternative.payload,
        TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(_))
    )));
    let (full_winner, full_cost_us) = best_frontier_entry(&full_frontier, &physics);
    assert_eq!(
        full_winner.alternative.production_provider_id(),
        ProductionProviderId::ScanMatrixChunkedWy,
        "full production scan search must select floor-attaining MatrixChunkedWy"
    );
    let full_metal_ctx = ProviderPlanContext {
        device: &metal_dev,
        ..ctx
    };
    let full_metal_frontier =
        propose_scan_frontier_for_stmt_with_fission(&op, &stmt, true, &outer, &full_metal_ctx)
            .expect("full Metal scan frontier must succeed");
    let full_metal_cert = full_metal_frontier.certify(&metal_dev);
    assert!(full_metal_cert.is_full_physical_floor());
    assert!(full_metal_cert
        .catalog
        .has_emitted_witness(CapabilityGrammarFamily::ScanMatrixChunkedWy));

    // 2. Delete the real `ScanMatrixChunkedWy` provider from live production search!
    with_disabled_provider(ProductionProviderId::ScanMatrixChunkedWy, || {
        let reduced_frontier =
            propose_scan_frontier_for_stmt_with_fission(&op, &stmt, true, &outer, &ctx)
                .expect("reduced scan frontier must still retain TokenByToken fallback");
        assert!(
            reduced_frontier.entries().all(|e| matches!(
                e.alternative.payload,
                TypedOpExecutionPayload::ScanWy(ScanWyPayload::TokenByToken { .. })
            )),
            "deleting ScanMatrixChunkedWy must strip ALL MatrixChunkedWy candidates"
        );
        assert!(
            reduced_frontier.cuts.iter().any(|cut| matches!(
                cut,
                FrontierCut::Provider { detail } if detail.contains("scan.matrix_chunked_wy")
            )),
            "production scan frontier must record FrontierCut::Provider for scan.matrix_chunked_wy, got {:?}",
            reduced_frontier.cuts
        );

        let (reduced_winner, reduced_cost_us) = best_frontier_entry(&reduced_frontier, &physics);
        assert_eq!(
            reduced_winner.alternative.production_provider_id(),
            ProductionProviderId::ScanTokenByToken
        );
        assert!(
            reduced_cost_us > full_cost_us,
            "deleting ScanMatrixChunkedWy must strictly slow production scan: full={full_cost_us:.3}us vs reduced={reduced_cost_us:.3}us"
        );

        let certified_reduced = reduced_frontier.certify(&device);
        assert!(certified_reduced.is_restricted_menu());
        assert!(
            certified_reduced
                .scope
                .open_residuals()
                .iter()
                .any(|(f, cut)| {
                    *f == CapabilityGrammarFamily::ScanMatrixChunkedWy
                        && matches!(cut, FrontierCut::Provider { .. })
                }),
            "deleting ScanMatrixChunkedWy must expose ScanMatrixChunkedWy residual, got {:?}",
            certified_reduced.scope.open_residuals()
        );

        let metal_cert = certify_active_production_menu(&metal_dev);
        let metal_report = metal_cert
            .incomplete_report()
            .expect("deleting real ScanMatrixChunkedWy MUST refuse certification on Metal");
        assert_eq!(metal_report.residuals.len(), 1);
        assert_eq!(
            metal_report.residuals[0].0,
            CapabilityGrammarFamily::ScanMatrixChunkedWy
        );
    });
}

/// Real Negative Control C: Deleting `ProductionProviderId::ContractSplitK`
/// from the live production registry:
/// - Full catalog: certifies complete and `propose_contract_frontier_for_device_spec`
///   proposes real multi-launch Split-K candidates (`realization.split.is_some()`).
/// - With `ContractSplitK` deleted: real `propose_contract_frontier_for_device_spec`
///   strips ALL Split-K candidates, emits `FrontierCut::Provider`, loses multi-CTA
///   K-parallelism, and `certify_active_production_menu` refuses certification with
///   `CapabilityGrammarFamily::SplitKDecomposition`.
#[test]
fn real_production_deletion_of_split_k_makes_contraction_search_incomplete() {
    let device = cuda_ampere_sm86_dense();
    // Small M/N with K=64 so `DenseSplitDomain` enumerates real Split-K S=2..=64
    // multi-launch partial+merge candidates alongside direct MRW.
    let (contract, val_equiv) = make_dense_contract(1, 8, 64, "f16");
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: false,
        exact_precision: false,
    };
    let req = ContractProviderRequest {
        guards: &[],
        contract_axes: &Default::default(),
        admit_quantized_act_i8: false,
        origin: "p6_real_split_k_control",
        spec: &contract,
        precision: &precision,
        exact_floors: &exact_floors,
        provenance: &provenance,
        range_proof: NarrowingRangeProof::default(),
        lhs_storage: None,
        rhs_storage: None,
        output: None,
    };

    // 1. Full live catalog produces real Split-K candidates (and certifies
    //    `FullPhysicalFloor` on Metal Apple10 NAX where every legal family is covered).
    let metal_dev = metal_apple10_m5_nax_dense();
    assert!(certify_active_production_menu(&metal_dev).is_certified_complete());
    let full_result = propose_contract_frontier_for_device_spec(&ctx, &device, None, &req)
        .expect("full decode contraction frontier must succeed");
    assert!(full_result.frontier.cuts.is_empty());
    let full_split_k_count = full_result
        .frontier
        .entries()
        .filter(|e| {
            matches!(
                &e.alternative.payload,
                TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                    realization,
                    ..
                }) if realization.split.is_some()
            )
        })
        .count();
    assert!(
        full_split_k_count > 0,
        "full production frontier must propose real Split-K candidates"
    );

    // 2. Delete the real `ContractSplitK` provider from live production search!
    with_disabled_provider(ProductionProviderId::ContractSplitK, || {
        let reduced_result =
            propose_contract_frontier_for_device_spec(&ctx, &device, None, &req)
                .expect("reduced decode contraction frontier must retain direct MRW/serial");
        assert!(
            reduced_result.frontier.entries().all(|e| {
                e.alternative.production_provider_id() != ProductionProviderId::ContractSplitK
            }),
            "deleting ContractSplitK must strip ALL Split-K candidates from production search"
        );
        assert!(
            reduced_result.frontier.cuts.iter().any(|cut| matches!(
                cut,
                FrontierCut::Provider { detail } if detail.contains("contract.split_k")
            )),
            "production frontier must emit FrontierCut::Provider for contract.split_k, got {:?}",
            reduced_result.frontier.cuts
        );

        let certified_reduced = reduced_result.frontier.certify(&device);
        assert!(certified_reduced.is_restricted_menu());
        assert!(
            certified_reduced
                .scope
                .open_residuals()
                .iter()
                .any(|(f, _)| *f == CapabilityGrammarFamily::SplitKDecomposition),
            "deleting ContractSplitK must report SplitKDecomposition residual, got {:?}",
            certified_reduced.scope.open_residuals()
        );

        let metal_report = certify_active_production_menu(&metal_dev)
            .incomplete_report()
            .expect("deleting real ContractSplitK MUST refuse certification on Metal")
            .clone();
        assert_eq!(metal_report.residuals.len(), 1);
        assert_eq!(
            metal_report.residuals[0].0,
            CapabilityGrammarFamily::SplitKDecomposition
        );
    });
}

/// Real Negative Control D: Deleting `ProductionProviderId::ContractCpuMatrix`
/// on x86_64 AVX-512 + AMX strips real AMX `contract_cpu_matrix` candidates from
/// `propose_contract_frontier_for_device_spec`, emits `FrontierCut::Provider`,
/// and adds `CapabilityGrammarFamily::CpuAmx` to the uncovered residuals.
#[test]
fn real_production_deletion_of_cpu_amx_strips_amx_candidates_and_exposes_residual() {
    let device = cpu_x86_avx512_amx(false);
    let (contract, val_equiv) = make_dense_contract(64, 64, 64, "bf16");
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let req = ContractProviderRequest {
        guards: &[],
        contract_axes: &Default::default(),
        admit_quantized_act_i8: false,
        origin: "p6_real_cpu_amx_control",
        spec: &contract,
        precision: &precision,
        exact_floors: &exact_floors,
        provenance: &provenance,
        range_proof: NarrowingRangeProof::default(),
        lhs_storage: None,
        rhs_storage: None,
        output: None,
    };

    let full_result = propose_contract_frontier_for_device_spec(&ctx, &device, None, &req)
        .expect("full CPU AMX contraction frontier must succeed");
    assert!(
        full_result.frontier.entries().any(|e| {
            e.alternative.production_provider_id() == ProductionProviderId::ContractCpuMatrix
        }),
        "full CPU x86_64 AMX frontier must propose real ContractCpuMatrix candidates; rejected={:?}",
        full_result.frontier.rejected_reasons
    );

    with_disabled_provider(ProductionProviderId::ContractCpuMatrix, || {
        let reduced_result =
            propose_contract_frontier_for_device_spec(&ctx, &device, None, &req)
                .expect("reduced CPU frontier must retain SIMD/serial fallbacks");
        assert!(
            reduced_result.frontier.entries().all(|e| {
                e.alternative.production_provider_id() != ProductionProviderId::ContractCpuMatrix
            }),
            "deleting ContractCpuMatrix must strip ALL AMX candidates"
        );
        assert!(
            reduced_result.frontier.cuts.iter().any(|cut| matches!(
                cut,
                FrontierCut::Provider { detail } if detail.contains("contract.cpu_matrix")
            )),
            "reduced CPU frontier must record FrontierCut::Provider for contract.cpu_matrix"
        );

        let cert = certify_active_production_menu(&device);
        let report = cert
            .incomplete_report()
            .expect("deleting real ContractCpuMatrix MUST refuse certification");
        assert!(
            report
                .residuals
                .iter()
                .any(|(f, _)| *f == CapabilityGrammarFamily::CpuAmx),
            "CpuAmx must be reported as an uncovered residual, got {:?}",
            report.residuals
        );
    });
}

/// Real Negative Control E: Cross-thread staffed-worker propagation of
/// `ProductionProviderMask` AND explicit `FullPhysicalFloor` vs `RestrictedMenu`
/// separation across worker threads:
/// 1. Worker thread spawned via `scope_spawn_with_active_provider_mask` under
///    `with_disabled_provider(ContractTensorCoreMma, ...)` inherits the disabled
///    mask, strips all MMA / `CpAsync16` candidates from real
///    `propose_contract_frontier_for_device_spec`, stamps `frontier.provider_mask`,
///    and remains `RestrictedMenu` even after being returned to a coordinator
///    thread whose own active mask is `ProductionProviderMask::ALL`!
/// 2. Concurrent sibling worker thread under `ProductionProviderMask::ALL`
///    experiences zero mask leakage, emits real `ContractTensorCoreMma` with
///    `TileAsyncLoadKind::CpAsync16`, and certifies `FullPhysicalFloor`!
/// 3. Detached worker thread via `spawn_with_active_provider_mask` inherits a
///    disabled `ScanMatrixChunkedWy` mask on real `propose_scan_frontier_for_stmt_with_fission`!
/// 4. Direct mask-explicit `FeasibleFrontier::into_filtered_with_mask` narrows
///    an already-built frontier cleanly without touching thread-local state!
#[test]
fn cross_thread_worker_provider_deletion_propagates_mask_and_marks_restricted_menu() {
    let device = cuda_ampere_sm86_dense();
    let physics = calibrated_sm86_physics(&device);
    let (contract, val_equiv) = make_dense_contract(256, 1024, 128, "bf16");
    let precision = PrecisionContract::default_fidelity_margin();
    let exact_floors = ExactFloorSet::default();
    let provenance = DeclaredProvenance::default();
    let ctx = ProviderPlanContext {
        device: &device,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let req = ContractProviderRequest {
        guards: &[],
        contract_axes: &Default::default(),
        admit_quantized_act_i8: false,
        origin: "p6_cross_thread_worker_control",
        spec: &contract,
        precision: &precision,
        exact_floors: &exact_floors,
        provenance: &provenance,
        range_proof: NarrowingRangeProof::default(),
        lhs_storage: None,
        rhs_storage: None,
        output: None,
    };

    // 1. Run disabled-MMA worker concurrently with a full-mask sibling worker in `std::thread::scope`.
    let (disabled_worker_frontier, full_worker_frontier) = std::thread::scope(|scope| {
        let disabled_handle = with_disabled_provider(
            ProductionProviderId::ContractTensorCoreMma,
            || {
                scope_spawn_with_active_provider_mask(scope, || {
                    assert!(
                        !active_production_provider_mask()
                            .is_enabled(ProductionProviderId::ContractTensorCoreMma),
                        "scoped worker thread MUST inherit disabled ContractTensorCoreMma mask"
                    );
                    propose_contract_frontier_for_device_spec(&ctx, &device, None, &req)
                        .expect("disabled-MMA worker frontier must retain fallback candidates")
                        .frontier
                })
            },
        );

        let full_handle = scope_spawn_with_active_provider_mask(scope, || {
            assert_eq!(
                active_production_provider_mask(),
                ProductionProviderMask::ALL,
                "full-mask sibling worker must see ProductionProviderMask::ALL with zero leakage"
            );
            propose_contract_frontier_for_device_spec(&ctx, &device, None, &req)
                .expect("full-mask worker frontier must succeed")
                .frontier
        });

        (
            disabled_handle.join().expect("disabled worker must not panic"),
            full_handle.join().expect("full worker must not panic"),
        )
    });

    // Verify full sibling worker attained FullPhysicalFloor with Tensor Core MMA + CpAsync16.
    let (full_winner, full_cost_us) = best_frontier_entry(&full_worker_frontier, &physics);
    assert_eq!(
        full_winner.alternative.production_provider_id(),
        ProductionProviderId::ContractTensorCoreMma
    );
    let full_certified = full_worker_frontier.clone().certify(&device);
    assert!(
        full_certified.is_full_physical_floor(),
        "full worker frontier must certify FullPhysicalFloor, got {:?}",
        full_certified.scope
    );

    // Verify disabled worker stripped MMA, became strictly slower, and stays RestrictedMenu
    // even when certified on the coordinator thread whose own mask is ALL!
    assert_eq!(active_production_provider_mask(), ProductionProviderMask::ALL);
    assert!(disabled_worker_frontier.entries().all(|e| {
        e.alternative.production_provider_id() != ProductionProviderId::ContractTensorCoreMma
    }));
    let (disabled_winner, disabled_cost_us) =
        best_frontier_entry(&disabled_worker_frontier, &physics);
    assert_ne!(
        disabled_winner.alternative.production_provider_id(),
        ProductionProviderId::ContractTensorCoreMma
    );
    assert!(
        disabled_cost_us > full_cost_us,
        "disabled-MMA worker must be strictly slower: full={full_cost_us:.3}us vs disabled={disabled_cost_us:.3}us"
    );

    let disabled_certified = disabled_worker_frontier.certify(&device);
    assert!(disabled_certified.is_restricted_menu());
    let disabled_open: BTreeSet<_> = disabled_certified
        .scope
        .open_residuals()
        .iter()
        .map(|(f, _)| *f)
        .collect();
    assert!(disabled_open.contains(&CapabilityGrammarFamily::CudaWarpMma));
    assert!(disabled_open.contains(&CapabilityGrammarFamily::CudaCpAsync));

    // 2. Direct mask-explicit narrowing (`into_filtered_with_mask`) strips MMA from
    //    an already-built frontier without relying on thread-local state!
    let narrowed = full_worker_frontier
        .into_filtered_with_mask(
            ProductionProviderMask::ALL.with_disabled(ProductionProviderId::ContractTensorCoreMma),
        )
        .expect("mask-explicit filtering must retain MRW/serial fallbacks");
    assert!(narrowed.entries().all(|e| {
        e.alternative.production_provider_id() != ProductionProviderId::ContractTensorCoreMma
    }));
    assert!(narrowed.certify(&device).is_restricted_menu());

    // 3. Detached worker thread via `spawn_with_active_provider_mask` inherits disabled
    //    `ScanMatrixChunkedWy` on a real scan proposal!
    let detached_frontier = with_disabled_provider(ProductionProviderId::ScanMatrixChunkedWy, || {
        spawn_with_active_provider_mask(|| {
            let dev = metal_apple10_m5_nax_dense();
            let iter_domain = IterationDomain::Range {
                axis: AxisId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Const(256),
                step: SymExpr::Const(1),
            };
            let tape_outputs = vec![TapeOutputDesc {
                tensor: TensorId(10),
                indices: vec![PureExpr::Axis(AxisId(0))],
                dtype: DType::F32,
                precision_target: Some(ObservableTarget::result(0)),
            }];
            let scan = ScheduledScan {
                domain: WorkDomainId(1),
                iter_domain: iter_domain.clone(),
                kind: ScanScheduleKind::WyChunkedScan {
                    law_kind: WyLawKind::ScalarDecayRank1Affine,
                    has_segment_reset: false,
                    tape_outputs: tape_outputs.clone(),
                    checkpoints: vec![],
                },
                exact_required: false,
            };
            let stmt = Statement::Scan {
                domain: WorkDomainId(1),
                iter_domain,
                law: RecurrenceLaw::Rank1Affine {
                    key_dim: SymExpr::Const(128),
                    value_dim: SymExpr::Const(128),
                    state_dtype: DType::F32,
                    per_channel_decay: false,
                    q: TensorId(1),
                    k: TensorId(2),
                    v: TensorId(3),
                    decay: TensorId(4),
                    beta: TensorId(5),
                },
                segment_reset: None,
                state_in: vec![RegionValue::Tensor(TensorId(20))],
                state_out: vec![RegionParam::Tensor(TensorId(20))],
                tape_outputs,
                checkpoints: vec![],
                exact_floor: false,
                state_precision_target: Some(ObservableTarget::result(0)),
            };
            let op = ScheduledOpKind::Scan(scan);
            let outer = [SymExpr::Const(1), SymExpr::Const(32)];
            let facts = ValEquiv::default();
            let scan_ctx = ProviderPlanContext {
                device: &dev,
                val_equiv: &facts,
                is_prefill: true,
                exact_precision: false,
            };
            propose_scan_frontier_for_stmt_with_fission(&op, &stmt, true, &outer, &scan_ctx)
                .expect("detached worker scan frontier must retain TokenByToken")
        })
        .join()
        .expect("detached worker must not panic")
    });

    assert!(detached_frontier.entries().all(|e| {
        e.alternative.production_provider_id() == ProductionProviderId::ScanTokenByToken
    }));
    let detached_certified = detached_frontier.certify(&metal_apple10_m5_nax_dense());
    assert!(detached_certified.is_restricted_menu());
    assert!(detached_certified
        .scope
        .open_residuals()
        .iter()
        .any(|(f, _)| *f == CapabilityGrammarFamily::ScanMatrixChunkedWy));
}

// ============================================================================
// 3. Systematic Single-Provider Deletion Controls Across All Complete Targets
// ============================================================================

#[test]
fn removing_any_floor_critical_real_provider_refuses_false_certification() {
    use CapabilityGrammarFamily as F;
    use ProductionProviderId as P;

    let sm86_device = cuda_ampere_sm86_dense();
    let (sm86_contract, sm86_val_equiv) = make_dense_contract(256, 1024, 128, "bf16");
    let sm86_precision = PrecisionContract::default_fidelity_margin();
    let sm86_exact_floors = ExactFloorSet::default();
    let sm86_provenance = DeclaredProvenance::default();
    let sm86_ctx = ProviderPlanContext {
        device: &sm86_device,
        val_equiv: &sm86_val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let sm86_req = ContractProviderRequest {
        guards: &[],
        contract_axes: &Default::default(),
        admit_quantized_act_i8: false,
        origin: "p6_systematic_sm86_cp_async_witness",
        spec: &sm86_contract,
        precision: &sm86_precision,
        exact_floors: &sm86_exact_floors,
        provenance: &sm86_provenance,
        range_proof: NarrowingRangeProof::default(),
        lhs_storage: None,
        rhs_storage: None,
        output: None,
    };
    let sm86_frontier =
        propose_contract_frontier_for_device_spec(&sm86_ctx, &sm86_device, None, &sm86_req)
            .expect("SM86 prefill frontier must emit real CpAsync16 witness")
            .frontier;

    let critical_cases: &[(
        &str,
        DeviceSpec,
        Option<&FeasibleFrontier>,
        &[(ProductionProviderId, CapabilityGrammarFamily)],
    )] = &[
        (
            "cuda_ampere_sm86_dense",
            sm86_device.clone(),
            Some(&sm86_frontier),
            &[
                (P::ContractTensorCoreMma, F::CudaWarpMma),
                (P::ContractTensorCoreMma, F::CudaCpAsync),
                (P::ContractMultiRowWarp, F::MultiRowWarpDecode),
                (P::ContractSplitK, F::SplitKDecomposition),
                (P::ContractExactSerial, F::ScalarExact),
                (P::ScanMatrixChunkedWy, F::ScanMatrixChunkedWy),
                (P::AttentionFa2Prefill, F::AttentionFa2Prefill),
                (P::AttentionDecodeSplitKv, F::AttentionDecodeSplitKv),
                (P::OrderedCollective, F::CollectiveExchange),
                (P::PartitionRegionComposite, F::NonIntervalOrderIdealJoin),
            ],
        ),
        (
            "metal_apple10_m5_nax_dense",
            metal_apple10_m5_nax_dense(),
            None,
            &[
                (P::ContractTensorCoreMma, F::MetalNax),
                (P::ContractTensorCoreMma, F::MetalSimdgroupMatrix),
                (P::ContractMultiRowWarp, F::MultiRowWarpDecode),
                (P::ContractSplitK, F::SplitKDecomposition),
                (P::ScanMatrixChunkedWy, F::ScanMatrixChunkedWy),
                (P::AttentionFa2Prefill, F::AttentionFa2Prefill),
                (P::AttentionDecodeSplitKv, F::AttentionDecodeSplitKv),
                (P::PartitionRegionComposite, F::NonIntervalOrderIdealJoin),
            ],
        ),
        (
            "vulkan_coop_mat_dense",
            vulkan_coop_mat_dense(),
            None,
            &[
                (P::ContractTensorCoreMma, F::VulkanCooperativeMatrix),
                (P::ContractMultiRowWarp, F::VulkanSubgroupModes),
                (P::ContractMultiRowWarp, F::PackedQ8IntDot),
                (P::ContractSplitK, F::SplitKDecomposition),
                (P::ScanMatrixChunkedWy, F::ScanMatrixChunkedWy),
                (P::PartitionRegionComposite, F::NonIntervalOrderIdealJoin),
            ],
        ),
    ];

    for (device_name, device, observed_frontier, critical_pairs) in critical_cases {
        let mut full_catalog = ProviderCatalog::from_all_production(device);
        if let Some(frontier) = observed_frontier {
            full_catalog.observe_frontier(device, frontier);
        }
        let stale_witnesses = build_witness_table_from_catalog(device, &full_catalog);
        assert!(
            certify_completeness(device, &full_catalog, &stale_witnesses).is_certified_complete(),
            "{device_name}: full real production catalog must certify complete"
        );

        for &(removed_provider, expected_family) in *critical_pairs {
            let reduced_catalog = full_catalog.with_disabled_provider(removed_provider);
            assert!(
                !reduced_catalog.contains(removed_provider),
                "{device_name}: {removed_provider:?} must be absent from reduced catalog"
            );

            // Control A: Stale Reachable witness MUST fail with UnknownOrRemovedProvider.
            let stale_result = certify_completeness(device, &reduced_catalog, &stale_witnesses);
            let stale_report = stale_result.incomplete_report().unwrap_or_else(|| {
                panic!(
                    "{device_name}: removing {removed_provider:?} must invalidate stale Reachable witness for {expected_family:?}"
                )
            });
            assert!(
                stale_report.invalid_witnesses.iter().any(|err| matches!(
                    err,
                    WitnessValidationError::UnknownOrRemovedProvider { family, provider_id }
                        if *family == expected_family && *provider_id == removed_provider
                )),
                "{device_name}: expected UnknownOrRemovedProvider({expected_family:?}, {removed_provider:?}), got {:?}",
                stale_report.invalid_witnesses
            );

            // Control B: Rebuilt witness table records FrontierResidual and refuses certification.
            let frontier_witnesses = build_witness_table_from_catalog(device, &reduced_catalog);
            let frontier_result =
                certify_completeness(device, &reduced_catalog, &frontier_witnesses);
            let frontier_report = frontier_result.incomplete_report().unwrap_or_else(|| {
                panic!(
                    "{device_name}: FrontierResidual for {expected_family:?} must refuse certification"
                )
            });
            assert!(
                frontier_report.residuals.iter().any(|(f, cut)| {
                    *f == expected_family && matches!(cut, FrontierCut::Provider { .. })
                }),
                "{device_name}: expected FrontierCut::Provider residual for {expected_family:?}, got {:?}",
                frontier_report.residuals
            );

            // Control C: Omitting the uncovered family from the witness table refuses certification.
            let mut omitted_witnesses = stale_witnesses.clone();
            omitted_witnesses.remove(&expected_family);
            let omitted_result =
                certify_completeness(device, &reduced_catalog, &omitted_witnesses);
            let omitted_report = omitted_result.incomplete_report().unwrap_or_else(|| {
                panic!("{device_name}: omitting {expected_family:?} must refuse certification")
            });
            assert!(
                omitted_report.missing_families.contains(&expected_family),
                "{device_name}: expected missing family {expected_family:?}, got {:?}",
                omitted_report.missing_families
            );
        }
    }
}

// ============================================================================
// 4. Port of `provider_closure.py::cover()` & Dual Violation Negative Control
// ============================================================================

#[test]
fn exact_cover_oracle_and_dual_violation_on_omitted_four_result_atom() {
    let scalar_actions = vec![
        CoverAction::new("scalar_0", 1),
        CoverAction::new("scalar_1", 2),
        CoverAction::new("scalar_2", 4),
        CoverAction::new("scalar_3", 8),
    ];
    let mut paired_actions = scalar_actions.clone();
    paired_actions.push(CoverAction::new("pair_lo", 3));
    paired_actions.push(CoverAction::new("pair_hi", 12));

    let mut full_actions = paired_actions.clone();
    let quad_atom = CoverAction::new("quad_matrix_atom", 15);
    full_actions.push(quad_atom.clone());

    // Exact DP vs exhaustive subset agreement on all 16 masks across all 3 inventories.
    let sol_scalar = solve_exact_cover(4, &scalar_actions);
    let sol_paired = solve_exact_cover(4, &paired_actions);
    let sol_full = solve_exact_cover(4, &full_actions);

    assert_eq!(sol_scalar.full_cover_ticks, Some(4));
    assert_eq!(sol_paired.full_cover_ticks, Some(2));
    assert_eq!(sol_full.full_cover_ticks, Some(1));

    assert_eq!(sol_scalar.uniform_dual_price, ExactRational::new(1, 1));
    assert_eq!(sol_paired.uniform_dual_price, ExactRational::new(1, 2));
    assert_eq!(sol_full.uniform_dual_price, ExactRational::new(1, 4));

    assert_eq!(sol_scalar.dual_lower_bound, Some(ExactRational::from_int(4)));
    assert_eq!(sol_paired.dual_lower_bound, Some(ExactRational::from_int(2)));
    assert_eq!(sol_full.dual_lower_bound, Some(ExactRational::from_int(1)));

    // Build the dual certificate for the restricted paired inventory (claiming bound = 2).
    let restricted_dual = sol_paired
        .build_unit_server_dual_witness(&paired_actions, ExactRational::from_int(2))
        .expect("paired dual witness");
    assert_eq!(
        restricted_dual.verify(ExactRational::from_int(2)),
        Ok(ExactRational::from_int(2))
    );

    // Negative control: restoring the omitted 4-result matrix atom immediately violates
    // `A^T y <= D^T z` because `4 * (1/2) = 2 > 1`!
    let quad_row = quad_atom.to_unit_server_row(4);
    let violation = restricted_dual.check_operation_against_dual(&quad_row);
    assert_eq!(
        violation,
        Err(DualWitnessError::DualInequalityViolated {
            op_label: "quad_matrix_atom".to_string(),
            lhs: ExactRational::from_int(2),
            rhs: ExactRational::from_int(1),
        })
    );

    // Feed that broken dual witness into `certify_menu_completeness` against the
    // real production catalog with `ContractTensorCoreMma` disabled: it MUST refuse!
    let device = cuda_ampere_sm86_dense();
    let catalog = ProviderCatalog::from_production_mask(
        &device,
        ProductionProviderMask::ALL.with_disabled(ProductionProviderId::ContractTensorCoreMma),
    );
    let mut witnesses = build_witness_table_from_catalog(&device, &catalog);

    let mut falsified_dual = restricted_dual.clone();
    falsified_dual.family_operations.push(quad_row);
    witnesses.insert(
        CapabilityGrammarFamily::CudaWarpMma,
        FamilyWitness::DualLowerBoundExcluded {
            bound: ExactRational::from_int(2),
            witness: falsified_dual,
        },
    );

    let cert = certify_menu_completeness(&device, &catalog, &witnesses);
    let report = cert
        .incomplete_report()
        .expect("falsified dual witness omitting 4-result atom must be rejected");
    assert!(report.invalid_witnesses.iter().any(|err| matches!(
        err,
        WitnessValidationError::InvalidDualWitness {
            family: CapabilityGrammarFamily::CudaWarpMma,
            error: DualWitnessError::DualInequalityViolated { .. },
        }
    )));
}

// ============================================================================
// 5. Valid Mixed Witnesses & Structural Rejection of Malformed Witnesses
// ============================================================================

#[test]
fn mixed_reachable_translation_and_dual_exclusion_certifies_when_valid() {
    // Use real Hopper SM90 (storage_buffer_8bit = false) where `CudaTmaBulk2D` is
    // genuinely uncovered by the real production catalog, and also disable
    // `ContractSplitK` so we exercise BOTH a `PreservingTranslation` AND a
    // `DualLowerBoundExcluded` witness closing a real open hardware gap!
    let device = cuda_hopper_sm90(false);
    let catalog = ProviderCatalog::from_production_mask(
        &device,
        ProductionProviderMask::ALL.with_disabled(ProductionProviderId::ContractSplitK),
    );
    let mut witnesses = build_witness_table_from_catalog(&device, &catalog);

    // Without witnesses for the two uncovered families, certification MUST fail.
    assert!(certify_completeness(&device, &catalog, &witnesses)
        .incomplete_report()
        .is_some());

    // 1. Valid zero-overhead PreservingTranslations:
    //    - SplitKDecomposition -> MultiRowWarpDecode (Reachable via `ContractMultiRowWarp`)
    //    - CudaCpAsync -> SharedTileStaging (Reachable via `ContractTensorCoreMma`)
    witnesses.insert(
        CapabilityGrammarFamily::SplitKDecomposition,
        FamilyWitness::PreservingTranslation {
            target: CapabilityGrammarFamily::MultiRowWarpDecode,
            overhead_bound: TranslationOverheadBound::EXACT_ZERO,
        },
    );
    witnesses.insert(
        CapabilityGrammarFamily::CudaCpAsync,
        FamilyWitness::PreservingTranslation {
            target: CapabilityGrammarFamily::SharedTileStaging,
            overhead_bound: TranslationOverheadBound::EXACT_ZERO,
        },
    );

    // 2. Valid DualLowerBoundExcluded closing the genuine open `CudaTmaBulk2D` family:
    //    incumbent upper bound U = 2 ticks, while every operation in the family
    //    needs at least 4 ticks on the unit server (b^T y = 4 >= 4 >= U = 2).
    let dual_witness = DualLowerBoundWitness {
        obligation_prices: vec![ExactRational::ONE; 4],
        obligation_demands: vec![ExactRational::ONE; 4],
        resource_weights: vec![ExactRational::ONE],
        resource_capacities: vec![ExactRational::ONE],
        family_operations: vec![OperationServiceRow {
            label: "tma_setup_dominated_small_problem".to_string(),
            coverage: vec![
                ExactRational::ONE,
                ExactRational::ZERO,
                ExactRational::ZERO,
                ExactRational::ZERO,
            ],
            service: vec![ExactRational::ONE],
        }],
        incumbent_upper_bound: ExactRational::from_int(2),
    };
    witnesses.insert(
        CapabilityGrammarFamily::CudaTmaBulk2D,
        FamilyWitness::DualLowerBoundExcluded {
            bound: ExactRational::from_int(4),
            witness: dual_witness,
        },
    );

    let cert = certify_menu_completeness(&device, &catalog, &witnesses);
    let complete = cert
        .complete_certificate()
        .expect("valid mixed witness table must certify complete");
    assert_eq!(complete.translated_count, 2);
    assert_eq!(complete.dual_excluded_count, 1);
    assert_eq!(complete.max_translation_factor, ExactRational::ONE);
    assert_eq!(complete.max_translation_additive, ExactRational::ZERO);
}

#[test]
fn malformed_translations_and_dual_bounds_are_rejected() {
    let device = cuda_ampere_sm86_dense();
    let catalog = ProviderCatalog::from_all_production(&device);

    // 1. Cyclic translation: CudaCpAsync -> SharedTileStaging -> CudaCpAsync.
    let mut cyclic_witnesses = build_witness_table_from_catalog(&device, &catalog);
    cyclic_witnesses.insert(
        CapabilityGrammarFamily::CudaCpAsync,
        FamilyWitness::PreservingTranslation {
            target: CapabilityGrammarFamily::SharedTileStaging,
            overhead_bound: TranslationOverheadBound::EXACT_ZERO,
        },
    );
    cyclic_witnesses.insert(
        CapabilityGrammarFamily::SharedTileStaging,
        FamilyWitness::PreservingTranslation {
            target: CapabilityGrammarFamily::CudaCpAsync,
            overhead_bound: TranslationOverheadBound::EXACT_ZERO,
        },
    );
    let cyclic_cert = certify_menu_completeness(&device, &catalog, &cyclic_witnesses);
    let cyclic_report = cyclic_cert
        .incomplete_report()
        .expect("cyclic translation must be rejected");
    assert!(cyclic_report
        .invalid_witnesses
        .iter()
        .any(|e| matches!(e, WitnessValidationError::TranslationCycle { .. })));

    // 2. Translation terminating in a FrontierResidual must be rejected.
    let mut dangling_witnesses = build_witness_table_from_catalog(&device, &catalog);
    dangling_witnesses.insert(
        CapabilityGrammarFamily::SharedTileStaging,
        FamilyWitness::FrontierResidual(FrontierCut::Provider {
            detail: "shared staging unavailable".to_string(),
        }),
    );
    dangling_witnesses.insert(
        CapabilityGrammarFamily::CudaCpAsync,
        FamilyWitness::PreservingTranslation {
            target: CapabilityGrammarFamily::SharedTileStaging,
            overhead_bound: TranslationOverheadBound::EXACT_ZERO,
        },
    );
    let dangling_cert = certify_menu_completeness(&device, &catalog, &dangling_witnesses);
    let dangling_report = dangling_cert
        .incomplete_report()
        .expect("translation into FrontierResidual must be rejected");
    assert!(dangling_report.invalid_witnesses.iter().any(|e| matches!(
        e,
        WitnessValidationError::TranslationDoesNotTerminateInReachable {
            family: CapabilityGrammarFamily::CudaCpAsync,
            terminal_family: CapabilityGrammarFamily::SharedTileStaging,
        }
    )));

    // 3. Sub-unit translation overhead factor (< 1) must be rejected.
    let mut bad_overhead_witnesses = build_witness_table_from_catalog(&device, &catalog);
    bad_overhead_witnesses.insert(
        CapabilityGrammarFamily::CudaCpAsync,
        FamilyWitness::PreservingTranslation {
            target: CapabilityGrammarFamily::SharedTileStaging,
            overhead_bound: TranslationOverheadBound::new(
                ExactRational::new(1, 2).unwrap(),
                ExactRational::ZERO,
            ),
        },
    );
    let bad_overhead_cert =
        certify_menu_completeness(&device, &catalog, &bad_overhead_witnesses);
    assert!(bad_overhead_cert
        .incomplete_report()
        .unwrap()
        .invalid_witnesses
        .iter()
        .any(|e| matches!(e, WitnessValidationError::InvalidTranslationOverhead { .. })));

    // 4. Dual bound strictly below incumbent upper bound (bound = 1 < U = 2) cannot exclude a family.
    let mut weak_dual_witnesses = build_witness_table_from_catalog(&device, &catalog);
    weak_dual_witnesses.insert(
        CapabilityGrammarFamily::SplitKDecomposition,
        FamilyWitness::DualLowerBoundExcluded {
            bound: ExactRational::from_int(1),
            witness: DualLowerBoundWitness {
                obligation_prices: vec![ExactRational::new(1, 4).unwrap(); 4],
                obligation_demands: vec![ExactRational::ONE; 4],
                resource_weights: vec![ExactRational::ONE],
                resource_capacities: vec![ExactRational::ONE],
                family_operations: vec![OperationServiceRow {
                    label: "quad".to_string(),
                    coverage: vec![ExactRational::ONE; 4],
                    service: vec![ExactRational::ONE],
                }],
                incumbent_upper_bound: ExactRational::from_int(2),
            },
        },
    );
    let weak_dual_cert = certify_menu_completeness(&device, &catalog, &weak_dual_witnesses);
    assert!(weak_dual_cert
        .incomplete_report()
        .unwrap()
        .invalid_witnesses
        .iter()
        .any(|e| matches!(
            e,
            WitnessValidationError::InvalidDualWitness {
                error: DualWitnessError::BoundBelowIncumbent { .. },
                ..
            }
        )));

    // 5. Real ProductionProviderId claiming coverage of a family it does not actually cover is rejected.
    let mut wrong_provider_witnesses: BTreeMap<_, _> =
        build_witness_table_from_catalog(&device, &catalog);
    wrong_provider_witnesses.insert(
        CapabilityGrammarFamily::CudaWarpMma,
        FamilyWitness::Reachable(ProductionProviderId::ContractExactSerial),
    );
    let wrong_provider_cert =
        certify_menu_completeness(&device, &catalog, &wrong_provider_witnesses);
    assert!(wrong_provider_cert
        .incomplete_report()
        .unwrap()
        .invalid_witnesses
        .iter()
        .any(|e| matches!(
            e,
            WitnessValidationError::ProviderDoesNotCoverFamily {
                family: CapabilityGrammarFamily::CudaWarpMma,
                provider_id: ProductionProviderId::ContractExactSerial,
            }
        )));
}

// ============================================================================
// 6. Paired-Q8 Binary-Row Exactness vs Unrestricted-Float Counterexample
// ============================================================================

#[test]
fn paired_q8_binary_row_exactness_and_unrestricted_float_collision() {
    // From `packed-provider-closure.md` §"Independent Q8 witness":
    // On binary F32 inputs with 16 signed bytes per half, `x0 + 4096*x1` is exact.
    for h in -2048i32..=2032i32 {
        for l in [-2048i32, -2047, -1, 0, 1, 2032] {
            let p = (l + 4096 * h) as f32;
            let high = ((p + 2048.0f32) / 4096.0f32).floor() as i32;
            let low = (p - 4096.0f32 * (high as f32)) as i32;
            assert_eq!(high, h);
            assert_eq!(low, l);
        }
    }

    // Unrestricted-float collision (`packed-provider-closure.md` line 121):
    // `f32(4096 * 16384 + 1) == f32(4096 * 16384 + 0)` loses the low row.
    let collided = (4096.0f32 * 16384.0f32) + 1.0f32;
    let zero_low = (4096.0f32 * 16384.0f32) + 0.0f32;
    assert_eq!(collided.to_bits(), zero_low.to_bits());
}

// ============================================================================
// Exact Cover Oracle (Production Rust Port of `provider_closure.py::cover()`)
// ============================================================================

/// One unit-cost action covering a bitmask of independent obligations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoverAction {
    pub label: String,
    pub mask: u32,
}

impl CoverAction {
    pub fn new(label: impl Into<String>, mask: u32) -> Self {
        Self {
            label: label.into(),
            mask,
        }
    }

    /// Convert this unit-cost bitmask action into an [`OperationServiceRow`]
    /// on a single unit-capacity server for `num_obligations` obligations.
    pub fn to_unit_server_row(&self, num_obligations: u8) -> OperationServiceRow {
        let coverage = (0..num_obligations)
            .map(|bit| {
                if (self.mask & (1u32 << bit)) != 0 {
                    ExactRational::ONE
                } else {
                    ExactRational::ZERO
                }
            })
            .collect();
        OperationServiceRow {
            label: self.label.clone(),
            coverage,
            service: vec![ExactRational::ONE],
        }
    }
}

/// Exact cover solution verifying ordered DP against exhaustive subset
/// enumeration on all `2^num_obligations` masks (`provider_closure.py::cover()`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactCoverSolution {
    pub num_obligations: u8,
    pub dp_min_ticks: Vec<Option<u32>>,
    pub exhaustive_min_ticks: Vec<Option<u32>>,
    pub full_cover_ticks: Option<u32>,
    pub uniform_dual_price: Option<ExactRational>,
    pub dual_lower_bound: Option<ExactRational>,
}

impl ExactCoverSolution {
    /// Build a [`DualLowerBoundWitness`] for the solved inventory on a unit server
    /// using the uniform dual price `y = 1 / max_i popcount(mask_i)` and `z = 1`.
    pub fn build_unit_server_dual_witness(
        &self,
        actions: &[CoverAction],
        incumbent_upper_bound: ExactRational,
    ) -> Option<DualLowerBoundWitness> {
        let y = self.uniform_dual_price?;
        let n = usize::from(self.num_obligations);
        Some(DualLowerBoundWitness {
            obligation_prices: vec![y; n],
            obligation_demands: vec![ExactRational::ONE; n],
            resource_weights: vec![ExactRational::ONE],
            resource_capacities: vec![ExactRational::ONE],
            family_operations: actions
                .iter()
                .map(|a| a.to_unit_server_row(self.num_obligations))
                .collect(),
            incumbent_upper_bound,
        })
    }
}

/// Solve the finite unit-server obligation cover problem by **both** ordered DP
/// and exhaustive subset enumeration, asserting exact agreement on every mask
/// (`provider_closure.py::cover()`).
///
/// # Panics
/// Panics if `num_obligations > 12`, `actions.len() > 20`, any action sets bits
/// outside `0..num_obligations`, or DP and exhaustive enumeration disagree.
pub fn solve_exact_cover(num_obligations: u8, actions: &[CoverAction]) -> ExactCoverSolution {
    assert!(
        num_obligations <= 12,
        "exact cover oracle supports at most 12 obligations"
    );
    assert!(
        actions.len() <= 20,
        "exhaustive subset oracle supports at most 20 actions"
    );
    let state_count = 1usize << num_obligations;
    let full_mask = (state_count - 1) as u32;
    for action in actions {
        assert!(
            action.mask & !full_mask == 0,
            "action '{}' mask {:#x} exceeds {num_obligations} obligations",
            action.label,
            action.mask
        );
    }

    // 1. Ordered dynamic programming over all 2^n masks.
    let mut dp: Vec<Option<u32>> = vec![None; state_count];
    dp[0] = Some(0);
    for before in 0..state_count {
        let Some(cost) = dp[before] else {
            continue;
        };
        let next_cost = cost + 1;
        for action in actions {
            let after = before | (action.mask as usize);
            dp[after] = Some(match dp[after] {
                Some(prev) => prev.min(next_cost),
                None => next_cost,
            });
        }
    }

    // 2. Independent exhaustive subset enumeration over all 2^|actions| subsets.
    let mut exhaustive: Vec<Option<u32>> = vec![None; state_count];
    let subset_count = 1usize << actions.len();
    for active_bits in 0..subset_count {
        let mut demand = 0usize;
        let mut count = 0u32;
        for (idx, action) in actions.iter().enumerate() {
            if (active_bits & (1usize << idx)) != 0 {
                demand |= action.mask as usize;
                count += 1;
            }
        }
        exhaustive[demand] = Some(match exhaustive[demand] {
            Some(prev) => prev.min(count),
            None => count,
        });
    }

    // Invariant: DP and exhaustive subset enumeration must agree on every mask.
    assert_eq!(
        dp, exhaustive,
        "ordered DP and exhaustive subset enumeration disagreed on exact cover"
    );

    let max_popcount = actions
        .iter()
        .map(|a| a.mask.count_ones())
        .max()
        .unwrap_or(0);
    let uniform_dual_price = if max_popcount > 0 {
        ExactRational::new(1, i128::from(max_popcount))
    } else {
        None
    };
    let dual_lower_bound = uniform_dual_price.and_then(|y| {
        ExactRational::from_int(i128::from(num_obligations)).checked_mul(y)
    });

    ExactCoverSolution {
        num_obligations,
        full_cover_ticks: dp[state_count - 1],
        dp_min_ticks: dp,
        exhaustive_min_ticks: exhaustive,
        uniform_dual_price,
        dual_lower_bound,
    }
}
