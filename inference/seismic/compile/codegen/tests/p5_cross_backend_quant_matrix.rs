//! Lane P1 + P5 + S2-finish verification suite:
//! - P1: Hopper `Warpgroup { warps: 4 }` (`sm_90a`) and Datacenter Blackwell
//!   `CtaGroup { ctas: 1 | 2 }` (`sm_100a`) strict capability gating + adversarial
//!   wrong-SM, invalid warp-count, invalid thread/split, and invalid alignment controls.
//! - P5: Dense->MXFP8 / paired-Q8 certified exclusions + paired-Q8 exactness vs
//!   IEEE-754 F32 collision control; `LoweringPolicy` typed search-space exposure;
//!   cross-backend (CUDA / Metal / Vulkan / CPU) Q4, Q8, NVFP4, MXFP8 contraction
//!   and ragged/mixed 3D MoE packet decoding with non-multiple tails.
//! - S2-finish: `ProgramIndex::build` deterministic source-order `CheckLayout::from_program`
//!   tie-breaking.

use std::collections::HashMap;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel, LoweringContext, LoweringPolicy, ProgramIndex,
    QuantAccumulationAdmission,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{validate_matrix_atom, PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget, SPIRV_MAGIC};
use seismic_codegen::PdlPolicy;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::RepresentationKind;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, CheckReason, ControlScopeId, LoopProgram, PureExpr, RegionValue,
    Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
    WorkDomainStatus,
};
use seismic_operand::recipe::{
    cuda_matrix_candidates, matrix_atom_scope_legal_for_dialect, paired_f32_carrier_is_exact,
    resolve_matrix_atom_views_with_exclusions, MatrixAtomViewExclusion,
};
use seismic_operand::{
    derive_recipes_for_device_spec_for_role, BindRequirement, CpuArchKind, DecodePlacement,
    DeviceCapabilities, DeviceSpec, DialectVersionFloor, ExecutableOperandRecipe, GroupFold,
    HardExecutionLimits, MatrixAddressMapping, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixOperandDemand, MatrixOperandLoaderConstraint,
    MatrixOperandRole, NarrowCode, OnChipHierarchySpec, OperandFormat,
    OperandView, PackedFloat, PhysicalIdentity, ReportedResidency, ResidencyLimits,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::planning::providers::contract_map::{
    SMEM_SLOT_PIPELINE_A_CODE, SMEM_SLOT_PIPELINE_B_CODE,
};
use seismic_schedule::scratch::{LocalTempAllocation, ParticipantKind};
use seismic_schedule::{
    build_kernel_sync_protocol, CtaSwizzlePolicy, DispatchGrid, EpilogueFusionPolicy,
    ExecutionMapping, InlineDequantStage, LaunchLocalSmemLayout, LogicalParticipantMap,
    PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph, ScheduledKernel,
    ScheduledNode, ScheduledNodeKind, StepNode, TileAsyncLoadKind, TilePipelineSpec,
    ValueResidency, WarpRoleSplit,
};

fn make_device_spec(
    tag: u8,
    subgroup: SubgroupContract,
    subgroup_ops: SubgroupOps,
    matrix_atoms: Vec<MatrixAtomSpec>,
    max_threads_per_cta: u32,
    max_smem_bytes_per_cta: u32,
    supports_in_dispatch_host_poll: bool,
    dialect_floor: DialectVersionFloor,
) -> DeviceSpec {
    let residency = match dialect_floor {
        DialectVersionFloor::CpuIsa { .. } => ResidencyLimits::Cpu,
        _ => ResidencyLimits::Reported(ReportedResidency {
            max_ctas_per_sm: 16,
            max_warps_per_sm: 64,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 256,
        }),
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([tag; 16]),
        DeviceCapabilities {
            subgroup,
            subgroup_ops,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                workgroup_16bit: true,
                workgroup_8bit: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                shader_fma_float32: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta,
            max_local_size: [max_threads_per_cta, max_threads_per_cta, 64.min(max_threads_per_cta)],
            residency,
            max_smem_bytes_per_cta,
            max_static_smem_bytes_per_cta: max_smem_bytes_per_cta.min(49_152),
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll,
            max_subgroups_per_cta: None,
        },
        dialect_floor,
        OnChipHierarchySpec::default(),
    )
    .expect("valid test DeviceSpec")
}

fn cuda_device(sm_arch: u16, ptx_major: u16, ptx_minor: u16, block_scaled: bool) -> DeviceSpec {
    make_device_spec(
        sm_arch as u8,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        cuda_matrix_candidates(sm_arch, sm_arch >= 80, block_scaled),
        1024,
        if matches!(sm_arch, 90 | 100 | 103) {
            227 * 1024
        } else {
            99 * 1024
        },
        true,
        DialectVersionFloor::CudaPtx {
            sm_arch,
            ptx_major,
            ptx_minor,
        },
    )
}

fn metal_device() -> DeviceSpec {
    make_device_spec(
        0xA9,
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
            MatrixLayoutTransparency::OpaqueCooperative,
        )],
        1024,
        32 * 1024,
        true,
        DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 3,
            msl_minor: 2,
        },
    )
}

fn vulkan_device() -> DeviceSpec {
    make_device_spec(
        0xB3,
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
        1024,
        48 * 1024,
        false,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
    )
}

fn cpu_device() -> DeviceSpec {
    make_device_spec(
        0xC1,
        SubgroupContract::NoSubgroup,
        SubgroupOps::NONE,
        Vec::new(),
        64,
        64 * 1024,
        true,
        DialectVersionFloor::CpuIsa {
            simd_lanes: 4,
            arch: CpuArchKind::Aarch64,
        },
    )
}

fn make_deterministic_stored_bytes(fmt: &OperandFormat, n: usize, k: usize, seed: u64) -> Vec<u8> {
    let total_bytes = match fmt.kind() {
        RepresentationKind::PackedRows(rl) => {
            rl.bytes(&[n as u64, k as u64]).expect("packed rows bytes") as usize
        }
        _ => {
            let bpe = fmt.elems_per_block() as usize;
            let bpb = fmt.bytes_per_block() as usize;
            n * k.div_ceil(bpe) * bpb
        }
    };
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_byte = || -> u8 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 56) as u8
    };
    // Keep bytes strictly in finite non-NaN/non-Inf range for FP4/FP8/F16 scales
    // (bit 7 clear -> NVFP4 UE4M3 bit-7 clear and positive finite F16/E8M0 scales).
    (0..total_bytes)
        .map(|_| (next_byte() & 0x3F) | 0x20)
        .collect()
}

fn validate_spirv_framing(words: &[u32]) {
    assert!(words.len() >= 5, "SPIR-V binary shorter than header");
    assert_eq!(words[0], SPIRV_MAGIC, "invalid SPIR-V magic");
    assert!(words[3] > 1, "invalid SPIR-V ID bound");
    assert_eq!(words[4], 0, "invalid SPIR-V schema");
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        assert!(wc >= 1 && i + wc <= words.len(), "malformed SPIR-V instruction at word {i}");
        i += wc;
    }
    assert_eq!(i, words.len());
}

// ============================================================================
// 1. P1: Hopper SM90 Warpgroup { warps: 4 } & Blackwell SM100 tcgen05 Gating
// ============================================================================

#[test]
fn p1_hopper_wgmma_and_blackwell_tcgen05_candidate_gating() {
    // SM < 90: strictly Subgroup dense atoms only.
    for sm in [70u16, 75, 80, 86, 89] {
        let atoms = cuda_matrix_candidates(sm, sm >= 80, true);
        assert!(!atoms.is_empty(), "sm_{sm} must have Subgroup candidates");
        let target = PtxTarget::from_sm_code(sm);
        for atom in &atoms {
            assert_eq!(atom.scope, MatrixAtomScope::Subgroup, "sm_{sm}: {atom:?}");
            assert!(!atom.is_block_scaled(), "sm_{sm} must not emit block-scaled: {atom:?}");
            validate_matrix_atom(target, atom)
                .unwrap_or_else(|e| panic!("sm_{sm} candidate failed PTX validation: {e}"));
        }
    }

    // SM90 (Hopper): emits Warpgroup { warps: 4 } (wgmma), ZERO CtaGroup, ZERO block-scaled.
    let sm90_atoms = cuda_matrix_candidates(90, true, true);
    let sm90_wg: Vec<_> = sm90_atoms
        .iter()
        .filter(|a| a.scope == MatrixAtomScope::Warpgroup { warps: 4 })
        .collect();
    assert!(!sm90_wg.is_empty(), "sm_90 must emit Warpgroup {{ warps: 4 }}");
    assert!(
        sm90_atoms
            .iter()
            .all(|a| !matches!(a.scope, MatrixAtomScope::CtaGroup { .. }) && !a.is_block_scaled()),
        "sm_90 must not emit CtaGroup or block-scaled atoms"
    );
    for atom in &sm90_atoms {
        validate_matrix_atom(PtxTarget::SM90, atom)
            .unwrap_or_else(|e| panic!("sm_90 candidate failed PTX validation: {e}"));
    }

    // SM100 & SM103 (Datacenter Blackwell): emits CtaGroup { ctas: 1 | 2 } (tcgen05, dense +
    // block-scaled), ZERO sm_90a-only Warpgroup { warps: 4 }.
    for sm in [100u16, 103] {
        let atoms = cuda_matrix_candidates(sm, true, true);
        assert!(atoms.iter().any(|a| a.scope == MatrixAtomScope::CtaGroup { ctas: 1 }));
        assert!(atoms.iter().any(|a| a.scope == MatrixAtomScope::CtaGroup { ctas: 2 }));
        assert!(atoms.iter().any(|a| {
            a.scope == MatrixAtomScope::CtaGroup { ctas: 2 } && a.a == MatrixElem::MxFp8 && a.is_block_scaled()
        }));
        assert!(
            atoms.iter().all(|a| !matches!(a.scope, MatrixAtomScope::Warpgroup { .. })),
            "sm_{sm} must not emit sm_90a-only Warpgroup"
        );
        let target = PtxTarget::from_sm_code(sm);
        for atom in &atoms {
            validate_matrix_atom(target, atom)
                .unwrap_or_else(|e| panic!("sm_{sm} candidate failed PTX validation: {e}"));
        }
    }

    // SM120 & SM121 (Consumer/Workstation Blackwell): Subgroup dense + block-scaled ONLY;
    // ZERO Warpgroup and ZERO CtaGroup.
    for sm in [120u16, 121] {
        let atoms = cuda_matrix_candidates(sm, true, true);
        assert!(atoms.iter().all(|a| a.scope == MatrixAtomScope::Subgroup));
        assert!(atoms.iter().any(|a| a.a == MatrixElem::NvFp4 && a.is_block_scaled()));
        assert!(atoms.iter().any(|a| a.a == MatrixElem::MxFp8 && a.is_block_scaled()));
        let target = PtxTarget::from_sm_code(sm);
        for atom in &atoms {
            validate_matrix_atom(target, atom)
                .unwrap_or_else(|e| panic!("sm_{sm} candidate failed PTX validation: {e}"));
        }
    }
}

#[test]
fn p1_adversarial_wrong_sm_alignment_and_split_rejection() {
    let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
    let mut wgmma_f16 = MatrixAtomSpec::new_dense(
        64,
        64,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixAtomScope::Warpgroup { warps: 4 },
        Some(32),
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    wgmma_f16.loader_a = Some(MatrixOperandLoaderConstraint {
        min_align_bytes: 16,
        pitch_multiple_bytes: 16,
        allowed_mappings: vec![MatrixAddressMapping::RowMajor {
            transpose_supported: false,
        }],
    });
    wgmma_f16.loader_b = Some(MatrixOperandLoaderConstraint {
        min_align_bytes: 16,
        pitch_multiple_bytes: 16,
        allowed_mappings: vec![MatrixAddressMapping::RowMajor {
            transpose_supported: false,
        }],
    });

    // 1. Operand-layer wrong-SM & wrong-warp-count rejection.
    let sm90_floor = DialectVersionFloor::CudaPtx {
        sm_arch: 90,
        ptx_major: 8,
        ptx_minor: 0,
    };
    assert!(matrix_atom_scope_legal_for_dialect(&wgmma_f16, sm90_floor));

    for bad_floor in [
        DialectVersionFloor::CudaPtx { sm_arch: 80, ptx_major: 8, ptx_minor: 0 },
        DialectVersionFloor::CudaPtx { sm_arch: 86, ptx_major: 8, ptx_minor: 0 },
        DialectVersionFloor::CudaPtx { sm_arch: 89, ptx_major: 8, ptx_minor: 4 },
        DialectVersionFloor::CudaPtx { sm_arch: 90, ptx_major: 7, ptx_minor: 8 },
        DialectVersionFloor::CudaPtx { sm_arch: 100, ptx_major: 8, ptx_minor: 6 },
        DialectVersionFloor::CudaPtx { sm_arch: 120, ptx_major: 8, ptx_minor: 7 },
        DialectVersionFloor::CudaPtx { sm_arch: 121, ptx_major: 8, ptx_minor: 8 },
        DialectVersionFloor::MetalMsl { gpu_family: 10, msl_major: 4, msl_minor: 0 },
        DialectVersionFloor::VulkanSpirv { api_major: 1, api_minor: 3, spirv_major: 1, spirv_minor: 6 },
        DialectVersionFloor::CpuIsa { simd_lanes: 8, arch: CpuArchKind::X86_64 },
    ] {
        assert!(!matrix_atom_scope_legal_for_dialect(&wgmma_f16, bad_floor));
        let res = resolve_matrix_atom_views_with_exclusions(
            &f16_fmt,
            &wgmma_f16,
            MatrixOperandRole::LhsA,
            bad_floor,
        );
        assert!(res.views.is_empty(), "wgmma must yield no views on {bad_floor:?}");
        assert_eq!(
            res.exclusions,
            vec![MatrixAtomViewExclusion::UnsupportedAtomScopeForDialect]
        );
        let bad_spec = make_device_spec(
            0xE1,
            if matches!(bad_floor, DialectVersionFloor::CpuIsa { .. }) {
                SubgroupContract::NoSubgroup
            } else {
                SubgroupContract::GuaranteedFixed(32)
            },
            if matches!(bad_floor, DialectVersionFloor::CpuIsa { .. }) {
                SubgroupOps::NONE
            } else {
                SubgroupOps::FULL
            },
            vec![wgmma_f16.clone()],
            1024,
            99 * 1024,
            true,
            bad_floor,
        );
        assert!(
            derive_recipes_for_device_spec_for_role(&f16_fmt, &bad_spec, None, MatrixOperandRole::LhsA)
                .is_empty(),
            "derive_recipes_for_device_spec_for_role must reject wgmma on {bad_floor:?}"
        );
    }

    // Invalid warp counts (2 or 8) rejected even on SM90.
    for bad_warps in [1u8, 2, 8] {
        let mut bad_wg = wgmma_f16.clone();
        bad_wg.scope = MatrixAtomScope::Warpgroup { warps: bad_warps };
        assert!(!matrix_atom_scope_legal_for_dialect(&bad_wg, sm90_floor));
        let res = resolve_matrix_atom_views_with_exclusions(
            &f16_fmt,
            &bad_wg,
            MatrixOperandRole::LhsA,
            sm90_floor,
        );
        assert!(res.views.is_empty());
        assert_eq!(
            res.exclusions,
            vec![MatrixAtomViewExclusion::UnsupportedAtomScopeForDialect]
        );
    }

    // 2. Invalid alignment, pitch, and transpose mapping rejection on SM90.
    let sm90_spec = make_device_spec(
        0x90,
        SubgroupContract::GuaranteedFixed(32),
        SubgroupOps::FULL,
        vec![wgmma_f16.clone()],
        1024,
        227 * 1024,
        true,
        sm90_floor,
    );
    let valid_demand = MatrixOperandDemand {
        a_align_bytes: 16,
        a_pitch_bytes: 32,
        a_mapping: MatrixAddressMapping::RowMajor { transpose_supported: false },
        b_align_bytes: 16,
        b_pitch_bytes: 32,
        b_mapping: MatrixAddressMapping::RowMajor { transpose_supported: false },
    };
    assert_eq!(
        derive_recipes_for_device_spec_for_role(
            &f16_fmt,
            &sm90_spec,
            Some(valid_demand),
            MatrixOperandRole::LhsA,
        )
        .len(),
        1
    );
    for bad_demand in [
        MatrixOperandDemand { a_align_bytes: 8, ..valid_demand },
        MatrixOperandDemand { b_pitch_bytes: 24, ..valid_demand },
        MatrixOperandDemand {
            a_mapping: MatrixAddressMapping::RowMajor { transpose_supported: true },
            ..valid_demand
        },
        MatrixOperandDemand {
            b_mapping: MatrixAddressMapping::ColumnMajor { transpose_supported: false },
            ..valid_demand
        },
    ] {
        assert!(
            derive_recipes_for_device_spec_for_role(
                &f16_fmt,
                &sm90_spec,
                Some(bad_demand),
                MatrixOperandRole::LhsA,
            )
            .is_empty(),
            "invalid loader demand {bad_demand:?} must fail closed"
        );
    }

    // 3. End-to-end PTX codegen lowering for SM90 WGMMA + wrong-SM & invalid warp-split / block-size negative controls.
    let build_wgmma_kernel = |block_threads: u32, warps_m: u32, warps_n: u32| -> (ScheduledKernel, LoweringContext) {
        let a_tensor = TensorId(0);
        let b_tensor = TensorId(1);
        let c_tensor = TensorId(2);
        let spec = MatrixAtomSpec::new_dense(
            64,
            64,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Warpgroup { warps: 4 },
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let f16_recipe = ExecutableOperandRecipe::try_new(
            f16_fmt.clone(),
            OperandView::DirectNative(MatrixElem::F16),
            None,
            DecodePlacement::SharedTile,
            Some(spec.clone()),
            None,
            Vec::new(),
            false,
        )
        .expect("valid F16 WGMMA recipe");
        let tp = TilePipelineSpec {
            mma: spec,
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            k_substeps: 2,
            stage_count: 2,
            register_buffered_copy: false,
            a_load: TileAsyncLoadKind::CpAsync16 {
                stage_bytes: 64 * 32 * 2,
                scale_stage_bytes: 0,
                scale_async: false,
            },
            b_load: TileAsyncLoadKind::CpAsync16 {
                stage_bytes: 64 * 32 * 2,
                scale_stage_bytes: 0,
                scale_async: false,
            },
            a_dequant: InlineDequantStage::None,
            b_dequant: InlineDequantStage::None,
            warp_split: WarpRoleSplit::Uniform { warps_m, warps_n },
            cta_swizzle: CtaSwizzlePolicy::None,
            smem_layout: LaunchLocalSmemLayout {
                total_smem_bytes: 16 * 1024,
                allocations: vec![
                    LocalTempAllocation {
                        id: SMEM_SLOT_PIPELINE_A_CODE.to_string(),
                        byte_offset: 0,
                        byte_len: 64 * 32 * 2 * 2,
                        align_bytes: 128,
                        participant: ParticipantKind::CrossLaneCollective,
                    },
                    LocalTempAllocation {
                        id: SMEM_SLOT_PIPELINE_B_CODE.to_string(),
                        byte_offset: 64 * 32 * 2 * 2,
                        byte_len: 64 * 32 * 2 * 2,
                        align_bytes: 128,
                        participant: ParticipantKind::CrossLaneCollective,
                    },
                ],
            },
            a_swizzle: None,
            b_swizzle: None,
            epilogue: EpilogueFusionPolicy::DirectStoreMasked,
            cpu_reg_tile: None,
        };
        let node = ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: Vec::new(),
                recipes: vec![(a_tensor, f16_recipe.clone()), (b_tensor, f16_recipe)],
                tile_m: 64,
                tile_n: 64,
                tile_k: 32,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(c_tensor),
                consumers: Vec::new(),
            }],
        };
        let program = LoopProgram {
            source_hash: 0x90A0_0001,
            precision: PrecisionContract::default_fidelity_margin(),
            params: Vec::new(),
            tensors: Vec::new(),
            use_edges: Vec::new(),
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(c_tensor),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let graph = ScheduledGraph { nodes: vec![node] };
        let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
        let block = [block_threads, 1, 1];
        let budget = ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 32 * 1024,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        let target = cuda_device(90, 8, 0, false);
        let sync_protocol =
            build_kernel_sync_protocol(&graph, block, budget, &target, Some(&tp), None);
        let coord_map = LogicalParticipantMap::from_scheduled_graph(
            &graph,
            grid.clone(),
            block,
            32,
            None,
        )
        .to_coordinate_map();
        let mut builder = PlanBuilder::new(&program, target);
        builder
            .push_kernel_with_pipeline(
                graph,
                grid,
                block,
                budget,
                None,
                sync_protocol,
                None,
                coord_map,
                Some(tp),
            )
            .expect("push_kernel");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain { treewidth: 1, states: 1 })
            .expect("finish");
        let kernel = match artifact.step_graph().nodes().first().unwrap() {
            StepNode::Kernel(k) => k.clone(),
            _ => panic!("expected kernel"),
        };

        let mut ctx = LoweringContext::default();
        for (i, t) in [a_tensor, b_tensor, c_tensor].into_iter().enumerate() {
            ctx.abi.tensor_ordinals.insert(t, i);
            ctx.abi.tensor_extents.insert(t, vec![SymExpr::Const(64), SymExpr::Const(64)]);
        }
        ctx.abi.tensor_elem_bytes.insert(a_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(b_tensor, 2);
        ctx.abi.tensor_elem_bytes.insert(c_tensor, 4);
        ctx.abi.tensor_dtypes.insert(a_tensor, DType::F16);
        ctx.abi.tensor_dtypes.insert(b_tensor, DType::F16);
        ctx.abi.tensor_dtypes.insert(c_tensor, DType::F32);
        (kernel, ctx)
    };

    // Valid SM90 WGMMA lowering succeeds and emits sm_90a wgmma.mma_async.
    let (ok_kernel, ok_ctx) = build_wgmma_kernel(128, 1, 1);
    let sm90_emit = PtxEmitter::new(PtxTarget::SM90, "p1_sm90_wgmma", ok_ctx.direct_launch_abi());
    lower_scheduled_kernel(&sm90_emit, &ok_kernel, &ok_ctx)
        .expect("SM90 valid WGMMA kernel must lower cleanly");
    let ptx = sm90_emit.try_finish_module().expect("valid PTX").ptx;
    assert!(ptx.contains(".target sm_90a\n"), "{ptx}");
    assert!(ptx.contains("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "), "{ptx}");

    // Wrong-SM negative control: SM86, SM89, SM100, SM120, SM121 MUST reject WGMMA fail-closed.
    for bad_target in [
        PtxTarget::SM86,
        PtxTarget::SM89,
        PtxTarget::SM100,
        PtxTarget::SM120,
        PtxTarget::SM121,
    ] {
        let emit = PtxEmitter::new(bad_target, "p1_wgmma_bad_sm", ok_ctx.direct_launch_abi());
        let err = lower_scheduled_kernel(&emit, &ok_kernel, &ok_ctx)
            .expect_err("wgmma must fail closed on non-sm_90 target");
        assert!(err.contains("sm_90a-only"), "target={bad_target:?}, err={err}");
    }

    // Invalid block_threads (64, 192: not a positive multiple of 128) rejected even on SM90.
    for bad_threads in [64u32, 192] {
        let (bad_k, bad_ctx) = build_wgmma_kernel(bad_threads, 1, 1);
        let emit = PtxEmitter::new(PtxTarget::SM90, "p1_wgmma_bad_threads", bad_ctx.direct_launch_abi());
        let err = lower_scheduled_kernel(&emit, &bad_k, &bad_ctx)
            .expect_err("non-128-multiple block_threads must fail closed for WGMMA");
        assert!(err.contains("multiple of 128"), "threads={bad_threads}, err={err}");
    }

    // Invalid warp_split (2x2 = 4 warpgroups requested on 128 threads = 1 warpgroup) rejected even on SM90.
    let (bad_split_k, bad_split_ctx) = build_wgmma_kernel(128, 2, 2);
    let emit = PtxEmitter::new(
        PtxTarget::SM90,
        "p1_wgmma_bad_split",
        bad_split_ctx.direct_launch_abi(),
    );
    let err = lower_scheduled_kernel(&emit, &bad_split_k, &bad_split_ctx)
        .expect_err("mismatched warp_split must fail closed for WGMMA");
    assert!(err.contains("warp_split"), "err={err}");
}

// ============================================================================
// 2. P5: Dense->MXFP8, Paired-Q8 Certified Exclusions & Collision Control
// ============================================================================

#[test]
fn p5_dense_to_mxfp8_and_paired_q8_certified_exclusions_and_collision_control() {
    let sm120 = DialectVersionFloor::CudaPtx {
        sm_arch: 120,
        ptx_major: 8,
        ptx_minor: 7,
    };
    let metal = DialectVersionFloor::MetalMsl {
        gpu_family: 9,
        msl_major: 3,
        msl_minor: 2,
    };
    let atoms = cuda_matrix_candidates(120, true, true);
    let mx8 = atoms.iter().find(|a| a.a == MatrixElem::MxFp8).unwrap();
    let mx4 = atoms.iter().find(|a| a.a == MatrixElem::MxFp4).unwrap();
    let nv4 = atoms.iter().find(|a| a.a == MatrixElem::NvFp4).unwrap();

    let fmt = |name| OperandFormat::from_registry_name(name).unwrap();

    // Dense -> MXFP8 / MXFP4 fails closed with explicit exclusion certificates on both sides.
    for dense in ["f16", "bf16", "f32"] {
        for role in [MatrixOperandRole::LhsA, MatrixOperandRole::RhsB] {
            let res8 = resolve_matrix_atom_views_with_exclusions(&fmt(dense), mx8, role, sm120);
            assert!(res8.views.is_empty());
            assert_eq!(
                res8.exclusions,
                vec![MatrixAtomViewExclusion::DenseToMxFp8RequiresPreQuantizedSource]
            );
            let res4 = resolve_matrix_atom_views_with_exclusions(&fmt(dense), mx4, role, sm120);
            assert!(res4.views.is_empty());
            assert_eq!(
                res4.exclusions,
                vec![MatrixAtomViewExclusion::DenseToMxFp4RequiresPreQuantizedSource]
            );
        }
    }

    // Stored pre-quantized MXFP8 (`mxfp8g32@mma16`) succeeds directly on both sides with zero exclusions.
    for role in [MatrixOperandRole::LhsA, MatrixOperandRole::RhsB] {
        let res = resolve_matrix_atom_views_with_exclusions(&fmt("mxfp8g32@mma16"), mx8, role, sm120);
        assert_eq!(
            res.views,
            vec![(OperandView::DirectNative(MatrixElem::MxFp8), DecodePlacement::SharedTile, vec![])]
        );
        assert!(res.exclusions.is_empty());
    }

    // Stored NVFP4 (`nvfp4g16a4@mma16`) attaches mandatory NvFp4ScaleBit7Clear; online dense F16 LHS
    // succeeds while BF16 LHS and F16 RHS certify DenseToNvFp4ContractMismatch.
    let nv_stored = resolve_matrix_atom_views_with_exclusions(
        &fmt("nvfp4g16a4@mma16"),
        nv4,
        MatrixOperandRole::RhsB,
        sm120,
    );
    assert_eq!(
        nv_stored.views,
        vec![(
            OperandView::DirectNative(MatrixElem::NvFp4),
            DecodePlacement::SharedTile,
            vec![BindRequirement::NvFp4ScaleBit7Clear],
        )]
    );
    let nv_lhs_ok =
        resolve_matrix_atom_views_with_exclusions(&fmt("f16"), nv4, MatrixOperandRole::LhsA, sm120);
    assert_eq!(
        nv_lhs_ok.views,
        vec![(OperandView::QuantizeActivationNvFp4, DecodePlacement::SharedTile, vec![])]
    );
    for (bad_fmt, bad_role) in [
        ("bf16", MatrixOperandRole::LhsA),
        ("f16", MatrixOperandRole::RhsB),
    ] {
        let bad = resolve_matrix_atom_views_with_exclusions(&fmt(bad_fmt), nv4, bad_role, sm120);
        assert!(bad.views.is_empty());
        assert_eq!(
            bad.exclusions,
            vec![MatrixAtomViewExclusion::DenseToNvFp4ContractMismatch]
        );
    }

    // Paired-Q8 on F32 float-container carrier records explicit exclusion certificate.
    let f32_atom = MatrixAtomSpec::new_dense(
        8,
        8,
        8,
        MatrixElem::F32,
        MatrixElem::F32,
        MatrixElem::F32,
        MatrixAtomScope::Subgroup,
        Some(32),
        MatrixLayoutTransparency::OpaqueCooperative,
    );
    for q8_name in ["q8g32s@mma16", "gguf_q8_0"] {
        let res = resolve_matrix_atom_views_with_exclusions(
            &fmt(q8_name),
            &f32_atom,
            MatrixOperandRole::RhsB,
            metal,
        );
        assert_eq!(
            res.views,
            vec![(OperandView::ScalarDecoded(DType::F32), DecodePlacement::SharedTile, vec![])]
        );
        assert_eq!(
            res.exclusions,
            vec![MatrixAtomViewExclusion::PairedQ8RequiresCertifiedPartnerBounds {
                carrier: DType::F32,
                shift_bits: 12,
            }]
        );
    }

    // Adversarial paired-Q8 exactness vs float-carrier collision proof:
    // Every bounded integer pair in [-128, 127]^2 is bit-exact at shift_bits = 12 (4096.0).
    for low in -128i16..=127 {
        for high in [-128i16, -64, -1, 0, 1, 64, 127] {
            assert!(
                paired_f32_carrier_is_exact(f32::from(low), f32::from(high), 12),
                "bounded Q8 pair ({low}, {high}) must round-trip bit-exactly"
            );
        }
    }
    // Unrestricted finite F16 inputs collide in IEEE-754 F32 mantissa precision!
    assert!(!paired_f32_carrier_is_exact(1.0, 16_384.0, 12));
    assert!(!paired_f32_carrier_is_exact(2f32.powi(-14), 1.0, 12));
    assert!(!paired_f32_carrier_is_exact(f32::NAN, 1.0, 12));
}

// ============================================================================
// 3. P5: LoweringPolicy Degrees of Freedom Exposure & Negative Controls
// ============================================================================

#[test]
fn p5_lowering_policy_device_validation_and_negative_controls() {
    let default_prec = PrecisionContract::default_fidelity_margin();
    let exact_prec = PrecisionContract::Exact;

    // SM120 / SM90: direct construction + explicit feature overrides validate cleanly.
    for sm in [90u16, 120] {
        let dev = cuda_device(sm, 8, if sm == 90 { 0 } else { 7 }, sm == 120);
        let base = LoweringPolicy::for_device(default_prec.clone(), &dev, Some(128))
            .expect("valid baseline SM90/SM120 policy");
        assert_eq!(base.prefill_head_dim, Some(128));
        assert_eq!(base.quant_accum_admission, QuantAccumulationAdmission::WideF32);
        base.clone()
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8)
            .with_pdl_policy(PdlPolicy::for_waves(1))
            .with_tma_warp_spec(true)
            .with_persistent_sm_count(Some(170))
            .unwrap()
            .validate_for_device(&dev)
            .expect("SM90/SM120 supports PDL, TMA warp-spec, persistent SM, and i8 quant");
        base.clone()
            .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: 4.0 })
            .validate_for_device(&dev)
            .expect("SM90/SM120 supports ProvenF16x2");

        // Exact precision rejects non-WideF32 quantized accumulation.
        let exact_pol = LoweringPolicy::for_device(exact_prec.clone(), &dev, None)
            .expect("exact policy");
        assert_eq!(exact_pol.quant_accum_admission, QuantAccumulationAdmission::WideF32);
        assert!(exact_pol
            .clone()
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8)
            .validate_for_device(&dev)
            .is_err());
        assert!(exact_pol
            .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: 4.0 })
            .validate_for_device(&dev)
            .is_err());
    }

    // SM86: PDL and TMA warp-spec fail closed.
    let sm86 = cuda_device(86, 8, 0, false);
    let sm86_base = LoweringPolicy::for_device(default_prec.clone(), &sm86, None)
        .expect("sm86 baseline");
    assert!(!sm86_base.pdl_policy.should_emit() && !sm86_base.use_tma_warp_spec);
    assert!(LoweringPolicy::default()
        .with_pdl_policy(PdlPolicy::for_waves(1))
        .validate_for_device(&sm86)
        .is_err());
    assert!(LoweringPolicy::default()
        .with_tma_warp_spec(true)
        .validate_for_device(&sm86)
        .is_err());

    // Metal & Vulkan: PDL and TMA warp-spec fail closed; host-poll fails on Vulkan (supports=false).
    let metal = metal_device();
    let vulkan = vulkan_device();
    for dev in [&metal, &vulkan] {
        let base = LoweringPolicy::for_device(default_prec.clone(), dev, None)
            .expect("gpu baseline");
        assert!(!base.pdl_policy.should_emit() && !base.use_tma_warp_spec);
        assert!(LoweringPolicy::default()
            .with_tma_warp_spec(true)
            .validate_for_device(dev)
            .is_err());
        assert!(LoweringPolicy::default()
            .with_pdl_policy(PdlPolicy::for_waves(1))
            .validate_for_device(dev)
            .is_err());
    }
    assert!(LoweringPolicy::default()
        .with_in_dispatch_host_poll(true)
        .validate_for_device(&vulkan)
        .is_err());

    // CPU: PDL, TMA warp-spec, and persistent_sm_count fail closed.
    let cpu = cpu_device();
    let cpu_base = LoweringPolicy::for_device(default_prec.clone(), &cpu, None)
        .expect("cpu baseline");
    assert!(cpu_base.persistent_sm_count.is_none());
    assert!(LoweringPolicy::default()
        .with_persistent_sm_count(Some(16))
        .unwrap()
        .validate_for_device(&cpu)
        .is_err());

    // Invalid scalar bounds fail closed immediately.
    assert!(LoweringPolicy::default().with_persistent_sm_count(Some(0)).is_err());
    assert!(LoweringPolicy::default().with_prefill_head_dim(Some(0)).is_err());
    assert!(LoweringPolicy::for_device(default_prec.clone(), &sm86, Some(0)).is_err());
    assert!(LoweringPolicy::default()
        .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: f32::NAN })
        .validate_for_device(&sm86)
        .is_err());
    assert!(LoweringPolicy::default()
        .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: -0.5 })
        .validate_for_device(&sm86)
        .is_err());
    assert!(LoweringPolicy::default()
        .with_precision(exact_prec)
        .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8)
        .validate_for_device(&sm86)
        .is_err());
}

// ============================================================================
// 4. S2-finish: ProgramIndex::build Uses Deterministic CheckLayout::from_program
// ============================================================================

#[test]
fn s2_program_index_preserves_deterministic_source_order_check_layout() {
    // Place check with LARGER code (StmtId 99) BEFORE check with SMALLER code (StmtId 5)
    // inside the same parallel loop. Both fail at identical coordinate (i = 2):
    // source execution order MUST break the tie in favor of `first_code` (99 << 8 | Index),
    // NOT `second_code` (5 << 8 | Range).
    let ax_i = AxisId(0);
    let first_code = (99u32 << 8) | (CheckReason::Index as u32);
    let second_code = (5u32 << 8) | (CheckReason::Range as u32);

    let loop_body = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts: vec![
            (
                StmtId(99),
                Stmt::Check {
                    cond: PureExpr::Const(ReferenceScalar::Bool(false)),
                    code: first_code,
                },
            ),
            (
                StmtId(5),
                Stmt::Check {
                    cond: PureExpr::Const(ReferenceScalar::Bool(false)),
                    code: second_code,
                },
            ),
        ],
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    let program = LoopProgram {
        source_hash: 0x52_0001,
        precision: PrecisionContract::default_fidelity_margin(),
        params: Vec::new(),
        tensors: Vec::new(),
        use_edges: Vec::new(),
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![(
                StmtId(1),
                Stmt::For {
                    axis: ax_i,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(8),
                    step: SymExpr::Const(1),
                    parallel: true,
                    carries: Vec::new(),
                    body: loop_body,
                    domain: WorkDomainId(0),
                },
            )],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Parallel,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let index = ProgramIndex::build(&program);
    let layout = index.checks();
    assert_eq!(layout.stride(), 0);
    let (first_slot, first_axes) = layout.site(first_code);
    let (second_slot, second_axes) = layout.site(second_code);
    assert_eq!(first_axes, &[(0, 8)]);
    assert_eq!(second_axes, &[(0, 8)]);

    // Both sites report failing at coordinate i = 2.
    let mut header = vec![0u32; layout.header_words()];
    header[first_slot as usize] = !2u32;
    header[second_slot as usize] = !2u32;
    assert_eq!(
        layout.first(&header, &[]),
        Some((first_code, vec![2])),
        "ProgramIndex::build must tie-break checks by source execution order via CheckLayout::from_program"
    );
}

// ============================================================================
// 5. P5: Cross-Backend Quant Matrix (Q4, Q8, NVFP4, MXFP8) + Ragged MoE Tails
// ============================================================================

fn build_quantized_contraction_kernel(
    fmt: &OperandFormat,
    view: OperandView,
    m: usize,
    n: usize,
    k: usize,
    gpu_block_x: u32,
    for_cpu: bool,
) -> (ScheduledKernel, LoweringContext) {
    let t_x = TensorId(0);
    let t_w = TensorId(1);
    let t_y = TensorId(2);
    let planes = fmt.planes().expect("quantized format planes");
    let fold = GroupFold {
        group_elems: u32::from(planes.group_elems),
        has_min_bias: matches!(
            planes.scale_layout,
            seismic_operand::ScaleLayout::SuperF16Packed4ScaleMin { .. }
                | seismic_operand::ScaleLayout::SuperF16Packed6ScaleMin { .. }
                | seismic_operand::ScaleLayout::DirectF16 { bias_offset: Some(_), .. }
        ),
        has_external_tensor_scale: matches!(
            planes.code_semantics,
            seismic_operand::CodeSemantics::FloatE2M1
        ) && matches!(
            planes.scale_layout,
            seismic_operand::ScaleLayout::DirectUe4m3 { .. }
        ),
    };
    let recipe = ExecutableOperandRecipe::try_new(
        fmt.clone(),
        view,
        Some(fold),
        DecodePlacement::InRegister,
        None,
        None,
        Vec::new(),
        false,
    )
    .expect("valid quantized contraction recipe");

    let a_recipe = ExecutableOperandRecipe::try_new(
        OperandFormat::from_registry_name("f32").expect("f32"),
        OperandView::ScalarDecoded(DType::F32),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        Vec::new(),
        false,
    )
    .expect("valid dense activation recipe");

    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::Contract {
            contract_map: None,
            stmts: Vec::new(),
            recipes: vec![(t_x, a_recipe), (t_w, recipe)],
            tile_m: 1,
            tile_n: 4,
            tile_k: 64,
            stages: 1,
            use_cp_async: false,
            streaming_loads: true,
            smem_swizzle: None,
        },
        mapping: if for_cpu {
            ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: 4,
            }
        } else {
            ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            }
        },
        outputs: vec![ResultEdge {
            val: ValId(0),
            residency: ValueResidency::Global(t_y),
            consumers: Vec::new(),
        }],
    };
    let program = LoopProgram {
        source_hash: 0x0005_C0DE,
        precision: PrecisionContract::default_fidelity_margin(),
        params: Vec::new(),
        tensors: Vec::new(),
        use_edges: Vec::new(),
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: Vec::new(),
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(t_y),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let target = if for_cpu {
        cpu_device()
    } else {
        cuda_device(86, 8, 0, false)
    };
    let block_x = if for_cpu { 1 } else { gpu_block_x };
    let grid_x = if for_cpu {
        n as i64
    } else {
        (n as i64 + 3) / 4
    };
    let mut builder = PlanBuilder::new(&program, target);
    builder
        .push_kernel(
            ScheduledGraph { nodes: vec![node] },
            DispatchGrid::Direct([SymExpr::Const(grid_x), SymExpr::Const(m as i64), SymExpr::Const(1)]),
            [block_x, 1, 1],
            ResourceBudget {
                regs_per_thread: 64,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: if for_cpu { None } else { Some(32) },
            },
        )
        .expect("push_kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain { treewidth: 1, states: 1 })
        .expect("finish");
    let kernel = match artifact.step_graph().nodes().first().unwrap() {
        StepNode::Kernel(k) => k.clone(),
        _ => panic!("expected kernel"),
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = HashMap::from([(t_x, 0), (t_w, 1), (t_y, 2)]);
    ctx.abi.tensor_dtypes = HashMap::from([(t_x, DType::F32), (t_y, DType::F32)]);
    ctx.abi.tensor_elem_bytes = HashMap::from([(t_x, 4), (t_y, 4)]);
    ctx.abi.tensor_formats.insert(t_w, fmt.clone());
    ctx.abi.tensor_extents.insert(t_x, vec![SymExpr::Const(m as i64), SymExpr::Const(k as i64)]);
    ctx.abi.tensor_extents.insert(t_w, vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
    ctx.abi.tensor_extents.insert(t_y, vec![SymExpr::Const(m as i64), SymExpr::Const(n as i64)]);
    ctx.abi.m_extent = Some(m as u32);
    ctx.abi.n_extent = Some(n as u32);
    ctx.abi.k_extent = Some(k as u32);
    (kernel, ctx)
}

fn build_ragged_moe_3d_packet_decode_kernel(
    fmt: &OperandFormat,
    e: usize,
    n: usize,
    k: usize,
    for_cpu: bool,
) -> (ScheduledKernel, LoweringContext) {
    let ax_e = AxisId(0);
    let ax_n = AxisId(1);
    let ax_k = AxisId(2);
    let t_w = TensorId(0);
    let t_y = TensorId(1);
    let v_loaded = ValId(0);

    let s_load = StmtId(0);
    let s_store = StmtId(1);
    let s_for_k = StmtId(2);
    let s_for_n = StmtId(3);
    let s_for_e = StmtId(4);

    let inner_k = Block {
        scope: ControlScopeId(3),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts: vec![
            (
                s_load,
                Stmt::Load {
                    dst: v_loaded,
                    tensor: t_w,
                    indices: vec![
                        PureExpr::Axis(ax_e),
                        PureExpr::Axis(ax_n),
                        PureExpr::Axis(ax_k),
                    ],
                    dtype: DType::F32,
                    scope: ControlScopeId(3),
                    component: None,
                },
            ),
            (
                s_store,
                Stmt::Store {
                    tensor: t_y,
                    indices: vec![
                        PureExpr::Axis(ax_e),
                        PureExpr::Axis(ax_n),
                        PureExpr::Axis(ax_k),
                    ],
                    value: PureExpr::Val(v_loaded),
                    scope: ControlScopeId(3),
                },
            ),
        ],
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    let for_k = Stmt::For {
        axis: ax_k,
        start: SymExpr::Const(0),
        end: SymExpr::Const(k as i64),
        step: SymExpr::Const(1),
        parallel: false,
        carries: Vec::new(),
        body: inner_k,
        domain: WorkDomainId(0),
    };
    let for_n = Stmt::For {
        axis: ax_n,
        start: SymExpr::Const(0),
        end: SymExpr::Const(n as i64),
        step: SymExpr::Const(1),
        parallel: true,
        carries: Vec::new(),
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![(s_for_k, for_k)],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        domain: WorkDomainId(0),
    };
    let for_e = Stmt::For {
        axis: ax_e,
        start: SymExpr::Const(0),
        end: SymExpr::Const(e as i64),
        step: SymExpr::Const(1),
        parallel: true,
        carries: Vec::new(),
        body: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![(s_for_n, for_n)],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        domain: WorkDomainId(0),
    };
    let program = LoopProgram {
        source_hash: 0x3D_000E,
        precision: PrecisionContract::default_fidelity_margin(),
        params: Vec::new(),
        tensors: Vec::new(),
        use_edges: Vec::new(),
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![(s_for_e, for_e)],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(t_y),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let block_x = if for_cpu { 4 } else { 32 };
    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![s_for_e],
            parallel_output_axes: vec![ax_e.0, ax_n.0],
        },
        mapping: if for_cpu {
            ExecutionMapping::CpuSimd {
                worker_axis: 0,
                simd_axis: 1,
                simd_lanes: 4,
            }
        } else {
            ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            }
        },
        outputs: Vec::new(),
    };
    let target = if for_cpu {
        cpu_device()
    } else {
        cuda_device(86, 8, 0, false)
    };
    let mut builder = PlanBuilder::new(&program, target);
    builder
        .push_kernel(
            ScheduledGraph { nodes: vec![node] },
            DispatchGrid::Direct([SymExpr::Const(e as i64), SymExpr::Const(1), SymExpr::Const(1)]),
            [block_x, 1, 1],
            ResourceBudget {
                regs_per_thread: 48,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: if for_cpu { None } else { Some(32) },
            },
        )
        .expect("push_kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain { treewidth: 1, states: 1 })
        .expect("finish");
    let kernel = match artifact.step_graph().nodes().first().unwrap() {
        StepNode::Kernel(k) => k.clone(),
        _ => panic!("expected kernel"),
    };

    let mut ctx = LoweringContext::default().with_program(&program);
    ctx.abi.tensor_ordinals.insert(t_w, 0);
    ctx.abi.tensor_ordinals.insert(t_y, 1);
    ctx.abi.tensor_formats.insert(t_w, fmt.clone());
    ctx.abi.tensor_dtypes.insert(t_y, DType::F32);
    ctx.abi.tensor_elem_bytes.insert(t_y, 4);
    ctx.abi.tensor_extents.insert(
        t_w,
        vec![SymExpr::Const(e as i64), SymExpr::Const(n as i64), SymExpr::Const(k as i64)],
    );
    ctx.abi.tensor_extents.insert(
        t_y,
        vec![SymExpr::Const(e as i64), SymExpr::Const(n as i64), SymExpr::Const(k as i64)],
    );
    ctx.abi.tensor_strides.insert(
        t_y,
        vec![SymExpr::Const((n * k) as i64), SymExpr::Const(k as i64), SymExpr::Const(1)],
    );
    (kernel, ctx)
}

#[test]
fn p5_cross_backend_quant_matrix_q4_q8_nvfp4_mxfp8_and_ragged_moe_tails() {
    // 1. Cross-backend quantized contraction matrix:
    //    Q4 (`q4k@mma16`), Q8 (`q8g32s@mma16`), NVFP4 (`nvfp4g16@mma16`), MXFP8 (`mxfp8g32@mma16`)
    //    with non-tile-multiple tail dimensions (M = 3, N = 19 crossing 16-row packets, K = 256).
    let matrix_cases: &[(&str, OperandView)] = &[
        (
            "q4k@mma16",
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400_6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
        ),
        (
            "q8g32s@mma16",
            OperandView::NativeUnpack {
                from: NarrowCode::S8,
                to: PackedFloat::F16x2,
            },
        ),
        (
            "nvfp4g16@mma16",
            OperandView::NativeUnpack {
                from: NarrowCode::E2M1,
                to: PackedFloat::F16x2,
            },
        ),
        (
            "mxfp8g32@mma16",
            OperandView::NativeUnpack {
                from: NarrowCode::E4M3,
                to: PackedFloat::F16x2,
            },
        ),
    ];

    let (m, n, k) = (3usize, 19usize, 256usize);
    for (idx, &(fmt_name, view)) in matrix_cases.iter().enumerate() {
        let fmt = OperandFormat::from_registry_name(fmt_name)
            .unwrap_or_else(|e| panic!("format {fmt_name}: {e}"));
        let (gpu_kernel, gpu_ctx) = build_quantized_contraction_kernel(&fmt, view, m, n, k, 128, false);
        let abi = gpu_ctx.direct_launch_abi();

        // CUDA (SM86 and SM120)
        for (target, expected_tgt) in [
            (PtxTarget::SM86, ".target sm_86\n"),
            (PtxTarget::SM120, ".target sm_120"),
        ] {
            let ptx_emit = PtxEmitter::new(target, format!("p5_cuda_{idx}"), abi);
            lower_scheduled_kernel(&ptx_emit, &gpu_kernel, &gpu_ctx)
                .unwrap_or_else(|e| panic!("CUDA {target:?} lowering failed for {fmt_name}: {e}"));
            let ptx = ptx_emit
                .try_finish_module()
                .unwrap_or_else(|e| panic!("CUDA {target:?} PTX finish failed for {fmt_name}: {e}"))
                .ptx;
            assert!(ptx.contains(expected_tgt), "{fmt_name} on {target:?}:\n{ptx}");
        }

        // Metal (MSL 3.2)
        let msl_emit = MslEmitter::new(MslVersion::Metal3_2, format!("p5_msl_{idx}"), abi);
        lower_scheduled_kernel(&msl_emit, &gpu_kernel, &gpu_ctx)
            .unwrap_or_else(|e| panic!("Metal lowering failed for {fmt_name}: {e}"));
        let msl = msl_emit
            .try_finish()
            .unwrap_or_else(|e| panic!("Metal finish failed for {fmt_name}: {e}"));
        assert!(msl.contains("kernel void"), "{fmt_name} MSL:\n{msl}");

        // Vulkan (SPIR-V 1.6)
        let spv_emit = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), format!("p5_spv_{idx}"), abi);
        lower_scheduled_kernel(&spv_emit, &gpu_kernel, &gpu_ctx)
            .unwrap_or_else(|e| panic!("Vulkan lowering failed for {fmt_name}: {e}"));
        let spv = spv_emit
            .try_finish()
            .unwrap_or_else(|e| panic!("Vulkan finish failed for {fmt_name}: {e}"));
        validate_spirv_framing(&spv.words);

        // CPU lowering + live execution numerical parity against OperandFormat::decode_stored_from_planes
        let (cpu_kernel, cpu_ctx) = build_quantized_contraction_kernel(&fmt, view, m, n, k, 1, true);
        let cpu_emit = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, format!("p5_cpu_{idx}"));
        lower_scheduled_kernel(&cpu_emit, &cpu_kernel, &cpu_ctx)
            .unwrap_or_else(|e| panic!("CPU lowering failed for {fmt_name}: {e}"));

        let w_bytes = make_deterministic_stored_bytes(&fmt, n, k, 0x5000 + idx as u64);
        let mut w_ref = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
            .unwrap_or_else(|e| panic!("reference decode failed for {fmt_name}: {e}"));

        let x_f32: Vec<f32> = (0..(m * k))
            .map(|i| (((i * 17 + idx * 7) % 19) as f32 - 9.0) * 0.0625)
            .collect();
        let x_bytes: Vec<u8> = x_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, x_bytes);
        mem.set_bytes(1, w_bytes);
        mem.set_bytes(2, vec![0xA5u8; m * n * 4]);

        for row_m in 0..m {
            for col_n in 0..n {
                let params = CpuExecParams {
                    ctaid: [col_n as u32, row_m as u32, 0],
                    ..Default::default()
                };
                cpu_emit.execute(&mut mem, &params).unwrap_or_else(|e| {
                    panic!("CPU execute failed for {fmt_name} (m={row_m}, n={col_n}): {e}")
                });
            }
        }
        let got_y: Vec<f32> = mem
            .bytes(2)
            .expect("output buffer")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for row_m in 0..m {
            for col_n in 0..n {
                let expected: f64 = (0..k)
                    .map(|kk| f64::from(x_f32[row_m * k + kk]) * f64::from(w_ref[col_n * k + kk]))
                    .sum();
                let got = f64::from(got_y[row_m * n + col_n]);
                let abs_err = (got - expected).abs();
                let tol = 1e-3 * expected.abs().max(1.0);
                assert!(
                    abs_err <= tol,
                    "CPU parity mismatch for {fmt_name} at (m={row_m}, n={col_n}): got {got}, expected {expected} (err {abs_err} > tol {tol})"
                );
            }
        }
    }

    // 2. Mixed / ragged 3D MoE packet decoding with non-multiple expert & row tails:
    //    E = 3 experts, N = 19 rows (crossing 16-row mma16 packet boundaries), K = 256.
    //    Lowered across CUDA, Metal, Vulkan, and bit-exact verified via CPU execution.
    let (e_count, n_tail, k_len) = (3usize, 19usize, 256usize);
    for (idx, fmt_name) in [
        "q4k@mma16",
        "q8g32s@mma16",
        "nvfp4g16@mma16",
        "mxfp8g32@mma16",
        "gguf_q4_0",
        "gguf_q8_0",
    ]
    .iter()
    .enumerate()
    {
        let fmt = OperandFormat::from_registry_name(fmt_name)
            .unwrap_or_else(|e| panic!("format {fmt_name}: {e}"));
        let (gpu_k, gpu_ctx) =
            build_ragged_moe_3d_packet_decode_kernel(&fmt, e_count, n_tail, k_len, false);
        let abi = gpu_ctx.direct_launch_abi();

        // CUDA PTX
        let ptx_emit = PtxEmitter::new(PtxTarget::SM120, format!("p5_moe_ptx_{idx}"), abi);
        lower_scheduled_kernel(&ptx_emit, &gpu_k, &gpu_ctx)
            .unwrap_or_else(|e| panic!("MoE CUDA lowering failed for {fmt_name}: {e}"));
        assert!(ptx_emit.try_finish_module().is_ok());

        // Metal MSL
        let msl_emit = MslEmitter::new(MslVersion::Metal3_2, format!("p5_moe_msl_{idx}"), abi);
        lower_scheduled_kernel(&msl_emit, &gpu_k, &gpu_ctx)
            .unwrap_or_else(|e| panic!("MoE Metal lowering failed for {fmt_name}: {e}"));
        assert!(msl_emit.try_finish().is_ok());

        // Vulkan SPIR-V
        let spv_emit = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), format!("p5_moe_spv_{idx}"), abi);
        lower_scheduled_kernel(&spv_emit, &gpu_k, &gpu_ctx)
            .unwrap_or_else(|e| panic!("MoE Vulkan lowering failed for {fmt_name}: {e}"));
        let spv = spv_emit.try_finish().expect("valid MoE SPIR-V");
        validate_spirv_framing(&spv.words);

        // CPU bit-accurate packet decode parity across all 3 ragged experts and 19 tail rows.
        let (cpu_k, cpu_ctx) =
            build_ragged_moe_3d_packet_decode_kernel(&fmt, e_count, n_tail, k_len, true);
        let cpu_emit = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, format!("p5_moe_cpu_{idx}"));
        lower_scheduled_kernel(&cpu_emit, &cpu_k, &cpu_ctx)
            .unwrap_or_else(|e| panic!("MoE CPU lowering failed for {fmt_name}: {e}"));

        let mut stacked = Vec::new();
        let mut expected = Vec::with_capacity(e_count * n_tail * k_len);
        for ex in 0..e_count {
            let bytes = make_deterministic_stored_bytes(&fmt, n_tail, k_len, 0x9000 + (idx as u64) * 32 + ex as u64);
            let mut decoded = vec![0.0f32; n_tail * k_len];
            fmt.decode_stored_from_planes(&[n_tail as u64, k_len as u64], &bytes, &mut decoded)
                .unwrap_or_else(|e| panic!("MoE ref decode failed for {fmt_name}: {e}"));
            expected.extend_from_slice(&decoded);
            stacked.extend_from_slice(&bytes);
        }
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, stacked);
        mem.set_bytes(1, vec![0xA5u8; e_count * n_tail * k_len * 4]);
        for ex in 0..e_count {
            let params = CpuExecParams {
                ctaid: [ex as u32, 0, 0],
                ..Default::default()
            };
            cpu_emit.execute(&mut mem, &params).unwrap_or_else(|e| {
                panic!("MoE CPU execute failed for {fmt_name} expert {ex}: {e}")
            });
        }
        let out_f32: Vec<f32> = mem
            .bytes(1)
            .expect("MoE output")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(out_f32.len(), expected.len());
        for (pos, (&got, &want)) in out_f32.iter().zip(expected.iter()).enumerate() {
            let diff = (got - want).abs();
            assert!(
                diff <= 1e-6,
                "MoE decode mismatch for {fmt_name} at {pos}: got {got}, want {want} (diff {diff})"
            );
        }
    }
}

// ============================================================================
// 6. P5 Production Wiring: Real Search -> Selected Policy -> Lowering Witness
//    + Forbidden Exact-Mode & Wrong-SM Controls (Zero `Devices::discover`)
// ============================================================================

#[test]
fn p5_production_search_to_lowering_witness_and_forbidden_exact_mode_control() {
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
    use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
    use seismic_runtime::execution::compile::{
        inspect_program, inspect_selected_region_with_policy,
    };
    use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
    use seismic_schedule::planning::partition::propose_plan_graph_alternatives_for_device_spec;
    use seismic_schedule::planning::region_compose::{
        compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
    };
    use seismic_schedule::ScheduleProgramOptions;

    let source = r#"
fn math_witness(x: &[4] f32, y: &mut [4] f32) {
    par for i in 0..4 {
        y[i] = exp(x[i]) + rsqrt(x[i]);
    }
}
"#;
    let lift = |precision: &PrecisionContract| {
        let checked = check_module(source, &parse_module(source).unwrap()).unwrap();
        let mono = monomorphize_entry(
            &checked,
            "math_witness",
            StagedBindings::default(),
            precision.clone(),
        )
        .unwrap();
        lift_monomorphized_entry(&mono).unwrap().program
    };

    let relaxed = PrecisionContract::default_fidelity_margin();
    let composed_relaxed = PrecisionContract::compose([&relaxed]);
    let exact = PrecisionContract::Exact;

    // 1. Real production `inspect_program` across CUDA SM120, SM86, Metal, Vulkan, CPU:
    //    verifies selected policy passes `validate_for_device` and emits matching physical lowering witnesses.
    let sm120 = cuda_device(120, 8, 7, true);
    let sm86 = cuda_device(86, 8, 0, false);
    let metal = metal_device();
    let vulkan = vulkan_device();
    let cpu = cpu_device();

    // SM120 relaxed -> single-wave PDL + fast math witness (`griddepcontrol`, `ex2.approx`, `rsqrt.approx`).
    let opts_120_rel = ScheduleProgramOptions::for_device(&sm120)
        .with_precision(relaxed.clone())
        .with_known_head_dim_w(128);
    let (_art, _low, k120_rel, ctx120_rel) =
        inspect_program(&lift(&relaxed), &sm120, &opts_120_rel)
            .expect("SM120 relaxed production lowering must succeed");
    assert_eq!(ctx120_rel.policy.precision, composed_relaxed);
    ctx120_rel.policy.validate_for_device(&sm120).unwrap();
    assert_eq!(ctx120_rel.policy.pdl_policy, PdlPolicy::for_waves(1));
    assert_eq!(ctx120_rel.policy.prefill_head_dim, Some(128));
    assert!(!k120_rel[0].disable_fmad);
    assert!(k120_rel[0].source.text.contains("griddepcontrol.wait;"));
    assert!(k120_rel[0].source.text.contains("griddepcontrol.launch_dependents;"));
    assert!(k120_rel[0].source.text.contains("ex2.approx"));
    assert!(k120_rel[0].source.text.contains("rsqrt.approx"));

    // SM120 exact -> WideF32 + Exact admit + `disable_fmad` + zero approx transcendentals.
    let opts_120_ex = ScheduleProgramOptions::for_device(&sm120)
        .with_precision(exact.clone())
        .with_known_head_dim_w(128);
    let (_art, _low, k120_ex, ctx120_ex) =
        inspect_program(&lift(&exact), &sm120, &opts_120_ex)
            .expect("SM120 exact production lowering must succeed");
    ctx120_ex.policy.validate_for_device(&sm120).unwrap();
    assert_eq!(ctx120_ex.policy.precision, exact);
    assert_eq!(ctx120_ex.policy.precision, PrecisionContract::Exact);
    assert_eq!(
        ctx120_ex.policy.quant_accum_admission,
        QuantAccumulationAdmission::WideF32
    );
    assert!(k120_ex[0].disable_fmad);
    assert!(!k120_ex[0].source.text.contains("ex2.approx"));
    assert!(!k120_ex[0].source.text.contains("rsqrt.approx"));
    assert_ne!(k120_rel[0].source_digest, k120_ex[0].source_digest);

    // SM86 -> PDL disabled and absent from PTX witness.
    let (_art, _low, k86, ctx86) = inspect_program(
        &lift(&relaxed),
        &sm86,
        &ScheduleProgramOptions::for_device(&sm86).with_precision(relaxed.clone()),
    )
    .expect("SM86 production lowering must succeed");
    assert_eq!(ctx86.policy.pdl_policy, PdlPolicy::disabled());
    assert!(!k86[0].source.text.contains("griddepcontrol"));

    // Metal -> Exact toggles `require_safe_math`.
    let (_art, _low, kmsl_rel, _) = inspect_program(
        &lift(&relaxed),
        &metal,
        &ScheduleProgramOptions::for_device(&metal).with_precision(relaxed.clone()),
    )
    .expect("Metal relaxed production lowering must succeed");
    let (_art, _low, kmsl_ex, ctx_msl_ex) = inspect_program(
        &lift(&exact),
        &metal,
        &ScheduleProgramOptions::for_device(&metal).with_precision(exact.clone()),
    )
    .expect("Metal exact production lowering must succeed");
    assert!(!kmsl_rel[0].require_safe_math);
    assert!(kmsl_ex[0].require_safe_math);
    assert_eq!(ctx_msl_ex.policy.precision, PrecisionContract::Exact);

    // Vulkan -> valid SPIR-V framing, host poll disabled, exact vs relaxed digest delta.
    let (_art, _low, kvk_rel, _) = inspect_program(
        &lift(&relaxed),
        &vulkan,
        &ScheduleProgramOptions::for_device(&vulkan).with_precision(relaxed.clone()),
    )
    .expect("Vulkan relaxed production lowering must succeed");
    let (_art, _low, kvk_ex, ctx_vk_ex) = inspect_program(
        &lift(&exact),
        &vulkan,
        &ScheduleProgramOptions::for_device(&vulkan).with_precision(exact.clone()),
    )
    .expect("Vulkan exact production lowering must succeed");
    assert!(!ctx_vk_ex.policy.supports_in_dispatch_host_poll);
    validate_spirv_framing(
        kvk_ex[0]
            .spirv_words
            .as_ref()
            .expect("Vulkan must emit SPIR-V"),
    );
    assert_ne!(kvk_rel[0].source_digest, kvk_ex[0].source_digest);

    // CPU -> persistent_sm_count None, exact vs relaxed digest delta.
    let (_art, _low, kcpu_rel, _) = inspect_program(
        &lift(&relaxed),
        &cpu,
        &ScheduleProgramOptions::for_device(&cpu).with_precision(relaxed.clone()),
    )
    .expect("CPU relaxed production lowering must succeed");
    let (_art, _low, kcpu_ex, ctx_cpu_ex) = inspect_program(
        &lift(&exact),
        &cpu,
        &ScheduleProgramOptions::for_device(&cpu).with_precision(exact.clone()),
    )
    .expect("CPU exact production lowering must succeed");
    assert!(ctx_cpu_ex.policy.persistent_sm_count.is_none());
    assert_ne!(kcpu_rel[0].source_digest, kcpu_ex[0].source_digest);

    // 2. Forbidden exact-mode & wrong-SM negative controls in production `compile.rs` path.
    let compose_and_pick = |precision: &PrecisionContract, dev: &DeviceSpec| {
        let composed = compose_region_for_device_spec(
            &[RegionEntryInput {
                entry_name: "math_witness".to_string(),
                bindings_signature: "f32".to_string(),
                program: lift(precision),
                port_bindings: Vec::new(),
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            RegionDispatchRegime::General,
            dev,
        )
        .unwrap();
        let plan_graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            dev,
            Some(4),
            None,
            None,
            None,
        )
        .unwrap();
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &plan_graph,
            &composed.program,
            false,
            dev,
            false,
            None,
        )
        .unwrap();
        let winning = alts
            .alternatives
            .into_iter()
            .next()
            .expect("at least one legal plan alternative")
            .into_execution(0, vec![0]);
        let opts = ScheduleProgramOptions::for_device(dev).with_precision(precision.clone());
        (composed, winning, opts)
    };

    let (comp_ex, win_ex, opts_ex) = compose_and_pick(&exact, &sm120);
    for forbidden in [
        // Fast-math relaxed policy forced under PrecisionContract::Exact
        LoweringPolicy::default().with_in_dispatch_host_poll(true),
        // Approximate QuantizedActI8 forced under PrecisionContract::Exact
        LoweringPolicy::default()
            .with_precision(PrecisionContract::Exact)
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8)
            .with_in_dispatch_host_poll(true),
        // Approximate ProvenF16x2 forced under PrecisionContract::Exact
        LoweringPolicy::default()
            .with_precision(PrecisionContract::Exact)
            .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: 4.0 })
            .with_in_dispatch_host_poll(true),
        // Split-brain Exact precision with Standard admit
        LoweringPolicy {
            precision: PrecisionContract::Exact,
            precision: PrecisionContract::default_fidelity_margin(),
            supports_in_dispatch_host_poll: true,
            ..LoweringPolicy::default()
        },
    ] {
        assert!(
            inspect_selected_region_with_policy(
                "math_witness",
                &comp_ex,
                &win_ex,
                &sm120,
                &opts_ex,
                &forbidden,
            )
            .is_err(),
            "forbidden exact-mode policy must fail closed in production compile path: {forbidden:?}"
        );
    }

    // Wrong-SM negative control on SM86: PDL and TMA warp-spec fail closed.
    let (comp_86, win_86, opts_86) = compose_and_pick(&relaxed, &sm86);
    for wrong_sm in [
        LoweringPolicy::default()
            .with_pdl_policy(PdlPolicy::for_waves(1))
            .with_in_dispatch_host_poll(true),
        LoweringPolicy::default()
            .with_tma_warp_spec(true)
            .with_in_dispatch_host_poll(true),
    ] {
        assert!(
            inspect_selected_region_with_policy(
                "math_witness",
                &comp_86,
                &win_86,
                &sm86,
                &opts_86,
                &wrong_sm,
            )
            .is_err(),
            "wrong-SM policy must fail closed in production compile path: {wrong_sm:?}"
        );
    }
}
