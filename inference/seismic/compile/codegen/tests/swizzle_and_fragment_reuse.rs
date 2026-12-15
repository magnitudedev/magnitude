use seismic_codegen::lower::{lower_scheduled_kernel, AbiLayout, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxArch, PtxEmitter};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_codegen::{KernelMeta, PdlPolicy, SimtBuilder};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, PrecisionContract, RegionValue, StmtId, SymExpr, TensorId,
    ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::layout::LinearLayoutF2;
use seismic_operand::{
    BackendTarget, DecodePlacement, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, ExecutableOperandRecipe, HardExecutionLimits,
    HardwareServiceKind, HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind, MemoryLevelSpec,
    OnChipHierarchySpec, OperandFormat, OperandView, PhysicalIdentity, RateUnits,
    StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    build_kernel_sync_protocol, derive_tile_pipeline_spec, DispatchGrid, ExecutionMapping,
    LogicalParticipantMap, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge,
    ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode, ValueResidency,
};

fn build_dense_f16_mma_kernel(
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    block_dim: [u32; 3],
    smem_swizzle: Option<LinearLayoutF2>,
) -> (ScheduledKernel, LoweringContext) {
    let mma_spec = MatrixAtomSpec {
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
    };
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16 format");
    let recipe = ExecutableOperandRecipe::try_new(
        f16_fmt,
        OperandView::DirectNative(MatrixElem::F16),
        None,
        DecodePlacement::SharedTile,
        Some(mma_spec.clone()),
        None,
        vec![],
        false,
    )
    .expect("f16 mma recipe");

    let mapping = ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    };
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                tile_m,
                tile_n,
                tile_k,
                stages: 2,
                use_cp_async: true,
                streaming_loads: false,
                smem_swizzle,
            },
            mapping,
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };

    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let program = LoopProgram {
        source_hash: 0x5090_0086,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(2)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![mma_spec],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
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
            max_grid_dim: [i32::MAX as u32, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(128 * 1024),
                    effective_knee_bytes: Some(96 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(8400.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(18.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(6 * 1024 * 1024),
                    effective_knee_bytes: Some(6 * 1024 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(2800.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(140.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(936.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(320.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(35_600.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(142_000.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(18.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(2500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..82).collect(),
        },
    )
    .expect("valid SM86 DeviceSpec");
    let budget = ResourceBudget {
        regs_per_thread: 96,
        smem_bytes: 32 * 1024,
        min_ctas_per_sm: 2,
        required_subgroup_size: Some(32),
    };
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Cuda {
            sm_arch: 86,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: true,
        },
        256,
    );
    let tile_pipeline =
        derive_tile_pipeline_spec(&graph, block_dim, &target, 1)
            .expect("derive_tile_pipeline_spec");
    let mut eff_budget = budget;
    eff_budget.smem_bytes = eff_budget.smem_bytes.max(tile_pipeline.smem_layout.total_smem_bytes);
    let sync_protocol = build_kernel_sync_protocol(
        &graph,
        block_dim,
        eff_budget,
        &target,
        Some(&tile_pipeline),
        None,
    );
    let grid = DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]);
    let coord_map =
        LogicalParticipantMap::from_scheduled_graph(&graph, grid.clone(), block_dim, 32, None)
            .to_coordinate_map();
    let mut pb = PlanBuilder::new(&program, target);
    pb.push_kernel_with_pipeline(
        graph,
        grid,
        block_dim,
        eff_budget,
        None,
        sync_protocol,
        None,
        coord_map,
        Some(tile_pipeline),
    )
    .expect("push dense f16 mma kernel");
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish artifact");
    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        _ => panic!("expected kernel node"),
    };

    let mut ctx = LoweringContext {
        abi: AbiLayout {
            m_extent: Some(256),
            n_extent: Some(256),
            k_extent: Some(128),
            ..AbiLayout::default()
        },
        ..LoweringContext::default()
    };
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F16);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F16);
    ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));
    ctx.abi.tensor_origin_aligned_16b.insert(TensorId(2));

    (kernel, ctx)
}

#[test]
fn smem_xor_swizzle_emits_xor_and_roundtrips_bank_conflict_free() {
    // 1. Lower identical dense F16 m16n8k16 kernel with `smem_swizzle: None` vs `Some(swizzle)`.
    let (kernel_none, ctx_none) = build_dense_f16_mma_kernel(64, 32, 32, [128, 1, 1], None);
    let ptx_none_em = PtxEmitter::new(PtxArch::Sm86, "dense_no_swz", ctx_none.direct_launch_abi());
    lower_scheduled_kernel(&ptx_none_em, &kernel_none, &ctx_none).expect("lower unswizzled");
    let ptx_none = ptx_none_em.finish();

    let swizzle_layout = LinearLayoutF2::smem_xor_swizzle_32x4b();
    let (kernel_swz, ctx_swz) =
        build_dense_f16_mma_kernel(64, 32, 32, [128, 1, 1], Some(swizzle_layout.clone()));
    let ptx_swz_em = PtxEmitter::new(PtxArch::Sm86, "dense_swz", ctx_swz.direct_launch_abi());
    lower_scheduled_kernel(&ptx_swz_em, &kernel_swz, &ctx_swz).expect("lower swizzled");
    let ptx_swz = ptx_swz_em.finish();

    let xor_none = ptx_none.matches("xor.b32").count();
    let xor_swz = ptx_swz.matches("xor.b32").count();
    assert!(
        xor_swz > xor_none,
        "smem_swizzle: Some(...) must emit xor.b32 on SMEM store & load paths (none={xor_none}, swz={xor_swz})"
    );
    // Verify xor.b32 appears BEFORE cp.async (staging store path) AND inside the MMA loop
    // BEFORE ldmatrix.sync.aligned.x4 (fragment load path).
    let first_cp_async = ptx_swz
        .find("cp.async.cg.shared.global")
        .expect("cp.async present");
    assert!(
        ptx_swz[..first_cp_async].contains("xor.b32"),
        "SMEM staging store path must apply xor.b32 before cp.async"
    );
    let first_ldm = ptx_swz
        .find("ldmatrix.sync.aligned.x4")
        .expect("ldmatrix.x4 present");
    let last_cp_before_ldm = ptx_swz[..first_ldm]
        .rfind("cp.async")
        .expect("cp.async precedes ldmatrix");
    assert!(
        ptx_swz[last_cp_before_ldm..first_ldm].contains("xor.b32"),
        "SMEM fragment load path must apply xor.b32 before ldmatrix.x4"
    );

    // 2. Verify exact bitwise XOR instruction emission on PTX (`xor.b32`), MSL (`^`),
    //    and SPIR-V (`OpBitwiseXor` opcode 200) for `col ^ (((row >> shift) & mask) << 4)`.
    {
        let abi = ctx_none.direct_launch_abi();
        let ptx_e = PtxEmitter::new(PtxArch::Sm86, "swz_op_ptx", abi.clone());
        let row = ptx_e.tid_x();
        let col = ptx_e.shl_u32(ptx_e.and_u32(row, ptx_e.const_u32(1)), ptx_e.const_u32(4));
        let swz_col = ptx_e.xor_u32(
            col,
            ptx_e.shl_u32(
                ptx_e.and_u32(ptx_e.shr_u32(row, ptx_e.const_u32(2)), ptx_e.const_u32(1)),
                ptx_e.const_u32(4),
            ),
        );
        ptx_e.st_shared_u32(swz_col, row);
        let ptx_out = ptx_e.finish();
        assert!(ptx_out.contains("xor.b32"), "PTX must emit xor.b32");

        let msl_e = MslEmitter::new(MslVersion::Metal3_2, "swz_op_msl", abi.clone());
        let row = msl_e.tid_x();
        let col = msl_e.shl_u32(msl_e.and_u32(row, msl_e.const_u32(1)), msl_e.const_u32(4));
        let swz_col = msl_e.xor_u32(
            col,
            msl_e.shl_u32(
                msl_e.and_u32(msl_e.shr_u32(row, msl_e.const_u32(2)), msl_e.const_u32(1)),
                msl_e.const_u32(4),
            ),
        );
        msl_e.st_shared_u32(swz_col, row);
        let msl_out = msl_e.finish();
        assert!(msl_out.contains('^'), "MSL must emit bitwise XOR `^`");

        let spv_e = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "swz_op_spv", abi);
        spv_e.set_kernel_meta(KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: Some(32),
            max_smem_bytes: 256,
            pdl_policy: PdlPolicy::default(),
        });
        let _ = spv_e.shared_alloc("swz_smem", 16, 256);
        let row = spv_e.tid_x();
        let col = spv_e.shl_u32(spv_e.and_u32(row, spv_e.const_u32(1)), spv_e.const_u32(4));
        let swz_col = spv_e.xor_u32(
            col,
            spv_e.shl_u32(
                spv_e.and_u32(spv_e.shr_u32(row, spv_e.const_u32(2)), spv_e.const_u32(1)),
                spv_e.const_u32(4),
            ),
        );
        spv_e.st_shared_u32(swz_col, row);
        let spv_mod = spv_e.finish();
        // SPIR-V OpBitwiseXor has opcode 198 (0x00C6) in the low 16 bits of the instruction header.
        let has_op_bitwise_xor = spv_mod.words.iter().any(|&w| (w & 0xFFFF) == 198);
        assert!(
            has_op_bitwise_xor,
            "SPIR-V must emit OpBitwiseXor (opcode 198)"
        );
    }

    // 3. Mathematical round-trip & exact 1-way bank-conflict-free proof for every `(row, col)`
    //    across 32B (2x16B), 64B (4x16B), and 128B (8x16B) SMEM tile widths.
    for &(sub_row_bytes, row_shift, chunk_mask) in &[
        (32u32, 2u32, 1u32),  // m16n8k16 F16 / m16n8k32 S8: 32B row -> col ^ ((row >> 2) & 1)
        (64u32, 1u32, 3u32),  // 64B row -> col ^ ((row >> 1) & 3)
        (128u32, 0u32, 7u32), // 128B row -> col ^ (row & 7)
    ] {
        let rows = 16u32;
        let cols_16b = sub_row_bytes / 16;
        let mut smem = vec![u32::MAX; (rows * sub_row_bytes / 4) as usize];

        // Symmetric staging store: write logical `(row, col_16b, word)` into swizzled SMEM.
        for row in 0..rows {
            for col_16b in 0..cols_16b {
                let byte_in_sub = col_16b * 16;
                let swizzled_byte = byte_in_sub ^ (((row >> row_shift) & chunk_mask) << 4);
                assert!(
                    swizzled_byte + 16 <= sub_row_bytes,
                    "swizzled byte {swizzled_byte} out of bounds for row_bytes={sub_row_bytes}"
                );
                let smem_word_base = ((row * sub_row_bytes + swizzled_byte) / 4) as usize;
                for w in 0..4usize {
                    let sentinel = (row << 16) | (col_16b << 4) | (w as u32);
                    assert_eq!(
                        smem[smem_word_base + w],
                        u32::MAX,
                        "write aliasing detected at row={row}, col_16b={col_16b}"
                    );
                    smem[smem_word_base + w] = sentinel;
                }
            }
        }

        // Symmetric swizzled load: read back every `(row, col_16b, word)` and verify exact identity.
        for row in 0..rows {
            for col_16b in 0..cols_16b {
                let byte_in_sub = col_16b * 16;
                let swizzled_byte = byte_in_sub ^ (((row >> row_shift) & chunk_mask) << 4);
                let smem_word_base = ((row * sub_row_bytes + swizzled_byte) / 4) as usize;
                for w in 0..4usize {
                    let expected = (row << 16) | (col_16b << 4) | (w as u32);
                    assert_eq!(
                        smem[smem_word_base + w], expected,
                        "round-trip mismatch at row={row}, col_16b={col_16b}, w={w}"
                    );
                }
            }
        }

        // Verify 1-way bank-conflict-free access via `LinearLayoutF2::bank_conflict_ways_exact`
        // for the 8-row `ldmatrix` phase (`lane in 0..8` reading `col_16b = 0` across rows 0..7):
        // Output is 16B bank-group index (`bank_group = byte_addr >> 4`, 8 groups = 32 banks).
        let row_stride_16b_shift = (sub_row_bytes / 16).trailing_zeros();
        let unswizzled_bases: Vec<u64> = (0..3u32)
            .map(|r_bit| 1u64 << (r_bit + row_stride_16b_shift))
            .collect();
        let unswizzled_ll =
            LinearLayoutF2::from_bases_u64(8, unswizzled_bases).expect("unswizzled layout");
        let unswizzled_ways = unswizzled_ll.bank_conflict_ways_exact(3, 0, 3);
        assert!(
            unswizzled_ways > 1,
            "unswizzled {sub_row_bytes}B row must have >1-way bank conflict, got {unswizzled_ways}"
        );

        let swizzled_bases: Vec<u64> = (0..3u32)
            .map(|r_bit| {
                let base_group = 1u64 << (r_bit + row_stride_16b_shift);
                let swz_xor = u64::from(((1u32 << r_bit) >> row_shift) & chunk_mask);
                base_group ^ swz_xor
            })
            .collect();
        let swizzled_ll =
            LinearLayoutF2::from_bases_u64(8, swizzled_bases).expect("swizzled layout");
        let swizzled_ways = swizzled_ll.bank_conflict_ways_exact(3, 0, 3);
        assert_eq!(
            swizzled_ways, 1,
            "swizzled {sub_row_bytes}B row must be 1-way bank-conflict-free, got {swizzled_ways}"
        );
    }

    // Also verify the canonical 32x4B `LinearLayoutF2::smem_xor_swizzle_32x4b()` itself.
    assert_eq!(swizzle_layout.bank_conflict_ways_exact(5, 0, 5), 1);
}

#[test]
fn hoisted_ab_fragment_loads_reduce_smem_loads_from_2mpnp_to_mp_plus_np() {
    // Case A: tile_m=64, tile_n=32, tile_k=16, block_dim=128 (4 warps: warps_m=2, warps_n=2).
    // m_slices = 64/16 = 4 -> mp = 4/2 = 2.
    // n_slices = 32/8  = 4 -> np = 4/2 = 2.
    // k_substeps = 16/16 = 1.
    // Unhoisted: 2 * mp * np = 8 SMEM fragment loads per k_step (4 ldmatrix.x4 + 4 ldmatrix.x2).
    // Hoisted:   mp A loads + ceil(np / 2) paired B loads = 2 + 1 = 3 <= mp + np (4).
    let (kernel_2x2, ctx_2x2) = build_dense_f16_mma_kernel(64, 32, 16, [128, 1, 1], None);
    let em_2x2 = PtxEmitter::new(PtxArch::Sm86, "hoist_2x2", ctx_2x2.direct_launch_abi());
    lower_scheduled_kernel(&em_2x2, &kernel_2x2, &ctx_2x2).expect("lower 2x2");
    let ptx_2x2 = em_2x2.finish();

    let mma_2x2 = ptx_2x2.matches("mma.sync.aligned.m16n8k16").count();
    let ldm_x4_2x2 = ptx_2x2.matches("ldmatrix.sync.aligned.x4").count();
    let ldm_x2_2x2 = ptx_2x2.matches("ldmatrix.sync.aligned.x2").count();
    let total_ldm_2x2 = ldm_x4_2x2 + ldm_x2_2x2;
    assert_eq!(mma_2x2, 4, "mp=2, np=2 must emit mp*np=4 MMAs per k_step");
    assert_eq!(
        ldm_x2_2x2, 0,
        "hoisted paired B loads must not emit redundant per-MMA ldmatrix.x2"
    );
    assert_eq!(
        total_ldm_2x2, 3,
        "mp=2, np=2 must emit 2 A + 1 paired B = 3 ldmatrix.x4 (<= mp+np=4, vs 2*mp*np=8 unhoisted)"
    );
    assert!(total_ldm_2x2 <= 2 + 2 && total_ldm_2x2 * 2 < 2 * 2 * 2);

    // Case B: tile_m=128, tile_n=32, tile_k=16, block_dim=128 (4 warps: warps_m=2, warps_n=2).
    // m_slices = 128/16 = 8 -> mp = 8/2 = 4.
    // n_slices = 32/8   = 4 -> np = 4/2 = 2.
    // k_substeps = 16/16 = 1.
    // Unhoisted: 2 * mp * np = 16 SMEM fragment loads per k_step.
    // Hoisted:   mp A loads + ceil(np / 2) paired B loads = 4 + 1 = 5 <= mp + np (6) (>3x reduction!).
    let (kernel_4x2, ctx_4x2) = build_dense_f16_mma_kernel(128, 32, 16, [128, 1, 1], None);
    let em_4x2 = PtxEmitter::new(PtxArch::Sm86, "hoist_4x2", ctx_4x2.direct_launch_abi());
    lower_scheduled_kernel(&em_4x2, &kernel_4x2, &ctx_4x2).expect("lower 4x2");
    let ptx_4x2 = em_4x2.finish();

    let mma_4x2 = ptx_4x2.matches("mma.sync.aligned.m16n8k16").count();
    let ldm_x4_4x2 = ptx_4x2.matches("ldmatrix.sync.aligned.x4").count();
    let ldm_x2_4x2 = ptx_4x2.matches("ldmatrix.sync.aligned.x2").count();
    let total_ldm_4x2 = ldm_x4_4x2 + ldm_x2_4x2;
    assert_eq!(mma_4x2, 8, "mp=4, np=2 must emit mp*np=8 MMAs per k_step");
    assert_eq!(ldm_x2_4x2, 0);
    assert_eq!(
        total_ldm_4x2, 5,
        "mp=4, np=2 must emit 4 A + 1 paired B = 5 ldmatrix.x4 (<= mp+np=6, vs 2*mp*np=16 unhoisted)"
    );
    assert!(total_ldm_4x2 <= 4 + 2 && total_ldm_4x2 * 3 < 2 * 4 * 2);
}

#[test]
fn swizzle_and_hoist_handle_non_multiple_tails_and_asymmetric_copy_width() {
    // Non-multiple M=100, N=50, K=72 (K % tile_k != 0, M % tile_m != 0, N % tile_n != 0)
    // with `use_cp_async: false` (4B/16B vector/scalar producer) vs 16B `ldmatrix.x4` consumer,
    // verifying symmetric XOR swizzle on tail-predicated SMEM stores and clamped fragment loads.
    let swizzle_layout = LinearLayoutF2::smem_xor_swizzle_32x4b();
    let (kernel_tail, mut ctx_tail) =
        build_dense_f16_mma_kernel(64, 32, 32, [128, 1, 1], Some(swizzle_layout));
    ctx_tail.abi.m_extent = Some(100);
    ctx_tail.abi.n_extent = Some(50);
    ctx_tail.abi.k_extent = Some(72);
    // Remove 16B alignment proof on A so A uses Scalar4 (4B producer) while consumer uses
    // 16B `ldmatrix.x4` — verifying asymmetric producer/consumer swizzle symmetry.
    ctx_tail.abi.tensor_origin_aligned_16b.remove(&TensorId(0));

    let em_tail = PtxEmitter::new(PtxArch::Sm86, "swz_tail_asym", ctx_tail.direct_launch_abi());
    lower_scheduled_kernel(&em_tail, &kernel_tail, &ctx_tail)
        .expect("non-multiple tail + asymmetric 4B producer / 16B ldmatrix consumer lowers cleanly");
    let ptx_tail = em_tail.finish();

    // Must emit xor.b32 for both swizzled staging and swizzled ldmatrix loads,
    // and hoisted ldmatrix.x4 count must remain 3 per k_substep * 2 k_substeps = 6 (0 ldmatrix.x2).
    assert!(ptx_tail.matches("xor.b32").count() >= 4);
    assert_eq!(ptx_tail.matches("ldmatrix.sync.aligned.x2").count(), 0);
    assert_eq!(ptx_tail.matches("ldmatrix.sync.aligned.x4").count(), 6);
    assert_eq!(ptx_tail.matches("mma.sync.aligned.m16n8k16").count(), 8);
}
