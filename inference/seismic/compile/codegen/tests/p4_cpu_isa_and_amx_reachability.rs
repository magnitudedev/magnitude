//! Independent pure-host closure suite for Claim P4 (CPU ISA, Intel AMX
//! reachability/permission gating, AVX2 `VPMADDUBSW` probe projection and
//! overflow-free sign-bit split, Arm DotProd/I8MM/SME isolation, and partial
//! tile / arbitrary worker-packet bit-exactness).
//!
//! Zero `Devices::discover` calls: every device specification is constructed
//! explicitly through `build_device_spec_from_discovery` or `CpuTarget::from_probe`.

use std::collections::{HashMap, HashSet};

use seismic_codegen::cpu::{
    CpuDeviceInfo, CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter, CpuTarget,
    Int8ValueBounds, PackedDotLowering, PackedDotOverflowPolicy,
};
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::{MmaOperand, SimtBuilder, SimtCmp};
use seismic_lang::registry::dense;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, PrecisionContract, RegionValue, SymExpr, TensorId, ValId,
    WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::recipe::{
    ExecutionModeKind, MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
    MatrixScaleSupport, PackedDotSignMode, PackedDotSpec,
};
use seismic_operand::{
    CpuArchKind, DecodePlacement, DeviceSpec, DialectVersionFloor, ExecutableOperandRecipe,
    OperandFormat, OperandView, PhysicalIdentity,
};
use seismic_runtime::compile_bridge::{
    build_device_spec_from_discovery, CpuAmxSupport, OpenedDeviceBackendDiscovery,
};
use seismic_schedule::{
    build_kernel_sync_protocol, AccessMode, CtaSwizzlePolicy, DispatchGrid, EpilogueFusionPolicy,
    ExecutionMapping, InlineDequantStage, LaunchLocalSmemLayout, LogicalParticipantMap,
    PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph, ScheduledKernel,
    ScheduledNode, ScheduledNodeKind, StepNode, TileAsyncLoadKind, TilePipelineSpec,
    ValueResidency, WarpRoleSplit,
};
use seismic_topology::HostNode;

fn x86_info(avx2: bool, avx512f: bool, vnni: bool, bf16: bool, fp16: bool) -> CpuDeviceInfo {
    CpuDeviceInfo {
        arch: "x86_64",
        isa: CpuDeviceInfo::select_x86_isa(vnni, avx512f, avx2),
        logical_cores: 16,
        physical_cores: 8,
        has_avx512vnni: vnni,
        has_avx512f: avx512f,
        has_avx512fp16: fp16,
        has_avx512bf16: bf16,
        has_avx2: avx2,
        has_neon: false,
        has_neon_dotprod: false,
        has_neon_i8mm: false,
        has_neon_fp16: false,
    }
}

fn arm_info(dotprod: bool, i8mm: bool, fp16: bool) -> CpuDeviceInfo {
    CpuDeviceInfo {
        arch: "aarch64",
        isa: CpuDeviceInfo::select_aarch64_isa(true, dotprod, i8mm),
        logical_cores: 10,
        physical_cores: 10,
        has_avx512vnni: false,
        has_avx512f: false,
        has_avx512fp16: false,
        has_avx512bf16: false,
        has_avx2: false,
        has_neon: true,
        has_neon_dotprod: dotprod,
        has_neon_i8mm: i8mm,
        has_neon_fp16: fp16,
    }
}

fn build_cpu_spec(
    tag: u64,
    info: &CpuDeviceInfo,
    has_sme2: bool,
    amx: CpuAmxSupport,
) -> DeviceSpec {
    build_device_spec_from_discovery(
        PhysicalIdentity::Registry(tag),
        HostNode::Node(0),
        &OpenedDeviceBackendDiscovery::Cpu {
            info,
            props: None,
            has_sme2,
            amx,
        },
        None,
    )
    .expect("valid CPU DeviceSpec from discovery")
}

fn pack_u8x4(b: [u8; 4]) -> u32 {
    u32::from_le_bytes(b)
}

fn pack_i8x4(b: [i8; 4]) -> u32 {
    u32::from_le_bytes([b[0] as u8, b[1] as u8, b[2] as u8, b[3] as u8])
}

/// Construct a standalone `ScheduledKernel` + `LoweringContext` that routes
/// directly into `lower_contract_cpu_tiled_mma` for any `(m, n, k)` and
/// `MatrixAtomSpec` (including AMX BF16 `16×16×32` and AMX S8 `16×16×64`).
fn build_cpu_tiled_contract_kernel(
    target: DeviceSpec,
    m: u32,
    n: u32,
    k: u32,
    spec: MatrixAtomSpec,
    in_format: OperandFormat,
    in_dtype: DType,
    out_dtype: DType,
) -> (ScheduledKernel, LoweringContext, [u32; 3]) {
    let tid_a = TensorId(0);
    let tid_b = TensorId(1);
    let tid_c = TensorId(2);

    let make_recipe = |elem: MatrixElem| {
        ExecutableOperandRecipe::try_new(
            in_format.clone(),
            OperandView::DirectNative(elem),
            None,
            DecodePlacement::InRegister,
            Some(spec.clone()),
            None,
            Vec::new(),
            false,
        )
        .expect("valid CPU tiled MMA recipe")
    };

    let gx = n.div_ceil(spec.n);
    let gy = m.div_ceil(spec.m);
    let grid = [gx, gy, 1];

    let node = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        kind: ScheduledNodeKind::Contract {
            contract_map: None,
            stmts: Vec::new(),
            recipes: vec![(tid_a, make_recipe(spec.a)), (tid_b, make_recipe(spec.b))],
            tile_m: spec.m,
            tile_n: spec.n,
            tile_k: spec.k,
            stages: 1,
            use_cp_async: false,
            streaming_loads: false,
            smem_swizzle: None,
        },
        mapping: ExecutionMapping::CpuSimd {
            worker_axis: 0,
            simd_axis: 1,
            simd_lanes: 16,
        },
        outputs: vec![ResultEdge {
            val: ValId(0),
            residency: ValueResidency::Global(tid_c),
            consumers: Vec::new(),
        }],
    };

    let program = LoopProgram {
        source_hash: 0x0004_A0C0,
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
        result: RegionValue::Tensor(tid_c),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };

    let tp = TilePipelineSpec {
        mma: spec.clone(),
        tile_m: spec.m,
        tile_n: spec.n,
        tile_k: spec.k,
        k_substeps: 1,
        stage_count: 1,
        register_buffered_copy: false,
        a_load: TileAsyncLoadKind::DirectDeviceTensor {
            access_mode: AccessMode::Default,
        },
        b_load: TileAsyncLoadKind::DirectDeviceTensor {
            access_mode: AccessMode::Default,
        },
        a_dequant: InlineDequantStage::None,
        b_dequant: InlineDequantStage::None,
        warp_split: WarpRoleSplit::Uniform {
            warps_m: 1,
            warps_n: 1,
        },
        cta_swizzle: CtaSwizzlePolicy::None,
        smem_layout: LaunchLocalSmemLayout {
            total_smem_bytes: 0,
            allocations: Vec::new(),
        },
        a_swizzle: None,
        b_swizzle: None,
        epilogue: EpilogueFusionPolicy::DirectStoreMasked,
        cpu_reg_tile: Some((spec.m, spec.n.div_ceil(16))),
    };

    let graph = ScheduledGraph { nodes: vec![node] };
    let dispatch_grid = DispatchGrid::Direct([
        SymExpr::Const(i64::from(gx)),
        SymExpr::Const(i64::from(gy)),
        SymExpr::Const(1),
    ]);
    let block = [1, 1, 1];
    let budget = ResourceBudget {
        regs_per_thread: 64,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
    };
    let sync_protocol = build_kernel_sync_protocol(&graph, block, budget, &target, Some(&tp), None);
    let coord_map = LogicalParticipantMap::from_scheduled_graph(
        &graph,
        dispatch_grid.clone(),
        block,
        1,
        None,
    )
    .to_coordinate_map();

    let mut builder = PlanBuilder::new(&program, target);
    builder
        .push_kernel_with_pipeline(
            graph,
            dispatch_grid,
            block,
            budget,
            None,
            sync_protocol,
            None,
            coord_map,
            Some(tp),
        )
        .expect("push CPU tiled MMA kernel");
    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish plan");
    let kernel = match artifact.step_graph().nodes().first().unwrap() {
        StepNode::Kernel(k) => k.clone(),
        other => panic!("expected kernel step, got {other:?}"),
    };

    let in_elem_bytes = match spec.a {
        MatrixElem::S8 => 1,
        MatrixElem::F16 | MatrixElem::BF16 => 2,
        MatrixElem::F32 => 4,
        other => panic!("unexpected elem {other:?}"),
    };
    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = HashMap::from([(tid_a, 0), (tid_b, 1), (tid_c, 2)]);
    ctx.abi.tensor_dtypes = HashMap::from([
        (tid_a, in_dtype),
        (tid_b, in_dtype),
        (tid_c, out_dtype),
    ]);
    ctx.abi.tensor_elem_bytes = HashMap::from([
        (tid_a, in_elem_bytes),
        (tid_b, in_elem_bytes),
        (tid_c, 4),
    ]);
    ctx.abi.tensor_extents.insert(
        tid_a,
        vec![SymExpr::Const(i64::from(m)), SymExpr::Const(i64::from(k))],
    );
    ctx.abi.tensor_extents.insert(
        tid_b,
        vec![SymExpr::Const(i64::from(n)), SymExpr::Const(i64::from(k))],
    );
    ctx.abi.tensor_extents.insert(
        tid_c,
        vec![SymExpr::Const(i64::from(m)), SymExpr::Const(i64::from(n))],
    );
    ctx.abi.tensor_strides.insert(
        tid_a,
        vec![SymExpr::Const(i64::from(k)), SymExpr::Const(1)],
    );
    ctx.abi.tensor_strides.insert(
        tid_b,
        vec![SymExpr::Const(i64::from(k)), SymExpr::Const(1)],
    );
    ctx.abi.tensor_strides.insert(
        tid_c,
        vec![SymExpr::Const(i64::from(n)), SymExpr::Const(1)],
    );
    ctx.abi.m_extent = Some(m);
    ctx.abi.n_extent = Some(n);
    ctx.abi.k_extent = Some(k);
    ctx.abi.block_dim_x = Some(1);
    (kernel, ctx, grid)
}

fn bf16_to_f32_bits(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_to_bf16_trunc(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

// ============================================================================
// 1. Intel AMX permission controls & `lower_contract_cpu_tiled_mma` closure
// ============================================================================

#[test]
fn p4_amx_tile_permission_positive_and_negative_controls_through_lower_contract_cpu_tiled_mma() {
    // A. Exhaustive 256-state permission truth table matching `provider_closure.py::features`.
    let mut checked_states = 0usize;
    for mask in 0u16..256 {
        let avx2 = (mask & 1) != 0;
        let avx512f = (mask & 2) != 0;
        let vnni = (mask & 4) != 0;
        let os_tile_perm = (mask & 8) != 0;
        let int8 = (mask & 16) != 0;
        let bf16 = (mask & 32) != 0;
        let fp16 = (mask & 64) != 0;
        let is_x86 = (mask & 128) != 0;

        let info = if is_x86 {
            x86_info(avx2, avx512f, vnni, false, false)
        } else {
            arm_info(true, false, false)
        };
        let amx = CpuAmxSupport {
            os_tile_perm,
            int8,
            bf16,
            fp16,
        };
        let spec = build_cpu_spec(1000 + u64::from(mask), &info, false, amx);
        let target = CpuTarget::from_device_spec(&spec).expect("CpuTarget from discovery spec");

        let expect_i8 = is_x86 && os_tile_perm && int8;
        let expect_bf = is_x86 && os_tile_perm && bf16;
        let expect_fp = is_x86 && os_tile_perm && fp16;
        let expect_any_amx = expect_i8 || expect_bf || expect_fp;
        let expect_vnni = is_x86 && avx512f && vnni;

        assert_eq!(target.has_x86_amx(), expect_any_amx, "mask={mask:#010b}");
        assert_eq!(
            target.has_x86_amx_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32),
            expect_i8,
            "mask={mask:#010b}"
        );
        assert_eq!(
            target.has_x86_amx_atom(MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
            expect_bf,
            "mask={mask:#010b}"
        );
        assert_eq!(
            target.has_x86_amx_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
            expect_fp,
            "mask={mask:#010b}"
        );
        assert_eq!(target.has_x86_vnni_u8s8(), expect_vnni, "mask={mask:#010b}");
        checked_states += 1;
    }
    assert_eq!(checked_states, 256);

    // B. Positive control: full AMX permitted (CPUID + OS XSTATE permission).
    let x86_full = x86_info(true, true, true, true, true);
    let full_amx_spec = build_cpu_spec(
        2001,
        &x86_full,
        false,
        CpuAmxSupport {
            os_tile_perm: true,
            int8: true,
            bf16: true,
            fp16: true,
        },
    );
    let full_amx_atoms = &full_amx_spec.capabilities().matrix_atoms;
    let amx_bf16 = full_amx_atoms
        .iter()
        .find(|a| {
            a.amx_input(&full_amx_spec.capabilities().execution_mode_edges)
                == Some(MatrixElem::BF16)
        })
        .expect("advertised AMX BF16 atom")
        .clone();
    let amx_s8 = full_amx_atoms
        .iter()
        .find(|a| {
            a.amx_input(&full_amx_spec.capabilities().execution_mode_edges) == Some(MatrixElem::S8)
        })
        .expect("advertised AMX S8 atom")
        .clone();
    assert!(amx_bf16.mode_edge_index.is_some());
    assert!(amx_s8.mode_edge_index.is_some());

    // B1. AMX BF16 through `lower_scheduled_kernel` -> `lower_contract_cpu_tiled_mma`.
    let (m_bf, n_bf, k_bf) = (17u32, 19u32, 35u32);
    let (bf_kernel, bf_ctx, bf_grid) = build_cpu_tiled_contract_kernel(
        full_amx_spec.clone(),
        m_bf,
        n_bf,
        k_bf,
        amx_bf16.clone(),
        OperandFormat::dense(dense(DType::BF16), DType::BF16),
        DType::BF16,
        DType::F32,
    );
    let bf_em = CpuSimdEmitter::from_device_spec(&full_amx_spec, "p4_amx_bf16").unwrap();
    lower_scheduled_kernel(&bf_em, &bf_kernel, &bf_ctx).expect("lower AMX BF16 kernel");
    let bf_c = bf_em.try_finish_c_source().expect("emit AMX BF16 C source");
    assert!(bf_c.contains("#define SEISMIC_TARGET_X86_AMX 1"));
    assert_eq!(bf_c.matches("_tile_loadconfig(").count(), 1);
    assert_eq!(bf_c.matches("_tile_release()").count(), 1);
    assert!(!bf_c.contains("_tile_dpbssd("));
    assert!(!bf_c.contains("_tile_dpfp16ps("));
    let idx_cfg = bf_c.find("_tile_loadconfig(").unwrap();
    let idx_zero = bf_c.find("_tile_zero(0)").unwrap();
    let idx_load = bf_c.find("SEISMIC_TILE_LOAD(4,").unwrap();
    let idx_dp = bf_c.find("_tile_dpbf16ps(0, 4, 6)").unwrap();
    let idx_store = bf_c.rfind("_tile_stored(0,").unwrap();
    let idx_rel = bf_c.find("_tile_release()").unwrap();
    assert!(
        idx_cfg < idx_zero
            && idx_zero < idx_load
            && idx_load < idx_dp
            && idx_dp < idx_store
            && idx_store < idx_rel,
        "AMX BF16 intrinsic bracketing order violated"
    );

    // Verify bit-exact execution against scalar oracle on odd (17, 19, 35) tails.
    let mut mem = CpuExecMemory::new();
    let a_bf: Vec<u16> = (0..(m_bf * k_bf) as usize)
        .map(|i| {
            let r = i / k_bf as usize;
            let k = i % k_bf as usize;
            f32_to_bf16_trunc(((r * 3 + (k % 5) + 1) as i32 - 7) as f32)
        })
        .collect();
    let b_bf: Vec<u16> = (0..(n_bf * k_bf) as usize)
        .map(|i| {
            let c = i / k_bf as usize;
            let k = i % k_bf as usize;
            f32_to_bf16_trunc(((c * 2 + (k % 7) + 1) as i32 - 9) as f32)
        })
        .collect();
    mem.set_bytes(0, a_bf.iter().flat_map(|v| v.to_le_bytes()).collect());
    mem.set_bytes(1, b_bf.iter().flat_map(|v| v.to_le_bytes()).collect());
    mem.set_bytes(
        2,
        (-999.0f32).to_le_bytes().repeat((m_bf * n_bf) as usize),
    );
    for cy in 0..bf_grid[1] {
        for cx in 0..bf_grid[0] {
            bf_em
                .execute_active(
                    &mut mem,
                    &CpuExecParams {
                        ctaid: [cx, cy, 0],
                        ..Default::default()
                    },
                    1,
                )
                .expect("execute AMX BF16 CTA");
        }
    }
    let out_bf = mem.bytes(2).unwrap();
    for r in 0..m_bf as usize {
        for c in 0..n_bf as usize {
            let off = (r * n_bf as usize + c) * 4;
            let got = f32::from_le_bytes(out_bf[off..off + 4].try_into().unwrap());
            let expected: f32 = (0..k_bf as usize)
                .map(|kk| {
                    bf16_to_f32_bits(a_bf[r * k_bf as usize + kk])
                        * bf16_to_f32_bits(b_bf[c * k_bf as usize + kk])
                })
                .sum();
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "AMX BF16 mismatch at ({r}, {c}): got={got}, expected={expected}"
            );
        }
    }

    // B2. AMX INT8 (`S8 × S8 -> S32`, 16×16×64) through `lower_contract_cpu_tiled_mma`.
    let (m_i8, n_i8, k_i8) = (17u32, 19u32, 69u32);
    let (s8_kernel, s8_ctx, s8_grid) = build_cpu_tiled_contract_kernel(
        full_amx_spec.clone(),
        m_i8,
        n_i8,
        k_i8,
        amx_s8.clone(),
        OperandFormat::dense(dense(DType::I32), DType::I32),
        DType::I32,
        DType::I32,
    );
    let s8_em = CpuSimdEmitter::from_device_spec(&full_amx_spec, "p4_amx_s8").unwrap();
    lower_scheduled_kernel(&s8_em, &s8_kernel, &s8_ctx).expect("lower AMX S8 kernel");
    let s8_c = s8_em.try_finish_c_source().expect("emit AMX S8 C source");
    assert!(s8_c.contains("#define SEISMIC_TARGET_X86_AMX 1"));
    assert_eq!(s8_c.matches("_tile_loadconfig(").count(), 1);
    assert_eq!(s8_c.matches("_tile_release()").count(), 1);
    assert!(s8_c.contains("_tile_dpbssd(0, 4, 6)"));
    assert!(!s8_c.contains("_tile_dpbf16ps("));
    assert!(!s8_c.contains("_tile_dpfp16ps("));

    let mut s8_mem = CpuExecMemory::new();
    let a_s8: Vec<i8> = (0..(m_i8 * k_i8) as usize)
        .map(|i| (((i * 43 + 17) % 256) as i32 - 128) as i8)
        .collect();
    let b_s8: Vec<i8> = (0..(n_i8 * k_i8) as usize)
        .map(|i| (((i * 67 + 13) % 256) as i32 - 128) as i8)
        .collect();
    s8_mem.set_bytes(0, a_s8.iter().map(|&v| v as u8).collect());
    s8_mem.set_bytes(1, b_s8.iter().map(|&v| v as u8).collect());
    s8_mem.set_bytes(
        2,
        0x5A5A_5A5Au32
            .to_le_bytes()
            .repeat((m_i8 * n_i8) as usize),
    );
    for cy in 0..s8_grid[1] {
        for cx in 0..s8_grid[0] {
            s8_em
                .execute_active(
                    &mut s8_mem,
                    &CpuExecParams {
                        ctaid: [cx, cy, 0],
                        ..Default::default()
                    },
                    1,
                )
                .expect("execute AMX S8 CTA");
        }
    }
    let out_s8 = s8_mem.bytes(2).unwrap();
    for r in 0..m_i8 as usize {
        for c in 0..n_i8 as usize {
            let off = (r * n_i8 as usize + c) * 4;
            let got = i32::from_le_bytes(out_s8[off..off + 4].try_into().unwrap());
            let mut expected = 0i32;
            for kk in 0..k_i8 as usize {
                expected = expected.wrapping_add(
                    i32::from(a_s8[r * k_i8 as usize + kk])
                        .wrapping_mul(i32::from(b_s8[c * k_i8 as usize + kk])),
                );
            }
            assert_eq!(got, expected, "AMX S8 mismatch at ({r}, {c})");
        }
    }

    // C. Negative control 1: CPUID bits present, OS tile permission DENIED.
    let denied_spec = build_cpu_spec(
        2002,
        &x86_full,
        false,
        CpuAmxSupport {
            os_tile_perm: false,
            int8: true,
            bf16: true,
            fp16: true,
        },
    );
    assert!(denied_spec.capabilities().execution_mode_edges.is_empty());
    assert!(
        !denied_spec
            .capabilities()
            .matrix_atoms
            .iter()
            .any(|a| a.mode_edge_index.is_some()),
        "denied OS permission must advertise zero mode-gated AMX atoms"
    );
    let denied_bf_em = CpuSimdEmitter::from_device_spec(&denied_spec, "p4_denied_bf16").unwrap();
    let denied_bf_err = lower_scheduled_kernel(&denied_bf_em, &bf_kernel, &bf_ctx)
        .expect_err("AMX BF16 kernel MUST fail closed when OS tile permission is denied");
    assert!(
        denied_bf_err.contains("mode-gated") && denied_bf_err.contains("not supported"),
        "unexpected error: {denied_bf_err}"
    );
    let denied_s8_em = CpuSimdEmitter::from_device_spec(&denied_spec, "p4_denied_s8").unwrap();
    let denied_s8_err = lower_scheduled_kernel(&denied_s8_em, &s8_kernel, &s8_ctx)
        .expect_err("AMX S8 kernel MUST fail closed when OS tile permission is denied");
    assert!(
        denied_s8_err.contains("mode-gated") && denied_s8_err.contains("not supported"),
        "unexpected error: {denied_s8_err}"
    );

    // D. Negative control 2: remove BF16 while keeping INT8 + OS tile permission.
    let int8_only_spec = build_cpu_spec(
        2003,
        &x86_full,
        false,
        CpuAmxSupport {
            os_tile_perm: true,
            int8: true,
            bf16: false,
            fp16: false,
        },
    );
    let int8_only_target = CpuTarget::from_device_spec(&int8_only_spec).unwrap();
    assert!(int8_only_target.has_x86_amx());
    assert!(int8_only_target.has_x86_amx_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32));
    assert!(!int8_only_target.has_x86_amx_atom(
        MatrixElem::BF16,
        MatrixElem::BF16,
        MatrixElem::F32
    ));

    // BF16 MUST fail closed on INT8-only AMX target.
    let bf_on_i8_em = CpuSimdEmitter::from_device_spec(&int8_only_spec, "p4_bf_on_i8").unwrap();
    assert!(
        lower_scheduled_kernel(&bf_on_i8_em, &bf_kernel, &bf_ctx).is_err(),
        "AMX BF16 must fail closed when BF16 is removed while INT8 is kept"
    );
    // INT8 still activates cleanly and never emits `_tile_dpbf16ps`.
    let s8_on_i8_em = CpuSimdEmitter::from_device_spec(&int8_only_spec, "p4_s8_on_i8").unwrap();
    lower_scheduled_kernel(&s8_on_i8_em, &s8_kernel, &s8_ctx)
        .expect("AMX S8 must succeed on INT8-only AMX target");
    let s8_only_c = s8_on_i8_em.try_finish_c_source().unwrap();
    assert!(s8_only_c.contains("_tile_dpbssd("));
    assert!(!s8_only_c.contains("_tile_dpbf16ps("));

    // E. Negative control 3: unmoded (`mode_edge_index = None`) dense atom NEVER
    // silently activates AMX even on a full-AMX target, AND `PlanBuilder` refuses
    // to commit an unadvertised unmoded atom against a mode-gated AMX DeviceSpec.
    let unmoded_bf16 = MatrixAtomSpec::new_dense(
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
    assert_eq!(unmoded_bf16.mode_edge_index, None);
    let (id, mut caps_unmoded, limits, floor, hierarchy) = full_amx_spec.clone().into_parts();
    caps_unmoded.matrix_atoms.push(unmoded_bf16.clone());
    let unmoded_device =
        DeviceSpec::try_new(id, caps_unmoded, limits, floor, hierarchy).expect("unmoded spec");
    let (unmoded_kernel, unmoded_ctx, _) = build_cpu_tiled_contract_kernel(
        unmoded_device,
        16,
        16,
        32,
        unmoded_bf16,
        OperandFormat::dense(dense(DType::BF16), DType::BF16),
        DType::BF16,
        DType::F32,
    );
    let unmoded_em = CpuSimdEmitter::from_device_spec(&full_amx_spec, "p4_unmoded_bf16").unwrap();
    lower_scheduled_kernel(&unmoded_em, &unmoded_kernel, &unmoded_ctx)
        .expect("unmoded SIMD fallback lowers cleanly");
    let unmoded_c = unmoded_em.try_finish_c_source().unwrap();
    for forbidden in [
        "_tile_loadconfig(",
        "_tile_zero(",
        "_tile_dpbf16ps(",
        "_tile_dpbssd(",
        "_tile_stored(",
        "_tile_release()",
    ] {
        assert!(
            !unmoded_c.contains(forbidden),
            "unmoded atom must never emit `{forbidden}`"
        );
    }
}

// ============================================================================
// 2. x86 AVX2 pairwise dot (`VPMADDUBSW`) probe projection & exact sign-bit split
// ============================================================================

#[test]
fn p4_x86_avx2_pairwise_dot_from_probe_and_overflow_reconstruction_oracle() {
    // A. Exhaustive mathematical identity over all 256 * 256 (u8, i8) byte pairs
    // matching `provider_closure.py`.
    for u in 0u16..=255 {
        for s in -128i32..=127 {
            let lo = i32::from(u & 0x7F) * s;
            let hi = i32::from(u >> 7) * s;
            assert!(
                (-32_768..=32_767).contains(&(2 * lo)),
                "low-7-bit pair sum must fit i16 without saturation for u={u}, s={s}"
            );
            assert!(
                (-32_768..=32_767).contains(&(2 * hi)),
                "high-bit pair sum must fit i16 without saturation for u={u}, s={s}"
            );
            assert_eq!(lo + 128 * hi, i32::from(u) * s);
        }
    }
    // Saturation witness: two unsigned 255 * signed 127 = 64,770 != i16::MAX (32,767).
    assert_eq!(2 * 255 * 127, 64_770);
    assert_ne!(2 * 255 * 127, i32::from(i16::MAX));

    // B. Real `CpuTarget::from_probe` on AVX2-only x86_64 (no AVX-512, no VNNI).
    let avx2_only_info = x86_info(true, false, false, false, false);
    let avx2_target = CpuTarget::from_probe(&avx2_only_info).expect("AVX2-only CpuTarget");
    assert_eq!(avx2_target.arch, CpuArchKind::X86_64);
    assert_eq!(avx2_target.simd_lanes, 8);
    assert!(avx2_target.is_avx2_tier());
    assert!(!avx2_target.has_x86_vnni_u8s8());
    assert!(!avx2_target.has_x86_vnni_s8s8());
    assert_eq!(
        avx2_target.packed_dots,
        vec![PackedDotSpec {
            lanes_per_acc: 2,
            input_bits: 8,
            intermediate_bits: 16,
            acc_bits: 32,
            saturates_intermediate: true,
            saturates_acc: false,
            packed_4x8_input: true,
            hardware_accelerated: true,
            sign_modes: vec![PackedDotSignMode::MixedSignedness],
        }]
    );

    // Discovery DeviceSpec preserves the exact AVX2 pairwise spec without claiming direct 32-bit VNNI.
    let avx2_spec = build_cpu_spec(3001, &avx2_only_info, false, CpuAmxSupport::NONE);
    assert!(
        avx2_spec.legal_packed_dots().is_empty(),
        "saturating 16-bit pairwise dot must not be advertised as a direct 32-bit dot"
    );
    let avx2_from_spec = CpuTarget::from_device_spec(&avx2_spec).unwrap();
    assert_eq!(avx2_from_spec.packed_dots, avx2_target.packed_dots);

    // B1. U4×S8 and U7×S8 fit i16 pairwise sum [-32512, 32258] -> Direct16BitPairwise.
    for bounds in [Int8ValueBounds::U4, Int8ValueBounds::U7] {
        assert_eq!(
            avx2_target
                .select_packed_dot_lowering(
                    PackedDotSignMode::MixedSignedness,
                    bounds,
                    Int8ValueBounds::S8,
                    PackedDotOverflowPolicy::FailClosed,
                )
                .unwrap(),
            PackedDotLowering::Direct16BitPairwise {
                sign_mode: PackedDotSignMode::MixedSignedness,
            }
        );
    }

    // B2. Full U8×S8 saturates i16 -> MUST fail closed under FailClosed.
    let sat_err = avx2_target
        .select_packed_dot_lowering(
            PackedDotSignMode::MixedSignedness,
            Int8ValueBounds::U8,
            Int8ValueBounds::S8,
            PackedDotOverflowPolicy::FailClosed,
        )
        .expect_err("full u8×s8 must fail closed on AVX2 pairwise dot");
    assert!(sat_err.contains("is_intermediate_overflow_free"), "{sat_err}");

    // B3. Full U8×S8 under SafeWidenOrSplit -> SignBitSplit16Bit with exact witness.
    assert_eq!(
        avx2_target
            .select_packed_dot_lowering(
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::SafeWidenOrSplit,
            )
            .unwrap(),
        PackedDotLowering::SignBitSplit16Bit
    );

    // Emit & execute AVX2 pairwise (U7×S8) and sign-bit split (U8×S8) kernels,
    // verifying both C11 + asm witnesses and exact bit results including acc wrap.
    let run_avx2_dot = |a_word: u32,
                        b_word: u32,
                        acc_init: i32,
                        a_bounds: Int8ValueBounds,
                        policy: PackedDotOverflowPolicy| {
        let em = CpuSimdEmitter::with_target(avx2_target.clone(), "p4_avx2_dot");
        let out_base = em.load_buf_base(0);
        let a = em.const_u32(a_word);
        let b = em.const_u32(b_word);
        let acc = em.const_s32(acc_init);
        let res = em
            .dp4a_bounded_s32(
                a,
                b,
                acc,
                PackedDotSignMode::MixedSignedness,
                a_bounds,
                Int8ValueBounds::S8,
                policy,
            )
            .unwrap();
        let tid = em.tid_x();
        em.st_global_u32(
            out_base,
            em.mul_u32(tid, em.const_u32(4)),
            em.bitcast_s32_to_u32(res),
        );
        let c_src = em.try_finish_c_source().unwrap();
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, vec![0u8; 8 * 4]);
        em.execute(&mut mem, &CpuExecParams::default()).unwrap();
        let lane0 = mem.read_u32(0, 0).unwrap() as i32;
        for l in 0..8 {
            assert_eq!(mem.read_u32(0, l).unwrap() as i32, lane0);
        }
        (lane0, c_src)
    };

    let (u7_val, u7_c) = run_avx2_dot(
        pack_u8x4([127, 127, 127, 127]),
        pack_i8x4([127, 127, -128, -128]),
        0,
        Int8ValueBounds::U7,
        PackedDotOverflowPolicy::FailClosed,
    );
    assert_eq!(u7_val, 2 * 127 * 127 + 2 * 127 * (-128));
    assert!(u7_c.contains("#define SEISMIC_TARGET_AVX2 1"));
    assert!(u7_c.contains("#define SEISMIC_TARGET_X86_VNNI 0"));
    assert!(u7_c.contains("_mm256_maddubs_epi16("));

    let (pos_split, split_c) = run_avx2_dot(
        pack_u8x4([255, 255, 0, 0]),
        pack_i8x4([127, 127, 0, 0]),
        0,
        Int8ValueBounds::U8,
        PackedDotOverflowPolicy::SafeWidenOrSplit,
    );
    assert_eq!(pos_split, 64_770, "2 * 255 * 127 must not saturate to 32767");
    assert!(split_c.contains("_mm256_slli_epi32("));

    let (neg_split, _) = run_avx2_dot(
        pack_u8x4([255, 255, 0, 0]),
        pack_i8x4([-128, -128, 0, 0]),
        0,
        Int8ValueBounds::U8,
        PackedDotOverflowPolicy::SafeWidenOrSplit,
    );
    assert_eq!(neg_split, -65_280, "2 * 255 * -128 must not saturate to -32768");

    let (wrap_split, _) = run_avx2_dot(
        pack_u8x4([255, 255, 255, 255]),
        pack_i8x4([127, 127, 127, 127]),
        i32::MAX,
        Int8ValueBounds::U8,
        PackedDotOverflowPolicy::SafeWidenOrSplit,
    );
    assert_eq!(wrap_split, i32::MAX.wrapping_add(4 * 255 * 127));

    // C. Negative control: portable x86_64 WITHOUT AVX2 contributes ZERO dot specs.
    let portable_info = x86_info(false, false, false, false, false);
    let portable_target = CpuTarget::from_probe(&portable_info).unwrap();
    assert_eq!(portable_target.simd_lanes, 4);
    assert!(portable_target.packed_dots.is_empty());
    assert!(portable_target
        .select_packed_dot_lowering(
            PackedDotSignMode::MixedSignedness,
            Int8ValueBounds::U7,
            Int8ValueBounds::S8,
            PackedDotOverflowPolicy::FailClosed,
        )
        .is_err());
    assert_eq!(
        portable_target
            .select_packed_dot_lowering(
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::SafeWidenOrSplit,
            )
            .unwrap(),
        PackedDotLowering::WidenedExact {
            sign_mode: PackedDotSignMode::MixedSignedness,
        }
    );

    // D. Positive control: AVX-512 VNNI probe selects Direct32Bit (`vpdpbusd`) for full U8×S8.
    let vnni_info = x86_info(true, true, true, false, false);
    let vnni_target = CpuTarget::from_probe(&vnni_info).unwrap();
    assert_eq!(vnni_target.simd_lanes, 16);
    assert!(vnni_target.has_x86_vnni_u8s8());
    assert_eq!(
        vnni_target
            .select_packed_dot_lowering(
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::FailClosed,
            )
            .unwrap(),
        PackedDotLowering::Direct32Bit {
            sign_mode: PackedDotSignMode::MixedSignedness,
        }
    );
    let vnni_spec = build_cpu_spec(3002, &vnni_info, false, CpuAmxSupport::NONE);
    let legal = vnni_spec.legal_packed_dots();
    assert_eq!(legal.len(), 1);
    assert_eq!(legal[0].sign(), PackedDotSignMode::MixedSignedness);
}

// ============================================================================
// 3. Arm DotProd vs I8MM removal & SME streaming-mode isolation
// ============================================================================

#[test]
fn p4_arm_dotprod_vs_i8mm_removal_and_sme_isolation() {
    // A. DotProd + I8MM: both `sdot` and `usdot` authorized; `smmla`/`bfmmla` withheld.
    let arm_full_info = arm_info(true, true, true);
    let arm_full = CpuTarget::from_probe(&arm_full_info).unwrap();
    assert!(arm_full.has_arm_sdot());
    assert!(arm_full.has_arm_usdot());
    assert!(!arm_full.has_arm_smmla());
    assert!(!arm_full.has_arm_bfmmla());
    assert_eq!(arm_full.simd_lanes, 4);
    assert_eq!(
        arm_full
            .select_packed_dot_lowering(
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::FailClosed,
            )
            .unwrap(),
        PackedDotLowering::Direct32Bit {
            sign_mode: PackedDotSignMode::MixedSignedness,
        }
    );

    // B. Negative control: remove I8MM while keeping DotProd.
    let arm_dot_only_info = arm_info(true, false, true);
    let arm_dot_only = CpuTarget::from_probe(&arm_dot_only_info).unwrap();
    assert!(arm_dot_only.has_arm_sdot());
    assert!(arm_dot_only.has_packed_dot_32bit(PackedDotSignMode::UnsignedUnsigned));
    assert!(!arm_dot_only.has_arm_usdot());
    assert!(!arm_dot_only.has_arm_smmla());
    assert_eq!(
        arm_dot_only
            .select_packed_dot_lowering(
                PackedDotSignMode::SignedSigned,
                Int8ValueBounds::S8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::FailClosed,
            )
            .unwrap(),
        PackedDotLowering::Direct32Bit {
            sign_mode: PackedDotSignMode::SignedSigned,
        }
    );
    assert!(
        arm_dot_only
            .select_packed_dot_lowering(
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::FailClosed,
            )
            .is_err(),
        "removing I8MM must fail closed on MixedSignedness under FailClosed"
    );
    assert_eq!(
        arm_dot_only
            .select_packed_dot_lowering(
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::SafeWidenOrSplit,
            )
            .unwrap(),
        PackedDotLowering::WidenedExact {
            sign_mode: PackedDotSignMode::MixedSignedness,
        }
    );

    // Build and verify BOTH DotProd+I8MM and DotProd-only kernels on extreme u8×s8 inputs.
    let build_arm_mixed_kernel = |target: CpuTarget, name: &str| {
        let em = CpuSimdEmitter::with_target(target, name);
        let a_base = em.load_buf_base(0);
        let b_base = em.load_buf_base(1);
        let out_base = em.load_buf_base(2);
        let tid = em.tid_x();
        let off = em.mul_u32(tid, em.const_u32(4));
        let a = em.ld_global_u32(a_base, off, false);
        let b = em.ld_global_u32(b_base, off, false);
        let acc = em.const_s32(0);
        let res = em
            .dp4a_bounded_s32(
                a,
                b,
                acc,
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::SafeWidenOrSplit,
            )
            .unwrap();
        em.st_global_u32(out_base, off, em.bitcast_s32_to_u32(res));
        em
    };

    let em_with_i8mm = build_arm_mixed_kernel(arm_full, "p4_arm_with_i8mm");
    let em_no_i8mm = build_arm_mixed_kernel(arm_dot_only, "p4_arm_no_i8mm");

    let c_with = em_with_i8mm.try_finish_c_source().unwrap();
    let c_no = em_no_i8mm.try_finish_c_source().unwrap();
    assert!(c_with.contains("#define SEISMIC_TARGET_ARM_USDOT 1"));
    assert!(c_with.contains("#define SEISMIC_TARGET_ARM_I8MM 1"));
    assert!(c_no.contains("#define SEISMIC_TARGET_ARM_SDOT 1"));
    assert!(c_no.contains("#define SEISMIC_TARGET_ARM_USDOT 0"));
    assert!(c_no.contains("#define SEISMIC_TARGET_ARM_I8MM 0"));

    let a_words = [
        pack_u8x4([255, 255, 255, 255]),
        pack_u8x4([255, 255, 0, 0]),
        pack_u8x4([200, 129, 128, 127]),
        pack_u8x4([0, 1, 254, 255]),
    ];
    let b_words = [
        pack_i8x4([127, 127, 127, 127]),
        pack_i8x4([-128, -128, 0, 0]),
        pack_i8x4([127, -128, -1, 100]),
        pack_i8x4([-128, 127, -127, 126]),
    ];
    let expected: [i32; 4] = std::array::from_fn(|l| {
        let ab = a_words[l].to_le_bytes();
        let bb = b_words[l].to_le_bytes();
        (0..4).fold(0i32, |acc, i| {
            acc.wrapping_add(i32::from(ab[i]).wrapping_mul(i32::from(bb[i] as i8)))
        })
    });
    assert_eq!(expected[0], 129_540);
    assert_eq!(expected[1], -65_280);

    for em in [&em_with_i8mm, &em_no_i8mm] {
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, a_words.iter().flat_map(|w| w.to_le_bytes()).collect());
        mem.set_bytes(1, b_words.iter().flat_map(|w| w.to_le_bytes()).collect());
        mem.set_bytes(2, vec![0u8; 16]);
        em.execute(&mut mem, &CpuExecParams::default()).unwrap();
        for l in 0..4 {
            assert_eq!(mem.read_u32(2, l).unwrap() as i32, expected[l]);
        }
    }

    // Native compilation & execution on AArch64 hosts verifies the widened NEON C path
    // (`SEISMIC_TARGET_ARM_USDOT == 0`) produces bit-exact results on real hardware.
    #[cfg(all(unix, target_arch = "aarch64"))]
    {
        let compiled = em_no_i8mm
            .compile_native()
            .expect("compile DotProd-only widened mixed-sign kernel on AArch64");
        let mut out = [0i32; 4];
        let bufs = [
            a_words.as_ptr() as u64,
            b_words.as_ptr() as u64,
            out.as_mut_ptr() as u64,
        ];
        // SAFETY: `a_words`, `b_words`, `out` are 4 × 4 bytes matching `block_x = 4`.
        unsafe { compiled.call(&bufs, &[], [0, 0, 0], 4) };
        assert_eq!(out, expected);
    }

    // C. SME2 streaming-mode isolation: discovery adds `StreamingMatrix` edge without
    // changing ordinary NEON 4-lane width or fabricating unverified SME matrix atoms.
    let sme_spec = build_cpu_spec(4001, &arm_dot_only_info, true, CpuAmxSupport::NONE);
    assert_eq!(
        sme_spec.dialect_floor(),
        DialectVersionFloor::CpuIsa {
            arch: CpuArchKind::Aarch64,
            simd_lanes: 4,
        }
    );
    assert_eq!(sme_spec.capabilities().execution_mode_edges.len(), 1);
    assert_eq!(
        sme_spec.capabilities().execution_mode_edges[0].kind,
        ExecutionModeKind::StreamingMatrix
    );
    assert!(sme_spec.capabilities().matrix_atoms.is_empty());

    // Ordinary 4-lane NEON target refuses entering `StreamingMatrix` mode scope.
    let sme_em = CpuSimdEmitter::from_device_spec(&sme_spec, "p4_sme_isolated").unwrap();
    assert_eq!(sme_em.target().simd_lanes, 4);
    assert!(
        sme_em
            .with_execution_mode_scope(sme_spec.capabilities().execution_mode_edges[0], |_| Ok(()))
            .is_err(),
        "4-lane non-SME2 emitter must refuse StreamingMatrix scope"
    );

    // Explicit SME2 target refuses nesting `StreamingMatrix` inside a loop and refuses
    // NEON widening fallback while in streaming mode.
    let sme2_target = CpuTarget::from_isa(CpuIsa::ArmSme2);
    assert!(
        sme2_target
            .select_packed_dot_lowering(
                PackedDotSignMode::UnsignedUnsigned,
                Int8ValueBounds::U8,
                Int8ValueBounds::U8,
                PackedDotOverflowPolicy::SafeWidenOrSplit,
            )
            .is_err(),
        "NEON widening must fail closed in SME2 streaming mode"
    );
    let sme2_em = CpuSimdEmitter::with_target(sme2_target, "p4_sme2_loop_guard");
    let sme_edge = sme2_em.target().execution_mode_edges[0];
    let loop_err = sme2_em.for_loop_u32(
        sme2_em.const_u32(0),
        sme2_em.const_u32(2),
        sme2_em.const_u32(1),
        None,
        |b, _| b.with_execution_mode_scope(sme_edge, |_| Ok(())),
    );
    assert!(
        loop_err.is_err(),
        "StreamingMatrix scope inside loop must fail closed"
    );
}

// ============================================================================
// 4. All 54 signed 16×16 panel tail shapes + 792 worker/packet assignments
// ============================================================================

#[test]
fn p4_signed_16x16_panels_54_tail_shapes_and_arbitrary_worker_packet_coverage() {
    // A. All 54 signed 16×16 panel shapes `(m, n, k) ∈ {1, 15, 16} × {1, 15, 16} × {1, 3, 4, 5, 63, 64}`
    // matching `provider_closure.py::signed_byte_panels()`.
    let s8_spec = MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 64,
        a: MatrixElem::S8,
        b: MatrixElem::S8,
        acc: MatrixElem::S32,
        scope: MatrixAtomScope::Thread,
        required_subgroup_size: None,
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    // Build ONE reusable parameterized 16×16×64 S8 MMA kernel with runtime (m, n, k) params.
    let host_target = if cfg!(target_arch = "aarch64") {
        CpuTarget::from_probe(&arm_info(true, false, false)).unwrap()
    } else {
        CpuTarget::from_probe(&x86_info(true, false, false, false, false)).unwrap()
    };
    let em = CpuSimdEmitter::with_target(host_target, "p4_s8_panel_54");
    let a_base = em.load_buf_base(0);
    let b_base = em.load_buf_base(1);
    let c_base = em.load_buf_base(2);
    let m_val = em.load_param_u32(0);
    let n_val = em.load_param_u32(1);
    let k_val = em.load_param_u32(2);
    let c_stride = em.load_param_u64(3);

    let acc = em.mma_zero(&s8_spec).unwrap();
    let acc = em
        .mma_step(
            &s8_spec,
            &MmaOperand::DeviceTensorTile {
                base: a_base,
                byte_offset: em.const_u64(0),
                rows: m_val,
                cols: k_val,
                row_stride_elems: k_val,
                transpose: false,
                elem_dtype: MatrixElem::S8,
                access_mode: Default::default(),
            },
            &MmaOperand::DeviceTensorTile {
                base: b_base,
                byte_offset: em.const_u64(0),
                rows: n_val,
                cols: k_val,
                row_stride_elems: k_val,
                transpose: true,
                elem_dtype: MatrixElem::S8,
                access_mode: Default::default(),
            },
            acc,
            None,
        )
        .unwrap();
    em.mma_store_global_masked(
        &s8_spec,
        &acc,
        c_base,
        em.const_u32(0),
        c_stride,
        m_val,
        n_val,
    )
    .unwrap();

    #[cfg(unix)]
    let native_panel = em
        .compile_native()
        .expect("compile parameterized S8 16x16 panel kernel natively");

    let sentinel: i32 = 0x5A5A_5A5A_u32 as i32;
    let mut shapes_checked = 0usize;
    for m in [1usize, 15, 16] {
        for n in [1usize, 15, 16] {
            for k in [1usize, 3, 4, 5, 63, 64] {
                let mut a_mat = vec![0i8; m * k];
                let mut b_mat = vec![0i8; n * k];
                for r in 0..m {
                    for t in 0..k {
                        a_mat[r * k + t] = (((r * 43 + t * 71) % 256) as i32 - 128) as i8;
                    }
                }
                for c in 0..n {
                    for t in 0..k {
                        b_mat[c * k + t] = (((c * 67 + t * 13) % 256) as i32 - 128) as i8;
                    }
                }

                // 1. Independent AMX VNNI packed panel bit-exactness check (all 256 cells incl. padding).
                let mut pa = [0i8; 1024];
                let mut pb = [0i8; 1024];
                for t in 0..k {
                    for r in 0..m {
                        pa[64 * r + t] = a_mat[r * k + t];
                    }
                    for c in 0..n {
                        pb[64 * (t / 4) + 4 * c + (t % 4)] = b_mat[c * k + t];
                    }
                }
                let mut expected_16x16 = [0i32; 256];
                for r in 0..16 {
                    for c in 0..16 {
                        let mut packed_dot = 0i32;
                        for g in 0..16 {
                            for i in 0..4 {
                                packed_dot = packed_dot.wrapping_add(
                                    i32::from(pa[64 * r + 4 * g + i])
                                        .wrapping_mul(i32::from(pb[64 * g + 4 * c + i])),
                                );
                            }
                        }
                        let scalar_dot = if r < m && c < n {
                            (0..k).fold(0i32, |s, t| {
                                s.wrapping_add(
                                    i32::from(a_mat[r * k + t])
                                        .wrapping_mul(i32::from(b_mat[c * k + t])),
                                )
                            })
                        } else {
                            0
                        };
                        assert_eq!(
                            packed_dot.to_le_bytes(),
                            scalar_dot.to_le_bytes(),
                            "AMX packed layout mismatch for shape ({m}, {n}, {k}) at ({r}, {c})"
                        );
                        expected_16x16[r * 16 + c] = scalar_dot;
                    }
                }

                // 2. `SimdVm` execution on padded 16×16 output buffer with sentinel guard cells.
                let mut mem = CpuExecMemory::new();
                mem.set_bytes(0, a_mat.iter().map(|&v| v as u8).collect());
                mem.set_bytes(1, b_mat.iter().map(|&v| v as u8).collect());
                mem.set_bytes(2, sentinel.to_le_bytes().repeat(256));
                em.execute_active(
                    &mut mem,
                    &CpuExecParams {
                        u32_params: HashMap::from([(0, m as u32), (1, n as u32), (2, k as u32)]),
                        u64_params: HashMap::from([(3, 64u64)]),
                        ..Default::default()
                    },
                    1,
                )
                .expect("execute S8 panel in SimdVm");
                let vm_out = mem.bytes(2).unwrap();
                for r in 0..16 {
                    for c in 0..16 {
                        let off = (r * 16 + c) * 4;
                        let got = i32::from_le_bytes(vm_out[off..off + 4].try_into().unwrap());
                        let exp = if r < m && c < n {
                            expected_16x16[r * 16 + c]
                        } else {
                            sentinel
                        };
                        assert_eq!(
                            got, exp,
                            "SimdVm S8 panel mismatch for ({m}, {n}, {k}) at ({r}, {c})"
                        );
                    }
                }

                // 3. Native compiled C11 + SIMD execution on the host CPU across ALL 54 shapes.
                #[cfg(unix)]
                {
                    let words = [m as u64, n as u64, k as u64, 64u64];
                    let mut native_out = [sentinel; 256];
                    let bufs = [
                        a_mat.as_ptr() as u64,
                        b_mat.as_ptr() as u64,
                        native_out.as_mut_ptr() as u64,
                    ];
                    // SAFETY: buffers match the runtime (m, n, k, stride=64) params.
                    unsafe { native_panel.call(&bufs, &words, [0, 0, 0], 1) };
                    for r in 0..16 {
                        for c in 0..16 {
                            let exp = if r < m && c < n {
                                expected_16x16[r * 16 + c]
                            } else {
                                sentinel
                            };
                            assert_eq!(
                                native_out[r * 16 + c], exp,
                                "Native C S8 panel mismatch for ({m}, {n}, {k}) at ({r}, {c})"
                            );
                        }
                    }
                }

                shapes_checked += 1;
            }
        }
    }
    assert_eq!(shapes_checked, 54);

    // B. Exhaustive 792 worker/lane/element packet assignment check (`provider_closure.py::packets`).
    let mut packet_checks = 0usize;
    for workers in [1usize, 3, 10] {
        for lanes in [1usize, 4, 8, 16] {
            for n in 0usize..=65 {
                let mut touched = Vec::with_capacity(n);
                let packets = n.div_ceil(lanes);
                for worker in 0..workers {
                    let mut p = worker;
                    while p < packets {
                        for i in (p * lanes)..((p + 1) * lanes) {
                            if i < n {
                                touched.push(i);
                            }
                        }
                        p += workers;
                    }
                }
                touched.sort_unstable();
                assert_eq!(touched, (0..n).collect::<Vec<_>>());
                packet_checks += 1;
            }
        }
    }
    assert_eq!(packet_checks, 792);

    // C. Concrete 41 elements across 10 workers with 4-lane packets (11 packets, 1 active lane
    // in the final packet) executed through real emitted `__grid` (static + dynamic) and `SimdVm`.
    let n_elems = 41u32;
    let lanes = 4u32;
    let num_packets = n_elems.div_ceil(lanes); // 11 packets
    assert_eq!(num_packets, 11);

    let vec_target = if cfg!(target_arch = "aarch64") {
        CpuTarget::from_probe(&arm_info(true, false, false)).unwrap()
    } else {
        CpuTarget::from_probe(&x86_info(false, false, false, false, false)).unwrap()
    };
    assert_eq!(vec_target.simd_lanes, 4);

    let vec_em = CpuSimdEmitter::with_target(vec_target, "p4_41_elems_10_workers");
    let in_base = vec_em.load_buf_base(0);
    let out_base = vec_em.load_buf_base(1);
    let n_param = vec_em.load_param_u32(0);
    let cta_x = vec_em.ctaid_x();
    let tid = vec_em.tid_x();
    let idx = vec_em.add_u32(vec_em.mul_u32(cta_x, vec_em.const_u32(lanes)), tid);
    let in_bounds = vec_em.cmp_u32(SimtCmp::Lt, idx, n_param);
    vec_em.exit_unless(in_bounds).expect("exit_unless");
    let byte_off = vec_em.mul_u32(idx, vec_em.const_u32(4));
    let x = vec_em.ld_global_u32(in_base, byte_off, false);
    let y = vec_em.add_u32(vec_em.mul_u32(x, vec_em.const_u32(3)), idx);
    vec_em.st_global_u32(out_base, byte_off, y);

    let input_vals: Vec<u32> = (0..48u32).map(|i| i * 7 + 11).collect();
    let guard_val = 0xDEAD_BEEFu32;

    // 1. SimdVm execution across all 11 packets.
    let mut vm_mem = CpuExecMemory::new();
    vm_mem.set_bytes(0, input_vals.iter().flat_map(|v| v.to_le_bytes()).collect());
    vm_mem.set_bytes(1, guard_val.to_le_bytes().repeat(48));
    for p in 0..num_packets {
        vec_em
            .execute_active(
                &mut vm_mem,
                &CpuExecParams {
                    ctaid: [p, 0, 0],
                    u32_params: HashMap::from([(0, n_elems)]),
                    ..Default::default()
                },
                lanes as usize,
            )
            .expect("execute 4-lane packet in SimdVm");
    }
    for i in 0..48u32 {
        let got = vm_mem.read_u32(1, i as usize).unwrap();
        let exp = if i < n_elems {
            input_vals[i as usize].wrapping_mul(3).wrapping_add(i)
        } else {
            guard_val
        };
        assert_eq!(got, exp, "SimdVm 41-elem mismatch at {i}");
    }

    // 2. Native C11 `__grid` dispatch across 10 workers (both static & atomic work-stealing).
    #[cfg(unix)]
    {
        let compiled = vec_em
            .compile_native()
            .expect("compile 41-elem 4-lane kernel natively");
        let grid_fn = compiled.grid_entry();
        let words = [u64::from(n_elems)];
        let mut seen_workers = HashSet::new();
        for dynamic in [false, true] {
            let mut out = vec![guard_val; 48];
            let bufs = [input_vals.as_ptr() as u64, out.as_mut_ptr() as u64];
            let mut next_tile = 0u64;
            let next_ptr = if dynamic {
                &mut next_tile as *mut u64
            } else {
                std::ptr::null_mut()
            };
            for worker_id in 0..10u32 {
                // SAFETY: disjoint elements written strictly within 0..41 < 48.
                unsafe {
                    grid_fn(
                        bufs.as_ptr(),
                        words.as_ptr(),
                        num_packets,
                        1,
                        1,
                        lanes,
                        worker_id,
                        10,
                        next_ptr,
                    );
                }
                seen_workers.insert(worker_id);
            }
            for i in 0..48u32 {
                let exp = if i < n_elems {
                    input_vals[i as usize].wrapping_mul(3).wrapping_add(i)
                } else {
                    guard_val
                };
                assert_eq!(
                    out[i as usize], exp,
                    "Native __grid (dynamic={dynamic}) 41-elem mismatch at {i}"
                );
            }
        }
        assert_eq!(seen_workers.len(), 10);
    }
}

// ============================================================================
// 5. AVX-512 `sv_exp2_f32` minimax polynomial on `[-0.5, 0.5]` (< 1.0 ULP)
// ============================================================================

#[test]
fn p4_avx512_sv_exp2_f32_minimax_polynomial_on_half_interval_is_sub_ulp() {
    // Verify the exact emitted AVX-512 C11 source carries the `[-0.5, 0.5]`
    // degree-6 minimax coefficients (never the mis-scaled `[0, 1]` `1.8775767e-3f`).
    let vnni_target = CpuTarget::from_probe(&x86_info(true, true, true, false, false)).unwrap();
    let em = CpuSimdEmitter::with_target(vnni_target, "p4_avx512_exp2_poly");
    let a = em.const_f32(-0.46875);
    let _y = em.exp2_f32(a);
    let c_src = em.try_finish_c_source().expect("emit AVX-512 exp2 C source");
    assert!(
        !c_src.contains("1.8775767e-3f"),
        "AVX-512 sv_exp2_f32 must not use [0, 1] polynomial coefficient 1.8775767e-3f"
    );
    for coeff in [
        "1.535345364e-4f",
        "1.339883427e-3f",
        "9.618436918e-3f",
        "5.550332740e-2f",
        "2.402264774e-1f",
        "6.931471825e-1f",
    ] {
        assert!(
            c_src.contains(coeff),
            "AVX-512 sv_exp2_f32 missing minimax coefficient {coeff}"
        );
    }

    // Exact IEEE-754 binary32 FMA model of `sv_exp2_f32`'s AVX-512 branch.
    let eval_avx512_exp2 = |va: f32| -> f32 {
        if va.is_nan() {
            return va;
        }
        let x = va.min(128.0f32).max(-150.0f32);
        let n = x.round_ties_even();
        let f = x - n;
        let p = 1.535345364e-4f32.mul_add(f, 1.339883427e-3f32);
        let p = p.mul_add(f, 9.618436918e-3f32);
        let p = p.mul_add(f, 5.550332740e-2f32);
        let p = p.mul_add(f, 2.402264774e-1f32);
        let p = p.mul_add(f, 6.931471825e-1f32);
        let p = p.mul_add(f, 1.0f32);
        // Exact `_mm512_scalef_ps(p, n)`: `p * 2^n` with exact IEEE-754 rounding.
        (f64::from(p) * (2.0f64).powi(n as i32)) as f32
    };

    let ulp_error = |got: f32, exact: f64| -> f64 {
        let nearest = exact as f32;
        let nb = nearest.to_bits();
        let ulp = f64::from(nearest) - f64::from(f32::from_bits(nb - 1));
        (f64::from(got) - exact).abs() / ulp
    };

    // 1. Live-silicon regression witness at `f = -0.46875` (`0x3f38fbaf`, not `0x3f38fac6`).
    let reg = eval_avx512_exp2(-0.46875f32);
    assert_eq!(reg.to_bits(), 0x3f38_fbaf, "exact bit match at f=-0.46875");
    assert!(ulp_error(reg, (-0.46875f64).exp2()) < 1.0);

    // 2. All 16 `scalar::native_off_center_samples(Exp2F32)` lanes (`-0.46875 + i*0.0625`).
    for i in 0..16 {
        let x = -0.468_75f32 + (i as f32) * 0.0625f32;
        let got = eval_avx512_exp2(x);
        let exact = f64::from(x).exp2();
        let u = ulp_error(got, exact);
        assert!(
            u <= 1.0,
            "off-center lane {i} (x={x}) exceeded 1.0 ULP: got={:#010x} err={u:.4} ULP",
            got.to_bits()
        );
    }

    // 3. Dense 20,001-point sweep across `[-0.5, 0.5]` (including `-0.5`, `0.0`, `+0.5`).
    let mut max_ulp_half = 0.0f64;
    for i in 0..=20_000 {
        let f = -0.5f32 + (i as f32) / 20_000.0f32;
        let got = eval_avx512_exp2(f);
        let u = ulp_error(got, f64::from(f).exp2());
        max_ulp_half = max_ulp_half.max(u);
    }
    assert!(
        max_ulp_half < 1.0,
        "max ULP on [-0.5, 0.5] must be < 1.0 (got {max_ulp_half:.4})"
    );

    // 4. Full normal range sweep across `[-126.0, 127.0]` (12,650 points).
    let mut max_ulp_full = 0.0f64;
    for i in 0..=12_650 {
        let x = -126.0f32 + (i as f32) * (253.0f32 / 12_650.0f32);
        let got = eval_avx512_exp2(x);
        let u = ulp_error(got, f64::from(x).exp2());
        max_ulp_full = max_ulp_full.max(u);
    }
    assert!(
        max_ulp_full < 1.0,
        "max ULP on [-126.0, 127.0] must be < 1.0 (got {max_ulp_full:.4})"
    );

    // 5. Half-integer ties (`round_ties_even` keeps `f ∈ {-0.5, +0.5}`) and
    // subnormal scaling (`-126.5, -135.25, -149.0`).
    for &x in &[-2.5f32, -1.5, -0.5, 0.5, 1.5, 2.5] {
        let got = eval_avx512_exp2(x);
        let u = ulp_error(got, f64::from(x).exp2());
        assert!(
            u < 1.0,
            "half-integer tie x={x} exceeded 1.0 ULP: got={:#010x} err={u:.4} ULP",
            got.to_bits()
        );
    }
    assert_eq!(
        eval_avx512_exp2(-149.0f32).to_bits(),
        1u32,
        "2^-149 must equal smallest positive subnormal f32 (0x00000001)"
    );
    for &x in &[-126.5f32, -135.25] {
        let got = eval_avx512_exp2(x);
        let exact = f64::from(x).exp2();
        let nearest = exact as f32;
        assert!(
            got.to_bits().abs_diff(nearest.to_bits()) <= 1,
            "subnormal x={x} differed by >1 ULP: got={:#010x}, nearest={:#010x}",
            got.to_bits(),
            nearest.to_bits()
        );
    }

    // 6. Active-lane mask/tail control: `_mm512_maskz_scalef_ps(km, ...)` and
    // `_mm512_mask_mov_ps(r, (__mmask16)(km & nan_m), va)` zero inactive lanes
    // even when inactive lanes hold NaN or +Inf.
    assert!(c_src.contains("_mm512_maskz_scalef_ps(km, p, n)"));
    assert!(c_src.contains("_mm512_mask_mov_ps(r, (__mmask16)(km & nan_m), va)"));
    let mask_em = CpuSimdEmitter::with_target(
        CpuTarget::from_probe(&x86_info(true, true, true, false, false)).unwrap(),
        "p4_avx512_exp2_mask_tail",
    );
    let in_b = mask_em.load_buf_base(0);
    let out_b = mask_em.load_buf_base(1);
    let tid = mask_em.tid_x();
    let off = mask_em.mul_u32(tid, mask_em.const_u32(4));
    let xv = mask_em.ld_global_f32(in_b, off);
    let yv = mask_em.exp2_f32(xv);
    mask_em.st_global_f32(out_b, off, yv);

    let mut inputs = [0.0f32; 16];
    for i in 0..11 {
        inputs[i] = -0.468_75f32 + (i as f32) * 0.0625f32;
    }
    inputs[11] = f32::NAN;
    inputs[12] = f32::INFINITY;
    inputs[13] = f32::NEG_INFINITY;
    inputs[14] = -149.0;
    inputs[15] = 128.0;
    let guard_bits = 0xDEAD_BEEFu32;
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, inputs.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect());
    mem.set_bytes(1, guard_bits.to_le_bytes().repeat(16));
    mask_em
        .execute_active(&mut mem, &CpuExecParams::default(), 11)
        .expect("execute partial 11/16 active-lane exp2");
    for i in 0..16 {
        let got_bits = mem.read_u32(1, i).unwrap();
        if i < 11 {
            let got = f32::from_bits(got_bits);
            let u = ulp_error(got, f64::from(inputs[i]).exp2());
            assert!(u <= 1.0, "active lane {i} err={u:.4} ULP");
        } else {
            assert_eq!(got_bits, guard_bits, "inactive tail lane {i} must remain untouched");
        }
    }

    // 7. Exact identities & boundary semantics.
    assert_eq!(eval_avx512_exp2(0.0f32).to_bits(), 1.0f32.to_bits());
    for n in -126i32..=127 {
        let expected = f32::from_bits(((n + 127) as u32) << 23);
        assert_eq!(
            eval_avx512_exp2(n as f32).to_bits(),
            expected.to_bits(),
            "exact integer power 2^{n}"
        );
    }
    assert!(eval_avx512_exp2(f32::NAN).is_nan());
    assert_eq!(eval_avx512_exp2(128.0f32), f32::INFINITY);
    assert_eq!(eval_avx512_exp2(f32::INFINITY), f32::INFINITY);
    assert_eq!(eval_avx512_exp2(-150.0f32), 0.0f32);
    assert_eq!(eval_avx512_exp2(f32::NEG_INFINITY), 0.0f32);
}

