//! CPU SIMD / Matrix floor ISA & execution parity audit for `seismic-codegen::cpu`.
//!
//! Verifies across all 3 CPU ISAs (`ArmNeonSdot`, `ArmSme2`, `X86Avx512Vnni`):
//! 1. Native SIMD lane width (`4` on NEON, `16` on SME2 & AVX-512 VNNI — never scalar).
//! 2. Real `ScheduledKernel` lowering + exact floor-ISA emission (`sdot`/`smmla`/`ld1`,
//!    `fmopa`/`smopa`/`ld1w`, `vpdpbusd`/`vfmadd231ps`/`vpternlogd`/`vmovdqu32`).
//! 3. Real 64-bit acquire/release atomics (`ldar`/`stlr`, `mov`+`mfence`) and signed
//!    `MaxS32`/`MinS32` (`(-1, 0) == 0`).
//! 4. Guarded `Stmt::If` load safety (OOB load on untaken branch never executes).
//! 5. Fail-closed (`Err`) on GPU-only ops (`cp_async_*`, `ldmatrix_x4`, `cvt_e2m1x2_f16x2`,
//!    block-scaled GPU MMA) with zero silent fallback.
//! 6. In-process SIMD numerical execution parity against independent Rust reference math.

use seismic_codegen::cpu::{CpuDeviceInfo, CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter, CpuTarget};
use seismic_codegen::lower::{lower_scheduled_graph, lower_scheduled_kernel, LoweringContext};
use seismic_codegen::{AtomicRmw, MemScope, MmaFragRole, MmaOperand, SimtBuilder};
use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, MemoryOrdering, PrecisionContract, PureBinaryOp, PureExpr,
    RegionParam, RegionValue, Stmt, StmtId, SymExpr, SyncScope, TensorId, ValId, WorkDomainId,
    WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    CpuArchKind, DecodePlacement, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    ExecutableOperandRecipe, GroupFold, HardExecutionLimits, MatrixAtomScope, MatrixAtomSpec,
    MatrixElem, MatrixLayoutTransparency, MatrixScaleFormat, MatrixScaleSupport,
    OnChipHierarchySpec, OperandFormat, OperandView, PackedFloat, PhysicalIdentity,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge,
    ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode, ValueResidency,
};

const ALL_CPU_ISAS: [CpuIsa; 3] = [
    CpuIsa::ArmNeonSdot,
    CpuIsa::ArmSme2,
    CpuIsa::X86Avx512Vnni,
];

// Exercise optional instructions with explicit permissions. The basic dot
// presets alone do not imply half-precision FMA or integer matrix multiply.
fn cpu_with_optional_instructions(isa: CpuIsa) -> CpuTarget {
    match isa {
        CpuIsa::ArmNeonSdot => {
            let mut target = CpuTarget::from_isa(isa);
            target.native_f16_fma = true;
            target.matrix_atoms.push(cpu_atom(
                2, 2, 8, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixScaleSupport::None,
            ));
            target
        }
        CpuIsa::X86Avx512Vnni => CpuTarget::from_probe(&CpuDeviceInfo {
            arch: "x86_64",
            has_avx512f: true,
            has_avx512vnni: true,
            has_avx512fp16: true,
            ..Default::default()
        }).unwrap(),
        CpuIsa::ArmSme2 => CpuTarget::from_isa(isa),
    }
}

fn cpu_atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    scale_support: MatrixScaleSupport,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Thread,
        required_subgroup_size: None,
        scale_support,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn cpu_target(isa: CpuIsa, mmas: Vec<MatrixAtomSpec>) -> DeviceSpec {
    let lanes = isa.native_simd_lanes();
    let arch = match isa {
        CpuIsa::X86Avx512Vnni => CpuArchKind::X86_64,
        _ => CpuArchKind::Aarch64,
    };
    DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: isa.target_str().to_string(),
        },
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
            matrix_atoms: mmas,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                shader_fma_float32: true,
                ..Default::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 64,
            max_local_size: [64, 64, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 1,
                max_warps_per_sm: 16,
                max_regs_per_thread: 32,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa { arch, simd_lanes: lanes },
        OnChipHierarchySpec::default(),
    )
    .expect("valid CPU DeviceSpec")
}

fn cpu_mapping(isa: CpuIsa) -> ExecutionMapping {
    ExecutionMapping::CpuSimd {
        worker_axis: 0,
        simd_axis: 1,
        simd_lanes: isa.native_simd_lanes(),
    }
}

fn build_cpu_scheduled_kernel(
    isa: CpuIsa,
    precision: PrecisionContract,
    domains: Vec<WorkDomainKind>,
    graph: ScheduledGraph,
    mmas: Vec<MatrixAtomSpec>,
) -> ScheduledKernel {
    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let work_domains = domains
        .into_iter()
        .enumerate()
        .map(|(i, kind)| WorkDomainRecord {
            id: WorkDomainId(i as u32),
            kind,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        })
        .collect();
    let prog = LoopProgram {
        source_hash: 0xC900_51AD,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision,
        work_domains,
    };
    let budget = ResourceBudget {
        regs_per_thread: 16,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
    };
    let mut pb = PlanBuilder::new(&prog, cpu_target(isa, mmas));
    pb.push_kernel(
        graph,
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [isa.native_simd_lanes(), 1, 1],
        budget,
    )
    .expect("valid CPU scheduled kernel");
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("artifact finishes cleanly");
    match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        other => panic!("expected Kernel node, got {other:?}"),
    }
}

fn synthetic_tensor_ordinals(count: usize) -> std::collections::HashMap<TensorId, usize> {
    (0..count).map(|i| (TensorId(i as u32), i)).collect()
}

/// Helper: pack two IEEE-754 f16 values into a single u32 (lo, hi).
fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    fn to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x007F_FFFF;
        if v == 0.0 {
            return sign;
        }
        let h_exp = ((exp + 15) as u16) << 10;
        sign | h_exp | ((mant >> 13) as u16)
    }
    u32::from(to_f16(lo)) | (u32::from(to_f16(hi)) << 16)
}

#[test]
fn native_simd_lanes_match_hardware_vector_width() {
    let neon = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "lanes_neon");
    let sme2 = CpuSimdEmitter::new(CpuIsa::ArmSme2, "lanes_sme2");
    let avx = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "lanes_avx512");

    assert_eq!(neon.native_simd_lanes(), 4);
    assert_eq!(neon.subgroup_size(), 4);
    assert_eq!(CpuIsa::ArmNeonSdot.vector_bits(), 128);

    assert_eq!(sme2.native_simd_lanes(), 16);
    assert_eq!(sme2.subgroup_size(), 16);
    assert_eq!(CpuIsa::ArmSme2.vector_bits(), 512);

    assert_eq!(avx.native_simd_lanes(), 16);
    assert_eq!(avx.subgroup_size(), 16);
    assert_eq!(CpuIsa::X86Avx512Vnni.vector_bits(), 512);
}

#[test]
fn swar_4bit_scheduled_kernel_emits_native_simd_and_matches_numerical_reference() {
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32 format");
    let swar_recipe = ExecutableOperandRecipe::try_new(
        f32_fmt,
        OperandView::SwarPacked {
            bits: 4,
            magic_bias: 0x6400_6400,
            target: PackedFloat::F16x2,
            needs_prmt: false,
        },
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid 4-bit SWAR recipe");

    // 4 words (16 bytes) loaded by lane 0 in one v4.u32 iteration (`k_extent = 32` -> `k_bytes = 16`).
    // Each word carries two 4-bit nibbles in the low nibble of each 16-bit half:
    //   nibble -> 0x6400 | n -> f16(1024.0 + n)
    // With x = 0.0625 (= 1/16): (1024 + n) * 1/16 = 64.0 + n/16.
    //   lo sum = 256 + (1+3+5+7)/16 = 257.0 (exact in f16)
    //   hi sum = 256 + (2+4+6+8)/16 = 257.25 (exact in f16)
    //   total  = 514.25 (exact in f16 and f32).
    let w_nibbles: [(u16, u16); 4] = [(1, 2), (3, 4), (5, 6), (7, 8)];
    let w_words: Vec<u32> = w_nibbles
        .iter()
        .map(|&(lo, hi)| u32::from(lo) | (u32::from(hi) << 16))
        .collect();
    let x_words_16th = vec![pack_f16x2(0.0625, 0.0625); 4];
    let expected_sum = 514.25f32;

    for isa in ALL_CPU_ISAS {
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: operands::projection(seismic_operand::DType::F16, swar_recipe.clone()),
                    tile_m: 1,
                    tile_n: 16,
                    tile_k: 32,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: true,
                    smem_swizzle: None,
                },
                mapping: cpu_mapping(isa),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        };

        let kernel = build_cpu_scheduled_kernel(
            isa,
            PrecisionContract::default_fidelity_margin(),
            vec![WorkDomainKind::Contraction],
            graph,
            vec![],
        );

        let emitter = CpuSimdEmitter::with_target(
            cpu_with_optional_instructions(isa),
            format!("swar_4bit_{}", isa.target_str()),
        );
        let ctx = LoweringContext {
            abi: seismic_codegen::lower::AbiLayout {
                // k_bytes = 16 -> lane 0 processes 16B, lanes >= 1 masked off
                k_extent: Some(32),
                tensor_ordinals: synthetic_tensor_ordinals(3),
                ..seismic_codegen::lower::AbiLayout::default()
            },
            ..Default::default()
        };
        lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("SWAR 4-bit lowers cleanly on CPU");
        let c_src = emitter.finish_c_source();
        assert!(!c_src.is_empty());

        // In-process SIMD execution parity on the ACTUAL generated scheduled kernel.
        let mut mem = CpuExecMemory::new();
        mem.set_u32s(0, &w_words);
        mem.set_u32s(1, &x_words_16th);
        mem.set_f32s(2, &[0.0; 4]);
        emitter
            .execute(&mut mem, &CpuExecParams::default())
            .expect("SWAR 4-bit executes cleanly");

        let got = mem.read_f32(2, 0).expect("read scheduled kernel output[0]");
        assert_eq!(
            got, expected_sum,
            "scheduled SWAR 4-bit mismatch on {isa:?}: got {got}, expected {expected_sum}"
        );
    }

    // Multi-packet software-pipelined SWAR 4-bit execution parity (exercises the
    // 2-packet pipelined main loop + 4 independent accumulators + subgroup butterfly reduction).
    for isa in ALL_CPU_ISAS {
        let lanes = isa.native_simd_lanes() as usize;
        let packets = lanes * 3; // 2-packet main loop + 1-packet tail per lane
        let mut w_multi = Vec::with_capacity(packets * 4);
        let mut x_multi = Vec::with_capacity(packets * 4);
        for _ in 0..packets {
            w_multi.extend_from_slice(&w_words);
            x_multi.extend_from_slice(&x_words_16th);
        }
        let expected_multi = expected_sum * (packets as f32);

        let kernel = build_cpu_scheduled_kernel(
            isa,
            PrecisionContract::default_fidelity_margin(),
            vec![WorkDomainKind::Contraction],
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: operands::projection(seismic_operand::DType::F16, swar_recipe.clone()),
                        tile_m: 1,
                        tile_n: 1,
                        tile_k: (packets * 32) as u32,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
                        smem_swizzle: None,
                    },
                    mapping: cpu_mapping(isa),
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Global(TensorId(2)),
                        consumers: vec![],
                    }],
                }],
            },
            vec![],
        );

        let emitter = CpuSimdEmitter::new(isa, "swar_4bit_pipelined_multi_packet");
        let ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          k_extent: Some((packets * 32) as u32),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
        lower_scheduled_kernel(&emitter, &kernel, &ctx)
            .expect("multi-packet SWAR lowers cleanly on CPU");
        let mut mem = CpuExecMemory::new();
        mem.set_u32s(0, &w_multi);
        mem.set_u32s(1, &x_multi);
        mem.set_f32s(2, &[0.0; 4]);
        emitter
            .execute(&mut mem, &CpuExecParams::default())
            .expect("multi-packet SWAR executes cleanly");
        let got = mem.read_f32(2, 0).expect("read multi-packet output[0]");
        assert!(
            (got - expected_multi).abs() < 1e-2,
            "multi-packet SWAR mismatch on {isa:?}: got {got}, expected {expected_multi}"
        );
    }
}

#[test]
fn dp4a_s32_and_mma_floor_instructions_and_numerical_execution_parity() {
    let s8_spec = cpu_atom(16, 16, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixScaleSupport::None);
    let f16_spec = cpu_atom(16, 16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixScaleSupport::None);

    // Signed i8x4 dot product: [-3, 2, 7, -1] · [4, -5, 1, -8] = -12 - 10 + 7 + 8 = -7.
    // Accumulated onto init = 10 -> 3.
    let a_s8_word = u32::from_le_bytes([(-3i8) as u8, 2u8, 7u8, (-1i8) as u8]);
    let b_s8_word = u32::from_le_bytes([4u8, (-5i8) as u8, 1u8, (-8i8) as u8]);
    let expected_dp4a: i32 = 10 + (-3 * 4 + 2 * -5 + 7 * 1 + -1 * -8);
    assert_eq!(expected_dp4a, 3);

    // F16x2 MMA: (1.5, -2.0) · (4.0, 3.0) = 6.0 - 6.0 = 0.0; second word (2.0, 0.5) · (3.0, 4.0) = 6.0 + 2.0 = 8.0.
    let a_f16_w0 = pack_f16x2(1.5, -2.0);
    let b_f16_w0 = pack_f16x2(4.0, 3.0);
    let a_f16_w1 = pack_f16x2(2.0, 0.5);
    let b_f16_w1 = pack_f16x2(3.0, 4.0);
    let expected_f16_mma: f32 = 8.0;

    for isa in ALL_CPU_ISAS {
        let e = CpuSimdEmitter::with_target(
            cpu_with_optional_instructions(isa),
            format!("dp4a_and_mma_{}", isa.target_str()),
        );
        let out_dp4a = e.load_buf_base(0);
        let out_s8_mma = e.load_buf_base(1);
        let out_f16_mma = e.load_buf_base(2);

        // 1. dp4a_s32
        let a_reg = e.const_u32(a_s8_word);
        let b_reg = e.const_u32(b_s8_word);
        let acc_init = e.const_s32(10);
        let dp = e.dp4a_s32(a_reg, b_reg, acc_init).expect("dp4a_s32");
        let dp_f = e.cvt_s32_to_f32(dp);
        let tid = e.tid_x();
        e.st_global_f32(out_dp4a, e.mul_u32(tid, e.const_u32(4)), dp_f);

        // 2. S8 -> S32 MMA with masked epilogue (`valid_n = 3` so lanes >= 3 keep sentinel!).
        let s8_acc = e.mma_zero(&s8_spec).expect("s8 mma_zero");
        let s8_a = MmaOperand::OpaqueFragment(
            e.mma_pack_fragment(MmaFragRole::A, MatrixElem::S8, &[a_reg, a_reg])
                .expect("pack s8 A"),
        );
        let s8_b = MmaOperand::OpaqueFragment(
            e.mma_pack_fragment(MmaFragRole::B, MatrixElem::S8, &[b_reg, b_reg])
                .expect("pack s8 B"),
        );
        let s8_acc = e
            .mma_step(&s8_spec, &s8_a, &s8_b, s8_acc, None)
            .expect("s8 mma_step");
        e.mma_store_global_masked(
            &s8_spec,
            &s8_acc,
            out_s8_mma,
            e.const_u32(0),
            e.const_u64(64),
            e.const_u32(1),
            e.const_u32(3),
        )
        .expect("s8 mma_store_global_masked");

        // 3. F16 -> F32 MMA with masked epilogue (`valid_n = 2`).
        let f16_acc = e.mma_zero(&f16_spec).expect("f16 mma_zero");
        let f16_a = MmaOperand::OpaqueFragment(
            e.mma_pack_fragment(
                MmaFragRole::A,
                MatrixElem::F16,
                &[e.const_u32(a_f16_w0), e.const_u32(a_f16_w1)],
            )
            .expect("pack f16 A"),
        );
        let f16_b = MmaOperand::OpaqueFragment(
            e.mma_pack_fragment(
                MmaFragRole::B,
                MatrixElem::F16,
                &[e.const_u32(b_f16_w0), e.const_u32(b_f16_w1)],
            )
            .expect("pack f16 B"),
        );
        let f16_acc = e
            .mma_step(&f16_spec, &f16_a, &f16_b, f16_acc, None)
            .expect("f16 mma_step");
        e.mma_store_global_masked(
            &f16_spec,
            &f16_acc,
            out_f16_mma,
            e.const_u32(0),
            e.const_u64(64),
            e.const_u32(1),
            e.const_u32(2),
        )
        .expect("f16 mma_store_global_masked");

        let c_src = e.finish_c_source();
        assert!(!c_src.is_empty());

        // Execute and verify numerical outputs + masked tail safety!
        let lanes = isa.native_simd_lanes() as usize;
        let sentinel_i32 = 0x1234_5678u32;
        let sentinel_f32 = -999.0f32;
        let mut mem = CpuExecMemory::new();
        mem.set_f32s(0, &vec![0.0; lanes]);
        mem.set_u32s(1, &vec![sentinel_i32; lanes]);
        mem.set_f32s(2, &vec![sentinel_f32; lanes]);

        e.execute(&mut mem, &CpuExecParams::default())
            .expect("dp4a + MMA kernel executes cleanly");

        for lane in 0..lanes {
            assert_eq!(
                mem.read_f32(0, lane).unwrap(),
                expected_dp4a as f32,
                "dp4a_s32 mismatch on {isa:?} lane {lane}"
            );
            if lane < 3 {
                // Two words of [-3,2,7,-1]·[4,-5,1,-8] = 2 * (-7) = -14.
                assert_eq!(
                    mem.read_i32(1, lane).unwrap(),
                    -14,
                    "S8 MMA mismatch on {isa:?} lane {lane}"
                );
            } else {
                assert_eq!(
                    mem.read_u32(1, lane).unwrap(),
                    sentinel_i32,
                    "masked S8 MMA over-stored tail lane {lane} on {isa:?}"
                );
            }
            if lane < 2 {
                assert_eq!(
                    mem.read_f32(2, lane).unwrap(),
                    expected_f16_mma,
                    "F16 MMA mismatch on {isa:?} lane {lane}"
                );
            } else {
                assert_eq!(
                    mem.read_f32(2, lane).unwrap(),
                    sentinel_f32,
                    "masked F16 MMA over-stored tail lane {lane} on {isa:?}"
                );
            }
        }
    }
}

#[test]
fn acquire_release_u64_and_signed_max_min_s32_isa_and_execution() {
    // 1. Lower a real ScheduledKernel with:
    //    - while (load_acquire_sys_u64(slot[0]) == 0) {}
    //    - store_release_dev_u64(slot[1], 42)
    //    - atomic MaxS32(buf_1[0], 0)
    //    - atomic MinS32(buf_1[1], -1)
    let cond_block = Block {
        scope: ControlScopeId(1),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![(
            StmtId(0),
            Stmt::Atomic {
                scope_id: ControlScopeId(1),
                dst_val: ValId(1),
                op: AtomicOp::LoadAcquireU64,
                tensor: TensorId(0),
                indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                args: vec![],
                ordering: MemoryOrdering::Acquire,
                scope: SyncScope::System,
                dtype: DType::U64,
                slot_view: None,
            },
        )],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let while_poll = Stmt::While {
        domain: WorkDomainId(0),
        cond_block,
        cond: PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(PureExpr::Val(ValId(1))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(0))),
            dtype: DType::Bool,
        },
        carries: vec![],
        body: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
    };
    let release_store = Stmt::Atomic {
        scope_id: ControlScopeId(0),
        dst_val: ValId(2),
        op: AtomicOp::StoreReleaseU64,
        tensor: TensorId(0),
        indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
        args: vec![PureExpr::Const(ReferenceScalar::U64(0xCAFE_BABE_0000_0042))],
        ordering: MemoryOrdering::Release,
        scope: SyncScope::Device,
        dtype: DType::U64,
        slot_view: None,
    };
    let signed_max = Stmt::Atomic {
        scope_id: ControlScopeId(0),
        dst_val: ValId(3),
        op: AtomicOp::Max,
        tensor: TensorId(1),
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        args: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        ordering: MemoryOrdering::AcqRel,
        scope: SyncScope::Device,
        dtype: DType::I32,
        slot_view: None,
    };
    let signed_min = Stmt::Atomic {
        scope_id: ControlScopeId(0),
        dst_val: ValId(4),
        op: AtomicOp::Min,
        tensor: TensorId(1),
        indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
        args: vec![PureExpr::Const(ReferenceScalar::U32((-1i32) as u32))],
        ordering: MemoryOrdering::AcqRel,
        scope: SyncScope::System,
        dtype: DType::I32,
        slot_view: None,
    };

    let root_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (StmtId(0), while_poll),
            (StmtId(1), release_store),
            (StmtId(2), signed_max),
            (StmtId(3), signed_min),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(2);
    ctx.abi.tensor_elem_bytes.insert(TensorId(0), 8);
    ctx.abi.tensor_elem_bytes.insert(TensorId(1), 4);

    for isa in ALL_CPU_ISAS {
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: root_block.clone(),
                },
                mapping: cpu_mapping(isa),
                outputs: vec![],
            }],
        };
        let kernel = build_cpu_scheduled_kernel(
            isa,
            PrecisionContract::default_fidelity_margin(),
            vec![WorkDomainKind::ControlLoop],
            graph,
            vec![],
        );

        let emitter = CpuSimdEmitter::new(isa, format!("atomics_{}", isa.target_str()));
        lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("atomics kernel lowers");
        let c_src = emitter.finish_c_source();
        assert!(!c_src.is_empty());

        // Execute: slot[0] = 1 (already ready so while exits immediately),
        // buf_1[0] = -1 (MaxS32(-1, 0) MUST produce 0, never -1!),
        // buf_1[1] = 0 (MinS32(0, -1) MUST produce -1, never 0!).
        let mut mem = CpuExecMemory::new();
        mem.set_u64s(0, &[1, 0]);
        mem.set_u32s(1, &[(-1i32) as u32, 0]);
        emitter
            .execute(&mut mem, &CpuExecParams::default())
            .expect("atomics kernel executes");

        assert_eq!(
            mem.read_u64(0, 1).unwrap(),
            0xCAFE_BABE_0000_0042,
            "store_release_u64 mismatch on {isa:?}"
        );
        assert_eq!(
            mem.read_i32(1, 0).unwrap(),
            0,
            "signed MaxS32(-1, 0) must equal 0 on {isa:?}"
        );
        assert_eq!(
            mem.read_i32(1, 1).unwrap(),
            -1,
            "signed MinS32(0, -1) must equal -1 on {isa:?}"
        );
    }
}

#[test]
fn guarded_stmt_if_load_never_touches_oob_memory_and_preserves_fma_vs_mul_add() {
    // if (idx < 4) { load buf_1[idx] } else { 0.0 }
    // followed by store of fma(v, 2.0, 1.0) to buf_2[0]
    let if_stmt = Stmt::If {
        cond: PureExpr::Binary {
            op: PureBinaryOp::Lt,
            lhs: Box::new(PureExpr::Val(ValId(0))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(4))),
            dtype: DType::Bool,
        },
        then_block: Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![(
                StmtId(1),
                Stmt::Load {
                    scope: ControlScopeId(1),
                    dst: ValId(1),
                    tensor: TensorId(1),
                    indices: vec![PureExpr::Val(ValId(0))],
                    dtype: DType::F32,
                    component: None,
                },
            )],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        else_block: Block {
            scope: ControlScopeId(2),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        joins: vec![(
            RegionParam::Scalar(ValId(2), DType::F32),
            RegionValue::Scalar(PureExpr::Val(ValId(1)), DType::F32),
            RegionValue::Scalar(PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())), DType::F32),
        )],
    };

    let fma_stmt = Stmt::Let {
        dst: ValId(3),
        dtype: DType::F32,
        expr: PureExpr::Fma {
            a: Box::new(PureExpr::Val(ValId(2))),
            b: Box::new(PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits()))),
            c: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
            dtype: DType::F32,
        },
    };
    let store_stmt = Stmt::Store {
        scope: ControlScopeId(0),
        tensor: TensorId(2),
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        value: PureExpr::Val(ValId(3)),
    };

    let block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![
            (StmtId(0), if_stmt),
            (StmtId(2), fma_stmt),
            (StmtId(3), store_stmt),
        ],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(3);
    ctx.abi.tensor_elem_bytes.insert(TensorId(1), 4);
    ctx.abi.tensor_elem_bytes.insert(TensorId(2), 4);
    ctx.abi.param_words.insert(ValId(0), 0);

    for isa in ALL_CPU_ISAS {
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: block.clone(),
                },
                mapping: cpu_mapping(isa),
                outputs: vec![],
            }],
        };

        let emitter = CpuSimdEmitter::new(isa, format!("guarded_if_{}", isa.target_str()));
        lower_scheduled_graph(&emitter, &graph, &ctx).expect("guarded if lowers cleanly");
        let c_src = emitter.finish_c_source();
        assert!(!c_src.is_empty());

        // Case A: idx = 99 (out of bounds for 4-element buf_1). Untaken branch must NOT fault!
        let mut mem_oob = CpuExecMemory::new();
        mem_oob.set_f32s(1, &[10.0, 20.0, 30.0, 40.0]);
        mem_oob.set_f32s(2, &[-1.0]);
        let mut params_oob = CpuExecParams::default();
        params_oob.u32_params.insert(0, 99);
        emitter
            .execute(&mut mem_oob, &params_oob)
            .expect("OOB untaken branch must not fault");
        assert_eq!(
            mem_oob.read_f32(2, 0).unwrap(),
            1.0, // fma(0.0, 2.0, 1.0)
            "else branch result mismatch on {isa:?}"
        );

        // Case B: idx = 2 (in bounds -> buf_1[2] = 30.0 -> fma(30.0, 2.0, 1.0) = 61.0).
        let mut mem_in = CpuExecMemory::new();
        mem_in.set_f32s(1, &[10.0, 20.0, 30.0, 40.0]);
        mem_in.set_f32s(2, &[-1.0]);
        let mut params_in = CpuExecParams::default();
        params_in.u32_params.insert(0, 2);
        emitter
            .execute(&mut mem_in, &params_in)
            .expect("in-bounds guarded load succeeds");
        assert_eq!(
            mem_in.read_f32(2, 0).unwrap(),
            61.0,
            "then branch result mismatch on {isa:?}"
        );
    }
}

#[test]
fn gpu_only_ops_fail_closed_with_zero_silent_fallback() {
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    let nvfp4_mma = cpu_atom(
        16,
        8,
        64,
        MatrixElem::NvFp4,
        MatrixElem::NvFp4,
        MatrixElem::F32,
        MatrixScaleSupport::BlockScaled {
            group_elems: 16,
            scale_vec_factor: 4,
            scale_format: MatrixScaleFormat::Ue4m3,
        },
    );

    for isa in ALL_CPU_ISAS {
        let e = CpuSimdEmitter::new(isa, "fail_closed_audit");
        let base = e.load_buf_base(0);
        let zero = e.const_u32(0);
        let pred = e.const_pred(true);

        // 1. Direct GPU-only trait methods fail closed.
        assert!(
            e.cp_async_g2s_16b(
                zero,
                seismic_codegen::Window16B::verified(base, zero, "cpu_fail_closed_test"),
                pred,
            )
            .is_err(),
            "cp_async_g2s_16b must fail closed on {isa:?}"
        );
        assert!(
            e.cp_async_commit().is_err(),
            "cp_async_commit must fail closed on {isa:?}"
        );
        assert!(
            e.cp_async_wait_group(0).is_err(),
            "cp_async_wait_group must fail closed on {isa:?}"
        );
        assert!(
            e.ldmatrix_x4(zero, false).is_err(),
            "ldmatrix_x4 must fail closed on {isa:?}"
        );
        assert!(
            e.cvt_e2m1x2_f16x2(zero, 0).is_err(),
            "cvt_e2m1x2_f16x2 must fail closed on {isa:?}"
        );
        assert!(
            e.mma_zero(&nvfp4_mma).is_err(),
            "block-scaled GPU NVFP4 MMA must fail closed on {isa:?}"
        );
        assert!(
            e.atomic_rmw_u32(AtomicRmw::CasU32, MemScope::Device, base, zero, zero, None).is_err(),
            "CasU32 without cmp operand must fail closed on {isa:?}"
        );

        // 2. Lowering a ScheduledGraph with SM120-only block-scaled NVFP4 MMA fails closed.
        let nvfp4_mma_recipe = ExecutableOperandRecipe::try_new(
            nvfp4_fmt.clone(),
            OperandView::DirectNative(MatrixElem::NvFp4),
            Some(GroupFold {
                group_elems: 16,
                has_min_bias: false,
                has_external_tensor_scale: true,
            }),
            DecodePlacement::InRegister,
            Some(nvfp4_mma.clone()),
            None,
            vec![],
            false,
        )
        .expect("valid NVFP4 block-scaled MMA recipe");
        let gpu_mma_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), nvfp4_mma_recipe.clone()), (TensorId(1), nvfp4_mma_recipe)],
                    tile_m: 16,
                    tile_n: 8,
                    tile_k: 64,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: true,
                    smem_swizzle: None,
                },
                mapping: cpu_mapping(isa),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        };
        let ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(16),
                          n_extent: Some(8),
                          k_extent: Some(64),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
        let err = lower_scheduled_graph(
            &CpuSimdEmitter::new(isa, "nvfp4_mma_fail"),
            &gpu_mma_graph,
            &ctx,
        )
        .expect_err("block-scaled GPU NVFP4 MMA ScheduledGraph must fail closed on CPU");
        assert!(
            err.contains("block-scaled")
                || err.contains("cp_async")
                || err.contains("unsupported")
                || err.contains("priced TilePipelineSpec"),
            "unexpected error on {isa:?}: {err}"
        );
    }
}

#[test]
fn cpu_transcendentals_u64_divrem_bitnot_and_signed_minmax_execute_accurately() {
    for isa in ALL_CPU_ISAS {
        let e = CpuSimdEmitter::new(isa, format!("math_int_ops_{}", isa.target_str()));
        let out_base = e.load_buf_base(0);
        let x = e.const_f32(2.0);
        let lx = e.log_f32(x);
        let cx = e.cos_f32(x);
        let sx = e.sin_f32(x);
        e.st_global_f32(out_base, e.const_u32(0), lx);
        e.st_global_f32(out_base, e.const_u32(64), cx);
        e.st_global_f32(out_base, e.const_u32(128), sx);

        let a64 = e.const_u64(100_000_000_007);
        let b64 = e.const_u64(10);
        let q64 = e.div_u64(a64, b64);
        let r64 = e.rem_u64(a64, b64);
        e.st_global_u32(out_base, e.const_u32(192), e.cvt_u64_to_u32(r64));
        e.st_global_u32(
            out_base,
            e.const_u32(256),
            e.cvt_u64_to_u32(e.rem_u64(q64, e.const_u64(1000))),
        );

        let inv = e.not_u32(e.const_u32(0x00FF_00FF));
        let mn = e.min_i32(e.const_u32((-5i32) as u32), e.const_u32(3));
        let mx = e.max_i32(e.const_u32((-5i32) as u32), e.const_u32(3));
        e.st_global_u32(out_base, e.const_u32(320), inv);
        e.st_global_u32(out_base, e.const_u32(384), mn);
        e.st_global_u32(out_base, e.const_u32(448), mx);

        let mut mem = CpuExecMemory::new();
        mem.set_u32s(0, &[0u32; 128]);
        e.execute(&mut mem, &CpuExecParams::default())
            .expect("CPU VM execution succeeds");

        assert!((mem.read_f32(0, 0).unwrap() - 2.0f32.ln()).abs() < 1e-6);
        assert!((mem.read_f32(0, 16).unwrap() - 2.0f32.cos()).abs() < 1e-6);
        assert!((mem.read_f32(0, 32).unwrap() - 2.0f32.sin()).abs() < 1e-6);
        assert_eq!(mem.read_u32(0, 48).unwrap(), 7);
        assert_eq!(mem.read_u32(0, 64).unwrap(), 0);
        assert_eq!(mem.read_u32(0, 80).unwrap(), !0x00FF_00FFu32);
        assert_eq!(mem.read_u32(0, 96).unwrap(), (-5i32) as u32);
        assert_eq!(mem.read_u32(0, 112).unwrap(), 3);
    }
}

#[test]
fn native_c_simd_compile_dlopen_matches_reference_bit_for_bit() {
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32 format");
    let swar_recipe = ExecutableOperandRecipe::try_new(
        f32_fmt,
        OperandView::SwarPacked {
            bits: 4,
            magic_bias: 0x6400_6400,
            target: PackedFloat::F16x2,
            needs_prmt: false,
        },
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid 4-bit SWAR recipe");

    let w_nibbles: [(u16, u16); 4] = [(1, 2), (3, 4), (5, 6), (7, 8)];
    let w_words: Vec<u32> = w_nibbles
        .iter()
        .map(|&(lo, hi)| u32::from(lo) | (u32::from(hi) << 16))
        .collect();
    let x_words_16th = vec![pack_f16x2(0.0625, 0.0625); 4];
    let expected_packet_sum = 514.25f32;

    // 1. Live native compilation + dlopen execution of Seismic-compiled multi-packet SWAR kernel.
    for isa in ALL_CPU_ISAS {
        let lanes = isa.native_simd_lanes() as usize;
        let packets = lanes * 3;
        let mut w_multi = Vec::with_capacity(packets * 4);
        let mut x_multi = Vec::with_capacity(packets * 4);
        for _ in 0..packets {
            w_multi.extend_from_slice(&w_words);
            x_multi.extend_from_slice(&x_words_16th);
        }

        let kernel = build_cpu_scheduled_kernel(
            isa,
            PrecisionContract::default_fidelity_margin(),
            vec![WorkDomainKind::Contraction],
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: operands::projection(seismic_operand::DType::F16, swar_recipe.clone()),
                        tile_m: 1,
                        tile_n: 1,
                        tile_k: (packets * 32) as u32,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
                        smem_swizzle: None,
                    },
                    mapping: cpu_mapping(isa),
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Global(TensorId(2)),
                        consumers: vec![],
                    }],
                }],
            },
            vec![],
        );

        let emitter = CpuSimdEmitter::new(isa, format!("native_swar_4bit_{}", isa.target_str()));
        let ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          k_extent: Some((packets * 32) as u32),
                          tensor_ordinals: synthetic_tensor_ordinals(3),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
        lower_scheduled_kernel(&emitter, &kernel, &ctx)
            .expect("Seismic SWAR kernel lowers cleanly on CPU");

        let c_src = emitter.finish_c_source();
        let entry = emitter.c_entry_name();
        assert!(c_src.contains("#ifdef __aarch64__\n#include <arm_neon.h>\n#endif"));
        assert!(c_src.contains("#ifdef __x86_64__\n#include <immintrin.h>\n#endif"));
        assert!(c_src.contains("seismic_avx512_mask16"));
        assert!(
            !c_src.contains("_mm512_storeu_si512") && !c_src.contains("_mm512_storeu_ps"),
            "AVX-512 helpers must use masked loads/stores bounded by lanes to prevent stack overflow when SEISMIC_LANES < 16"
        );
        assert!(c_src.contains(&format!(
            "void {entry}(const uint64_t* __restrict__ bufs, const uint64_t* __restrict__ words, uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x)"
        )));

        // Reference execution via SimdVm.
        let mut ref_mem = CpuExecMemory::new();
        ref_mem.set_u32s(0, &w_multi);
        ref_mem.set_u32s(1, &x_multi);
        ref_mem.set_f32s(2, &[0.0; 4]);
        emitter
            .execute(&mut ref_mem, &CpuExecParams::default())
            .expect("reference VM executes cleanly");
        let ref_val = ref_mem.read_f32(2, 0).expect("read ref output[0]");

        // Live native shared-library compilation (`cc -O3 -march=native -shared`) + `dlopen`.
        let compiled = emitter
            .compile_native()
            .expect("native C11+SIMD compilation and dlopen succeed");

        let mut native_mem = CpuExecMemory::new();
        native_mem.set_u32s(0, &w_multi);
        native_mem.set_u32s(1, &x_multi);
        native_mem.set_f32s(2, &[0.0; 4]);
        compiled
            .execute_memory(&mut native_mem, &CpuExecParams::default())
            .expect("native machine code executes cleanly");
        let native_val = native_mem.read_f32(2, 0).expect("read native output[0]");

        let max_err = (native_val - ref_val).abs();
        assert_eq!(
            native_val.to_bits(),
            ref_val.to_bits(),
            "native ARM64/SIMD vs reference mismatch on {isa:?}: native={native_val} (0x{:08x}), ref={ref_val} (0x{:08x}), max_err={max_err:e}",
            native_val.to_bits(),
            ref_val.to_bits()
        );
        assert!((native_val - expected_packet_sum * (packets as f32)).abs() < 1e-2);

        // Also verify direct zero-overhead `CpuKernelFn` call.
        let mut out_direct = [0.0f32; 4];
        let bufs = [
            w_multi.as_ptr() as u64,
            x_multi.as_ptr() as u64,
            out_direct.as_mut_ptr() as u64,
        ];
        unsafe {
            compiled.call(&bufs, &[], [0, 0, 0], isa.native_simd_lanes());
        }
        assert_eq!(
            out_direct[0].to_bits(),
            ref_val.to_bits(),
            "direct CpuKernelFn call must match reference bit-for-bit on {isa:?}"
        );
    }

    // 2. Native execution parity for dp4a_s32 (NEON sdot), S8/F16 masked MMA, and atomics.
    let s8_spec = cpu_atom(16, 16, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixScaleSupport::None);
    let a_s8_word = u32::from_le_bytes([(-3i8) as u8, 2u8, 7u8, (-1i8) as u8]);
    let b_s8_word = u32::from_le_bytes([4u8, (-5i8) as u8, 1u8, (-8i8) as u8]);

    let e = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "native_dp4a_mma_atomics");
    let out_dp4a = e.load_buf_base(0);
    let out_mma = e.load_buf_base(1);
    let atomic_buf = e.load_buf_base(2);
    let a_reg = e.const_u32(a_s8_word);
    let b_reg = e.const_u32(b_s8_word);
    let dp = e.dp4a_s32(a_reg, b_reg, e.const_s32(10)).expect("dp4a");
    let tid = e.tid_x();
    e.st_global_f32(out_dp4a, e.mul_u32(tid, e.const_u32(4)), e.cvt_s32_to_f32(dp));

    let s8_acc = e.mma_zero(&s8_spec).expect("mma_zero");
    let s8_a = MmaOperand::OpaqueFragment(
        e.mma_pack_fragment(MmaFragRole::A, MatrixElem::S8, &[a_reg, a_reg])
            .expect("pack s8 A"),
    );
    let s8_b = MmaOperand::OpaqueFragment(
        e.mma_pack_fragment(MmaFragRole::B, MatrixElem::S8, &[b_reg, b_reg])
            .expect("pack s8 B"),
    );
    let s8_acc = e
        .mma_step(&s8_spec, &s8_a, &s8_b, s8_acc, None)
        .expect("mma_step");
    // Fail-closed on unsupported SmemTile (never silently ignores row_stride_bytes).
    let smem_a = MmaOperand::SmemTile {
        offset: e.const_u32(0),
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::S8,
    };
    assert!(
        e.mma_step(&s8_spec, &smem_a, &s8_b, s8_acc.clone(), None)
            .is_err(),
        "CPU mma_step must fail closed on SmemTile"
    );
    e.mma_store_global_masked(
        &s8_spec,
        &s8_acc,
        out_mma,
        e.const_u32(0),
        e.const_u64(64),
        e.const_u32(1),
        e.const_u32(3),
    )
    .expect("mma_store_global_masked");
    let _ = e
        .atomic_rmw_u32(
            AtomicRmw::MaxS32,
            MemScope::Device,
            atomic_buf,
            e.const_u32(0),
            e.const_u32(0),
            None,
        )
        .expect("atomic MaxS32");

    let mut ref_mem = CpuExecMemory::new();
    ref_mem.set_f32s(0, &[0.0; 4]);
    ref_mem.set_u32s(1, &[0x1234_5678; 4]);
    ref_mem.set_u32s(2, &[(-1i32) as u32]);
    e.execute(&mut ref_mem, &CpuExecParams::default())
        .expect("reference executes");

    let compiled = e.compile_native().expect("native dp4a/mma/atomics compiles");
    let mut nat_mem = CpuExecMemory::new();
    nat_mem.set_f32s(0, &[0.0; 4]);
    nat_mem.set_u32s(1, &[0x1234_5678; 4]);
    nat_mem.set_u32s(2, &[(-1i32) as u32]);
    compiled
        .execute_memory(&mut nat_mem, &CpuExecParams::default())
        .expect("native executes");

    assert_eq!(nat_mem.bytes(0), ref_mem.bytes(0), "dp4a output must match bit-for-bit");
    assert_eq!(nat_mem.bytes(1), ref_mem.bytes(1), "masked MMA output must match bit-for-bit");
    assert_eq!(nat_mem.bytes(2), ref_mem.bytes(2), "signed MaxS32 atomic must match bit-for-bit");
}

#[test]
#[cfg(unix)]
fn cpu_prefill_gemm_and_decode_gemv_native_parity_and_safety_audit() {
    use seismic_codegen::cpu::CpuThreadPool;

    fn make_f32_contract_kernel(
        isa: CpuIsa,
        m: u32,
        n: u32,
        k: u32,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
    ) -> (ScheduledKernel, LoweringContext) {
        let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32 format");
        let recipe = ExecutableOperandRecipe::try_new(
            f32_fmt,
            OperandView::DirectNative(MatrixElem::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .expect("valid F32 DirectNative recipe");
        let kernel = build_cpu_scheduled_kernel(
            isa,
            PrecisionContract::default_fidelity_margin(),
            vec![WorkDomainKind::Contraction],
            ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0)],
                        recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                        tile_m,
                        tile_n,
                        tile_k,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
                        smem_swizzle: None,
                    },
                    mapping: cpu_mapping(isa),
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Global(TensorId(2)),
                        consumers: vec![],
                    }],
                }],
            },
            vec![],
        );
        let mut ctx = LoweringContext {
                          abi: seismic_codegen::lower::AbiLayout {
                              m_extent: Some(m),
                              k_extent: Some(k),
                              n_extent: Some(n),
                              tensor_ordinals: synthetic_tensor_ordinals(3),
                              ..seismic_codegen::lower::AbiLayout::default()
                          },
                          ..Default::default()
                      };
        ctx.abi.tensor_dtypes.insert(TensorId(0), seismic_operand::DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(1), seismic_operand::DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(2), seismic_operand::DType::F32);
        (kernel, ctx)
    }

    fn ref_gemm_bt(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += (a[i * k + kk] as f64) * (b[j * k + kk] as f64);
                }
                c[i * n + j] = acc as f32;
            }
        }
        c
    }

    let isa = if cfg!(target_arch = "x86_64") {
        CpuIsa::X86Avx512Vnni
    } else {
        CpuIsa::ArmNeonSdot
    };
    let pool = CpuThreadPool::new(4);

    // Verify both odd-tail prefill (M=77 >= 16) and odd-tail decode (M=3 < 16)
    // lowered strictly through `lower_scheduled_kernel` -> 2D `CpuSimdEmitter` MMA.
    let prefill_tn: u32 = if isa == CpuIsa::X86Avx512Vnni { 36 } else { 16 };
    for &(m, n, k, tile_m, tile_n, tile_k, name) in &[
        (77usize, 133usize, 128usize, 32u32, prefill_tn, 128u32, "audit_simt_prefill_odd_tail"),
        (3usize, 133usize, 127usize, 3u32, 16u32, 128u32, "audit_simt_decode_odd_tail"),
    ] {
        let (kernel, ctx) =
            make_f32_contract_kernel(isa, m as u32, n as u32, k as u32, tile_m, tile_n, tile_k);
        let emitter = CpuSimdEmitter::new(isa, name);
        lower_scheduled_kernel(&emitter, &kernel, &ctx)
            .expect("lower_scheduled_kernel 2D tiled F32 contraction on CPU");

        let c_src = emitter.finish_c_source();
        assert!(c_src.contains("_mm512_fmadd_ps"));
        assert!(c_src.contains("_mm512_mask_storeu_ps"));
        assert!(c_src.contains("_mm512_reduce_add_ps"));
        assert!(c_src.contains("vfmaq_laneq_f32"));
        assert!(c_src.contains("vaddvq_f32"));
        assert!(c_src.contains("__builtin_prefetch"));
        assert!(
            !c_src.contains("_mm512_storeu_ps") && !c_src.contains("_mm512_storeu_si512"),
            "emitted C11 must never use unmasked AVX-512 stores"
        );

        let compiled = emitter.compile_native().expect("compile native F32 contraction");
        assert!(
            compiled.compiler_warnings().is_empty(),
            "expected zero compiler warnings, got:\n{}",
            compiled.compiler_warnings()
        );

        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.0625)
            .collect();
        let b: Vec<f32> = (0..n * k)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.0625)
            .collect();
        let expected = ref_gemm_bt(&a, &b, m, n, k);

        let guard = 32usize;
        let sentinel = f32::from_bits(0xDEADBEEF);
        let mut c_buf = vec![sentinel; guard + m * n + guard];
        for v in &mut c_buf[guard..guard + m * n] {
            *v = 0.0;
        }
        let bufs = [
            a.as_ptr() as u64,
            b.as_ptr() as u64,
            unsafe { c_buf.as_mut_ptr().add(guard) as u64 },
        ];
        let grid_x = (n as u32).div_ceil(tile_n);
        let grid_y = (m as u32).div_ceil(tile_m);
        unsafe {
            compiled.call_grid_parallel(
                &pool,
                &bufs,
                &[],
                [grid_x, grid_y, 1],
                isa.native_simd_lanes(),
            );
        }

        for &v in &c_buf[..guard] {
            assert_eq!(v.to_bits(), 0xDEADBEEF, "leading sentinel corrupted");
        }
        for &v in &c_buf[guard + m * n..] {
            assert_eq!(v.to_bits(), 0xDEADBEEF, "trailing sentinel corrupted");
        }
        let mut max_err = 0.0f32;
        for (got, want) in c_buf[guard..guard + m * n].iter().zip(&expected) {
            let err = (got - want).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-4,
            "{name} ({m}x{n}x{k}) max_err={max_err:e}"
        );

        // Also spot-check single-CTA `call()` parity on the last odd-tail CTA.
        let mut c_single = vec![0.0f32; m * n];
        let bufs_single = [
            a.as_ptr() as u64,
            b.as_ptr() as u64,
            c_single.as_mut_ptr() as u64,
        ];
        unsafe {
            compiled.call(
                &bufs_single,
                &[],
                [grid_x - 1, grid_y - 1, 0],
                isa.native_simd_lanes(),
            );
        }
        let single_err = (c_single[(m - 1) * n + (n - 1)] - expected[(m - 1) * n + (n - 1)]).abs();
        assert!(
            single_err < 1e-4,
            "{name} single-CTA parity mismatch: err={single_err:e}"
        );
    }
}

#[test]
#[cfg(unix)]
fn f32_dot_then_zero_before_store_is_never_hijacked_soundness_witness() {
    use seismic_codegen::SimtCmp;

    // Astra's soundness witness: a kernel that computes a full F32 row dot
    // product with butterfly reduction, then overwrites `final_sum` with `0.0`
    // via `assign_f32` (`CpuOp::MovF32`) inside the lane-0 store guard before
    // `st_global_f32`. General `CpuOp` streams are never pattern-matched or
    // hijacked and MUST faithfully store `0.0`.
    let isa = if cfg!(target_arch = "x86_64") {
        CpuIsa::X86Avx512Vnni
    } else {
        CpuIsa::ArmNeonSdot
    };
    let lanes = isa.native_simd_lanes();
    let k: u32 = 32;
    let n: u32 = 4;

    let emitter = CpuSimdEmitter::new(isa, "soundness_witness_zero_before_store");
    let tid = emitter.tid_x();
    let cta_x = emitter.ctaid_x();
    let cta_y = emitter.ctaid_y();
    let a_base = emitter.load_buf_base(0);
    let b_base = emitter.load_buf_base(1);
    let c_base = emitter.load_buf_base(2);

    let k_lim = emitter.const_u32(k);
    let row_bytes = emitter.mul_u32(k_lim, emitter.const_u32(4));
    let a_row = emitter.add_base_u64(a_base, emitter.mul_wide_u32(cta_y, row_bytes));
    let b_row = emitter.add_base_u64(b_base, emitter.mul_wide_u32(cta_x, row_bytes));

    let acc = emitter.alloc_f32(emitter.const_f32(0.0));
    let step = emitter.const_u32(lanes);
    emitter
        .for_loop_u32(tid, k_lim, step, None, |b, kk| {
            let off = b.shl_u32(kk, b.const_u32(2));
            let va = b.ld_global_f32(a_row, off);
            let vb = b.ld_global_f32(b_row, off);
            let next = b.fma_f32(va, vb, acc);
            b.assign_f32(acc, next);
            Ok(())
        })
        .expect("dot loop lowers");

    let mut sum = acc;
    let mut offset = lanes / 2;
    while offset > 0 {
        let other = emitter.shfl_bfly_f32(sum, offset);
        sum = emitter.add_f32(sum, other);
        offset /= 2;
    }

    let is_lane0 = emitter.cmp_u32(SimtCmp::Eq, tid, emitter.const_u32(0));
    let out_idx = emitter.add_u32(emitter.mul_u32(cta_y, emitter.const_u32(n)), cta_x);
    let out_off = emitter.mul_u32(out_idx, emitter.const_u32(4));
    let zero_val = emitter.const_f32(0.0);
    emitter
        .if_else(
            is_lane0,
            |b| {
                // Soundness witness: clobber `sum` with 0.0 before storing.
                b.assign_f32(sum, zero_val);
                b.st_global_f32(c_base, out_off, sum);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("lane0 store guard lowers");

    // Verify it did NOT take the whole-module floor fast path.
    let c_src = emitter.finish_c_source();
    assert!(
        !c_src.contains("seismic_prefill_gemm_bt_worker")
            && !c_src.contains("seismic_decode_gemv_bt_worker"),
        "general SimtBuilder op stream must never be hijacked by contraction floor path:\n{c_src}"
    );

    // Non-zero inputs whose true dot product is strictly positive (32 * 2.0 * 3.0 = 192.0).
    let a = vec![2.0f32; 2 * k as usize];
    let b = vec![3.0f32; n as usize * k as usize];
    let mut c_native = vec![99.0f32; 2 * n as usize];

    // 1. Native compiled C11 execution MUST store 0.0 (not 192.0).
    let compiled = emitter
        .compile_native()
        .expect("compile soundness witness kernel");
    assert!(
        compiled.compiler_warnings().is_empty(),
        "expected zero warnings, got:\n{}",
        compiled.compiler_warnings()
    );
    let bufs = [
        a.as_ptr() as u64,
        b.as_ptr() as u64,
        c_native.as_mut_ptr() as u64,
    ];
    unsafe {
        compiled.call(&bufs, &[], [2, 1, 0], lanes);
    }
    assert_eq!(
        c_native[1 * n as usize + 2],
        0.0,
        "soundness witness MUST store 0.0 (was hijacked to non-zero dot product!)"
    );

    // 2. In-process SIMD VM execution must agree bit-for-bit (0.0).
    let mut vm_mem = CpuExecMemory::new();
    vm_mem.set_f32s(0, &a);
    vm_mem.set_f32s(1, &b);
    vm_mem.set_f32s(2, &vec![99.0f32; 2 * n as usize]);
    let mut params = CpuExecParams::default();
    params.ctaid = [2, 1, 0];
    emitter
        .execute(&mut vm_mem, &params)
        .expect("in-process VM executes witness cleanly");
    assert_eq!(
        vm_mem.read_f32(2, 1 * n as usize + 2).unwrap(),
        0.0,
        "in-process VM witness must also store 0.0"
    );
}

#[test]
#[cfg(unix)]
fn typed_f32_contraction_equivalent_address_spellings_lower_and_match_ref() {
    use seismic_codegen::cpu::CpuThreadPool;

    let isa = if cfg!(target_arch = "x86_64") {
        CpuIsa::X86Avx512Vnni
    } else {
        CpuIsa::ArmNeonSdot
    };
    let lanes = isa.native_simd_lanes();
    let pool = CpuThreadPool::new(4);

    let m = 21usize;
    let n = 37usize;
    let k = 53usize;

    let a: Vec<f32> = (0..m * k)
        .map(|i| (((i * 19 + 5) % 31) as f32 - 15.0) * 0.0625)
        .collect();
    let b: Vec<f32> = (0..n * k)
        .map(|i| (((i * 11 + 3) % 27) as f32 - 13.0) * 0.0625)
        .collect();
    let mut expected = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += (a[i * k + kk] as f64) * (b[j * k + kk] as f64);
            }
            expected[i * n + j] = acc as f32;
        }
    }

    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32 format");
    let recipe = ExecutableOperandRecipe::try_new(
        f32_fmt,
        OperandView::DirectNative(MatrixElem::F32),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid F32 DirectNative recipe");

    // Equivalent spelling: non-streaming loads, runtime ParamWord extents via
    // `tensor_extents` (`SymExpr::Param`) + `param_words`, and remapped buffer
    // ordinals (A -> buf[2], B -> buf[0], C -> buf[1]).
    let kernel = build_cpu_scheduled_kernel(
        isa,
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                    tile_m: 1,
                    tile_n: 1,
                    tile_k: k as u32,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: cpu_mapping(isa),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        },
        vec![],
    );

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(3);
    ctx.abi.tensor_dtypes.insert(TensorId(0), seismic_operand::DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(1), seismic_operand::DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(2), seismic_operand::DType::F32);
    // Remap ordinals: A -> 2, B -> 0, C -> 1.
    ctx.abi.tensor_ordinals.insert(TensorId(0), 2);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 1);
    // Spell K and N as runtime ParamWords via `tensor_extents` + `param_words`.
    ctx.abi.param_words.insert(ValId(10), 0); // word 0 = K
    ctx.abi.param_words.insert(ValId(11), 1); // word 1 = N
    ctx.abi.tensor_extents
        .insert(TensorId(1), vec![SymExpr::Param(ValId(11)), SymExpr::Param(ValId(10))]);

    let emitter = CpuSimdEmitter::new(isa, "audit_equiv_spelling_param_ord");
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .expect("equivalent address spelling lowers cleanly through typed contraction op");

    let c_src = emitter.finish_c_source();
    assert!(
        !c_src.contains("seismic_prefill_gemm_bt_worker")
            && c_src.contains("words[0]")
            && c_src.contains("words[1]"),
        "equivalent spelling must lower through general SimtBuilder IR with runtime ParamWords:\n{c_src}"
    );

    let compiled = emitter
        .compile_native()
        .expect("compile equivalent-spelling contraction");
    assert!(
        compiled.compiler_warnings().is_empty(),
        "expected zero warnings, got:\n{}",
        compiled.compiler_warnings()
    );

    let mut c_out = vec![0.0f32; m * n];
    // Remapped buffer order: buf[0]=B, buf[1]=C, buf[2]=A.
    let bufs = [
        b.as_ptr() as u64,
        c_out.as_mut_ptr() as u64,
        a.as_ptr() as u64,
    ];
    let words = [k as u64, n as u64];
    unsafe {
        compiled.call_grid_parallel(&pool, &bufs, &words, [n as u32, m as u32, 1], lanes);
    }

    let mut max_err = 0.0f32;
    for (got, want) in c_out.iter().zip(&expected) {
        let err = (got - want).abs();
        if err > max_err {
            max_err = err;
        }
    }
    assert!(
        max_err <= 1e-4,
        "equivalent address spelling max_err={max_err:e} exceeds 1e-4"
    );

    // Also verify in-process VM execution on a single CTA.
    let mut vm_mem = CpuExecMemory::new();
    vm_mem.set_f32s(0, &b);
    vm_mem.set_f32s(1, &vec![0.0f32; m * n]);
    vm_mem.set_f32s(2, &a);
    let mut params = CpuExecParams::default();
    params.u32_params.insert(0, k as u32);
    params.u32_params.insert(1, n as u32);
    params.ctaid = [(n - 1) as u32, (m - 1) as u32, 0];
    emitter
        .execute(&mut vm_mem, &params)
        .expect("VM executes general SimtBuilder contraction cleanly");
    let vm_got = vm_mem.read_f32(1, (m - 1) * n + (n - 1)).unwrap();
    let vm_err = (vm_got - expected[(m - 1) * n + (n - 1)]).abs();
    assert!(
        vm_err <= 1e-4,
        "VM general SimtBuilder contraction err={vm_err:e} exceeds 1e-4"
    );
}

#[test]
#[cfg(unix)]
fn padded_f32_contraction_rejects_contiguous_floor_and_preserves_sentinel() {
    use seismic_codegen::cpu::CpuThreadPool;

    let isa = if cfg!(target_arch = "x86_64") {
        CpuIsa::X86Avx512Vnni
    } else {
        CpuIsa::ArmNeonSdot
    };
    let lanes = isa.native_simd_lanes();
    let pool = CpuThreadPool::new(2);

    // Padded dense F32 [2, 3] tensors with row pitch 4 and sentinel 0xDEADBEEF in column 3.
    let sentinel = f32::from_bits(0xDEAD_BEEF);
    let m = 2usize;
    let n = 2usize;
    let k = 3usize;
    let pitch = 4usize;

    let a_padded: Vec<f32> = vec![
        1.0, 2.0, 3.0, sentinel, // row 0 (offset 0..3), col 3 sentinel
        4.0, 5.0, 6.0, sentinel, // row 1 (offset 4..7), col 3 sentinel
    ];
    let b_padded: Vec<f32> = vec![
        10.0, 20.0, 30.0, sentinel, // row 0 (offset 0..3), col 3 sentinel
        1.0, -1.0, 2.0, sentinel,   // row 1 (offset 4..7), col 3 sentinel
    ];
    // Expected C[i, j] = sum_{kk=0..3} A[i, kk] * B[j, kk]:
    //   C[0, 0] = 1*10 + 2*20 + 3*30 = 140.0
    //   C[0, 1] = 1*1 + 2*(-1) + 3*2 = 5.0
    //   C[1, 0] = 4*10 + 5*20 + 6*30 = 320.0
    //   C[1, 1] = 4*1 + 5*(-1) + 6*2 = 11.0
    let expected = [[140.0f32, 5.0f32], [320.0f32, 11.0f32]];

    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32 format");
    let recipe = ExecutableOperandRecipe::try_new(
        f32_fmt,
        OperandView::DirectNative(MatrixElem::F32),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid F32 DirectNative recipe");

    let kernel = build_cpu_scheduled_kernel(
        isa,
        PrecisionContract::default_fidelity_margin(),
        vec![WorkDomainKind::Contraction],
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                    tile_m: 1,
                    tile_n: 1,
                    tile_k: k as u32,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: cpu_mapping(isa),
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        },
        vec![],
    );

    let mut ctx = LoweringContext::default();
    ctx.abi.tensor_ordinals = synthetic_tensor_ordinals(3);
    ctx.abi.tensor_dtypes.insert(TensorId(0), seismic_operand::DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(1), seismic_operand::DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(2), seismic_operand::DType::F32);
    ctx.abi.tensor_extents
        .insert(TensorId(0), vec![SymExpr::Const(m as i64), SymExpr::Const(k as i64)]);
    ctx.abi.tensor_extents
        .insert(TensorId(1), vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
    ctx.abi.tensor_extents
        .insert(TensorId(2), vec![SymExpr::Const(m as i64), SymExpr::Const(n as i64)]);
    // Explicit padded row pitch 4 (not contiguous K=3 / N=2).
    ctx.abi.tensor_strides.insert(
        TensorId(0),
        vec![SymExpr::Const(pitch as i64), SymExpr::Const(1)],
    );
    ctx.abi.tensor_strides.insert(
        TensorId(1),
        vec![SymExpr::Const(pitch as i64), SymExpr::Const(1)],
    );
    ctx.abi.tensor_strides.insert(
        TensorId(2),
        vec![SymExpr::Const(pitch as i64), SymExpr::Const(1)],
    );

    let emitter = CpuSimdEmitter::new(isa, "audit_padded_f32_contraction");
    lower_scheduled_kernel(&emitter, &kernel, &ctx)
        .expect("padded F32 contraction lowers cleanly via general CpuOp path");

    // Must lower cleanly through general SimtBuilder IR without any bypass.
    let c_src = emitter.finish_c_source();
    assert!(
        !c_src.contains("seismic_prefill_gemm_bt_worker")
            && !c_src.contains("seismic_decode_gemv_bt_worker"),
        "padded F32 contraction must reject contiguous floor path:\n{c_src}"
    );

    let compiled = emitter
        .compile_native()
        .expect("compile padded F32 contraction");

    let mut c_padded = vec![sentinel; m * pitch];
    let bufs = [
        a_padded.as_ptr() as u64,
        b_padded.as_ptr() as u64,
        c_padded.as_mut_ptr() as u64,
    ];
    unsafe {
        compiled.call_grid_parallel(&pool, &bufs, &[], [n as u32, m as u32, 1], lanes);
    }

    for i in 0..m {
        for j in 0..n {
            let got = c_padded[i * pitch + j];
            let want = expected[i][j];
            assert!(
                (got - want).abs() <= 1e-4,
                "padded contraction C[{i},{j}] mismatch: got={got}, want={want}"
            );
        }
        // Padding columns in C must remain untouched sentinels.
        for pad_col in n..pitch {
            assert_eq!(
                c_padded[i * pitch + pad_col].to_bits(),
                0xDEAD_BEEF,
                "sentinel in C[{i},{pad_col}] was corrupted"
            );
        }
    }
    // Sentinels in A and B column 3 must remain untouched.
    assert_eq!(a_padded[3].to_bits(), 0xDEAD_BEEF);
    assert_eq!(a_padded[7].to_bits(), 0xDEAD_BEEF);
    assert_eq!(b_padded[3].to_bits(), 0xDEAD_BEEF);
    assert_eq!(b_padded[7].to_bits(), 0xDEAD_BEEF);

    // Also verify in-process VM execution on row 1, col 1 (reads A at offset 4, B at offset 4).
    let mut vm_mem = CpuExecMemory::new();
    vm_mem.set_f32s(0, &a_padded);
    vm_mem.set_f32s(1, &b_padded);
    vm_mem.set_f32s(2, &vec![sentinel; m * pitch]);
    let mut params = CpuExecParams::default();
    params.ctaid = [1, 1, 0];
    emitter
        .execute(&mut vm_mem, &params)
        .expect("VM executes padded contraction cleanly");
    let vm_got = vm_mem.read_f32(2, pitch + 1).expect("read C[1,1]");
    assert!(
        (vm_got - expected[1][1]).abs() <= 1e-4,
        "VM padded contraction C[1,1] mismatch: got={vm_got}, want={}",
        expected[1][1]
    );
    assert_eq!(
        vm_mem.read_f32(2, pitch + 3).unwrap().to_bits(),
        0xDEAD_BEEF,
        "VM corrupted sentinel in C[1,3]"
    );
}

#[test]
#[cfg(unix)]
fn cpu_2d_mma_odd_tail_padded_stride_and_fused_bias_relu_epilogue() {
    use seismic_codegen::cpu::CpuThreadPool;
    use seismic_codegen::SimtCmp;

    let isa = if cfg!(target_arch = "x86_64") {
        CpuIsa::X86Avx512Vnni
    } else {
        CpuIsa::ArmNeonSdot
    };
    let lanes = isa.native_simd_lanes();
    let pool = CpuThreadPool::new(4);

    // Odd tails on all three axes (M=19, N=37, K=73) with padded output pitch 40
    // and fused epilogue: `C[i, j] = max(0.0, (A * B^T)[i, j] + bias[j])`.
    let m = 19usize;
    let n = 37usize;
    let k = 73usize;
    let c_pitch = 40usize;
    let sentinel = f32::from_bits(0xDEAD_BEEF);

    let a: Vec<f32> = (0..m * k)
        .map(|i| (((i * 23 + 7) % 31) as f32 - 15.0) * 0.0625)
        .collect();
    let b: Vec<f32> = (0..n * k)
        .map(|i| (((i * 17 + 11) % 29) as f32 - 14.0) * 0.0625)
        .collect();
    let bias: Vec<f32> = (0..n)
        .map(|j| ((j as f32) - 18.0) * 0.125)
        .collect();

    let mut expected = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += (a[i * k + kk] as f64) * (b[j * k + kk] as f64);
            }
            let with_bias = (acc as f32) + bias[j];
            expected[i * n + j] = with_bias.max(0.0);
        }
    }

    // Build a real 2D tiled MMA kernel with `mma_zero` -> `mma_step(DeviceTensorTile)`
    // -> `mma_map_elements_f32(add bias + relu)` -> `mma_store_global_masked(padded stride)`.
    let tile_m = 4u32;
    let tile_n = 16u32;
    let tile_k = 32u32;
    let spec = cpu_atom(tile_m, tile_n, tile_k, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32, MatrixScaleSupport::None);

    let emitter = CpuSimdEmitter::new(isa, "cpu_2d_mma_odd_tail_bias_relu");
    let a_base = emitter.load_buf_base(0);
    let b_base = emitter.load_buf_base(1);
    let bias_base = emitter.load_buf_base(2);
    let c_base = emitter.load_buf_base(3);

    let zero_u = emitter.const_u32(0);
    let c4 = emitter.const_u32(4);
    let m_lim = emitter.const_u32(m as u32);
    let n_lim = emitter.const_u32(n as u32);
    let k_lim = emitter.const_u32(k as u32);
    let c_stride_bytes = emitter.const_u32((c_pitch * 4) as u32);
    let k_stride_bytes = emitter.const_u32((k * 4) as u32);

    let m0 = emitter.mul_u32(emitter.ctaid_y(), emitter.const_u32(tile_m));
    let n0 = emitter.mul_u32(emitter.ctaid_x(), emitter.const_u32(tile_n));
    let m_in = emitter.cmp_u32(SimtCmp::Lt, m0, m_lim);
    let valid_m = emitter.min_u32(
        emitter.selp_u32(emitter.sub_u32(m_lim, m0), zero_u, m_in),
        emitter.const_u32(tile_m),
    );
    let n_in = emitter.cmp_u32(SimtCmp::Lt, n0, n_lim);
    let valid_n = emitter.min_u32(
        emitter.selp_u32(emitter.sub_u32(n_lim, n0), zero_u, n_in),
        emitter.const_u32(tile_n),
    );

    let acc = emitter.mma_zero(&spec).expect("2D mma_zero");
    let a_row_off = emitter.mul_wide_u32(m0, k_stride_bytes);
    let b_row_off = emitter.mul_wide_u32(n0, k_stride_bytes);
    emitter
        .for_loop_u32(zero_u, k_lim, emitter.const_u32(tile_k), None, |b, k0| {
            let valid_k = b.min_u32(b.sub_u32(k_lim, k0), b.const_u32(tile_k));
            let k_off = b.mul_wide_u32(k0, c4);
            let a_op = MmaOperand::DeviceTensorTile {
                base: a_base,
                byte_offset: b.add_base_u64(a_row_off, k_off),
                rows: valid_m,
                cols: valid_k,
                row_stride_elems: k_lim,
                transpose: false,
                elem_dtype: MatrixElem::F32,
                access_mode: seismic_schedule::AccessMode::Default,
            };
            let b_op = MmaOperand::DeviceTensorTile {
                base: b_base,
                byte_offset: b.add_base_u64(b_row_off, k_off),
                rows: valid_n,
                cols: valid_k,
                row_stride_elems: k_lim,
                transpose: true,
                elem_dtype: MatrixElem::F32,
                access_mode: seismic_schedule::AccessMode::Streaming,
            };
            let _ = b.mma_step(&spec, &a_op, &b_op, acc.clone(), None)?;
            Ok(())
        })
        .expect("2D K-loop lowers");

    // Fused register-resident epilogue: `max(0.0, val + bias[n0 + col])` (guarded by `col < valid_n`).
    let zero_f = emitter.const_f32(0.0);
    let acc = emitter
        .mma_map_elements_f32(&spec, acc, |b, _row, col, val| {
            let in_n = b.cmp_u32(SimtCmp::Lt, col, valid_n);
            let out_cell = b.alloc_f32(val);
            b.if_else(
                in_n,
                |b| {
                    let gcol = b.add_u32(n0, col);
                    let bv = b.ld_global_f32(bias_base, b.mul_u32(gcol, c4));
                    let sum = b.add_f32(val, bv);
                    let relu = b.max_f32(sum, zero_f);
                    b.assign_f32(out_cell, relu);
                    Ok(())
                },
                |_| Ok(()),
            )?;
            Ok(out_cell)
        })
        .expect("mma_map_elements_f32 fused bias+relu lowers");

    let c_tile_base = emitter.add_base_u64(
        emitter.add_base_u64(c_base, emitter.mul_wide_u32(m0, c_stride_bytes)),
        emitter.mul_wide_u32(n0, c4),
    );
    emitter
        .mma_store_global_masked(
            &spec,
            &acc,
            c_tile_base,
            zero_u,
            emitter.cvt_u32_to_u64(c_stride_bytes),
            valid_m,
            valid_n,
        )
        .expect("2D mma_store_global_masked lowers");

    // 1. Native compiled C11 execution with leading/trailing + row-pitch sentinels.
    let compiled = emitter
        .compile_native()
        .expect("compile 2D odd-tail bias+relu kernel");
    assert!(
        compiled.compiler_warnings().is_empty(),
        "expected zero compiler warnings, got:\n{}",
        compiled.compiler_warnings()
    );

    let guard = 32usize;
    let mut c_buf = vec![sentinel; guard + m * c_pitch + guard];
    let bufs = [
        a.as_ptr() as u64,
        b.as_ptr() as u64,
        bias.as_ptr() as u64,
        unsafe { c_buf.as_mut_ptr().add(guard) as u64 },
    ];
    let grid_x = (n as u32).div_ceil(tile_n);
    let grid_y = (m as u32).div_ceil(tile_m);
    unsafe {
        compiled.call_grid_parallel(&pool, &bufs, &[], [grid_x, grid_y, 1], lanes);
    }

    for &v in &c_buf[..guard] {
        assert_eq!(v.to_bits(), 0xDEAD_BEEF, "leading sentinel corrupted");
    }
    for &v in &c_buf[guard + m * c_pitch..] {
        assert_eq!(v.to_bits(), 0xDEAD_BEEF, "trailing sentinel corrupted");
    }
    for i in 0..m {
        for j in 0..n {
            let got = c_buf[guard + i * c_pitch + j];
            let want = expected[i * n + j];
            assert!(
                (got - want).abs() <= 1e-4,
                "native 2D bias+relu C[{i},{j}] mismatch: got={got}, want={want}"
            );
        }
        for pad_col in n..c_pitch {
            assert_eq!(
                c_buf[guard + i * c_pitch + pad_col].to_bits(),
                0xDEAD_BEEF,
                "native 2D store corrupted padding sentinel C[{i},{pad_col}]"
            );
        }
    }

    // 2. In-process SIMD VM execution on the odd-tail corner CTA `(grid_x - 1, grid_y - 1)`.
    let mut vm_mem = CpuExecMemory::new();
    vm_mem.set_f32s(0, &a);
    vm_mem.set_f32s(1, &b);
    vm_mem.set_f32s(2, &bias);
    vm_mem.set_f32s(3, &vec![sentinel; m * c_pitch]);
    let mut params = CpuExecParams::default();
    params.ctaid = [grid_x - 1, grid_y - 1, 0];
    emitter
        .execute(&mut vm_mem, &params)
        .expect("VM executes 2D odd-tail bias+relu cleanly");
    let last_m0 = ((grid_y - 1) * tile_m) as usize;
    let last_n0 = ((grid_x - 1) * tile_n) as usize;
    for i in last_m0..m {
        for j in last_n0..n {
            let got = vm_mem.read_f32(3, i * c_pitch + j).unwrap();
            let want = expected[i * n + j];
            assert!(
                (got - want).abs() <= 1e-4,
                "VM 2D bias+relu C[{i},{j}] mismatch: got={got}, want={want}"
            );
        }
        for pad_col in n..c_pitch {
            assert_eq!(
                vm_mem.read_f32(3, i * c_pitch + pad_col).unwrap().to_bits(),
                0xDEAD_BEEF,
                "VM 2D store corrupted padding sentinel C[{i},{pad_col}]"
            );
        }
    }

    // 3. Also verify explicit L1 `MmaOperand::SmemTile` (`transpose: false`, padded stride)
    // + `mma_store_shared` in BOTH native C11 and in-process VM!
    let smem_spec = cpu_atom(4, 6, 5, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32, MatrixScaleSupport::None);
    let smem_em = CpuSimdEmitter::new(isa, "cpu_2d_smem_tile_panel");
    let a_smem_base = smem_em.load_buf_base(0);
    let b_smem_base = smem_em.load_buf_base(1);
    let c_smem_base = smem_em.load_buf_base(2);
    // Allocate explicit L1 panel in SMEM for B[5, 6] with padded row stride 32 bytes (8 floats).
    let b_panel = smem_em.shared_alloc("cpu_b_panel_l1", 64, 5 * 32);
    let c_panel = smem_em.shared_alloc("cpu_c_panel_l1", 64, 4 * 32);
    let zero_s = smem_em.const_u32(0);
    let one_s = smem_em.const_u32(1);
    let four_s = smem_em.const_u32(4);
    // Pack B[5, 6] from global into padded SMEM panel (stride 32B).
    smem_em
        .for_loop_u32(zero_s, smem_em.const_u32(5), one_s, None, |b, kk| {
            let g_row = b.mul_u32(kk, b.const_u32(6 * 4));
            let s_row = b.add_u32(b_panel, b.mul_u32(kk, b.const_u32(32)));
            b.for_loop_u32(zero_s, b.const_u32(6), one_s, None, |b, cc| {
                let c_off = b.mul_u32(cc, four_s);
                let v = b.ld_global_f32(b_smem_base, b.add_u32(g_row, c_off));
                b.st_shared_f32(b.add_u32(s_row, c_off), v);
                Ok(())
            })
        })
        .expect("pack B into L1 SMEM panel");
    smem_em.barrier();
    let s_acc = smem_em.mma_zero(&smem_spec).expect("smem mma_zero");
    let a_dev = MmaOperand::DeviceTensorTile {
        base: a_smem_base,
        byte_offset: smem_em.const_u64(0),
        rows: smem_em.const_u32(4),
        cols: smem_em.const_u32(5),
        row_stride_elems: smem_em.const_u32(5),
        transpose: false,
        elem_dtype: MatrixElem::F32,
        access_mode: seismic_schedule::AccessMode::Default,
    };
    let b_smem = MmaOperand::SmemTile {
        offset: b_panel,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F32,
    };
    let s_acc = smem_em
        .mma_step(&smem_spec, &a_dev, &b_smem, s_acc, None)
        .expect("2D SmemTile mma_step");
    smem_em
        .mma_store_shared(&smem_spec, &s_acc, c_panel, smem_em.const_u32(32))
        .expect("2D mma_store_shared");
    smem_em
        .mma_store_global_masked(
            &smem_spec,
            &s_acc,
            c_smem_base,
            zero_s,
            smem_em.const_u64(6 * 4),
            smem_em.const_u32(4),
            smem_em.const_u32(6),
        )
        .expect("2D SmemTile mma_store_global_masked");

    let a_sm: Vec<f32> = (0..20).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let b_sm: Vec<f32> = (0..30).map(|i| (i as f32) * 0.125 - 1.5).collect();
    let mut exp_sm = vec![0.0f32; 24];
    for r in 0..4 {
        for c in 0..6 {
            let mut s = 0.0f64;
            for kk in 0..5 {
                s += (a_sm[r * 5 + kk] as f64) * (b_sm[kk * 6 + c] as f64);
            }
            exp_sm[r * 6 + c] = s as f32;
        }
    }

    let compiled_sm = smem_em.compile_native().expect("compile SmemTile kernel");
    assert!(compiled_sm.compiler_warnings().is_empty());
    let mut c_sm = vec![sentinel; 24];
    let sm_bufs = [a_sm.as_ptr() as u64, b_sm.as_ptr() as u64, c_sm.as_mut_ptr() as u64];
    unsafe {
        compiled_sm.call(&sm_bufs, &[], [0, 0, 0], lanes);
    }
    for (idx, (&got, &want)) in c_sm.iter().zip(&exp_sm).enumerate() {
        assert!((got - want).abs() <= 1e-4, "native SmemTile C[{idx}] got={got} want={want}");
    }

    let mut sm_vm_mem = CpuExecMemory::new();
    sm_vm_mem.set_f32s(0, &a_sm);
    sm_vm_mem.set_f32s(1, &b_sm);
    sm_vm_mem.set_f32s(2, &vec![sentinel; 24]);
    smem_em
        .execute(&mut sm_vm_mem, &CpuExecParams::default())
        .expect("VM executes SmemTile kernel");
    for (idx, &want) in exp_sm.iter().enumerate() {
        let got = sm_vm_mem.read_f32(2, idx).unwrap();
        assert!((got - want).abs() <= 1e-4, "VM SmemTile C[{idx}] got={got} want={want}");
    }
}

#[path = "contraction/operands.rs"]
mod operands;
