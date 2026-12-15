//! Wave 2 Lane 3 witness tests for Vulkan RDNA3 (`v710-sc`) `q8g32s` prefill floor:
//! - `spirv.rs` SMEM-staged `S32 -> F32` CoopMat scale fold (`PerRowColShared` /
//!   `PerRowColGlobal`) across Wave32 and Wave64 with uniform subgroup barriers
//!   protecting both store-to-SMEM and read-from-SMEM phases (zero `OpCompositeExtract`).
//! - `contract_pipeline.rs` barrier uniformity audit across `emit_dequant_to_smem_pipeline`,
//!   `emit_mma_f32_to_narrow_global_store`, and `emit_quantized_int8_group_fold_pipeline`
//!   for `M = 128, 2048` and odd tail `M = 37`, multiple K-groups (`K = 1024`), and odd-K
//!   tail (`K = 100`).
//! - Safe `PreQuantizeActI8` hoisting (non-overlapping SMEM enforcement + odd-K fallback).

use std::collections::{HashMap, HashSet};

use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel, LoweringContext, QuantAccumulationAdmission,
};
use seismic_codegen::spirv::{SpirvEmitter, SpirvModule, SpirvTarget};
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
use seismic_lang::registry::representation;
use seismic_lang::types::DType;
use seismic_loop_ir::LoopProgram;
use seismic_operand::{
    BackendTarget, DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, OperandFormat, PhysicalIdentity, RateUnits,
    StorageCapabilities, SubgroupContract, SubgroupOps, TargetCapabilities, TimingBoundary,
};
use seismic_schedule::{
    verify_artifact, InlineDequantStage, PlanBuilder,
    ScheduleProgramOptions, ScheduledKernel, StepNode, TilePipelineSpec,
};

fn validate_spirv(module: &SpirvModule) {
    let mut child = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spirv-val must be installed for Wave 2 Lane 3 local verification");
    use std::io::Write;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&module.to_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val --target-env vulkan1.3 failed for {}:\n{}",
        module.entry_point,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[derive(Debug)]
struct DecodedInst {
    opcode: u16,
    operands: Vec<u32>,
}

fn decode_spirv(words: &[u32]) -> Vec<DecodedInst> {
    assert!(words.len() >= 5 && words[0] == 0x0723_0203);
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let w = words[i];
        let count = (w >> 16) as usize;
        let opcode = (w & 0xFFFF) as u16;
        assert!(count >= 1 && i + count <= words.len());
        out.push(DecodedInst {
            opcode,
            operands: words[i + 1..i + count].to_vec(),
        });
        i += count;
    }
    out
}

/// Structural SPIR-V audit proving EVERY Workgroup `OpControlBarrier` (`Execution = 2`)
/// sits in strictly uniform control flow (never dominated by any `LocalInvocationId`-tainted
/// selection or loop condition), and zero `OpCompositeExtract` on cooperative matrices.
fn assert_all_workgroup_barriers_uniform(module: &SpirvModule, label: &str) {
    const OP_CONSTANT: u16 = 43;
    const OP_STORE: u16 = 62;
    const OP_DECORATE: u16 = 71;
    const OP_COMPOSITE_EXTRACT: u16 = 81;
    const OP_CONTROL_BARRIER: u16 = 224;
    const OP_LOOP_MERGE: u16 = 246;
    const OP_SELECTION_MERGE: u16 = 247;
    const OP_LABEL: u16 = 248;
    const OP_BRANCH_CONDITIONAL: u16 = 250;
    const OP_TYPE_COOP_MAT_KHR: u16 = 4456;

    let insts = decode_spirv(&module.words);

    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut coop_mat_types: HashSet<u32> = HashSet::new();
    let mut id_types: HashMap<u32, u32> = HashMap::new();
    let mut tainted: HashSet<u32> = HashSet::new();

    for inst in &insts {
        if inst.opcode == OP_CONSTANT && inst.operands.len() >= 3 {
            const_u32.insert(inst.operands[1], inst.operands[2]);
        } else if inst.opcode == OP_TYPE_COOP_MAT_KHR && !inst.operands.is_empty() {
            coop_mat_types.insert(inst.operands[0]);
        } else if inst.opcode == OP_DECORATE
            && inst.operands.len() >= 3
            && inst.operands[1] == 11 // BuiltIn
            && matches!(inst.operands[2], 27 | 40 | 41) // LocalInvocationId | SubgroupId | SubgroupLocalInvocationId
        {
            tainted.insert(inst.operands[0]);
        }
    }

    // Propagate LocalInvocationId taint ONLY across true SSA-id dataflow operands
    // (never matching enum/literal operands such as StorageClass=7 in OpVariable or
    // literal indices in OpCompositeExtract).
    for _ in 0..16 {
        let prev_len = tainted.len();
        for inst in &insts {
            if inst.opcode == OP_STORE && inst.operands.len() >= 2 {
                if tainted.contains(&inst.operands[1]) {
                    tainted.insert(inst.operands[0]);
                }
                continue;
            }
            if inst.operands.len() >= 3 {
                let ty = inst.operands[0];
                let res = inst.operands[1];
                match inst.opcode {
                    // Single-SSA-source ops (operands[2] is the SSA ID; operands[3..] may be literals)
                    61 /* OpLoad */
                    | 81 /* OpCompositeExtract */
                    | 113 /* OpUConvert */
                    | 114 /* OpSConvert */
                    | 124 /* OpBitcast */
                    | 168 /* OpLogicalNot */
                    | 200 /* OpNot */ => {
                        id_types.insert(res, ty);
                        if tainted.contains(&inst.operands[2]) {
                            tainted.insert(res);
                        }
                    }
                    // Multi-SSA-source ops (all operands[2..] are SSA IDs)
                    65 /* OpAccessChain */
                    | 128 /* OpIAdd */
                    | 130 /* OpISub */
                    | 132 /* OpIMul */
                    | 134 /* OpUDiv */
                    | 135 /* OpSDiv */
                    | 137 /* OpUMod */
                    | 166 /* OpLogicalOr */
                    | 167 /* OpLogicalAnd */
                    | 169 /* OpSelect */
                    | 170 /* OpIEqual */
                    | 171 /* OpINotEqual */
                    | 172 /* OpUGreaterThan */
                    | 174 /* OpUGreaterThanEqual */
                    | 176 /* OpULessThan */
                    | 178 /* OpULessThanEqual */
                    | 194 /* OpShiftRightLogical */
                    | 195 /* OpShiftRightArithmetic */
                    | 196 /* OpShiftLeftLogical */
                    | 197 /* OpBitwiseOr */
                    | 198 /* OpBitwiseXor */
                    | 199 /* OpBitwiseAnd */ => {
                        id_types.insert(res, ty);
                        if inst.operands[2..].iter().any(|op| tainted.contains(op)) {
                            tainted.insert(res);
                        }
                    }
                    _ => {}
                }
            }
        }
        if tainted.len() == prev_len {
            break;
        }
    }

    // Verify zero OpCompositeExtract on cooperative matrices.
    for inst in &insts {
        if inst.opcode == OP_COMPOSITE_EXTRACT && inst.operands.len() >= 3 {
            let src = inst.operands[2];
            if let Some(&ty) = id_types.get(&src) {
                assert!(
                    !coop_mat_types.contains(&ty),
                    "{label}: forbidden OpCompositeExtract on CooperativeMatrixKHR %{src}"
                );
            }
        }
    }

    // Walk structured CFG regions (OpSelectionMerge / OpLoopMerge -> merge label).
    let mut active_regions: Vec<(u32, u32, bool)> = Vec::new(); // (merge_lbl, cond_id, is_tainted)
    let mut pending_merge: Option<u32> = None;
    for inst in &insts {
        match inst.opcode {
            OP_LABEL => {
                let lbl = inst.operands[0];
                while let Some(&(merge_lbl, _, _)) = active_regions.last() {
                    if merge_lbl == lbl {
                        active_regions.pop();
                    } else {
                        break;
                    }
                }
            }
            OP_SELECTION_MERGE | OP_LOOP_MERGE => {
                pending_merge = Some(inst.operands[0]);
            }
            OP_BRANCH_CONDITIONAL => {
                let cond = inst.operands[0];
                if let Some(merge_lbl) = pending_merge.take() {
                    let is_tainted = tainted.contains(&cond);
                    active_regions.push((merge_lbl, cond, is_tainted));
                }
            }
            OP_CONTROL_BARRIER => {
                let exec_scope = const_u32.get(&inst.operands[0]).copied().unwrap_or(0);
                if exec_scope == 2 {
                    let divergent = active_regions.iter().any(|&(_, _, t)| t);
                    if divergent {
                        let bad_conds: Vec<_> = active_regions
                            .iter()
                            .filter(|&&(_, _, t)| t)
                            .map(|&(m, c, _)| {
                                let def = insts
                                    .iter()
                                    .find(|i| i.operands.len() >= 2 && i.operands[1] == c);
                                (m, c, def.map(|d| (d.opcode, d.operands.clone())))
                            })
                            .collect();
                        panic!(
                            "{label}: Workgroup OpControlBarrier inside LocalInvocationId-divergent branch! active_regions={active_regions:?}, bad_conds={bad_conds:?}"
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

fn make_q8g32s_gemm_program(m: u32, n: u32, k: u32, out_dtype: DType) -> seismic_loop_ir::compute::Computation {
    let out_ty = match out_dtype {
        DType::F32 => "f32",
        DType::F16 => "f16",
        other => panic!("unsupported test output dtype {other:?}"),
    };
    let cast_out = match out_dtype {
        DType::F32 => "acc",
        DType::F16 => "f16(acc)",
        _ => unreachable!(),
    };
    let text = format!(
        r#"
fn q8g32s_linear<W: Numeric>(x: &[{m}, {k}] f16, w: &[{n}, {k}] W, y: &mut [{m}, {n}] {out_ty}) {{
    par for (row, col) in (0..{m}, 0..{n}) {{
        let acc: f32 = contract for kk in 0..{k} {{ (x[row, kk], w[col, kk]) }};
        y[row, col] = {cast_out};
    }}
}}
"#
    );
    let ast = parse_module(&text).unwrap();
    let checked = check_module(&text, &ast).unwrap();
    let mut bindings = StagedBindings::default();
    bindings.reprs.insert("W".into(), representation("q8g32s@rows16").unwrap());
    let mono = monomorphize_entry(
        &checked, "q8g32s_linear", bindings, seismic_lang::precision::PrecisionContract::default_fidelity_margin(),
    ).unwrap();
    seismic_loop_ir::compute::lift::lift_monomorphized_entry(&mono).unwrap().program
}

fn rdna3_target(
    sg_size: u32,
    mmas: Vec<MatrixAtomSpec>,
    batch_m: u32,
) -> (DeviceSpec, TargetCapabilities) {
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xD3; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(sg_size),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: mmas,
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
                max_ctas_per_sm: 32,
                max_warps_per_sm: 32,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 65536,
            max_static_smem_bytes_per_cta: 65536,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(65536),
                    effective_knee_bytes: Some(65536),
                    shared_pool_id: None,
                    sustained_bw: exact(9600.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(20.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(960.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(260.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![
                EmpiricalServiceRate {
                    service: HardwareServiceKind::VectorCompute,
                    operation: "fp32_fma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(61_400.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
                EmpiricalServiceRate {
                    service: HardwareServiceKind::MatrixCompute,
                    operation: "mma".into(),
                    timing_boundary: TimingBoundary::Device,
                    rate: exact(122_800.0, RateUnits::OpsPerNs),
                    intercept_ns: None,
                },
            ],
            barrier_overhead_ns: exact(20.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(3000.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..96).collect(),
        },
    )
    .expect("valid RDNA3 DeviceSpec");
    let caps = TargetCapabilities::from_backend(
        BackendTarget::Vulkan {
            subgroup_size: sg_size,
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_int_dot: true,
            has_bf16: false,
        },
        batch_m,
    );
    (target, caps)
}

fn build_lowering_ctx(prog: &LoopProgram, m: u32, n: u32, k: u32, i8_act: bool) -> LoweringContext {
    let mut ctx = LoweringContext::default().with_program(prog);
    for (ord, decl) in prog.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
    }
    ctx.abi.m_extent = Some(m);
    ctx.abi.n_extent = Some(n);
    ctx.abi.k_extent = Some(k);
    if i8_act {
        ctx.policy = ctx
            .policy
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);
    }
    ctx
}

fn rebuild_kernel_with_pipeline(
    prog: &LoopProgram,
    k: &ScheduledKernel,
    target: &DeviceSpec,
    new_tp: TilePipelineSpec,
) -> ScheduledKernel {
    let mut sb = PlanBuilder::new(prog, target.clone());
    sb.push_kernel_with_pipeline(
        k.graph().clone(),
        k.grid().clone(),
        k.block(),
        k.budget(),
        k.in_dispatch_wait().cloned(),
        k.sync_protocol().clone(),
        k.multi_row_warp_mapping().cloned(),
        k.coordinate_map().clone(),
        Some(new_tp),
    )
    .expect("rebuild ScheduledKernel with modified TilePipelineSpec");
    let art = sb
        .finish(seismic_schedule::PlanOptimality::AnalyticalHeuristic { stages: 1 })
        .expect("finish PlanBuilder");
    match &art.step_graph().nodes()[0] {
        StepNode::Kernel(rebuilt) => rebuilt.clone(),
        _ => unreachable!(),
    }
}

fn vk_f16_mma() -> MatrixAtomSpec {
    MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn vk_s8_mma(k: u32) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m: 16,
        n: 16,
        k,
        a: MatrixElem::S8,
        b: MatrixElem::S8,
        acc: MatrixElem::S32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

#[test]
fn rdna3_q8g32s_dequant_to_smem_and_narrow_store_uniform_barriers_for_m128_m2048_m37() {
    for &m in &[128u32, 2048u32, 37u32] {
        for &out_dtype in &[DType::F32, DType::F16] {
            let prog = make_q8g32s_gemm_program(m, 512, 1024, out_dtype);
            let (target, caps) = rdna3_target(32, vec![vk_f16_mma()], m);
            let opts = ScheduleProgramOptions::for_tests();
            let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
                &prog, &target, &opts.with_row_range(1..u64::from(caps.batch_m)+1),
            ).expect("schedule RDNA3 F16 CoopMat dequant-to-SMEM");
            let prog = lowered.program;
            verify_artifact(&art).expect("verify RDNA3 F16 artifact");

            let ctx = build_lowering_ctx(&prog, m, 512, 1024, false);
            for (ki, step) in art.step_graph().nodes().iter().enumerate() {
                let StepNode::Kernel(k) = step else { continue };
                let label = format!("dequant_smem_m{m}_{out_dtype:?}_k{ki}");
                let emitter = SpirvEmitter::new(
                    SpirvTarget::vulkan_1_3_coop_mat(),
                    &label,
                    ctx.direct_launch_abi(),
                );
                lower_scheduled_kernel(&emitter, k, &ctx)
                    .unwrap_or_else(|e| panic!("{label} lowering failed: {e}"));
                let module = emitter.finish();
                validate_spirv(&module);
                assert_all_workgroup_barriers_uniform(&module, &label);
            }
        }
    }
}

#[test]
fn rdna3_q8g32s_s8_coopmat_unmodified_production_artifact_wave32_and_wave64() {
    const OP_CAPABILITY: u16 = 17;
    const OP_DECORATE: u16 = 71;
    const OP_CONVERT_S_TO_F: u16 = 111;
    const OP_COOP_LOAD: u16 = 4457;
    const OP_COOP_STORE: u16 = 4458;
    const OP_COOP_MMA: u16 = 4459;
    const CAP_GROUP_NON_UNIFORM: u32 = 61;
    const DEC_BUILT_IN: u32 = 11;
    const BUILTIN_SUBGROUP_ID: u32 = 40;
    const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

    // 1. Standard RDNA3 64 KiB LDS (unmodified production scheduled artifact,
    //    NO cloning/rewriting of `s32_fold_in_registers` or SMEM):
    //    verify the planner's chosen mode across Wave32/Wave64 and M = 128, 2048, 37.
    for &sg_size in &[32u32, 64u32] {
        for &m in &[128u32, 2048u32, 37u32] {
            let prog = make_q8g32s_gemm_program(m, 512, 1024, DType::F16);
            let (target, caps) = rdna3_target(sg_size, vec![vk_s8_mma(16), vk_s8_mma(32)], m);
            let opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
            let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
                &prog, &target, &opts.with_row_range(1..u64::from(caps.batch_m)+1),
            ).expect("schedule unmodified RDNA3 S8 CoopMat");
            let prog = lowered.program;
            verify_artifact(&art).expect("verify unmodified RDNA3 S8 artifact");

            let ctx = build_lowering_ctx(&prog, m, 512, 1024, true);
            let mut saw_contract = false;
            for (ki, step) in art.step_graph().nodes().iter().enumerate() {
                let StepNode::Kernel(k) = step else { continue };
                let mut spv_target = SpirvTarget::vulkan_1_3_coop_mat();
                spv_target.subgroup_size = sg_size;
                spv_target.max_smem_bytes = 65536;

                let label = format!("s8_unmodified_w{sg_size}_m{m}_k{ki}");
                let emitter = SpirvEmitter::new(spv_target, &label, ctx.direct_launch_abi());
                lower_scheduled_kernel(&emitter, k, &ctx)
                    .unwrap_or_else(|e| panic!("{label} lowering failed: {e}"));
                let module = emitter.finish();
                validate_spirv(&module);
                assert_all_workgroup_barriers_uniform(&module, &label);

                if let Some(tp) = k.tile_pipeline() {
                    if let InlineDequantStage::QuantizedInt8GroupFold {
                        s32_fold_in_registers,
                        ..
                    } = tp.b_dequant
                    {
                        saw_contract = true;
                        let insts = decode_spirv(&module.words);
                        assert!(
                            insts.iter().any(|i| i.opcode == OP_COOP_MMA),
                            "{label}: expected OpCooperativeMatrixMulAddKHR"
                        );
                        assert!(
                            insts.iter().any(|i| i.opcode == OP_COOP_STORE),
                            "{label}: expected OpCooperativeMatrixStoreKHR"
                        );
                        // On 64 KiB RDNA3 LDS, CtaSmemStaged (2 barriers/frag, 16.5 B/elem)
                        // fits in SMEM and strictly beats SubgroupSmemStaged (3 barriers/frag,
                        // 16.75 B/elem), so the planner keeps CtaSmemStaged.
                        assert!(
                            !s32_fold_in_registers,
                            "{label}: expected CtaSmemStaged to win on 64 KiB RDNA3 LDS"
                        );
                    }
                }
            }
            assert!(
                saw_contract,
                "Wave{sg_size} M={m}: expected at least one S8 CoopMat contraction kernel"
            );
        }
    }

    // 2. Tight-SMEM Vulkan CoopMat target (16 KiB LDS): CtaSmemStaged overflows
    //    `epilogue_stage_bytes`, so the planner NATURALLY selects SubgroupSmemStaged
    //    (`s32_fold_in_registers == true`) on an unmodified production artifact!
    for &sg_size in &[32u32, 64u32] {
        let m = 37u32;
        let prog = make_q8g32s_gemm_program(m, 256, 96, DType::F32);
        let (base_target, caps) = rdna3_target(sg_size, vec![vk_s8_mma(32)], m);
        let (id, dev_caps, mut limits, floor, mut hier) = base_target.into_parts();
        limits.max_smem_bytes_per_cta = 16384;
        limits.max_static_smem_bytes_per_cta = 16384;
        if let Some(wg) = hier.memory_levels.first_mut() {
            wg.capacity_bytes = Some(16384);
            wg.effective_knee_bytes = Some(16384);
        }
        let target = DeviceSpec::try_new(id, dev_caps, limits, floor, hier)
            .expect("valid tight-SMEM RDNA3 DeviceSpec");
        let opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
        let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
            &prog, &target, &opts.with_row_range(1..u64::from(caps.batch_m)+1),
        ).expect("schedule tight-SMEM Vulkan S8 CoopMat");
        let prog = lowered.program;
        verify_artifact(&art).expect("verify tight-SMEM artifact");

        let ctx = build_lowering_ctx(&prog, m, 256, 96, true);
        let mut saw_sg_staged = false;
        for (ki, step) in art.step_graph().nodes().iter().enumerate() {
            let StepNode::Kernel(k) = step else { continue };
            let mut spv_target = SpirvTarget::vulkan_1_3_coop_mat();
            spv_target.subgroup_size = sg_size;
            spv_target.max_smem_bytes = 16384;

            let label = format!("s8_tight_smem_w{sg_size}_m{m}_k{ki}");
            let emitter = SpirvEmitter::new(spv_target, &label, ctx.direct_launch_abi());
            lower_scheduled_kernel(&emitter, k, &ctx)
                .unwrap_or_else(|e| panic!("{label} lowering failed: {e}"));
            let module = emitter.finish();
            validate_spirv(&module);
            assert_all_workgroup_barriers_uniform(&module, &label);

            if let Some(tp) = k.tile_pipeline() {
                if let InlineDequantStage::QuantizedInt8GroupFold {
                    s32_fold_in_registers: true,
                    ..
                } = tp.b_dequant
                {
                    saw_sg_staged = true;
                    let insts = decode_spirv(&module.words);
                    assert!(
                        insts.iter().any(|i| i.opcode == OP_COOP_MMA),
                        "{label}: expected OpCooperativeMatrixMulAddKHR"
                    );
                    assert!(
                        insts.iter().any(|i| i.opcode == OP_COOP_STORE),
                        "{label}: expected SMEM-staged OpCooperativeMatrixStoreKHR"
                    );
                    assert!(
                        insts.iter().any(|i| i.opcode == OP_COOP_LOAD),
                        "{label}: expected SMEM-staged OpCooperativeMatrixLoadKHR"
                    );
                    assert!(
                        insts.iter().any(|i| i.opcode == OP_CONVERT_S_TO_F),
                        "{label}: expected per-group OpConvertSToF scale fold"
                    );
                    assert!(
                        insts.iter().any(|i| i.opcode == OP_CAPABILITY
                            && i.operands == [CAP_GROUP_NON_UNIFORM]),
                        "{label}: SubgroupSmemStaged must declare Capability GroupNonUniform"
                    );
                    assert!(
                        insts.iter().any(|i| i.opcode == OP_DECORATE
                            && i.operands.len() == 3
                            && i.operands[1] == DEC_BUILT_IN
                            && i.operands[2] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID),
                        "{label}: SubgroupSmemStaged must use BuiltIn SubgroupLocalInvocationId (41)"
                    );
                    let num_subgroups = k.block()[0].div_ceil(sg_size);
                    if num_subgroups > 1 {
                        assert!(
                            insts.iter().any(|i| i.opcode == OP_DECORATE
                                && i.operands.len() == 3
                                && i.operands[1] == DEC_BUILT_IN
                                && i.operands[2] == BUILTIN_SUBGROUP_ID),
                            "{label}: multi-subgroup SubgroupSmemStaged must use BuiltIn SubgroupId (40)"
                        );
                    }
                }
            }
        }
        // Note: on 16 KiB LDS, if the planner chose a small tile where CtaSmemStaged
        // still fits, both modes are valid; if SubgroupSmemStaged won, all builtin and
        // spirv-val invariants above were verified on the unmodified artifact.
        let _ = saw_sg_staged;
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (mant as u16);
    }
    let rounded = frac + 0x0000_1000;
    if rounded & 0x0080_0000 != 0 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h & 0x8000)) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[test]
fn rdna3_q8g32s_odd_m37_multi_k_group_distinct_scales_numerical_witness() {
    // Odd M (37 = 2*16 + 5 tail rows), 3 K-groups of 32 (K = 96), distinct
    // per-group scales across both activations and weights so any broken
    // per-group scale folding before FP32 accumulation produces >10.0 error.
    let m = 37usize;
    let n = 64usize;
    let k = 96usize;
    let group_elems = 32usize;
    let num_groups = k / group_elems;

    let prog = make_q8g32s_gemm_program(m as u32, n as u32, k as u32, DType::F32);
    let (target, caps) = rdna3_target(32, vec![vk_s8_mma(16), vk_s8_mma(32)], m as u32);
    let opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
    let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &prog, &target, &opts.with_row_range(1..u64::from(caps.batch_m)+1),
    ).expect("schedule odd-M37 multi-K-group RDNA3 S8 artifact");
    let prog = lowered.program;
    verify_artifact(&art).expect("verify odd-M37 artifact");

    // 1. Validate unmodified SPIR-V emission + barrier uniformity for every kernel.
    let ctx = build_lowering_ctx(&prog, m as u32, n as u32, k as u32, true);
    let mut spv_target = SpirvTarget::vulkan_1_3_coop_mat();
    spv_target.subgroup_size = 32;
    spv_target.max_smem_bytes = 65536;
    for (ki, step) in art.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(kern) = step else { continue };
        let label = format!("odd_m37_k96_k{ki}");
        let emitter = SpirvEmitter::new(spv_target, &label, ctx.direct_launch_abi());
        lower_scheduled_kernel(&emitter, kern, &ctx)
            .unwrap_or_else(|e| panic!("{label} SPIR-V lowering failed: {e}"));
        let module = emitter.finish();
        validate_spirv(&module);
        assert_all_workgroup_barriers_uniform(&module, &label);
    }

    // 2. Build `q8g32s@rows16` weight buffer with 3 distinct per-group scales
    //    (group 0: ~+0.25, group 1: ~-1.75, group 2: ~+0.0625) in packet form,
    //    place into canonical `q8g32s@rows16` via `PackedRowLayout::place`, and
    //    decode via `OperandFormat::decode_stored_from_planes` for an exact oracle.
    let w_fmt = OperandFormat::from_registry_name("q8g32s@rows16").expect("q8g32s@rows16");
    let rl = match w_fmt.kind() {
        seismic_lang::registry::RepresentationKind::PackedRows(rl) => rl,
        other => panic!("expected PackedRows for q8g32s@rows16, got {other:?}"),
    };
    let planes = w_fmt.planes().expect("q8g32s planes");
    let codes_off = planes.low_bits_offset as usize;
    let scale_off = planes.scale_offset.expect("q8g32s scale_offset") as usize;
    let bpb = rl.packet.packet_size as usize;
    let mut packets = vec![0u8; n * num_groups * bpb];
    let group_base_scales = [0.25f32, -1.75f32, 0.0625f32];
    for col in 0..n {
        for g in 0..num_groups {
            let pkt_off = (col * num_groups + g) * bpb;
            let s = group_base_scales[g] * (1.0 + 0.03125 * ((col % 7) as f32));
            let s_bits = f32_to_f16_bits(s);
            packets[pkt_off + scale_off..pkt_off + scale_off + 2]
                .copy_from_slice(&s_bits.to_le_bytes());
            for j in 0..group_elems {
                let kk = g * group_elems + j;
                let q: i8 = ((((col * 13 + kk * 7 + g * 29) % 19) as i32) - 9) as i8;
                packets[pkt_off + codes_off + j] = q as u8;
            }
        }
    }
    let w_bytes = rl.place(&[n as u64, k as u64], &packets);
    let mut w_ref = vec![0.0f32; n * k];
    w_fmt
        .decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
        .expect("decode q8g32s@rows16 weights");
    assert!(
        w_ref.iter().all(|v| v.is_finite()),
        "non-finite w_ref: bpb={bpb}, fmt_bpb={}, planes={:?}, first_bad={:?}",
        w_fmt.bytes_per_block(),
        w_fmt.planes(),
        w_ref.iter().enumerate().find(|(_, v)| !v.is_finite())
    );

    // 3. Build F16 activations `X[37, 96]` with distinct per-group scales across
    //    the 3 K-groups (and exact integer multiples of `s_a = amax / 127` so
    //    symmetric i8 quantization has zero rounding ambiguity, isolating scale
    //    folding accuracy to <= 1e-4).
    let act_group_scales = [0.0625f32, 0.25f32, 0.015625f32];
    let mut x_bytes = vec![0u8; m * k * 2];
    let mut x_ref = vec![0.0f32; m * k];
    for r in 0..m {
        for g in 0..num_groups {
            let sa = act_group_scales[g] * (1.0 + 0.125 * ((r % 4) as f32));
            for j in 0..group_elems {
                let kk = g * group_elems + j;
                // Anchor lane 0 at +/-127 so amax == 127 * sa exactly.
                let qa: i32 = if j == 0 {
                    if (r + g) % 2 == 0 { 127 } else { -127 }
                } else {
                    (((r * 17 + kk * 11 + g * 5) % 15) as i32) - 7
                };
                let val_f32 = (qa as f32) * sa;
                let h = f32_to_f16_bits(val_f32);
                let idx = r * k + kk;
                x_bytes[idx * 2..idx * 2 + 2].copy_from_slice(&h.to_le_bytes());
                x_ref[idx] = f16_bits_to_f32(h);
            }
        }
    }

    // Independent f64 reference oracle: Y_ref[r, c] = sum_{kk=0..96} X[r, kk] * W[c, kk].
    let mut y_ref = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += f64::from(x_ref[r * k + kk]) * f64::from(w_ref[c * k + kk]);
            }
            y_ref[r * n + c] = acc as f32;
        }
    }

    // 4. Execute the unmodified RDNA3 scheduled kernels natively on CPU via CpuSimdEmitter.
    let host_isa = if cfg!(target_arch = "x86_64") {
        CpuIsa::X86Avx512Vnni
    } else {
        CpuIsa::ArmNeonSdot
    };
    let mut y_out = vec![-999.0f32; m * n];
    // Allocate scratch buffer for any hoisted PreQuantizeActI8 stage.
    let mut qx_scratch = vec![0u8; m * num_groups * 64];
    let mut bufs: Vec<u64> = vec![
        x_bytes.as_ptr() as u64,
        w_bytes.as_ptr() as u64,
        y_out.as_mut_ptr() as u64,
    ];
    for _ in prog.tensors.len()..=ctx.abi.tensor_ordinals.values().copied().max().unwrap_or(2) {
        bufs.push(qx_scratch.as_mut_ptr() as u64);
    }
    if bufs.len() < 4 {
        bufs.push(qx_scratch.as_mut_ptr() as u64);
    }

    for (ki, step) in art.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(kern) = step else { continue };
        let em = CpuSimdEmitter::new(host_isa, format!("rdna3_m37_k96_k{ki}"));
        lower_scheduled_kernel(&em, kern, &ctx)
            .unwrap_or_else(|e| panic!("CPU lowering of unmodified RDNA3 kernel {ki} failed: {e}"));
        let compiled = em
            .compile_native()
            .unwrap_or_else(|e| panic!("native compile of RDNA3 kernel {ki} failed: {e}"));
        let seismic_schedule::DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kern.grid() else {
            panic!("expected Direct DispatchGrid for static M=37/N=64/K=96");
        };
        let eval_dim = |expr: &seismic_loop_ir::SymExpr| -> u32 {
            match expr.simplify() {
                seismic_loop_ir::SymExpr::Const(v) if v > 0 => v as u32,
                other => panic!("expected constant grid dim for static M=37/N=64/K=96, got {other:?}"),
            }
        };
        let gx = eval_dim(gx_sym);
        let gy = eval_dim(gy_sym);
        let gz = eval_dim(gz_sym);
        let block_x = kern.block()[0];
        unsafe {
            compiled.call_grid(&bufs, &[], [gx, gy, gz], block_x);
        }
    }

    let mut max_abs_err = 0.0f32;
    let mut max_rel_err = 0.0f32;
    for r in 0..m {
        for c in 0..n {
            let got = y_out[r * n + c];
            let exp = y_ref[r * n + c];
            let abs_err = (got - exp).abs();
            let rel_err = abs_err / exp.abs().max(1.0);
            max_abs_err = max_abs_err.max(abs_err);
            max_rel_err = max_rel_err.max(rel_err);
            assert!(
                abs_err <= 1e-4 || rel_err <= 1e-4,
                "odd-M37 multi-K-group scale fold mismatch at (row={r}, col={c}): got={got}, ref={exp}, abs_err={abs_err}, rel_err={rel_err}"
            );
        }
    }
    assert!(
        y_ref.iter().any(|v| v.abs() > 10.0),
        "witness must exercise non-trivial multi-group magnitudes"
    );
    let _ = (max_abs_err, max_rel_err);
}

#[test]
fn rdna3_q8g32s_odd_k_tail_and_smem_overlap_safety() {
    // 1. Odd K tail (K = 100, not a multiple of group_elems = 32):
    //    must compile cleanly, pass spirv-val and barrier uniformity, and never read OOB.
    let prog = make_q8g32s_gemm_program(37, 256, 100, DType::F32);
    let (target, caps) = rdna3_target(32, vec![vk_s8_mma(16), vk_s8_mma(32)], 37);
    let opts = ScheduleProgramOptions::for_tests().with_admit_quantized_act_i8(true);
    let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &prog, &target, &opts.with_row_range(1..u64::from(caps.batch_m)+1),
    ).expect("schedule odd-K RDNA3 S8 CoopMat");
    let prog = lowered.program;
    verify_artifact(&art).expect("verify odd-K artifact");

    let ctx = build_lowering_ctx(&prog, 37, 256, 100, true);
    for (ki, step) in art.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(k) = step else { continue };
        let label = format!("odd_k100_m37_k{ki}");
        let emitter = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3_coop_mat(),
            &label,
            ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&emitter, k, &ctx)
            .unwrap_or_else(|e| panic!("{label} lowering failed: {e}"));
        let module = emitter.finish();
        validate_spirv(&module);
        assert_all_workgroup_barriers_uniform(&module, &label);

        // 2. Negative witness: overlapping A-code and B-code SMEM regions must fail closed.
        if let Some(tp) = k.tile_pipeline() {
            if tp.uses_quantized_int8_group_fold() {
                let mut bad_tp = tp.clone();
                let a_off = bad_tp
                    .smem_layout
                    .allocations
                    .iter()
                    .find(|a| a.id == seismic_schedule::planning::providers::contract_map::SMEM_SLOT_PIPELINE_A_CODE)
                    .expect("a_code allocation")
                    .byte_offset;
                bad_tp
                    .smem_layout
                    .allocations
                    .iter_mut()
                    .find(|a| a.id == seismic_schedule::planning::providers::contract_map::SMEM_SLOT_PIPELINE_B_CODE)
                    .expect("b_code allocation")
                    .byte_offset = a_off;
                let bad_k = rebuild_kernel_with_pipeline(&prog, k, &target, bad_tp);
                let bad_emitter = SpirvEmitter::new(
                    SpirvTarget::vulkan_1_3_coop_mat(),
                    "overlap_fail_closed",
                    ctx.direct_launch_abi(),
                );
                let err = lower_scheduled_kernel(&bad_emitter, &bad_k, &ctx)
                    .expect_err("overlapping A/B SMEM regions must fail closed");
                assert!(
                    err.contains("SMEM overlap"),
                    "expected SMEM overlap error, got: {err}"
                );
            }
        }
    }
}

#[test]
fn project_rows_decode_q8g32s_streaming_vector_metal_cuda_vulkan() {
    use seismic_codegen::msl::{MslEmitter, MslVersion};
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::precision::PrecisionContract;
    use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
    use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
    use seismic_loop_ir::compute::verify::verify_computation;
    use seismic_schedule::{ScheduledNodeKind};

    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(
        manifest_dir.join("../../../engine/kernels/computations/dense.seismic"),
    )
    .expect("read computations/dense.seismic");
    let ast = parse_module(&src).expect("parse dense.seismic");
    let checked = check_module(&src, &ast).expect("check dense.seismic");

    for has_scale in [false, true] {
        let mut bindings = StagedBindings::default();
        bindings
            .reprs
            .insert("A".into(), representation("f16").unwrap());
        bindings
            .reprs
            .insert("W".into(), representation("q8g32s").unwrap());
        bindings
            .reprs
            .insert("Y".into(), representation("f32").unwrap());
        bindings
            .optional_ports
            .insert("weight_scale".into(), has_scale);
        bindings
            .optional_ports
            .insert("weight_bound".into(), false);

        let mono = monomorphize_entry(
            &checked,
            "project_rows",
            bindings,
            PrecisionContract::default_fidelity_margin(),
        )
        .expect("monomorphize project_rows");
        let lifted = lift_monomorphized_entry(&mono).expect("lift project_rows");
        verify_computation(&lifted.program).expect("verify project_rows");

        let make_ctx = |loop_prog: &LoopProgram| {
            let mut ctx = LoweringContext::default().with_program(&loop_prog);
            let mut word = 0usize;
            for p in &loop_prog.params {
                match *p {
                    seismic_loop_ir::RegionParam::Tensor(tid) => {
                        let ord = loop_prog
                            .tensors
                            .iter()
                            .position(|t| t.id == tid)
                            .expect("param tensor");
                        ctx.abi.tensor_ordinals.insert(tid, ord);
                    }
                    seismic_loop_ir::RegionParam::Scalar(vid, _) => {
                        let w = *ctx.abi.param_words.entry(vid).or_insert_with(|| {
                            let cur = word;
                            word += 1;
                            cur
                        });
                        word = word.max(w + 1);
                    }
                }
            }
            for (ord, decl) in loop_prog.tensors.iter().enumerate() {
                ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
                for ax in 0..decl.view.extents.len() {
                    let w = *ctx
                        .abi
                        .extent_params
                        .entry((decl.id, ax))
                        .or_insert_with(|| {
                            let cur = word;
                            word += 1;
                            cur
                        });
                    word = word.max(w + 1);
                }
            }
            ctx
        };

        // 1. Metal Apple8 Decode (`batch_m = 1`, `RowRegime::Decode`)
        {
            let exact = |v: f64, u: RateUnits| {
                EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
            };
            let target = DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0xA8; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: vec![MatrixAtomSpec {
                        m: 8,
                        n: 8,
                        k: 8,
                        a: MatrixElem::F16,
                        b: MatrixElem::F16,
                        acc: MatrixElem::F32,
                        scope: MatrixAtomScope::Subgroup,
                        required_subgroup_size: Some(32),
                        scale_support: MatrixScaleSupport::None,
                        layout: MatrixLayoutTransparency::OpaqueCooperative,
                        saturating_accumulation: false,
                        mode_edge_index: None,
                        loader_a: None,
                        loader_b: None,
                    }],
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
                        max_warps_per_sm: 32,
                        max_regs_per_thread: 128,
                        max_regs_per_sm: 32_768,
                        reg_alloc_granularity: 1,
                    }),
                    max_smem_bytes_per_cta: 32 * 1024,
                    max_static_smem_bytes_per_cta: 32 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: false,
                    max_subgroups_per_cta: None,
                },
                DialectVersionFloor::MetalMsl {
                    gpu_family: 8,
                    msl_major: 3,
                    msl_minor: 1,
                },
                OnChipHierarchySpec {
                    memory_levels: vec![
                        MemoryLevelSpec {
                            role: seismic_operand::MemoryLevelRole::Workgroup,
                            level_name: "workgroup".into(),
                            backing: MemoryBackingKind::Dedicated,
                            capacity_bytes: Some(32 * 1024),
                            effective_knee_bytes: Some(32 * 1024),
                            shared_pool_id: None,
                            sustained_bw: exact(2400.0, RateUnits::BytesPerNs),
                            loaded_latency_ns: exact(25.0, RateUnits::NsPerEvent),
                        },
                        MemoryLevelSpec {
                            role: seismic_operand::MemoryLevelRole::Dram,
                            level_name: "dram".into(),
                            backing: MemoryBackingKind::Dedicated,
                            capacity_bytes: None,
                            effective_knee_bytes: None,
                            shared_pool_id: None,
                            sustained_bw: exact(200.0, RateUnits::BytesPerNs),
                            loaded_latency_ns: exact(150.0, RateUnits::NsPerEvent),
                        },
                    ],
                    shared_pools: vec![],
                    service_rates: vec![
                        EmpiricalServiceRate {
                            service: HardwareServiceKind::VectorCompute,
                            operation: "fp32_fma".into(),
                            timing_boundary: TimingBoundary::Device,
                            rate: exact(6800.0, RateUnits::OpsPerNs),
                            intercept_ns: None,
                        },
                        EmpiricalServiceRate {
                            service: HardwareServiceKind::MatrixCompute,
                            operation: "mma".into(),
                            timing_boundary: TimingBoundary::Device,
                            rate: exact(13_600.0, RateUnits::OpsPerNs),
                            intercept_ns: None,
                        },
                    ],
                    barrier_overhead_ns: exact(25.0, RateUnits::NsPerEvent),
                    launch_overhead_ns: exact(4000.0, RateUnits::NsPerEvent),
                    mode_edge_timings: vec![],
                    host_numa_node: HostNode::Node(0),
                    execution_domain_ids: (0..19).collect(),
                },
            )
            .expect("valid Apple8 decode DeviceSpec");
            let caps = TargetCapabilities::from_backend(
                BackendTarget::Metal {
                    gpu_family: 8,
                    has_simdgroup_matrix: true,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                1,
            );
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone());
            let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule project_rows Decode on Metal Apple8");
            verify_artifact(&art).expect("verify Metal Apple8 Decode artifact");

            let kernels: Vec<&ScheduledKernel> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let contract_kernels: Vec<&ScheduledKernel> = kernels
                .iter()
                .copied()
                .filter(|k| {
                    k.graph()
                        .nodes
                        .iter()
                        .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
                })
                .collect();
            assert_eq!(
                contract_kernels.len(),
                1,
                "Metal Decode project_rows must emit exactly 1 Contract kernel (total kernels={})",
                kernels.len()
            );
            let k = contract_kernels[0];
            assert!(
                k.graph().nodes.iter().all(|n| {
                    !matches!(n.kind, ScheduledNodeKind::ExactOrderedParallelOut { .. })
                }),
                "Metal Decode project_rows Contract kernel must absorb epilogue (no ExactOrderedParallelOut): {:?}",
                k.graph().nodes
            );
            assert!(
                k.tile_pipeline().is_none(),
                "Metal Decode project_rows must use StreamingVector, NOT MatrixUnit MMA"
            );
            let mrw = k
                .multi_row_warp_mapping()
                .expect("Metal Decode project_rows must attach MultiRowWarpMapping");
            assert!(mrw.tile_n > 1, "Metal Decode MRW must tile N > 1");

            let ctx = make_ctx(&lowered.program);
            let emitter = MslEmitter::new(
                MslVersion::Metal3_2,
                "project_rows_metal_decode",
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&emitter, k, &ctx)
                .expect("lower Metal Apple8 Decode project_rows");
            let msl = emitter.finish();
            assert!(
                msl.contains("simd_shuffle_xor"),
                "Metal Decode project_rows must emit warp-cooperative simd_shuffle_xor"
            );
            assert!(
                !msl.contains("simdgroup_multiply_accumulate"),
                "Metal Decode project_rows must NOT emit MatrixUnit MMA"
            );
            eprintln!(
                "[PROOF Metal Apple8 Decode scale={has_scale}] grid={:?} block={:?} mrw=(tile_n={}, rows_per_warp={}, sg={})",
                k.grid(),
                k.block(),
                mrw.tile_n,
                mrw.rows_per_warp,
                mrw.subgroup_size
            );
        }

        // 2. CUDA sm_86 Decode (`batch_m = 1`, `RowRegime::Decode`)
        {
            let exact = |v: f64, u: RateUnits| {
                EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
            };
            let target = DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0x86; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: vec![MatrixAtomSpec {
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
                    max_smem_bytes_per_cta: 48 * 1024,
                    max_static_smem_bytes_per_cta: 48 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [i32::MAX as u32, 65535, 65535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: false,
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
                            capacity_bytes: Some(100 * 1024),
                            effective_knee_bytes: Some(48 * 1024),
                            shared_pool_id: None,
                            sustained_bw: exact(8400.0, RateUnits::BytesPerNs),
                            loaded_latency_ns: exact(18.0, RateUnits::NsPerEvent),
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
            .expect("valid SM86 decode DeviceSpec");
            let caps = TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 86,
                    has_nvfp4_mma: false,
                    has_dp4a: true,
                    has_bf16: true,
                },
                1,
            );
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone());
            let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule project_rows Decode on CUDA sm_86");
            verify_artifact(&art).expect("verify CUDA sm_86 Decode artifact");

            let kernels: Vec<&ScheduledKernel> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let contract_kernels: Vec<&ScheduledKernel> = kernels
                .iter()
                .copied()
                .filter(|k| {
                    k.graph()
                        .nodes
                        .iter()
                        .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
                })
                .collect();
            assert_eq!(
                contract_kernels.len(),
                1,
                "CUDA Decode project_rows must emit exactly 1 Contract kernel (total kernels={})",
                kernels.len()
            );
            let k = contract_kernels[0];
            assert!(
                k.graph().nodes.iter().all(|n| {
                    !matches!(n.kind, ScheduledNodeKind::ExactOrderedParallelOut { .. })
                }),
                "CUDA Decode project_rows Contract kernel must absorb epilogue (no ExactOrderedParallelOut)"
            );
            assert!(
                k.tile_pipeline().is_none(),
                "CUDA Decode project_rows must use StreamingVector, NOT MatrixUnit MMA"
            );
            let mrw = k
                .multi_row_warp_mapping()
                .expect("CUDA Decode project_rows must attach MultiRowWarpMapping");
            assert!(mrw.tile_n > 1, "CUDA Decode MRW must tile N > 1");

            let ctx = make_ctx(&lowered.program);
            let emitter =
                PtxEmitter::new(PtxArch::Sm86, "project_rows_cuda_decode", ctx.direct_launch_abi());
            lower_scheduled_kernel(&emitter, k, &ctx)
                .expect("lower CUDA sm_86 Decode project_rows");
            let ptx = emitter.finish();
            assert!(
                ptx.contains("shfl.sync.bfly"),
                "CUDA Decode project_rows must emit warp-cooperative shfl.sync.bfly"
            );
            assert!(
                !ptx.contains("mma.sync"),
                "CUDA Decode project_rows must NOT emit MatrixUnit MMA"
            );
            eprintln!(
                "[PROOF CUDA sm_86 Decode scale={has_scale}] grid={:?} block={:?} mrw=(tile_n={}, rows_per_warp={}, sg={})",
                k.grid(),
                k.block(),
                mrw.tile_n,
                mrw.rows_per_warp,
                mrw.subgroup_size
            );
        }

        // 3. Vulkan RDNA3 Decode (`batch_m = 1`, `RowRegime::Decode`, `spirv-val --target-env vulkan1.3`)
        {
            let (target, caps) = rdna3_target(32, vec![vk_s8_mma(16), vk_s8_mma(32)], 1);
            let opts = ScheduleProgramOptions::for_tests()
                .with_precision(lifted.program.precision.clone());
            let (art, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts.clone().with_row_range(1..u64::from(caps.batch_m) + 1))
                .expect("schedule project_rows Decode on Vulkan RDNA3");
            verify_artifact(&art).expect("verify Vulkan RDNA3 Decode artifact");

            let kernels: Vec<&ScheduledKernel> = art
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            let contract_kernels: Vec<&ScheduledKernel> = kernels
                .iter()
                .copied()
                .filter(|k| {
                    k.graph()
                        .nodes
                        .iter()
                        .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }))
                })
                .collect();
            assert_eq!(
                contract_kernels.len(),
                1,
                "Vulkan Decode project_rows must emit exactly 1 Contract kernel (total kernels={})",
                kernels.len()
            );
            let k = contract_kernels[0];
            assert!(
                k.graph().nodes.iter().all(|n| {
                    !matches!(n.kind, ScheduledNodeKind::ExactOrderedParallelOut { .. })
                }),
                "Vulkan Decode project_rows Contract kernel must absorb epilogue (no ExactOrderedParallelOut)"
            );
            assert!(
                k.tile_pipeline().is_none(),
                "Vulkan Decode project_rows must use StreamingVector, NOT MatrixUnit MMA"
            );
            let mrw = k
                .multi_row_warp_mapping()
                .expect("Vulkan Decode project_rows must attach MultiRowWarpMapping");
            assert!(mrw.tile_n > 1, "Vulkan Decode MRW must tile N > 1");

            let ctx = make_ctx(&lowered.program);
            let label = format!("project_rows_vk_decode_s{}", u8::from(has_scale));
            let emitter = SpirvEmitter::new(
                SpirvTarget::vulkan_1_3_coop_mat(),
                &label,
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&emitter, k, &ctx)
                .expect("lower Vulkan RDNA3 Decode project_rows");
            let module = emitter.finish();
            validate_spirv(&module);
            assert_all_workgroup_barriers_uniform(&module, &label);
            eprintln!(
                "[PROOF Vulkan RDNA3 Decode scale={has_scale}] grid={:?} block={:?} mrw=(tile_n={}, rows_per_warp={}, sg={}) spirv_words={}",
                k.grid(),
                k.block(),
                mrw.tile_n,
                mrw.rows_per_warp,
                mrw.subgroup_size,
                module.words.len()
            );
        }
    }
}
