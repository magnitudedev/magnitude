//! Offline regression test for issue #574 (`B * T > 65535` gridDim.y overflow)
//! on Seismic V2's `routed_experts_up` with `USE_RHT = true`.
//!
//! Verifies that scheduling and lowering `routed_experts_up` (`ACT = Relu2`,
//! `USE_RHT = true`) through Seismic V2 (`inspect_program`) for CUDA (`sm_86`,
//! `max_grid_dim = [2^31 - 1, 65535, 65535]`), Vulkan (`RDNA3`,
//! `max_grid_dim = [65535, 65535, 65535]`), and Metal (`Apple8`,
//! `max_grid_dim = [65535, 65535, 65535]`) keeps EVERY emitted kernel's
//! concrete launch grid within `max_grid_dim` on all three axes (especially
//! `gridDim.y <= 65535`) when `B * T = 2050 * 32 = 65600 > 65535` and even when
//! `B = 70000, T = 32` (`B * T = 2_240_000 > 65535`).

use std::collections::HashMap;

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_lang::registry;
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{LoopProgram, SymExpr, TensorId, ValId};
use seismic_operand::{
    DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, MatrixAtomScope,
    MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport, OnChipHierarchySpec,
    PhysicalIdentity, StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_schedule::{DispatchGrid, ScheduleProgramOptions, StepNode};

fn lift_routed_experts_up_rht() -> seismic_loop_ir::compute::lift::LiftedKernelEntry {
    let src = include_str!("../../../../engine/kernels/computations/routed.seismic");
    let ast = parse_module(src).expect("parse routed.seismic");
    let checked = check_module(src, &ast).expect("check routed.seismic");

    let mut b = StagedBindings::default();
    b.consts.insert(
        "ACT".to_string(),
        ConstValue::EnumVariant {
            enum_name: "UpActivation".to_string(),
            ordinal: 2, // Relu2
        },
    );
    b.consts.insert("USE_RHT".to_string(), ConstValue::Bool(true));
    let bf16 = registry::representation("bf16").expect("bf16 repr");
    b.reprs.insert("A".to_string(), bf16);
    b.reprs.insert("EUW".to_string(), bf16);
    b.reprs.insert("EDW".to_string(), bf16);
    for opt in ["records_up", "records_down", "up_scale"] {
        b.optional_ports.insert(opt.to_string(), false);
    }

    let mono = monomorphize_entry(
        &checked,
        "routed_experts_up",
        b,
        PrecisionContract::Exact,
    )
    .expect("monomorphize routed_experts_up USE_RHT=true");
    let lifted = lift_monomorphized_entry(&mono).expect("lift routed_experts_up USE_RHT=true");
    verify_computation(&lifted.program).expect("verify routed_experts_up USE_RHT=true");
    lifted
}

fn target_cuda_sm86() -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x86; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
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
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                },
            ),
            max_smem_bytes_per_cta: 96 * 1024,
            max_static_smem_bytes_per_cta: 96 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [i32::MAX as u32, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid CUDA sm_86 DeviceSpec")
}

fn target_vulkan_rdna3() -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xD3; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 16,
                k: 16,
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
            }],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                shader_fma_float32: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 8,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                },
            ),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid Vulkan RDNA3 DeviceSpec")
}

fn target_metal_apple8() -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA8; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 8,
                n: 8,
                k: 8,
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
            }],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                storage_buffer_16bit: true,
                shader_float16: true,
                shader_int8: true,
                shader_int16: true,
                shader_int64: true,
                shader_fma_float32: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 8,
                },
            ),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid Metal Apple8 DeviceSpec")
}

fn eval_sym(
    expr: &SymExpr,
    extents: &HashMap<(TensorId, usize), i64>,
    params: &HashMap<ValId, i64>,
    program: &LoopProgram,
) -> i64 {
    match expr {
        SymExpr::Const(v) => *v,
        SymExpr::Param(vid) => *params
            .get(vid)
            .unwrap_or_else(|| panic!("unmapped SymExpr::Param({vid:?}) in grid dimension")),
        SymExpr::Extent { tensor, axis } => {
            if let Some(&v) = extents.get(&(*tensor, *axis)) {
                return v;
            }
            let decl = program
                .tensors
                .iter()
                .find(|t| t.id == *tensor)
                .unwrap_or_else(|| panic!("unknown tensor {tensor:?} in SymExpr"));
            let inner = decl
                .view
                .extents
                .get(*axis)
                .unwrap_or_else(|| panic!("axis {axis} out of bounds for {tensor:?}"));
            assert!(
                inner != expr,
                "unmapped symbolic input extent {tensor:?}[{axis}]"
            );
            eval_sym(inner, extents, params, program)
        }
        SymExpr::Add(a, b) => {
            eval_sym(a, extents, params, program) + eval_sym(b, extents, params, program)
        }
        SymExpr::Sub(a, b) => {
            eval_sym(a, extents, params, program) - eval_sym(b, extents, params, program)
        }
        SymExpr::Mul(a, b) => {
            eval_sym(a, extents, params, program) * eval_sym(b, extents, params, program)
        }
        SymExpr::FloorDiv(a, b) => {
            eval_sym(a, extents, params, program)
                .div_euclid(eval_sym(b, extents, params, program))
        }
        SymExpr::CeilDiv(a, b) => {
            let num = eval_sym(a, extents, params, program);
            let den = eval_sym(b, extents, params, program);
            assert!(den > 0, "CeilDiv denominator must be > 0, got {den}");
            (num + den - 1) / den
        }
        SymExpr::Max(a, b) => {
            eval_sym(a, extents, params, program).max(eval_sym(b, extents, params, program))
        }
        SymExpr::Min(a, b) => {
            eval_sym(a, extents, params, program).min(eval_sym(b, extents, params, program))
        }
        other => panic!("unexpected SymExpr in grid dimension: {other:?}"),
    }
}

fn build_routed_experts_up_extents(
    program: &LoopProgram,
    m: i64,
    h: i64,
    e: i64,
    f: i64,
    b: i64,
    t: i64,
    tr: i64,
) -> (HashMap<(TensorId, usize), i64>, HashMap<ValId, i64>) {
    // Active tensor parameters of `routed_experts_up` with optional ports disabled:
    // 0: normalized [M, H]
    // 1: order      [B, T]
    // 2: blocks     [B]
    // 3: used       [1]
    // 4: placement  [E]
    // 5: expert_up  [TR, F, H]
    // 6: expert_down[TR, H, F]
    // 7: out        [B, T, H]
    let shapes: &[&[i64]] = &[
        &[m, h],
        &[b, t],
        &[b],
        &[1],
        &[e],
        &[tr, f, h],
        &[tr, h, f],
        &[b, t, h],
    ];
    let tensor_params: Vec<TensorId> = program
        .params
        .iter()
        .filter_map(|p| match *p {
            seismic_loop_ir::RegionParam::Tensor(tid) => Some(tid),
            seismic_loop_ir::RegionParam::Scalar(_, _) => None,
        })
        .collect();
    assert_eq!(
        tensor_params.len(),
        shapes.len(),
        "unexpected tensor param count for routed_experts_up"
    );
    let mut extents = HashMap::new();
    let mut params = HashMap::new();
    for (&tid, &dims) in tensor_params.iter().zip(shapes.iter()) {
        let decl = program
            .tensors
            .iter()
            .find(|decl| decl.id == tid)
            .unwrap_or_else(|| panic!("missing TensorDecl for param {tid:?}"));
        assert_eq!(decl.view.extents.len(), dims.len());
        for (ax, &val) in dims.iter().enumerate() {
            extents.insert((tid, ax), val);
            if let SymExpr::Param(vid) = decl.view.extents[ax] {
                if let Some(prev) = params.insert(vid, val) {
                    assert_eq!(prev, val, "conflicting binding for dim {vid:?}");
                }
            }
        }
    }
    (extents, params)
}

#[test]
fn routed_experts_up_rht_large_grid_never_overflows_grid_dim_y() {
    let lifted = lift_routed_experts_up_rht();
    let targets = [
        ("cuda_sm86", target_cuda_sm86()),
        ("vulkan_rdna3", target_vulkan_rdna3()),
        ("metal_apple8", target_metal_apple8()),
    ];

    // Exact #574 case (`B * T = 65600 > 65535`) plus an extreme case where
    // `B > 65535` itself (`B = 70000, T = 32 -> B * T = 2_240_000`).
    let shapes = [
        ("issue_574_B2050_T32", 6i64, 256, 4, 256, 2050, 32, 4),
        ("extreme_B70000_T32", 6i64, 256, 4, 256, 70_000, 32, 4),
    ];

    for (target_name, target) in targets {
        let limits = target.limits().max_grid_dim;
        let opts = ScheduleProgramOptions::for_device(&target)
            .with_precision(lifted.program.precision.clone())
            .with_row_range(1..65);
        let (artifact, lowered_ir, emitted, _) =
            seismic_runtime::execution::compile::inspect_program(&lifted.program, &target, &opts)
                .unwrap_or_else(|e| panic!("inspect_program failed for {target_name}: {e}"));

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|node| match node {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(kernels.len(), emitted.len());
        assert!(
            kernels.len() >= 3,
            "{target_name}: routed_experts_up USE_RHT=true should emit gather, contractions, and RHT stages"
        );

        for (shape_name, m, h, e, f, b, t, tr) in shapes {
            assert!(b * t > 65_535);
            let (extents, params) = build_routed_experts_up_extents(
                &lowered_ir.program,
                m,
                h,
                e,
                f,
                b,
                t,
                tr,
            );
            for (k_idx, kernel) in kernels.iter().enumerate() {
                let DispatchGrid::Direct([gx_expr, gy_expr, gz_expr]) = kernel.grid() else {
                    continue;
                };
                let gx = eval_sym(gx_expr, &extents, &params, &lowered_ir.program);
                let gy = eval_sym(gy_expr, &extents, &params, &lowered_ir.program);
                let gz = eval_sym(gz_expr, &extents, &params, &lowered_ir.program);

                assert!(
                    gx >= 1 && gx <= i64::from(limits[0]),
                    "{target_name} {shape_name} kernel#{k_idx}: grid.x={gx} ({gx_expr:?}) exceeds max_grid_dim[0]={}",
                    limits[0]
                );
                assert!(
                    gy >= 1 && gy <= i64::from(limits[1]),
                    "{target_name} {shape_name} kernel#{k_idx}: grid.y={gy} ({gy_expr:?}) exceeds max_grid_dim[1]={}",
                    limits[1]
                );
                assert!(
                    gz >= 1 && gz <= i64::from(limits[2]),
                    "{target_name} {shape_name} kernel#{k_idx}: grid.z={gz} ({gz_expr:?}) exceeds max_grid_dim[2]={}",
                    limits[2]
                );
            }
        }
    }
}
