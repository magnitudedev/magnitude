//! Claim N2 Closure Suite: Multi-backend (CUDA `sm_86`/`sm_120`, Metal
//! `Apple9`/`Apple10 NAX`, Vulkan `RDNA3`, CPU `AVX2`/`AMX`) precision-contract
//! propagation, rounding/accumulation preservation, forbidden precision-downgrade
//! rejection, and live hardware loaded numerical fidelity oracle.
//!
//! Host-runnable tests make ZERO `Devices::discover` calls and exercise real
//! production `seismic-lang`, `seismic-loop-ir`, `seismic-operand`,
//! `seismic-schedule`, `seismic-codegen`, and `seismic-runtime` compilation,
//! lowering, and verification APIs.
//!
//! Live hardware execution is gated behind
//! `#[ignore = "opens real device; run via mrig"]`.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Arc;

use seismic_codegen::cpu::{CpuDeviceInfo, CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{
    lower_scheduled_kernel, LoweringPolicy, QuantAccumulationAdmission,
};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget, SPIRV_MAGIC};
use seismic_codegen::{DirectLaunchAbi, KernelMeta, PdlPolicy, SimtBuilder};
use seismic_lang::device::SubgroupContract;
use seismic_lang::intrinsics::MathOp;
use seismic_lang::precision::{
    DeclaredProvenance, Finite, MeasuredErrorSummary, ObservableTarget, PrecisionBound,
    PrecisionContract, BF16_ROUNDING_RMS_F64, MARGIN_BITS_F64,
};
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ExactFloorSet, StagedBindings,
};
use seismic_lang::reference_math::{
    evaluate as eval_ref_recipe, scalar_recipe, ReferenceScalar, RoundedF32, ScalarOp,
};
use seismic_lang::registry::{self, BackendName};
use seismic_lang::types::DType;
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::PrecisionContract as LoopPrecisionContract;
use seismic_operand::recipe::cuda_matrix_candidates;
use seismic_operand::views::{
    check_lossy_narrowing_legality, evaluate_narrowing_admission, NarrowingDecision,
    NarrowingRejectReason, NarrowingTarget,
};
use seismic_operand::{
    derive_recipes_for_device_spec_for_role, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    FloatControlCapabilities, FloatControlsIndependence, FloatWidthControlCapabilities,
    HardExecutionLimits, HostNode, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixOperandRole, MatrixScaleSupport, OnChipHierarchySpec,
    OperandFormat, PhysicalIdentity, ReportedResidency, ResidencyLimits, StorageCapabilities,
    SubgroupOps,
};
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::compile_bridge::{
    build_device_spec_from_discovery, CpuAmxSupport, OpenedDeviceBackendDiscovery,
};
use seismic_runtime::devices::Devices;
use seismic_runtime::execution::compile::{inspect_program, inspect_selected_region_with_policy};
use seismic_runtime::execution::{
    enqueue_formed, form_for_device_with_options, BoundArg, DispatchArgs,
};
use seismic_runtime::memory::Charges;
use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
use seismic_schedule::planning::partition::propose_plan_graph_alternatives_for_device_spec;
use seismic_schedule::planning::region_compose::{
    compose_region_for_device_spec, RegionDispatchRegime, RegionEntryInput,
};
use seismic_schedule::{ScheduleProgramOptions, StepNode};
use seismic_topology::ExecutorSelector;

const N2_LIVE_EXACT_ARITH_SRC: &str = r#"
fn n2_live_exact_arith<dim N>(
    a: &[N] f32,
    b: &[N] f32,
    c: &[N] f32,
    out_arith: &mut [N] f32,
    out_max: &mut [N] f32,
) {
    par for i in 0..N {
        let p = a[i] * b[i];
        out_arith[i] = p + c[i];
        out_max[i] = max(a[i], b[i]);
    }
}
"#;

const N2_LIVE_EXACT_ORDER_SRC: &str = r#"
fn n2_live_exact_order<dim K>(x: &[K] f32, out: &mut [1] f32) {
    out[0] = reduce(Sum) for k in 0..K { x[k] };
}
"#;

const N2_LIVE_BF16_GEMM_SRC: &str = r#"
fn n2_live_bf16_gemm<dim M, dim N, dim K>(
    a: &[M, K] bf16,
    b: &[N, K] bf16,
    c: &mut [M, N] f32,
) {
    par for m in 0..M {
        par for n in 0..N {
            c[m, n] = contract for k in 0..K { (a[m, k], b[n, k]) };
        }
    }
}
"#;

// ============================================================================
// SPIR-V inspection constants & helpers
// ============================================================================

const OP_CAPABILITY: u16 = 17;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;

const CAP_DENORM_PRESERVE: u32 = 4464;
const CAP_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
const CAP_ROUNDING_MODE_RTE: u32 = 4467;

const EXEC_MODE_DENORM_PRESERVE: u32 = 4459;
const EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
const EXEC_MODE_ROUNDING_MODE_RTE: u32 = 4462;

const DEC_NO_CONTRACTION: u32 = 42;

#[derive(Debug)]
struct SpirvInst {
    opcode: u16,
    operands: Vec<u32>,
}

fn decode_spirv(words: &[u32]) -> Vec<SpirvInst> {
    assert!(words.len() >= 5 && words[0] == SPIRV_MAGIC);
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let w = words[i];
        let count = (w >> 16) as usize;
        let opcode = (w & 0xFFFF) as u16;
        assert!(count >= 1 && i + count <= words.len());
        out.push(SpirvInst {
            opcode,
            operands: words[i + 1..i + count].to_vec(),
        });
        i += count;
    }
    assert_eq!(i, words.len());
    out
}

fn validate_spirv_words(words: &[u32], label: &str) {
    let _ = decode_spirv(words);
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(mut child) => {
            child
                .stdin
                .take()
                .expect("spirv-val stdin")
                .write_all(&bytes)
                .expect("write SPIR-V bytes");
            let out = child.wait_with_output().expect("wait spirv-val");
            assert!(
                out.status.success(),
                "spirv-val failed for {label}:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => panic!("failed spawning spirv-val for {label}: {err}"),
    }
}

fn has_spirv_cap(insts: &[SpirvInst], cap: u32) -> bool {
    insts
        .iter()
        .any(|i| i.opcode == OP_CAPABILITY && i.operands.first() == Some(&cap))
}

fn has_spirv_exec_mode_width(insts: &[SpirvInst], mode: u32, width: u32) -> bool {
    insts.iter().any(|i| {
        i.opcode == OP_EXECUTION_MODE
            && i.operands.len() >= 3
            && i.operands[1] == mode
            && i.operands[2] == width
    })
}

fn count_spirv_no_contraction(insts: &[SpirvInst]) -> usize {
    insts
        .iter()
        .filter(|i| {
            i.opcode == OP_DECORATE && i.operands.len() >= 2 && i.operands[1] == DEC_NO_CONTRACTION
        })
        .count()
}

// ============================================================================
// Synthetic target DeviceSpecs (zero `Devices::discover`)
// ============================================================================

fn full_float_controls() -> FloatControlCapabilities {
    let w = FloatWidthControlCapabilities {
        denorm_preserve: true,
        denorm_flush_to_zero: false,
        signed_zero_inf_nan_preserve: true,
        rounding_mode_rte: true,
        rounding_mode_rtz: false,
    };
    FloatControlCapabilities {
        f16: w,
        f32: w,
        f64: FloatWidthControlCapabilities::default(),
        denorm_behavior_independence: FloatControlsIndependence::All,
        rounding_mode_independence: FloatControlsIndependence::All,
    }
}

fn make_gpu_device(
    tag: u8,
    subgroup: SubgroupContract,
    matrix_atoms: Vec<MatrixAtomSpec>,
    max_smem: u32,
    host_poll: bool,
    float_controls: FloatControlCapabilities,
    dialect: DialectVersionFloor,
) -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([tag; 16]),
        DeviceCapabilities {
            subgroup,
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                push_constant_16bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                workgroup_8bit: true,
                buffer_device_address: true,
                descriptor_only_fallback: false,
                max_storage_buffer_range: u64::MAX,
                min_storage_buffer_offset_alignment: 16,
                native_shared_load_width_bytes: 16,
                device_coherent_memory: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                shader_int64: true,
                buffer_int64_atomics: true,
                workgroup_int64_atomics: true,
                shader_fma_float16: true,
                shader_fma_float32: true,
                shader_fma_float64: false,
            },
            float_controls,
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 64,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 256,
            }),
            max_smem_bytes_per_cta: max_smem,
            max_static_smem_bytes_per_cta: max_smem.min(49_152),
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: host_poll,
            max_subgroups_per_cta: None,
        },
        dialect,
        OnChipHierarchySpec::default(),
    )
    .expect("valid GPU DeviceSpec")
}

fn cuda_sm86_spec() -> DeviceSpec {
    make_gpu_device(
        0x86,
        SubgroupContract::GuaranteedFixed(32),
        cuda_matrix_candidates(86, true, false),
        99 * 1024,
        true,
        full_float_controls(),
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
    )
}

fn cuda_sm120_spec() -> DeviceSpec {
    make_gpu_device(
        0xC0,
        SubgroupContract::GuaranteedFixed(32),
        cuda_matrix_candidates(120, true, true),
        99 * 1024,
        true,
        full_float_controls(),
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
    )
}

fn metal_apple9_spec() -> DeviceSpec {
    make_gpu_device(
        0xA9,
        SubgroupContract::GuaranteedFixed(32),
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
                MatrixLayoutTransparency::OpaqueCooperative,
            ),
            MatrixAtomSpec::new_dense(
                8,
                8,
                8,
                MatrixElem::BF16,
                MatrixElem::BF16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::OpaqueCooperative,
            ),
        ],
        32 * 1024,
        true,
        full_float_controls(),
        DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 3,
            msl_minor: 2,
        },
    )
}

fn metal_apple10_nax_spec() -> DeviceSpec {
    make_gpu_device(
        0xAA,
        SubgroupContract::GuaranteedFixed(32),
        vec![
            MatrixAtomSpec::new_dense(
                32,
                32,
                32,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::OpaqueCooperative,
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
            MatrixAtomSpec::new_dense(
                32,
                32,
                32,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::OpaqueCooperative,
            ),
        ],
        32 * 1024,
        true,
        full_float_controls(),
        DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        },
    )
}

fn vulkan_rdna3_spec(float_controls: FloatControlCapabilities) -> DeviceSpec {
    make_gpu_device(
        0xB3,
        SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: true,
        },
        vec![MatrixAtomSpec {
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
        }],
        64 * 1024,
        false,
        float_controls,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
    )
}

fn cpu_avx2_spec() -> DeviceSpec {
    let info = CpuDeviceInfo {
        arch: "x86_64",
        isa: CpuDeviceInfo::select_x86_isa(false, false, true),
        logical_cores: 16,
        physical_cores: 8,
        has_avx512vnni: false,
        has_avx512f: false,
        has_avx512fp16: false,
        has_avx512bf16: false,
        has_avx2: true,
        has_neon: false,
        has_neon_dotprod: false,
        has_neon_i8mm: false,
        has_neon_fp16: false,
    };
    build_device_spec_from_discovery(
        PhysicalIdentity::Registry(0xC202),
        HostNode::Node(0),
        &OpenedDeviceBackendDiscovery::Cpu {
            info: &info,
            props: None,
            has_sme2: false,
            amx: CpuAmxSupport::default(),
        },
        None,
    )
    .expect("CPU AVX2 DeviceSpec")
}

fn cpu_amx_spec() -> DeviceSpec {
    let info = CpuDeviceInfo {
        arch: "x86_64",
        isa: CpuDeviceInfo::select_x86_isa(true, true, true),
        logical_cores: 32,
        physical_cores: 16,
        has_avx512vnni: true,
        has_avx512f: true,
        has_avx512fp16: true,
        has_avx512bf16: true,
        has_avx2: true,
        has_neon: false,
        has_neon_dotprod: false,
        has_neon_i8mm: false,
        has_neon_fp16: false,
    };
    build_device_spec_from_discovery(
        PhysicalIdentity::Registry(0xC203),
        HostNode::Node(0),
        &OpenedDeviceBackendDiscovery::Cpu {
            info: &info,
            props: None,
            has_sme2: false,
            amx: CpuAmxSupport {
                os_tile_perm: true,
                bf16: true,
                int8: true,
                fp16: false,
            },
        },
        None,
    )
    .expect("CPU AMX DeviceSpec")
}

fn lift_entry(
    source: &str,
    entry: &str,
    bindings: StagedBindings,
    precision: PrecisionContract,
) -> seismic_loop_ir::compute::Computation {
    let ast = parse_module(source).expect("parse module");
    let checked = check_module(source, &ast).expect("check module");
    let mono = monomorphize_entry(&checked, entry, bindings, precision).expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify");
    lifted.program
}

// ============================================================================
// 1. Host test: PrecisionContract algebra, default_fidelity_margin() boundary,
//    and the 5 precision-closure.md discriminators via reference_math
// ============================================================================

#[test]
fn n2_precision_contract_algebra_and_default_fidelity_margin_oracle() {
    let exact = PrecisionContract::Exact;
    let default_fm = PrecisionContract::default_fidelity_margin();
    assert!(exact.is_exact());
    assert!(!default_fm.is_exact());
    assert_ne!(exact.stable_digest(), default_fm.stable_digest());

    // Exact default_fidelity_margin() formula:
    // ε <= 2^(-1.85) * sqrt(max(b_sto, 1.660e-3)) ≈ 0.011303...
    let floor_allowance = 2.0f64.powf(-MARGIN_BITS_F64) * BF16_ROUNDING_RMS_F64.sqrt();
    let target = ObservableTarget::result(0);
    let prov = DeclaredProvenance::default();

    // Observe error strictly below and strictly above floor_allowance on unit-power reference.
    let make_err = |delta: f32| {
        MeasuredErrorSummary::observe_use_f32(&target, DType::F32, &[1.0f32], &[1.0f32 + delta])
            .expect("observe error")
    };
    let zero_err = make_err(0.0);
    let below_err = make_err((floor_allowance * 0.90) as f32);
    let above_err = make_err((floor_allowance * 1.10) as f32);

    // An empirical sample (even with 0.0 measured error!) cannot prove universal
    // bit-exactness, so `PrecisionContract::Exact` intentionally rejects empirical
    // `MeasuredErrorSummary::observe_use_f32` (semantic proof required, precision-closure.md).
    assert!(
        !exact.satisfies_error(&target, &prov, &zero_err),
        "PrecisionContract::Exact must never accept a finite empirical trial as semantic proof"
    );
    assert!(
        !exact.satisfies_error(&target, &prov, &make_err(f32::EPSILON)),
        "PrecisionContract::Exact must reject any nonzero empirical error"
    );
    assert!(default_fm.satisfies_error(&target, &prov, &zero_err));
    assert!(
        default_fm.satisfies_error(&target, &prov, &below_err),
        "default_fidelity_margin must admit error below 2^(-1.85)*sqrt(1.660e-3)={floor_allowance}"
    );
    assert!(
        !default_fm.satisfies_error(&target, &prov, &above_err),
        "default_fidelity_margin must reject error above {floor_allowance}"
    );

    // Zero reference power requires zero error: any nonzero output fails closed at observation.
    let zero_power_err =
        MeasuredErrorSummary::observe_use_f32(&target, DType::F32, &[0.0f32], &[1e-6f32])
            .expect_err("nonzero output against zero-power reference must fail closed");
    assert!(
        zero_power_err.contains("zero-power"),
        "unexpected zero-power error: {zero_power_err}"
    );
    let zero_power_exact =
        MeasuredErrorSummary::observe_use_f32(&target, DType::F32, &[0.0f32], &[0.0f32])
            .expect("zero-power exact match must observe cleanly");
    assert!(default_fm.satisfies_error(&target, &prov, &zero_power_exact));

    // Intersecting with Exact produces Exact; PerObservable enforces conjunctive bounds.
    assert_eq!(default_fm.intersect(&exact), PrecisionContract::Exact);
    let conjunctive = PrecisionContract::try_per_observable(
        PrecisionBound::fidelity_margin_default(),
        vec![(
            target.clone(),
            vec![
                PrecisionBound::fidelity_margin_default(),
                PrecisionBound::relative_rms(1e-4).unwrap(),
            ],
        )],
    )
    .expect("conjunctive PerObservable");
    assert!(!conjunctive.satisfies_error(&target, &prov, &make_err(1e-3)));
    assert!(conjunctive.satisfies_error(&target, &prov, &make_err(5e-5)));
    assert_ne!(conjunctive.stable_digest(), default_fm.stable_digest());

    // Coarse weight noise provenance expands allowance ONLY on the coarse output port.
    let port1 = ObservableTarget::result(1);
    let mut coarse_prov = DeclaredProvenance::default();
    coarse_prov.set_weight_noise(target.clone(), Finite::new(0.05).unwrap());
    let err_3pct = make_err(0.03);
    assert!(default_fm.satisfies_error(&target, &coarse_prov, &err_3pct));
    assert!(
        !default_fm.satisfies_error(&port1, &coarse_prov, &err_3pct),
        "coarse weight provenance must remain isolated per observable"
    );

    // Verify the 5 precision-closure.md discriminators via language-owned `reference_math`:
    // 1. Double rounding: x = 1 + 2^-8 + 2^-12
    //    Direct F32 -> BF16 gives 1 + 2^-7 (0x3F81); via F16 -> BF16 rounds down to 1.0 (0x3F80).
    let x_dr = 1.0f32 + 2.0f32.powi(-8) + 2.0f32.powi(-12);
    let f32_to_bf16 = scalar_recipe(ScalarOp::Cast(DType::BF16), &[DType::F32]);
    let f32_to_f16 = scalar_recipe(ScalarOp::Cast(DType::F16), &[DType::F32]);
    let f16_to_f32 = scalar_recipe(ScalarOp::Cast(DType::F32), &[DType::F16]);
    let direct_bf16 = eval_ref_recipe(&f32_to_bf16, &[ReferenceScalar::F32(x_dr.to_bits())])
        .expect("direct f32->bf16");
    let via_f16 = eval_ref_recipe(&f32_to_f16, &[ReferenceScalar::F32(x_dr.to_bits())])
        .expect("f32->f16");
    let via_f16_f32 = eval_ref_recipe(&f16_to_f32, &[via_f16]).expect("f16->f32");
    let double_rounded_bf16 =
        eval_ref_recipe(&f32_to_bf16, &[via_f16_f32]).expect("via f16->bf16");
    assert_eq!(direct_bf16, ReferenceScalar::BF16(0x3F81));
    assert_eq!(double_rounded_bf16, ReferenceScalar::BF16(0x3F80));
    assert_ne!(direct_bf16, double_rounded_bf16);

    // 2. FMA contraction discriminator: (1 + 2^-13) * (1 - 2^-13) - 1
    //    Unfused F32 rounds product to 1.0 -> result 0.0; fused FMA gives -2^-26.
    let a_c = 1.0f32 + 2.0f32.powi(-13);
    let b_c = 1.0f32 - 2.0f32.powi(-13);
    let unfused = (a_c * b_c) - 1.0f32;
    let fused = a_c.mul_add(b_c, -1.0f32);
    assert_eq!(unfused.to_bits(), 0.0f32.to_bits());
    assert_eq!(fused, -2.0f32.powi(-26));

    // 3. Binary16 subnormal preservation: 2^-24 is exact in F16 (0x0001), half ties to +0.0.
    let f16_min_sub = 2.0f32.powi(-24);
    let f16_half_sub = 2.0f32.powi(-25);
    assert_eq!(
        eval_ref_recipe(&f32_to_f16, &[ReferenceScalar::F32(f16_min_sub.to_bits())]).unwrap(),
        ReferenceScalar::F16(0x0001)
    );
    assert_eq!(
        eval_ref_recipe(&f32_to_f16, &[ReferenceScalar::F32(f16_half_sub.to_bits())]).unwrap(),
        ReferenceScalar::F16(0x0000)
    );

    // 4. Signed int8 product accumulation: 2 * (-128)*(-128) = 32768 overflows i16, fits i32.
    let s8_acc_i32 = (-128i32) * (-128i32) + (-128i32) * (-128i32);
    assert_eq!(s8_acc_i32, 32_768);
    assert!(s8_acc_i32 > i32::from(i16::MAX));

    // 5. Reference exp/sqrt bit-exact recipes return canonical qNaN (0x7FC0_0000) on NaN.
    let exp_rec = scalar_recipe(ScalarOp::Math(MathOp::Exp), &[DType::F32]);
    let exp_nan = eval_ref_recipe(&exp_rec, &[ReferenceScalar::F32(0x7FC0_1234)]).unwrap();
    assert_eq!(exp_nan, ReferenceScalar::F32(0x7FC0_0000));
}

// ============================================================================
// 2. Host test: Multi-backend Exact vs Lossy codegen across CUDA (sm_86, sm_120),
//    Metal (Apple9, Apple10 NAX), Vulkan (RDNA3), and CPU (AVX2, AMX)
// ============================================================================

#[test]
fn n2_multibackend_exact_vs_lossy_lowering_ptx_msl_spirv_cpu() {
    let source = r#"
fn rounding_oracle_kernel(
    a: &[8] f32,
    b: &[8] f32,
    c: &[8] f32,
    out: &mut [8] f32,
) {
    par for i in 0..8 {
        let prod = a[i] * b[i];
        let diff = prod - c[i];
        let m = max(diff, a[i]);
        out[i] = exp(m) + rsqrt(abs(b[i]) + 1.0f32) + sqrt(abs(c[i]) + 1.0f32);
    }
}
"#;
    let exact = PrecisionContract::Exact;
    let lossy = PrecisionContract::default_fidelity_margin();
    let prog_exact = lift_entry(
        source,
        "rounding_oracle_kernel",
        StagedBindings::default(),
        exact.clone(),
    );
    let prog_lossy = lift_entry(
        source,
        "rounding_oracle_kernel",
        StagedBindings::default(),
        lossy.clone(),
    );

    // ---- A. CUDA sm_86 and sm_120 ----
    for (name, spec, expect_pdl) in [
        ("sm_86", cuda_sm86_spec(), false),
        ("sm_120", cuda_sm120_spec(), true),
    ] {
        let (_a_e, _l_e, k_ex, ctx_ex) = inspect_program(
            &prog_exact,
            &spec,
            &ScheduleProgramOptions::for_device(&spec).with_precision(exact.clone()),
        )
        .unwrap_or_else(|e| panic!("CUDA {name} Exact failed: {e:?}"));
        let (_a_l, _l_l, k_lo, ctx_lo) = inspect_program(
            &prog_lossy,
            &spec,
            &ScheduleProgramOptions::for_device(&spec).with_precision(lossy.clone()),
        )
        .unwrap_or_else(|e| panic!("CUDA {name} Lossy failed: {e:?}"));

        assert_eq!(ctx_ex.policy.precision, LoopPrecisionContract::Exact);
        assert_eq!(
            ctx_ex.policy.quant_accum_admission,
            QuantAccumulationAdmission::WideF32
        );
        assert_eq!(
            ctx_lo.policy.precision,
            LoopPrecisionContract::default_fidelity_margin()
        );
        assert!(
            k_ex[0].disable_fmad,
            "CUDA {name} Exact must set disable_fmad=true"
        );
        assert!(
            !k_lo[0].disable_fmad,
            "CUDA {name} Lossy should leave disable_fmad=false"
        );

        let ptx_ex = &k_ex[0].source.text;
        let ptx_lo = &k_lo[0].source.text;
        assert!(
            ptx_ex.contains("mul.rn.f32")
                && ptx_ex.contains("add.rn.f32")
                && ptx_ex.contains("sqrt.rn.f32")
                && ptx_ex.contains("div.rn.f32"),
            "CUDA {name} Exact PTX must use explicit IEEE .rn ops:\n{ptx_ex}"
        );
        assert!(
            !ptx_ex.contains("ex2.approx") && !ptx_ex.contains("rsqrt.approx"),
            "CUDA {name} Exact PTX must never emit approx transcendentals:\n{ptx_ex}"
        );
        assert!(
            ptx_lo.contains("ex2.approx") && ptx_lo.contains("rsqrt.approx"),
            "CUDA {name} Lossy PTX should emit fast approx transcendentals:\n{ptx_lo}"
        );
        assert_eq!(ptx_lo.contains("griddepcontrol"), expect_pdl);
        assert_ne!(k_ex[0].source_digest, k_lo[0].source_digest);

        // Direct PtxEmitter::supports_rounded_f32 + max_f32 exact-vs-lossy witness.
        let ptx_target = if name == "sm_120" {
            PtxTarget::SM120
        } else {
            PtxTarget::SM86
        };
        let ptx_em = PtxEmitter::new(
            ptx_target,
            "rounded_probe",
            DirectLaunchAbi {
                buffer_count: 1,
                word_count: 0,
            },
        );
        for op in [
            RoundedF32::Add,
            RoundedF32::Sub,
            RoundedF32::Mul,
            RoundedF32::Div,
            RoundedF32::Sqrt,
            RoundedF32::Fma,
        ] {
            assert!(ptx_em.supports_rounded_f32(op));
        }
        ptx_em.set_kernel_meta(KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: PdlPolicy::disabled(),
        });
        ptx_em.set_exact_math(true);
        let lhs = ptx_em.const_f32(1.0);
        let rhs = ptx_em.const_f32(2.0);
        let _ = ptx_em.max_f32(lhs, rhs);
        let ptx_mod = ptx_em.try_finish_module().expect("ptx exact max module");
        assert!(ptx_mod.disable_fmad);
        assert!(
            ptx_mod.ptx.contains("max.NaN.f32"),
            "CUDA {name} Exact PtxEmitter::max_f32 must emit max.NaN.f32"
        );
    }

    // ---- B. Metal Apple9 (MSL 3.2) and Apple10 NAX (MSL 4.0) ----
    for (name, spec) in [
        ("Apple9", metal_apple9_spec()),
        ("Apple10_NAX", metal_apple10_nax_spec()),
    ] {
        let (_a_e, _l_e, k_ex, ctx_ex) = inspect_program(
            &prog_exact,
            &spec,
            &ScheduleProgramOptions::for_device(&spec).with_precision(exact.clone()),
        )
        .unwrap_or_else(|e| panic!("Metal {name} Exact failed: {e:?}"));
        let (_a_l, _l_l, k_lo, _ctx_lo) = inspect_program(
            &prog_lossy,
            &spec,
            &ScheduleProgramOptions::for_device(&spec).with_precision(lossy.clone()),
        )
        .unwrap_or_else(|e| panic!("Metal {name} Lossy failed: {e:?}"));

        assert_eq!(ctx_ex.policy.precision, LoopPrecisionContract::Exact);
        assert!(
            k_ex[0].require_safe_math,
            "Metal {name} Exact must enforce MTLMathModeSafe (require_safe_math=true)"
        );
        assert!(
            !k_lo[0].require_safe_math,
            "Metal {name} Lossy should leave require_safe_math=false"
        );
        let msl_ex = &k_ex[0].source.text;
        let msl_lo = &k_lo[0].source.text;
        // Exact lowering routes scalar float arithmetic and transcendentals through
        // bit-exact word-recipe helpers (`as_type<uint>` + word helpers), never fast `exp`/`rsqrt`.
        assert!(
            msl_ex.contains("as_type<uint>")
                && !msl_ex.contains(" exp(")
                && !msl_ex.contains(" rsqrt("),
            "Metal {name} Exact MSL must emit bit-exact word recipes (no fast exp/rsqrt):\n{msl_ex}"
        );
        assert!(
            msl_lo.contains("exp2(") && msl_lo.contains("rsqrt("),
            "Metal {name} Lossy MSL should emit native fast exp2/rsqrt:\n{msl_lo}"
        );
        assert_ne!(k_ex[0].source_digest, k_lo[0].source_digest);

        // Direct MslEmitter exact_math witness: metal::precise::* transcendentals + require_safe_math.
        let msl_ver = if name == "Apple10_NAX" {
            MslVersion::Metal4_0
        } else {
            MslVersion::Metal3_2
        };
        let msl_em = MslEmitter::new(
            msl_ver,
            "msl_precise_probe",
            DirectLaunchAbi {
                buffer_count: 1,
                word_count: 0,
            },
        );
        msl_em.set_kernel_meta(KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: PdlPolicy::disabled(),
        });
        msl_em.set_exact_math(true);
        let x = msl_em.const_f32(1.0);
        let _ = msl_em.exp_f32(x);
        let _ = msl_em.rsqrt_f32(x);
        let _ = msl_em.sqrt_f32(x);
        let msl_mod = msl_em.try_finish_module().expect("msl precise module");
        assert!(msl_mod.require_safe_math);
        assert!(
            msl_mod.msl.contains("metal::precise::exp(")
                && msl_mod.msl.contains("metal::precise::rsqrt(")
                && msl_mod.msl.contains("metal::precise::sqrt("),
            "Metal {name} Exact MslEmitter must emit metal::precise::*:\n{}",
            msl_mod.msl
        );
    }

    // ---- C. Vulkan RDNA3 (SPIR-V 1.6 float controls + NoContraction + independence) ----
    let vk_full = vulkan_rdna3_spec(full_float_controls());
    let (_a_e, _l_e, k_vk_ex, ctx_vk_ex) = inspect_program(
        &prog_exact,
        &vk_full,
        &ScheduleProgramOptions::for_device(&vk_full).with_precision(exact.clone()),
    )
    .expect("Vulkan RDNA3 Exact failed");
    let (_a_l, _l_l, k_vk_lo, _ctx_vk_lo) = inspect_program(
        &prog_lossy,
        &vk_full,
        &ScheduleProgramOptions::for_device(&vk_full).with_precision(lossy.clone()),
    )
    .expect("Vulkan RDNA3 Lossy failed");

    assert_eq!(ctx_vk_ex.policy.precision, LoopPrecisionContract::Exact);
    let spv_ex = k_vk_ex[0].spirv_words.as_ref().expect("Vulkan Exact SPIR-V");
    let spv_lo = k_vk_lo[0].spirv_words.as_ref().expect("Vulkan Lossy SPIR-V");
    validate_spirv_words(spv_ex, "n2_vk_rdna3_exact");
    validate_spirv_words(spv_lo, "n2_vk_rdna3_lossy");

    let insts_ex = decode_spirv(spv_ex);
    let insts_lo = decode_spirv(spv_lo);
    assert!(has_spirv_cap(&insts_ex, CAP_SIGNED_ZERO_INF_NAN_PRESERVE));
    assert!(has_spirv_cap(&insts_ex, CAP_ROUNDING_MODE_RTE));
    assert!(has_spirv_cap(&insts_ex, CAP_DENORM_PRESERVE));
    assert!(has_spirv_exec_mode_width(
        &insts_ex,
        EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE,
        32
    ));
    assert!(has_spirv_exec_mode_width(
        &insts_ex,
        EXEC_MODE_ROUNDING_MODE_RTE,
        32
    ));
    assert!(has_spirv_exec_mode_width(
        &insts_ex,
        EXEC_MODE_DENORM_PRESERVE,
        32
    ));
    assert_eq!(
        count_spirv_no_contraction(&insts_lo),
        0,
        "Vulkan RDNA3 Lossy SPIR-V must not emit NoContraction"
    );
    assert!(!has_spirv_exec_mode_width(
        &insts_lo,
        EXEC_MODE_ROUNDING_MODE_RTE,
        32
    ));
    assert_ne!(k_vk_ex[0].source_digest, k_vk_lo[0].source_digest);

    // Direct SpirvEmitter NoContraction witness on float arithmetic (Exact vs Standard):
    let spv_target = SpirvTarget::from_device_spec(&vk_full).expect("SpirvTarget from RDNA3");
    let emit_spv_arith = |exact_flag: bool| {
        let em = SpirvEmitter::new(
            spv_target,
            if exact_flag {
                "spv_exact_nocontract"
            } else {
                "spv_std_contract"
            },
            DirectLaunchAbi {
                buffer_count: 1,
                word_count: 0,
            },
        );
        em.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: PdlPolicy::disabled(),
        });
        em.set_exact_math(exact_flag);
        let a = em.const_f32(1.0 + 2.0f32.powi(-13));
        let b = em.const_f32(1.0 - 2.0f32.powi(-13));
        let c = em.const_f32(-1.0);
        let p = em.mul_f32(a, b);
        let s = em.add_f32(p, c);
        let _ = em.exp_f32(s);
        em.try_finish().expect("SpirvEmitter arith finish")
    };
    let m_spv_ex = emit_spv_arith(true);
    let m_spv_lo = emit_spv_arith(false);
    validate_spirv_words(&m_spv_ex.words, "spv_exact_nocontract");
    validate_spirv_words(&m_spv_lo.words, "spv_std_contract");
    let d_spv_ex = decode_spirv(&m_spv_ex.words);
    let d_spv_lo = decode_spirv(&m_spv_lo.words);
    assert!(
        count_spirv_no_contraction(&d_spv_ex) > 0,
        "Vulkan RDNA3 Exact SpirvEmitter must decorate float arithmetic with NoContraction"
    );
    assert_eq!(
        count_spirv_no_contraction(&d_spv_lo),
        0,
        "Vulkan RDNA3 Standard SpirvEmitter must not emit NoContraction"
    );

    // Joint float-controls independence negative control:
    // If device advertises FloatControlsIndependence::None and f16 lacks RTE/DenormPreserve,
    // a mixed f16+f32 exact shader must NOT emit illegal unsupported f16 execution modes.
    let mixed_f16_src = r#"
fn mixed_f16_exact(x: &[8] f16, y: &mut [8] f16) {
    par for i in 0..8 {
        let v = f32(x[i]) * 1.5f32 + 0.25f32;
        y[i] = f16(v);
    }
}
"#;
    let mixed_prog = lift_entry(
        mixed_f16_src,
        "mixed_f16_exact",
        StagedBindings::default(),
        exact.clone(),
    );
    let restricted_fc = FloatControlCapabilities {
        f16: FloatWidthControlCapabilities::default(),
        f32: FloatWidthControlCapabilities {
            denorm_preserve: true,
            denorm_flush_to_zero: false,
            signed_zero_inf_nan_preserve: true,
            rounding_mode_rte: true,
            rounding_mode_rtz: false,
        },
        f64: FloatWidthControlCapabilities::default(),
        denorm_behavior_independence: FloatControlsIndependence::None,
        rounding_mode_independence: FloatControlsIndependence::None,
    };
    let vk_restricted = vulkan_rdna3_spec(restricted_fc);
    let (_a_r, _l_r, k_vk_res, _) = inspect_program(
        &mixed_prog,
        &vk_restricted,
        &ScheduleProgramOptions::for_device(&vk_restricted).with_precision(exact.clone()),
    )
    .expect("restricted float-controls mixed f16/f32 exact must compile safely");
    let spv_res = k_vk_res[0].spirv_words.as_ref().expect("SPIR-V");
    validate_spirv_words(spv_res, "n2_vk_restricted_fc");
    let insts_res = decode_spirv(spv_res);
    assert!(
        !has_spirv_exec_mode_width(&insts_res, EXEC_MODE_ROUNDING_MODE_RTE, 16)
            && !has_spirv_exec_mode_width(&insts_res, EXEC_MODE_DENORM_PRESERVE, 16),
        "must never emit unsupported 16-bit RTE/DenormPreserve modes"
    );

    // ---- D. CPU AVX2 and CPU AMX ----
    for (name, spec, expect_amx_define) in [
        ("AVX2", cpu_avx2_spec(), "#define SEISMIC_TARGET_X86_AMX 0"),
        ("AMX", cpu_amx_spec(), "#define SEISMIC_TARGET_X86_AMX 1"),
    ] {
        let (_a_e, _l_e, k_ex, ctx_ex) = inspect_program(
            &prog_exact,
            &spec,
            &ScheduleProgramOptions::for_device(&spec).with_precision(exact.clone()),
        )
        .unwrap_or_else(|e| panic!("CPU {name} Exact failed: {e:?}"));
        let (_a_l, _l_l, k_lo, _ctx_lo) = inspect_program(
            &prog_lossy,
            &spec,
            &ScheduleProgramOptions::for_device(&spec).with_precision(lossy.clone()),
        )
        .unwrap_or_else(|e| panic!("CPU {name} Lossy failed: {e:?}"));

        assert_eq!(ctx_ex.policy.precision, LoopPrecisionContract::Exact);
        let c_ex = &k_ex[0]
            .cpu_c_source
            .as_ref()
            .expect("CPU Exact C source")
            .c_source;
        let c_lo = &k_lo[0]
            .cpu_c_source
            .as_ref()
            .expect("CPU Lossy C source")
            .c_source;
        assert!(
            c_ex.contains(expect_amx_define),
            "CPU {name} C source missing `{expect_amx_define}`"
        );
        assert!(
            c_ex.contains("Seismic exact arithmetic requires strict floating-point compilation")
                && c_ex.contains("#pragma clang fp contract(off)")
                && c_ex.contains("#pragma GCC optimize (\"fp-contract=off\")"),
            "CPU {name} Exact C source must emit EXACT_FLOAT_MODE guard + fp-contract=off pragmas"
        );
        assert!(
            !c_lo.contains("Seismic exact arithmetic requires strict floating-point compilation"),
            "CPU {name} Lossy C source must not force EXACT_FLOAT_MODE guard"
        );
        assert_ne!(k_ex[0].source_digest, k_lo[0].source_digest);
    }

    // Verify CpuSimdEmitter::supports_rounded_f32 gates on exact_math.
    let cpu_em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "cpu_rounded_probe");
    assert!(!cpu_em.supports_rounded_f32(RoundedF32::Add));
    cpu_em.set_exact_math(true);
    for op in [
        RoundedF32::Add,
        RoundedF32::Sub,
        RoundedF32::Mul,
        RoundedF32::Div,
        RoundedF32::Sqrt,
        RoundedF32::Fma,
    ] {
        assert!(cpu_em.supports_rounded_f32(op));
    }
}

// ============================================================================
// 3. Host test: BF16/FP16/F32/Q4/Q8/NVFP4 precision admission, forbidden
//    downgrade rejection across all backends, and CPU IR bit-exact oracle
// ============================================================================

#[test]
fn n2_quantized_and_mixed_precision_admission_and_forbidden_downgrades() {
    let exact = PrecisionContract::Exact;
    let lossy = PrecisionContract::default_fidelity_margin();
    let empty_floors = ExactFloorSet::default();
    let prov = DeclaredProvenance::default();

    // 1. Narrowing legality matrix (`seismic_operand::check_lossy_narrowing_legality`
    //    & `evaluate_narrowing_admission`):
    //    - Lossless identity (F16->F16, BF16->BF16) admitted even under Exact.
    assert_eq!(
        check_lossy_narrowing_legality(
            DType::F16,
            NarrowingTarget::F16,
            &exact,
            &empty_floors,
            false,
            None,
            &prov,
        ),
        Ok(NarrowingDecision::Lossless)
    );
    assert_eq!(
        check_lossy_narrowing_legality(
            DType::BF16,
            NarrowingTarget::Bf16,
            &exact,
            &empty_floors,
            false,
            None,
            &prov,
        ),
        Ok(NarrowingDecision::Lossless)
    );

    //    - Lossy narrowing (F32 -> BF16 / F16 / TF32 / I8 / FP4) MUST be rejected under Exact
    //      and under site_exact_floor = true even if caller is default_fidelity_margin()!
    for target in [
        NarrowingTarget::F16,
        NarrowingTarget::Bf16,
        NarrowingTarget::Tf32,
        NarrowingTarget::I8,
        NarrowingTarget::Fp4,
    ] {
        assert_eq!(
            check_lossy_narrowing_legality(
                DType::F32,
                target,
                &exact,
                &empty_floors,
                false,
                None,
                &prov,
            ),
            Err(NarrowingRejectReason::CallerContractExact),
            "Exact contract must reject F32 -> {target:?}"
        );
        assert_eq!(
            check_lossy_narrowing_legality(
                DType::F32,
                target,
                &lossy,
                &empty_floors,
                true,
                None,
                &prov,
            ),
            Err(NarrowingRejectReason::ExactFloorActive),
            "non-relaxable site exact floor must reject F32 -> {target:?}"
        );
    }

    //    - Under default_fidelity_margin(): F32->F16/TF32/BF16/I8 admitted (with range proof
    //      for F16), while F32->FP4 (min_rel_rms = 5e-2 > 1.13e-2 floor) fails ToleranceTooTight!
    assert_eq!(
        check_lossy_narrowing_legality(
            DType::F32,
            NarrowingTarget::Tf32,
            &lossy,
            &empty_floors,
            false,
            None,
            &prov,
        ),
        Ok(NarrowingDecision::AdmittedLossy {
            src: DType::F32,
            target: NarrowingTarget::Tf32,
        })
    );
    assert_eq!(
        check_lossy_narrowing_legality(
            DType::F32,
            NarrowingTarget::Fp4,
            &lossy,
            &empty_floors,
            false,
            None,
            &prov,
        ),
        Err(NarrowingRejectReason::ToleranceTooTight),
        "default_fidelity_margin (~1.13%) must reject F32 -> FP4 (5% floor)"
    );
    let f16_no_range =
        evaluate_narrowing_admission(DType::F32, NarrowingTarget::F16, &lossy, true, false, None);
    let f16_with_range =
        evaluate_narrowing_admission(DType::F32, NarrowingTarget::F16, &lossy, true, true, None);
    assert!(f16_no_range.range_proof_required && !f16_no_range.numerically_admissible);
    assert!(f16_with_range.numerically_admissible);

    // 2. Hardware matrix-atom operand recipe derivation across BF16, FP16, F32, Q4_0, Q8_0, NVFP4:
    //    - Devices with matrix atoms derive legal recipes for every supported format;
    //    - `cpu_avx2` (no matrix atoms) must NOT hallucinate matrix recipes (returns empty).
    let formats = [
        ("f32", OperandFormat::from_registry_name("f32").unwrap()),
        ("f16", OperandFormat::from_registry_name("f16").unwrap()),
        ("bf16", OperandFormat::from_registry_name("bf16").unwrap()),
        ("q4_0", OperandFormat::from_registry_name("q4_0").unwrap()),
        ("q8_0", OperandFormat::from_registry_name("q8_0").unwrap()),
        ("nvfp4", OperandFormat::from_registry_name("nvfp4").unwrap()),
    ];
    let devices: [(&str, DeviceSpec); 7] = [
        ("cuda_sm86", cuda_sm86_spec()),
        ("cuda_sm120", cuda_sm120_spec()),
        ("metal_apple9", metal_apple9_spec()),
        ("metal_apple10_nax", metal_apple10_nax_spec()),
        ("vulkan_rdna3", vulkan_rdna3_spec(full_float_controls())),
        ("cpu_avx2", cpu_avx2_spec()),
        ("cpu_amx", cpu_amx_spec()),
    ];
    for (dev_name, spec) in &devices {
        for (fmt_name, fmt) in &formats {
            let recipes = derive_recipes_for_device_spec_for_role(
                fmt,
                spec,
                None,
                MatrixOperandRole::RhsB,
            );
            if *dev_name == "cpu_avx2" {
                assert!(
                    recipes.is_empty(),
                    "cpu_avx2 without matrix_atoms must not hallucinate matrix recipes for {fmt_name}"
                );
            } else if *dev_name == "cpu_amx" && *fmt_name == "f32" {
                // AMX tiles support BF16 and S8 (no native F32 tile atom); lossy narrowing
                // is checked independently via `check_lossy_narrowing_legality`.
            } else if *dev_name == "vulkan_rdna3" && matches!(*fmt_name, "f32" | "bf16") {
                // Synthetic RDNA3 F16-only CoopMat profile has F16 atoms (not BF16/F32).
            } else {
                assert!(
                    !recipes.is_empty(),
                    "device {dev_name} must derive at least one legal matrix recipe for format {fmt_name}"
                );
            }
        }
    }

    // 3. Production `inspect_selected_region_with_policy` rejects forbidden precision downgrades
    //    on EVERY backend (CUDA sm_86/sm_120, Metal Apple9/Apple10 NAX, Vulkan RDNA3, CPU AVX2/AMX)!
    let contract_src = r#"
fn exact_dot_contract(a: &[16] f32, b: &[16] f32, out: &mut [1] f32) {
    out[0] = contract for k in 0..16 { (a[k], b[k]) };
}
"#;
    let prog_exact = lift_entry(
        contract_src,
        "exact_dot_contract",
        StagedBindings::default(),
        exact.clone(),
    );

    for (dev_name, spec) in &devices {
        let composed = compose_region_for_device_spec(
            &[RegionEntryInput {
                entry_name: "exact_dot_contract".into(),
                bindings_signature: "f32".into(),
                program: prog_exact.clone(),
                port_bindings: Vec::new(),
                parallel_domain: Default::default(),
                resource_estimate: Default::default(),
            }],
            RegionDispatchRegime::General,
            spec,
        )
        .unwrap_or_else(|e| panic!("{dev_name} compose failed: {e:?}"));
        let plan_graph = build_plan_graph_from_composed_for_device_spec(
            &composed,
            spec,
            Some(1),
            None,
            None,
            None,
        )
        .unwrap_or_else(|e| panic!("{dev_name} plan_graph failed: {e:?}"));
        let alts = propose_plan_graph_alternatives_for_device_spec(
            &plan_graph,
            &composed.program,
            false,
            spec,
            false,
            None,
        )
        .unwrap_or_else(|e| panic!("{dev_name} alternatives failed: {e:?}"));
        let winning = alts
            .alternatives
            .into_iter()
            .next()
            .expect("at least one legal plan")
            .into_execution(0, vec![0]);
        let opts = ScheduleProgramOptions::for_device(spec).with_precision(exact.clone());
        let host_poll = spec.limits().supports_in_dispatch_host_poll;

        let forbidden_policies = [
            // Relaxed Standard policy forced under PrecisionContract::Exact
            LoweringPolicy::default().with_in_dispatch_host_poll(host_poll),
            // QuantizedActI8 forced under Exact
            LoweringPolicy::default()
                .with_precision(PrecisionContract::Exact)
                .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8)
                .with_in_dispatch_host_poll(host_poll),
            // ProvenF16x2 forced under Exact
            LoweringPolicy::default()
                .with_precision(PrecisionContract::Exact)
                .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 {
                    max_abs_x: 8.0,
                })
                .with_in_dispatch_host_poll(host_poll),
            // Split-brain Exact precision with Standard admit
            LoweringPolicy {
                precision: PrecisionContract::Exact,
                precision: LoopPrecisionContract::default_fidelity_margin(),
                supports_in_dispatch_host_poll: host_poll,
                pdl_policy: PdlPolicy::disabled(),
                ..LoweringPolicy::default()
            },
        ];

        for forbidden in &forbidden_policies {
            assert!(
                inspect_selected_region_with_policy(
                    "exact_dot_contract",
                    &composed,
                    &winning,
                    spec,
                    &opts,
                    forbidden,
                )
                .is_err(),
                "{dev_name}: forbidden precision downgrade must fail closed: {forbidden:?}"
            );
        }

        // Legal Exact policy succeeds on every backend.
        let legal_exact = LoweringPolicy::default()
            .with_precision(PrecisionContract::Exact)
            .with_in_dispatch_host_poll(host_poll);
        inspect_selected_region_with_policy(
            "exact_dot_contract",
            &composed,
            &winning,
            spec,
            &opts,
            &legal_exact,
        )
        .unwrap_or_else(|e| panic!("{dev_name}: legal Exact policy must succeed: {e:?}"));
    }

    // 4. Host CPU IR bit-exact interpreter oracle on adversarial rounding/cancellation/subnormal
    //    inputs (zero `Devices::discover`).
    let adv_src = r#"
fn cpu_ir_exact_oracle(a: &[6] f32, b: &[6] f32, c: &[6] f32, out: &mut [6] f32) {
    par for i in 0..6 {
        let p = a[i] * b[i];
        out[i] = p + c[i];
    }
}
"#;
    let adv_prog = lift_entry(
        adv_src,
        "cpu_ir_exact_oracle",
        StagedBindings::default(),
        exact.clone(),
    );
    let avx2 = cpu_avx2_spec();
    let (art, _low, _kernels, mut ctx) = inspect_program(
        &adv_prog,
        &avx2,
        &ScheduleProgramOptions::for_device(&avx2).with_precision(exact.clone()),
    )
    .expect("compile cpu_ir_exact_oracle");
    let sched_kernel = art
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("scheduled kernel");
    ctx.policy = ctx.policy.with_precision(PrecisionContract::Exact);

    let emitter = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "cpu_ir_exact_oracle");
    emitter.set_kernel_meta(KernelMeta {
        block_threads: 1,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 0,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });
    lower_scheduled_kernel(&emitter, sched_kernel, &ctx).expect("lower CPU IR exact kernel");

    // Adversarial test vectors:
    //   [0]: FMA contraction probe (1+2^-13)*(1-2^-13) + (-1.0) -> MUST be +0.0 (unfused), NOT -2^-26
    //   [1]: Catastrophic cancellation (1e7 * 1.0) + (-1e7) -> 0.0
    //   [2]: Subnormal preservation: f32::from_bits(1) * 1.0 + 0.0 -> f32::from_bits(1)
    //   [3]: Signed zero: (-0.0) * 1.0 + (-0.0) -> -0.0 (sign bit preserved!)
    //   [4]: Precision edge: (1.0 + 2^-23) * 1.0 + 2^-24 -> exact RNE tie-to-even (1.0 + 2^-22)
    //   [5]: Overflow-free large scale: 1.0e38 * 1.0 + (-1.0e38) -> 0.0
    let a_vals = [
        1.0f32 + 2.0f32.powi(-13),
        1.0e7f32,
        f32::from_bits(1),
        -0.0f32,
        1.0f32 + 2.0f32.powi(-23),
        1.0e38f32,
    ];
    let b_vals = [1.0f32 - 2.0f32.powi(-13), 1.0, 1.0, 1.0, 1.0, 1.0];
    let c_vals = [
        -1.0f32,
        -1.0e7f32,
        0.0f32,
        -0.0f32,
        2.0f32.powi(-24),
        -1.0e38f32,
    ];
    let expected: Vec<f32> = (0..6).map(|i| (a_vals[i] * b_vals[i]) + c_vals[i]).collect();

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, a_vals.iter().flat_map(|v| v.to_le_bytes()).collect());
    mem.set_bytes(1, b_vals.iter().flat_map(|v| v.to_le_bytes()).collect());
    mem.set_bytes(2, c_vals.iter().flat_map(|v| v.to_le_bytes()).collect());
    mem.set_bytes(
        3,
        [f32::from_bits(0xDEAD_BEEF); 6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    let block_x = sched_kernel.block()[0].max(1);
    let total_ctas = 6u32.div_ceil(block_x);
    for cta_x in 0..total_ctas {
        emitter
            .execute(
                &mut mem,
                &CpuExecParams {
                    ctaid: [cta_x, 0, 0],
                    ..Default::default()
                },
            )
            .expect("execute CPU IR exact kernel");
    }
    for i in 0..6 {
        let got = mem.read_f32(3, i).expect("read out[i]");
        assert_eq!(
            got.to_bits(),
            expected[i].to_bits(),
            "CPU IR exact oracle lane {i}: got={} ({:#010x}) expected={} ({:#010x})",
            got,
            got.to_bits(),
            expected[i],
            expected[i].to_bits()
        );
    }

    // 5. Offline compile check for all 3 live N2 hardware kernels across CUDA, Metal,
    //    Vulkan, and CPU so the `#[ignore]` hardware oracle is guaranteed syntax/type clean.
    let mut b_exact_arith = StagedBindings::default();
    b_exact_arith.known_dims.insert("N".into(), 8);
    let p_live_arith = lift_entry(
        N2_LIVE_EXACT_ARITH_SRC,
        "n2_live_exact_arith",
        b_exact_arith,
        PrecisionContract::Exact,
    );
    let mut b_exact_order = StagedBindings::default();
    b_exact_order.known_dims.insert("K".into(), 64);
    let p_live_order = lift_entry(
        N2_LIVE_EXACT_ORDER_SRC,
        "n2_live_exact_order",
        b_exact_order,
        PrecisionContract::Exact,
    );
    let mut b_live_bf16 = StagedBindings::default();
    b_live_bf16.known_dims.insert("M".into(), 17);
    b_live_bf16.known_dims.insert("N".into(), 32);
    b_live_bf16.known_dims.insert("K".into(), 64);
    let p_live_bf16 = lift_entry(
        N2_LIVE_BF16_GEMM_SRC,
        "n2_live_bf16_gemm",
        b_live_bf16,
        PrecisionContract::default_fidelity_margin(),
    );
    for (dev_name, spec) in [
        ("cuda_sm120", cuda_sm120_spec()),
        ("metal_apple10", metal_apple10_nax_spec()),
        ("vulkan_rdna3", vulkan_rdna3_spec(full_float_controls())),
        ("cpu_avx2", cpu_avx2_spec()),
    ] {
        let ex_opts = ScheduleProgramOptions::for_device(&spec)
            .with_precision(PrecisionContract::Exact);
        let lo_opts = ScheduleProgramOptions::for_device(&spec)
            .with_precision(PrecisionContract::default_fidelity_margin());
        inspect_program(&p_live_arith, &spec, &ex_opts)
            .unwrap_or_else(|e| panic!("{dev_name} n2_live_exact_arith failed: {e:?}"));
        inspect_program(&p_live_order, &spec, &ex_opts)
            .unwrap_or_else(|e| panic!("{dev_name} n2_live_exact_order failed: {e:?}"));
        inspect_program(&p_live_bf16, &spec, &lo_opts)
            .unwrap_or_else(|e| panic!("{dev_name} n2_live_bf16_gemm failed: {e:?}"));
    }
}

// ============================================================================
// 4. Live Hardware Witness (`#[ignore = "opens real device; run via mrig"]`)
// ============================================================================

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

fn bf16_bits_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn selector_matches_backend(selector: ExecutorSelector, backend: BackendName) -> bool {
    matches!(
        (selector, backend),
        (ExecutorSelector::Cuda { .. }, BackendName::Cuda)
            | (ExecutorSelector::Metal { .. }, BackendName::Metal)
            | (ExecutorSelector::Vulkan { .. }, BackendName::Vulkan)
            | (ExecutorSelector::HostCpu, BackendName::Cpu)
    )
}

fn open_live_n2_device() -> (BackendName, Arc<seismic_runtime::api::device::DeviceInner>) {
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let devices = Devices::discover(&[]).expect("Devices::discover failed");
    let topology = devices.topology();

    // When `requested_test_backend()` is set, strictly require THAT backend (never fall back).
    // When unset, deterministically select the single host-primary executor from topology
    // (never silently falling back across failed device opens).
    let (intended_backend, intended_executor_id, intended_selector, intended_name, intended_driver) =
        if let Some(requested) = registry::requested_test_backend() {
            let exec = topology
                .executors()
                .iter()
                .find(|e| e.backend() == requested)
                .unwrap_or_else(|| {
                    panic!(
                        "requested backend {requested:?} is unavailable on this host; \
                         discovered executors={:?}",
                        topology
                            .executors()
                            .iter()
                            .map(|e| (e.backend(), e.selector(), e.name()))
                            .collect::<Vec<_>>()
                    )
                });
            (
                requested,
                exec.id(),
                exec.selector(),
                exec.name().to_owned(),
                exec.driver().to_owned(),
            )
        } else {
            let exec = [
                BackendName::Cuda,
                BackendName::Metal,
                BackendName::Vulkan,
                BackendName::Cpu,
            ]
            .into_iter()
            .find_map(|b| topology.executors().iter().find(|e| e.backend() == b))
            .expect("no Seismic executor discovered on this host");
            (
                exec.backend(),
                exec.id(),
                exec.selector(),
                exec.name().to_owned(),
                exec.driver().to_owned(),
            )
        };

    assert!(
        selector_matches_backend(intended_selector, intended_backend),
        "intended selector {intended_selector:?} disagrees with backend {intended_backend:?}"
    );

    let dev = devices
        .open_with(
            intended_executor_id,
            DeviceOptions {
                artifacts: Some(Arc::clone(&store)),
                graph_cost: None,
            },
        )
        .unwrap_or_else(|err| {
            panic!(
                "failed to open strictly selected backend={intended_backend:?} \
                 selector={intended_selector:?} name={intended_name:?} driver={intended_driver:?}: {err}"
            )
        });

    assert_eq!(
        dev.info().backend(),
        intended_backend,
        "opened backend mismatch: actual={:?} intended={intended_backend:?}",
        dev.info().backend()
    );
    assert_eq!(
        dev.info().selector(),
        intended_selector,
        "opened selector mismatch: actual={:?} intended={intended_selector:?}",
        dev.info().selector()
    );
    assert!(
        selector_matches_backend(dev.info().selector(), intended_backend),
        "opened selector {:?} does not match intended backend {intended_backend:?}",
        dev.info().selector()
    );
    assert!(
        dev.device_id() > 0,
        "opened device must report a nonzero monotonic device_id"
    );

    eprintln!(
        "[N2 live oracle] device_id={} backend={:?} selector={:?} name={:?} driver={:?} physical_id={:?} requested={:?}",
        dev.device_id(),
        dev.info().backend(),
        dev.info().selector(),
        dev.info().name(),
        dev.info().driver(),
        dev.device_spec().device_id(),
        registry::requested_test_backend(),
    );

    (intended_backend, dev)
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn n2_live_backend_loaded_numerical_oracle() {
    let (backend, device) = open_live_n2_device();
    let device_spec = device.device_spec().as_ref().clone();
    let charges = Charges::tally(&device);
    let f32_repr = registry::representation("f32").expect("f32");
    let bf16_repr = registry::representation("bf16").expect("bf16");
    eprintln!("[N2 live oracle] opened backend={backend:?}");

    // 1. Live `PrecisionContract::Exact` adversarial rounding, FMA non-contraction,
    //    cancellation, subnormal, signed-zero, and NaN-propagating max kernel.
    let exact_src = N2_LIVE_EXACT_ARITH_SRC;
    let a_adv: Vec<f32> = vec![
        1.0f32 + 2.0f32.powi(-13), // FMA contraction probe: (a*b)+(-1) == +0.0 unfused
        1.0e7f32,                  // catastrophic cancellation
        f32::from_bits(1),         // smallest positive F32 subnormal
        f32::MIN_POSITIVE * 0.5,   // half min normal -> subnormal
        -0.0f32,                   // negative zero preservation
        1.0f32 + 2.0f32.powi(-23), // RNE tie-to-even boundary
        f32::from_bits(0x7FC0_0000), // canonical qNaN
        1.0e38f32,                 // large-scale edge without overflow
    ];
    let b_adv: Vec<f32> = vec![
        1.0f32 - 2.0f32.powi(-13),
        1.0f32,
        1.0f32,
        1.0f32,
        1.0f32,
        1.0f32,
        1.0f32,
        1.0f32,
    ];
    let c_adv: Vec<f32> = vec![
        -1.0f32,
        -1.0e7f32,
        0.0f32,
        0.0f32,
        -0.0f32,
        2.0f32.powi(-24),
        0.0f32,
        -1.0e38f32,
    ];
    let n_adv = a_adv.len();

    let mut exact_bindings = StagedBindings::default();
    exact_bindings.known_dims.insert("N".into(), n_adv as u32);
    let exact_opts = ScheduleProgramOptions::for_device(&device_spec)
        .with_precision(PrecisionContract::Exact);
    let exact_formed = form_for_device_with_options(
        &device,
        exact_src,
        "n2_live_exact_arith",
        &exact_bindings,
        PrecisionContract::Exact,
        &device_spec,
        &exact_opts,
    )
    .unwrap_or_else(|e| panic!("[{backend:?}] form n2_live_exact_arith failed: {e:?}"));

    let upload_f32 = |vals: &[f32]| {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[vals.len() as u64], &bytes)
                .expect("upload f32"),
        )
    };
    let a_t = upload_f32(&a_adv);
    let b_t = upload_f32(&b_adv);
    let c_t = upload_f32(&c_adv);
    let out_arith_t =
        Arc::new(TensorInner::zeros(&charges, f32_repr, &[n_adv as u64]).expect("alloc out_arith"));
    let out_max_t =
        Arc::new(TensorInner::zeros(&charges, f32_repr, &[n_adv as u64]).expect("alloc out_max"));

    enqueue_formed(
        &device,
        &exact_formed,
        &DispatchArgs {
            params: vec![
                ("N", BoundArg::Dim(n_adv as u64)),
                (
                    "a",
                    BoundArg::Tensor {
                        tensor: &a_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "b",
                    BoundArg::Tensor {
                        tensor: &b_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "c",
                    BoundArg::Tensor {
                        tensor: &c_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "out_arith",
                    BoundArg::Tensor {
                        tensor: &out_arith_t,
                        cert: None,
                        mutable: true,
                    },
                ),
                (
                    "out_max",
                    BoundArg::Tensor {
                        tensor: &out_max_t,
                        cert: None,
                        mutable: true,
                    },
                ),
            ],
            outputs: Vec::new(),
        },
    )
    .expect("enqueue n2_live_exact_arith")
    .wait()
    .expect("wait n2_live_exact_arith");

    let got_arith: Vec<f32> = out_arith_t
        .read_to_host()
        .expect("read out_arith")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let got_max: Vec<f32> = out_max_t
        .read_to_host()
        .expect("read out_max")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    for i in 0..n_adv {
        // Unfused IEEE-754 F32 arithmetic reference.
        let exp_arith = (a_adv[i] * b_adv[i]) + c_adv[i];
        if exp_arith.is_nan() {
            assert!(
                got_arith[i].is_nan(),
                "[{backend:?}] lane {i}: Exact arithmetic must preserve NaN, got {}",
                got_arith[i]
            );
        } else {
            assert_eq!(
                got_arith[i].to_bits(),
                exp_arith.to_bits(),
                "[{backend:?}] lane {i}: Exact arithmetic bit mismatch: got={} ({:#010x}) expected={} ({:#010x})",
                got_arith[i],
                got_arith[i].to_bits(),
                exp_arith,
                exp_arith.to_bits()
            );
        }

        // Exact max propagates NaN (matches IEEE-754 max / Seismic Exact).
        if a_adv[i].is_nan() || b_adv[i].is_nan() {
            assert!(
                got_max[i].is_nan(),
                "[{backend:?}] lane {i}: Exact max must propagate NaN, got {}",
                got_max[i]
            );
        } else {
            let exp_max = if a_adv[i] >= b_adv[i] {
                a_adv[i]
            } else {
                b_adv[i]
            };
            assert_eq!(
                got_max[i].to_bits(),
                exp_max.to_bits(),
                "[{backend:?}] lane {i}: Exact max bit mismatch: got={} expected={}",
                got_max[i],
                exp_max
            );
        }
    }

    // 2. Live sequential order-dependent reduction under `PrecisionContract::Exact`
    //    checking exact bit-parity against sequential f32 evaluation order.
    let seq_src = N2_LIVE_EXACT_ORDER_SRC;
    // Order-sensitive vector: [1e8, 1.0, 1.0, ..., -1e8]
    // Left-to-right IEEE-754 F32 absorbs 1.0 into 1e8 -> final result 0.0,
    // whereas reassociated (1e8 + -1e8) + sum(1.0) would give 62.0!
    let mut seq_x = vec![1.0f32; 64];
    seq_x[0] = 1.0e8;
    seq_x[63] = -1.0e8;
    let seq_expected_exact = seq_x.iter().copied().fold(0.0f32, |acc, v| acc + v);
    assert_eq!(seq_expected_exact, 0.0f32);

    let mut seq_bindings = StagedBindings::default();
    seq_bindings.known_dims.insert("K".into(), 64);
    let seq_formed = form_for_device_with_options(
        &device,
        seq_src,
        "n2_live_exact_order",
        &seq_bindings,
        PrecisionContract::Exact,
        &device_spec,
        &exact_opts,
    )
    .expect("form n2_live_exact_order");
    let seq_in_t = upload_f32(&seq_x);
    let seq_out_t = Arc::new(TensorInner::zeros(&charges, f32_repr, &[1]).expect("alloc seq out"));
    enqueue_formed(
        &device,
        &seq_formed,
        &DispatchArgs {
            params: vec![
                ("K", BoundArg::Dim(64)),
                (
                    "x",
                    BoundArg::Tensor {
                        tensor: &seq_in_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "out",
                    BoundArg::Tensor {
                        tensor: &seq_out_t,
                        cert: None,
                        mutable: true,
                    },
                ),
            ],
            outputs: Vec::new(),
        },
    )
    .expect("enqueue n2_live_exact_order")
    .wait()
    .expect("wait n2_live_exact_order");
    let seq_got = f32::from_le_bytes(
        seq_out_t
            .read_to_host()
            .expect("read seq_out")
            .try_into()
            .unwrap(),
    );
    assert_eq!(
        seq_got.to_bits(),
        seq_expected_exact.to_bits(),
        "[{backend:?}] Exact reduction reassociated! got={seq_got} expected={seq_expected_exact}"
    );

    // 3. Live lossy (`default_fidelity_margin()`) BF16 contraction with adversarial
    //    cancellation & scale-edge entries validated against f64 reference via
    //    `PrecisionContract::default_fidelity_margin().satisfies_error(...)`.
    let bf16_gemm_src = N2_LIVE_BF16_GEMM_SRC;
    let (m_dim, n_dim, k_dim) = (17usize, 32usize, 64usize);
    let a_bf16: Vec<u16> = (0..m_dim * k_dim)
        .map(|i| {
            let v = match i % 7 {
                0 => 1.0f32 + 2.0f32.powi(-8) + 2.0f32.powi(-12), // double-rounding witness
                1 => -1.0f32 - 2.0f32.powi(-8),
                2 => 2.0f32.powi(-14), // small positive edge
                _ => (((i * 11 + 3) % 19) as f32 - 9.0) * 0.125,
            };
            f32_to_bf16_bits(v)
        })
        .collect();
    let b_bf16: Vec<u16> = (0..n_dim * k_dim)
        .map(|i| f32_to_bf16_bits((((i * 17 + 5) % 23) as f32 - 11.0) * 0.125))
        .collect();

    let mut ref_c_f32 = vec![0.0f32; m_dim * n_dim];
    for m in 0..m_dim {
        for n in 0..n_dim {
            let mut acc = 0.0f64;
            for k in 0..k_dim {
                acc += bf16_bits_to_f64(a_bf16[m * k_dim + k])
                    * bf16_bits_to_f64(b_bf16[n * k_dim + k]);
            }
            ref_c_f32[m * n_dim + n] = acc as f32;
        }
    }

    let lossy = PrecisionContract::default_fidelity_margin();
    let mut gemm_bindings = StagedBindings::default();
    gemm_bindings.known_dims.insert("M".into(), m_dim as u32);
    gemm_bindings.known_dims.insert("N".into(), n_dim as u32);
    gemm_bindings.known_dims.insert("K".into(), k_dim as u32);
    let lossy_opts =
        ScheduleProgramOptions::for_device(&device_spec).with_precision(lossy.clone());
    let gemm_formed = form_for_device_with_options(
        &device,
        bf16_gemm_src,
        "n2_live_bf16_gemm",
        &gemm_bindings,
        lossy.clone(),
        &device_spec,
        &lossy_opts,
    )
    .unwrap_or_else(|e| panic!("[{backend:?}] form n2_live_bf16_gemm failed: {e:?}"));

    let a_t = Arc::new(
        TensorInner::from_host(
            &charges,
            bf16_repr,
            &[m_dim as u64, k_dim as u64],
            &a_bf16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .expect("upload bf16 A"),
    );
    let b_t = Arc::new(
        TensorInner::from_host(
            &charges,
            bf16_repr,
            &[n_dim as u64, k_dim as u64],
            &b_bf16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .expect("upload bf16 B"),
    );
    let c_t = Arc::new(
        TensorInner::zeros(&charges, f32_repr, &[m_dim as u64, n_dim as u64]).expect("alloc C"),
    );
    enqueue_formed(
        &device,
        &gemm_formed,
        &DispatchArgs {
            params: vec![
                ("M", BoundArg::Dim(m_dim as u64)),
                ("N", BoundArg::Dim(n_dim as u64)),
                ("K", BoundArg::Dim(k_dim as u64)),
                (
                    "a",
                    BoundArg::Tensor {
                        tensor: &a_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "b",
                    BoundArg::Tensor {
                        tensor: &b_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "c",
                    BoundArg::Tensor {
                        tensor: &c_t,
                        cert: None,
                        mutable: true,
                    },
                ),
            ],
            outputs: Vec::new(),
        },
    )
    .expect("enqueue n2_live_bf16_gemm")
    .wait()
    .expect("wait n2_live_bf16_gemm");

    let got_c: Vec<f32> = c_t
        .read_to_host()
        .expect("read bf16 gemm C")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let obs = ObservableTarget::result(0);
    let prov = DeclaredProvenance::default();
    let summary = MeasuredErrorSummary::observe_use_f32(&obs, DType::F32, &ref_c_f32, &got_c)
        .expect("observe bf16 gemm error");
    assert!(
        lossy.satisfies_error(&obs, &prov, &summary),
        "[{backend:?}] live BF16 GEMM failed default_fidelity_margin: {summary:?}"
    );
}
