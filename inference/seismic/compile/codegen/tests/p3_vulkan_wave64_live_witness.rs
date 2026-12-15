//! Claim P3 Closure Suite: Vulkan RDNA3 Wave64 / subgroup-width correctness,
//! SPIR-V lowering + validation, provider legality (`!shader_float16` SIMT FA2
//! and CoopMat paths), shared-memory partial counts (`block_threads / 64` vs
//! `/ 32`), invalid subgroup-geometry rejection, and live Vulkan hardware witness.
//!
//! Host-runnable tests make ZERO `Devices::discover` calls and exercise real
//! production `seismic-lang`, `seismic-loop-ir`, `seismic-operand`,
//! `seismic-schedule`, `seismic-codegen`, and `seismic-runtime` compilation,
//! lowering, and verification APIs.
//!
//! Live hardware execution is gated behind
//! `#[ignore = "opens real device; run via mrig"]`.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Arc;

use seismic_codegen::spirv::{SpirvCapFlags, SpirvEmitter, SpirvModule, SpirvTarget, SPIRV_MAGIC};
use seismic_codegen::{DirectLaunchAbi, KernelMeta, PdlPolicy, SimtBuilder};
use seismic_lang::device::{SubgroupContract, SubgroupStageMode, VulkanSubgroupCapabilities};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings,
};
use seismic_lang::registry::{self, BackendName};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::compute::ViewDecl;
use seismic_loop_ir::{TensorId, TensorRole};
use seismic_operand::{
    BindRequirement, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    FloatControlCapabilities, FloatControlsIndependence, FloatWidthControlCapabilities,
    HardExecutionLimits, HostNode, MatrixAddressMapping, MatrixAtomScope, MatrixAtomSpec,
    MatrixElem, MatrixLayoutTransparency, MatrixOperandLoaderConstraint, MatrixScaleSupport,
    MemoryBackingKind, MemoryLevelRole, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
    ReportedResidency, ResidencyLimits, StorageCapabilities, SubgroupOps,
};
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::devices::Devices;
use seismic_runtime::execution::compile::{inspect_program, inspect_selected_region};
use seismic_runtime::execution::{
    enqueue_formed, form_for_device_with_options, BoundArg, DispatchArgs,
};
use seismic_runtime::memory::Charges;
use seismic_schedule::planning::partition::visit_plan_graph_recipes;
use seismic_schedule::planning::providers::reduce_attention::{
    propose_fa2_prefill_frontier_for_device_spec, Fa2PrefillProblem, PrefillHistory,
};
use seismic_schedule::planning::providers::{
    Extent, ProviderPlanContext, ReduceAttentionPayload, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    compose_region_for_device_spec, EntryPortBinding, RegionDispatchRegime, RegionEntryInput,
    RegionPortTarget, ValEquiv,
};
use seismic_schedule::planning::build_plan_graph_from_composed_for_device_spec;
use seismic_schedule::{
    FlashAttentionProduct, ScheduleProgramOptions, StepNode, TensorBindRequirement,
};
use seismic_topology::ExecutorSelector;

const ATTENTION_SOURCE: &str =
    include_str!("../../../../engine/kernels/computations/attention.seismic");

const P3_LIVE_REDUCE_SRC: &str = r#"
fn p3_live_reduce<dim R, dim K>(
    x: &[R, K] f32,
    out_sum: &mut [R] f32,
    out_max: &mut [R] f32,
) {
    par for r in 0..R {
        let s: f32 = reduce(Sum) for k in 0..K { x[r, k] };
        let m: f32 = reduce(Max) for k in 0..K { x[r, k] };
        out_sum[r] = s;
        out_max[r] = m;
    }
}
"#;

const P3_LIVE_GEMM_SRC: &str = r#"
fn p3_live_gemm<dim M, dim N, dim K>(
    a: &[M, K] f16,
    b: &[N, K] f16,
    c: &mut [M, N] f32,
) {
    par for m in 0..M {
        par for n in 0..N {
            c[m, n] = contract for k in 0..K { (a[m, k], b[n, k]) };
        }
    }
}
"#;

const P3_LIVE_CAUSAL_ATTN_SRC: &str = r#"
fn p3_live_causal_attn<dim M, dim S, dim H, dim D>(
    q: &[M, H, D] f32,
    k: &[S, H, D] f32,
    v: &[S, H, D] f32,
    out: &mut [M, H, D] f32,
) {
    par for m in 0..M {
        par for h in 0..H {
            let max_s: f32 = reduce(Max) for s in 0..S {
                if s <= m {
                    let dot: f32 = contract for d in 0..D { (q[m, h, d], k[s, h, d]) };
                    dot * 0.125f32
                } else {
                    -1.0e30f32
                }
            };
            let denom: f32 = reduce(Sum) for s in 0..S {
                if s <= m {
                    let dot: f32 = contract for d in 0..D { (q[m, h, d], k[s, h, d]) };
                    exp(dot * 0.125f32 - max_s)
                } else {
                    0.0f32
                }
            };
            par for d in 0..D {
                let numer: f32 = reduce(Sum) for s in 0..S {
                    if s <= m {
                        let dot: f32 = contract for j in 0..D { (q[m, h, j], k[s, h, j]) };
                        exp(dot * 0.125f32 - max_s) * v[s, h, d]
                    } else {
                        0.0f32
                    }
                };
                out[m, h, d] = numer / denom;
            }
        }
    }
}
"#;

// ============================================================================
// SPIR-V binary decoder + validator + structural uniformity audit helpers
// ============================================================================

#[derive(Debug, Clone)]
struct DecodedInst {
    opcode: u16,
    operands: Vec<u32>,
}

const OP_CAPABILITY: u16 = 17;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CONSTANT: u16 = 43;
const OP_STORE: u16 = 62;
const OP_DECORATE: u16 = 71;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
const OP_TYPE_COOP_MAT_KHR: u16 = 4456;
const OP_COOP_MAT_MUL_ADD_KHR: u16 = 4459;

const CAP_FLOAT16: u32 = 9;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_MAXIMALLY_RECONVERGES_KHR: u32 = 6023;

fn decode_spirv(words: &[u32]) -> Vec<DecodedInst> {
    assert!(
        words.len() >= 5,
        "SPIR-V stream shorter than 5-word header: {} words",
        words.len()
    );
    assert_eq!(words[0], SPIRV_MAGIC, "invalid SPIR-V magic");
    assert!(words[3] > 1, "invalid SPIR-V ID bound");
    assert_eq!(words[4], 0, "invalid SPIR-V schema");

    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let w = words[i];
        let count = (w >> 16) as usize;
        let opcode = (w & 0xFFFF) as u16;
        assert!(
            count >= 1 && i + count <= words.len(),
            "malformed SPIR-V instruction at word {i}: word_count={count}, len={}",
            words.len()
        );
        out.push(DecodedInst {
            opcode,
            operands: words[i + 1..i + count].to_vec(),
        });
        i += count;
    }
    assert_eq!(i, words.len());
    out
}

fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn validate_spirv_words(words: &[u32], label: &str) {
    let _ = decode_spirv(words);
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
                .write_all(&spirv_words_to_bytes(words))
                .expect("write SPIR-V bytes to spirv-val");
            let out = child.wait_with_output().expect("wait spirv-val");
            assert!(
                out.status.success(),
                "spirv-val --target-env vulkan1.3 failed for {label}:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            // Host without spirv-val installed still runs structural SPIR-V decode + uniformity checks.
        }
        Err(err) => panic!("failed spawning spirv-val for {label}: {err}"),
    }
}

/// Structural SPIR-V audit proving EVERY Workgroup `OpControlBarrier` (`Execution = 2`)
/// sits in strictly uniform control flow (never dominated by any `LocalInvocationId` /
/// `SubgroupId` / `SubgroupLocalInvocationId`-tainted branch) and ZERO
/// `OpCompositeExtract` instructions touch CooperativeMatrixKHR values.
fn assert_uniform_barriers_and_no_coop_extract(words: &[u32], label: &str) {
    let insts = decode_spirv(words);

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
                    61 | 81 | 113 | 114 | 124 | 168 | 200 => {
                        id_types.insert(res, ty);
                        if tainted.contains(&inst.operands[2]) {
                            tainted.insert(res);
                        }
                    }
                    65 | 128 | 130 | 132 | 134 | 135 | 137 | 166 | 167 | 169 | 170 | 171
                    | 172 | 174 | 176 | 178 | 194 | 195 | 196 | 197 | 198 | 199 => {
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

    let mut active_regions: Vec<(u32, u32, bool)> = Vec::new();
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
                    assert!(
                        !active_regions.iter().any(|&(_, _, t)| t),
                        "{label}: Workgroup OpControlBarrier inside LocalInvocationId-divergent branch! active_regions={active_regions:?}"
                    );
                }
            }
            _ => {}
        }
    }
}

fn collect_shuffle_xor_offsets(words: &[u32]) -> Vec<u32> {
    let insts = decode_spirv(words);
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    for inst in &insts {
        if inst.opcode == OP_CONSTANT && inst.operands.len() >= 3 {
            const_u32.insert(inst.operands[1], inst.operands[2]);
        }
    }
    let mut offsets = Vec::new();
    for inst in &insts {
        // OpGroupNonUniformShuffleXor: [result_type, result_id, execution, value, mask]
        if inst.opcode == OP_GROUP_NON_UNIFORM_SHUFFLE_XOR && inst.operands.len() >= 5 {
            if let Some(&mask) = const_u32.get(&inst.operands[4]) {
                offsets.push(mask);
            }
        }
    }
    offsets
}

fn spirv_local_size(words: &[u32]) -> Option<[u32; 3]> {
    decode_spirv(words).into_iter().find_map(|inst| {
        if inst.opcode == OP_EXECUTION_MODE
            && inst.operands.len() >= 5
            && inst.operands[1] == EXEC_MODE_LOCAL_SIZE
        {
            Some([inst.operands[2], inst.operands[3], inst.operands[4]])
        } else {
            None
        }
    })
}

fn spirv_has_execution_mode(words: &[u32], mode: u32) -> bool {
    decode_spirv(words).iter().any(|inst| {
        inst.opcode == OP_EXECUTION_MODE && inst.operands.len() >= 2 && inst.operands[1] == mode
    })
}

fn spirv_has_capability(words: &[u32], cap: u32) -> bool {
    decode_spirv(words)
        .iter()
        .any(|inst| inst.opcode == OP_CAPABILITY && inst.operands.first() == Some(&cap))
}

fn spirv_coop_mat_mul_add_count(words: &[u32]) -> usize {
    decode_spirv(words)
        .iter()
        .filter(|inst| inst.opcode == OP_COOP_MAT_MUL_ADD_KHR)
        .count()
}

// ============================================================================
// Synthetic Vulkan RDNA3 DeviceSpec builders (zero `Devices::discover`)
// ============================================================================

fn full_exact_float_controls() -> FloatControlCapabilities {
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

fn make_rdna3_coop_atom(required_subgroup_size: Option<u32>) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size,
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: Some(MatrixOperandLoaderConstraint {
            min_align_bytes: 16,
            pitch_multiple_bytes: 16,
            allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                transpose_supported: false,
            }],
        }),
        loader_b: None,
    }
}

fn make_rdna3_device_spec(
    tag: u8,
    subgroup: SubgroupContract,
    matrix_atoms: Vec<MatrixAtomSpec>,
    shader_float16: bool,
    spirv_minor: u16,
    max_subgroups_per_cta: Option<u32>,
) -> DeviceSpec {
    let capacity = 64 * 1024;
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
                shader_float16,
                shader_int64: true,
                buffer_int64_atomics: true,
                workgroup_int64_atomics: true,
                shader_fma_float16: shader_float16,
                shader_fma_float32: true,
                shader_fma_float64: false,
            },
            float_controls: full_exact_float_controls(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: ResidencyLimits::Reported(ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 32,
                max_regs_per_thread: 256,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: capacity,
            max_static_smem_bytes_per_cta: capacity,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 256,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: if spirv_minor >= 6 { 3 } else { 2 },
            spirv_major: 1,
            spirv_minor,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(u64::from(capacity)),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..54).collect(),
        },
    )
    .expect("valid synthetic RDNA3 DeviceSpec")
}

fn lift_source_entry(
    source: &str,
    entry: &str,
    bindings: StagedBindings,
    precision: PrecisionContract,
) -> seismic_loop_ir::compute::Computation {
    let ast = parse_module(source).expect("parse module");
    let checked = check_module(source, &ast).expect("check module");
    let mono = monomorphize_entry(&checked, entry, bindings, precision).expect("monomorphize");
    let lifted = lift_monomorphized_entry(&mono).expect("lift");
    verify_computation(&lifted.program).expect("verify computation");
    lifted.program
}

fn make_kernel_meta(
    block_threads: u32,
    required_subgroup_size: Option<u32>,
    max_smem_bytes: u32,
) -> KernelMeta {
    KernelMeta {
        block_threads,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 0,
        required_subgroup_size,
        max_smem_bytes,
        pdl_policy: PdlPolicy::disabled(),
    }
}

// ============================================================================
// 1. Host test: SubgroupContract, VUID 02756, SpirvTarget & invalid geometry rejection
// ============================================================================

#[test]
fn p3_vulkan_subgroup_contract_and_spirv_target_legality() {
    // RDNA3 VulkanSubgroupCapabilities: default=32, range=[32, 64], size control enabled.
    let rdna3_caps = VulkanSubgroupCapabilities {
        default_subgroup_size: 32,
        min_subgroup_size: 32,
        max_subgroup_size: 64,
        max_compute_workgroup_subgroups: 2,
        subgroup_size_control: true,
        required_subgroup_size_in_compute: true,
        compute_full_subgroups: true,
        basic: true,
        vote: true,
        ballot: true,
        shuffle: true,
        arithmetic: true,
        quad: true,
        uniform_control_flow: true,
        maximal_reconvergence: true,
    };
    let contract = rdna3_caps.contract();
    assert!(contract.can_pin_size_at_pipeline_creation());
    assert!(contract.can_pin_width(32));
    assert!(contract.can_pin_width(64));
    assert!(!contract.can_pin_width(16));
    assert!(!contract.can_pin_width(128));
    assert_eq!(contract.effective_unpinned_fixed_width(), None);
    assert_eq!(contract.fixed_widths().collect::<Vec<_>>(), vec![32, 64]);
    assert_eq!(contract.full_widths().collect::<Vec<_>>(), vec![32, 64]);

    // Separating cases from metal-vulkan-provider-closure.md:
    // 1) X = 96 is divisible by 32 (3 full subgroups) but NOT by 64 (partial wave64).
    assert!(contract.can_require_full_subgroups(32, 96));
    assert!(!contract.can_require_full_subgroups(64, 96));
    // 2) X = 32, Y = 2 (64 total threads) still fails full-width-64 X-dimension rule.
    assert!(!contract.can_require_full_subgroups(64, 32));
    assert!(contract.can_require_full_subgroups(64, 64));
    assert!(contract.can_require_full_subgroups(64, 128));
    // 3) VUID 02756 with maxComputeWorkgroupSubgroups = 2 and 128 total threads:
    //    pinning 32 requires 4 subgroups (> 2) -> illegal; pinning 64 requires 2 (<= 2) -> legal.
    assert!(!rdna3_caps.satisfies_max_workgroup_subgroups(32, 128));
    assert!(rdna3_caps.satisfies_max_workgroup_subgroups(64, 128));

    // SpirvTarget::from_device_spec_with_subgroup_size accepts 32 and 64 on RDNA3,
    // rejects unsupported widths (16, 48, 128), and fails closed on VariableDomain.
    let rdna3_spec = make_rdna3_device_spec(0x31, contract.clone(), Vec::new(), true, 6, None);
    assert_eq!(
        SpirvTarget::from_device_spec_with_subgroup_size(&rdna3_spec, Some(32))
            .expect("Wave32 legal on RDNA3")
            .subgroup_size,
        32
    );
    assert_eq!(
        SpirvTarget::from_device_spec_with_subgroup_size(&rdna3_spec, Some(64))
            .expect("Wave64 legal on RDNA3")
            .subgroup_size,
        64
    );
    for invalid in [0, 1, 16, 48, 128] {
        assert!(
            SpirvTarget::from_device_spec_with_subgroup_size(&rdna3_spec, Some(invalid)).is_err(),
            "RDNA3 must reject unsupported subgroup width {invalid}"
        );
    }

    let var_spec = make_rdna3_device_spec(
        0x32,
        SubgroupContract::VariableDomain { min: 32, max: 64 },
        Vec::new(),
        true,
        6,
        None,
    );
    assert!(
        SpirvTarget::from_device_spec_with_subgroup_size(&var_spec, Some(32)).is_err(),
        "VariableDomain without pin permission must reject explicit Wave32 pin"
    );
    assert!(
        SpirvTarget::from_device_spec_with_subgroup_size(&var_spec, Some(64)).is_err(),
        "VariableDomain without pin permission must reject explicit Wave64 pin"
    );
    assert_eq!(
        SpirvTarget::from_device_spec_with_subgroup_size(&var_spec, None)
            .expect("unpinned independent work allowed on VariableDomain")
            .subgroup_size,
        1
    );

    // SpirvEmitter::try_finish fail-closed subgroup geometry checks:
    let abi = DirectLaunchAbi {
        buffer_count: 1,
        word_count: 0,
    };
    let target_w64 =
        SpirvTarget::from_device_spec_with_subgroup_size(&rdna3_spec, Some(64)).unwrap();

    // (a) Valid Wave64 subgroup kernel (block_threads = 128, multiple of 64) -> Pinned { 64, true }.
    let em_ok = SpirvEmitter::new(target_w64, "valid_w64", abi);
    em_ok.set_kernel_meta(make_kernel_meta(128, Some(64), 0));
    let v = em_ok.const_f32(1.0);
    let _ = em_ok.shfl_bfly_f32(v, 32);
    let mod_ok = em_ok.try_finish().expect("valid Wave64 subgroup module");
    assert_eq!(
        mod_ok.subgroup_mode,
        SubgroupStageMode::Pinned {
            size: 64,
            require_full_subgroups: true,
        }
    );
    assert!(mod_ok.reads_subgroups);
    assert_eq!(spirv_local_size(&mod_ok.words), Some([128, 1, 1]));
    validate_spirv_words(&mod_ok.words, "valid_w64");

    // (b) Invalid Wave64 subgroup kernel (block_threads = 96, NOT multiple of 64) -> fail closed!
    let em_bad_x = SpirvEmitter::new(target_w64, "invalid_x96_w64", abi);
    em_bad_x.set_kernel_meta(make_kernel_meta(96, Some(64), 0));
    let v_bad = em_bad_x.const_f32(1.0);
    let _ = em_bad_x.shfl_bfly_f32(v_bad, 32);
    let err_x = em_bad_x
        .try_finish()
        .expect_err("local_x=96 with Wave64 subgroup ops must fail closed");
    assert!(
        err_x.contains("full Vulkan subgroups") && err_x.contains("64") && err_x.contains("96"),
        "unexpected error for local_x=96 Wave64: {err_x}"
    );

    // (c) Pre-1.6 (SPIR-V 1.5) without supports_require_full_subgroups must reject subgroup ops,
    //     while SPIR-V 1.6 without legacy computeFullSubgroups upgrades monotonically to
    //     SPIR-V 1.6 (0x0001_0600) using implicit full subgroups!
    let no_full_15 = make_rdna3_device_spec(
        0x33,
        SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: false,
        },
        Vec::new(),
        true,
        5,
        None,
    );
    let t_no_full_15 =
        SpirvTarget::from_device_spec_with_subgroup_size(&no_full_15, Some(64)).unwrap();
    let em_no_full = SpirvEmitter::new(t_no_full_15, "no_full_spv15_w64", abi);
    em_no_full.set_kernel_meta(make_kernel_meta(128, Some(64), 0));
    let v_nf = em_no_full.const_f32(2.0);
    let _ = em_no_full.shfl_bfly_f32(v_nf, 32);
    assert!(
        em_no_full.try_finish().is_err(),
        "SPIR-V 1.5 without computeFullSubgroups must reject full-subgroup ops"
    );

    let no_full_16 = make_rdna3_device_spec(
        0x35,
        SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: false,
        },
        Vec::new(),
        true,
        6,
        None,
    );
    let t_no_full_16 =
        SpirvTarget::from_device_spec_with_subgroup_size(&no_full_16, Some(64)).unwrap();
    let em_no_full_16 = SpirvEmitter::new(t_no_full_16, "implicit_full_spv16_w64", abi);
    em_no_full_16.set_kernel_meta(make_kernel_meta(128, Some(64), 0));
    let v_nf16 = em_no_full_16.const_f32(2.0);
    let _ = em_no_full_16.shfl_bfly_f32(v_nf16, 32);
    let m_no_full_16 = em_no_full_16
        .try_finish()
        .expect("SPIR-V 1.6 implicit full subgroups must admit aligned X=128 Wave64");
    assert_eq!(
        m_no_full_16.words[1], 0x0001_0600,
        "implicit full subgroups must upgrade SPIR-V header version to 1.6"
    );
    assert_eq!(
        m_no_full_16.subgroup_mode,
        SubgroupStageMode::Pinned {
            size: 64,
            require_full_subgroups: true,
        }
    );
    validate_spirv_words(&m_no_full_16.words, "implicit_full_spv16_w64");

    // (d) Independent kernel (no subgroup reads, no required width) keeps minimal SPIR-V 1.5
    //     header (0x0001_0500) with SubgroupStageMode::DeviceDefault.
    let t_indep_16 = SpirvTarget::from_device_spec_with_subgroup_size(&rdna3_spec, None).unwrap();
    let em_indep_15_mono = SpirvEmitter::new(t_indep_16, "indep_mono_spv15", abi);
    em_indep_15_mono.set_kernel_meta(make_kernel_meta(64, None, 0));
    let m_indep_15_mono = em_indep_15_mono.try_finish().expect("independent mono spv 1.5");
    assert_eq!(m_indep_15_mono.words[1], 0x0001_0500);
    assert_eq!(m_indep_15_mono.subgroup_mode, SubgroupStageMode::DeviceDefault);
    assert!(!m_indep_15_mono.reads_subgroups);
    validate_spirv_words(&m_indep_15_mono.words, "indep_mono_spv15");

    let spec_15 = make_rdna3_device_spec(0x34, contract, Vec::new(), true, 5, None);
    let t_indep_15 = SpirvTarget::from_device_spec_with_subgroup_size(&spec_15, None).unwrap();
    let em_indep_15 = SpirvEmitter::new(t_indep_15, "indep_spv15", abi);
    em_indep_15.set_kernel_meta(make_kernel_meta(64, None, 0));
    let m_indep_15 = em_indep_15.try_finish().expect("independent spv 1.5");
    assert_eq!(m_indep_15.words[1], 0x0001_0500);
    assert_eq!(m_indep_15.subgroup_mode, SubgroupStageMode::DeviceDefault);

    // (e) SubgroupStageMode cache key bijection across all variants.
    let modes = [
        SubgroupStageMode::DeviceDefault,
        SubgroupStageMode::Varying {
            require_full_subgroups: false,
        },
        SubgroupStageMode::Varying {
            require_full_subgroups: true,
        },
        SubgroupStageMode::Pinned {
            size: 32,
            require_full_subgroups: false,
        },
        SubgroupStageMode::Pinned {
            size: 32,
            require_full_subgroups: true,
        },
        SubgroupStageMode::Pinned {
            size: 64,
            require_full_subgroups: false,
        },
        SubgroupStageMode::Pinned {
            size: 64,
            require_full_subgroups: true,
        },
    ];
    let mut keys = HashSet::new();
    for mode in modes {
        let key = mode.cache_key();
        assert!(keys.insert(key), "duplicate cache_key for {mode:?}");
        assert_eq!(SubgroupStageMode::from_cache_key(key), Some(mode));
    }
}

// ============================================================================
// 2. Host test: Wave64 vs Wave32 reduction SMEM partial count (B/64 vs B/32)
//    and exact XOR butterfly widths through real scheduler + SPIR-V lowering
// ============================================================================

#[test]
fn p3_vulkan_wave64_vs_wave32_reduction_smem_partials_and_xor_butterfly() {
    let source = r#"
fn row_reduce_sum_max<dim R, dim K>(
    x: &[R, K] f32,
    out_sum: &mut [R] f32,
    out_max: &mut [R] f32,
) {
    par for r in 0..R {
        let s: f32 = reduce(Sum) for k in 0..K { x[r, k] };
        let m: f32 = reduce(Max) for k in 0..K { x[r, k] };
        out_sum[r] = s;
        out_max[r] = m;
    }
}
"#;
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("R".into(), 16);
    bindings.known_dims.insert("K".into(), 1024);
    let prog = lift_source_entry(
        source,
        "row_reduce_sum_max",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    );

    let wave32_spec = make_rdna3_device_spec(
        0x41,
        SubgroupContract::RequestableSet {
            sizes: vec![32],
            require_full_subgroups: true,
        },
        Vec::new(),
        true,
        6,
        None,
    );
    let wave64_spec = make_rdna3_device_spec(
        0x42,
        SubgroupContract::RequestableSet {
            sizes: vec![64],
            require_full_subgroups: true,
        },
        Vec::new(),
        true,
        6,
        None,
    );

    let opts32 = ScheduleProgramOptions::for_device(&wave32_spec)
        .with_precision(PrecisionContract::default_fidelity_margin());
    let opts64 = ScheduleProgramOptions::for_device(&wave64_spec)
        .with_precision(PrecisionContract::default_fidelity_margin());

    let (art32, _low32, k32, _ctx32) =
        inspect_program(&prog, &wave32_spec, &opts32).expect("Wave32 reduction compiles");
    let (art64, _low64, k64, _ctx64) =
        inspect_program(&prog, &wave64_spec, &opts64).expect("Wave64 reduction compiles");

    assert!(!k32.is_empty());
    assert_eq!(k32.len(), k64.len());

    let mut offsets32 = Vec::new();
    let mut offsets64 = Vec::new();
    for idx in 0..k32.len() {
        let spv32 = k32[idx].spirv_words.as_ref().expect("Wave32 SPIR-V words");
        let spv64 = k64[idx].spirv_words.as_ref().expect("Wave64 SPIR-V words");
        validate_spirv_words(spv32, &format!("row_reduce_wave32_k{idx}"));
        validate_spirv_words(spv64, &format!("row_reduce_wave64_k{idx}"));
        assert_uniform_barriers_and_no_coop_extract(spv32, &format!("row_reduce_wave32_k{idx}"));
        assert_uniform_barriers_and_no_coop_extract(spv64, &format!("row_reduce_wave64_k{idx}"));

        // Exact subgroup specialization preserved into LoweredKernelSource.subgroup_mode.
        assert_eq!(
            k32[idx].subgroup_mode,
            SubgroupStageMode::Pinned {
                size: 32,
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            k64[idx].subgroup_mode,
            SubgroupStageMode::Pinned {
                size: 64,
                require_full_subgroups: true,
            }
        );
        assert_ne!(
            k32[idx].source_digest, k64[idx].source_digest,
            "Wave32 and Wave64 compiled artifacts must carry distinct digests"
        );

        let block32 = spirv_local_size(spv32).expect("Wave32 LocalSize")[0];
        let block64 = spirv_local_size(spv64).expect("Wave64 LocalSize")[0];
        assert!(block32 > 0 && block32 % 32 == 0);
        assert!(block64 > 0 && block64 % 64 == 0);
        offsets32.extend(collect_shuffle_xor_offsets(spv32));
        offsets64.extend(collect_shuffle_xor_offsets(spv64));
    }

    // Check exact XOR butterfly shuffle offsets in SPIR-V:
    // Wave64 MUST perform offset-32 shuffle (32,16,8,4,2,1); Wave32 MUST NOT emit offset 32.
    assert!(
        !offsets32.is_empty() && !offsets32.contains(&32) && offsets32.contains(&16),
        "Wave32 reduction butterfly must top out at offset 16 (no 32), got {offsets32:?}"
    );
    assert!(
        offsets64.contains(&32) && offsets64.contains(&16) && offsets64.contains(&1),
        "Wave64 reduction butterfly must include offset 32 down to 1, got {offsets64:?}"
    );

    // Extract scheduled kernel budgets to inspect required_subgroup_size.
    for (label, art, expected_sg) in [("Wave32", &art32, 32u32), ("Wave64", &art64, 64u32)] {
        let mut saw = 0usize;
        for node in art.step_graph().nodes() {
            if let StepNode::Kernel(k) = node {
                assert_eq!(
                    k.budget().required_subgroup_size,
                    Some(expected_sg),
                    "{label} scheduled reduction kernel must pin required_subgroup_size={expected_sg}"
                );
                saw += 1;
            }
        }
        assert!(saw > 0);
    }

    // Direct identical-block_threads (B = 256) partial-count check via real SpirvEmitter:
    // Wave32 allocates 256 / 32 = 8 partials (32 bytes); Wave64 allocates 256 / 64 = 4 partials (16 bytes).
    let emit_cta_reduce_partials = |spec: &DeviceSpec, sg: u32, block_threads: u32| -> SpirvModule {
        let target = SpirvTarget::from_device_spec_with_subgroup_size(spec, Some(sg)).unwrap();
        let em = SpirvEmitter::new(
            target,
            format!("cta_reduce_b{block_threads}_sg{sg}"),
            DirectLaunchAbi {
                buffer_count: 1,
                word_count: 0,
            },
        );
        em.set_kernel_meta(make_kernel_meta(block_threads, Some(sg), 1024));
        let num_subgroups = block_threads / sg;
        let smem_base = em.shared_alloc("cta_partials", 4, num_subgroups * 4);
        let tid = em.tid_x();
        let sg_id = em.shr_u32(tid, em.const_u32(sg.trailing_zeros()));
        let mut acc = em.const_f32(1.0);
        let mut off = sg / 2;
        while off > 0 {
            let other = em.shfl_bfly_f32(acc, off);
            acc = em.add_f32(acc, other);
            off /= 2;
        }
        let byte_off = em.shl_u32(sg_id, em.const_u32(2));
        let addr = em.add_u32(smem_base, byte_off);
        em.st_shared_f32(addr, acc);
        em.barrier();
        em.try_finish().expect("valid CTA partial reduction SPIR-V")
    };

    let m32_256 = emit_cta_reduce_partials(&wave32_spec, 32, 256);
    let m64_256 = emit_cta_reduce_partials(&wave64_spec, 64, 256);
    assert_eq!(
        m32_256.smem_bytes,
        (256 / 32) * 4,
        "256-thread Wave32 needs 8*4 = 32B partial storage"
    );
    assert_eq!(
        m64_256.smem_bytes,
        (256 / 64) * 4,
        "256-thread Wave64 needs 4*4 = 16B partial storage"
    );
    assert_eq!(m32_256.smem_bytes, m64_256.smem_bytes * 2);
    assert_eq!(
        collect_shuffle_xor_offsets(&m32_256.words),
        vec![16, 8, 4, 2, 1]
    );
    assert_eq!(
        collect_shuffle_xor_offsets(&m64_256.words),
        vec![32, 16, 8, 4, 2, 1]
    );
    validate_spirv_words(&m32_256.words, "cta_reduce_b256_sg32");
    validate_spirv_words(&m64_256.words, "cta_reduce_b256_sg64");
}

// ============================================================================
// 3. Host test: Vulkan FA2 provider legality (`!shader_float16` SIMT + CoopMat)
//    & full attention.seismic SPIR-V Wave64/Wave32 specialization
// ============================================================================

#[test]
fn p3_vulkan_fa2_provider_legality_simt_no_fp16_and_coopmat_wave64_wave32() {
    // Part 1: Direct schedule provider legality matrix via `propose_fa2_prefill_frontier_for_device_spec`.
    let fa2_problem = Fa2PrefillProblem {
        origin: "p3_fa2_legality".to_string(),
        k_tensor: TensorId(10),
        v_tensor: TensorId(11),
        batch_m: Extent::exact_value(128).probe(None),
        history: PrefillHistory::Causal {
            last_row: Extent::exact_value(512).probe(None),
        },
        num_kv_heads: Extent::exact_value(8).probe(None),
        group_heads: Extent::exact_value(4).probe(None),
        head_dim_k: Extent::exact_value(64).probe(None),
        head_dim_v: Extent::exact_value(64).probe(None),
        operand_bytes: 2,
    };
    let val_equiv = ValEquiv::default();

    // Full RDNA3 profile supporting BOTH Wave32 and Wave64 CoopMat + SIMT.
    let full_spec = make_rdna3_device_spec(
        0x51,
        SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: true,
        },
        vec![make_rdna3_coop_atom(Some(32)), make_rdna3_coop_atom(Some(64))],
        true,
        6,
        None,
    );
    let full_ctx = ProviderPlanContext {
        device: &full_spec,
        val_equiv: &val_equiv,
        is_prefill: true,
        exact_precision: false,
    };
    let frontier = propose_fa2_prefill_frontier_for_device_spec(&fa2_problem, &full_spec, &full_ctx)
        .expect("full RDNA3 FA2 frontier must succeed");

    let mut seen_coop_widths = HashSet::new();
    let mut seen_simt_widths = HashSet::new();
    for entry in frontier.entries() {
        let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) =
            &entry.alternative.payload
        else {
            panic!("expected Fa2Prefill payload");
        };
        if cfg.uses_coopmat() {
            seen_coop_widths.insert(cfg.subgroup_width());
            for tensor in [fa2_problem.k_tensor, fa2_problem.v_tensor] {
                assert!(
                    entry
                        .alternative
                        .bind_requirements
                        .contains(&TensorBindRequirement {
                            tensor,
                            requirement: BindRequirement::VulkanCoopMatScope {
                                subgroup_size: cfg.subgroup_width(),
                            },
                        }),
                    "CoopMat candidate must bind exact VulkanCoopMatScope subgroup_size={}",
                    cfg.subgroup_width()
                );
            }
        } else {
            assert!(matches!(cfg.product, FlashAttentionProduct::Simt));
            seen_simt_widths.insert(cfg.subgroup_width());
        }
    }
    assert!(
        seen_coop_widths.contains(&32) && seen_coop_widths.contains(&64),
        "both Wave32 and Wave64 CoopMat FA2 candidates must be reachable, got {seen_coop_widths:?}"
    );
    assert!(
        seen_simt_widths.contains(&32) && seen_simt_widths.contains(&64),
        "both Wave32 and Wave64 SIMT FA2 candidates must be reachable, got {seen_simt_widths:?}"
    );

    // Reversing preference order [64, 32] must still keep both widths reachable.
    let reversed_spec = make_rdna3_device_spec(
        0x52,
        SubgroupContract::RequestableSet {
            sizes: vec![64, 32],
            require_full_subgroups: true,
        },
        vec![make_rdna3_coop_atom(Some(64)), make_rdna3_coop_atom(Some(32))],
        true,
        6,
        None,
    );
    let rev_ctx = ProviderPlanContext {
        device: &reversed_spec,
        ..full_ctx
    };
    let rev_frontier =
        propose_fa2_prefill_frontier_for_device_spec(&fa2_problem, &reversed_spec, &rev_ctx)
            .expect("reversed-order RDNA3 FA2 frontier must succeed");
    assert!(rev_frontier.entries().any(|e| matches!(
        &e.alternative.payload,
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg))
            if cfg.uses_coopmat() && cfg.subgroup_width() == 64
    )));
    assert!(rev_frontier.entries().any(|e| matches!(
        &e.alternative.payload,
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg))
            if cfg.uses_coopmat() && cfg.subgroup_width() == 32
    )));

    // Negative capability controls:
    // (a) Removing `shader_float16` excludes ALL CoopMat FA2 candidates while keeping SIMT FA2 legal.
    let no_fp16_spec = make_rdna3_device_spec(
        0x53,
        SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: true,
        },
        vec![make_rdna3_coop_atom(Some(32)), make_rdna3_coop_atom(Some(64))],
        false,
        6,
        None,
    );
    let no_fp16_ctx = ProviderPlanContext {
        device: &no_fp16_spec,
        ..full_ctx
    };
    let simt_only =
        propose_fa2_prefill_frontier_for_device_spec(&fa2_problem, &no_fp16_spec, &no_fp16_ctx)
            .expect("SIMT FA2 must remain legal when !shader_float16");
    assert!(!simt_only.is_empty());
    let mut no_fp16_simt_widths = HashSet::new();
    for entry in simt_only.entries() {
        let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) =
            &entry.alternative.payload
        else {
            panic!("expected Fa2Prefill");
        };
        assert!(
            matches!(cfg.product, FlashAttentionProduct::Simt) && !cfg.uses_coopmat(),
            "!shader_float16 must exclude every CoopMat FA2 candidate"
        );
        no_fp16_simt_widths.insert(cfg.subgroup_width());
    }
    assert!(
        no_fp16_simt_widths.contains(&32) && no_fp16_simt_widths.contains(&64),
        "!shader_float16 SIMT FA2 must cover both Wave32 and Wave64, got {no_fp16_simt_widths:?}"
    );

    // (b) Removing `workgroup_explicit_layout_16bit` or `shader_int16` rejects FA2 entirely.
    for remove_idx in 0..2 {
        let (id, mut caps, limits, dialect, hierarchy) = full_spec.clone().into_parts();
        if remove_idx == 0 {
            caps.storage.workgroup_explicit_layout_16bit = false;
        } else {
            caps.storage.shader_int16 = false;
        }
        let broken = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        let broken_ctx = ProviderPlanContext {
            device: &broken,
            ..full_ctx
        };
        assert!(
            propose_fa2_prefill_frontier_for_device_spec(&fa2_problem, &broken, &broken_ctx)
                .is_err(),
            "missing required storage capability {remove_idx} must reject FA2 frontier"
        );
    }

    // (c) VariableDomain (no guaranteed/pinnable full subgroup width) rejects FA2 prefill.
    let var_domain_spec = make_rdna3_device_spec(
        0x54,
        SubgroupContract::VariableDomain { min: 32, max: 64 },
        vec![make_rdna3_coop_atom(None)],
        true,
        6,
        None,
    );
    let var_ctx = ProviderPlanContext {
        device: &var_domain_spec,
        ..full_ctx
    };
    assert!(
        propose_fa2_prefill_frontier_for_device_spec(&fa2_problem, &var_domain_spec, &var_ctx)
            .is_err(),
        "VariableDomain without fixed/pinnable full width must reject FA2"
    );

    // Part 2: End-to-end production `inspect_program` on real `attention.seismic::attention_kv`
    // covering:
    //   - SIMT Wave64 (`!shader_float16`)
    //   - SIMT Wave32 (`!shader_float16`)
    //   - CoopMat Wave64 (`shader_float16 = true`, 16x16x16 F16->F32)
    //   - CoopMat Wave32 (`shader_float16 = true`, 16x16x16 F16->F32)
    let f16 = registry::representation("f16").expect("f16");
    let k8 = registry::representation("AffineK8").expect("AffineK8");
    let v4 = registry::representation("AffineV4").expect("AffineV4");
    let mut bindings = StagedBindings::default();
    bindings.reprs.insert("A".into(), f16);
    bindings.reprs.insert("K".into(), k8);
    bindings.reprs.insert("V".into(), v4);
    bindings.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryLayout".into(),
            ordinal: 0,
        },
    );
    bindings.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryPlacement".into(),
            ordinal: 0,
        },
    );
    bindings
        .consts
        .insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    bindings
        .consts
        .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    bindings
        .consts
        .insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    bindings.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    bindings
        .consts
        .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    for (k, v) in [
        ("gate", false),
        ("fresh_k", true),
        ("fresh_v", true),
        ("query_norm", true),
        ("key_norm", true),
        ("value_norm", false),
        ("sinks", false),
        ("selection", false),
        ("selected_rows", false),
        ("selected", false),
        ("history_v", true),
    ] {
        bindings.optional_ports.insert(k.into(), v);
    }
    let attn_prog = lift_source_entry(
        ATTENTION_SOURCE,
        "attention_kv",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    );

    let cases: [(&str, u32, bool, bool, u32); 4] = [
        ("simt_no_fp16_w64", 64, false, false, 128),
        ("simt_no_fp16_w32", 32, false, false, 128),
        ("coopmat_w64", 64, true, true, 128),
        ("coopmat_w32", 32, true, true, 128),
    ];

    for (label, sg_width, use_coop, shader_fp16, head_dim_w) in cases {
        let atoms = if use_coop {
            vec![make_rdna3_coop_atom(Some(sg_width))]
        } else {
            Vec::new()
        };
        let spec = make_rdna3_device_spec(
            0x60 + sg_width as u8 + u8::from(use_coop),
            SubgroupContract::RequestableSet {
                sizes: vec![sg_width],
                require_full_subgroups: true,
            },
            atoms,
            shader_fp16,
            6,
            None,
        );
        let opts = ScheduleProgramOptions::for_device(&spec)
            .with_precision(attn_prog.precision.clone())
            .with_row_range(17..513)
            .with_known_head_dim_w(head_dim_w);
        let (_art, _low, kernels, _ctx) = if use_coop {
            // Explicitly select the real CoopMat FA2 recipe for `sg_width` from the
            // production plan graph so synthetic nominal scoring cannot mask CoopMat reachability.
            let port_bindings: Vec<_> = attn_prog
                .views
                .iter()
                .filter_map(|view| match view {
                    ViewDecl::Physical { id, role, .. } if *role != TensorRole::Scratch => {
                        let name = format!("arg_{}", id.0);
                        Some(EntryPortBinding {
                            local_tensor: *id,
                            port_name: name.clone(),
                            target: RegionPortTarget::External {
                                name,
                                is_mut: *role != TensorRole::Input,
                            },
                        })
                    }
                    _ => None,
                })
                .collect();
            let composed = compose_region_for_device_spec(
                &[RegionEntryInput {
                    entry_name: "attention_kv".into(),
                    bindings_signature: String::new(),
                    program: attn_prog.clone(),
                    port_bindings,
                    parallel_domain: Default::default(),
                    resource_estimate: Default::default(),
                }],
                RegionDispatchRegime::General,
                &spec,
            )
            .unwrap_or_else(|e| panic!("{label}: compose failed: {e:?}"));
            let plan_graph = build_plan_graph_from_composed_for_device_spec(
                &composed,
                &spec,
                Some(512),
                Some(&opts),
                None,
                None,
            )
            .unwrap_or_else(|e| panic!("{label}: plan_graph failed: {e:?}"));
            let mut selected = None;
            visit_plan_graph_recipes(
                &plan_graph,
                &composed.program,
                true,
                &spec,
                false,
                None,
                |recipe| {
                    if selected.is_none() {
                        let proposal = recipe.materialize();
                        if proposal.launch_units.iter().any(|u| {
                            matches!(
                                &u.payload,
                                TypedOpExecutionPayload::ReduceAttention(
                                    ReduceAttentionPayload::Fa2Prefill(cfg)
                                ) if cfg.uses_coopmat() && cfg.subgroup_width() == sg_width
                            )
                        }) {
                            selected = Some(proposal.into_execution(0, vec![0]));
                        }
                    }
                    Ok(())
                },
            )
            .unwrap_or_else(|e| panic!("{label}: visit_plan_graph_recipes failed: {e:?}"));
            let winning = selected.unwrap_or_else(|| {
                panic!("{label}: no CoopMat Fa2Prefill candidate found for subgroup_width={sg_width}")
            });
            inspect_selected_region("attention_kv", &composed, &winning, &spec, &opts)
                .unwrap_or_else(|e| panic!("attention_kv {label} selected failed: {e:?}"))
        } else {
            inspect_program(&attn_prog, &spec, &opts)
                .unwrap_or_else(|e| panic!("attention_kv {label} failed: {e:?}"))
        };
        assert!(!kernels.is_empty(), "{label}: must emit at least one kernel");

        let mut saw_pinned_width = false;
        let mut total_coop_mul_adds = 0usize;
        for (idx, k) in kernels.iter().enumerate() {
            let words = k
                .spirv_words
                .as_ref()
                .unwrap_or_else(|| panic!("{label}[{idx}]: missing SPIR-V words"));
            let tag = format!("{label}_k{idx}");
            validate_spirv_words(words, &tag);
            assert_uniform_barriers_and_no_coop_extract(words, &tag);
            if !shader_fp16 {
                assert!(
                    !spirv_has_capability(words, CAP_FLOAT16),
                    "{tag}: !shader_float16 build must never emit OpCapability Float16"
                );
            }
            if matches!(
                k.subgroup_mode,
                SubgroupStageMode::Pinned { size, .. } if size == sg_width
            ) {
                saw_pinned_width = true;
            }
            total_coop_mul_adds += spirv_coop_mat_mul_add_count(words);
        }
        assert!(
            saw_pinned_width,
            "{label}: at least one attention kernel must pin subgroup width {sg_width}"
        );
        if use_coop {
            assert!(
                total_coop_mul_adds > 0,
                "{label}: CoopMat FA2 build must emit OpCooperativeMatrixMulAddKHR"
            );
        } else {
            assert_eq!(
                total_coop_mul_adds, 0,
                "{label}: SIMT !shader_float16 build must emit zero CoopMat ops"
            );
        }
    }
}

// ============================================================================
// 4. Host test: Maximal reconvergence contract + Wave64/Wave32 contraction parity
// ============================================================================

#[test]
fn p3_vulkan_rdna3_maximal_reconvergence_and_contraction_wave64_parity() {
    // 1. Maximal reconvergence (ExecutionMode 6023) contract:
    //    - Must NOT be spuriously emitted on a branch-free collective even when enabled.
    //    - MUST be emitted when a collective follows a branch and feature is enabled.
    //    - MUST be absent when feature is disabled.
    let explicit_contract = |max_reconv: bool| SubgroupContract::Explicit {
        fixed_width: None,
        min_width: 32,
        max_width: 64,
        requestable_sizes: vec![32, 64],
        can_pin_size_at_pipeline_creation: true,
        allows_varying_subgroup_size: true,
        supports_require_full_subgroups: true,
        uniform_control_flow: true,
        maximal_reconvergence: max_reconv,
    };

    let spec_reconv_on =
        make_rdna3_device_spec(0x71, explicit_contract(true), Vec::new(), true, 6, None);
    let spec_reconv_off =
        make_rdna3_device_spec(0x72, explicit_contract(false), Vec::new(), true, 6, None);
    assert!(SpirvCapFlags::from_device_spec(&spec_reconv_on).contains(SpirvCapFlags::MAX_RECONVERGE));
    assert!(
        !SpirvCapFlags::from_device_spec(&spec_reconv_off).contains(SpirvCapFlags::MAX_RECONVERGE)
    );

    let abi = DirectLaunchAbi {
        buffer_count: 1,
        word_count: 0,
    };
    let emit_collective = |spec: &DeviceSpec, with_branch: bool| -> SpirvModule {
        let target = SpirvTarget::from_device_spec_with_subgroup_size(spec, Some(64)).unwrap();
        let em = SpirvEmitter::new(target, "reconv_probe", abi);
        em.set_kernel_meta(make_kernel_meta(128, Some(64), 0));
        let val = em.alloc_f32(em.const_f32(1.0));
        if with_branch {
            let tid = em.tid_x();
            let cond = em.cmp_u32(seismic_codegen::SimtCmp::Lt, tid, em.const_u32(64));
            em.if_else(
                cond,
                |b| {
                    b.assign_f32(val, b.const_f32(2.0));
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("if_else branch");
        }
        let _ = em.shfl_bfly_f32(val, 32);
        em.try_finish().expect("reconv_probe SPIR-V")
    };

    let m_flat_on = emit_collective(&spec_reconv_on, false);
    let m_branch_on = emit_collective(&spec_reconv_on, true);
    let m_branch_off = emit_collective(&spec_reconv_off, true);
    validate_spirv_words(&m_flat_on.words, "reconv_flat_on");
    validate_spirv_words(&m_branch_on.words, "reconv_branch_on");
    validate_spirv_words(&m_branch_off.words, "reconv_branch_off");

    assert!(
        !spirv_has_execution_mode(&m_flat_on.words, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR),
        "branch-free reduction must not emit MaximallyReconvergesKHR"
    );
    assert!(
        spirv_has_execution_mode(&m_branch_on.words, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR),
        "collective after branch with maximal_reconvergence=true must emit MaximallyReconvergesKHR"
    );
    assert!(
        !spirv_has_execution_mode(&m_branch_off.words, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR),
        "maximal_reconvergence=false must never emit MaximallyReconvergesKHR"
    );

    // 2. Dense F16->F32 contraction under Explicit RDNA3 Wave64 vs Wave32:
    //    both validate cleanly via spirv-val with uniform barriers and zero OpCompositeExtract.
    let gemm_src = r#"
fn dense_f16_gemm<dim M, dim N, dim K>(
    x: &[M, K] f16,
    w: &[N, K] f16,
    y: &mut [M, N] f32,
) {
    par for m in 0..M {
        par for n in 0..N {
            y[m, n] = contract for k in 0..K { (x[m, k], w[n, k]) };
        }
    }
}
"#;
    let mut bindings = StagedBindings::default();
    bindings.known_dims.insert("M".into(), 64);
    bindings.known_dims.insert("N".into(), 64);
    bindings.known_dims.insert("K".into(), 128);
    let gemm_prog = lift_source_entry(
        gemm_src,
        "dense_f16_gemm",
        bindings,
        PrecisionContract::default_fidelity_margin(),
    );

    for sg in [32u32, 64u32] {
        let spec = make_rdna3_device_spec(
            0x75 + sg as u8,
            SubgroupContract::Explicit {
                fixed_width: None,
                min_width: 32,
                max_width: 64,
                requestable_sizes: vec![sg],
                can_pin_size_at_pipeline_creation: true,
                allows_varying_subgroup_size: true,
                supports_require_full_subgroups: true,
                uniform_control_flow: true,
                maximal_reconvergence: true,
            },
            vec![make_rdna3_coop_atom(Some(sg))],
            true,
            6,
            None,
        );
        let opts = ScheduleProgramOptions::for_device(&spec)
            .with_precision(PrecisionContract::default_fidelity_margin());
        let (_art, _low, kernels, _ctx) = inspect_program(&gemm_prog, &spec, &opts)
            .unwrap_or_else(|e| panic!("Wave{sg} GEMM inspect_program failed: {e:?}"));
        assert!(!kernels.is_empty());
        for (idx, k) in kernels.iter().enumerate() {
            let words = k.spirv_words.as_ref().expect("Vulkan SPIR-V words");
            let tag = format!("dense_f16_gemm_w{sg}_k{idx}");
            validate_spirv_words(words, &tag);
            assert_uniform_barriers_and_no_coop_extract(words, &tag);
        }
    }

    // 3. Offline lift + SPIR-V lowering witness for all 3 live hardware `.seismic`
    //    kernels so the `#[ignore]` hardware witness is guaranteed syntax/type/SPIR-V clean.
    let rdna3_w64_spec = make_rdna3_device_spec(
        0x7E,
        SubgroupContract::RequestableSet {
            sizes: vec![64],
            require_full_subgroups: true,
        },
        vec![make_rdna3_coop_atom(Some(64))],
        true,
        6,
        None,
    );
    let live_opts = ScheduleProgramOptions::for_device(&rdna3_w64_spec)
        .with_precision(PrecisionContract::default_fidelity_margin());
    let mut b_red = StagedBindings::default();
    b_red.known_dims.insert("R".into(), 8);
    b_red.known_dims.insert("K".into(), 512);
    let (_, _, k_live_red, _) = inspect_program(
        &lift_source_entry(
            P3_LIVE_REDUCE_SRC,
            "p3_live_reduce",
            b_red,
            PrecisionContract::default_fidelity_margin(),
        ),
        &rdna3_w64_spec,
        &live_opts,
    )
    .expect("p3_live_reduce lowers cleanly to Vulkan Wave64");
    for (i, k) in k_live_red.iter().enumerate() {
        let w = k.spirv_words.as_ref().expect("SPIR-V");
        validate_spirv_words(w, &format!("p3_live_reduce_w64_k{i}"));
        assert_uniform_barriers_and_no_coop_extract(w, &format!("p3_live_reduce_w64_k{i}"));
    }

    let mut b_gemm = StagedBindings::default();
    b_gemm.known_dims.insert("M".into(), 37);
    b_gemm.known_dims.insert("N".into(), 64);
    b_gemm.known_dims.insert("K".into(), 128);
    let (_, _, k_live_gemm, _) = inspect_program(
        &lift_source_entry(
            P3_LIVE_GEMM_SRC,
            "p3_live_gemm",
            b_gemm,
            PrecisionContract::default_fidelity_margin(),
        ),
        &rdna3_w64_spec,
        &live_opts,
    )
    .expect("p3_live_gemm lowers cleanly to Vulkan Wave64");
    for (i, k) in k_live_gemm.iter().enumerate() {
        let w = k.spirv_words.as_ref().expect("SPIR-V");
        validate_spirv_words(w, &format!("p3_live_gemm_w64_k{i}"));
        assert_uniform_barriers_and_no_coop_extract(w, &format!("p3_live_gemm_w64_k{i}"));
    }

    let mut b_attn = StagedBindings::default();
    b_attn.known_dims.insert("M".into(), 33);
    b_attn.known_dims.insert("S".into(), 65);
    b_attn.known_dims.insert("H".into(), 4);
    b_attn.known_dims.insert("D".into(), 64);
    let (_, _, k_live_attn, _) = inspect_program(
        &lift_source_entry(
            P3_LIVE_CAUSAL_ATTN_SRC,
            "p3_live_causal_attn",
            b_attn,
            PrecisionContract::default_fidelity_margin(),
        ),
        &rdna3_w64_spec,
        &live_opts,
    )
    .expect("p3_live_causal_attn lowers cleanly to Vulkan Wave64");
    for (i, k) in k_live_attn.iter().enumerate() {
        let w = k.spirv_words.as_ref().expect("SPIR-V");
        validate_spirv_words(w, &format!("p3_live_causal_attn_w64_k{i}"));
        assert_uniform_barriers_and_no_coop_extract(w, &format!("p3_live_causal_attn_w64_k{i}"));
    }
}

// ============================================================================
// 5. Live Hardware Witness (`#[ignore = "opens real device; run via mrig"]`)
// ============================================================================

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;
    if exp == 128 {
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((frac >> 13) as u16);
    }
    if exp > 15 {
        return sign | 0x7C00;
    }
    if exp < -14 {
        let shift = (-14 - exp) as u32;
        if shift > 24 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (shift + 13);
        return sign | (mant as u16);
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    let round_bit = (frac >> 12) & 1;
    let sticky = (frac & 0xFFF) != 0;
    let mut h = sign | h_exp | h_frac;
    if round_bit != 0 && (sticky || (h & 1) != 0) {
        h = h.wrapping_add(1);
    }
    h
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    match exp {
        0 => sign * (frac as f64) * 2.0f64.powi(-24),
        31 => {
            if frac == 0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15),
    }
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn p3_live_vulkan_wave64_and_subgroup_parity() {
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let devices = Devices::discover(&[]).expect("Devices::discover failed");
    if let Some(requested) = registry::requested_test_backend() {
        assert_eq!(
            requested,
            BackendName::Vulkan,
            "p3_live_vulkan_wave64_and_subgroup_parity requires BackendName::Vulkan, got requested_test_backend={requested:?}"
        );
    }
    let intended_backend = BackendName::Vulkan;
    let topology = devices.topology();
    let intended_executor = topology
        .executors()
        .iter()
        .find(|e| e.backend() == intended_backend)
        .unwrap_or_else(|| {
            panic!("P3 Wave64 live witness requires a Vulkan device (e.g. v710-sc RDNA3), none discovered")
        });
    let intended_selector = intended_executor.selector();
    let intended_name = intended_executor.name().to_owned();
    let intended_driver = intended_executor.driver().to_owned();
    let device = devices
        .open_backend_with(
            intended_backend,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .unwrap_or_else(|err| {
            panic!(
                "failed to open real Vulkan device (intended selector={intended_selector:?}, name={intended_name:?}, driver={intended_driver:?}): {err}"
            )
        });
    assert_eq!(
        device.info().backend(),
        intended_backend,
        "opened backend mismatch: actual={:?} intended={intended_backend:?}",
        device.info().backend()
    );
    assert_eq!(
        device.info().selector(),
        intended_selector,
        "opened physical selector mismatch: actual={:?} intended={intended_selector:?}",
        device.info().selector()
    );
    assert!(
        matches!(device.info().selector(), ExecutorSelector::Vulkan { .. }),
        "expected Vulkan ExecutorSelector, got {:?}",
        device.info().selector()
    );
    assert!(
        device.device_id() > 0,
        "opened device must have nonzero device_id"
    );

    let live_spec = device.device_spec().as_ref().clone();
    let subgroup_contract = live_spec.capabilities().subgroup.clone();
    let fixed_widths: Vec<u32> = subgroup_contract.fixed_widths().collect();
    let full_widths: Vec<u32> = subgroup_contract.full_widths().collect();
    eprintln!(
        "[P3 live Vulkan] device_id={} backend={:?} selector={:?} name={:?} driver={:?} physical_id={:?} intended={:?} subgroup_contract={subgroup_contract:?} fixed_widths={fixed_widths:?} full_widths={full_widths:?}",
        device.device_id(),
        device.info().backend(),
        device.info().selector(),
        device.info().name(),
        device.info().driver(),
        live_spec.device_id(),
        intended_backend,
    );
    assert!(
        full_widths.contains(&64),
        "P3 live Wave64 witness requires a Vulkan device supporting full Wave64 (size=64); \
         fail-closed on device {:?} (selector={:?}, driver={:?}) with full_widths={full_widths:?}, contract={subgroup_contract:?}",
        device.info().name(),
        device.info().selector(),
        device.info().driver(),
    );

    let charges = Charges::tally(&device);
    let f32_repr = registry::representation("f32").expect("f32");
    let f16_repr = registry::representation("f16").expect("f16");

    // 1. Live Reduction kernel (`row_sum_max`, R=8, K=512) — exercises multi-subgroup
    //    butterfly & workgroup partial combine on Wave64 (mandatory, fail-closed) and
    //    Wave32 (when also supported) with explicit emitted SubgroupStageMode verification.
    let reduce_src = P3_LIVE_REDUCE_SRC;
    let r_dim = 8usize;
    let k_dim = 512usize;
    let mut x_red = Vec::with_capacity(r_dim * k_dim);
    for r in 0..r_dim {
        for k in 0..k_dim {
            // Exact binary fractions (k/64) avoid cross-lane rounding ambiguity while
            // exercising every subgroup lane and partial combine.
            let v = (((r * 17 + k * 7) % 129) as f32 - 64.0) * 0.125;
            x_red.push(v);
        }
    }
    let mut ref_sum = vec![0.0f64; r_dim];
    let mut ref_max = vec![f64::NEG_INFINITY; r_dim];
    for r in 0..r_dim {
        for k in 0..k_dim {
            let v = f64::from(x_red[r * k_dim + k]);
            ref_sum[r] += v;
            if v > ref_max[r] {
                ref_max[r] = v;
            }
        }
    }

    let x_red_bytes: Vec<u8> = x_red.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x_red_t = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[r_dim as u64, k_dim as u64],
            &x_red_bytes,
        )
        .expect("upload reduce input"),
    );

    // Wave64 is mandatory; also test Wave32 when advertised so Wave64 vs Wave32 parity is proven live.
    let mut test_widths = vec![64u32];
    if full_widths.contains(&32) {
        test_widths.push(32u32);
    }
    let mut observed_wave64_emitted_and_submitted = false;

    for &w in &test_widths {
        let target_spec = {
            let (id, mut caps, limits, dialect, hierarchy) = live_spec.clone().into_parts();
            caps.subgroup = SubgroupContract::RequestableSet {
                sizes: vec![w],
                require_full_subgroups: true,
            };
            DeviceSpec::try_new(id, caps, limits, dialect, hierarchy)
                .expect("pinned width spec derived from live Vulkan device")
        };

        let mut bindings = StagedBindings::default();
        bindings.known_dims.insert("R".into(), r_dim as u32);
        bindings.known_dims.insert("K".into(), k_dim as u32);
        let opts = ScheduleProgramOptions::for_device(&target_spec)
            .with_precision(PrecisionContract::default_fidelity_margin());
        let formed = form_for_device_with_options(
            &device,
            reduce_src,
            "p3_live_reduce",
            &bindings,
            PrecisionContract::default_fidelity_margin(),
            &target_spec,
            &opts,
        )
        .unwrap_or_else(|e| panic!("form p3_live_reduce width={w} failed: {e:?}"));

        // Verify the EXACT lowered kernels inside `formed` carry `SubgroupStageMode::Pinned { size: w, .. }`
        // and valid SPIR-V (with Wave64 offset-32 shuffle for w == 64) BEFORE live submission.
        let lowered_kernels = formed.prepared().lowered_kernels();
        assert!(
            !lowered_kernels.is_empty(),
            "width={w}: formed reduction artifact must contain lowered kernels"
        );
        let mut saw_expected_pinned = false;
        let mut saw_shuffle_32 = false;
        for (idx, lk) in lowered_kernels.iter().enumerate() {
            let spv = lk
                .spirv_words
                .as_ref()
                .unwrap_or_else(|| panic!("width={w} k{idx}: missing SPIR-V words"));
            validate_spirv_words(spv, &format!("p3_live_reduce_w{w}_k{idx}"));
            assert_uniform_barriers_and_no_coop_extract(spv, &format!("p3_live_reduce_w{w}_k{idx}"));
            if matches!(
                lk.subgroup_mode,
                SubgroupStageMode::Pinned { size, .. } if size == w
            ) {
                saw_expected_pinned = true;
            }
            if collect_shuffle_xor_offsets(spv).contains(&32) {
                saw_shuffle_32 = true;
            }
        }
        assert!(
            saw_expected_pinned,
            "width={w}: formed live reduction kernels did not emit SubgroupStageMode::Pinned {{ size: {w}, .. }}: modes={:?}",
            lowered_kernels.iter().map(|k| k.subgroup_mode).collect::<Vec<_>>()
        );
        if w == 64 {
            assert!(
                saw_shuffle_32,
                "width=64: formed live Wave64 reduction must emit OpGroupNonUniformShuffleXor offset 32"
            );
        }

        let out_sum = Arc::new(
            TensorInner::zeros(&charges, f32_repr, &[r_dim as u64]).expect("alloc out_sum"),
        );
        let out_max = Arc::new(
            TensorInner::zeros(&charges, f32_repr, &[r_dim as u64]).expect("alloc out_max"),
        );
        let args = DispatchArgs {
            params: vec![
                ("R", BoundArg::Dim(r_dim as u64)),
                ("K", BoundArg::Dim(k_dim as u64)),
                (
                    "x",
                    BoundArg::Tensor {
                        tensor: &x_red_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "out_sum",
                    BoundArg::Tensor {
                        tensor: &out_sum,
                        cert: None,
                        mutable: true,
                    },
                ),
                (
                    "out_max",
                    BoundArg::Tensor {
                        tensor: &out_max,
                        cert: None,
                        mutable: true,
                    },
                ),
            ],
            outputs: Vec::new(),
        };
        enqueue_formed(&device, &formed, &args)
            .expect("enqueue p3_live_reduce")
            .wait()
            .expect("wait p3_live_reduce");

        if w == 64 {
            observed_wave64_emitted_and_submitted = true;
        }

        let got_sum: Vec<f32> = out_sum
            .read_to_host()
            .expect("read out_sum")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let got_max: Vec<f32> = out_max
            .read_to_host()
            .expect("read out_max")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        for r in 0..r_dim {
            let sum_err = (f64::from(got_sum[r]) - ref_sum[r]).abs();
            let max_err = (f64::from(got_max[r]) - ref_max[r]).abs();
            assert!(
                sum_err <= 1e-4,
                "width={w} row {r}: sum mismatch got={} ref={} err={sum_err}",
                got_sum[r],
                ref_sum[r]
            );
            assert!(
                max_err == 0.0,
                "width={w} row {r}: max mismatch got={} ref={}",
                got_max[r],
                ref_max[r]
            );
        }
    }
    assert!(
        observed_wave64_emitted_and_submitted,
        "P3 live Vulkan witness must observe Wave64 emitted and submitted on hardware"
    );

    // 2. Live Contraction kernel (F16->F32 GEMM with odd tail M=37, N=64, K=128).
    let gemm_src = P3_LIVE_GEMM_SRC;
    let (m_dim, n_dim, gk_dim) = (37usize, 64usize, 128usize);
    let a_h: Vec<u16> = (0..m_dim * gk_dim)
        .map(|i| f32_to_f16_bits((((i * 13 + 5) % 29) as f32 - 14.0) * 0.0625))
        .collect();
    let b_h: Vec<u16> = (0..n_dim * gk_dim)
        .map(|i| f32_to_f16_bits((((i * 19 + 3) % 23) as f32 - 11.0) * 0.0625))
        .collect();
    let mut ref_c = vec![0.0f64; m_dim * n_dim];
    for m in 0..m_dim {
        for n in 0..n_dim {
            let mut acc = 0.0f64;
            for k in 0..gk_dim {
                acc += f16_bits_to_f64(a_h[m * gk_dim + k]) * f16_bits_to_f64(b_h[n * gk_dim + k]);
            }
            ref_c[m * n_dim + n] = acc;
        }
    }

    let a_bytes: Vec<u8> = a_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let a_t = Arc::new(
        TensorInner::from_host(&charges, f16_repr, &[m_dim as u64, gk_dim as u64], &a_bytes)
            .expect("upload A"),
    );
    let b_t = Arc::new(
        TensorInner::from_host(&charges, f16_repr, &[n_dim as u64, gk_dim as u64], &b_bytes)
            .expect("upload B"),
    );
    let c_t = Arc::new(
        TensorInner::zeros(&charges, f32_repr, &[m_dim as u64, n_dim as u64]).expect("alloc C"),
    );
    let mut gemm_bindings = StagedBindings::default();
    gemm_bindings.known_dims.insert("M".into(), m_dim as u32);
    gemm_bindings.known_dims.insert("N".into(), n_dim as u32);
    gemm_bindings.known_dims.insert("K".into(), gk_dim as u32);
    let gemm_opts = ScheduleProgramOptions::for_device(&live_spec)
        .with_precision(PrecisionContract::default_fidelity_margin());
    let gemm_formed = form_for_device_with_options(
        &device,
        gemm_src,
        "p3_live_gemm",
        &gemm_bindings,
        PrecisionContract::default_fidelity_margin(),
        &live_spec,
        &gemm_opts,
    )
    .expect("form p3_live_gemm on Vulkan");
    enqueue_formed(
        &device,
        &gemm_formed,
        &DispatchArgs {
            params: vec![
                ("M", BoundArg::Dim(m_dim as u64)),
                ("N", BoundArg::Dim(n_dim as u64)),
                ("K", BoundArg::Dim(gk_dim as u64)),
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
    .expect("enqueue p3_live_gemm")
    .wait()
    .expect("wait p3_live_gemm");

    let got_c: Vec<f32> = c_t
        .read_to_host()
        .expect("read C")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for i in 0..ref_c.len() {
        let diff = (f64::from(got_c[i]) - ref_c[i]).abs();
        assert!(
            diff <= 1e-3,
            "GEMM element {i} mismatch: got={} ref={} diff={diff}",
            got_c[i],
            ref_c[i]
        );
    }

    // 3. Live Causal Scaled Dot-Product Attention kernel (ragged M=33, S=65, H=4, D=64).
    let attn_src = P3_LIVE_CAUSAL_ATTN_SRC;
    let (am, as_len, ah, ad) = (33usize, 65usize, 4usize, 64usize);
    let q_vals: Vec<f32> = (0..am * ah * ad)
        .map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.1)
        .collect();
    let k_vals: Vec<f32> = (0..as_len * ah * ad)
        .map(|i| (((i * 11 + 3) % 17) as f32 - 8.0) * 0.1)
        .collect();
    let v_vals: Vec<f32> = (0..as_len * ah * ad)
        .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.1)
        .collect();

    let mut ref_attn = vec![0.0f64; am * ah * ad];
    for m in 0..am {
        for h in 0..ah {
            let mut scores = Vec::with_capacity(m + 1);
            let mut mx = f64::NEG_INFINITY;
            for s in 0..=m.min(as_len - 1) {
                let mut dot = 0.0f64;
                for d in 0..ad {
                    dot += f64::from(q_vals[(m * ah + h) * ad + d])
                        * f64::from(k_vals[(s * ah + h) * ad + d]);
                }
                let sc = dot * 0.125;
                if sc > mx {
                    mx = sc;
                }
                scores.push(sc);
            }
            let weights: Vec<f64> = scores.iter().map(|&sc| (sc - mx).exp()).collect();
            let denom: f64 = weights.iter().sum();
            for d in 0..ad {
                let mut num = 0.0f64;
                for (s, &w) in weights.iter().enumerate() {
                    num += w * f64::from(v_vals[(s * ah + h) * ad + d]);
                }
                ref_attn[(m * ah + h) * ad + d] = num / denom;
            }
        }
    }

    let q_t = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[am as u64, ah as u64, ad as u64],
            &q_vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .expect("upload Q"),
    );
    let k_t = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[as_len as u64, ah as u64, ad as u64],
            &k_vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .expect("upload K"),
    );
    let v_t = Arc::new(
        TensorInner::from_host(
            &charges,
            f32_repr,
            &[as_len as u64, ah as u64, ad as u64],
            &v_vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .expect("upload V"),
    );
    let out_t = Arc::new(
        TensorInner::zeros(&charges, f32_repr, &[am as u64, ah as u64, ad as u64])
            .expect("alloc attn out"),
    );
    let mut attn_bindings = StagedBindings::default();
    attn_bindings.known_dims.insert("M".into(), am as u32);
    attn_bindings.known_dims.insert("S".into(), as_len as u32);
    attn_bindings.known_dims.insert("H".into(), ah as u32);
    attn_bindings.known_dims.insert("D".into(), ad as u32);
    let attn_opts = ScheduleProgramOptions::for_device(&live_spec)
        .with_precision(PrecisionContract::default_fidelity_margin());
    let attn_formed = form_for_device_with_options(
        &device,
        attn_src,
        "p3_live_causal_attn",
        &attn_bindings,
        PrecisionContract::default_fidelity_margin(),
        &live_spec,
        &attn_opts,
    )
    .expect("form p3_live_causal_attn on Vulkan");
    enqueue_formed(
        &device,
        &attn_formed,
        &DispatchArgs {
            params: vec![
                ("M", BoundArg::Dim(am as u64)),
                ("S", BoundArg::Dim(as_len as u64)),
                ("H", BoundArg::Dim(ah as u64)),
                ("D", BoundArg::Dim(ad as u64)),
                (
                    "q",
                    BoundArg::Tensor {
                        tensor: &q_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "k",
                    BoundArg::Tensor {
                        tensor: &k_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "v",
                    BoundArg::Tensor {
                        tensor: &v_t,
                        cert: None,
                        mutable: false,
                    },
                ),
                (
                    "out",
                    BoundArg::Tensor {
                        tensor: &out_t,
                        cert: None,
                        mutable: true,
                    },
                ),
            ],
            outputs: Vec::new(),
        },
    )
    .expect("enqueue p3_live_causal_attn")
    .wait()
    .expect("wait p3_live_causal_attn");

    let got_attn: Vec<f32> = out_t
        .read_to_host()
        .expect("read attn out")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for i in 0..ref_attn.len() {
        let diff = (f64::from(got_attn[i]) - ref_attn[i]).abs();
        assert!(
            diff <= 2e-3,
            "causal attention element {i} mismatch: got={} ref={} diff={diff}",
            got_attn[i],
            ref_attn[i]
        );
    }
}
