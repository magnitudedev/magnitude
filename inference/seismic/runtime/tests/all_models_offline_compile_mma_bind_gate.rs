//! Cross-Model, Cross-GPU Offline Compile + MMA + Warm-Up Bind Gate.
//!
//! Covers ALL major Seismic model / kernel families across representative
//! `DeviceSpec`s for Metal (Apple8 / M2 Pro), Vulkan (RDNA3 / Radeon Pro V710),
//! CUDA Ampere (`sm_86` / RTX 3090), and CUDA Blackwell (`sm_120` / RTX 5090):
//! - Dense transformer MLP, projections & norm/residual:
//!   `project_rows` (`q8g32s` + `nvfp4g16@rows32`), `dense_expand`, `dense_output`, `post_norm_residual`
//! - Attention & KV/paged attention:
//!   `attention_project`, `attention_output`, `attention_kv`
//! - Hybrid short-conv:
//!   `short_conv_project`, `short_conv_rows`
//! - Gated DeltaNet / recurrent linear attention:
//!   `gated_delta_project`, `gated_delta`
//! - Routed MoE dispatch / expert / combine:
//!   `routed_route`, `routed_expand`, `routed_output`, `routed_experts`
//! - N-gram / Engram:
//!   `ngram_rows`, `ngram_gate`, `ngram_inject`
//!
//! For every `(kernel case × backend)`:
//! 1. Full compile + backend emission succeeds cleanly (zero reg-cap,
//!    `UnboundSymbol`, or emitter errors).
//! 2. Prefill contractions select MatrixUnit MMA (`TilePipelineSpec` active +
//!    backend MMA instruction emitted) where hardware supports it.
//! 3. Warm-up `DispatchLayout` + `validate_manifest_obligations_with_scratch`
//!    binds cleanly with realistic non-aliasing buffer bindings (zero
//!    `MissingArg`, zero bogus `NoAlias` / `AlignedOrigin` / `AlignedStride`
//!    / `DecodedWeightFitsF16` rejections).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::{
    representation, representation_info, storage_units, BackendName, RepresentationKind,
};
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, ConstValue, StagedBindings};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::ViewDecl;
use seismic_loop_ir::{RegionParam, StorageId, SymExpr, TensorId, ValId};
use seismic_operand::device_spec::{
    DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    HardExecutionLimits, HostNode, OnChipHierarchySpec, PhysicalIdentity,
};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleFormat,
    MatrixScaleSupport, PackedDotSignMode, PackedDotSpec, StorageCapabilities, SubgroupContract,
    SubgroupOps,
};
use seismic_runtime::api::device::DeviceInner;
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::compile_bridge::ProgramPayload;
use seismic_runtime::devices::Devices;
use seismic_runtime::memory::Charges;
use seismic_runtime::execution::dispatch::{
    validate_manifest_obligations_with_scratch, BoundManifestScalars, BoundManifestTensors,
};
use seismic_runtime::execution::{
    compile_for_device_with_regime, device_index_cache, PreparedCompiledKernel, RowRegime,
};
use seismic_schedule::StepNode;

fn read_kernel(filename: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../engine/kernels/computations")
        .join(filename);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn repr(name: &str) -> RepresentationId {
    representation(name).unwrap_or_else(|| panic!("missing representation `{name}`"))
}

fn full_gpu_storage(shader_fma_float64: bool) -> StorageCapabilities {
    StorageCapabilities {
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
        shader_fma_float64,
    }
}

fn empty_hierarchy() -> OnChipHierarchySpec {
    OnChipHierarchySpec {
        memory_levels: Vec::new(),
        shared_pools: Vec::new(),
        service_rates: Vec::new(),
        barrier_overhead_ns: EmpiricalRateInterval::Unknown,
        launch_overhead_ns: EmpiricalRateInterval::Unknown,
        mode_edge_timings: Vec::new(),
        host_numa_node: HostNode::Node(0),
        execution_domain_ids: Vec::new(),
    }
}

/// 1. Apple M2 Pro (Metal, Apple8, 32 KiB SMEM, 128 regs/thread, gran 4, 8x8x8 f16/bf16/f32 MMA).
fn metal_apple8_device_spec() -> DeviceSpec {
    let mk = |a, b, acc| MatrixAtomSpec {
        m: 8,
        n: 8,
        k: 8,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let matrix_atoms = vec![
        mk(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
        mk(MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
        mk(MatrixElem::F32, MatrixElem::F32, MatrixElem::F32),
    ];
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xA8; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage: full_gpu_storage(false),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 32,
                max_regs_per_thread: 128,
                max_regs_per_sm: 32_768,
                reg_alloc_granularity: 4,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 2_147_483_647, 2_147_483_647],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        },
        empty_hierarchy(),
    )
    .expect("valid Metal Apple8 DeviceSpec")
}

/// 2. AMD Radeon Pro V710 (Vulkan RDNA3, 64 KiB SMEM, 256 regs/thread, wave32, 16x16x16 f16/bf16 coop-mat).
fn vulkan_rdna3_device_spec() -> DeviceSpec {
    let mk = |a, b, acc| MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let matrix_atoms = vec![
        mk(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
        mk(MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
    ];
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xD3; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: vec![PackedDotSpec {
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
                    PackedDotSignMode::UnsignedUnsigned,
                    PackedDotSignMode::MixedSignedness,
                ],
            }],
            storage: full_gpu_storage(false),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 32,
                max_regs_per_thread: 256,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 8,
            }),
            max_smem_bytes_per_cta: 64 * 1024,
            max_static_smem_bytes_per_cta: 64 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 256,
            max_grid_dim: [65_535, 65_535, 65_535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        empty_hierarchy(),
    )
    .expect("valid Vulkan RDNA3 DeviceSpec")
}

/// 3 & 4. NVIDIA CUDA (`sm_86` RTX 3090 and `sm_120` RTX 5090).
fn cuda_device_spec(sm_arch: u16) -> DeviceSpec {
    let mk = |m, n, k, a, b, acc, scale_support| MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let mut matrix_atoms = vec![
        mk(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        ),
        mk(
            16,
            8,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        ),
        mk(
            16,
            8,
            8,
            MatrixElem::TF32,
            MatrixElem::TF32,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        ),
        mk(
            16,
            8,
            32,
            MatrixElem::S8,
            MatrixElem::S8,
            MatrixElem::S32,
            MatrixScaleSupport::None,
        ),
    ];
    if sm_arch >= 120 {
        matrix_atoms.push(mk(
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
        ));
    }
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([sm_arch as u8; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: vec![PackedDotSpec {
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
                    PackedDotSignMode::UnsignedUnsigned,
                    PackedDotSignMode::MixedSignedness,
                ],
            }],
            storage: full_gpu_storage(true),
            float_controls: Default::default(),
            execution_mode_edges: Vec::new(),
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
            max_smem_bytes_per_cta: 99 * 1024,
            max_static_smem_bytes_per_cta: 48 * 1024,
            reserved_smem_bytes_per_cta: 1024,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: Some(32),
        },
        DialectVersionFloor::CudaPtx {
            sm_arch,
            ptx_major: 8,
            ptx_minor: if sm_arch >= 120 { 7 } else { 0 },
        },
        empty_hierarchy(),
    )
    .expect("valid CUDA DeviceSpec")
}

// ============================================================================
// StagedBindings Builders Covering All Model / Kernel Families
// ============================================================================

fn bindings_project_rows(act: &str, weight: &str, out: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), repr(act));
    b.reprs.insert("W".into(), repr(weight));
    b.reprs.insert("Y".into(), repr(out));
    b.optional_ports.insert("weight_scale".into(), false);
    b.optional_ports.insert("weight_bound".into(), false);
    b
}

fn bindings_dense_expand(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0, // Silu
        },
    );
    b.reprs.insert("A".into(), repr(act));
    b.reprs.insert("NW".into(), repr("f32"));
    b.reprs.insert("GW".into(), repr(weight));
    b.reprs.insert("UW".into(), repr(weight));
    b.optional_ports.insert("norm".into(), true);
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("up_scale".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b.optional_ports.insert("up_bound".into(), false);
    b
}

fn bindings_dense_output(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), repr(act));
    b.reprs.insert("DW".into(), repr(weight));
    b.optional_ports.insert("inject".into(), false);
    b.optional_ports.insert("down_scale".into(), false);
    b.optional_ports.insert("down_bound".into(), false);
    b
}

fn bindings_post_norm_residual() -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("NW".into(), repr("f32"));
    b
}

fn bindings_attention_project(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    let act_id = repr(act);
    let w_id = repr(weight);
    b.consts.insert(
        "MODE".into(),
        ConstValue::EnumVariant {
            enum_name: "ProjectMode".into(),
            ordinal: 0, // Full
        },
    );
    b.reprs.insert("A".into(), act_id);
    b.reprs.insert("NW".into(), repr("f32"));
    b.reprs.insert("Y".into(), act_id);
    b.reprs.insert("IY".into(), act_id);
    for r in ["QW", "GW", "KW", "VW", "IQW", "IKW"] {
        b.reprs.insert(r.into(), w_id);
    }
    b.optional_ports.insert("input_norm".into(), true);
    b.optional_ports.insert("query_weight".into(), true);
    b.optional_ports.insert("query_out".into(), true);
    b.optional_ports.insert("gate_weight".into(), false);
    b.optional_ports.insert("gate_out".into(), false);
    b.optional_ports.insert("key_weight".into(), true);
    b.optional_ports.insert("key_out".into(), true);
    b.optional_ports.insert("value_weight".into(), true);
    b.optional_ports.insert("value_out".into(), true);
    b.optional_ports.insert("indexer_query_weight".into(), false);
    b.optional_ports.insert("indexer_query_out".into(), false);
    b.optional_ports.insert("indexer_key_weight".into(), false);
    b.optional_ports.insert("indexer_key_out".into(), false);
    b.optional_ports.insert("query_scale".into(), false);
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("key_scale".into(), false);
    b.optional_ports.insert("value_scale".into(), false);
    b.optional_ports.insert("query_bound".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b.optional_ports.insert("key_bound".into(), false);
    b.optional_ports.insert("value_bound".into(), false);
    b
}

fn bindings_attention_output(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert("UNROUNDED".into(), ConstValue::Bool(false));
    b.reprs.insert("A".into(), repr(act));
    b.reprs.insert("OW".into(), repr(weight));
    b.optional_ports.insert("output_scale".into(), false);
    b.optional_ports.insert("output_bound".into(), false);
    b
}

fn bindings_attention_kv(act: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    let id = repr(act);
    b.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryLayout".into(),
            ordinal: 0, // HalfSplit
        },
    );
    b.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryPlacement".into(),
            ordinal: 0, // Leading
        },
    );
    b.consts
        .insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts
        .insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts
        .insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0, // Sigmoid
        },
    );
    b.consts
        .insert("INTERLEAVED_GATE".into(), ConstValue::Bool(false));
    b.reprs.insert("A".into(), id);
    b.reprs.insert("K".into(), id);
    b.reprs.insert("V".into(), id);
    b.optional_ports.insert("gate".into(), false);
    b.optional_ports.insert("fresh_k".into(), true);
    b.optional_ports.insert("fresh_v".into(), true);
    b.optional_ports.insert("query_norm".into(), false);
    b.optional_ports.insert("key_norm".into(), false);
    b.optional_ports.insert("value_norm".into(), false);
    b.optional_ports.insert("sinks".into(), false);
    b.optional_ports.insert("selection".into(), false);
    b.optional_ports.insert("selected_rows".into(), false);
    b.optional_ports.insert("selected".into(), false);
    b.optional_ports.insert("history_v".into(), true);
    b
}

fn bindings_short_conv_project(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), repr(act));
    b.reprs.insert("NW".into(), repr("f32"));
    let w_id = repr(weight);
    for r in ["BW", "CW", "XW"] {
        b.reprs.insert(r.into(), w_id);
    }
    b.optional_ports.insert("b_scale".into(), false);
    b.optional_ports.insert("c_scale".into(), false);
    b.optional_ports.insert("x_scale".into(), false);
    b
}

fn bindings_short_conv_rows(act: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), repr(act));
    b
}

fn bindings_gated_delta_project(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), repr(act));
    b.reprs.insert("NW".into(), repr("f32"));
    let w_id = repr(weight);
    for r in ["QW", "GW", "AW", "BW"] {
        b.reprs.insert(r.into(), w_id);
    }
    b.optional_ports.insert("input_norm".into(), true);
    b.optional_ports.insert("qkv_bound".into(), false);
    b.optional_ports.insert("gate_bound".into(), false);
    b
}

fn bindings_gated_delta(act: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert("GROUPED".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), repr(act));
    b.reprs.insert("RN".into(), repr("f32"));
    b
}

fn bindings_routed_route() -> StagedBindings {
    let mut b = StagedBindings::default();
    let f32_id = repr("f32");
    b.consts.insert("NORMALIZE".into(), ConstValue::Bool(true));
    for r in ["A", "NW", "RW", "SRW"] {
        b.reprs.insert(r.into(), f32_id);
    }
    b.optional_ports.insert("norm".into(), true);
    b.optional_ports.insert("expert_scale".into(), true);
    b
}

fn bindings_routed_expand(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), repr(act));
    let w_id = repr(weight);
    for r in ["EGW", "EUW", "SGW", "SUW"] {
        b.reprs.insert(r.into(), w_id);
    }
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("up_scale".into(), false);
    b
}

fn bindings_routed_output(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("A".into(), repr(act));
    let w_id = repr(weight);
    for r in ["EDW", "SDW"] {
        b.reprs.insert(r.into(), w_id);
    }
    b.optional_ports.insert("inject".into(), false);
    b.optional_ports.insert("tier_down".into(), true);
    b
}

fn bindings_routed_experts(act: &str, weight: &str) -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0, // Silu
        },
    );
    b.reprs.insert("A".into(), repr(act));
    let w_id = repr(weight);
    for r in ["EGW", "EUW", "EDW"] {
        b.reprs.insert(r.into(), w_id);
    }
    b.optional_ports.insert("records_gate".into(), false);
    b.optional_ports.insert("records_up".into(), false);
    b.optional_ports.insert("records_down".into(), false);
    b.optional_ports.insert("gate_scale".into(), false);
    b.optional_ports.insert("up_scale".into(), false);
    b
}

fn bindings_ngram_rows() -> StagedBindings {
    let mut b = StagedBindings::default();
    b.optional_ports.insert("map".into(), true);
    b.optional_ports.insert("boundary".into(), true);
    b
}

fn bindings_ngram_gate() -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("NW".into(), repr("f32"));
    b.optional_ports.insert("query_norm".into(), true);
    b
}

fn bindings_ngram_inject() -> StagedBindings {
    let mut b = StagedBindings::default();
    b.reprs.insert("NW".into(), repr("f32"));
    b
}

// ============================================================================
// Offline Warm-Up Bind Validation Helper (CPU Charges + Real Manifest Check)
// ============================================================================

fn open_cpu_device() -> (Arc<DeviceInner>, Charges) {
    let devices = Devices::discover(&[]).expect("discover devices");
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let device = devices
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    (device, charges)
}

fn eval_sym_simple(expr: &SymExpr, env: &HashMap<ValId, i64>) -> Result<i64, String> {
    match expr {
        SymExpr::Const(c) => Ok(*c),
        SymExpr::Param(v) => env
            .get(v)
            .copied()
            .ok_or_else(|| format!("unresolved ValId({:?})", v)),
        SymExpr::Add(a, b) => Ok(eval_sym_simple(a, env)? + eval_sym_simple(b, env)?),
        SymExpr::Sub(a, b) => Ok(eval_sym_simple(a, env)? - eval_sym_simple(b, env)?),
        SymExpr::Mul(a, b) => Ok(eval_sym_simple(a, env)? * eval_sym_simple(b, env)?),
        SymExpr::FloorDiv(a, b) => {
            let d = eval_sym_simple(b, env)?;
            if d == 0 {
                Err("division by zero".into())
            } else {
                Ok(eval_sym_simple(a, env)?.div_euclid(d))
            }
        }
        SymExpr::CeilDiv(a, b) => {
            let n = eval_sym_simple(a, env)?;
            let d = eval_sym_simple(b, env)?;
            if d <= 0 {
                Err("non-positive ceil_div divisor".into())
            } else {
                Ok((n + d - 1) / d)
            }
        }
        SymExpr::Min(a, b) => Ok(eval_sym_simple(a, env)?.min(eval_sym_simple(b, env)?)),
        SymExpr::Max(a, b) => Ok(eval_sym_simple(a, env)?.max(eval_sym_simple(b, env)?)),
        other => Err(format!("unsupported SymExpr in offline bind helper: {other:?}")),
    }
}

fn alloc_zero_tensor(
    charges: &Charges,
    repr_id: RepresentationId,
    extents: &[u64],
) -> Result<Arc<TensorInner>, String> {
    let byte_len = if let Some((units, width)) = storage_units(repr_id, extents) {
        let count: u64 = units.iter().copied().product();
        usize::try_from(count.saturating_mul(width))
            .map_err(|_| format!("byte_len overflow for extents {extents:?}"))?
    } else {
        match &representation_info(repr_id).kind {
            RepresentationKind::Dense(dt) => {
                let count: u64 = extents.iter().copied().product();
                usize::try_from(count.saturating_mul(u64::from(dt.bytes())))
                    .map_err(|_| format!("dense byte_len overflow for extents {extents:?}"))?
            }
            other => {
                return Err(format!(
                    "cannot compute byte size for non-dense repr {repr_id:?} ({other:?})"
                ));
            }
        }
    };
    let bytes = vec![0u8; byte_len.max(4)];
    TensorInner::from_host(charges, repr_id, extents, &bytes)
        .map(Arc::new)
        .map_err(|e| format!("TensorInner::from_host({repr_id:?}, {extents:?}) failed: {e:?}"))
}

fn default_dim_value(entry_name: &str, name: &str, regime: RowRegime) -> i64 {
    let m_rows = match regime {
        RowRegime::Decode => 1,
        RowRegime::Verify => 8,
        RowRegime::Prefill | RowRegime::General => 128,
    };
    match name {
        "M" | "O" => m_rows,
        "SN" | "G" | "R" | "B" => 1,
        "KV" | "E" | "L" => 4,
        "S" if entry_name.starts_with("routed_") => 128,
        "S" if entry_name == "attention_kv" => 0,
        "S" => 4,
        "P" => 32,
        "I" | "U" | "IN" | "KS" | "TS" => 0,
        "T" | "TB" => 64,
        // Contraction & hidden widths: multiples of 128 so 36-byte `q8g32s`
        // blocks (4 * 36 = 144 B) and 16-bit dense activations are 16-byte row-aligned.
        "H" | "D" | "Q" | "K" | "V" | "F" | "N" | "W" | "GR" | "IQ" | "IK" => 128,
        "slab_rows" | "selected_slab_rows" | "block_rows" => 64,
        _ => 32,
    }
}

/// Validate a compiled `PreparedCompiledKernel`'s `DispatchLayout` + `ExecutableManifest`
/// by allocating realistic, non-aliasing `TensorInner` buffers for every tensor param
/// and running the production `validate_manifest_obligations_with_scratch` validator.
fn validate_warmup_bind(
    source: &str,
    entry_name: &str,
    bindings: &StagedBindings,
    precision: &PrecisionContract,
    regime: RowRegime,
    prepared: &PreparedCompiledKernel,
    cpu_device: &Arc<DeviceInner>,
    charges: &Charges,
) -> Result<(), String> {
    let layout = prepared.dispatch_layout();
    let manifest = layout
        .manifest
        .as_ref()
        .ok_or_else(|| "DispatchLayout missing ExecutableManifest".to_string())?;
    if manifest.origin_manifests.is_empty() {
        return Err("ExecutableManifest has empty origin_manifests".to_string());
    }

    // Lift once to obtain exact TensorId -> RepresentationId and ValId -> dim/scalar names.
    let ast = parse_module(source).map_err(|e| format!("parse_module: {e:?}"))?;
    let checked = check_module(source, &ast).map_err(|e| format!("check_module: {e:?}"))?;
    let mono = monomorphize_entry(&checked, entry_name, bindings.clone(), precision.clone())
        .map_err(|e| format!("monomorphize_entry: {e:?}"))?;
    let lifted = lift_monomorphized_entry(&mono)
        .map_err(|e| format!("lift_monomorphized_entry: {e:?}"))?;

    let mut repr_by_tensor: HashMap<TensorId, RepresentationId> = HashMap::new();
    for vd in &lifted.program.views {
        if let ViewDecl::Physical { id, view, .. } = vd {
            repr_by_tensor.insert(*id, view.repr);
        }
    }

    let mut val_env: HashMap<ValId, i64> = HashMap::new();
    // 1. Bind scalar parameters by name via `lifted.param_scalars`.
    for param in &mono.entry.schema.parameters {
        if let Some(&vid) = lifted.param_scalars.get(&param.id) {
            let val = default_dim_value(entry_name, &param.name, regime);
            val_env.insert(vid, val);
        }
    }
    // 2. Bind declared symbolic dimensions in exact registration order.
    let mut dim_scalar_vids: Vec<ValId> = lifted
        .program
        .params
        .iter()
        .filter_map(|rp| match rp {
            RegionParam::Scalar(vid, _) if !val_env.contains_key(vid) => Some(*vid),
            _ => None,
        })
        .collect();
    for (dim, vid) in mono.entry.schema.dimensions.iter().zip(dim_scalar_vids.drain(..)) {
        let val = bindings
            .known_dims
            .get(&dim.name)
            .map(|&v| i64::from(v))
            .unwrap_or_else(|| default_dim_value(entry_name, &dim.name, regime));
        val_env.insert(vid, val);
    }
    for vid in dim_scalar_vids {
        val_env.entry(vid).or_insert(64);
    }
    for &vid in &layout.elided_dim_vals {
        val_env.insert(vid, 0);
    }
    for sp in &layout.scalar_params {
        val_env
            .entry(sp.val_id)
            .or_insert_with(|| default_dim_value(entry_name, &sp.name, regime));
    }
    for dp in &layout.explicit_dim_params {
        val_env
            .entry(dp.val_id)
            .or_insert_with(|| default_dim_value(entry_name, &dp.name, regime));
    }

    // Allocate distinct non-aliasing TensorInner buffers for every external tensor param.
    let mut owned_tensors = Vec::with_capacity(layout.tensor_params.len());
    let mut tensor_extents_env: HashMap<(TensorId, usize), i64> = HashMap::new();

    for tp in &layout.tensor_params {
        let repr_id = repr_by_tensor
            .get(&tp.tensor_id)
            .copied()
            .unwrap_or_else(|| repr("f32"));
        let mut extents: Vec<u64> = Vec::with_capacity(tp.extents.len());
        for (ax, expr) in tp.extents.iter().enumerate() {
            let v = eval_sym_simple(expr, &val_env)
                .map_err(|e| format!("extent eval for `{}` axis {ax}: {e}", tp.name))?;
            let ext = u64::try_from(v.max(1)).unwrap_or(1);
            extents.push(ext);
            tensor_extents_env.insert((tp.tensor_id, ax), ext as i64);
        }
        let mut planes = Vec::with_capacity(1 + tp.aux_planes.len());
        planes.push(alloc_zero_tensor(charges, repr_id, &extents)?);
        for aux in &tp.aux_planes {
            planes.push(alloc_zero_tensor(charges, aux.repr, &[64])?);
        }
        owned_tensors.push(planes);
    }

    let mut by_tensor_id: HashMap<TensorId, &Arc<TensorInner>> = HashMap::new();
    let mut by_storage_id: HashMap<StorageId, Vec<&Arc<TensorInner>>> = HashMap::new();
    let mut planes_by_tensor_id: HashMap<TensorId, Vec<&Arc<TensorInner>>> = HashMap::new();
    let mut ordinal_by_tensor_id: HashMap<TensorId, usize> = HashMap::new();

    for (tp, planes) in layout.tensor_params.iter().zip(&owned_tensors) {
        let tensor = &planes[0];
        by_tensor_id.insert(tp.tensor_id, tensor);
        by_storage_id.entry(tp.storage_id).or_default().push(tensor);
        planes_by_tensor_id.insert(tp.tensor_id, planes.iter().collect());
        ordinal_by_tensor_id.insert(tp.tensor_id, tp.buffer_ordinal);
        for (aux, aux_tensor) in tp.aux_planes.iter().zip(&planes[1..]) {
            if let Some(tid) = aux.tensor_id {
                by_tensor_id.insert(tid, aux_tensor);
                ordinal_by_tensor_id.insert(tid, aux.buffer_ordinal);
            }
            if let Some(sid) = aux.storage_id {
                by_storage_id.entry(sid).or_default().push(aux_tensor);
            }
        }
    }

    let bound_tensors = BoundManifestTensors {
        by_tensor_id,
        by_storage_id,
        planes_by_tensor_id,
        ordinal_by_tensor_id,
    };
    let bound_scalars = BoundManifestScalars {
        val_env: &val_env,
        tensor_extents_env: &tensor_extents_env,
    };

    let cache = device_index_cache(cpu_device);
    validate_manifest_obligations_with_scratch(
        manifest,
        &bound_tensors,
        &bound_scalars,
        &layout.scratch_tensor_layouts,
        &cache,
    )
    .map_err(|e| format!("validate_manifest_obligations_with_scratch failed: {e:?}"))
}

// ============================================================================
// Backend Payload & MMA Verification Helpers
// ============================================================================

fn spirv_has_coop_mat_mma(words: &[u32]) -> bool {
    const OP_COOP_MAT_MUL_ADD_KHR: u16 = 4459;
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return false;
    }
    let mut i = 5usize;
    while i < words.len() {
        let w = words[i];
        let count = (w >> 16) as usize;
        let opcode = (w & 0xFFFF) as u16;
        if count == 0 || i + count > words.len() {
            break;
        }
        if opcode == OP_COOP_MAT_MUL_ADD_KHR {
            return true;
        }
        i += count;
    }
    false
}

fn verify_backend_emission_and_mma(
    backend_label: &str,
    backend: BackendName,
    prepared: &PreparedCompiledKernel,
    expects_mma: bool,
) -> Result<(), String> {
    if prepared.lowered_kernels().is_empty() {
        return Err("compiled with zero lowered kernels".into());
    }

    let mut saw_emitted_mma = false;
    for (idx, lk) in prepared.lowered_kernels().iter().enumerate() {
        match backend {
            BackendName::Metal => {
                let ProgramPayload::Text(ref msl) = lk.payload else {
                    return Err(format!("launch #{idx} expected Metal Text payload"));
                };
                if !msl.contains("kernel void") {
                    return Err(format!("launch #{idx} missing MSL `kernel void`"));
                }
                if msl.contains("simdgroup_multiply_accumulate") {
                    saw_emitted_mma = true;
                }
            }
            BackendName::Cuda => {
                let ProgramPayload::Text(ref ptx) = lk.payload else {
                    return Err(format!("launch #{idx} expected CUDA PTX Text payload"));
                };
                if !ptx.contains(".entry ") {
                    return Err(format!("launch #{idx} missing PTX `.entry `"));
                }
                if ptx.contains("mma.sync.aligned") {
                    saw_emitted_mma = true;
                }
            }
            BackendName::Vulkan => {
                let ProgramPayload::SpirvWords(ref words) = lk.payload else {
                    return Err(format!("launch #{idx} expected Vulkan SpirvWords payload"));
                };
                if words.len() < 5 || words[0] != 0x0723_0203 {
                    return Err(format!("launch #{idx} invalid SPIR-V magic header"));
                }
                if spirv_has_coop_mat_mma(words) {
                    saw_emitted_mma = true;
                }
            }
            other => return Err(format!("unexpected backend {other:?}")),
        }
    }

    if expects_mma {
        let has_tile_pipeline = prepared
            .artifact()
            .step_graph()
            .nodes()
            .iter()
            .any(|n| matches!(n, StepNode::Kernel(k) if k.tile_pipeline().is_some()));
        if !has_tile_pipeline {
            return Err(format!(
                "[{backend_label}] prefill contraction did NOT select MatrixUnit MMA (`tile_pipeline().is_none()`)"
            ));
        }
        if !saw_emitted_mma {
            return Err(format!(
                "[{backend_label}] prefill contraction selected TilePipelineSpec but emitted ZERO backend MMA instructions"
            ));
        }
    }

    Ok(())
}

// ============================================================================
// Test Matrix Across All Model / Kernel Families & All 4 Representative GPUs
// ============================================================================

struct KernelGateCase {
    label: &'static str,
    source_file: &'static str,
    entry_name: &'static str,
    bindings: StagedBindings,
    regime: RowRegime,
    expects_mma: bool,
}

fn build_all_model_cases() -> Vec<KernelGateCase> {
    vec![
        // --- 1. Dense Transformer MLP, Projections & Norm/Residual ---
        KernelGateCase {
            label: "dense/project_rows[q8g32s,f16]/decode",
            source_file: "dense.seismic",
            entry_name: "project_rows",
            bindings: bindings_project_rows("f16", "q8g32s", "f16"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "dense/project_rows[q8g32s,f16]/prefill",
            source_file: "dense.seismic",
            entry_name: "project_rows",
            bindings: bindings_project_rows("f16", "q8g32s", "f16"),
            regime: RowRegime::Prefill,
            expects_mma: true,
        },
        KernelGateCase {
            label: "dense/project_rows[nvfp4,bf16]/prefill",
            source_file: "dense.seismic",
            entry_name: "project_rows",
            bindings: bindings_project_rows("bf16", "nvfp4g16@rows32", "bf16"),
            regime: RowRegime::Prefill,
            expects_mma: true,
        },
        KernelGateCase {
            label: "mlp/dense_expand[q8g32s,f16]/decode",
            source_file: "feed_forward.seismic",
            entry_name: "dense_expand",
            bindings: bindings_dense_expand("f16", "q8g32s"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "mlp/dense_expand[q8g32s,f16]/prefill",
            source_file: "feed_forward.seismic",
            entry_name: "dense_expand",
            bindings: bindings_dense_expand("f16", "q8g32s"),
            regime: RowRegime::Prefill,
            expects_mma: true,
        },
        KernelGateCase {
            label: "mlp/dense_output[q8g32s,f16]/decode",
            source_file: "feed_forward.seismic",
            entry_name: "dense_output",
            bindings: bindings_dense_output("f16", "q8g32s"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "mlp/dense_output[q8g32s,f16]/prefill",
            source_file: "feed_forward.seismic",
            entry_name: "dense_output",
            bindings: bindings_dense_output("f16", "q8g32s"),
            regime: RowRegime::Prefill,
            expects_mma: true,
        },
        KernelGateCase {
            label: "residual/post_norm_residual/decode",
            source_file: "residual.seismic",
            entry_name: "post_norm_residual",
            bindings: bindings_post_norm_residual(),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        // --- 2. Attention & KV/Paged Attention ---
        KernelGateCase {
            label: "attention/attention_project[q8g32s,f16]/decode",
            source_file: "attention.seismic",
            entry_name: "attention_project",
            bindings: bindings_attention_project("f16", "q8g32s"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "attention/attention_project[q8g32s,f16]/prefill",
            source_file: "attention.seismic",
            entry_name: "attention_project",
            bindings: bindings_attention_project("f16", "q8g32s"),
            regime: RowRegime::Prefill,
            expects_mma: true,
        },
        KernelGateCase {
            label: "attention/attention_output[q8g32s,f16]/decode",
            source_file: "attention.seismic",
            entry_name: "attention_output",
            bindings: bindings_attention_output("f16", "q8g32s"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "attention/attention_output[q8g32s,f16]/prefill",
            source_file: "attention.seismic",
            entry_name: "attention_output",
            bindings: bindings_attention_output("f16", "q8g32s"),
            regime: RowRegime::Prefill,
            expects_mma: true,
        },
        KernelGateCase {
            label: "attention/attention_kv[f16]/decode",
            source_file: "attention.seismic",
            entry_name: "attention_kv",
            bindings: bindings_attention_kv("f16"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "attention/attention_kv[f16]/prefill",
            source_file: "attention.seismic",
            entry_name: "attention_kv",
            bindings: bindings_attention_kv("f16"),
            regime: RowRegime::Prefill,
            expects_mma: false,
        },
        // --- 3. Hybrid Short-Conv ---
        KernelGateCase {
            label: "short_conv/short_conv_project[q8g32s,f16]/decode",
            source_file: "short_conv.seismic",
            entry_name: "short_conv_project",
            bindings: bindings_short_conv_project("f16", "q8g32s"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "short_conv/short_conv_project[q8g32s,f16]/prefill",
            source_file: "short_conv.seismic",
            entry_name: "short_conv_project",
            bindings: bindings_short_conv_project("f16", "q8g32s"),
            regime: RowRegime::Prefill,
            expects_mma: true,
        },
        KernelGateCase {
            label: "short_conv/short_conv_rows[f16]/decode",
            source_file: "short_conv.seismic",
            entry_name: "short_conv_rows",
            bindings: bindings_short_conv_rows("f16"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        // --- 4. Gated DeltaNet / Recurrent Linear Attention ---
        KernelGateCase {
            label: "recurrent/gated_delta_project[q8g32s,bf16]/decode",
            source_file: "recurrent.seismic",
            entry_name: "gated_delta_project",
            bindings: bindings_gated_delta_project("bf16", "q8g32s"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "recurrent/gated_delta_project[q8g32s,bf16]/prefill",
            source_file: "recurrent.seismic",
            entry_name: "gated_delta_project",
            bindings: bindings_gated_delta_project("bf16", "q8g32s"),
            regime: RowRegime::Prefill,
            expects_mma: true,
        },
        KernelGateCase {
            label: "recurrent/gated_delta[bf16]/decode",
            source_file: "recurrent.seismic",
            entry_name: "gated_delta",
            bindings: bindings_gated_delta("bf16"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        // --- 5. Routed MoE Dispatch / Expert / Combine ---
        KernelGateCase {
            label: "moe/routed_route/decode",
            source_file: "routed.seismic",
            entry_name: "routed_route",
            bindings: bindings_routed_route(),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "moe/routed_expand[q8g32s,bf16]/decode",
            source_file: "routed.seismic",
            entry_name: "routed_expand",
            bindings: bindings_routed_expand("bf16", "q8g32s"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "moe/routed_output[q8g32s,bf16]/decode",
            source_file: "routed.seismic",
            entry_name: "routed_output",
            bindings: bindings_routed_output("bf16", "q8g32s"),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "moe/routed_experts[q8g32s,bf16]/prefill",
            source_file: "routed.seismic",
            entry_name: "routed_experts",
            bindings: bindings_routed_experts("bf16", "q8g32s"),
            regime: RowRegime::Prefill,
            expects_mma: false,
        },
        // --- 6. N-gram / Engram ---
        KernelGateCase {
            label: "ngram/ngram_rows/decode",
            source_file: "ngram.seismic",
            entry_name: "ngram_rows",
            bindings: bindings_ngram_rows(),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "ngram/ngram_gate/decode",
            source_file: "ngram.seismic",
            entry_name: "ngram_gate",
            bindings: bindings_ngram_gate(),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
        KernelGateCase {
            label: "ngram/ngram_inject/decode",
            source_file: "ngram.seismic",
            entry_name: "ngram_inject",
            bindings: bindings_ngram_inject(),
            regime: RowRegime::Decode,
            expects_mma: false,
        },
    ]
}

#[test]
fn all_models_offline_compile_mma_and_warmup_bind_across_all_gpus() {
    let devices: Vec<(&str, BackendName, DeviceSpec)> = vec![
        ("metal-apple8", BackendName::Metal, metal_apple8_device_spec()),
        ("vulkan-rdna3", BackendName::Vulkan, vulkan_rdna3_device_spec()),
        ("cuda-sm86", BackendName::Cuda, cuda_device_spec(86)),
        ("cuda-sm120", BackendName::Cuda, cuda_device_spec(120)),
    ];

    let cases = build_all_model_cases();
    let mut sources: BTreeMap<&'static str, String> = BTreeMap::new();
    for c in &cases {
        sources
            .entry(c.source_file)
            .or_insert_with(|| read_kernel(c.source_file));
    }

    let precision = PrecisionContract::default_fidelity_margin();
    let (cpu_device, charges) = open_cpu_device();

    let mut failures: Vec<String> = Vec::new();
    let mut passed = 0usize;

    for (dev_label, backend, dev_spec) in &devices {
        for case in &cases {
            let src = &sources[case.source_file];
            let compiled = compile_for_device_with_regime(
                src,
                case.entry_name,
                &case.bindings,
                precision.clone(),
                dev_spec,
                case.regime,
            );
            let prepared = match compiled {
                Ok(p) => p,
                Err(e) => {
                    failures.push(format!("[{dev_label}][{}][COMPILE] {e}", case.label));
                    continue;
                }
            };

            if let Err(e) =
                verify_backend_emission_and_mma(dev_label, *backend, &prepared, case.expects_mma)
            {
                failures.push(format!("[{dev_label}][{}][EMIT/MMA] {e}", case.label));
                continue;
            }

            if let Err(e) = validate_warmup_bind(
                src,
                case.entry_name,
                &case.bindings,
                &precision,
                case.regime,
                &prepared,
                &cpu_device,
                &charges,
            ) {
                failures.push(format!("[{dev_label}][{}][BIND] {e}", case.label));
                continue;
            }

            passed += 1;
        }
    }

    let total = devices.len() * cases.len();
    eprintln!(
        "all_models_offline_compile_mma_bind_gate: {passed}/{total} passed, {} failed",
        failures.len()
    );
    for f in &failures {
        eprintln!("  FAIL: {f}");
    }

    assert!(
        failures.is_empty(),
        "Offline gate failed ({} / {total} failures):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
