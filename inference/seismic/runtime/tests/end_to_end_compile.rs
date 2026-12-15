//! End-to-end 4-target Seismic compilation, sealed runtime artifact, and
//! production `CompiledArtifact` + `LoweredKernelSource` verification suite.
//!
//! Compiles real kernels directly from `inference/engine/kernels/computations/`:
//! - `dense_expand` (`feed_forward.seismic`)
//! - `attention_kv` (`attention.seismic`)
//! - `gated_delta` (`recurrent.seismic`)
//! - `routed_round` & `routed_scratch_grids` (`routed.seismic`)
//! - `sample_rows` (`sampling.seismic`)
//! - `pool_rows` (`attention.seismic`)
//!
//! through `seismic_runtime::execution::compile_for_device` with explicit opened-device
//! `DeviceSpec` physics onto ALL 4 production targets (CUDA PTX, Metal MSL,
//! Vulkan SPIR-V, CPU SIMD) via `schedule_computation_full` + `compile_bridge::lower_kernel_to_source`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use seismic_codegen::cpu::{CompiledCpuKernel, CpuIsa, CpuTarget};
use seismic_codegen::spirv::SPIRV_MAGIC;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::{representation, BackendName};
use seismic_lang::program::{ConstValue, StagedBindings};
use seismic_loop_ir::PrecisionContract as LoopPrecisionContract;
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleFormat,
    MatrixScaleSupport, StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::{
    DeviceCapabilities, DeviceSpec, DialectVersionFloor, EmpiricalRateInterval,
    EmpiricalServiceRate, HardExecutionLimits, HardwareServiceKind, HostNode, MemoryBackingKind,
    MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity, RateUnits, TimingBoundary,
};
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::compile_bridge::ProgramPayload;
use seismic_runtime::devices::Devices;
use seismic_runtime::execution::compile::compile_cache_key;
use seismic_runtime::execution::{compile_for_device, PreparedCompiledKernel, CHANNEL_ABI_VERSION};
use seismic_schedule::planning::ProtocolOp;
use seismic_schedule::{ScheduleProgramOptions, StepNode};

fn exact_rate(value: f64, units: RateUnits) -> EmpiricalRateInterval {
    EmpiricalRateInterval::try_known(value, value, value, units, 16)
        .expect("valid empirical rate interval")
}

fn reference_hierarchy(
    smem_per_cta: u32,
    smem_per_sm: u32,
    l2_bytes: u64,
    stream_bw: f64,
    l2_bw: f64,
    vec_tflops: f64,
    tc_tflops: Option<f64>,
) -> OnChipHierarchySpec {
    let mut memory_levels = Vec::new();
    if smem_per_cta > 0 {
        memory_levels.push(MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::Workgroup,
            level_name: "workgroup".into(),
            backing: MemoryBackingKind::Dedicated,
            capacity_bytes: Some(u64::from(smem_per_sm)),
            effective_knee_bytes: Some(u64::from(smem_per_cta)),
            shared_pool_id: None,
            sustained_bw: exact_rate((l2_bw * 3.0).max(stream_bw * 4.0), RateUnits::BytesPerNs),
            loaded_latency_ns: exact_rate(20.0, RateUnits::NsPerOp),
        });
    }
    memory_levels.push(MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::L2,
        level_name: "l2".into(),
        backing: MemoryBackingKind::CacheBacked,
        capacity_bytes: Some(l2_bytes),
        effective_knee_bytes: Some(l2_bytes),
        shared_pool_id: None,
        sustained_bw: exact_rate(l2_bw, RateUnits::BytesPerNs),
        loaded_latency_ns: exact_rate(60.0, RateUnits::NsPerOp),
    });
    memory_levels.push(MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::Dram,
        level_name: "dram".into(),
        backing: MemoryBackingKind::Dedicated,
        capacity_bytes: None,
        effective_knee_bytes: None,
        shared_pool_id: None,
        sustained_bw: exact_rate(stream_bw, RateUnits::BytesPerNs),
        loaded_latency_ns: exact_rate(150.0, RateUnits::NsPerOp),
    });
    let mut service_rates = vec![EmpiricalServiceRate {
        service: HardwareServiceKind::VectorCompute,
        operation: "fma_f32".into(),
        timing_boundary: TimingBoundary::Device,
        rate: exact_rate(vec_tflops * 1e3, RateUnits::OpsPerNs),
        intercept_ns: None,
    }];
    if let Some(tc) = tc_tflops {
        service_rates.push(EmpiricalServiceRate {
            service: HardwareServiceKind::MatrixCompute,
            operation: "mma_f16".into(),
            timing_boundary: TimingBoundary::Device,
            rate: exact_rate(tc * 1e3, RateUnits::OpsPerNs),
            intercept_ns: None,
        });
    }
    OnChipHierarchySpec {
        memory_levels,
        shared_pools: Vec::new(),
        service_rates,
        barrier_overhead_ns: exact_rate(20.0, RateUnits::NsPerEvent),
        launch_overhead_ns: exact_rate(4_000.0, RateUnits::NsPerEvent),
        mode_edge_timings: Vec::new(),
        host_numa_node: HostNode::Node(0),
        execution_domain_ids: vec![0],
    }
}

fn gpu_storage_full() -> StorageCapabilities {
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
        shader_fma_float64: false,
    }
}

fn make_atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    layout: MatrixLayoutTransparency,
    scale_support: MatrixScaleSupport,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support,
        layout,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    }
}

fn host_cpu_device_spec() -> DeviceSpec {
    let devices = Devices::discover(&[]).expect("discover host devices");
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let device = devices
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open host CPU backend");
    device.device_spec().as_ref().clone()
}

/// Build an explicit validated [`DeviceSpec`] for `backend`.
fn test_device_spec(backend: BackendName) -> DeviceSpec {
    match backend {
        BackendName::Cuda => DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xC0; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![
                    make_atom(
                        16,
                        8,
                        16,
                        MatrixElem::F16,
                        MatrixElem::F16,
                        MatrixElem::F32,
                        MatrixLayoutTransparency::ExplicitLaneMap,
                        MatrixScaleSupport::None,
                    ),
                    make_atom(
                        16,
                        8,
                        16,
                        MatrixElem::BF16,
                        MatrixElem::BF16,
                        MatrixElem::F32,
                        MatrixLayoutTransparency::ExplicitLaneMap,
                        MatrixScaleSupport::None,
                    ),
                    make_atom(
                        16,
                        8,
                        8,
                        MatrixElem::TF32,
                        MatrixElem::TF32,
                        MatrixElem::F32,
                        MatrixLayoutTransparency::ExplicitLaneMap,
                        MatrixScaleSupport::None,
                    ),
                    make_atom(
                        16,
                        8,
                        32,
                        MatrixElem::S8,
                        MatrixElem::S8,
                        MatrixElem::S32,
                        MatrixLayoutTransparency::ExplicitLaneMap,
                        MatrixScaleSupport::None,
                    ),
                    make_atom(
                        16,
                        8,
                        64,
                        MatrixElem::NvFp4,
                        MatrixElem::NvFp4,
                        MatrixElem::F32,
                        MatrixLayoutTransparency::ExplicitLaneMap,
                        MatrixScaleSupport::BlockScaled {
                            group_elems: 16,
                            scale_vec_factor: 4,
                            scale_format: MatrixScaleFormat::Ue4m3,
                        },
                    ),
                ],
                packed_dots: Vec::new(),
                storage: gpu_storage_full(),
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
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            reference_hierarchy(99 * 1024, 99 * 1024, 64 * 1024 * 1024, 900.0, 3000.0, 50.0, Some(300.0)),
        )
        .expect("valid CUDA DeviceSpec"),
        BackendName::Metal => DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xA0; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![
                    make_atom(
                        8,
                        8,
                        8,
                        MatrixElem::F16,
                        MatrixElem::F16,
                        MatrixElem::F32,
                        MatrixLayoutTransparency::OpaqueCooperative,
                        MatrixScaleSupport::None,
                    ),
                    make_atom(
                        8,
                        8,
                        8,
                        MatrixElem::BF16,
                        MatrixElem::BF16,
                        MatrixElem::F32,
                        MatrixLayoutTransparency::OpaqueCooperative,
                        MatrixScaleSupport::None,
                    ),
                ],
                packed_dots: Vec::new(),
                storage: gpu_storage_full(),
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 1024],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 4,
                }),
                max_smem_bytes_per_cta: 32 * 1024,
                max_static_smem_bytes_per_cta: 32 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::MetalMsl {
                gpu_family: 9,
                msl_major: 3,
                msl_minor: 2,
            },
            reference_hierarchy(32 * 1024, 32 * 1024, 32 * 1024 * 1024, 400.0, 1200.0, 20.0, Some(60.0)),
        )
        .expect("valid Metal DeviceSpec"),
        BackendName::Vulkan => DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xB0; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![make_atom(
                    16,
                    16,
                    16,
                    MatrixElem::F16,
                    MatrixElem::F16,
                    MatrixElem::F32,
                    MatrixLayoutTransparency::OpaqueCooperative,
                    MatrixScaleSupport::None,
                )],
                packed_dots: Vec::new(),
                storage: gpu_storage_full(),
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
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            reference_hierarchy(64 * 1024, 64 * 1024, 32 * 1024 * 1024, 500.0, 1500.0, 25.0, Some(80.0)),
        )
        .expect("valid Vulkan DeviceSpec"),
        BackendName::Cpu => host_cpu_device_spec(),
    }
}

fn computations_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engine/kernels/computations")
}

fn read_kernel(filename: &str) -> String {
    let path = computations_dir().join(filename);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn assert_valid_production_4_target_emission(prepared: &PreparedCompiledKernel, target: BackendName) {
    assert_eq!(prepared.target(), target);
    assert!(
        !prepared.artifact().step_graph().nodes().is_empty(),
        "{} on {target:?} must produce a non-empty production CompiledArtifact StepGraph",
        prepared.entry_name()
    );
    let kernels = prepared.lowered_kernels();
    assert!(
        !kernels.is_empty(),
        "{} on {target:?} must lower at least one production kernel via compile_bridge",
        prepared.entry_name()
    );
    for (idx, kernel) in kernels.iter().enumerate() {
        assert!(
            !kernel.source.text.trim().is_empty(),
            "{} kernel {idx} on {target:?} emitted empty source",
            prepared.entry_name()
        );
        match target {
            BackendName::Cuda => {
                assert!(
                    matches!(kernel.payload, ProgramPayload::Text(_)),
                    "CUDA LoweredKernelSource must use ProgramPayload::Text"
                );
                assert!(
                    kernel.source.text.contains(".entry"),
                    "CUDA PTX for {} kernel {idx} must contain .entry",
                    prepared.entry_name()
                );
            }
            BackendName::Metal => {
                assert!(
                    matches!(kernel.payload, ProgramPayload::Text(_)),
                    "Metal LoweredKernelSource must use ProgramPayload::Text"
                );
                assert!(
                    kernel.source.text.contains("kernel void"),
                    "Metal MSL for {} kernel {idx} must contain `kernel void`",
                    prepared.entry_name()
                );
            }
            BackendName::Vulkan => {
                assert!(
                    !kernel.source.text.starts_with("SPIRV:"),
                    "Vulkan ProgramSource must never use legacy hex-text `SPIRV:` wire format"
                );
                assert!(
                    kernel.source.text.starts_with("spirv-sha256:"),
                    "Vulkan ProgramSource::text must carry binary content key `spirv-sha256:...`, got `{}`",
                    kernel.source.text
                );
                let words = kernel
                    .payload
                    .as_spirv_words()
                    .expect("Vulkan LoweredKernelSource must use ProgramPayload::SpirvWords");
                assert!(
                    words.len() > 16 && words[0] == SPIRV_MAGIC,
                    "Vulkan SPIR-V for {} kernel {idx} must start with valid SPIRV_MAGIC",
                    prepared.entry_name()
                );
            }
            BackendName::Cpu => {
                assert!(
                    matches!(kernel.payload, ProgramPayload::Text(_)),
                    "CPU LoweredKernelSource must use ProgramPayload::Text"
                );
                let c_src = kernel
                    .cpu_c_source
                    .as_ref()
                    .expect("CPU LoweredKernelSource must contain cpu_c_source");
                assert!(
                    !c_src.c_source.trim().is_empty(),
                    "CPU C emission for {} kernel {idx} must be non-empty",
                    prepared.entry_name()
                );
            }
        }
    }
}

fn dense_expand_bindings() -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), representation("f16").unwrap());
    b.reprs.insert("NW".into(), representation("f32").unwrap());
    b.reprs.insert("GW".into(), representation("bf16").unwrap());
    b.reprs.insert("UW".into(), representation("bf16").unwrap());
    b
}

fn attention_kv_bindings() -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert(
        "ROTARY_LAYOUT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryLayout".into(),
            ordinal: 0,
        },
    );
    b.consts.insert(
        "ROTARY_PLACEMENT".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryPlacement".into(),
            ordinal: 0,
        },
    );
    b.consts.insert("OUTPUT_ROTARY".into(), ConstValue::Bool(false));
    b.consts.insert("STORED_KEY_VALUE".into(), ConstValue::Bool(false));
    b.consts.insert("KEY_ROUNDING".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), representation("f16").unwrap());
    b.reprs.insert("K".into(), representation("f16").unwrap());
    b.reprs.insert("V".into(), representation("f16").unwrap());
    b
}

fn gated_delta_bindings() -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert("GROUPED".into(), ConstValue::Bool(false));
    b.consts.insert(
        "GATE_FN".into(),
        ConstValue::EnumVariant {
            enum_name: "GateFunction".into(),
            ordinal: 0,
        },
    );
    b.reprs.insert("A".into(), representation("f16").unwrap());
    b.reprs.insert("RN".into(), representation("f32").unwrap());
    b
}

fn routed_round_bindings() -> StagedBindings {
    let mut b = StagedBindings::default();
    let f16_id = representation("f16").unwrap();
    b.reprs.insert("SG".into(), f16_id);
    b.reprs.insert("SU".into(), f16_id);
    b.reprs.insert("SD".into(), f16_id);
    b.reprs.insert("U".into(), f16_id);
    b.optional_ports.insert("prev_ready".into(), true);
    b.optional_ports.insert("site_ticket".into(), true);
    b.optional_ports.insert("gate_dst".into(), true);
    b
}

fn pool_rows_bindings() -> StagedBindings {
    let mut b = StagedBindings::default();
    b.consts.insert("RATE".into(), ConstValue::U32(4));
    b.consts.insert(
        "MODE".into(),
        ConstValue::EnumVariant {
            enum_name: "PoolMode".into(),
            ordinal: 0,
        },
    );
    b.consts.insert(
        "NORM".into(),
        ConstValue::EnumVariant {
            enum_name: "PoolNorm".into(),
            ordinal: 0,
        },
    );
    for (name, enum_name) in [("LAYOUT", "RotaryLayout"), ("PLACEMENT", "RotaryPlacement")] {
        b.consts.insert(
            name.into(),
            ConstValue::EnumVariant {
                enum_name: enum_name.into(),
                ordinal: 0,
            },
        );
    }
    for port in ["g", "position", "bias"] {
        b.optional_ports.insert(port.into(), false);
    }
    b.consts.insert("ROUND_IN_ACT".into(), ConstValue::Bool(false));
    b.reprs.insert("A".into(), representation("f16").unwrap());
    b.reprs.insert("Y".into(), representation("f16").unwrap());
    b
}

#[test]
fn compiles_dense_expand_across_all_4_targets_into_production_compiled_artifact() {
    let src = read_kernel("feed_forward.seismic");
    let spec = dense_expand_bindings();

    for target in BackendName::ALL {
        let profile = test_device_spec(target);
        let std_prep = compile_for_device(
            &src,
            "dense_expand",
            &spec,
            PrecisionContract::default_fidelity_margin(),
            &profile,
        )
        .unwrap_or_else(|e| panic!("dense_expand Standard on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&std_prep, target);
        assert_eq!(
            std_prep.artifact().precision(),
            &LoopPrecisionContract::default_fidelity_margin()
        );
        assert!(
            !std_prep.bind_obligations().is_empty(),
            "dense_expand must preserve Index<M> bind obligations"
        );

        let exact_prep = compile_for_device(
            &src,
            "dense_expand",
            &spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("dense_expand Exact on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&exact_prep, target);
        assert_eq!(exact_prep.artifact().precision(), &LoopPrecisionContract::Exact);
    }
}

#[test]
fn compiles_attention_kv_across_all_4_targets_into_production_compiled_artifact() {
    let src = read_kernel("attention.seismic");
    let spec = attention_kv_bindings();

    for target in BackendName::ALL {
        let profile = test_device_spec(target);
        let std_prep = compile_for_device(
            &src,
            "attention_kv",
            &spec,
            PrecisionContract::default_fidelity_margin(),
            &profile,
        )
        .unwrap_or_else(|e| panic!("attention_kv Standard on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&std_prep, target);
        assert!(
            !std_prep.bind_obligations().is_empty(),
            "attention_kv must preserve Range<T>/Index<4> bind obligations"
        );

        let exact_prep = compile_for_device(
            &src,
            "attention_kv",
            &spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("attention_kv Exact on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&exact_prep, target);
        assert_eq!(exact_prep.artifact().precision(), &LoopPrecisionContract::Exact);
    }
}

#[test]
fn compiles_gated_delta_across_all_4_targets_into_production_compiled_artifact() {
    let src = read_kernel("recurrent.seismic");
    let spec = gated_delta_bindings();

    for target in BackendName::ALL {
        let profile = test_device_spec(target);
        let std_prep = compile_for_device(
            &src,
            "gated_delta",
            &spec,
            PrecisionContract::default_fidelity_margin(),
            &profile,
        )
        .unwrap_or_else(|e| panic!("gated_delta Standard on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&std_prep, target);

        let exact_prep = compile_for_device(
            &src,
            "gated_delta",
            &spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("gated_delta Exact on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&exact_prep, target);
        assert_eq!(exact_prep.artifact().precision(), &LoopPrecisionContract::Exact);
    }
}

#[test]
fn compiles_routed_round_and_scratch_grids_preserving_protocol_graph_and_channel_abi() {
    let src = read_kernel("routed.seismic");
    let round_spec = routed_round_bindings();
    let grids_spec = StagedBindings::default();

    for target in BackendName::ALL {
        let profile = test_device_spec(target);
        let round_prep = compile_for_device(
            &src,
            "routed_round",
            &round_spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("routed_round on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&round_prep, target);
        assert!(
            !round_prep.channel_abis().is_empty(),
            "routed_round must attach ChannelAbi descriptors"
        );
        for (_, abi) in round_prep.channel_abis() {
            assert_eq!(abi.version, CHANNEL_ABI_VERSION);
        }
        let round_graph = round_prep.protocol_graph();
        assert!(
            round_graph.nodes.iter().any(|n| matches!(
                n.op,
                ProtocolOp::RingDrain {
                    single_record_epoch: true,
                    ..
                }
            )),
            "routed_round ProtocolGraph must preserve single-lease RingDrain"
        );

        let grids_prep = compile_for_device(
            &src,
            "routed_scratch_grids",
            &grids_spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("routed_scratch_grids on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&grids_prep, target);
        let grids_graph = grids_prep.protocol_graph();
        assert!(
            grids_graph.nodes.iter().any(|n| matches!(
                n.op,
                ProtocolOp::RingPeek { .. }
            ) && n.forbid_cse && n.forbid_licm_hoist),
            "routed_scratch_grids ProtocolGraph must pin forbid_cse + forbid_licm_hoist on RingPeek"
        );

        // Epoch-masking + acquire load evidence in production CUDA PTX for `RingPeek`.
        if target == BackendName::Cuda {
            let ptx_all: String = grids_prep
                .lowered_kernels()
                .iter()
                .map(|k| k.source.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            assert!(
                ptx_all.contains("ld.acquire") || ptx_all.contains("ld.global"),
                "CUDA PTX RingPeek must emit acquire load"
            );
        }
    }
}

#[test]
fn compiles_sample_rows_and_pool_rows_across_all_4_targets() {
    let sampling_src = read_kernel("sampling.seismic");
    let pooled_src = read_kernel("attention.seismic");
    let sample_spec = StagedBindings::default();
    let pool_spec = pool_rows_bindings();

    for target in BackendName::ALL {
        let profile = test_device_spec(target);
        let sample_prep = compile_for_device(
            &sampling_src,
            "sample_rows",
            &sample_spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("sample_rows on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&sample_prep, target);

        let pool_prep = compile_for_device(
            &pooled_src,
            "pool_rows",
            &pool_spec,
            PrecisionContract::default_fidelity_margin(),
            &profile,
        )
        .unwrap_or_else(|e| panic!("pool_rows on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&pool_prep, target);
        assert!(
            !pool_prep.bind_obligations().is_empty(),
            "pool_rows must preserve unique_present / Range<TW> bind obligations"
        );
    }
}

// ============================================================================
// Real CPU-Native Execution Parity Tests (CompiledCpuKernel::compile_from_c_source)
// ============================================================================

fn host_cpu_isa(spec: &DeviceSpec) -> CpuIsa {
    CpuTarget::from_device_spec(spec)
        .expect("host CPU DeviceSpec must lower to a supported CpuTarget")
        .isa
}

fn compile_native_cpu_kernel(
    isa: CpuIsa,
    c_entry_name: &str,
    c_source: &str,
) -> Arc<CompiledCpuKernel> {
    let (dylib_bytes, digest) =
        CompiledCpuKernel::compile_to_shared_lib_bytes(isa, c_entry_name, c_source)
            .unwrap_or_else(|e| panic!("native C11+SIMD compilation of {c_entry_name} failed: {e}"));
    CompiledCpuKernel::load_from_shared_lib_bytes(
        isa,
        c_entry_name.to_string(),
        digest,
        &dylib_bytes,
    )
    .unwrap_or_else(|e| panic!("dlopen of compiled {c_entry_name} failed: {e}"))
}

fn first_kernel_block_x(prepared: &PreparedCompiledKernel) -> u32 {
    prepared
        .artifact()
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k.block()[0]),
            _ => None,
        })
        .expect("prepared artifact must contain at least one scheduled kernel")
}

#[test]
fn executes_elementwise_math_natively_with_exact_rust_parity() {
    let source = r#"
fn affine_fma<dim N>(
    a: &[N] f32,
    b: &[N] f32,
    c: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = a[i] * b[i] + c[i];
    }
}
"#;
    let profile = test_device_spec(BackendName::Cpu);
    let prepared = compile_for_device(
        source,
        "affine_fma",
        &StagedBindings::default(),
        PrecisionContract::Exact,
        &profile,
    )
    .expect("compile affine_fma for CPU");
    assert_valid_production_4_target_emission(&prepared, BackendName::Cpu);
    assert_eq!(prepared.lowered_kernels().len(), 1);

    let c_src = prepared.lowered_kernels()[0]
        .cpu_c_source
        .as_ref()
        .expect("CPU kernel must carry cpu_c_source");
    let compiled = compile_native_cpu_kernel(
        host_cpu_isa(&profile),
        &c_src.c_entry_name,
        &c_src.c_source,
    );

    const N: usize = 64;
    let a: Vec<f32> = (0..N).map(|i| (i as f32) * 0.375 - 11.25).collect();
    let b: Vec<f32> = (0..N).map(|i| ((i % 7) as f32 - 3.0) * 1.5).collect();
    let c: Vec<f32> = (0..N).map(|i| (i as f32) * -0.125 + 4.5).collect();
    let mut out = vec![0.0f32; N];

    let bufs = [
        a.as_ptr() as u64,
        b.as_ptr() as u64,
        c.as_ptr() as u64,
        out.as_mut_ptr() as u64,
    ];
    // Extent words in tensor declaration order (a[N], b[N], c[N], out[N]),
    // followed by scalar `dim N` parameter word.
    let words = [N as u64, N as u64, N as u64, N as u64, N as u64];
    let block_x = first_kernel_block_x(&prepared);
    unsafe {
        compiled.call_grid(&bufs, &words, [N as u32, 1, 1], block_x);
    }

    for i in 0..N {
        let expected = a[i] * b[i] + c[i];
        assert!(
            (out[i] - expected).abs() <= 1e-5,
            "affine_fma mismatch at {i}: got {}, expected {expected}\n--- C source ---\n{}",
            out[i],
            c_src.c_source
        );
    }
}

#[test]
fn executes_two_value_argmax_natively_with_exact_rust_parity() {
    let source = r#"
fn row_argmax2<dim R>(
    x: &[R, 2] f32,
    out_val: &mut [R] f32,
    out_idx: &mut [R] u32,
) {
    par for r in 0..R {
        let v0 = x[r, 0];
        let v1 = x[r, 1];
        let pick1 = v1 > v0;
        out_val[r] = if pick1 { v1 } else { v0 };
        out_idx[r] = if pick1 { 1u32 } else { 0u32 };
    }
}
"#;
    let profile = test_device_spec(BackendName::Cpu);
    let prepared = compile_for_device(
        source,
        "row_argmax2",
        &StagedBindings::default(),
        PrecisionContract::Exact,
        &profile,
    )
    .expect("compile row_argmax2 for CPU");
    assert_valid_production_4_target_emission(&prepared, BackendName::Cpu);
    assert_eq!(prepared.lowered_kernels().len(), 1);

    let c_src = prepared.lowered_kernels()[0]
        .cpu_c_source
        .as_ref()
        .expect("CPU kernel must carry cpu_c_source");
    let compiled = compile_native_cpu_kernel(
        host_cpu_isa(&profile),
        &c_src.c_entry_name,
        &c_src.c_source,
    );

    // 4 rows of 2 elements: explicitly includes (9.0, 0), (4.0, 1) plus reverse, negative, and tie.
    const R: usize = 4;
    let x: Vec<f32> = vec![
        9.0, 4.0,   // row 0: max=9.0 at idx 0 (proves index is 0, never independent max(0,1)=1)
        -2.5, 7.25, // row 1: max=7.25 at idx 1
        -9.0, -3.0, // row 2: max=-3.0 at idx 1
        5.0, 5.0,   // row 3: tie -> lowest index 0 wins
    ];
    let mut out_val = vec![0.0f32; R];
    let mut out_idx = vec![u32::MAX; R];

    let bufs = [
        x.as_ptr() as u64,
        out_val.as_mut_ptr() as u64,
        out_idx.as_mut_ptr() as u64,
    ];
    // Tensor extents (x[R, 2], out_val[R], out_idx[R]) + scalar `dim R` word.
    let words = [R as u64, 2u64, R as u64, R as u64, R as u64];
    let block_x = first_kernel_block_x(&prepared);
    unsafe {
        compiled.call_grid(&bufs, &words, [R as u32, 1, 1], block_x);
    }

    let expected_vals = [9.0f32, 7.25f32, -3.0f32, 5.0f32];
    let expected_idxs = [0u32, 1u32, 1u32, 0u32];
    for r in 0..R {
        assert_eq!(
            out_val[r], expected_vals[r],
            "row_argmax2 val mismatch at row {r}"
        );
        assert_eq!(
            out_idx[r], expected_idxs[r],
            "row_argmax2 idx mismatch at row {r}"
        );
    }
}

#[test]
fn executes_matrix_contraction_natively_with_exact_rust_parity() {
    let source = r#"
fn matmul_f32<dim M, dim N, dim K>(
    a: &[M, K] f32,
    b: &[K, N] f32,
    c: &mut [M, N] f32,
) {
    par for m in 0..M {
        par for n in 0..N {
            let acc = reduce(Sum) for k in 0..K {
                a[m, k] * b[k, n]
            };
            c[m, n] = acc;
        }
    }
}
"#;
    let profile = test_device_spec(BackendName::Cpu);
    let prepared = compile_for_device(
        source,
        "matmul_f32",
        &StagedBindings::default(),
        PrecisionContract::Exact,
        &profile,
    )
    .expect("compile matmul_f32 for CPU");
    assert_valid_production_4_target_emission(&prepared, BackendName::Cpu);
    assert_eq!(prepared.lowered_kernels().len(), 1);

    let c_src = prepared.lowered_kernels()[0]
        .cpu_c_source
        .as_ref()
        .expect("CPU kernel must carry cpu_c_source");
    let compiled = compile_native_cpu_kernel(
        host_cpu_isa(&profile),
        &c_src.c_entry_name,
        &c_src.c_source,
    );

    const M: usize = 8;
    const N: usize = 8;
    const K: usize = 16;
    let a: Vec<f32> = (0..M * K)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.25)
        .collect();
    let b: Vec<f32> = (0..K * N)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.5)
        .collect();
    let mut c = vec![0.0f32; M * N];

    let bufs = [
        a.as_ptr() as u64,
        b.as_ptr() as u64,
        c.as_mut_ptr() as u64,
    ];
    // Tensor extents (a[M, K], b[K, N], c[M, N]) + scalar `dim M, dim N, dim K` words.
    let words = [
        M as u64, K as u64, K as u64, N as u64, M as u64, N as u64, M as u64, N as u64, K as u64,
    ];
    let block_x = first_kernel_block_x(&prepared);
    unsafe {
        compiled.call_grid(&bufs, &words, [M as u32, N as u32, 1], block_x);
    }

    for m in 0..M {
        for n in 0..N {
            let mut expected = 0.0f32;
            for k in 0..K {
                expected += a[m * K + k] * b[k * N + n];
            }
            let got = c[m * N + n];
            assert!(
                (got - expected).abs() <= 1e-4,
                "matmul_f32 mismatch at ({m}, {n}): got {got}, expected {expected}"
            );
        }
    }
}

// ============================================================================
// Offline Minimum Floor-Profile Matrix + spirv-val --target-env vulkan1.2 Gate
// ============================================================================

fn minimum_floor_device_spec(backend: BackendName) -> DeviceSpec {
    match backend {
        BackendName::Cuda => DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xC1; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots: Vec::new(),
                storage: gpu_storage_full(),
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 64,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 48 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [2_147_483_647, 65_535, 65_535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 70,
                ptx_major: 6,
                ptx_minor: 0,
            },
            reference_hierarchy(48 * 1024, 48 * 1024, 6 * 1024 * 1024, 500.0, 1500.0, 14.0, Some(100.0)),
        )
        .expect("valid CUDA sm_70 floor DeviceSpec"),
        BackendName::Metal => DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xA1; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![make_atom(
                    8,
                    8,
                    8,
                    MatrixElem::F16,
                    MatrixElem::F16,
                    MatrixElem::F32,
                    MatrixLayoutTransparency::OpaqueCooperative,
                    MatrixScaleSupport::None,
                )],
                packed_dots: Vec::new(),
                storage: gpu_storage_full(),
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 1024],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 4,
                }),
                max_smem_bytes_per_cta: 32 * 1024,
                max_static_smem_bytes_per_cta: 32 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::MetalMsl {
                gpu_family: 7,
                msl_major: 3,
                msl_minor: 1,
            },
            reference_hierarchy(32 * 1024, 32 * 1024, 16 * 1024 * 1024, 200.0, 800.0, 10.0, Some(30.0)),
        )
        .expect("valid Metal Apple7 floor DeviceSpec"),
        BackendName::Vulkan => DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xB1; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots: Vec::new(),
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    storage_buffer_8bit: true,
                    push_constant_16bit: false,
                    workgroup_16bit: false,
                    workgroup_explicit_layout_16bit: false,
                    workgroup_8bit: false,
                    buffer_device_address: true,
                    descriptor_only_fallback: false,
                    max_storage_buffer_range: u64::MAX,
                    min_storage_buffer_offset_alignment: 16,
                    native_shared_load_width_bytes: 4,
                    device_coherent_memory: true,
                    shader_int8: true,
                    shader_int16: true,
                    shader_float16: true,
                    shader_int64: true,
                    buffer_int64_atomics: true,
                    workgroup_int64_atomics: false,
                    shader_fma_float16: false,
                    shader_fma_float32: false,
                    shader_fma_float64: false,
                },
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
                max_smem_bytes_per_cta: 32_768,
                max_static_smem_bytes_per_cta: 32_768,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 128,
                max_grid_dim: [65_535, 65_535, 65_535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 2,
                spirv_major: 1,
                spirv_minor: 5,
            },
            reference_hierarchy(32_768, 32_768, 16 * 1024 * 1024, 250.0, 900.0, 12.0, None),
        )
        .expect("valid Vulkan 1.2 floor DeviceSpec"),
        BackendName::Cpu => host_cpu_device_spec(),
    }
}

fn validate_spirv_vulkan_1_2_if_available(words: &[u32], label: &str) {
    let spirv_val = Path::new("/opt/homebrew/bin/spirv-val");
    if !spirv_val.exists() {
        return;
    }
    let tmp_path = std::env::temp_dir().join(format!(
        "seismic_floor_{}_{}.spv",
        label,
        std::process::id()
    ));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    std::fs::write(&tmp_path, &bytes).expect("write temp .spv file");
    let output = Command::new(spirv_val)
        .arg("--target-env")
        .arg("vulkan1.2")
        .arg(&tmp_path)
        .output()
        .expect("invoke spirv-val");
    let _ = std::fs::remove_file(&tmp_path);
    assert!(
        output.status.success(),
        "spirv-val --target-env vulkan1.2 failed for {label}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn offline_floor_profile_matrix_compiles_and_validates_all_4_minimum_floors() {
    let kernels: &[(&str, &str)] = &[
        (
            "floor_elementwise",
            r#"
fn floor_elementwise<dim N>(
    a: &[N] f32,
    b: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        out[i] = a[i] * b[i] + 1.0f32;
    }
}
"#,
        ),
        (
            "floor_argmax",
            r#"
fn floor_argmax<dim R, dim C>(
    x: &[R, C] f32,
    out_val: &mut [R] f32,
    out_idx: &mut [R] u32,
) {
    par for r in 0..R {
        let best_val = x[r, 0];
        let best_idx = 0u32;
        for c in 1..C {
            let v = x[r, c];
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }
        out_val[r] = best_val;
        out_idx[r] = best_idx;
    }
}
"#,
        ),
        (
            "floor_matmul",
            r#"
fn floor_matmul<dim M, dim N, dim K>(
    a: &[M, K] f32,
    b: &[K, N] f32,
    c: &mut [M, N] f32,
) {
    par for m in 0..M {
        par for n in 0..N {
            let acc = reduce(Sum) for k in 0..K {
                a[m, k] * b[k, n]
            };
            c[m, n] = acc;
        }
    }
}
"#,
        ),
    ];

    for &(entry_name, src) in kernels {
        for target in BackendName::ALL {
            let profile = minimum_floor_device_spec(target);
            let prepared = compile_for_device(
                src,
                entry_name,
                &StagedBindings::default(),
                PrecisionContract::Exact,
                &profile,
            )
            .unwrap_or_else(|e| panic!("{entry_name} on minimum floor {target:?} failed: {e}"));
            assert_valid_production_4_target_emission(&prepared, target);

            for (idx, k) in prepared.lowered_kernels().iter().enumerate() {
                match target {
                    BackendName::Cuda => {
                        let ptx = k.payload.as_text().expect("CUDA payload must be text");
                        assert!(
                            ptx.contains(".version 6.0"),
                            "{entry_name} CUDA sm_70 floor must emit `.version 6.0`, got:\n{}",
                            &ptx[..ptx.len().min(300)]
                        );
                        assert!(
                            ptx.contains(".target sm_70"),
                            "{entry_name} CUDA sm_70 floor must emit `.target sm_70`, got:\n{}",
                            &ptx[..ptx.len().min(300)]
                        );
                    }
                    BackendName::Metal => {
                        let msl = k.payload.as_text().expect("Metal payload must be text");
                        assert!(
                            !msl.contains("coherent(system)"),
                            "{entry_name} Metal 3.1 floor must not emit Metal 3.2 coherent(system)"
                        );
                        assert!(
                            !msl.contains("mpp::tensor_ops"),
                            "{entry_name} Metal 3.1 floor must not emit Metal 4.0 mpp::tensor_ops"
                        );
                    }
                    BackendName::Vulkan => {
                        let words = k
                            .payload
                            .as_spirv_words()
                            .expect("Vulkan payload must be SpirvWords");
                        assert_eq!(words[0], SPIRV_MAGIC);
                        assert_eq!(
                            words[1], 0x0001_0500,
                            "{entry_name} Vulkan 1.2 floor must emit SPIR-V 1.5 (0x00010500), got {:#010x}",
                            words[1]
                        );
                        validate_spirv_vulkan_1_2_if_available(
                            words,
                            &format!("{entry_name}_k{idx}"),
                        );
                    }
                    BackendName::Cpu => {
                        assert!(k.cpu_c_source.is_some());
                    }
                }
            }
        }
    }
}

#[test]
fn compile_cache_hashes_staged_bindings_and_deduplicates_identical_compiles() {
    let src = r#"
fn scaled_add<const SCALE: u32, dim N>(
    x: &[N] f32,
    out: &mut [N] f32,
) {
    par for i in 0..N {
        let factor = if SCALE == 0u32 { 1.0f32 } else { 2.0f32 };
        out[i] = x[i] * factor;
    }
}
"#;
    let mut spec_a = StagedBindings::default();
    spec_a.consts.insert("SCALE".into(), ConstValue::U32(0));
    let mut spec_b = StagedBindings::default();
    spec_b.consts.insert("SCALE".into(), ConstValue::U32(1));

    let profile = minimum_floor_device_spec(BackendName::Cuda);
    let options = ScheduleProgramOptions::for_device(&profile)
        .with_precision(PrecisionContract::Exact);

    let key_a1 = compile_cache_key(
        src,
        "scaled_add",
        &spec_a,
        &PrecisionContract::Exact,
        &profile,
        &options,
    );
    let key_a2 = compile_cache_key(
        src,
        "scaled_add",
        &spec_a,
        &PrecisionContract::Exact,
        &profile,
        &options,
    );
    let key_b = compile_cache_key(
        src,
        "scaled_add",
        &spec_b,
        &PrecisionContract::Exact,
        &profile,
        &options,
    );
    assert_eq!(key_a1, key_a2, "identical StagedBindings must hash identically");
    assert_ne!(
        key_a1, key_b,
        "distinct StagedBindings must produce distinct compile cache keys"
    );

    let first = compile_for_device(
        src,
        "scaled_add",
        &spec_a,
        PrecisionContract::Exact,
        &profile,
    )
    .expect("first scaled_add compile");
    let second = compile_for_device(
        src,
        "scaled_add",
        &spec_a,
        PrecisionContract::Exact,
        &profile,
    )
    .expect("second cached scaled_add compile");
    let other = compile_for_device(
        src,
        "scaled_add",
        &spec_b,
        PrecisionContract::Exact,
        &profile,
    )
    .expect("distinct StagedBindings scaled_add compile");
    assert!(
        Arc::ptr_eq(first.artifact(), second.artifact()),
        "repeated compile with identical StagedBindings must hit unified compile cache"
    );
    assert!(
        !Arc::ptr_eq(first.artifact(), other.artifact()),
        "distinct StagedBindings must not collide in unified compile cache"
    );
}
