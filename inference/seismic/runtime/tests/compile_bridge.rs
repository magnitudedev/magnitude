//! End-to-end integration tests for `seismic_runtime::compile_bridge`:
//!
//! `LogicalEntry` (embedded `seismic_std::sources()`)
//!   -> `seismic_loop_ir::lift_entry`
//!   -> `seismic_schedule::schedule_program_with_options`
//!   -> `seismic_codegen::lower::lower_scheduled_kernel`
//!   -> `ProgramSource` (PTX SM120, MSL Metal 3.2, SPIR-V Vulkan 1.3).

use seismic_codegen::lower::LoweringContext;
use seismic_codegen::spirv::SPIRV_MAGIC;
use seismic_lang::checked::check_source;
use seismic_lang::entry::{ElementBindings, LogicalEntry};
use seismic_lang::registry::{dense, BackendName};
use seismic_lang::types::DType;
use seismic_loop_ir::AdmitContract;
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, OperandFormat, TargetCapabilities};
use seismic_runtime::compile_bridge::{
    compile_logical_entry, target_from_topology, CompileBridgeError,
};
use seismic_schedule::{ScheduleProgramOptions, TargetContext, SM120_NVFP4_MMA};
use seismic_topology::fixtures::recorded;

fn std_entry(name: &str, bindings: &ElementBindings) -> LogicalEntry {
    let module = check_source(seismic_std::sources()).expect("check embedded seismic-std");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry `{name}` not found in embedded seismic-std"));
    module
        .entry(info.id, bindings)
        .unwrap_or_else(|e| panic!("instantiate `{name}`: {e:?}"))
}

fn cuda_sm120_target(batch_m: u32) -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: "cuda-sm120".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 99 * 1024,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65536,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![
            MmaSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            },
            MmaSpec {
                m: 16,
                n: 8,
                k: 8,
                a: MmaElem::TF32,
                b: MmaElem::TF32,
                acc: MmaElem::F32,
                block_scaled: false,
            },
            SM120_NVFP4_MMA,
        ],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_dp4a: true,
            has_bf16: true,
        },
        batch_m,
    };
    (target, caps)
}

fn metal_3_2_target(batch_m: u32) -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: "metal".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 4,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![MmaSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        }],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Metal {
            gpu_family: 9,
            has_simdgroup_matrix: true,
            has_nax_int8: false,
            has_bf16: true,
        },
        batch_m,
    };
    (target, caps)
}

fn vulkan_1_3_target(batch_m: u32) -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: "vulkan".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 32 * 1024,
        max_smem_bytes_per_sm: 32 * 1024,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![],
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: false,
            has_int8_coop_mat: false,
            has_int_dot: true,
            has_bf16: false,
        },
        batch_m,
    };
    (target, caps)
}

fn bindings_for(entry_name: &str) -> ElementBindings {
    match entry_name {
        "linear" => {
            let q4_0 = OperandFormat::from_registry_name("gguf_q4_0")
                .expect("gguf_q4_0 registered")
                .repr();
            ElementBindings::new()
                .bind("T", dense(DType::F32))
                .bind("U", q4_0)
                .bind("V", dense(DType::F32))
        }
        "rms_norm" => ElementBindings::new()
            .bind("T", dense(DType::F32))
            .bind("U", dense(DType::F32))
            .bind("V", dense(DType::F32)),
        "gelu" => ElementBindings::new()
            .bind("T", dense(DType::F32))
            .bind("U", dense(DType::F32)),
        other => panic!("unexpected entry `{other}`"),
    }
}

#[test]
fn compile_std_entries_to_cuda_sm120_ptx() {
    let (target, caps) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    for name in ["linear", "rms_norm", "gelu"] {
        let entry = std_entry(name, &bindings_for(name));
        let compiled = compile_logical_entry(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
        )
        .unwrap_or_else(|err| panic!("CUDA SM120 compile failed for `{name}`: {err}"));

        assert_eq!(compiled.entry_name, name);
        assert!(compiled.spirv_words.is_none());
        assert_eq!(compiled.source.entries.len(), 1);
        assert_eq!(compiled.source.entries[0].symbol, name);
        assert!(compiled.source.entries[0].group_size.is_some());
        assert!(
            compiled.source.text.contains(".target sm_120"),
            "expected SM120 PTX target for `{name}`, got:\n{}",
            compiled.source.text
        );
        assert!(
            compiled
                .source
                .text
                .contains(&format!(".visible .entry {name}(")),
            "expected PTX entry `{name}`"
        );
        assert!(
            compiled.source.text.contains("seismic_words["),
            "expected PTX runtime ABI `seismic_words` struct param for `{name}`, got:\n{}",
            compiled.source.text
        );
        assert!(
            compiled.source.text.contains(".param .u64 seismic_scalar_results"),
            "expected PTX runtime ABI `seismic_scalar_results` param for `{name}`"
        );
        if name == "gelu" {
            let all_zero_smem = compiled
                .artifact
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    seismic_schedule::StepNode::Kernel(k) => Some(k.budget().smem_bytes),
                    _ => None,
                })
                .all(|smem| smem == 0);
            assert!(
                all_zero_smem,
                "expected zero SMEM budget (MaxL1 carveout at CUDA launch) for `{name}`"
            );
        }
        if name == "linear" {
            // The hot `Contract` (`MultiRowWarpMapping`) launch must have zero SMEM
            // (preserving the CUDA MaxL1 carveout) and zero `.shared` declarations in PTX.
            // Any non-Contract multi-warp `Outer2dCtaCoop` fallback launch (`else` branch)
            // may reserve at most `num_warps * 4` bytes for cross-warp reduction.
            let mut saw_contract_kernel = false;
            for node in compiled.artifact.step_graph().nodes() {
                if let seismic_schedule::StepNode::Kernel(k) = node {
                    let is_contract = k.graph().nodes.iter().any(|gn| {
                        matches!(gn.kind, seismic_schedule::ScheduledNodeKind::Contract { .. })
                    });
                    if is_contract {
                        saw_contract_kernel = true;
                        assert_eq!(
                            k.budget().smem_bytes,
                            0,
                            "expected zero SMEM budget (MaxL1 carveout at CUDA launch) for `linear` Contract kernel"
                        );
                    } else if k.budget().smem_bytes > 0 {
                        let warps = k.block()[0].div_ceil(32);
                        assert!(
                            k.block()[0] > 32 && k.budget().smem_bytes == warps * 4,
                            "unexpected non-coop SMEM budget {} (block={:?}) on `linear` non-Contract kernel",
                            k.budget().smem_bytes,
                            k.block()
                        );
                    }
                }
            }
            assert!(saw_contract_kernel, "expected a Contract kernel for `linear`");
            assert!(
                !compiled.source.text.contains(".shared"),
                "expected zero `.shared` declarations in `linear` Contract PTX:\n{}",
                compiled.source.text
            );
        }
    }
}

#[test]
fn compile_std_entries_to_metal_3_2_msl() {
    let (target, caps) = metal_3_2_target(1);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    for name in ["linear", "rms_norm", "gelu"] {
        let entry = std_entry(name, &bindings_for(name));
        let compiled = compile_logical_entry(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
        )
        .unwrap_or_else(|err| panic!("Metal 3.2 compile failed for `{name}`: {err}"));

        assert_eq!(compiled.entry_name, name);
        assert!(compiled.spirv_words.is_none());
        assert_eq!(compiled.source.entries.len(), 1);
        assert_eq!(compiled.source.entries[0].symbol, name);
        assert!(
            compiled.source.text.contains("#include <metal_stdlib>"),
            "expected MSL header for `{name}`"
        );
        assert!(
            compiled.source.text.contains("metal3.2"),
            "expected Metal 3.2 header for `{name}`"
        );
        assert!(
            compiled
                .source
                .text
                .contains(&format!("kernel void {name}(")),
            "expected MSL kernel `{name}`"
        );
        assert!(
            compiled
                .source
                .text
                .contains("constant const ulong* seismic_words"),
            "expected MSL runtime ABI `seismic_words` param for `{name}`, got:\n{}",
            compiled.source.text
        );
    }
}

#[test]
fn compile_std_entries_to_vulkan_1_3_spirv() {
    let (target, caps) = vulkan_1_3_target(1);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    for name in ["linear", "rms_norm", "gelu"] {
        let entry = std_entry(name, &bindings_for(name));
        let compiled = compile_logical_entry(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
        )
        .unwrap_or_else(|err| panic!("Vulkan 1.3 compile failed for `{name}`: {err}"));

        assert_eq!(compiled.entry_name, name);
        assert_eq!(compiled.source.entries.len(), 1);
        assert_eq!(compiled.source.entries[0].symbol, name);
        assert!(
            compiled.source.text.starts_with("SPIRV:07230203"),
            "expected SPIR-V magic in ProgramSource::text for `{name}`"
        );
        let words = compiled
            .spirv_words
            .as_ref()
            .expect("Vulkan compile must populate spirv_words");
        assert!(words.len() >= 16, "SPIR-V module for `{name}` too short");
        assert_eq!(words[0], SPIRV_MAGIC, "invalid SPIR-V magic for `{name}`");
    }
}

#[test]
fn target_from_topology_derives_limits_without_sku_tables() {
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = cuda_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Cuda)
        .expect("rtx3090 fixture has CUDA executor");
    let (cuda_target, cuda_caps) = target_from_topology(cuda_exec, 4);
    assert!(cuda_target.max_threads_per_cta >= 1024);
    assert!(cuda_target.max_smem_bytes_per_cta >= 32 * 1024);
    assert_eq!(cuda_target.supported_subgroup_sizes, [32, 32]);
    assert!(cuda_target.supports_in_dispatch_host_poll);
    assert_eq!(cuda_caps.batch_m, 4);
    assert!(matches!(cuda_caps.backend, BackendTarget::Cuda { .. }));

    let metal_topo = recorded::m4_pro();
    let metal_exec = metal_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Metal)
        .expect("m4_pro fixture has Metal executor");
    let (metal_target, metal_caps) = target_from_topology(metal_exec, 1);
    assert!(metal_target.max_threads_per_cta >= 1024);
    assert!(metal_target.max_smem_bytes_per_cta >= 32 * 1024);
    assert_eq!(metal_target.supported_subgroup_sizes, [32, 32]);
    assert!(metal_target.supports_in_dispatch_host_poll);
    assert!(matches!(metal_caps.backend, BackendTarget::Metal { .. }));

    let vk_exec = cuda_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Vulkan)
        .expect("rtx3090 fixture has Vulkan executor");
    let (vk_target, vk_caps) = target_from_topology(vk_exec, 2);
    assert!(vk_target.max_threads_per_cta >= 1024);
    assert!(vk_target.max_smem_bytes_per_cta >= 32 * 1024);
    assert_eq!(vk_target.supported_subgroup_sizes, [32, 64]);
    assert!(!vk_target.supports_in_dispatch_host_poll);
    assert!(matches!(vk_caps.backend, BackendTarget::Vulkan { .. }));

    let cpu_exec = cuda_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Cpu)
        .expect("rtx3090 fixture has CPU executor");
    let (cpu_target, cpu_caps) = target_from_topology(cpu_exec, 1);
    assert!(cpu_target.max_threads_per_cta >= 1);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert!(
        cpu_target.supported_subgroup_sizes[0] >= 4
            && cpu_target.supported_subgroup_sizes[0] == cpu_target.supported_subgroup_sizes[1],
        "CPU target must report real SIMD lane width (>= 4), got {:?}",
        cpu_target.supported_subgroup_sizes
    );
    assert!(matches!(cpu_caps.backend, BackendTarget::Cpu { .. }));
}

#[test]
fn single_admit_contract_owner_compiles_exact_and_standard_with_same_caps() {
    use seismic_runtime::compile_bridge::FourLayerCacheKey;

    let entry = std_entry("gelu", &bindings_for("gelu"));
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    let (target, caps) = cuda_sm120_target(1);
    let exact = compile_logical_entry(
        &entry,
        AdmitContract::Exact,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .expect("Exact admit compiles cleanly with single TargetCapabilities");
    let std = compile_logical_entry(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .expect("Standard admit compiles cleanly with same TargetCapabilities");
    assert!(!exact.launch_dispatches.is_empty());
    assert!(!std.launch_dispatches.is_empty());

    let key_exact = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Exact,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .expect("exact key");
    let key_std = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .expect("std key");
    assert_ne!(key_exact.policy_digest, key_std.policy_digest);
    assert_ne!(key_exact.artifact_key(), key_std.artifact_key());
}

#[test]
fn lowering_policy_resolved_once_and_hashed_deterministically() {
    use seismic_codegen::lower::{LoweringPolicy, QuantAccumulationAdmission};
    use seismic_runtime::compile_bridge::{hash_lowering_policy, FourLayerCacheKey};

    let entry = std_entry("linear", &bindings_for("linear"));
    let options = ScheduleProgramOptions::for_tests();
    let cpu_topo = recorded::rtx3090();
    let cpu_exec = cpu_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Cpu)
        .expect("rtx3090 fixture has CPU executor");
    let (cpu_target, cpu_caps) = target_from_topology(cpu_exec, 1);

    // 1. Default CPU Standard policy resolves to QuantizedActI8 BEFORE cache keying.
    let ctx_default = LoweringContext::default();
    let ctx_explicit_i8 = LoweringContext {
        policy: LoweringPolicy::default()
            .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8),
        ..LoweringContext::default()
    };
    let ctx_explicit_wide = LoweringContext {
        policy: LoweringPolicy::default()
            .with_quant_accum_admission(QuantAccumulationAdmission::WideF32),
        ..LoweringContext::default()
    };

    let key_default = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &cpu_target,
        cpu_caps,
        &options,
        &ctx_default,
    )
    .expect("default key");
    let key_explicit_i8 = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &cpu_target,
        cpu_caps,
        &options,
        &ctx_explicit_i8,
    )
    .expect("explicit i8 key");
    let key_explicit_wide = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &cpu_target,
        cpu_caps,
        &options,
        &ctx_explicit_wide,
    )
    .expect("explicit wide key");

    // Default CPU Standard and explicit QuantizedActI8 resolve to the EXACT same policy digest!
    assert_eq!(
        key_default.policy_digest, key_explicit_i8.policy_digest,
        "resolved policy must hash identically when CPU Standard default resolves to QuantizedActI8"
    );
    // Explicit WideF32 stays distinct from QuantizedActI8.
    assert_ne!(
        key_default.policy_digest, key_explicit_wide.policy_digest,
        "explicit WideF32 must not collide with CPU Standard default QuantizedActI8"
    );

    // 2. Under AdmitContract::Exact, QuantizedActI8 resolves to WideF32 deterministically.
    let resolved_exact = ctx_explicit_i8.policy.resolve_for_target(
        AdmitContract::Exact,
        cpu_caps.backend,
        cpu_target.supports_in_dispatch_host_poll,
    );
    assert_eq!(
        resolved_exact.quant_accum_admission,
        QuantAccumulationAdmission::WideF32
    );
    assert_eq!(
        hash_lowering_policy(&resolved_exact),
        hash_lowering_policy(&ctx_explicit_wide.policy.resolve_for_target(
            AdmitContract::Exact,
            cpu_caps.backend,
            cpu_target.supports_in_dispatch_host_poll,
        ))
    );
}

fn gpu_test_guard() -> std::sync::MutexGuard<'static, ()> {
    use std::sync::{Mutex, OnceLock};
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn active_gpu_backend() -> Option<BackendName> {
    if let Some(requested) = seismic_lang::registry::requested_test_backend() {
        return match requested {
            BackendName::Metal | BackendName::Cuda | BackendName::Vulkan => Some(requested),
            BackendName::Cpu => None,
        };
    }
    #[cfg(target_os = "macos")]
    {
        Some(BackendName::Metal)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Some(BackendName::Cuda)
    }
}

fn gpu_backend_label(backend: BackendName) -> &'static str {
    match backend {
        BackendName::Metal => "Metal",
        BackendName::Cuda => "CUDA",
        BackendName::Vulkan => "Vulkan",
        BackendName::Cpu => "CPU",
    }
}

fn open_gpu_test_device() -> Option<(BackendName, std::sync::Arc<seismic_runtime::api::device::DeviceInner>)> {
    use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
    use seismic_runtime::devices::{Devices, OpenError};
    use std::sync::{Arc, OnceLock};

    static TEST_STORE: OnceLock<Arc<ProgramStore>> = OnceLock::new();
    let store = TEST_STORE
        .get_or_init(|| Arc::new(ProgramStore::new(Arc::new(MemoryStore::default()))))
        .clone();

    let requested = seismic_lang::registry::requested_test_backend();
    let backend = active_gpu_backend()?;
    let devices = Devices::discover(&[]).ok()?;
    let options = DeviceOptions {
        artifacts: Some(store),
        graph_cost: None,
    };
    match devices.open_backend_with(backend, options) {
        Ok(device) => Some((backend, device)),
        Err(OpenError::NoDevice { .. }) if requested.is_none() => None,
        Err(err) => panic!("failed to open local {} device: {err}", gpu_backend_label(backend)),
    }
}

fn assert_program_former_caching(
    backend: BackendName,
    device: &std::sync::Arc<seismic_runtime::api::device::DeviceInner>,
) {
    use seismic_runtime::compile_bridge::form_compiled_logical_entry;

    let label = gpu_backend_label(backend);
    let prefix = format!("{};", backend.as_str());
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    for name in ["gelu", "rms_norm", "linear"] {
        let entry = std_entry(name, &bindings_for(name));

        let formed = form_compiled_logical_entry(
            device,
            &entry,
            AdmitContract::Standard,
            1,
            &options,
            &lowering_ctx,
        )
        .unwrap_or_else(|err| {
            panic!("{label} ProgramFormer formation failed for `{name}`: {err}")
        });

        assert_eq!(formed.compiled.entry_name, name);
        assert!(
            !formed.launches.is_empty(),
            "expected at least one formed launch for `{name}`"
        );
        assert!(
            formed.artifact_identity.0.starts_with(&prefix),
            "expected {label} artifact identity starting with `{prefix}` for `{name}`, got `{}`",
            formed.artifact_identity.0
        );
        for launch in &formed.launches {
            assert!(!launch.symbol.is_empty());
            assert!(!launch.artifact_key.as_str().is_empty());
            assert!(launch.block.iter().all(|&d| d >= 1));
        }
        let after_first = device.programs_formed();
        assert!(
            after_first.programs >= 1,
            "expected ProgramFormer to form or load `{name}` via {label} toolchain"
        );
        if name == "rms_norm" {
            assert!(
                after_first.compiles >= 1,
                "expected {label} toolchain to compile `{name}` on cold store"
            );
        }

        // Forming the exact same entry a second time must hit ProgramFormer's
        // live/ArtifactStore cache with zero additional driver formations or compiles.
        let formed_again = form_compiled_logical_entry(
            device,
            &entry,
            AdmitContract::Standard,
            1,
            &options,
            &lowering_ctx,
        )
        .unwrap_or_else(|err| panic!("cached {label} formation failed for `{name}`: {err}"));
        let after_second = device.programs_formed();
        assert_eq!(
            after_second.programs, after_first.programs,
            "second formation of `{name}` must hit ProgramFormer live cache without re-forming"
        );
        assert_eq!(
            after_second.compiles, after_first.compiles,
            "second formation of `{name}` must hit ProgramFormer cache without recompiling"
        );
        assert_eq!(formed_again.artifact_identity, formed.artifact_identity);
    }
}

fn assert_prepare_and_seal_exported_graph(
    backend: BackendName,
    device: &std::sync::Arc<seismic_runtime::api::device::DeviceInner>,
) {
    use seismic_runtime::api::kernel::{prepare_from_logical_entry, EncodedWorkflowArgs};
    use seismic_runtime::native::graph::NativeGraphDraft;
    use std::sync::Arc;

    let label = gpu_backend_label(backend);
    let module = check_source(seismic_std::sources()).expect("check embedded seismic-std");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "gelu")
        .expect("entry `gelu` in embedded seismic-std");
    let logical = module
        .entry(info.id, &bindings_for("gelu"))
        .expect("instantiate `gelu`");

    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();
    let (prepared, artifact) = prepare_from_logical_entry(
        device,
        &module,
        info.id,
        &logical,
        AdmitContract::Standard,
        1,
        &options,
        &lowering_ctx,
    )
    .unwrap_or_else(|err| panic!("prepare_from_logical_entry for `gelu` on {label}: {err:?}"));

    let expected_prefix = format!("{};gelu;", backend.as_str());
    assert!(
        prepared.artifact().0.starts_with(&expected_prefix),
        "expected artifact identity starting with `{expected_prefix}`, got `{}`",
        prepared.artifact().0
    );
    assert!(
        !prepared.launch_programs().is_empty(),
        "prepared kernel must carry formed {label} launch programs"
    );
    assert!(
        !artifact.step_graph().nodes().is_empty(),
        "CompiledArtifact must carry scheduled StepGraph nodes"
    );
    let retained = prepared
        .compiled_artifact()
        .expect("NativePreparedAny must retain immutable CompiledArtifact");
    assert_eq!(retained, &artifact);
    assert_eq!(retained.admit(), AdmitContract::Standard);
    assert_eq!(
        retained.step_graph().nodes().len(),
        artifact.step_graph().nodes().len()
    );
    assert_eq!(
        retained.step_graph().edges(),
        artifact.step_graph().edges()
    );
    assert_eq!(retained.bind_requirements(), artifact.bind_requirements());
    assert_eq!(
        prepared.launch_dispatches().len(),
        prepared.launch_count()
    );

    let kernel = Arc::new(prepared);
    let mut draft = NativeGraphDraft::new(device);
    let dims: Vec<(&str, u64)> = logical
        .schema()
        .dimensions()
        .iter()
        .map(|d| (d.name.as_str(), 64u64))
        .collect();
    let mut args = EncodedWorkflowArgs::new();
    for param in logical.schema().parameters() {
        let port = draft
            .port_for(&kernel, &param.name, &dims)
            .unwrap_or_else(|err| panic!("declare gelu port `{}`: {err}", param.name));
        args.push_result_tensor(port.reference());
    }
    let mut pending = draft
        .enqueue(&kernel, args)
        .expect("enqueue 4-layer compiled kernel into NativeGraphDraft");
    for _ in 0..logical.schema().results().len() {
        draft
            .export(pending.take())
            .expect("export gelu result");
    }
    let sealed = draft
        .seal()
        .unwrap_or_else(|err| panic!("seal NativeGraphDraft containing 4-layer compiled {label} kernel: {err}"));
    let sealed_retained = sealed
        .node_compiled_artifact(0)
        .expect("sealed NativeGraphPlan must retain immutable CompiledArtifact for node 0");
    assert_eq!(sealed_retained, &artifact);
}

fn f32_slice_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0, "f32 byte buffer length must be multiple of 4");
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn host_erf_f64(x: f64) -> f64 {
    unsafe extern "C" {
        fn erf(x: f64) -> f64;
    }
    unsafe { erf(x) }
}

#[test]
fn live_gpu_native_graph_exec_gelu_rms_norm_and_linear_parity() {
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_runtime::api::kernel::{
        prepare_from_logical_entry, EncodedScalar, EncodedWorkflowArgs,
    };
    use seismic_runtime::api::tensor::TensorInner;
    use seismic_runtime::memory::Charges;
    use seismic_runtime::native::graph::NativeGraphDraft;
    use std::sync::Arc;

    let _guard = gpu_test_guard();
    let Some((backend, device)) = open_gpu_test_device() else {
        return;
    };
    let label = gpu_backend_label(backend);

    // Verify ProgramFormer cold compilation + live/ArtifactStore caching and
    // exported NativeGraphDraft sealing on the live GPU device before execution.
    assert_program_former_caching(backend, &device);
    assert_prepare_and_seal_exported_graph(backend, &device);

    let module = check_source(seismic_std::sources()).expect("check embedded seismic-std");
    let charges = Charges::tally(&device);
    let f32_repr = dense(DType::F32);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    // -----------------------------------------------------------------------
    // 1. Live Metal execution + numerical parity for multi-row `gelu` [M=4, N=128]
    //    covering negative, zero, near-zero, mid, and large-tail inputs
    //    (including -1.5, -0.5, 0.0, +3.5 across all `erf_values` branches).
    // -----------------------------------------------------------------------
    {
        let m: usize = 4;
        let n: usize = 128;
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "gelu")
            .expect("entry `gelu` in embedded seismic-std");
        let logical = module
            .entry(info.id, &bindings_for("gelu"))
            .expect("instantiate `gelu`");

        let (prepared, _artifact) = prepare_from_logical_entry(
            &device,
            &module,
            info.id,
            &logical,
            AdmitContract::Standard,
            1,
            &options,
            &lowering_ctx,
        )
        .expect("prepare_from_logical_entry for `gelu` on GPU");

        let kernel = Arc::new(prepared);
        let mut draft = NativeGraphDraft::new(&device);
        let dims = [("M", m as u64), ("N", n as u64)];
        let x_port = draft
            .port_for(&kernel, "x", &dims)
            .expect("declare gelu `x` port");
        let out_port = draft
            .port_for(&kernel, "result", &dims)
            .expect("declare gelu `result` port");

        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(x_port.reference());
        args.push_result_tensor(out_port.reference());
        let _pending = draft
            .enqueue(&kernel, args)
            .expect("enqueue 4-layer compiled `gelu` into NativeGraphDraft");

        let plan = Arc::new(draft.seal().expect("seal `gelu` NativeGraph"));
        let mut slot = plan.new_slot(&charges).expect("allocate gelu graph slot");

        let mut x_host: Vec<f32> = (0..(m * n))
            .map(|i| -4.5_f32 + 9.0_f32 * (i as f32) / ((m * n - 1) as f32))
            .collect();
        // Pin key negative, zero, and large-tail values across rows.
        x_host[0] = -1.5;
        x_host[1] = -0.5;
        x_host[2] = 0.0;
        x_host[3] = 0.25;
        x_host[4] = 1.25;
        x_host[5] = 2.5;
        x_host[6] = 3.5;
        x_host[7] = -3.5;
        x_host[n] = -1.5;
        x_host[2 * n + 17] = -0.5;
        x_host[3 * n + 99] = 3.5;
        let out_init = vec![-999.0_f32; m * n];

        let x_dev = Arc::new(
            TensorInner::from_host(
                &charges,
                f32_repr,
                &[m as u64, n as u64],
                &f32_slice_to_bytes(&x_host),
            )
            .expect("upload gelu `x`"),
        );
        let out_dev = Arc::new(
            TensorInner::from_host(
                &charges,
                f32_repr,
                &[m as u64, n as u64],
                &f32_slice_to_bytes(&out_init),
            )
            .expect("allocate gelu `result`"),
        );

        let mut bindings = plan.bindings();
        bindings
            .set(&charges, x_port, x_dev)
            .expect("bind gelu `x`");
        bindings
            .set(&charges, out_port, out_dev.clone())
            .expect("bind gelu `result`");

        let outputs = plan
            .new_outputs(&charges)
            .expect("allocate gelu graph outputs");
        let run = slot
            .attach(bindings, outputs)
            .expect("attach gelu graph bindings");
        let (_outputs, completion) = run.submit().expect("submit gelu NativeGraph on GPU");
        completion.wait().expect("wait for gelu GPU completion");

        let actual = bytes_to_f32_vec(&out_dev.read_to_host().expect("readback gelu `result`"));
        assert_eq!(actual.len(), m * n);
        let mut max_abs_err = 0.0_f32;
        for (idx, (&x_val, &got)) in x_host.iter().zip(actual.iter()).enumerate() {
            let expected = (0.5_f64
                * (x_val as f64)
                * (1.0_f64 + host_erf_f64((x_val as f64) * 0.7071067811865476)))
                as f32;
            assert!(
                got.is_finite(),
                "gelu[{idx}]({x_val}) non-finite: got={got}, expected={expected}"
            );
            let err = (got - expected).abs();
            if err > max_abs_err {
                max_abs_err = err;
            }
        }
        eprintln!(
            "[live {label} NativeGraph] gelu [{m}x{n}] (incl. -1.5, -0.5, 0.0, +3.5) max_abs_err = {max_abs_err:.3e}"
        );
        assert!(
            max_abs_err < 1e-4,
            "gelu live {label} parity failed: max_abs_err={max_abs_err:.3e} >= 1e-4"
        );
    }

    // -----------------------------------------------------------------------
    // 2. Live Metal execution + numerical parity for 1D `scale_add` [N=128]
    //    with two scalar `f32` parameters (`alpha`, `beta`) to verify multi-
    //    element GPU execution and `seismic_words` f32 scalar binding.
    // -----------------------------------------------------------------------
    {
        let n: usize = 128;
        let alpha: f32 = 2.25;
        let beta: f32 = -0.75;
        let custom_src = SourceSet::new(vec![SourceFile {
            path: "scale_add.seismic".into(),
            text: "fn scale_add[N](x: &tensor[N] f32, out: &mut tensor[N] f32, alpha: f32, beta: f32):\n    parallel for i in 0..N:\n        out[i] = x[i] * alpha + beta\n".into(),
        }]);
        let custom_mod = check_source(custom_src).expect("check scale_add source");
        let info = custom_mod
            .entries()
            .iter()
            .find(|e| e.name == "scale_add")
            .expect("scale_add entry");
        let logical = custom_mod
            .entry(info.id, &ElementBindings::new())
            .expect("instantiate scale_add");

        let (prepared, _artifact) = prepare_from_logical_entry(
            &device,
            &custom_mod,
            info.id,
            &logical,
            AdmitContract::Standard,
            1,
            &options,
            &lowering_ctx,
        )
        .expect("prepare_from_logical_entry for `scale_add` on GPU");

        let kernel = Arc::new(prepared);
        let mut draft = NativeGraphDraft::new(&device);
        let dims = [("N", n as u64)];
        let x_port = draft
            .port_for(&kernel, "x", &dims)
            .expect("declare scale_add `x` port");
        let out_port = draft
            .port_for(&kernel, "out", &dims)
            .expect("declare scale_add `out` port");

        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(x_port.reference());
        args.push_result_tensor(out_port.reference());
        args.push_scalar(EncodedScalar::from_f32(alpha));
        args.push_scalar(EncodedScalar::from_f32(beta));
        let _pending = draft
            .enqueue(&kernel, args)
            .expect("enqueue 4-layer compiled `scale_add` into NativeGraphDraft");

        let plan = Arc::new(draft.seal().expect("seal `scale_add` NativeGraph"));

        let x_host: Vec<f32> = (0..n).map(|i| -4.0_f32 + 8.0_f32 * (i as f32) / ((n - 1) as f32)).collect();
        let out_init = vec![-999.0_f32; n];
        let x_dev = Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[n as u64], &f32_slice_to_bytes(&x_host))
                .expect("upload scale_add `x`"),
        );
        let out_dev = Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[n as u64], &f32_slice_to_bytes(&out_init))
                .expect("allocate scale_add `out`"),
        );

        let mut bindings = plan.bindings();
        bindings
            .set(&charges, x_port, x_dev)
            .expect("bind scale_add `x`");
        bindings
            .set(&charges, out_port, out_dev.clone())
            .expect("bind scale_add `out`");

        let mut slot = plan.new_slot(&charges).expect("allocate scale_add graph slot");
        let outputs = plan
            .new_outputs(&charges)
            .expect("allocate scale_add graph outputs");
        let run = slot
            .attach(bindings, outputs)
            .expect("attach scale_add graph bindings");
        let (_outputs, completion) = run.submit().expect("submit scale_add NativeGraph on GPU");
        completion.wait().expect("wait for scale_add GPU completion");

        let actual = bytes_to_f32_vec(&out_dev.read_to_host().expect("readback scale_add `out`"));
        assert_eq!(actual.len(), n);

        let mut max_abs_err = 0.0_f32;
        for (idx, (&x, &got)) in x_host.iter().zip(actual.iter()).enumerate() {
            let expected = x * alpha + beta;
            assert!(
                got.is_finite(),
                "scale_add[{idx}] non-finite: got={got}, expected={expected}"
            );
            let err = (got - expected).abs();
            if err > max_abs_err {
                max_abs_err = err;
            }
        }
        eprintln!("[live {label} NativeGraph] scale_add [{n}] (alpha={alpha}, beta={beta}) max_abs_err = {max_abs_err:.3e}");
        assert!(
            max_abs_err < 1e-5,
            "scale_add live {label} parity failed: max_abs_err={max_abs_err:.3e} >= 1e-5"
        );
    }

    // -----------------------------------------------------------------------
    // 3. Live GPU multi-launch execution + numerical parity for `rms_norm` [R=4, W=128]:
    //    Verifies multi-kernel StepGraph formation, scratch buffers, `eps: f32`
    //    ABI word binding, NativeGraph sealing, live GPU submission, and exact
    //    numerical parity.
    // -----------------------------------------------------------------------
    {
        let r: usize = 4;
        let w: usize = 128;
        let eps: f32 = 1e-5;
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "rms_norm")
            .expect("entry `rms_norm` in embedded seismic-std");
        let logical = module
            .entry(info.id, &bindings_for("rms_norm"))
            .expect("instantiate `rms_norm`");

        let (prepared, _artifact) = prepare_from_logical_entry(
            &device,
            &module,
            info.id,
            &logical,
            AdmitContract::Standard,
            1,
            &options,
            &lowering_ctx,
        )
        .expect("prepare_from_logical_entry for `rms_norm` on GPU");

        let kernel = Arc::new(prepared);
        let mut draft = NativeGraphDraft::new(&device);
        let dims = [("R", r as u64), ("W", w as u64)];
        let x_port = draft
            .port_for(&kernel, "x", &dims)
            .expect("declare rms_norm `x` port");
        let weight_port = draft
            .port_for(&kernel, "weight", &dims)
            .expect("declare rms_norm `weight` port");
        let y_port = draft
            .port_for(&kernel, "y", &dims)
            .expect("declare rms_norm `y` port");

        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(x_port.reference());
        args.push_result_tensor(weight_port.reference());
        args.push_result_tensor(y_port.reference());
        args.push_scalar(EncodedScalar::from_f32(eps));
        let _pending = draft
            .enqueue(&kernel, args)
            .expect("enqueue 4-layer compiled `rms_norm` into NativeGraphDraft");

        let plan = Arc::new(draft.seal().expect("seal `rms_norm` NativeGraph"));

        let x_host: Vec<f32> = (0..(r * w))
            .map(|i| {
                let row = (i / w) as f32;
                let col = (i % w) as f32;
                ((col * 0.13 + row * 1.7).sin()) * (1.0 + 0.5 * row)
            })
            .collect();
        let weight_host: Vec<f32> = (0..w)
            .map(|j| 0.5_f32 + 1.5_f32 * ((j as f32) / (w as f32)))
            .collect();
        let y_init = vec![-999.0_f32; r * w];

        let x_dev = Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[r as u64, w as u64], &f32_slice_to_bytes(&x_host))
                .expect("upload rms_norm `x`"),
        );
        let weight_dev = Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[w as u64], &f32_slice_to_bytes(&weight_host))
                .expect("upload rms_norm `weight`"),
        );
        let y_dev = Arc::new(
            TensorInner::from_host(&charges, f32_repr, &[r as u64, w as u64], &f32_slice_to_bytes(&y_init))
                .expect("allocate rms_norm `y`"),
        );

        let mut bindings = plan.bindings();
        bindings
            .set(&charges, x_port, x_dev)
            .expect("bind rms_norm `x`");
        bindings
            .set(&charges, weight_port, weight_dev)
            .expect("bind rms_norm `weight`");
        bindings
            .set(&charges, y_port, y_dev.clone())
            .expect("bind rms_norm `y`");

        let mut slot = plan.new_slot(&charges).expect("allocate rms_norm graph slot");
        let outputs = plan
            .new_outputs(&charges)
            .expect("allocate rms_norm graph outputs");
        let run = slot
            .attach(bindings, outputs)
            .expect("attach rms_norm graph bindings");
        let (_outputs, completion) = run.submit().expect("submit rms_norm NativeGraph on GPU");
        completion.wait().expect("wait for rms_norm GPU completion");

        let actual = bytes_to_f32_vec(&y_dev.read_to_host().expect("readback rms_norm `y`"));
        assert_eq!(actual.len(), r * w);
        let mut max_abs_err = 0.0_f32;
        for row in 0..r {
            let mut ss = 0.0_f32;
            for col in 0..w {
                let v = x_host[row * w + col];
                ss += v * v;
            }
            let inv_rms = 1.0_f32 / (ss / (w as f32) + eps).sqrt();
            for col in 0..w {
                let idx = row * w + col;
                let expected = x_host[idx] * inv_rms * weight_host[col];
                let got = actual[idx];
                assert!(
                    got.is_finite(),
                    "rms_norm[{row},{col}] non-finite: got={got}, expected={expected}"
                );
                let err = (got - expected).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
            }
        }
        eprintln!(
            "[live {label} NativeGraph] rms_norm [{r}x{w}] (eps={eps}) max_abs_err = {max_abs_err:.3e}"
        );
        assert!(
            max_abs_err < 1e-4,
            "rms_norm live {label} parity failed: max_abs_err={max_abs_err:.3e} >= 1e-4"
        );
    }

    // -----------------------------------------------------------------------
    // 4. Live Metal execution + numerical parity for `linear` (Q4_0) [M=4, N=32, K=128]:
    //    Packs real GGUF Q4_0 weight blocks (18 bytes / 32 elems: f16 scale +
    //    split-halves 4-bit nibbles with offset 8), runs live in NativeGraph,
    //    and verifies numerical parity against host Q4_0 reference.
    // -----------------------------------------------------------------------
    {
        let m: usize = 4;
        let n: usize = 32;
        let k: usize = 128;
        let q4_0_repr = OperandFormat::from_registry_name("gguf_q4_0")
            .expect("gguf_q4_0 registered")
            .repr();
        let info = module
            .entries()
            .iter()
            .find(|e| e.name == "linear")
            .expect("entry `linear` in embedded seismic-std");
        let logical = module
            .entry(info.id, &bindings_for("linear"))
            .expect("instantiate `linear`");

        let (prepared, _artifact) = prepare_from_logical_entry(
            &device,
            &module,
            info.id,
            &logical,
            AdmitContract::Standard,
            1,
            &options,
            &lowering_ctx,
        )
        .expect("prepare_from_logical_entry for `linear` (Q4_0) on GPU");

        let kernel = Arc::new(prepared);
        let mut draft = NativeGraphDraft::new(&device);
        let dims = [("M", m as u64), ("N", n as u64), ("K", k as u64)];
        let x_port = draft
            .port_for(&kernel, "x", &dims)
            .expect("declare linear `x` port");
        let weight_port = draft
            .port_for(&kernel, "weight", &dims)
            .expect("declare linear `weight` port");
        let y_port = draft
            .port_for(&kernel, "y", &dims)
            .expect("declare linear `y` port");

        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(x_port.reference());
        args.push_result_tensor(weight_port.reference());
        args.push_result_tensor(y_port.reference());
        let _pending = draft
            .enqueue(&kernel, args)
            .expect("enqueue 4-layer compiled `linear` (Q4_0) into NativeGraphDraft");

        let plan = Arc::new(draft.seal().expect("seal `linear` NativeGraph"));

        let x_host: Vec<f32> = (0..(m * k))
            .map(|i| {
                let row = (i / k) as f32;
                let col = (i % k) as f32;
                ((col * 0.17 + row * 0.9).cos()) * 0.5
            })
            .collect();

        // Build deterministic GGUF Q4_0 blocks with exact power-of-two/half-representable scales.
        let blocks_per_row = k / 32;
        let mut w_bytes = Vec::with_capacity(n * blocks_per_row * 18);
        let mut w_dequant = vec![0.0_f32; n * k];
        // Pre-encoded IEEE-754 f16 scale table (exact in both f16 and f32):
        let f16_scales: [(u16, f32); 4] = [
            (0x3400, 0.25),   // 0.25
            (0x3000, 0.125),  // 0.125
            (0x3800, 0.5),    // 0.5
            (0x2C00, 0.0625), // 0.0625
        ];
        for row in 0..n {
            for blk in 0..blocks_per_row {
                let (d_bits, d_f32) = f16_scales[(row + blk) % f16_scales.len()];
                w_bytes.extend_from_slice(&d_bits.to_le_bytes());
                for j in 0..16 {
                    let lo = ((row * 7 + blk * 3 + j * 5) % 16) as u8;
                    let hi = ((row * 11 + blk * 5 + j * 3 + 1) % 16) as u8;
                    w_bytes.push((hi << 4) | lo);
                    w_dequant[row * k + blk * 32 + j] = ((lo as i32) - 8) as f32 * d_f32;
                    w_dequant[row * k + blk * 32 + 16 + j] = ((hi as i32) - 8) as f32 * d_f32;
                }
            }
        }
        let y_init = vec![-999.0_f32; m * n];

        let x_dev = Arc::new(
            TensorInner::from_host(
                &charges,
                f32_repr,
                &[m as u64, k as u64],
                &f32_slice_to_bytes(&x_host),
            )
            .expect("upload linear `x`"),
        );
        let w_dev = Arc::new(
            TensorInner::from_host(&charges, q4_0_repr, &[n as u64, k as u64], &w_bytes)
                .expect("upload linear Q4_0 `weight`"),
        );
        let y_dev = Arc::new(
            TensorInner::from_host(
                &charges,
                f32_repr,
                &[m as u64, n as u64],
                &f32_slice_to_bytes(&y_init),
            )
            .expect("allocate linear `y`"),
        );

        let mut bindings = plan.bindings();
        bindings
            .set(&charges, x_port, x_dev)
            .expect("bind linear `x`");
        bindings
            .set(&charges, weight_port, w_dev)
            .expect("bind linear `weight`");
        bindings
            .set(&charges, y_port, y_dev.clone())
            .expect("bind linear `y`");

        let mut slot = plan.new_slot(&charges).expect("allocate linear graph slot");
        let outputs = plan
            .new_outputs(&charges)
            .expect("allocate linear graph outputs");
        let run = slot
            .attach(bindings, outputs)
            .expect("attach linear graph bindings");
        let (_outputs, completion) = run.submit().expect("submit linear Q4_0 NativeGraph on GPU");
        completion
            .wait()
            .expect("wait for linear Q4_0 GPU completion");

        let actual = bytes_to_f32_vec(&y_dev.read_to_host().expect("readback linear `y`"));
        assert_eq!(actual.len(), m * n);
        let mut max_abs_err = 0.0_f32;
        for row in 0..m {
            for col in 0..n {
                let mut expected = 0.0_f32;
                for kk in 0..k {
                    expected += x_host[row * k + kk] * w_dequant[col * k + kk];
                }
                let got = actual[row * n + col];
                assert!(
                    got.is_finite(),
                    "linear[{row},{col}] non-finite: got={got}, expected={expected}"
                );
                let err = (got - expected).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
            }
        }
        eprintln!(
            "[live {label} NativeGraph] linear Q4_0 [{m}x{n}x{k}] max_abs_err = {max_abs_err:.3e}"
        );
        assert!(
            max_abs_err < 1e-4,
            "linear Q4_0 live {label} parity failed: max_abs_err={max_abs_err:.3e} >= 1e-4"
        );
    }
}

#[test]
fn live_gpu_slab_indirection_reads_and_writes_across_slabs() {
    use std::sync::Arc;

    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_runtime::api::kernel::{
        prepare_from_logical_entry, EncodedScalar, EncodedWorkflowArgs,
    };
    use seismic_runtime::api::tensor::TensorInner;
    use seismic_runtime::memory::Charges;
    use seismic_runtime::native::graph::NativeGraphDraft;
    use seismic_runtime::pool::{Pool, PoolCharges, SlabFill, SlabGeometry, SlabStore};
    use seismic_topology::Contract;

    let _guard = gpu_test_guard();
    let Some((backend, device)) = open_gpu_test_device() else {
        eprintln!("skipping live GPU slab indirection test: no Metal or CUDA device available");
        return;
    };
    let label = gpu_backend_label(backend);
    let charges = Charges::tally(&device);

    // A generic `&slab` + `&slab mut` entry taking two slab tables with distinct
    // `rows_per_slab` scalars (`src_slab_rows` and `slab_rows`) plus BF16
    // narrow storage — exercises both prefix-matched and default slab-row
    // ABI word resolution and multi-slab load/store indirection.
    let source = SourceSet::new(vec![SourceFile {
        path: "slab_copy_scale.seismic".into(),
        text: r#"
fn slab_copy_scale[M, TS, TD, W](
    src: &slab tensor[TS, W] bf16,
    dst: &slab mut tensor[TD, W] f32,
    src_rows: &tensor[M] i32,
    dst_rows: &tensor[M] i32,
    scale: f32,
    src_slab_rows: u32,
    slab_rows: u32,
):
    for i in 0..M:
        let s = src_rows[i]
        let d = dst_rows[i]
        parallel for c in 0..W:
            dst[d, c] = f32(src[s, c]) * scale
"#
        .into(),
    }]);
    let module = check_source(source).expect("check slab_copy_scale");
    let entry_id = module
        .entries()
        .iter()
        .find(|e| e.name == "slab_copy_scale")
        .expect("slab_copy_scale entry")
        .id;
    let logical = module
        .entry(entry_id, &ElementBindings::default())
        .expect("instantiate slab_copy_scale");

    let (m, ts, td, w) = (6usize, 6usize, 9usize, 16usize);
    let src_slab_rows = 2u64;
    let dst_slab_rows = 3u64;
    let bf16_repr = dense(DType::BF16);
    let f32_repr = dense(DType::F32);
    let i32_repr = dense(DType::I32);

    // Two distinct slab tables (`src` and `dst`) with distinct leading extents
    // (`TS`, `TD`) require explicit `slab_rows_words` bindings rather than
    // positional guessing.
    let mut slab_ctx = LoweringContext::default();
    let mut next_word = logical.schema().dimensions().len();
    for param in logical.schema().parameters() {
        match &param.kind {
            seismic_lang::entry::ParameterKind::Tensor { axes, .. } => {
                next_word += axes.len() * 2;
            }
            seismic_lang::entry::ParameterKind::Scalar { .. }
            | seismic_lang::entry::ParameterKind::Index { .. } => {
                if param.name == "src_slab_rows" {
                    slab_ctx
                        .abi.slab_rows_words
                        .insert(seismic_loop_ir::TensorId(0), next_word);
                } else if param.name == "slab_rows" {
                    slab_ctx
                        .abi.slab_rows_words
                        .insert(seismic_loop_ir::TensorId(1), next_word);
                }
                next_word += 1;
            }
            seismic_lang::entry::ParameterKind::Range { .. } => {
                next_word += 2;
            }
        }
    }

    let (prepared, _artifact) = prepare_from_logical_entry(
        &device,
        &module,
        entry_id,
        &logical,
        AdmitContract::Standard,
        m as u32,
        &ScheduleProgramOptions::for_tests(),
        &slab_ctx,
    )
    .expect("compile and form slab_copy_scale through 4-layer bridge");
    let kernel = Arc::new(prepared);

    // Populate `src` (3 slabs x 2 rows of W bf16) via a lent contiguous tensor,
    // and `dst` (3 slabs x 3 rows of W f32) via pooled slabs with non-contiguous allocations.
    let mut expected_src = vec![0.0f32; ts * w];
    let mut src_bytes = Vec::with_capacity(ts * w * 2);
    for row in 0..ts {
        for col in 0..w {
            let val = ((row * 3 + col + 1) as f32) * 0.5;
            expected_src[row * w + col] = val;
            let bf16_bits = (val.to_bits() >> 16) as u16;
            src_bytes.extend_from_slice(&bf16_bits.to_le_bytes());
        }
    }
    let src_lent = Arc::new(
        TensorInner::from_host(&charges, bf16_repr, &[ts as u64, w as u64], &src_bytes)
            .expect("upload src lent tensor"),
    );

    let granule = 4096u64;
    let pool = Pool::open(
        &PoolCharges::one(&charges),
        Contract::DeviceOnly,
        granule,
        granule * 16,
    )
    .expect("open slab pool");
    let src_slab_bytes = src_slab_rows * (w as u64) * 2;
    let src_store = SlabStore::in_pool(
        &charges,
        &pool,
        SlabGeometry {
            rows_per_slab: src_slab_rows,
            logical_rows: ts as u64,
            capacity: ts / (src_slab_rows as usize),
            slab_bytes: src_slab_bytes,
            slab_alignment: 256,
            regions: vec![(bf16_repr, vec![w as u64], 0)],
        },
        &[src_lent],
    )
    .expect("create src slab store");

    let dst_slab_bytes = dst_slab_rows * (w as u64) * 4;
    let dst_store = SlabStore::in_pool(
        &charges,
        &pool,
        SlabGeometry {
            rows_per_slab: dst_slab_rows,
            logical_rows: td as u64,
            capacity: td / (dst_slab_rows as usize),
            slab_bytes: dst_slab_bytes,
            slab_alignment: 256,
            regions: vec![(f32_repr, vec![w as u64], 0)],
        },
        &[],
    )
    .expect("create dst slab store");
    dst_store
        .add_slabs(td / (dst_slab_rows as usize), SlabFill::Zeroed)
        .expect("allocate dst slabs");

    let src_view = Arc::new(src_store.logical_region(0).expect("src slab view"));
    let dst_view = Arc::new(dst_store.logical_region(0).expect("dst slab view"));

    // Permute rows across slab boundaries: src=[5, 0, 3, 2, 4, 1] -> dst=[8, 2, 5, 0, 7, 3].
    let src_row_indices: [i32; 6] = [5, 0, 3, 2, 4, 1];
    let dst_row_indices: [i32; 6] = [8, 2, 5, 0, 7, 3];
    let scale = 2.0f32;

    let src_idx_dev = Arc::new(
        TensorInner::from_host(
            &charges,
            i32_repr,
            &[m as u64],
            &src_row_indices
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("upload src_rows"),
    );
    let dst_idx_dev = Arc::new(
        TensorInner::from_host(
            &charges,
            i32_repr,
            &[m as u64],
            &dst_row_indices
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("upload dst_rows"),
    );

    let mut draft = NativeGraphDraft::new(&device);
    let dims = [
        ("M", m as u64),
        ("TS", ts as u64),
        ("TD", td as u64),
        ("W", w as u64),
    ];
    let src_port = draft
        .port_for(&kernel, "src", &dims)
        .expect("src port");
    let dst_port = draft
        .port_for(&kernel, "dst", &dims)
        .expect("dst port");
    let src_idx_port = draft
        .port_for(&kernel, "src_rows", &dims)
        .expect("src_idx port");
    let dst_idx_port = draft
        .port_for(&kernel, "dst_rows", &dims)
        .expect("dst_idx port");

    let mut args = EncodedWorkflowArgs::new();
    args.push_result_tensor(src_port.reference());
    args.push_result_tensor(dst_port.reference());
    args.push_result_tensor(src_idx_port.reference());
    args.push_result_tensor(dst_idx_port.reference());
    args.push_scalar(EncodedScalar::from_f32(scale));
    args.push_scalar(EncodedScalar::U32(src_slab_rows as u32));
    args.push_scalar(EncodedScalar::U32(dst_slab_rows as u32));
    let _pending = draft
        .enqueue(&kernel, args)
        .expect("enqueue 4-layer compiled slab_copy_scale");

    let plan = Arc::new(draft.seal().expect("seal slab_copy_scale NativeGraph"));
    let mut bindings = plan.bindings();
    bindings.set(&charges, src_port, src_view).expect("bind src slab");
    bindings.set(&charges, dst_port, dst_view).expect("bind dst slab");
    bindings.set(&charges, src_idx_port, src_idx_dev).expect("bind src_idx");
    bindings.set(&charges, dst_idx_port, dst_idx_dev).expect("bind dst_idx");

    let mut slot = plan.new_slot(&charges).expect("allocate slab graph slot");
    let outputs = plan.new_outputs(&charges).expect("allocate slab graph outputs");
    let run = slot.attach(bindings, outputs).expect("attach slab bindings");
    let (_outputs, completion) = run.submit().expect("submit slab_copy_scale on GPU");
    completion.wait().expect("wait for slab_copy_scale GPU completion");

    // Read back every destination slab and verify every permuted row matches exactly.
    for (&sr, &dr) in src_row_indices.iter().zip(&dst_row_indices) {
        let dr = dr as usize;
        let sr = sr as usize;
        let slab_idx = dr / (dst_slab_rows as usize);
        let local = dr % (dst_slab_rows as usize);
        let slab_host = bytes_to_f32_vec(
            &dst_store
                .slab_region(slab_idx, 0)
                .expect("read dst slab")
                .expect("dst slab backed")
                .read_to_host()
                .expect("host read dst slab"),
        );
        for col in 0..w {
            let got = slab_host[local * w + col];
            let exp = expected_src[sr * w + col] * scale;
            assert_eq!(
                got, exp,
                "[live {label}] slab_copy_scale mismatch at dst_row={dr} (slab={slab_idx}, local={local}), col={col}: got={got}, expected={exp}"
            );
        }
    }
    eprintln!("[live {label} NativeGraph] slab_copy_scale BF16->F32 multi-slab parity: EXACT MATCH");
}

#[test]
fn indirect_dispatch_grid_preserved_without_static_collapse() {
    use seismic_lang::checked::{LaunchGrid, NativeNatExpr};
    use seismic_loop_ir::{lift_entry, SymExpr, TensorId, ValId};
    use seismic_runtime::compile_bridge::{
        resolve_dispatch_grid, validate_step_graph_for_native_route, NativeLaunchDispatch,
    };
    use seismic_schedule::{
        DispatchGrid, PlanBuilder, PlanOptimality, ResourceBudget, ScheduledGraph, StepNode,
        StepNodeId,
    };
    use std::collections::HashMap;

    let entry = std_entry("gelu", &bindings_for("gelu"));
    let mut program = lift_entry(&entry, AdmitContract::Standard);
    program.work_domains.clear();

    let (target, _caps) = metal_3_2_target(1);
    let mut builder = PlanBuilder::new(&program, target);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let producer = builder
        .push_kernel(
            ScheduledGraph { nodes: Vec::new() },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget,
        )
        .expect("push producer kernel");
    let cmd_tensor = TensorId(42);
    let m_param = ValId(7);
    let k_top = SymExpr::Const(4);
    let max_grid_x = SymExpr::Mul(Box::new(SymExpr::Param(m_param)), Box::new(k_top));
    let consumer = builder
        .push_kernel(
            ScheduledGraph { nodes: Vec::new() },
            DispatchGrid::Indirect {
                command_tensor: cmd_tensor,
                producer_step: producer,
                max_grid: [max_grid_x, SymExpr::Const(1), SymExpr::Const(1)],
            },
            [64, 1, 1],
            budget,
        )
        .expect("push indirect consumer kernel");

    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("build indirect StepGraph artifact");
    assert_eq!(artifact.step_graph().nodes().len(), 2);
    assert!(
        !artifact.step_graph().edges().is_empty(),
        "PlanBuilder must emit data dependency edge from producer to indirect consumer"
    );
    validate_step_graph_for_native_route("indirect_moe", &artifact)
        .expect("pure-kernel indirect StepGraph is valid for native route");

    let indirect_grid = match &artifact.step_graph().nodes()[consumer.0] {
        StepNode::Kernel(k) => k.grid(),
        other => panic!("expected Kernel node, got {other:?}"),
    };

    // 1. Parameter-backed indirect command tensor preserves LaunchGrid::Parameter
    //    and lowers its explicit symbolic `max_grid` upper bound cleanly.
    let mut param_names = HashMap::new();
    param_names.insert(cmd_tensor, "moe_dispatch_cmd".to_string());
    let mut param_nat_exprs = HashMap::new();
    param_nat_exprs.insert(m_param, NativeNatExpr::Parameter("M".to_string()));
    let expected_bound_x = NativeNatExpr::Mul(
        Box::new(NativeNatExpr::Parameter("M".to_string())),
        Box::new(NativeNatExpr::Constant(4)),
    );
    let resolved_param = resolve_dispatch_grid(
        "indirect_moe",
        indirect_grid,
        &HashMap::new(),
        &param_nat_exprs,
        &param_names,
        &HashMap::new(),
    )
    .expect("parameter-backed indirect grid resolves");
    assert!(resolved_param.is_indirect());
    assert_eq!(
        resolved_param,
        NativeLaunchDispatch::Indirect {
            command_tensor: cmd_tensor,
            producer_step: producer,
            grid: LaunchGrid::Parameter("moe_dispatch_cmd".to_string()),
            byte_offset: 0,
            bound_groups: [
                expected_bound_x.clone(),
                NativeNatExpr::Constant(1),
                NativeNatExpr::Constant(1),
            ],
        }
    );
    let (groups, launch_grid) = resolved_param.to_native_launch_grid();
    assert_eq!(
        launch_grid,
        Some(LaunchGrid::Parameter("moe_dispatch_cmd".to_string())),
        "indirect dispatch must wire LaunchGrid rather than dropping to None"
    );
    assert_ne!(
        groups,
        [
            NativeNatExpr::Constant(1),
            NativeNatExpr::Constant(1),
            NativeNatExpr::Constant(1),
        ],
        "indirect dispatch bound must not collapse to static [1, 1, 1]"
    );

    // 2. Scratch-backed indirect command tensor preserves LaunchGrid::Scratch.
    let mut scratch_names = HashMap::new();
    scratch_names.insert(cmd_tensor, "indirect_grid_t42".to_string());
    let resolved_scratch = resolve_dispatch_grid(
        "indirect_moe",
        indirect_grid,
        &HashMap::new(),
        &param_nat_exprs,
        &HashMap::new(),
        &scratch_names,
    )
    .expect("scratch-backed indirect grid resolves");
    assert_eq!(
        resolved_scratch.to_native_launch_grid().1,
        Some(LaunchGrid::Scratch("indirect_grid_t42".to_string()))
    );

    // 3. Unresolved indirect command tensor must fail closed (never collapse to [1, 1, 1]).
    let err = resolve_dispatch_grid(
        "indirect_moe",
        indirect_grid,
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::new(),
    )
    .expect_err("unresolved indirect command tensor must fail closed");
    assert!(
        matches!(
            err,
            CompileBridgeError::UnsupportedIndirectGrid {
                command_tensor,
                producer_step,
                ..
            } if command_tensor == cmd_tensor && producer_step == StepNodeId(0)
        ),
        "expected UnsupportedIndirectGrid, got {err:?}"
    );
}

#[test]
fn step_graph_protocol_nodes_preserved_and_fail_closed_on_native_route() {
    use seismic_loop_ir::{
        lift_entry, Block, ControlScopeId, PureExpr, SymExpr, TensorId, ValId, WorkDomainId,
    };
    use seismic_runtime::compile_bridge::{
        extract_protocol_steps, lower_step_graph_protocol_plan,
        validate_step_graph_for_native_route, CompiledProtocolKind,
    };
    use seismic_runtime::native::timeline::TimelineNode;
    use seismic_schedule::{
        DispatchGrid, PageProtocolNode, PlanBuilder, PlanOptimality, ProtocolNode, ResourceBudget,
        ScheduledGraph, SlotRingLayout, StepEdgeKind, StepNodeId,
    };

    let entry = std_entry("gelu", &bindings_for("gelu"));
    let mut program = lift_entry(&entry, AdmitContract::Standard);
    program.work_domains.clear();

    let empty_block = || Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts: Vec::new(),
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    let make_proto = |slot: u32, generation: u64| ProtocolNode {
        slot_tensor: TensorId(slot),
        stamp_expr: PureExpr::Val(ValId(0)),
        generation,
        slot_layout: SlotRingLayout::default(),
        failure_tensor: None,
        cancel_supported: true,
        slot_reusable_while_issued: false,
        on_success: empty_block(),
        on_failure: empty_block(),
    };

    let (target, _caps) = vulkan_1_3_target(1);
    let mut builder = PlanBuilder::new(&program, target.clone());
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };
    let k0 = builder
        .push_kernel(
            ScheduledGraph { nodes: Vec::new() },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget,
        )
        .expect("push k0");
    let pub_id = builder.push_host_publish(make_proto(10, 1));
    let wait_id = builder.push_host_wait(make_proto(10, 1));
    let req_id = builder.push_request_pages(PageProtocolNode::new(make_proto(11, 2), 2));
    let await_id = builder.push_await_pages(PageProtocolNode::new(make_proto(11, 2), 2));
    builder.push_edge(k0, pub_id, StepEdgeKind::Data);
    builder.push_edge(pub_id, wait_id, StepEdgeKind::PublishToWait);
    builder.push_edge(k0, req_id, StepEdgeKind::Data);
    builder.push_edge(req_id, await_id, StepEdgeKind::RequestToAwait);

    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("build protocol StepGraph");

    let steps = extract_protocol_steps(artifact.step_graph());
    assert_eq!(steps.len(), 4);
    assert_eq!(steps[0].step_node, pub_id);
    assert!(matches!(steps[0].kind, CompiledProtocolKind::HostPublish(_)));
    assert_eq!(steps[1].step_node, wait_id);
    assert!(matches!(steps[1].kind, CompiledProtocolKind::HostWait(_)));
    assert_eq!(steps[2].step_node, req_id);
    assert!(matches!(
        &steps[2].kind,
        CompiledProtocolKind::RequestPages(p) if p.lookahead_depth == 2 && p.generation() == 2
    ));
    assert_eq!(steps[3].step_node, await_id);
    assert!(matches!(
        &steps[3].kind,
        CompiledProtocolKind::AwaitPages(p) if p.lookahead_depth == 2 && p.generation() == 2
    ));

    // CT-5: HostPublish, HostWait, RequestPages, and AwaitPages must validate
    // and lower cleanly into a typed CompiledStepProtocolPlan instead of failing closed.
    validate_step_graph_for_native_route("routed_step", &artifact)
        .expect("CT-5: valid StepGraph protocol nodes must lower cleanly on NativeRoute");
    let plan = lower_step_graph_protocol_plan("routed_step", &artifact)
        .expect("lower StepGraph protocol plan");
    assert_eq!(plan.launch_count, 1);
    assert_eq!(plan.phases.len(), 1);
    assert_eq!(plan.phases[0].launch_range, 0..1);
    assert!(plan.has_host_publish());
    assert!(plan.has_host_wait());
    assert!(plan.has_page_protocol());
    assert!(plan.requires_host_park());
    assert_eq!(plan.steps.len(), 4);
    assert_eq!(plan.steps[0].step_node, pub_id);
    assert_eq!(plan.steps[0].before_launch, 1);
    assert_eq!(plan.steps[0].timeline_node, TimelineNode::Publish);
    assert_eq!(plan.steps[1].step_node, wait_id);
    assert_eq!(plan.steps[1].before_launch, 1);
    assert_eq!(plan.steps[1].timeline_node, TimelineNode::Park);
    assert_eq!(plan.steps[2].step_node, req_id);
    assert_eq!(plan.steps[2].before_launch, 1);
    assert_eq!(plan.steps[2].timeline_node, TimelineNode::Signal);
    assert_eq!(plan.steps[3].step_node, await_id);
    assert_eq!(plan.steps[3].before_launch, 1);
    assert_eq!(plan.steps[3].timeline_node, TimelineNode::Wait);

    // In-dispatch wait MUST still fail closed on targets without in-dispatch host polling.
    let mut vk_builder = PlanBuilder::new(&program, target);
    let wait_kernel = vk_builder
        .push_kernel_with_in_dispatch_wait(
            ScheduledGraph { nodes: Vec::new() },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget,
            make_proto(12, 3),
        )
        .expect("push kernel with in_dispatch_wait");
    let vk_artifact = vk_builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("build in-dispatch wait artifact");
    let vk_err = validate_step_graph_for_native_route("vk_poll", &vk_artifact)
        .expect_err("in-dispatch wait must fail closed when target lacks host poll");
    assert_eq!(
        vk_err,
        CompileBridgeError::UnsupportedProtocolNode {
            entry_name: "vk_poll".to_string(),
            step_node: StepNodeId(wait_kernel.0),
            kind: "InDispatchWait",
        }
    );
}

/// Discriminating end-to-end integration test verifying that `DagScratchPlan`
/// is the single executable source of truth across `compile_bridge.rs` and
/// `lower.rs`:
///
/// Exercises ONE `CompiledArtifact` / `DagScratchPlan` with:
/// - (a) One intermediate value (`ValId(10)` <-> `TensorId(100)`, disjoint
///       numeric namespaces) forwarded locally (`local_forwarding: Some(Shared)`)
///       AND published externally (`external_slot: Some(GlobalSlot)`),
/// - (b) Two independent CTAs (`grid = [2, 1, 1]`) writing distinct sentinel
///       payloads (`1001.0` vs `2002.0`) into per-CTA private scratch
///       (`ValId(20)` <-> `TensorId(200)`, `ValueReplicationScope::Cta`),
/// - (c) Tight staging SMEM budget on the exact same `StageDag`/`FusedLaunchPlan`
///       that forces `ValId(10)`'s local forwarding to spill to `Global`,
/// - (d) Actual emitted PTX SMEM/global byte offsets, bound `scratch_workspace`
///       size, and live 2-CTA execution verifying non-aliasing sentinel outputs
///       and exact SMEM/global byte offsets against that exact same artifact.
#[test]
fn dag_scratch_plan_executable_mixed_fanout_per_cta_and_staging_spill() {
    use std::cell::RefCell;
    use std::collections::{HashMap, HashSet};

    use seismic_codegen::lower::lower_scheduled_kernel;
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_codegen::DirectLaunchAbi;
    use seismic_codegen::{AtomicRmw, KernelMeta, MemScope, SimtBuilder, SimtCmp};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp, PureExpr,
        RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl, TensorId,
        TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_runtime::compile_bridge::plan_scratch_workspace_from_artifact;
    use seismic_schedule::{
        compute_launch_live_boundaries, plan_dag_scratch, verify_partition_and_scratch_plan,
        DagStage, DispatchGrid, ExecutionMapping, FusedLaunch, FusedLaunchPlan, FusionRule,
        FusionStage, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph,
        ScheduledNode, ScheduledNodeKind, ScratchTier, StageAccess, StageDag, StagePattern,
        StepEdgeKind, StepNode, ValFootprint, ValueReplicationScope, ValueResidency,
    };

    /// Lightweight software `SimtBuilder` evaluator that executes lowered
    /// kernels CTA-by-CTA against real byte buffers and records every SMEM and
    /// global byte offset accessed.
    struct EvalState {
        buffers: Vec<Vec<u8>>,
        smem: Vec<u8>,
        staging_smem_bytes: u32,
        smem_cursor: u32,
        meta: Option<KernelMeta>,
        shared_allocs: Vec<(String, u32, u32)>,
        smem_writes: Vec<(u32, f32)>,
        smem_reads: Vec<(u32, f32)>,
        global_writes: Vec<(usize, u64, f32)>,
        global_reads: Vec<(usize, u64, f32)>,
    }

    struct SimtEval {
        ctaid_x: u32,
        state: RefCell<EvalState>,
    }

    impl SimtEval {
        fn new(ctaid_x: u32, buffers: Vec<Vec<u8>>, staging_smem_bytes: u32, max_smem: u32) -> Self {
            Self {
                ctaid_x,
                state: RefCell::new(EvalState {
                    buffers,
                    smem: vec![0u8; max_smem as usize],
                    staging_smem_bytes,
                    smem_cursor: staging_smem_bytes,
                    meta: None,
                    shared_allocs: Vec::new(),
                    smem_writes: Vec::new(),
                    smem_reads: Vec::new(),
                    global_writes: Vec::new(),
                    global_reads: Vec::new(),
                }),
            }
        }

        fn decode_ptr(ptr: u64) -> (usize, u64) {
            ((ptr >> 40) as usize, ptr & ((1u64 << 40) - 1))
        }

        fn encode_ptr(ord: usize, off: u64) -> u64 {
            ((ord as u64) << 40) | off
        }
    }

    impl SimtBuilder for SimtEval {
        type U16 = u16;
        type U32 = u32;
        type S32 = i32;
        type U64 = u64;
        type F32 = f32;
        type F16x2 = u32;
        type BF16x2 = u32;
        type Pred = bool;
        type MmaAcc = ();
        type MmaFrag = ();

        fn set_kernel_meta(&self, meta: KernelMeta) {
            self.state.borrow_mut().meta = Some(meta);
        }
        fn load_buf_base(&self, ordinal: usize) -> u64 {
            Self::encode_ptr(ordinal, 0)
        }
        fn load_param_u32(&self, _word_idx: usize) -> u32 {
            0
        }
        fn load_param_u64(&self, _word_idx: usize) -> u64 {
            0
        }
        fn load_param_f32(&self, _word_idx: usize) -> f32 {
            0.0
        }
        fn const_u32(&self, v: u32) -> u32 {
            v
        }
        fn const_s32(&self, v: i32) -> i32 {
            v
        }
        fn const_u64(&self, v: u64) -> u64 {
            v
        }
        fn const_f32(&self, v: f32) -> f32 {
            v
        }
        fn const_pred(&self, v: bool) -> bool {
            v
        }
        fn alloc_f32(&self, init: f32) -> f32 {
            init
        }
        fn assign_f32(&self, _dst: f32, _val: f32) {}
        fn alloc_f16x2(&self, init: u32) -> u32 {
            init
        }
        fn assign_f16x2(&self, _dst: u32, _val: u32) {}
        fn alloc_u32(&self, init: u32) -> u32 {
            init
        }
        fn assign_u32(&self, _dst: u32, _val: u32) {}
        fn alloc_u64(&self, init: u64) -> u64 {
            init
        }
        fn assign_u64(&self, _dst: u64, _val: u64) {}
        fn add_u32(&self, a: u32, b: u32) -> u32 {
            a.wrapping_add(b)
        }
        fn sub_u32(&self, a: u32, b: u32) -> u32 {
            a.wrapping_sub(b)
        }
        fn mul_u32(&self, a: u32, b: u32) -> u32 {
            a.wrapping_mul(b)
        }
        fn div_u32(&self, a: u32, b: u32) -> u32 {
            if b == 0 { 0 } else { a / b }
        }
        fn rem_u32(&self, a: u32, b: u32) -> u32 {
            if b == 0 { 0 } else { a % b }
        }
        fn rem_u64_u32(&self, lhs: u64, rhs: u32) -> u32 {
            (lhs % u64::from(rhs)) as u32
        }
        fn sub_u64(&self, a: u64, b: u64) -> u64 {
            a.wrapping_sub(b)
        }
        fn mul_u64(&self, a: u64, b: u64) -> u64 {
            a.wrapping_mul(b)
        }
        fn shr_u64(&self, a: u64, shift: u32) -> u64 {
            a >> (shift & 63)
        }
        fn div_u64(&self, a: u64, b: u64) -> u64 {
            a / b
        }
        fn rem_u64(&self, a: u64, b: u64) -> u64 {
            a % b
        }
        fn mul_wide_u32(&self, a: u32, b: u32) -> u64 {
            u64::from(a) * u64::from(b)
        }
        fn shl_u32(&self, a: u32, shift: u32) -> u32 {
            a << shift
        }
        fn shr_u32(&self, a: u32, shift: u32) -> u32 {
            a >> shift
        }
        fn shr_i32(&self, a: u32, shift: u32) -> u32 {
            ((a as i32).wrapping_shr(shift)) as u32
        }
        fn and_u32(&self, a: u32, b: u32) -> u32 {
            a & b
        }
        fn or_u32(&self, a: u32, b: u32) -> u32 {
            a | b
        }
        fn xor_u32(&self, a: u32, b: u32) -> u32 {
            a ^ b
        }
        fn not_u32(&self, a: u32) -> u32 {
            !a
        }
        fn min_u32(&self, a: u32, b: u32) -> u32 {
            a.min(b)
        }
        fn max_u32(&self, a: u32, b: u32) -> u32 {
            a.max(b)
        }
        fn min_i32(&self, a: u32, b: u32) -> u32 {
            (a as i32).min(b as i32) as u32
        }
        fn max_i32(&self, a: u32, b: u32) -> u32 {
            (a as i32).max(b as i32) as u32
        }
        fn lop3_u32(&self, _a: u32, _b: u32, _c: u32, _imm_lut: u8) -> u32 {
            unimplemented!()
        }
        fn prmt_u32(&self, _a: u32, _b: u32, _selector: u32) -> u32 {
            unimplemented!()
        }
        fn add_f32(&self, a: f32, b: f32) -> f32 {
            a + b
        }
        fn mul_f32(&self, a: f32, b: f32) -> f32 {
            a * b
        }
        fn sqrt_f32(&self, a: f32) -> f32 {
            a.sqrt()
        }
        fn div_f32(&self, a: f32, b: f32) -> f32 {
            a / b
        }
        fn fma_f32(&self, a: f32, b: f32, c: f32) -> f32 {
            a.mul_add(b, c)
        }
        fn max_f32(&self, a: f32, b: f32) -> f32 {
            a.max(b)
        }
        fn exp2_f32(&self, a: f32) -> f32 {
            a.exp2()
        }
        fn log_f32(&self, a: f32) -> f32 {
            a.ln()
        }
        fn cos_f32(&self, a: f32) -> f32 {
            a.cos()
        }
        fn sin_f32(&self, a: f32) -> f32 {
            a.sin()
        }
        fn rsqrt_f32(&self, a: f32) -> f32 {
            1.0 / a.sqrt()
        }
        fn cvt_u32_to_u64(&self, v: u32) -> u64 {
            u64::from(v)
        }
        fn cvt_u64_to_u32(&self, v: u64) -> u32 {
            v as u32
        }
        fn cvt_f16_to_f32(&self, _bits: u16) -> f32 {
            unimplemented!()
        }
        fn cvt_f32_to_f16(&self, _v: f32) -> u16 {
            unimplemented!()
        }
        fn cvt_bf16_to_f32(&self, _bits: u16) -> f32 {
            unimplemented!()
        }
        fn cvt_f32_to_bf16(&self, _v: f32) -> u16 {
            unimplemented!()
        }
        fn cvt_s32_to_f32(&self, v: i32) -> f32 {
            v as f32
        }
        fn cvt_f32_to_s32_rz(&self, v: f32) -> i32 {
            v as i32
        }
        fn bitcast_u32_to_f32(&self, v: u32) -> f32 {
            f32::from_bits(v)
        }
        fn bitcast_f32_to_u32(&self, v: f32) -> u32 {
            v.to_bits()
        }
        fn bitcast_s32_to_u32(&self, v: i32) -> u32 {
            v as u32
        }
        fn bitcast_u32_to_f16x2(&self, _v: u32) -> u32 {
            unimplemented!()
        }
        fn bitcast_u32_to_bf16x2(&self, _v: u32) -> u32 {
            unimplemented!()
        }
        fn fma_f16x2(&self, _a: u32, _b: u32, _c: u32) -> u32 {
            unimplemented!()
        }
        fn fma_bf16x2(&self, _a: u32, _b: u32, _c: u32) -> u32 {
            unimplemented!()
        }
        fn f16x2_sum_to_f32(&self, _v: u32) -> f32 {
            unimplemented!()
        }
        fn cvt_e2m1x2_f16x2(&self, _packed_u32: u32, _pair_idx: u8) -> Result<u32, String> {
            unimplemented!()
        }
        fn cmp_u32(&self, op: SimtCmp, a: u32, b: u32) -> bool {
            match op {
                SimtCmp::Eq => a == b,
                SimtCmp::Ne => a != b,
                SimtCmp::Lt => a < b,
                SimtCmp::Le => a <= b,
                SimtCmp::Gt => a > b,
                SimtCmp::Ge => a >= b,
            }
        }
        fn cmp_u64(&self, op: SimtCmp, a: u64, b: u64) -> bool {
            match op {
                SimtCmp::Eq => a == b,
                SimtCmp::Ne => a != b,
                SimtCmp::Lt => a < b,
                SimtCmp::Le => a <= b,
                SimtCmp::Gt => a > b,
                SimtCmp::Ge => a >= b,
            }
        }
        fn and_pred(&self, a: bool, b: bool) -> bool {
            a && b
        }
        fn selp_u32(&self, t: u32, f: u32, p: bool) -> u32 {
            if p { t } else { f }
        }
        fn selp_f32(&self, t: f32, f: f32, p: bool) -> f32 {
            if p { t } else { f }
        }
        fn if_else<F1, F2>(&self, pred: bool, then_fn: F1, else_fn: F2) -> Result<(), String>
        where
            F1: FnOnce(&Self) -> Result<(), String>,
            F2: FnOnce(&Self) -> Result<(), String>,
        {
            if pred { then_fn(self) } else { else_fn(self) }
        }
        fn for_loop_u32<F>(
            &self,
            init: u32,
            limit: u32,
            _step: u32,
            _unroll: Option<u32>,
            body: F,
        ) -> Result<(), String>
        where
            F: FnOnce(&Self, u32) -> Result<(), String>,
        {
            if init < limit {
                body(self, init)?;
            }
            Ok(())
        }
        fn while_loop<FC, FB>(&self, _cond: FC, _body: FB) -> Result<(), String>
        where
            FC: FnOnce(&Self) -> Result<bool, String>,
            FB: FnOnce(&Self) -> Result<(), String>,
        {
            unimplemented!()
        }
        fn add_base_u64(&self, base: u64, byte_delta: u64) -> u64 {
            let (ord, off) = Self::decode_ptr(base);
            Self::encode_ptr(ord, off.checked_add(byte_delta).expect("ptr overflow"))
        }
        fn ld_global_v4_u32(&self, _base: u64, _byte_offset: u32, _streaming: bool) -> [u32; 4] {
            unimplemented!()
        }
        fn ld_global_u8(&self, base: u64, byte_offset: u32) -> u32 {
            let (ord, off) = Self::decode_ptr(base);
            let idx = (off + u64::from(byte_offset)) as usize;
            u32::from(self.state.borrow().buffers[ord][idx])
        }
        fn st_global_u8(&self, base: u64, byte_offset: u32, val: u32) {
            let (ord, off) = Self::decode_ptr(base);
            let idx = (off + u64::from(byte_offset)) as usize;
            self.state.borrow_mut().buffers[ord][idx] = val as u8;
        }
        fn ld_global_u16(&self, _base: u64, _byte_offset: u32) -> u16 {
            unimplemented!()
        }
        fn st_global_u16(&self, _base: u64, _byte_offset: u32, _val: u16) {
            unimplemented!()
        }
        fn ld_global_u32(&self, base: u64, byte_offset: u32, _streaming: bool) -> u32 {
            let (ord, off) = Self::decode_ptr(base);
            let idx = (off + u64::from(byte_offset)) as usize;
            let s = self.state.borrow();
            u32::from_le_bytes(s.buffers[ord][idx..idx + 4].try_into().unwrap())
        }
        fn st_global_u32(&self, base: u64, byte_offset: u32, val: u32) {
            let (ord, off) = Self::decode_ptr(base);
            let idx = (off + u64::from(byte_offset)) as usize;
            self.state.borrow_mut().buffers[ord][idx..idx + 4]
                .copy_from_slice(&val.to_le_bytes());
        }
        fn ld_global_f32(&self, base: u64, byte_offset: u32) -> f32 {
            let (ord, off) = Self::decode_ptr(base);
            let abs_off = off + u64::from(byte_offset);
            let idx = abs_off as usize;
            let mut s = self.state.borrow_mut();
            let val = f32::from_le_bytes(s.buffers[ord][idx..idx + 4].try_into().unwrap());
            s.global_reads.push((ord, abs_off, val));
            val
        }
        fn st_global_f32(&self, base: u64, byte_offset: u32, val: f32) {
            let (ord, off) = Self::decode_ptr(base);
            let abs_off = off + u64::from(byte_offset);
            let idx = abs_off as usize;
            let mut s = self.state.borrow_mut();
            assert!(
                idx + 4 <= s.buffers[ord].len(),
                "global write out of bounds: buf[{ord}] off={abs_off} len={}",
                s.buffers[ord].len()
            );
            s.buffers[ord][idx..idx + 4].copy_from_slice(&val.to_le_bytes());
            s.global_writes.push((ord, abs_off, val));
        }
        fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> u32 {
            let mut s = self.state.borrow_mut();
            let a = align.max(1);
            let base = s.smem_cursor.div_ceil(a) * a;
            let end = base + bytes;
            assert!(
                end as usize <= s.smem.len(),
                "SMEM alloc '{name}' [{base}..{end}) exceeds CTA cap {}",
                s.smem.len()
            );
            s.smem_cursor = end;
            s.shared_allocs.push((name.to_string(), base, bytes));
            base
        }
        fn ld_shared_u16(&self, smem_offset: u32) -> Result<u16, String> {
            let s = self.state.borrow();
            let idx = smem_offset as usize;
            Ok(u16::from_le_bytes(s.smem[idx..idx + 2].try_into().unwrap()))
        }
        fn st_shared_u16(&self, smem_offset: u32, val: u16) -> Result<(), String> {
            let mut s = self.state.borrow_mut();
            let idx = smem_offset as usize;
            s.smem[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        fn ld_shared_u32(&self, smem_offset: u32) -> u32 {
            let s = self.state.borrow();
            let idx = smem_offset as usize;
            u32::from_le_bytes(s.smem[idx..idx + 4].try_into().unwrap())
        }
        fn st_shared_u32(&self, smem_offset: u32, val: u32) {
            let mut s = self.state.borrow_mut();
            let idx = smem_offset as usize;
            s.smem[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
        }
        fn ld_shared_f32(&self, smem_offset: u32) -> f32 {
            let mut s = self.state.borrow_mut();
            assert!(
                smem_offset >= s.staging_smem_bytes,
                "SMEM read at {smem_offset} collided with staging region [0..{})",
                s.staging_smem_bytes
            );
            let idx = smem_offset as usize;
            let val = f32::from_le_bytes(s.smem[idx..idx + 4].try_into().unwrap());
            s.smem_reads.push((smem_offset, val));
            val
        }
        fn st_shared_f32(&self, smem_offset: u32, val: f32) {
            let mut s = self.state.borrow_mut();
            assert!(
                smem_offset >= s.staging_smem_bytes,
                "SMEM write at {smem_offset} collided with staging region [0..{})",
                s.staging_smem_bytes
            );
            let idx = smem_offset as usize;
            s.smem[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
            s.smem_writes.push((smem_offset, val));
        }
        fn cp_async_g2s_16b(&self, _: u32, _: u64, _: u32, _: bool) -> Result<(), String> {
            unimplemented!()
        }
        fn cp_async_commit(&self) -> Result<(), String> {
            unimplemented!()
        }
        fn cp_async_wait_group(&self, _: u32) -> Result<(), String> {
            unimplemented!()
        }
        fn load_acquire_u32(&self, _: MemScope, _: u64, _: u32) -> Result<u32, String> {
            unimplemented!()
        }
        fn load_acquire_u64(&self, _: MemScope, _: u64, _: u32) -> Result<u64, String> {
            unimplemented!()
        }
        fn store_release_u64(&self, _: MemScope, _: u64, _: u32, _: u64) -> Result<(), String> {
            unimplemented!()
        }
        fn atomic_rmw_u32(
            &self,
            _: AtomicRmw,
            _: MemScope,
            _: u64,
            _: u32,
            _: u32,
            _: Option<u32>,
        ) -> Result<u32, String> {
            unimplemented!()
        }
        fn barrier_explicit(
            &self,
            _exec: seismic_codegen::ExecScope,
            _mem: seismic_codegen::MemScope,
            _order: seismic_codegen::MemOrder,
            _domain: seismic_codegen::MemDomain,
        ) {
        }
        fn subgroup_size(&self) -> u32 {
            1
        }
        fn tid_x(&self) -> u32 {
            0
        }
        fn ctaid_x(&self) -> u32 {
            self.ctaid_x
        }
        fn ctaid_y(&self) -> u32 {
            0
        }
        fn ctaid_z(&self) -> u32 {
            0
        }
        fn shfl_bfly_f32(&self, val: f32, _offset: u32) -> f32 {
            val
        }
        fn shfl_idx_f32(&self, val: f32, _src_lane: u32) -> f32 {
            val
        }
        fn ldmatrix_x4(&self, _: u32, _: bool) -> Result<[u32; 4], String> {
            unimplemented!()
        }
        fn dp4a_s32(&self, _: u32, _: u32, _: i32) -> Result<i32, String> {
            unimplemented!()
        }
        fn mma_zero(&self, _: MmaSpec) -> Result<(), String> {
            unimplemented!()
        }
        fn mma_step(
            &self,
            _: MmaSpec,
            _: &seismic_codegen::MmaOperand<Self>,
            _: &seismic_codegen::MmaOperand<Self>,
            _: (),
            _: Option<seismic_codegen::MmaScaleOperand<Self>>,
        ) -> Result<(), String> {
            unimplemented!()
        }
        fn mma_store_shared(&self, _: MmaSpec, _: &(), _: u32, _: u32) -> Result<(), String> {
            unimplemented!()
        }
        fn mma_store_global_masked(&self, _: MmaSpec, _: &(), _: u64, _: u32, _: u64, _: u32, _: u32) -> Result<(), String> {
            unimplemented!()
        }
    }

    let f32_repr = dense(DType::F32);
    let make_tensor = |id: u32, elems: i64, role: TensorRole| TensorDecl {
        id: TensorId(id),
        role,
        view: PhysicalView {
            storage: StorageId(id),
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(elems)],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        },
    };

    // Disjoint SSA ValId (10, 20) vs TensorId (100, 200) namespaces!
    let t_out_local = TensorId(0);
    let t_out_ext = TensorId(1);
    let t_out_cta = TensorId(2);
    let t_mixed_scratch = TensorId(100);
    let t_cta_scratch = TensorId(200);
    let val_mixed = ValId(10);
    let val_cta = ValId(20);
    let ax_cta = AxisId(0);

    // Stage 0 (Launch 0): produce mixed fan-out intermediate `TensorId(100)` (`ValId(10)`) = 42.5
    let s0_store = Stmt::Store {
        tensor: t_mixed_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        value: PureExpr::Const(ReferenceScalar::F32(42.5f32.to_bits())),
        scope: ControlScopeId(0),
    };
    // Stage 1 (Launch 0): intra-group consumer reads `TensorId(100)[0]` + 1.0 -> `out_local[cta]`
    let s1_load = Stmt::Load {
        dst: ValId(11),
        tensor: t_mixed_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        dtype: DType::F32,
        scope: ControlScopeId(0),
        component: None,
    };
    let s1_add = Stmt::Let {
        dst: ValId(12),
        dtype: DType::F32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Add,
            dtype: DType::F32,
            lhs: Box::new(PureExpr::Val(ValId(11))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
        },
    };
    let s1_store = Stmt::Store {
        tensor: t_out_local,
        indices: vec![PureExpr::Axis(ax_cta)],
        value: PureExpr::Val(ValId(12)),
        scope: ControlScopeId(0),
    };
    // Stage 2 (Launch 0): per-CTA private scratch producer writes distinct sentinel
    // `1001.0 * (cta + 1)` into `TensorId(200)[0]` (CTA 0 -> 1001.0, CTA 1 -> 2002.0).
    let s2_cta_plus1 = Stmt::Let {
        dst: ValId(21),
        dtype: DType::U32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Add,
            dtype: DType::U32,
            lhs: Box::new(PureExpr::Axis(ax_cta)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
        },
    };
    let s2_cta_f32 = Stmt::Let {
        dst: ValId(22),
        dtype: DType::F32,
        expr: PureExpr::Cast {
            arg: Box::new(PureExpr::Val(ValId(21))),
            from: DType::U32,
            to: DType::F32,
        },
    };
    let s2_payload = Stmt::Let {
        dst: ValId(23),
        dtype: DType::F32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Mul,
            dtype: DType::F32,
            lhs: Box::new(PureExpr::Val(ValId(22))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1001.0f32.to_bits()))),
        },
    };
    let s2_store = Stmt::Store {
        tensor: t_cta_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        value: PureExpr::Val(ValId(23)),
        scope: ControlScopeId(0),
    };
    // Stage 3 (Launch 1): per-CTA private scratch consumer reads `TensorId(200)[0]` -> `out_cta[cta]`
    let s3_load = Stmt::Load {
        dst: ValId(24),
        tensor: t_cta_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        dtype: DType::F32,
        scope: ControlScopeId(0),
        component: None,
    };
    let s3_store = Stmt::Store {
        tensor: t_out_cta,
        indices: vec![PureExpr::Axis(ax_cta)],
        value: PureExpr::Val(ValId(24)),
        scope: ControlScopeId(0),
    };
    // Stage 4 (Launch 1): cross-launch external consumer reads `TensorId(100)[0]` + 100.0 -> `out_ext[0]`
    let s4_load = Stmt::Load {
        dst: ValId(13),
        tensor: t_mixed_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        dtype: DType::F32,
        scope: ControlScopeId(0),
        component: None,
    };
    let s4_add = Stmt::Let {
        dst: ValId(14),
        dtype: DType::F32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Add,
            dtype: DType::F32,
            lhs: Box::new(PureExpr::Val(ValId(13))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(100.0f32.to_bits()))),
        },
    };
    let s4_store = Stmt::Store {
        tensor: t_out_ext,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        value: PureExpr::Val(ValId(14)),
        scope: ControlScopeId(0),
    };

    let program = LoopProgram {
        source_hash: 0x0D1A_65C0,
        admit: AdmitContract::Standard,
        params: Vec::new(),
        tensors: vec![
            make_tensor(0, 2, TensorRole::Output),
            make_tensor(1, 1, TensorRole::Output),
            make_tensor(2, 2, TensorRole::Output),
            make_tensor(100, 4, TensorRole::Scratch),
            make_tensor(200, 4, TensorRole::Scratch),
        ],
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Parallel,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![
                (StmtId(0), s0_store),
                (StmtId(1), s1_load),
                (StmtId(2), s1_add),
                (StmtId(3), s1_store),
                (StmtId(4), s2_cta_plus1),
                (StmtId(5), s2_cta_f32),
                (StmtId(6), s2_payload),
                (StmtId(7), s2_store),
                (StmtId(8), s3_load),
                (StmtId(9), s3_store),
                (StmtId(10), s4_load),
                (StmtId(11), s4_add),
                (StmtId(12), s4_store),
            ],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(vec![
            RegionValue::Tensor(t_out_local),
            RegionValue::Tensor(t_out_ext),
            RegionValue::Tensor(t_out_cta),
        ]),
        use_edges: Vec::new(),
    };

    let base_budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
    };
    let gpu_mapping = ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    };

    let node0 = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(0)],
            parallel_output_axes: vec![0],
        },
        outputs: vec![ResultEdge {
            val: val_mixed,
            residency: ValueResidency::Global(t_mixed_scratch),
            consumers: vec![1],
        }],
    };
    let node1 = ScheduledNode {
        work_domains: Vec::new(),
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(1), StmtId(2), StmtId(3)],
            parallel_output_axes: vec![0],
        },
        outputs: Vec::new(),
    };
    let node2 = ScheduledNode {
        work_domains: Vec::new(),
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(4), StmtId(5), StmtId(6), StmtId(7)],
            parallel_output_axes: vec![0],
        },
        outputs: vec![ResultEdge {
            val: val_cta,
            residency: ValueResidency::Global(t_cta_scratch),
            consumers: Vec::new(),
        }],
    };
    let node3 = ScheduledNode {
        work_domains: Vec::new(),
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(8), StmtId(9)],
            parallel_output_axes: vec![0],
        },
        outputs: Vec::new(),
    };
    let node4 = ScheduledNode {
        work_domains: Vec::new(),
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(10), StmtId(11), StmtId(12)],
            parallel_output_axes: vec![0],
        },
        outputs: Vec::new(),
    };

    let make_dag_stage = |node: ScheduledNode,
                          pattern: StagePattern,
                          access: StageAccess,
                          reads_t: Vec<TensorId>,
                          writes_t: Vec<TensorId>,
                          reads_v: Vec<ValId>,
                          writes_v: Vec<ValId>| DagStage {
        stage: FusionStage {
            node,
            access,
            output_tile_extent: 4,
            split_k: 1,
        },
        pattern,
        reads_tensors: reads_t,
        writes_tensors: writes_t,
        reads_vals: reads_v,
        writes_vals: writes_v,
        storage_aliases: Vec::new(),
        has_observable_effect: false,
        tensor_bytes: HashMap::from([(t_mixed_scratch, 16), (t_cta_scratch, 16)]),
        budget: base_budget,
        block_threads: 1,
        batch_m: 1,
        consumer_cta_fanout: 1,
    };

    let dag = StageDag::from_stages(vec![
        make_dag_stage(
            node0.clone(),
            StagePattern::Pointwise,
            StageAccess::Root,
            vec![],
            vec![t_mixed_scratch],
            vec![],
            vec![val_mixed],
        ),
        make_dag_stage(
            node1.clone(),
            StagePattern::Contraction,
            StageAccess::Root,
            vec![t_mixed_scratch],
            vec![t_out_local],
            vec![val_mixed],
            vec![],
        ),
        make_dag_stage(
            node2.clone(),
            StagePattern::Pointwise,
            StageAccess::Root,
            vec![],
            vec![t_cta_scratch],
            vec![],
            vec![val_cta],
        ),
        make_dag_stage(
            node3.clone(),
            StagePattern::Pointwise,
            StageAccess::Root,
            vec![t_cta_scratch],
            vec![t_out_cta],
            vec![val_cta],
            vec![],
        ),
        make_dag_stage(
            node4.clone(),
            StagePattern::Pointwise,
            StageAccess::Root,
            vec![t_mixed_scratch],
            vec![t_out_ext],
            vec![val_mixed],
            vec![],
        ),
    ])
    .expect("build StageDag");

    // Launch 0 fuses Stages [0, 1, 2] with PrologueInline (0 -> 1) so `val_mixed`
    // requires `Shared` local forwarding AND external `GlobalSlot` publication
    // for Launch 1 (Stage 4). Launch 1 holds Stages [3, 4].
    let launches = vec![
        FusedLaunch {
            graph: ScheduledGraph {
                nodes: vec![node0, node1, node2],
            },
            stage_indices: vec![0, 1, 2],
            applied_rules: vec![(0, 1, FusionRule::PrologueInline)],
            output_residencies: Vec::new(),
        },
        FusedLaunch {
            graph: ScheduledGraph {
                nodes: vec![node3, node4],
            },
            stage_indices: vec![3, 4],
            applied_rules: Vec::new(),
            output_residencies: Vec::new(),
        },
    ];
    let group_boundaries = compute_launch_live_boundaries(&dag, &launches);
    let fused_plan = FusedLaunchPlan {
        launches,
        cuts: Vec::new(),
        group_boundaries,
    };

    let val_footprints = HashMap::from([
        (
            seismic_schedule::ScratchValueKey::Ssa(val_mixed),
            ValFootprint::static_bytes(4, 4, ValueReplicationScope::Invocation),
        ),
        (
            seismic_schedule::ScratchValueKey::Ssa(val_cta),
            ValFootprint::static_bytes(4, 4, ValueReplicationScope::Cta),
        ),
    ]);

    let (mut target, _caps) = cuda_sm120_target(1);
    target.max_smem_bytes_per_cta = 4096;
    target.max_smem_bytes_per_sm = 4096;

    // Helper to build a `CompiledArtifact` for a given `launch_staging_smem_bytes`,
    // derive `scratch_workspace` + `LaunchScratchLayout` through `compile_bridge`,
    // emit PTX, and run live 2-CTA execution.
    let run_scenario = |staging_l0: u32| {
        let scratch_plan = plan_dag_scratch(
            &dag,
            &fused_plan,
            &val_footprints,
            &[staging_l0, 0],
            &target,
        )
        .expect("plan_dag_scratch");
        verify_partition_and_scratch_plan(&dag, &fused_plan, &scratch_plan, &target)
            .expect("verify_partition_and_scratch_plan");

        // Verify explicit `ValId -> TensorId` mapping without namespace conflation.
        assert_eq!(scratch_plan.tensor_for_val(val_mixed), Some(t_mixed_scratch));
        assert_eq!(scratch_plan.tensor_for_val(val_cta), Some(t_cta_scratch));
        assert_eq!(scratch_plan.val_for_tensor(t_mixed_scratch), Some(val_mixed));
        assert_eq!(scratch_plan.val_for_tensor(t_cta_scratch), Some(val_cta));

        let grid_2cta =
            DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(1)]);
        let mut builder = PlanBuilder::new(&program, target.clone());
        let l0_budget = ResourceBudget {
            smem_bytes: scratch_plan.total_launch_smem_bytes(0),
            ..base_budget
        };
        let l1_budget = ResourceBudget {
            smem_bytes: scratch_plan.total_launch_smem_bytes(1),
            ..base_budget
        };
        builder.push_dag_scratch_plan(scratch_plan.clone());
        let k0 = builder
            .push_kernel(
                fused_plan.launches[0].graph.clone(),
                grid_2cta.clone(),
                [1, 1, 1],
                l0_budget,
            )
            .expect("push k0");
        let k1 = builder
            .push_kernel(
                fused_plan.launches[1].graph.clone(),
                grid_2cta,
                [1, 1, 1],
                l1_budget,
            )
            .expect("push k1");
        builder.push_edge(k0, k1, StepEdgeKind::Data);
        let artifact = builder
            .finish(PlanOptimality::CrossCutUnresolved { cuts: 1 })
            .expect("finish CompiledArtifact");

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(kernels.len(), 2);

        let mut ctx = LoweringContext::default().with_program(&program);
        ctx.abi.tensor_ordinals.insert(t_out_local, 0);
        ctx.abi.tensor_ordinals.insert(t_out_ext, 1);
        ctx.abi.tensor_ordinals.insert(t_out_cta, 2);

        let packed_scratch: Vec<&TensorDecl> = program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let workspace = plan_scratch_workspace_from_artifact(
            &program,
            &artifact,
            &kernels,
            &packed_scratch,
            &HashSet::new(),
            3,
            &mut ctx,
        )
        .expect("plan_scratch_workspace_from_artifact");
        assert!(workspace.workspace_allocated);
        assert_eq!(workspace.workspace_buffer_ordinal, Some(3));
        assert_eq!(
            workspace.workspace_total_bytes,
            SymExpr::Const((2 * scratch_plan.total_global_workspace_bytes) as i64),
            "bound scratch_workspace size must equal 2 CTAs * plan.total_global_workspace_bytes"
        );
        let ws_bytes = (2 * scratch_plan.total_global_workspace_bytes) as usize;

        // Emit PTX for Launch 0 and Launch 1 directly from the same artifact.
        let mut ptx_sources = Vec::new();
        for (idx, kernel) in kernels.iter().enumerate() {
            let mut kctx = ctx.clone().with_launch_scratch(workspace.launch_scratch_layouts[idx].clone());
            kctx.abi.launch_scratch = Some(workspace.launch_scratch_layouts[idx].clone());
            let emitter = PtxEmitter::new(
                PtxArch::Sm120,
                &format!("dag_scratch_k{idx}"),
                DirectLaunchAbi {
                    buffer_count: 4,
                    word_count: 0,
                },
            );
            lower_scheduled_kernel(&emitter, kernel, &kctx).expect("lower to PTX");
            ptx_sources.push(emitter.finish());
        }

        // Execute Launch 0 for CTA 0 and CTA 1, then Launch 1 for CTA 0 and CTA 1
        // against ONE shared `scratch_workspace` byte buffer of exact size `ws_bytes`.
        let mut buffers = vec![
            vec![0u8; 8],         // ord 0: out_local[2]
            vec![0u8; 4],         // ord 1: out_ext[1]
            vec![0u8; 8],         // ord 2: out_cta_priv[2]
            vec![0u8; ws_bytes],  // ord 3: scratch_workspace
        ];
        let mut l0_smem_writes = Vec::new();
        let mut l0_smem_reads = Vec::new();
        let mut ws_writes = Vec::new();
        let mut ws_reads = Vec::new();

        for (k_idx, kernel) in kernels.iter().enumerate() {
            let kctx = ctx
                .clone()
                .with_launch_scratch(workspace.launch_scratch_layouts[k_idx].clone());
            let staging = workspace.launch_scratch_layouts[k_idx].staging_smem_bytes;
            for cta in 0..2u32 {
                let eval = SimtEval::new(cta, buffers, staging, target.max_smem_bytes_per_cta);
                lower_scheduled_kernel(&eval, kernel, &kctx).expect("eval lowered kernel");
                let st = eval.state.into_inner();
                if k_idx == 0 {
                    l0_smem_writes.extend(st.smem_writes);
                    l0_smem_reads.extend(st.smem_reads);
                }
                for (ord, off, val) in st.global_writes {
                    if ord == 3 {
                        ws_writes.push((k_idx, cta, off, val));
                    }
                }
                for (ord, off, val) in st.global_reads {
                    if ord == 3 {
                        ws_reads.push((k_idx, cta, off, val));
                    }
                }
                buffers = st.buffers;
            }
        }

        let read_f32s = |buf: &[u8]| -> Vec<f32> {
            buf.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let out_local = read_f32s(&buffers[0]);
        let out_ext = read_f32s(&buffers[1]);
        let out_cta = read_f32s(&buffers[2]);

        (
            scratch_plan,
            ws_bytes,
            ptx_sources,
            l0_smem_writes,
            l0_smem_reads,
            ws_writes,
            ws_reads,
            out_local,
            out_ext,
            out_cta,
        )
    };

    // === Case 1: Ample SMEM budget (`staging_l0 = 256` out of 4096 B) ===
    // `val_mixed` gets BOTH `local_forwarding: Some(Shared)` AND `external_slot: Some(GlobalSlot)`.
    let (
        plan_shared,
        ws_bytes_shared,
        ptx_shared,
        l0_smem_writes,
        l0_smem_reads,
        ws_writes_shared,
        ws_reads_shared,
        out_local,
        out_ext,
        out_cta,
    ) = run_scenario(256);

    let mixed_alloc = plan_shared.allocation(val_mixed).expect("val_mixed alloc");
    let cta_alloc = plan_shared.allocation(val_cta).expect("val_cta alloc");
    assert_eq!(mixed_alloc.local_forwarding, Some(ScratchTier::Shared));
    let shared_slot = mixed_alloc
        .shared_slot
        .expect("mixed fan-out value must receive SharedSlot");
    let mixed_ext = mixed_alloc
        .external_slot
        .as_ref()
        .expect("mixed fan-out value must ALSO receive GlobalSlot");
    let cta_ext = cta_alloc
        .external_slot
        .as_ref()
        .expect("cross-launch per-CTA scratch must receive GlobalSlot");
    assert_ne!(mixed_ext.byte_offset, cta_ext.byte_offset);
    assert_eq!(ws_bytes_shared, 1024);

    // Verify PTX emits SMEM arena + local SMEM forwarding + external global publication + 64-bit CTA stride.
    assert!(
        ptx_shared[0].contains("dag_scratch_smem"),
        "Launch 0 PTX must allocate dag_scratch_smem:\n{}",
        ptx_shared[0]
    );
    assert!(
        ptx_shared[0].contains("st.shared.f32") && ptx_shared[0].contains("ld.shared.f32"),
        "Launch 0 PTX must locally forward via SMEM:\n{}",
        ptx_shared[0]
    );
    assert!(
        ptx_shared[0].contains("mul.wide.u32"),
        "Launch 0 PTX must compute 64-bit cta_id * cta_stride_bytes:\n{}",
        ptx_shared[0]
    );

    // Verify exact SMEM offsets (staging 256 + shared_slot.byte_offset) and zero intra-group global read of `val_mixed`.
    let expected_smem_off = 256 + shared_slot.byte_offset;
    assert_eq!(
        l0_smem_writes,
        vec![(expected_smem_off, 42.5), (expected_smem_off, 42.5)]
    );
    assert_eq!(
        l0_smem_reads,
        vec![(expected_smem_off, 42.5), (expected_smem_off, 42.5)]
    );
    assert!(
        ws_reads_shared.iter().all(|&(k, _, _, _)| k == 1),
        "Launch 0 intra-group consumer must read local SMEM, never global DRAM: {ws_reads_shared:?}"
    );
    // Verify exact global workspace offsets for mixed external slot + CTA 0 & CTA 1 private slots.
    // CTA-scoped zone stride is the sum of CTA-scoped slots (256 B), separate from the Invocation zone.
    let cta_stride = cta_ext
        .static_aligned_bytes()
        .expect("cta_ext aligned bytes");
    let mixed_off = mixed_ext
        .static_byte_offset()
        .expect("mixed_ext static offset");
    let cta_off = cta_ext.static_byte_offset().expect("cta_ext static offset");
    assert!(ws_writes_shared.contains(&(0, 0, mixed_off, 42.5)));
    assert!(ws_writes_shared.contains(&(0, 0, cta_off, 1001.0)));
    assert!(ws_writes_shared.contains(&(0, 1, cta_off + cta_stride, 2002.0)));
    assert!(ws_reads_shared.contains(&(1, 0, cta_off, 1001.0)));
    assert!(ws_reads_shared.contains(&(1, 1, cta_off + cta_stride, 2002.0)));
    assert!(ws_reads_shared.contains(&(1, 0, mixed_off, 42.5)));

    // Verify non-aliasing sentinel outputs across both CTAs and both launches!
    assert_eq!(out_local, vec![43.5, 43.5]);
    assert_eq!(out_ext, vec![142.5]);
    assert_eq!(out_cta, vec![1001.0, 2002.0]);

    // === Case 2: Tight staging SMEM budget (`staging_l0 = 4088`, leaving only 8 B < 16 B) ===
    // Forces `val_mixed` local forwarding to spill to `Global` on the EXACT same DAG/plan!
    let (
        plan_spilled,
        ws_bytes_spilled,
        ptx_spilled,
        spilled_smem_writes,
        spilled_smem_reads,
        _ws_writes_spilled,
        ws_reads_spilled,
        out_local_spilled,
        out_ext_spilled,
        out_cta_spilled,
    ) = run_scenario(4088);

    let mixed_spilled = plan_spilled
        .allocation(val_mixed)
        .expect("spilled val_mixed alloc");
    assert_eq!(mixed_spilled.local_forwarding, None);
    assert_eq!(mixed_spilled.shared_slot, None);
    assert!(mixed_spilled.external_slot.is_some());
    assert_eq!(plan_spilled.scratch_smem_bytes(0), 0);
    assert_eq!(ws_bytes_spilled, 1024);

    // Lowered PTX for Launch 0 must emit ZERO SMEM scratch when spilled to Global.
    assert!(
        !ptx_spilled[0].contains("dag_scratch_smem")
            && !ptx_spilled[0].contains("st.shared.f32")
            && !ptx_spilled[0].contains("ld.shared.f32"),
        "Spilled Launch 0 PTX must not emit shared scratch:\n{}",
        ptx_spilled[0]
    );
    assert!(spilled_smem_writes.is_empty());
    assert!(spilled_smem_reads.is_empty());
    // Now Launch 0's intra-group consumer reads `val_mixed` from `external_slot` in global workspace.
    assert!(
        ws_reads_spilled
            .iter()
            .any(|&(k, _, off, val)| k == 0 && off == mixed_off && val == 42.5),
        "Spilled Launch 0 consumer must read from exact external_slot offset: {ws_reads_spilled:?}"
    );
    // Exact same non-aliasing sentinel outputs preserved under spill!
    assert_eq!(out_local_spilled, vec![43.5, 43.5]);
    assert_eq!(out_ext_spilled, vec![142.5]);
    assert_eq!(out_cta_spilled, vec![1001.0, 2002.0]);
}

#[test]
fn symbolic_cta_workspace_max_and_indirect_grid_fail_closed() {
    use std::collections::{HashMap, HashSet};
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, RegionValue, SymExpr, TensorId, ValId, WorkDomainId,
    };
    use seismic_runtime::compile_bridge::plan_scratch_workspace_from_artifact;
    use seismic_schedule::{
        DagScratchPlan, DispatchGrid, GlobalSlot, GroupLiveBoundary, PlanBuilder, PlanOptimality,
        ResourceBudget, ScheduledGraph, ScratchTier, StepNode, StepNodeId, ValFootprint,
        ValScratchAllocation, ValueReplicationScope, GLOBAL_WORKSPACE_ALIGN,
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
        source_hash: 0x51AB_CAFE,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        admit: AdmitContract::Standard,
        work_domains: vec![],
    };

    let (target, _caps) = cuda_sm120_target(1);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    // (a) Two launches sharing CTA-private global scratch with symbolic grids
    //     M and 2*M must size Plan 0's workspace to max(M, 2*M) * stride, and
    //     Plan 1 following it must receive a symbolic non-zero arena base (never 0).
    let m_sym = SymExpr::Param(ValId(100));
    let two_m_sym = SymExpr::Mul(Box::new(SymExpr::Const(2)), Box::new(m_sym.clone()));
    let stride = GLOBAL_WORKSPACE_ALIGN;

    let mut plan0_allocs = HashMap::new();
    plan0_allocs.insert(
        seismic_schedule::ScratchValueKey::Ssa(ValId(1)),
        ValScratchAllocation {
            key: seismic_schedule::ScratchValueKey::Ssa(ValId(1)),
            producer_stage: 0,
            producer_launch: 0,
            tier: ScratchTier::Global,
            byte_offset: 0,
            byte_len: 16,
            aligned_bytes: stride,
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(0, 16, stride)),
            footprint: ValFootprint::Static {
                elem_bytes: 4,
                elem_count: 4,
                scope: ValueReplicationScope::Cta,
            },
        },
    );
    let plan0 = DagScratchPlan {
        allocations: plan0_allocs,
        val_tensors: [(ValId(1), TensorId(10))].into_iter().collect(),
        group_boundaries: vec![
            GroupLiveBoundary {
                launch_idx: 0,
                stage_indices: vec![0],
                live_ins: vec![],
                live_outs: vec![seismic_schedule::ScratchValueKey::Ssa(ValId(1))],
                internal_vals: vec![],
            },
            GroupLiveBoundary {
                launch_idx: 1,
                stage_indices: vec![1],
                live_ins: vec![seismic_schedule::ScratchValueKey::Ssa(ValId(1))],
                live_outs: vec![],
                internal_vals: vec![],
            },
        ],
        launch_staging_smem_bytes: vec![0, 0],
        launch_smem_bytes: vec![0, 0],
        total_global_workspace_bytes: stride,
        total_workspace_bytes: SymExpr::Const(stride as i64),
    };

    let mut plan1_allocs = HashMap::new();
    plan1_allocs.insert(
        seismic_schedule::ScratchValueKey::Ssa(ValId(2)),
        ValScratchAllocation {
            key: seismic_schedule::ScratchValueKey::Ssa(ValId(2)),
            producer_stage: 0,
            producer_launch: 0,
            tier: ScratchTier::Global,
            byte_offset: 0,
            byte_len: 16,
            aligned_bytes: stride,
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(0, 16, stride)),
            footprint: ValFootprint::Static {
                elem_bytes: 4,
                elem_count: 4,
                scope: ValueReplicationScope::Invocation,
            },
        },
    );
    let plan1 = DagScratchPlan {
        allocations: plan1_allocs,
        val_tensors: [(ValId(2), TensorId(11))].into_iter().collect(),
        group_boundaries: vec![GroupLiveBoundary {
            launch_idx: 0,
            stage_indices: vec![0],
            live_ins: vec![],
            live_outs: vec![seismic_schedule::ScratchValueKey::Ssa(ValId(2))],
            internal_vals: vec![],
        }],
        launch_staging_smem_bytes: vec![0],
        launch_smem_bytes: vec![0],
        total_global_workspace_bytes: stride,
        total_workspace_bytes: SymExpr::Const(stride as i64),
    };

    let mut pb = PlanBuilder::new(&program, target.clone());
    pb.push_kernel(
        ScheduledGraph { nodes: vec![] },
        DispatchGrid::Direct([m_sym.clone(), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget.clone(),
    )
    .expect("push launch 0");
    pb.push_kernel(
        ScheduledGraph { nodes: vec![] },
        DispatchGrid::Direct([two_m_sym.clone(), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget.clone(),
    )
    .expect("push launch 1");
    pb.push_kernel(
        ScheduledGraph { nodes: vec![] },
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget.clone(),
    )
    .expect("push launch 2");
    pb.push_dag_scratch_plan(plan0.clone());
    pb.push_dag_scratch_plan(plan1);
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish symbolic artifact");

    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let mut ctx = LoweringContext::default();
    let ws = plan_scratch_workspace_from_artifact(
        &program,
        &artifact,
        &kernels,
        &[],
        &HashSet::new(),
        0,
        &mut ctx,
    )
    .expect("symbolic CTA workspace plans cleanly");

    let expected_plan0_bytes = SymExpr::Mul(
        Box::new(SymExpr::Max(Box::new(m_sym.clone()), Box::new(two_m_sym.clone()))),
        Box::new(SymExpr::Const(stride as i64)),
    );
    let expected_total_bytes = SymExpr::Add(
        Box::new(expected_plan0_bytes.clone()),
        Box::new(SymExpr::Const(stride as i64)),
    );
    assert_eq!(
        ws.workspace_total_bytes, expected_total_bytes,
        "workspace must size Plan 0 to max(M, 2*M) * stride and accumulate Plan 1 symbolically"
    );
    // Plan 1's arena base must be the symbolic end of Plan 0 — NEVER 0!
    assert_eq!(
        ws.launch_scratch_layouts[2].global_arena_base, expected_plan0_bytes,
        "second arena after symbolic arena must never fall back to base 0"
    );

    // (b) An indirect grid with CTA-private global scratch and no positive
    //     replica envelope (`max_grid = [0, 0, 0]`) MUST fail closed before issue!
    let mut pb_ind = PlanBuilder::new(&program, target.clone());
    pb_ind
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget.clone(),
        )
        .expect("push producer launch 0");
    pb_ind
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Indirect {
                command_tensor: TensorId(99),
                producer_step: StepNodeId(0),
                max_grid: [SymExpr::Const(0), SymExpr::Const(0), SymExpr::Const(0)],
            },
            [32, 1, 1],
            budget.clone(),
        )
        .expect("push indirect launch 1");
    pb_ind.push_dag_scratch_plan(plan0.clone());
    let artifact_ind = pb_ind
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish indirect artifact");
    let kernels_ind: Vec<_> = artifact_ind
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let mut ctx_ind = LoweringContext::default();
    let err = plan_scratch_workspace_from_artifact(
        &program,
        &artifact_ind,
        &kernels_ind,
        &[],
        &HashSet::new(),
        0,
        &mut ctx_ind,
    )
    .expect_err("indirect grid with CTA-private global scratch and zero envelope must fail closed");
    assert!(
        matches!(
            err,
            CompileBridgeError::UnsupportedIndirectGrid {
                command_tensor: TensorId(99),
                producer_step: StepNodeId(0),
                ..
            }
        ),
        "expected UnsupportedIndirectGrid, got {err:?}"
    );

    // (c) An indirect grid WITH an explicit positive symbolic `max_grid`
    //     envelope (`[2*M, 1, 1]`) succeeds and sizes CTA-private scratch cleanly!
    let mut pb_ind_ok = PlanBuilder::new(&program, target);
    pb_ind_ok
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Direct([m_sym.clone(), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget.clone(),
        )
        .expect("push producer launch 0");
    pb_ind_ok
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Indirect {
                command_tensor: TensorId(99),
                producer_step: StepNodeId(0),
                max_grid: [two_m_sym.clone(), SymExpr::Const(1), SymExpr::Const(1)],
            },
            [32, 1, 1],
            budget,
        )
        .expect("push bounded indirect launch 1");
    pb_ind_ok.push_dag_scratch_plan(plan0);
    let artifact_ind_ok = pb_ind_ok
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish bounded indirect artifact");
    let kernels_ind_ok: Vec<_> = artifact_ind_ok
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let mut ctx_ind_ok = LoweringContext::default();
    let ws_ind_ok = plan_scratch_workspace_from_artifact(
        &program,
        &artifact_ind_ok,
        &kernels_ind_ok,
        &[],
        &HashSet::new(),
        0,
        &mut ctx_ind_ok,
    )
    .expect("bounded indirect CTA workspace must succeed");
    assert_eq!(ws_ind_ok.workspace_total_bytes, expected_plan0_bytes);
}

#[test]
fn dag_scratch_cta_privatization_covers_transitive_val_def_slot_refs() {
    use seismic_codegen::lower::LoweringContext;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, PureExpr, RegionValue, Stmt, StmtId, SymExpr,
        TensorId, ValId, WorkDomainId,
    };
    use seismic_runtime::compile_bridge::plan_scratch_workspace_from_artifact;
    use seismic_schedule::{
        DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot, GroupLiveBoundary, PlanBuilder,
        PlanOptimality, ResourceBudget, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
        ScratchTier, ScratchValueKey, StepNode, ValFootprint, ValScratchAllocation,
        ValueReplicationScope,
    };
    use std::collections::{HashMap, HashSet};

    let program = LoopProgram {
        source_hash: 0x51AB_C7A1,
        admit: AdmitContract::Standard,
        params: vec![],
        tensors: vec![],
        work_domains: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
    };
    let (target, _caps) = cuda_sm120_target(1);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    let mut allocs = HashMap::new();
    allocs.insert(
        ScratchValueKey::Ssa(ValId(1)),
        ValScratchAllocation {
            key: ScratchValueKey::Ssa(ValId(1)),
            tier: ScratchTier::Global,
            producer_stage: 0,
            producer_launch: 0,
            footprint: ValFootprint::from_static_bytes(16, ValueReplicationScope::Cta),
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(256, 16, 256)),
            byte_offset: 256,
            byte_len: 16,
            aligned_bytes: 256,
        },
    );
    let plan = DagScratchPlan {
        allocations: allocs,
        val_tensors: HashMap::new(),
        group_boundaries: vec![
            GroupLiveBoundary {
                launch_idx: 0,
                stage_indices: vec![0],
                live_ins: vec![],
                live_outs: vec![ScratchValueKey::Ssa(ValId(1))],
                internal_vals: vec![],
            },
            GroupLiveBoundary {
                launch_idx: 1,
                stage_indices: vec![1],
                live_ins: vec![],
                live_outs: vec![],
                internal_vals: vec![],
            },
        ],
        launch_staging_smem_bytes: vec![0, 0],
        launch_smem_bytes: vec![0, 0],
        total_global_workspace_bytes: 512,
        total_workspace_bytes: SymExpr::Const(512),
    };

    let launch1_node = ScheduledNode {
        work_domains: vec![],
        kind: ScheduledNodeKind::ControlOrScalar {
            block: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(20),
                    Stmt::Let {
                        dst: ValId(3),
                        expr: PureExpr::Val(ValId(2)),
                        dtype: DType::F32,
                    },
                )],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        },
        mapping: ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 0,
        },
        outputs: vec![],
    };

    let mut pb = PlanBuilder::new(&program, target);
    pb.push_kernel(
        ScheduledGraph { nodes: vec![] },
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget.clone(),
    )
    .expect("push launch 0");
    pb.push_kernel(
        ScheduledGraph {
            nodes: vec![launch1_node],
        },
        DispatchGrid::Direct([SymExpr::Const(8), SymExpr::Const(2), SymExpr::Const(1)]),
        [32, 1, 1],
        budget,
    )
    .expect("push launch 1");
    pb.push_dag_scratch_plan(plan);
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish artifact");
    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();

    let mut ctx = LoweringContext::default();
    ctx.index = seismic_codegen::lower::ProgramIndex::builder()
        .val_def(
            ValId(2),
            Stmt::Let {
                dst: ValId(2),
                expr: PureExpr::Val(ValId(1)),
                dtype: DType::F32,
            },
        )
        .build();

    let ws = plan_scratch_workspace_from_artifact(
        &program,
        &artifact,
        &kernels,
        &[],
        &HashSet::new(),
        0,
        &mut ctx,
    )
    .expect("plan_scratch_workspace_from_artifact");
    assert_eq!(ws.launch_scratch_layouts.len(), 2);
    assert_eq!(
        ws.launch_scratch_layouts[1].cta_privatization,
        Some((
            [SymExpr::Const(8), SymExpr::Const(2), SymExpr::Const(1)],
            SymExpr::Const(512),
        ))
    );
}

#[test]
fn routed_step_msl_uses_abi_strides_and_valid_words() {
    let src = r#"
fn routed_step[T](step: &mut tensor[5] i32, sequence: &tensor[5] i32, guesses: &tensor[T, 2] i32)
    where T >= 0 and T <= 32:
    let front = sequence[2]
    let mut kinds = u32(0)
    if T >= 1:
        for row in 1..T:
            if ((u32(front) >> u32(row)) & u32(1)) != u32(0):
                kinds = kinds | (u32(guesses[row - 1, 1]) << u32(row * 2))
    step[0] = sequence[0]
    step[1] = sequence[1]
    step[2] = front
    step[3] = i32(kinds)
    step[4] = sequence[4]
"#;
    let source = seismic_lang::checked::SourceSet::new(vec![seismic_lang::checked::SourceFile {
        path: "routed_step.seismic".into(),
        text: src.into(),
    }]);
    let module = check_source(source).expect("check routed_step");
    let info = &module.entries()[0];
    let entry = module
        .entry(info.id, &ElementBindings::default())
        .expect("instantiate routed_step");
    let (target, caps) = metal_3_2_target(1);
    let compiled = compile_logical_entry(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect("compile routed_step to MSL");
    let msl = &compiled.source.text;
    assert!(msl.contains("seismic_words[7]"), "must read guesses stride_0 (word 7):\n{msl}");
    assert!(msl.contains("seismic_words[8]"), "must read guesses stride_1 (word 8):\n{msl}");

    // When a GPU is present, execute `routed_step` live with `T = 2`,
    // `front = 0b10`, `guesses = [[7, 1], [9, 2]]` and verify `step[3] == 4`.
    use seismic_runtime::api::kernel::{prepare_from_logical_entry, EncodedWorkflowArgs};
    use seismic_runtime::api::tensor::TensorInner;
    use seismic_runtime::memory::Charges;
    use seismic_runtime::native::graph::NativeGraphDraft;
    use std::sync::Arc;
    let _guard = gpu_test_guard();
    if let Some((_backend, device)) = open_gpu_test_device() {
        let charges = Charges::tally(&device);
        let (prepared, _artifact) = prepare_from_logical_entry(
            &device,
            &module,
            info.id,
            &entry,
            AdmitContract::Standard,
            1,
            &ScheduleProgramOptions::for_tests(),
            &LoweringContext::default(),
        )
        .expect("prepare routed_step on GPU");
        let kernel = Arc::new(prepared);
        let i32_repr = dense(DType::I32);
        let mut draft = NativeGraphDraft::new(&device);
        let dims = [("T", 2u64)];
        let step_port = draft.port_for(&kernel, "step", &dims).unwrap();
        let seq_port = draft.port_for(&kernel, "sequence", &dims).unwrap();
        let guesses_port = draft.port_for(&kernel, "guesses", &dims).unwrap();
        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(step_port.reference());
        args.push_result_tensor(seq_port.reference());
        args.push_result_tensor(guesses_port.reference());
        let _pending = draft.enqueue(&kernel, args).unwrap();
        let plan = Arc::new(draft.seal().unwrap());

        let to_bytes = |v: &[i32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let step_dev = Arc::new(
            TensorInner::from_host(&charges, i32_repr, &[5], &to_bytes(&[0, 0, 0, 0, 0])).unwrap(),
        );
        let seq_dev = Arc::new(
            TensorInner::from_host(&charges, i32_repr, &[5], &to_bytes(&[1, 0, 2, 0, 0])).unwrap(),
        );
        let guesses_dev = Arc::new(
            TensorInner::from_host(&charges, i32_repr, &[2, 2], &to_bytes(&[7, 1, 9, 2])).unwrap(),
        );
        let mut bindings = plan.bindings();
        bindings.set(&charges, step_port, step_dev.clone()).unwrap();
        bindings.set(&charges, seq_port, seq_dev).unwrap();
        bindings.set(&charges, guesses_port, guesses_dev).unwrap();
        let mut slot = plan.new_slot(&charges).unwrap();
        let outputs = plan.new_outputs(&charges).unwrap();
        let (_out, completion) = slot.attach(bindings, outputs).unwrap().submit().unwrap();
        completion.wait().unwrap();

        let bytes = step_dev.read_to_host().unwrap();
        let got: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, vec![1, 0, 2, 4, 0], "routed_step output mismatch; MSL:\n{msl}");
    }
}

#[test]
fn inkling_head_prep_msl_and_live_parity() {
    let src = r#"
fn inkling_head_prep[M, HQ, HK, HV, HR, W, DR, SQ, SK, SR, C](
    q: &tensor[M, HQ, W] f32, q_scale: &tensor[SQ, W] f32,
    k: &tensor[M, HK, W] f32, k_scale: &tensor[SK, W] f32,
    v: &tensor[M, HV, W] f32,
    r: &tensor[M, HR, DR] f32, r_scale: &tensor[SR, DR] f32,
    coordinates: &tensor[M, C] i32,
    q_threshold: f32, q_epsilon: f32,
    k_threshold: f32, k_epsilon: f32,
    v_epsilon: f32,
    r_threshold: f32, r_epsilon: f32,
    log_floor: f32, log_alpha: f32)
    -> (tensor[M, HQ, W] f32, tensor[M, HK, W] f32, tensor[M, HV, W] f32, tensor[M, HR, DR] f32)
    where SQ >= 0 and (SQ == 0 or SQ == 1 or SQ == HQ) and SK >= 0 and (SK == 0 or SK == 1 or SK == HK) and SR >= 0 and (SR == 0 or SR == 1 or SR == HR) and HV >= 0 and (HV == 0 or HV == HK) and HR >= 0 and DR >= 0 and W >= 1 and C >= 1 and (HQ + HK + HV + HR) >= 1:
    let mut q_out = tensor[M, HQ, W] f32
    let mut k_out = tensor[M, HK, W] f32
    let mut v_out = tensor[M, HV, W] f32
    let mut r_out = tensor[M, HR, DR] f32
    parallel for row in 0..M:
        let mut tau = f32(1.0)
        if log_alpha != 0.0:
            let ratio = (f32(coordinates[row, 0]) + 1.0) / log_floor
            tau = 1.0 + log_alpha * log(max(1.0, ratio))
        parallel for head in 0..HQ:
            let mut sq = f32(0.0)
            for c in 0..W:
                let mut val = f32(q[row, head, c])
                if SQ > 0:
                    val = val * q_scale[head % SQ, c]
                sq = fma(val, val, sq)
            let clip = min(1.0, q_threshold / (sqrt(sq) + q_epsilon))
            let factor = clip * tau
            for c in 0..W:
                let mut val = f32(q[row, head, c])
                if SQ > 0:
                    val = val * q_scale[head % SQ, c]
                q_out[row, head, c] = val * factor
        parallel for head in 0..HK:
            let mut sq = f32(0.0)
            for c in 0..W:
                let mut val = f32(k[row, head, c])
                if SK > 0:
                    val = val * k_scale[head % SK, c]
                sq = fma(val, val, sq)
            let clip = min(1.0, k_threshold / (sqrt(sq) + k_epsilon))
            for c in 0..W:
                let mut val = f32(k[row, head, c])
                if SK > 0:
                    val = val * k_scale[head % SK, c]
                k_out[row, head, c] = val * clip
        parallel for head in 0..HV:
            let mut sq = f32(0.0)
            for c in 0..W:
                let val = f32(v[row, head, c])
                sq = fma(val, val, sq)
            let inv = rsqrt(sq / f32(W) + v_epsilon)
            for c in 0..W:
                v_out[row, head, c] = f32(v[row, head, c]) * inv
        parallel for head in 0..HR:
            let mut sq = f32(0.0)
            for d in 0..DR:
                let mut val = f32(r[row, head, d])
                if SR > 0:
                    val = val * r_scale[head % SR, d]
                sq = fma(val, val, sq)
            let clip = min(1.0, r_threshold / (sqrt(sq) + r_epsilon))
            let factor = clip * tau
            for d in 0..DR:
                let mut val = f32(r[row, head, d])
                if SR > 0:
                    val = val * r_scale[head % SR, d]
                r_out[row, head, d] = val * factor
    return q_out, k_out, v_out, r_out
"#;
    let source = seismic_lang::checked::SourceSet::new(vec![seismic_lang::checked::SourceFile {
        path: "inkling_head_prep.seismic".into(),
        text: src.into(),
    }]);
    let module = check_source(source).expect("check inkling_head_prep");
    let info = &module.entries()[0];
    let entry = module
        .entry(info.id, &ElementBindings::default())
        .expect("instantiate inkling_head_prep");
    let (target, caps) = metal_3_2_target(1);
    let compiled = compile_logical_entry(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect("compile inkling_head_prep to MSL");
    let msl = &compiled.source.text;

    use seismic_runtime::api::kernel::{
        prepare_from_logical_entry, EncodedScalar, EncodedWorkflowArgs,
    };
    use seismic_runtime::api::tensor::TensorInner;
    use seismic_runtime::memory::Charges;
    use seismic_runtime::native::graph::NativeGraphDraft;
    use std::sync::Arc;
    let _guard = gpu_test_guard();
    if let Some((_backend, device)) = open_gpu_test_device() {
        let charges = Charges::tally(&device);
        let (prepared, _artifact) = prepare_from_logical_entry(
            &device,
            &module,
            info.id,
            &entry,
            AdmitContract::Standard,
            1,
            &ScheduleProgramOptions::for_tests(),
            &LoweringContext::default(),
        )
        .expect("prepare inkling_head_prep on GPU");
        let kernel = Arc::new(prepared);
        let f32_repr = dense(DType::F32);
        let i32_repr = dense(DType::I32);
        let (m, hq, hk, hv, hr, w, dr, sq, sk, sr, c_dim) =
            (2u64, 4u64, 2u64, 2u64, 0u64, 8u64, 0u64, 4u64, 2u64, 0u64, 4u64);
        let dims = [
            ("M", m), ("HQ", hq), ("HK", hk), ("HV", hv), ("HR", hr),
            ("W", w), ("DR", dr), ("SQ", sq), ("SK", sk), ("SR", sr), ("C", c_dim),
        ];
        let mut draft = NativeGraphDraft::new(&device);
        let q_p = draft.port_for(&kernel, "q", &dims).unwrap();
        let qs_p = draft.port_for(&kernel, "q_scale", &dims).unwrap();
        let k_p = draft.port_for(&kernel, "k", &dims).unwrap();
        let ks_p = draft.port_for(&kernel, "k_scale", &dims).unwrap();
        let v_p = draft.port_for(&kernel, "v", &dims).unwrap();
        let r_p = draft.port_for(&kernel, "r", &dims).unwrap();
        let rs_p = draft.port_for(&kernel, "r_scale", &dims).unwrap();
        let co_p = draft.port_for(&kernel, "coordinates", &dims).unwrap();
        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(q_p.reference());
        args.push_result_tensor(qs_p.reference());
        args.push_result_tensor(k_p.reference());
        args.push_result_tensor(ks_p.reference());
        args.push_result_tensor(v_p.reference());
        args.push_result_tensor(r_p.reference());
        args.push_result_tensor(rs_p.reference());
        args.push_result_tensor(co_p.reference());
        for &s in &[10.0f32, 1e-6, 10.0, 1e-6, 1e-6, 10.0, 1e-6, 8192.0, 0.1] {
            args.push_scalar(EncodedScalar::from_f32(s));
        }
        let mut outs = draft.enqueue(&kernel, args).unwrap();
        let q_ref = outs.take();
        let k_ref = outs.take();
        let v_ref = outs.take();
        let r_ref = outs.take();
        draft.export(q_ref).unwrap();
        draft.export(k_ref).unwrap();
        draft.export(v_ref).unwrap();
        draft.export(r_ref).unwrap();
        let plan = Arc::new(draft.seal().unwrap());
        let mk_f32 = |shape: &[u64], fill: f32| {
            let n: usize = shape.iter().map(|&x| x as usize).product();
            let bytes = f32_slice_to_bytes(&vec![fill; n]);
            Arc::new(TensorInner::from_host(&charges, f32_repr, shape, &bytes).unwrap())
        };
        let mut bindings = plan.bindings();
        bindings.set(&charges, q_p, mk_f32(&[m, hq, w], 1.0)).unwrap();
        bindings.set(&charges, qs_p, mk_f32(&[sq, w], 1.0)).unwrap();
        bindings.set(&charges, k_p, mk_f32(&[m, hk, w], 1.0)).unwrap();
        bindings.set(&charges, ks_p, mk_f32(&[sk, w], 1.0)).unwrap();
        bindings.set(&charges, v_p, mk_f32(&[m, hv, w], 2.0)).unwrap();
        bindings.set(&charges, r_p, mk_f32(&[m, hr, dr], 0.0)).unwrap();
        bindings.set(&charges, rs_p, mk_f32(&[sr, dr], 0.0)).unwrap();
        let co_bytes: Vec<u8> = vec![0i32; (m * c_dim) as usize]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        bindings
            .set(
                &charges,
                co_p,
                Arc::new(TensorInner::from_host(&charges, i32_repr, &[m, c_dim], &co_bytes).unwrap()),
            )
            .unwrap();
        let mut slot = plan.new_slot(&charges).unwrap();
        let outputs = plan.new_outputs(&charges).unwrap();
        let (out_tensors, completion) = slot.attach(bindings, outputs).unwrap().submit().unwrap();
        completion.wait().unwrap();
        let q_out = bytes_to_f32_vec(&out_tensors.exported_tensor(q_ref).unwrap().read_to_host().unwrap());
        let k_out = bytes_to_f32_vec(&out_tensors.exported_tensor(k_ref).unwrap().read_to_host().unwrap());
        let v_out = bytes_to_f32_vec(&out_tensors.exported_tensor(v_ref).unwrap().read_to_host().unwrap());
        // q=1.0, W=8 -> sqrt(8)=2.828 < 10 -> clip=1, tau=1 -> q_out == 1.0
        // k=1.0 -> k_out == 1.0
        // v=2.0 -> rms=2.0 -> v_out == 1.0
        assert!(
            q_out.iter().all(|&x| (x - 1.0).abs() < 1e-3),
            "q_out mismatch: {q_out:?}\nMSL:\n{msl}"
        );
        assert!(
            k_out.iter().all(|&x| (x - 1.0).abs() < 1e-3),
            "k_out mismatch: {k_out:?}\nMSL:\n{msl}"
        );
        assert!(
            v_out.iter().all(|&x| (x - 1.0).abs() < 1e-3),
            "v_out mismatch: {v_out:?}\nMSL:\n{msl}"
        );
    }
}

#[test]
fn resolve_dispatch_grid_fails_closed_on_unresolved_sym_expr() {
    use seismic_loop_ir::{AxisId, SymExpr, TensorId, ValId};
    use seismic_runtime::compile_bridge::{resolve_dispatch_grid, CompileBridgeError};
    use seismic_schedule::DispatchGrid;
    use std::collections::HashMap;

    let empty_ext = HashMap::new();
    let empty_param = HashMap::new();
    let empty_names = HashMap::new();

    // Missing Extent must return AbiMismatch, never Constant(1).
    let missing_extent = DispatchGrid::Direct([
        SymExpr::Extent {
            tensor: TensorId(99),
            axis: 0,
        },
        SymExpr::Const(1),
        SymExpr::Const(1),
    ]);
    assert!(matches!(
        resolve_dispatch_grid(
            "test_missing_extent",
            &missing_extent,
            &empty_ext,
            &empty_param,
            &empty_names,
            &empty_names,
        ),
        Err(CompileBridgeError::AbiMismatch { .. })
    ));

    // Missing Param must return AbiMismatch, never Constant(1).
    let missing_param = DispatchGrid::Direct([
        SymExpr::Param(ValId(42)),
        SymExpr::Const(1),
        SymExpr::Const(1),
    ]);
    assert!(matches!(
        resolve_dispatch_grid(
            "test_missing_param",
            &missing_param,
            &empty_ext,
            &empty_param,
            &empty_names,
            &empty_names,
        ),
        Err(CompileBridgeError::AbiMismatch { .. })
    ));

    // Loop Axis in host dispatch grid must return AbiMismatch, never Constant(1).
    let axis_grid = DispatchGrid::Direct([
        SymExpr::Axis(AxisId(0)),
        SymExpr::Const(1),
        SymExpr::Const(1),
    ]);
    assert!(matches!(
        resolve_dispatch_grid(
            "test_axis_in_grid",
            &axis_grid,
            &empty_ext,
            &empty_param,
            &empty_names,
            &empty_names,
        ),
        Err(CompileBridgeError::AbiMismatch { .. })
    ));
}

#[test]
fn typed_slab_link_resolves_arbitrarily_renamed_rows_per_slab_parameter() {
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_runtime::compile_bridge::compile_logical_entry;

    // Scalar rows-per-slab parameters have ZERO `"slab"` substring in their names.
    let source = SourceSet::new(vec![SourceFile {
        path: "renamed_slab_link.seismic".into(),
        text: r#"
fn renamed_slab_copy[M, TS, TD, W](
    src: &slab tensor[TS, W] f32,
    dst: &slab mut tensor[TD, W] f32,
    src_rows: &tensor[M] i32,
    dst_rows: &tensor[M] i32,
    scale: f32,
    foo_bar_xyz: u32,
    qux_rows_per_chunk: u32,
):
    for i in 0..M:
        let s = src_rows[i]
        let d = dst_rows[i]
        parallel for c in 0..W:
            dst[d, c] = src[s, c] * scale
"#
        .into(),
    }]);
    let module = check_source(source).expect("check renamed_slab_copy");
    let entry_id = module
        .entries()
        .iter()
        .find(|e| e.name == "renamed_slab_copy")
        .expect("renamed_slab_copy entry")
        .id;
    let logical = module
        .entry(entry_id, &ElementBindings::default())
        .expect("instantiate renamed_slab_copy");

    let (target, caps) = cuda_sm120_target(1);
    // 1. Two distinct slab extent groups (`TS`, `TD`) + two unreferenced `u32`
    //    params without explicit `slab_rows_words` MUST fail closed (never
    //    positionally zip arbitrary unreferenced `u32` parameters).
    let err = compile_logical_entry(
        &logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect_err("ambiguous multi-group PortBinding::Slab must fail closed without explicit slab_rows_words");
    assert!(
        matches!(err, CompileBridgeError::AbiMismatch { .. }),
        "expected AbiMismatch for ambiguous multi-group slab params, got: {err:?}"
    );

    // 2. Providing explicit `slab_rows_words` resolves multi-group slab entries cleanly.
    let mut explicit_ctx = LoweringContext::default();
    let mut word = logical.schema().dimensions().len();
    for param in logical.schema().parameters() {
        match &param.kind {
            seismic_lang::entry::ParameterKind::Tensor { axes, .. } => word += axes.len() * 2,
            seismic_lang::entry::ParameterKind::Scalar { .. }
            | seismic_lang::entry::ParameterKind::Index { .. } => {
                if param.name == "foo_bar_xyz" {
                    explicit_ctx
                        .abi.slab_rows_words
                        .insert(seismic_loop_ir::TensorId(0), word);
                } else if param.name == "qux_rows_per_chunk" {
                    explicit_ctx
                        .abi.slab_rows_words
                        .insert(seismic_loop_ir::TensorId(1), word);
                }
                word += 1;
            }
            seismic_lang::entry::ParameterKind::Range { .. } => word += 2,
        }
    }
    let compiled = compile_logical_entry(
        &logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &explicit_ctx,
    )
    .expect("explicit slab_rows_words must resolve multi-group slab entry");
    assert!(
        compiled.source.text.contains(".visible .entry renamed_slab_copy"),
        "expected lowered PTX kernel for renamed_slab_copy"
    );

    // 3. Single slab group + two unreferenced `u32` params MUST also fail closed.
    let ambig_single_src = SourceSet::new(vec![SourceFile {
        path: "ambig_single_slab.seismic".into(),
        text: r#"
fn ambig_single_slab[M, TS, W](
    src: &slab tensor[TS, W] f32,
    dst: &mut tensor[M, W] f32,
    rows: &tensor[M] i32,
    extra_u32_a: u32,
    extra_u32_b: u32,
):
    for i in 0..M:
        let s = rows[i]
        parallel for c in 0..W:
            dst[i, c] = src[s, c]
"#
        .into(),
    }]);
    let ambig_mod = check_source(ambig_single_src).expect("check ambig_single_slab");
    let ambig_id = ambig_mod
        .entries()
        .iter()
        .find(|e| e.name == "ambig_single_slab")
        .expect("ambig_single_slab entry")
        .id;
    let ambig_logical = ambig_mod
        .entry(ambig_id, &ElementBindings::default())
        .expect("instantiate ambig_single_slab");
    let ambig_err = compile_logical_entry(
        &ambig_logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect_err("1 slab group with 2 unreferenced u32 params must fail closed");
    assert!(
        matches!(ambig_err, CompileBridgeError::AbiMismatch { .. }),
        "expected AbiMismatch for 2 unreferenced u32 params, got: {ambig_err:?}"
    );
}

#[test]
fn four_layer_cache_key_determinism_and_assumption_sensitivity() {
    use seismic_runtime::compile_bridge::{
        compile_logical_entries_parallel, CompileEntryRequest, FourLayerCacheKey,
        FourLayerCompileCache, VolatileCompileEvidence,
    };

    let linear_q4 = std_entry("linear", &bindings_for("linear"));
    let linear_f32 = std_entry(
        "linear",
        &ElementBindings::new()
            .bind("T", dense(DType::F32))
            .bind("U", dense(DType::F32))
            .bind("V", dense(DType::F32)),
    );
    let (target_a, caps_a) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    // 1. Determinism: identical inputs yield identical key and artifact key.
    let k1 = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &target_a,
        caps_a,
        &options,
        &lowering_ctx,
    )
    .expect("valid batch_m=1 key");
    let k2 = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &target_a,
        caps_a,
        &options,
        &lowering_ctx,
    )
    .expect("valid batch_m=1 key");
    assert_eq!(k1, k2);
    assert_eq!(k1.artifact_key(), k2.artifact_key());
    assert_eq!(k1.batch_m, 1);

    // 2. Cosmetic target name change does NOT invalidate cache key.
    let mut renamed_target = target_a.clone();
    renamed_target.name = "arbitrary-cosmetic-sku-label".to_string();
    let k_renamed = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &renamed_target,
        caps_a,
        &options,
        &lowering_ctx,
    )
    .expect("valid key");
    assert_eq!(
        k1, k_renamed,
        "cosmetic target.name must not invalidate FourLayerCacheKey"
    );

    // 3. Exact batch_m keying: M=32 and M=128 pass their actual M to the
    // scheduler and produce distinct keys (zero pre-schedule M -> 64 clamp!).
    let (t32, c32) = cuda_sm120_target(32);
    let (t128, c128) = cuda_sm120_target(128);
    let k_m32 = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &t32,
        c32,
        &options,
        &lowering_ctx,
    )
    .expect("M=32 key");
    let k_m128 = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &t128,
        c128,
        &options,
        &lowering_ctx,
    )
    .expect("M=128 key");
    assert_eq!(k_m32.batch_m, 32);
    assert_eq!(k_m128.batch_m, 128);
    assert_ne!(
        k_m32, k_m128,
        "M=32 and M=128 must not collide via a runtime-invented M -> 64 clamp"
    );
    assert_ne!(k1, k_m32, "M=1 vs M=32 must differ");

    // 4. Changing ISA invalidates cache key.
    let mut caps_sm86 = caps_a;
    if let BackendTarget::Cuda { sm_arch, .. } = &mut caps_sm86.backend {
        *sm_arch = 86;
    }
    let k_sm86 = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &target_a,
        caps_sm86,
        &options,
        &lowering_ctx,
    )
    .expect("sm86 key");
    assert_ne!(k1, k_sm86, "changing ISA sm_arch must invalidate cache key");

    let (metal_target, metal_caps) = metal_3_2_target(1);
    let k_metal = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &metal_target,
        metal_caps,
        &options,
        &lowering_ctx,
    )
    .expect("metal key");
    assert_ne!(k1, k_metal, "changing backend must invalidate cache key");

    // 5. Changing ABI flags invalidates cache key.
    let mut abi_ctx = LoweringContext::default();
    abi_ctx.policy.pdl_policy = seismic_codegen::PdlPolicy::for_waves(1);
    let k_abi = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &target_a,
        caps_a,
        &options,
        &abi_ctx,
    )
    .expect("abi key");
    assert_ne!(k1, k_abi, "changing ABI flag pdl_policy must invalidate cache key");

    // 6. Changing baked shape proof invalidates cache key.
    let mut shape_ctx = LoweringContext::default();
    shape_ctx.abi.k_extent = Some(4096);
    let k_shape = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &target_a,
        caps_a,
        &options,
        &shape_ctx,
    )
    .expect("shape proof key");
    assert_ne!(k1, k_shape, "changing baked shape proof must invalidate cache key");

    // 7. Changing specialized representation/dtype signature invalidates cache key.
    let k_f32 = FourLayerCacheKey::try_from_inputs(
        &linear_f32,
        AdmitContract::Standard,
        &target_a,
        caps_a,
        &options,
        &lowering_ctx,
    )
    .expect("f32 key");
    assert_ne!(
        k1, k_f32,
        "changing specialized representation signature must invalidate cache key"
    );

    // 8. Changing AdmitContract invalidates cache key.
    let (target_exact, caps_exact) = cuda_sm120_target(1);
    let k_exact = FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Exact,
        &target_exact,
        caps_exact,
        &options,
        &lowering_ctx,
    )
    .expect("exact key");
    assert_ne!(k1, k_exact, "changing AdmitContract must invalidate cache key");

    // 9. batch_m == 0 returns None so scheduler fails closed.
    let (t0, c0) = cuda_sm120_target(0);
    assert!(FourLayerCacheKey::try_from_inputs(
        &linear_q4,
        AdmitContract::Standard,
        &t0,
        c0,
        &options,
        &lowering_ctx,
    )
    .is_none());

    // 10. Volatile measurement telemetry & live buffer generations NEVER invalidate cache.
    let cache = FourLayerCompileCache::in_memory();
    let gelu = std_entry("gelu", &bindings_for("gelu"));
    let reqs = [
        CompileEntryRequest {
            entry: &gelu,
            admit: AdmitContract::Standard,
            target: &target_a,
            caps: caps_a,
            options: &options,
            lowering_ctx: &lowering_ctx,
            volatile_evidence: Some(VolatileCompileEvidence {
                observed_latency_us: Some(12.5),
                measured_bandwidth_gb_s: Some(1520.0),
                live_buffer_generation: 1,
                invocation_id: 100,
            }),
        },
        CompileEntryRequest {
            entry: &gelu,
            admit: AdmitContract::Standard,
            target: &target_a,
            caps: caps_a,
            options: &options,
            lowering_ctx: &lowering_ctx,
            volatile_evidence: Some(VolatileCompileEvidence {
                observed_latency_us: Some(999.9),
                measured_bandwidth_gb_s: Some(42.0),
                live_buffer_generation: 99_999,
                invocation_id: 888_888,
            }),
        },
    ];
    let out = compile_logical_entries_parallel(&cache, &reqs)
        .expect("batch with differing volatile evidence");
    assert_eq!(out.len(), 2);
    assert_eq!(out[0], out[1]);
    assert_eq!(
        cache.stats().compiles,
        1,
        "changing volatile measurement telemetry must NOT trigger recompilation"
    );
}

#[test]
fn four_layer_cache_cold_vs_warm_speedup_and_disk_persistence() {
    use seismic_runtime::artifacts::{DirectoryStore, Eviction, DEFAULT_CAPACITY};
    use seismic_runtime::compile_bridge::{
        compile_logical_entry_with_cache, CompiledEntryCacheRecord, FourLayerCacheKey,
        FourLayerCompileCache,
    };
    use std::sync::Arc;
    use std::time::Instant;

    let cache_root = std::env::temp_dir().join(format!(
        "seismic-4layer-cache-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cache_root);

    let dir_store = Arc::new(
        DirectoryStore::open(cache_root.clone(), DEFAULT_CAPACITY, |_, _| Eviction::Alone)
            .expect("open temp DirectoryStore"),
    );
    let cache = FourLayerCompileCache::new(dir_store);

    let (target, caps) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();
    let entries: Vec<LogicalEntry> = ["linear", "rms_norm", "gelu"]
        .into_iter()
        .map(|name| std_entry(name, &bindings_for(name)))
        .collect();

    // Cold compile (Tier 1 + Tier 2 miss -> runs Layers 1-4 and persists records).
    let t_cold = Instant::now();
    let mut cold_results = Vec::with_capacity(entries.len());
    for entry in &entries {
        cold_results.push(
            compile_logical_entry_with_cache(
                &cache,
                entry,
                AdmitContract::Standard,
                &target,
                caps,
                &options,
                &lowering_ctx,
            )
            .expect("cold compile"),
        );
    }
    let cold_elapsed = t_cold.elapsed();
    let stats_after_cold = cache.stats();
    assert_eq!(stats_after_cold.compiles, 3);
    assert_eq!(stats_after_cold.misses, 3);
    assert_eq!(stats_after_cold.in_memory_hits, 0);

    // Warm Tier 1 (in-memory) compile: must skip Layers 1-4 and return bit-identical CompiledLogicalEntry.
    let t_warm_mem = Instant::now();
    let mut warm_results = Vec::with_capacity(entries.len());
    for entry in &entries {
        warm_results.push(
            compile_logical_entry_with_cache(
                &cache,
                entry,
                AdmitContract::Standard,
                &target,
                caps,
                &options,
                &lowering_ctx,
            )
            .expect("warm Tier 1 compile"),
        );
    }
    let warm_mem_elapsed = t_warm_mem.elapsed();
    let stats_after_warm_mem = cache.stats();
    assert_eq!(
        stats_after_warm_mem.compiles, 3,
        "warm Tier 1 hit must perform 0 additional compiles"
    );
    assert_eq!(stats_after_warm_mem.in_memory_hits, 3);
    assert_eq!(
        warm_results, cold_results,
        "warm Tier 1 hit must return bit-identical CompiledLogicalEntry"
    );

    // Warm Tier 2 (fresh cache instance over reopened DirectoryStore on disk —
    // simulates a brand-new process loading from XDG_CACHE_HOME!).
    let reopened_store = Arc::new(
        DirectoryStore::open(cache_root.clone(), DEFAULT_CAPACITY, |_, _| Eviction::Alone)
            .expect("reopen DirectoryStore"),
    );
    let fresh_process_cache = FourLayerCompileCache::new(reopened_store);

    let t_warm_disk = Instant::now();
    let mut disk_records = Vec::with_capacity(entries.len());
    for entry in &entries {
        disk_records.push(
            fresh_process_cache
                .compile_logical_entry_record(
                    entry,
                    AdmitContract::Standard,
                    &target,
                    caps,
                    &options,
                    &lowering_ctx,
                )
                .expect("warm Tier 2 disk hit"),
        );
    }
    let warm_disk_elapsed = t_warm_disk.elapsed();
    let stats_disk = fresh_process_cache.stats();
    assert_eq!(
        stats_disk.compiles, 0,
        "warm Tier 2 disk hit must skip 100% of Layers 1-4"
    );
    assert_eq!(stats_disk.misses, 0);
    assert_eq!(stats_disk.disk_hits, 3);

    for (cold, rec) in cold_results.iter().zip(disk_records.iter()) {
        assert_eq!(rec.entry_name, cold.entry_name);
        assert_eq!(rec.source, cold.source);
        assert_eq!(rec.extra_sources, cold.extra_sources);
        assert_eq!(rec.spirv_words, cold.spirv_words);
        assert_eq!(rec.launch_dispatches, cold.launch_dispatches);
        assert_eq!(rec.scratch_buffers, cold.scratch_buffers());
        assert_eq!(rec.launch_scratch_layouts, cold.launch_scratch_layouts);
        assert_eq!(
            rec.origin_aligned_16b_ordinals,
            cold.origin_aligned_16b_ordinals
        );
    }

    // Fail-closed decode checks on corrupt / mismatched bytes.
    let key0 = FourLayerCacheKey::try_from_inputs(
        &entries[0],
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .unwrap();
    let key1 = FourLayerCacheKey::try_from_inputs(
        &entries[1],
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .unwrap();
    let encoded0 = disk_records[0].encode_bytes();
    assert!(CompiledEntryCacheRecord::decode_bytes(&encoded0[..4], &key0).is_none());
    assert!(CompiledEntryCacheRecord::decode_bytes(&encoded0, &key1).is_none());
    assert!(CompiledEntryCacheRecord::decode_bytes(&encoded0, &key0).is_some());

    eprintln!(
        "[4-layer cache timing] cold={:.2}ms  warm_tier1_mem={:.3}ms  warm_tier2_disk={:.3}ms  mem_speedup={:.1}x  disk_speedup={:.1}x",
        cold_elapsed.as_secs_f64() * 1e3,
        warm_mem_elapsed.as_secs_f64() * 1e3,
        warm_disk_elapsed.as_secs_f64() * 1e3,
        cold_elapsed.as_secs_f64() / warm_mem_elapsed.as_secs_f64().max(1e-9),
        cold_elapsed.as_secs_f64() / warm_disk_elapsed.as_secs_f64().max(1e-9),
    );
    assert!(
        warm_mem_elapsed < cold_elapsed,
        "warm Tier 1 ({warm_mem_elapsed:?}) must be faster than cold ({cold_elapsed:?})"
    );
    assert!(
        warm_disk_elapsed < cold_elapsed,
        "warm Tier 2 disk ({warm_disk_elapsed:?}) must be faster than cold ({cold_elapsed:?})"
    );

    let _ = std::fs::remove_dir_all(&cache_root);
}

#[test]
fn four_layer_parallel_batch_compilation_bit_identical_and_deduplicated() {
    use seismic_runtime::compile_bridge::{
        compile_logical_entries_parallel, compile_logical_entries_records_parallel,
        compile_logical_entry_uncached, CompileEntryRequest, FourLayerCompileCache,
    };
    use std::time::Instant;

    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();
    let entries: Vec<LogicalEntry> = ["linear", "rms_norm", "gelu"]
        .into_iter()
        .map(|name| std_entry(name, &bindings_for(name)))
        .collect();

    // 1. 32-layer model deduplication: 32 layers x 3 ops = 96 requests -> ONLY 3 compiles!
    let (cuda_t1, cuda_c1) = cuda_sm120_target(1);
    let mut layer_requests = Vec::with_capacity(96);
    for _layer in 0..32 {
        for entry in &entries {
            layer_requests.push(CompileEntryRequest {
                entry,
                admit: AdmitContract::Standard,
                target: &cuda_t1,
                caps: cuda_c1,
                options: &options,
                lowering_ctx: &lowering_ctx,
                volatile_evidence: None,
            });
        }
    }
    let dedup_cache = FourLayerCompileCache::in_memory();
    let dedup_out = compile_logical_entries_parallel(&dedup_cache, &layer_requests)
        .expect("32-layer deduplicated parallel compile");
    assert_eq!(dedup_out.len(), 96);
    assert_eq!(
        dedup_cache.stats().compiles,
        3,
        "32 identical transformer layers must compile only 3 unique ops, not 96"
    );
    for layer in 1..32 {
        for op in 0..3 {
            assert_eq!(dedup_out[layer * 3 + op], dedup_out[op]);
        }
    }

    // 2. Diverse multi-target / multi-regime batch: 39 unique compiles
    //    (3 ops x 13 valid target/regime pairs across CUDA SM120, Metal 3.2, Vulkan 1.3).
    let targets_and_caps = [
        cuda_sm120_target(1),
        cuda_sm120_target(2),
        cuda_sm120_target(4),
        cuda_sm120_target(8),
        cuda_sm120_target(64),
        metal_3_2_target(1),
        metal_3_2_target(2),
        metal_3_2_target(4),
        metal_3_2_target(8),
        vulkan_1_3_target(1),
        vulkan_1_3_target(2),
        vulkan_1_3_target(4),
        vulkan_1_3_target(8),
    ];

    let mut batch_requests = Vec::with_capacity(entries.len() * targets_and_caps.len());
    for (target, caps) in &targets_and_caps {
        for entry in &entries {
            batch_requests.push(CompileEntryRequest {
                entry,
                admit: AdmitContract::Standard,
                target,
                caps: *caps,
                options: &options,
                lowering_ctx: &lowering_ctx,
                volatile_evidence: None,
            });
        }
    }

    // Sequential baseline (uncached).
    let t_seq = Instant::now();
    let mut seq_results = Vec::with_capacity(batch_requests.len());
    for req in &batch_requests {
        seq_results.push(
            compile_logical_entry_uncached(
                req.entry,
                req.admit,
                req.target,
                req.caps,
                req.options,
                req.lowering_ctx,
            )
            .expect("sequential uncached compile"),
        );
    }
    let seq_elapsed = t_seq.elapsed();

    // Parallel cold batch compile across CPU cores.
    let par_cache = FourLayerCompileCache::in_memory();
    let t_par_cold = Instant::now();
    let par_results = compile_logical_entries_parallel(&par_cache, &batch_requests)
        .expect("parallel cold compile");
    let par_cold_elapsed = t_par_cold.elapsed();
    assert_eq!(par_cache.stats().compiles, batch_requests.len() as u64);

    // Parallel warm Tier 2 record load (clear Tier 1 in-memory cache first).
    par_cache.clear_in_memory();
    let t_par_warm_tier2 = Instant::now();
    let par_warm_records = compile_logical_entries_records_parallel(&par_cache, &batch_requests)
        .expect("parallel warm Tier 2 record load");
    let par_warm_tier2_elapsed = t_par_warm_tier2.elapsed();
    assert_eq!(
        par_cache.stats().compiles,
        batch_requests.len() as u64,
        "warm Tier 2 parallel load must run 0 additional compiles"
    );
    assert_eq!(par_cache.stats().disk_hits, batch_requests.len() as u64);

    // Bit-identical verification between sequential, parallel cold, and parallel warm.
    assert_eq!(par_results.len(), seq_results.len());
    for (idx, ((seq, par), rec)) in seq_results
        .iter()
        .zip(par_results.iter())
        .zip(par_warm_records.iter())
        .enumerate()
    {
        assert_eq!(par.entry_name, seq.entry_name, "entry_name mismatch at {idx}");
        assert_eq!(par.source, seq.source, "source mismatch at {idx}");
        assert_eq!(
            par.extra_sources, seq.extra_sources,
            "extra_sources mismatch at {idx}"
        );
        assert_eq!(
            par.spirv_words, seq.spirv_words,
            "spirv_words mismatch at {idx}"
        );
        assert_eq!(
            par.launch_dispatches, seq.launch_dispatches,
            "launch_dispatches mismatch at {idx}"
        );
        assert_eq!(
            par.launch_scratch_layouts, seq.launch_scratch_layouts,
            "launch_scratch_layouts mismatch at {idx}"
        );
        assert_eq!(
            par.origin_aligned_16b_ordinals, seq.origin_aligned_16b_ordinals,
            "origin_aligned_16b_ordinals mismatch at {idx}"
        );
        assert_eq!(rec.source, seq.source, "warm record source mismatch at {idx}");
        assert_eq!(
            rec.launch_dispatches, seq.launch_dispatches,
            "warm record dispatches mismatch at {idx}"
        );
        assert_eq!(
            rec.launch_scratch_layouts, seq.launch_scratch_layouts,
            "warm record scratch layouts mismatch at {idx}"
        );
    }

    eprintln!(
        "[4-layer parallel batch ({} unique)] seq={:.2}ms  par_cold={:.2}ms  par_warm_tier2={:.3}ms  par_speedup={:.2}x  warm_speedup={:.1}x",
        batch_requests.len(),
        seq_elapsed.as_secs_f64() * 1e3,
        par_cold_elapsed.as_secs_f64() * 1e3,
        par_warm_tier2_elapsed.as_secs_f64() * 1e3,
        seq_elapsed.as_secs_f64() / par_cold_elapsed.as_secs_f64().max(1e-9),
        seq_elapsed.as_secs_f64() / par_warm_tier2_elapsed.as_secs_f64().max(1e-9),
    );
}

#[test]
fn four_layer_cache_distinguishes_dense_vs_pitched_tensor_strides() {
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_loop_ir::{SymExpr, TensorId};
    use seismic_runtime::compile_bridge::{
        compile_logical_entry_with_cache, FourLayerCacheKey, FourLayerCompileCache,
    };

    let source = SourceSet::new(vec![SourceFile {
        path: "matmul_2d_stride.seismic".into(),
        text: r#"
fn matmul_2d_stride[M, N, K](
    x: &tensor[M, K] f16,
    w: &tensor[N, K] f16,
    y: &mut tensor[M, N] f32,
):
    parallel for m in 0..M:
        parallel for n in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(x[m, k]), f32(w[n, k]), acc)
            y[m, n] = acc
"#
        .into(),
    }]);
    let module = check_source(source).expect("check matmul_2d_stride");
    let entry_id = module
        .entries()
        .iter()
        .find(|e| e.name == "matmul_2d_stride")
        .expect("matmul_2d_stride entry")
        .id;
    let matmul_2d = module
        .entry(entry_id, &ElementBindings::new())
        .expect("instantiate matmul_2d_stride");

    let (target, caps) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();

    // Override 2D tensor row strides: dense [4, 1] vs pitched [8, 1].
    let mut dense_ctx = LoweringContext::default();
    dense_ctx
        .abi.tensor_strides
        .insert(TensorId(0), vec![SymExpr::Const(4), SymExpr::Const(1)]);

    let mut pitched_ctx = LoweringContext::default();
    pitched_ctx
        .abi.tensor_strides
        .insert(TensorId(0), vec![SymExpr::Const(8), SymExpr::Const(1)]);

    let k_dense = FourLayerCacheKey::try_from_inputs(
        &matmul_2d,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &dense_ctx,
    )
    .expect("dense key");
    let k_pitched = FourLayerCacheKey::try_from_inputs(
        &matmul_2d,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &pitched_ctx,
    )
    .expect("pitched key");

    assert_ne!(
        k_dense, k_pitched,
        "dense [4, 1] and pitched [8, 1] tensor_strides must produce distinct FourLayerCacheKeys"
    );
    assert_ne!(
        k_dense.artifact_key(),
        k_pitched.artifact_key(),
        "dense [4, 1] and pitched [8, 1] must produce distinct Tier 2 ArtifactKeys"
    );

    let cache = FourLayerCompileCache::in_memory();
    let dense_compiled = compile_logical_entry_with_cache(
        &cache,
        &matmul_2d,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &dense_ctx,
    )
    .expect("dense compile");
    let pitched_compiled = compile_logical_entry_with_cache(
        &cache,
        &matmul_2d,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &pitched_ctx,
    )
    .expect("pitched compile");

    assert_eq!(
        cache.stats().compiles,
        2,
        "dense [4, 1] and pitched [8, 1] must never collide in FourLayerCompileCache"
    );
    assert_eq!(cache.stats().in_memory_hits, 0);
    assert_ne!(
        dense_compiled.source.text, pitched_compiled.source.text,
        "dense [4, 1] and pitched [8, 1] must emit distinct generated PTX code"
    );
}

#[test]
fn four_layer_cache_tier2_disk_hydrates_compile_logical_entry_and_protocol_nodes() {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        Block, ControlScopeId, PureExpr, Stmt, StmtId, TensorId, ValId, WorkDomainId,
    };
    use seismic_runtime::artifacts::{DirectoryStore, Eviction, DEFAULT_CAPACITY};
    use seismic_runtime::compile_bridge::{
        compile_logical_entry_with_cache, CachedStepNode, CompiledEntryCacheRecord,
        CompiledProtocolKind, CompiledProtocolStep, FourLayerCacheKey, FourLayerCompileCache,
    };
    use seismic_schedule::{
        PageProtocolNode, ProtocolNode, SlotRingLayout, StepEdge, StepEdgeKind, StepNode,
        StepNodeId,
    };
    use std::sync::Arc;

    let cache_root = std::env::temp_dir().join(format!(
        "seismic-4layer-tier2-hydrate-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cache_root);

    let dir_store = Arc::new(
        DirectoryStore::open(cache_root.clone(), DEFAULT_CAPACITY, |_, _| Eviction::Alone)
            .expect("open temp DirectoryStore"),
    );
    let cold_cache = FourLayerCompileCache::new(dir_store);

    let (target, caps) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();
    let entries: Vec<LogicalEntry> = ["linear", "rms_norm", "gelu"]
        .into_iter()
        .map(|name| std_entry(name, &bindings_for(name)))
        .collect();

    // 1. Cold compile populates Tier 2 DirectoryStore on disk.
    let mut cold_compiled = Vec::with_capacity(entries.len());
    for entry in &entries {
        cold_compiled.push(
            compile_logical_entry_with_cache(
                &cold_cache,
                entry,
                AdmitContract::Standard,
                &target,
                caps,
                &options,
                &lowering_ctx,
            )
            .expect("cold compile"),
        );
    }
    assert_eq!(cold_cache.stats().compiles, 3);
    assert_eq!(cold_cache.stats().disk_hits, 0);

    // 2. Brand-new FourLayerCompileCache pointing at the SAME DirectoryStore
    //    must hydrate directly inside `compile_logical_entry` with compiles == 0!
    let reopened_store = Arc::new(
        DirectoryStore::open(cache_root.clone(), DEFAULT_CAPACITY, |_, _| Eviction::Alone)
            .expect("reopen DirectoryStore"),
    );
    let fresh_cache = FourLayerCompileCache::new(reopened_store);

    let mut hydrated_compiled = Vec::with_capacity(entries.len());
    for entry in &entries {
        hydrated_compiled.push(
            compile_logical_entry_with_cache(
                &fresh_cache,
                entry,
                AdmitContract::Standard,
                &target,
                caps,
                &options,
                &lowering_ctx,
            )
            .expect("Tier 2 disk-hydrated compile_logical_entry"),
        );
    }
    let fresh_stats = fresh_cache.stats();
    assert_eq!(
        fresh_stats.compiles, 0,
        "compile_logical_entry must hydrate from Tier 2 disk with 0 compiles"
    );
    assert_eq!(fresh_stats.misses, 0);
    assert_eq!(fresh_stats.disk_hits, 3);

    for (cold, hydrated) in cold_compiled.iter().zip(hydrated_compiled.iter()) {
        assert_eq!(hydrated.entry_name, cold.entry_name);
        assert_eq!(hydrated.source, cold.source);
        assert_eq!(hydrated.extra_sources, cold.extra_sources);
        assert_eq!(hydrated.spirv_words, cold.spirv_words);
        assert_eq!(hydrated.launch_dispatches, cold.launch_dispatches);
        assert_eq!(hydrated.protocol_steps, cold.protocol_steps);
        assert_eq!(hydrated.scratch_buffers(), cold.scratch_buffers());
        assert_eq!(hydrated.launch_scratch_layouts, cold.launch_scratch_layouts);
        assert_eq!(
            hydrated.origin_aligned_16b_ordinals,
            cold.origin_aligned_16b_ordinals
        );
        assert_eq!(
            hydrated.artifact.bind_requirements(),
            cold.artifact.bind_requirements()
        );
        assert_eq!(
            hydrated.artifact.step_graph().nodes().len(),
            cold.artifact.step_graph().nodes().len()
        );
        for (h_node, c_node) in hydrated
            .artifact
            .step_graph()
            .nodes()
            .iter()
            .zip(cold.artifact.step_graph().nodes().iter())
        {
            match (h_node, c_node) {
                (StepNode::Kernel(hk), StepNode::Kernel(ck)) => {
                    assert_eq!(hk.grid(), ck.grid());
                    assert_eq!(hk.block(), ck.block());
                    assert_eq!(hk.budget(), ck.budget());
                    assert_eq!(hk.bind_requirements(), ck.bind_requirements());
                    assert_eq!(hk.in_dispatch_wait(), ck.in_dispatch_wait());
                }
                (h_other, c_other) => assert_eq!(h_other, c_other),
            }
        }
    }

    // 3. Executable ProtocolNode / PageProtocolNode persistence & hydration round-trip:
    //    verify non-empty HostPublish, HostWait, RequestPages, AwaitPages survive
    //    encode_bytes -> decode_bytes -> hydrate with 100% lossless preservation!
    let key0 = FourLayerCacheKey::try_from_inputs(
        &entries[0],
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .expect("key0");
    let mut proto_record = CompiledEntryCacheRecord::from_compiled(key0.clone(), &cold_compiled[0]);

    let make_proto = |slot: u32, gen: u64, code: u32| ProtocolNode {
        slot_tensor: TensorId(slot),
        stamp_expr: PureExpr::Const(ReferenceScalar::U64(gen)),
        generation: gen,
        slot_layout: SlotRingLayout {
            flight_slots: 4,
            slot_stride_bytes: 16,
            req_offset_bytes: 0,
            ans_offset_bytes: 8,
        },
        failure_tensor: Some(TensorId(slot + 100)),
        cancel_supported: true,
        slot_reusable_while_issued: false,
        on_success: Block {
            scope: ControlScopeId(10),
            domain: WorkDomainId(10),
            params: Vec::new(),
            stmts: vec![(
                StmtId(1),
                Stmt::Let {
                    dst: ValId(7),
                    dtype: DType::U32,
                    expr: PureExpr::Const(ReferenceScalar::U32(code)),
                },
            )],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        on_failure: Block {
            scope: ControlScopeId(11),
            domain: WorkDomainId(11),
            params: Vec::new(),
            stmts: vec![(
                StmtId(2),
                Stmt::Check {
                    cond: PureExpr::Const(ReferenceScalar::Bool(false)),
                    code,
                },
            )],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
    };

    let host_pub = make_proto(50, 1, 101);
    let host_wait = make_proto(50, 1, 102);
    let req_pages = PageProtocolNode::new(make_proto(60, 2, 201), 2);
    let await_pages = PageProtocolNode::new(make_proto(60, 2, 202), 2);

    let base_idx = proto_record.step_nodes.len();
    proto_record
        .step_nodes
        .push(CachedStepNode::HostPublish(host_pub.clone()));
    proto_record
        .step_nodes
        .push(CachedStepNode::HostWait(host_wait.clone()));
    proto_record
        .step_nodes
        .push(CachedStepNode::RequestPages(req_pages.clone()));
    proto_record
        .step_nodes
        .push(CachedStepNode::AwaitPages(await_pages.clone()));
    proto_record.step_edges.push(StepEdge {
        from: StepNodeId(0),
        to: StepNodeId(base_idx),
        kind: StepEdgeKind::Data,
    });
    proto_record.protocol_steps = vec![
        CompiledProtocolStep {
            step_node: StepNodeId(base_idx),
            kind: CompiledProtocolKind::HostPublish(host_pub.clone()),
        },
        CompiledProtocolStep {
            step_node: StepNodeId(base_idx + 1),
            kind: CompiledProtocolKind::HostWait(host_wait.clone()),
        },
        CompiledProtocolStep {
            step_node: StepNodeId(base_idx + 2),
            kind: CompiledProtocolKind::RequestPages(req_pages.clone()),
        },
        CompiledProtocolStep {
            step_node: StepNodeId(base_idx + 3),
            kind: CompiledProtocolKind::AwaitPages(await_pages.clone()),
        },
    ];

    let bytes = proto_record.encode_bytes();
    let decoded = CompiledEntryCacheRecord::decode_bytes(&bytes, &key0)
        .expect("protocol record must decode cleanly");
    assert_eq!(decoded, proto_record);

    let hydrated_proto = decoded
        .hydrate(&target)
        .expect("protocol record must hydrate into verified CompiledLogicalEntry");
    assert_eq!(hydrated_proto.protocol_steps, proto_record.protocol_steps);
    assert_eq!(
        hydrated_proto.artifact.step_graph().nodes()[base_idx],
        StepNode::HostPublish(host_pub)
    );
    assert_eq!(
        hydrated_proto.artifact.step_graph().nodes()[base_idx + 1],
        StepNode::HostWait(host_wait)
    );
    assert_eq!(
        hydrated_proto.artifact.step_graph().nodes()[base_idx + 2],
        StepNode::RequestPages(req_pages)
    );
    assert_eq!(
        hydrated_proto.artifact.step_graph().nodes()[base_idx + 3],
        StepNode::AwaitPages(await_pages)
    );

    let _ = std::fs::remove_dir_all(&cache_root);
}

#[test]
fn four_layer_cache_tier2_hydration_preserves_nvfp4_bind_proof_contract() {
    use seismic_operand::BindRequirement;
    use seismic_runtime::artifacts::{DirectoryStore, Eviction, DEFAULT_CAPACITY};
    use seismic_runtime::compile_bridge::{
        compile_logical_entry_with_cache, FourLayerCompileCache,
    };
    use seismic_schedule::{BoundTensorView, InvocationId, StepNode};
    use std::sync::Arc;

    let cache_root = std::env::temp_dir().join(format!(
        "seismic-4layer-nvfp4-bind-proof-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cache_root);

    let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4")
        .expect("gguf_nvfp4 registered")
        .repr();
    // Direct NVFP4 x NVFP4 contraction (both operands natively match SM120_NVFP4_MMA,
    // unlike `linear.seismic` which stages an intermediate `f32` `rows` tensor).
    let nvfp4_src = seismic_lang::checked::SourceSet::new(vec![seismic_lang::checked::SourceFile {
        path: "nvfp4_gemm.seismic".into(),
        text: r#"
fn nvfp4_gemm[M, N, K](x: &tensor[M, K] T, weight: &tensor[N, K] U, y: &mut tensor[M, N] f32):
    parallel for row in 0..M:
        parallel for cols in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(x[row, k]), f32(weight[cols, k]), acc)
            y[row, cols] = acc
"#
        .into(),
    }]);
    let nvfp4_mod = check_source(nvfp4_src).expect("check nvfp4_gemm source");
    let nvfp4_info = nvfp4_mod
        .entries()
        .iter()
        .find(|e| e.name == "nvfp4_gemm")
        .expect("nvfp4_gemm entry");
    let nvfp4_bindings = ElementBindings::new().bind("T", nvfp4).bind("U", nvfp4);
    let entry = nvfp4_mod
        .entry(nvfp4_info.id, &nvfp4_bindings)
        .expect("instantiate nvfp4_gemm");

    let (target, caps) = cuda_sm120_target(16);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    let dir_store = Arc::new(
        DirectoryStore::open(cache_root.clone(), DEFAULT_CAPACITY, |_, _| Eviction::Alone)
            .expect("open temp DirectoryStore"),
    );
    let cache = FourLayerCompileCache::new(dir_store);

    // 1. Cold compile.
    let cold = compile_logical_entry_with_cache(
        &cache,
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .expect("cold NVFP4 linear compile");
    assert_eq!(cache.stats().compiles, 1);

    let reqs = cold.artifact.bind_requirements();
    assert!(
        !reqs.is_empty()
            && reqs
                .iter()
                .any(|r| r.requirement == BindRequirement::NvFp4ScaleBit7Clear),
        "NVFP4 SM120 linear must require BindRequirement::NvFp4ScaleBit7Clear, got {reqs:?}"
    );

    // 2. Tier-1 warm hit in the same cache.
    let warm = compile_logical_entry_with_cache(
        &cache,
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .expect("Tier-1 warm NVFP4 linear compile");
    assert_eq!(cache.stats().compiles, 1);
    assert_eq!(cache.stats().in_memory_hits, 1);

    // 3. Fresh-cache Tier-2 disk hydration from the same DirectoryStore.
    let reopened_store = Arc::new(
        DirectoryStore::open(cache_root.clone(), DEFAULT_CAPACITY, |_, _| Eviction::Alone)
            .expect("reopen DirectoryStore"),
    );
    let fresh_cache = FourLayerCompileCache::new(reopened_store);
    let hydrated = compile_logical_entry_with_cache(
        &fresh_cache,
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
    )
    .expect("Tier-2 disk-hydrated NVFP4 linear compile");
    assert_eq!(fresh_cache.stats().compiles, 0);
    assert_eq!(fresh_cache.stats().disk_hits, 1);

    // All three artifacts must carry the exact same bind proof contract at both
    // artifact level and per-kernel level.
    assert_eq!(warm.artifact.bind_requirements(), reqs);
    assert_eq!(hydrated.artifact.bind_requirements(), reqs);
    for (h_node, c_node) in hydrated
        .artifact
        .step_graph()
        .nodes()
        .iter()
        .zip(cold.artifact.step_graph().nodes().iter())
    {
        if let (StepNode::Kernel(hk), StepNode::Kernel(ck)) = (h_node, c_node) {
            assert_eq!(hk.bind_requirements(), ck.bind_requirements());
        }
    }

    // Build unproved vs proved BoundTensorViews for every required tensor.
    let mut required_tensors: Vec<_> = reqs.iter().map(|r| r.tensor).collect();
    required_tensors.sort_by_key(|t| t.0);
    required_tensors.dedup();

    let unproved_views: Vec<BoundTensorView> = required_tensors
        .iter()
        .map(|&tensor| BoundTensorView {
            tensor,
            live_extents: vec![16, 64],
            generation: 1,
            verified_proofs: vec![],
        })
        .collect();
    let proved_views: Vec<BoundTensorView> = required_tensors
        .iter()
        .map(|&tensor| {
            let verified_proofs = reqs
                .iter()
                .filter(|r| r.tensor == tensor)
                .map(|r| r.requirement)
                .collect();
            BoundTensorView {
                tensor,
                live_extents: vec![16, 64],
                generation: 1,
                verified_proofs,
            }
        })
        .collect();

    // Cold, Tier-1 warm, and Tier-2 disk-hydrated bind() must ALL reject
    // unproved bindings identically and accept proved bindings identically!
    for (label, compiled) in [
        ("cold", &cold),
        ("tier1_warm", &warm),
        ("tier2_hydrated", &hydrated),
    ] {
        let err = compiled
            .artifact
            .bind(InvocationId(1), unproved_views.clone())
            .expect_err(&format!(
                "{label} artifact must reject unproved NVFP4 binding"
            ));
        assert!(
            err.contains("missing required proof"),
            "{label} unexpected bind error: {err}"
        );
        compiled
            .artifact
            .bind(InvocationId(2), proved_views.clone())
            .unwrap_or_else(|e| {
                panic!("{label} artifact must accept proved NVFP4 binding: {e}")
            });
    }

    let _ = std::fs::remove_dir_all(&cache_root);
}

#[test]
fn four_layer_cache_distinguishes_quant_accum_admission() {
    use seismic_codegen::lower::{LoweringPolicy, QuantAccumulationAdmission};
    use seismic_runtime::compile_bridge::{
        compile_logical_entry_with_cache, FourLayerCacheKey, FourLayerCompileCache,
    };

    let entry = std_entry("linear", &bindings_for("linear"));
    let (target, caps) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();

    let ctx_wide = LoweringContext {
        policy: LoweringPolicy::default()
            .with_quant_accum_admission(QuantAccumulationAdmission::WideF32),
        ..LoweringContext::default()
    };
    let ctx_f16x2_a = LoweringContext {
        policy: LoweringPolicy::default()
            .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: 1.0 }),
        ..LoweringContext::default()
    };
    let ctx_f16x2_b = LoweringContext {
        policy: LoweringPolicy::default()
            .with_quant_accum_admission(QuantAccumulationAdmission::ProvenF16x2 { max_abs_x: 2.0 }),
        ..LoweringContext::default()
    };

    let key_wide = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_wide,
    )
    .expect("wide key");
    let key_f16x2_a = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_f16x2_a,
    )
    .expect("f16x2_a key");
    let key_f16x2_b = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_f16x2_b,
    )
    .expect("f16x2_b key");

    assert_ne!(
        key_wide.policy_digest, key_f16x2_a.policy_digest,
        "WideF32 and ProvenF16x2 must produce distinct policy_digest"
    );
    assert_ne!(
        key_wide, key_f16x2_a,
        "WideF32 and ProvenF16x2 must produce distinct FourLayerCacheKeys"
    );
    assert_ne!(
        key_f16x2_a, key_f16x2_b,
        "distinct ProvenF16x2 max_abs_x bounds must produce distinct FourLayerCacheKeys"
    );

    // Compiling ProvenF16x2 first MUST NEVER satisfy a later WideF32 request.
    let cache = FourLayerCompileCache::in_memory();
    let _f16x2 = compile_logical_entry_with_cache(
        &cache,
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_f16x2_a,
    )
    .expect("compile ProvenF16x2");
    assert_eq!(cache.stats().compiles, 1);

    let _wide = compile_logical_entry_with_cache(
        &cache,
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_wide,
    )
    .expect("compile WideF32");
    assert_eq!(
        cache.stats().compiles,
        2,
        "ProvenF16x2 compiled entry must NEVER satisfy a later WideF32 cache lookup"
    );
    assert_eq!(cache.stats().in_memory_hits, 0);
    assert_eq!(cache.stats().disk_hits, 0);

    // Repeating WideF32 hits Tier 1 cleanly.
    let _wide_hit = compile_logical_entry_with_cache(
        &cache,
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_wide,
    )
    .expect("warm WideF32 hit");
    assert_eq!(cache.stats().compiles, 2);
    assert_eq!(cache.stats().in_memory_hits, 1);
}

#[test]
fn cache_key_abi_flags_hash_static_m_n_k_extents() {
    use seismic_runtime::compile_cache::FourLayerCacheKey;

    let entry = std_entry("linear", &bindings_for("linear"));
    let (target, caps) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();

    let base_ctx = LoweringContext::default();
    let k_base = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &base_ctx,
    )
    .expect("base cache key");

    let mut ctx_k = base_ctx.clone();
    ctx_k.abi.k_extent = Some(4096);
    let key_k = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_k,
    )
    .expect("k_extent cache key");

    let mut ctx_m = base_ctx.clone();
    ctx_m.abi.m_extent = Some(128);
    let key_m = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_m,
    )
    .expect("m_extent cache key");

    let mut ctx_n = base_ctx.clone();
    ctx_n.abi.n_extent = Some(2048);
    let key_n = FourLayerCacheKey::try_from_inputs(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx_n,
    )
    .expect("n_extent cache key");

    for (label, other) in [
        ("k_extent", &key_k),
        ("m_extent", &key_m),
        ("n_extent", &key_n),
    ] {
        assert_ne!(
            &k_base, other,
            "changing LoweringContext::{label} must produce a distinct FourLayerCacheKey"
        );
        assert_ne!(
            k_base.abi_flags_digest, other.abi_flags_digest,
            "changing LoweringContext::{label} must change abi_flags_digest"
        );
    }
    assert_ne!(key_k.abi_flags_digest, key_m.abi_flags_digest);
    assert_ne!(key_k.abi_flags_digest, key_n.abi_flags_digest);
    assert_ne!(key_m.abi_flags_digest, key_n.abi_flags_digest);
}

#[test]
fn cache_key_hashes_all_target_physics_fields_and_normalizes_floats() {
    use seismic_runtime::compile_cache::{FourLayerCacheKey, FOUR_LAYER_COMPILER_ABI_VERSION};
    use seismic_schedule::TargetPhysics;

    assert_eq!(FOUR_LAYER_COMPILER_ABI_VERSION, 12);

    let entry = std_entry("linear", &bindings_for("linear"));
    let (target, caps) = cuda_sm120_target(1);
    let lowering_ctx = LoweringContext::default();

    let base_physics = TargetPhysics {
        num_sms: 170,
        l2_bytes: 96 * 1024 * 1024,
        stream_bw_gb_s: 1792.0,
        vec_fp32_tflops: 100.0,
        tc_tflops: 400.0,
        tc_fma_ops_per_clk: 512.0,
        sfu_ops_per_clk: 16.0,
        clock_ghz: 2.5,
        launch_overhead_us: 3.0,
        has_pdl: true,
        dynamic_caching_union_tax: false,
        has_opaque_cooperative_tensor: false,
        active_operand_bytes: 2,
        mem_latency_ns: 280.0,
        l2_bw_gb_s: 6400.0,
        max_warps_per_sm: 48,
        max_load_vector_bytes: 16,
    };

    let make_key = |physics: TargetPhysics| {
        let mut opts = ScheduleProgramOptions::for_tests();
        opts.physics = Some(physics);
        FourLayerCacheKey::try_from_inputs(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &opts,
            &lowering_ctx,
        )
        .expect("cache key with TargetPhysics")
    };

    let base_key = make_key(base_physics);

    let mut p_mem_lat = base_physics;
    p_mem_lat.mem_latency_ns = 420.0;
    let k_mem_lat = make_key(p_mem_lat);

    let mut p_l2_bw = base_physics;
    p_l2_bw.l2_bw_gb_s = 3200.0;
    let k_l2_bw = make_key(p_l2_bw);

    let mut p_warps = base_physics;
    p_warps.max_warps_per_sm = 64;
    let k_warps = make_key(p_warps);

    let mut p_load_vec = base_physics;
    p_load_vec.max_load_vector_bytes = 8;
    let k_load_vec = make_key(p_load_vec);

    for (label, other) in [
        ("mem_latency_ns", &k_mem_lat),
        ("l2_bw_gb_s", &k_l2_bw),
        ("max_warps_per_sm", &k_warps),
        ("max_load_vector_bytes", &k_load_vec),
    ] {
        assert_ne!(
            &base_key, other,
            "changing TargetPhysics::{label} must produce a distinct FourLayerCacheKey"
        );
        assert_ne!(
            base_key.schedule_flags_digest, other.schedule_flags_digest,
            "changing TargetPhysics::{label} must change schedule_flags_digest"
        );
    }

    // Canonical float normalization: -0.0 == +0.0 and distinct NaN payloads match.
    let mut p_pos_zero = base_physics;
    p_pos_zero.mem_latency_ns = 0.0_f64;
    let mut p_neg_zero = base_physics;
    p_neg_zero.mem_latency_ns = -0.0_f64;
    assert_eq!(
        make_key(p_pos_zero),
        make_key(p_neg_zero),
        "-0.0 and +0.0 in TargetPhysics must hash identically"
    );

    let mut p_nan_a = base_physics;
    p_nan_a.l2_bw_gb_s = f64::from_bits(0x7ff8_0000_0000_0001);
    let mut p_nan_b = base_physics;
    p_nan_b.l2_bw_gb_s = f64::from_bits(0xfff8_0000_0000_0042);
    assert_eq!(
        make_key(p_nan_a),
        make_key(p_nan_b),
        "distinct NaN bit patterns in TargetPhysics must canonicalize identically"
    );
}

#[test]
fn equal_leading_extent_multi_slab_fails_closed_without_explicit_slab_rows_words() {
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_runtime::compile_bridge::compile_logical_entry;

    let src = SourceSet::new(vec![SourceFile {
        path: "equal_extent_two_slabs.seismic".into(),
        text: r#"
fn equal_extent_two_slabs[T, W](
    a: &slab tensor[T, W] f32,
    b: &slab tensor[T, W] f32,
    dst: &mut tensor[T, W] f32,
    shared_rows_per_slab: u32,
):
    for row in 0..T:
        parallel for col in 0..W:
            dst[row, col] = a[row, col] + b[row, col]
"#
        .into(),
    }]);
    let module = check_source(src).expect("check equal_extent_two_slabs");
    let entry_id = module
        .entries()
        .iter()
        .find(|e| e.name == "equal_extent_two_slabs")
        .expect("equal_extent_two_slabs entry")
        .id;
    let logical = module
        .entry(entry_id, &ElementBindings::default())
        .expect("instantiate equal_extent_two_slabs");

    let (target, caps) = cuda_sm120_target(1);

    // 1. Two distinct `&slab` tensors sharing the SAME leading extent `T` + one
    //    unused `u32` MUST fail closed without explicit `slab_rows_words`.
    let err = compile_logical_entry(
        &logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect_err("two &slab tensors with equal leading extent must fail closed without explicit slab_rows_words");
    assert!(
        matches!(err, CompileBridgeError::AbiMismatch { .. }),
        "expected AbiMismatch for equal-extent multi-slab entry, got: {err:?}"
    );

    // 2. Providing explicit `slab_rows_words` for both slab tensors compiles cleanly.
    let mut explicit_ctx = LoweringContext::default();
    let mut word = logical.schema().dimensions().len();
    for param in logical.schema().parameters() {
        match &param.kind {
            seismic_lang::entry::ParameterKind::Tensor { axes, .. } => word += axes.len() * 2,
            seismic_lang::entry::ParameterKind::Scalar { .. }
            | seismic_lang::entry::ParameterKind::Index { .. } => {
                if param.name == "shared_rows_per_slab" {
                    explicit_ctx
                        .abi.slab_rows_words
                        .insert(seismic_loop_ir::TensorId(0), word);
                    explicit_ctx
                        .abi.slab_rows_words
                        .insert(seismic_loop_ir::TensorId(1), word);
                }
                word += 1;
            }
            seismic_lang::entry::ParameterKind::Range { .. } => word += 2,
        }
    }
    let compiled = compile_logical_entry(
        &logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &explicit_ctx,
    )
    .expect("explicit slab_rows_words must resolve equal-extent multi-slab entry");
    assert!(
        compiled
            .source
            .text
            .contains(".visible .entry equal_extent_two_slabs"),
        "expected lowered PTX kernel for equal_extent_two_slabs"
    );
}

#[test]
fn metal_nax_target_advertises_32x32_mma_and_non_nax_does_not() {
    use seismic_runtime::compile_bridge::metal_target_from_props;

    let (nax_target, nax_caps) = metal_target_from_props(None, true, 32);
    assert_eq!(nax_target.name, "metal-nax");
    assert!(
        matches!(
            nax_caps.backend,
            BackendTarget::Metal {
                gpu_family: 10,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
                has_bf16: true,
            }
        ),
        "expected Metal Apple10 NAX caps, got {:?}",
        nax_caps.backend
    );
    assert!(
        nax_target
            .supported_mmas
            .iter()
            .any(|s| s.m >= 32 && s.n >= 32 && s.a == MmaElem::F16 && s.b == MmaElem::F16),
        "Metal NAX must advertise m>=32 F16 MMA spec: {:?}",
        nax_target.supported_mmas
    );
    let first_f16 = nax_target
        .supported_mmas
        .iter()
        .find(|s| s.a == MmaElem::F16 && s.b == MmaElem::F16)
        .expect("Metal NAX F16 MMA");
    assert_eq!(
        (first_f16.m, first_f16.n, first_f16.k),
        (32, 32, 32),
        "Metal NAX must prioritize 32x32x32 F16 NAX ahead of 8x8x8 simdgroup_matrix: {:?}",
        nax_target.supported_mmas
    );
    let first_bf16 = nax_target
        .supported_mmas
        .iter()
        .find(|s| s.a == MmaElem::BF16 && s.b == MmaElem::BF16)
        .expect("Metal NAX BF16 MMA");
    assert_eq!(
        (first_bf16.m, first_bf16.n, first_bf16.k),
        (32, 32, 32),
        "Metal NAX must prioritize 32x32x32 BF16 NAX ahead of 8x8x8 simdgroup_matrix: {:?}",
        nax_target.supported_mmas
    );
    assert!(
        nax_target
            .supported_mmas
            .iter()
            .any(|s| s.m >= 32 && s.n >= 32 && s.a == MmaElem::BF16 && s.b == MmaElem::BF16),
        "Metal NAX must advertise m>=32 BF16 MMA spec: {:?}",
        nax_target.supported_mmas
    );
    assert!(
        nax_target
            .supported_mmas
            .iter()
            .any(|s| s.m == 8 && s.n == 8 && s.k == 8 && s.a == MmaElem::F16),
        "Metal NAX must retain 8x8x8 F16 simdgroup MMA"
    );
    assert!(
        nax_target
            .supported_mmas
            .iter()
            .any(|s| s.m == 8 && s.n == 8 && s.k == 8 && s.a == MmaElem::BF16),
        "Metal NAX must retain 8x8x8 BF16 simdgroup MMA"
    );

    let (non_nax_target, non_nax_caps) = metal_target_from_props(None, false, 32);
    assert_eq!(non_nax_target.name, "metal");
    assert!(matches!(
        non_nax_caps.backend,
        BackendTarget::Metal {
            gpu_family: 9,
            has_nax_int8: false,
            ..
        }
    ));
    assert!(
        !non_nax_target.supported_mmas.iter().any(|s| s.m >= 32),
        "Non-NAX Metal must not advertise m>=32 NAX MMA specs: {:?}",
        non_nax_target.supported_mmas
    );
}

#[test]
fn cuda_target_gates_mma_specs_on_sm_arch() {
    use seismic_runtime::compile_bridge::cuda_target_from_props;

    // SM61 (Pascal): no tensor core MMAs, no BF16, no NVFP4, has dp4a.
    let (sm61_target, sm61_caps) =
        cuda_target_from_props(None, Some((6, 1)), false, 16);
    assert!(
        sm61_target.supported_mmas.is_empty(),
        "SM61 must not advertise MMA specs: {:?}",
        sm61_target.supported_mmas
    );
    assert!(matches!(
        sm61_caps.backend,
        BackendTarget::Cuda {
            sm_arch: 61,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: false,
        }
    ));

    // SM75 (Turing): F16 MMA only; no SM80 BF16/TF32/S8 and no SM120 NVFP4.
    let (sm75_target, sm75_caps) =
        cuda_target_from_props(None, Some((7, 5)), false, 16);
    assert!(
        sm75_target
            .supported_mmas
            .iter()
            .any(|s| s.a == MmaElem::F16 && s.b == MmaElem::F16),
        "SM75 must advertise F16 MMA"
    );
    assert!(
        !sm75_target.supported_mmas.iter().any(|s| matches!(
            s.a,
            MmaElem::BF16 | MmaElem::TF32 | MmaElem::S8 | MmaElem::NvFp4
        )),
        "SM75 must not advertise SM80/SM120 MMAs: {:?}",
        sm75_target.supported_mmas
    );
    assert!(matches!(
        sm75_caps.backend,
        BackendTarget::Cuda {
            sm_arch: 75,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: false,
        }
    ));

    // SM80 (Ampere): F16 16x8x16, BF16, TF32, S8; no SM120 NVFP4.
    let (sm80_target, sm80_caps) =
        cuda_target_from_props(None, Some((8, 0)), false, 16);
    assert!(sm80_target
        .supported_mmas
        .iter()
        .any(|s| s.a == MmaElem::F16 && s.k == 16));
    assert!(sm80_target
        .supported_mmas
        .iter()
        .any(|s| s.a == MmaElem::BF16));
    assert!(sm80_target
        .supported_mmas
        .iter()
        .any(|s| s.a == MmaElem::TF32));
    assert!(sm80_target
        .supported_mmas
        .iter()
        .any(|s| s.a == MmaElem::S8));
    assert!(!sm80_target.supported_mmas.contains(&SM120_NVFP4_MMA));
    assert!(matches!(
        sm80_caps.backend,
        BackendTarget::Cuda {
            sm_arch: 80,
            has_nvfp4_mma: false,
            has_bf16: true,
            ..
        }
    ));

    // SM120 (Blackwell) with fp4_mma=1: advertises SM120_NVFP4_MMA, while
    // SM75 with the same properties still gates out SM120_NVFP4_MMA.
    use seismic_lang::device::{cuda, DeviceProperties};
    struct FakeCudaQueries {
        fp4_mma: bool,
    }
    impl cuda::Queries for FakeCudaQueries {
        fn multiprocessor_count(&self) -> Option<u64> { Some(170) }
        fn warp_size(&self) -> Option<u64> { Some(32) }
        fn max_threads_per_block(&self) -> Option<u64> { Some(1024) }
        fn max_threads_per_multiprocessor(&self) -> Option<u64> { Some(1536) }
        fn max_shared_memory_per_block_optin(&self) -> Option<u64> { Some(99 * 1024) }
        fn max_shared_memory_per_multiprocessor(&self) -> Option<u64> { Some(100 * 1024) }
        fn max_grid_dim_x(&self) -> Option<u64> { Some((1 << 31) - 1) }
        fn max_grid_dim_y(&self) -> Option<u64> { Some(65_535) }
        fn max_grid_dim_z(&self) -> Option<u64> { Some(65_535) }
        fn l2_cache_size(&self) -> Option<u64> { Some(96 * 1024 * 1024) }
        fn cooperative_launch(&self) -> Option<bool> { Some(true) }
        fn fp4_mma(&self) -> Option<bool> { Some(self.fp4_mma) }
        fn max_registers_per_thread(&self) -> Option<u64> { Some(255) }
        fn max_registers_per_block(&self) -> Option<u64> { Some(65_536) }
    }
    let fp4_props = DeviceProperties::Cuda(
        cuda::describe(&FakeCudaQueries { fp4_mma: true }, &cuda::Probed::default())
            .expect("describe SM120 CUDA"),
    );
    let (sm120_target, sm120_caps) =
        cuda_target_from_props(Some(fp4_props), Some((12, 0)), false, 16);
    assert!(
        sm120_target.supported_mmas.contains(&SM120_NVFP4_MMA),
        "SM120 with fp4_mma must advertise SM120_NVFP4_MMA"
    );
    assert!(matches!(
        sm120_caps.backend,
        BackendTarget::Cuda {
            sm_arch: 120,
            has_nvfp4_mma: true,
            has_bf16: true,
            ..
        }
    ));
    let (sm75_gated_target, sm75_gated_caps) =
        cuda_target_from_props(Some(fp4_props), Some((7, 5)), false, 16);
    assert!(
        !sm75_gated_target.supported_mmas.contains(&SM120_NVFP4_MMA),
        "SM75 must never advertise SM120_NVFP4_MMA even if fp4_mma property is set"
    );
    assert!(matches!(
        sm75_gated_caps.backend,
        BackendTarget::Cuda {
            sm_arch: 75,
            has_nvfp4_mma: false,
            has_bf16: false,
            ..
        }
    ));

    // Missing compute_capability must NEVER synthesize SM120/SM121 from preference
    // flags or fp4_mma; it must fall back conservatively to SM80 with fp4_mma=false.
    let (unknown_cc_target, unknown_cc_caps) =
        cuda_target_from_props(Some(fp4_props), None, true, 16);
    assert!(
        !unknown_cc_target.supported_mmas.contains(&SM120_NVFP4_MMA),
        "Absent compute_capability must never synthesize SM120_NVFP4_MMA: {:?}",
        unknown_cc_target.supported_mmas
    );
    assert!(matches!(
        unknown_cc_caps.backend,
        BackendTarget::Cuda {
            sm_arch: 80,
            has_nvfp4_mma: false,
            has_bf16: true,
            ..
        }
    ));
}

#[test]
fn cpu_target_advertises_sme2_outer_product_mmas_when_bf16_tiles_supported() {
    use seismic_lang::device::{cpu, DeviceProperties};
    use seismic_runtime::compile_bridge::{
        cpu_target_from_props_with_features, CpuHostFeatures,
    };

    struct FakeCpuQueries {
        cores: u64,
        bf16_tiles: bool,
    }
    impl cpu::Queries for FakeCpuQueries {
        fn worker_cores(&self) -> Option<u64> {
            Some(self.cores)
        }
        fn bf16_tiles(&self) -> Option<bool> {
            Some(self.bf16_tiles)
        }
    }

    let bf16_tile_props = DeviceProperties::Cpu(
        cpu::describe(
            &FakeCpuQueries {
                cores: 16,
                bf16_tiles: true,
            },
            &cpu::Probed::default(),
        )
        .expect("describe x86 AVX-512 BF16 CPU"),
    );

    // 1. x86_64 with `bf16_tiles = true` (AVX-512 BF16) must NEVER select ArmSme2,
    // even if a caller mistakenly sets `has_sme2 = true` on non-aarch64.
    let (x86_target, x86_caps) = cpu_target_from_props_with_features(
        Some(bf16_tile_props.clone()),
        CpuHostFeatures {
            is_aarch64: false,
            has_sme2: true,
            has_neon_sdot: false,
            has_avx512_vnni: true,
            simd_f32_lanes: 16,
        },
        16);
    assert_eq!(x86_target.name, "cpu");
    assert!(
        x86_target.supported_mmas.is_empty(),
        "x86_64 bf16_tiles must never advertise ARM SME2 MMAs: {:?}",
        x86_target.supported_mmas
    );
    assert!(matches!(
        x86_caps.backend,
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: false,
            has_avx512_vnni: true,
        }
    ));

    // 2. Plain AArch64 NEON (no SME2 hardware) must NEVER advertise SME2 MMAs
    // even if `bf16_tiles` is set in DeviceProperties.
    let (neon_target, neon_caps) = cpu_target_from_props_with_features(
        Some(bf16_tile_props),
        CpuHostFeatures {
            is_aarch64: true,
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
            simd_f32_lanes: 4,
        },
        16);
    assert_eq!(neon_target.name, "cpu");
    assert!(neon_target.supported_mmas.is_empty());
    assert!(matches!(
        neon_caps.backend,
        BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        }
    ));

    // 3. Genuine AArch64 SME2 hardware advertises 16x16 outer-product MMAs
    // even when `bf16_tiles` (which is x86_64-only) is false.
    let arm_props = DeviceProperties::Cpu(
        cpu::describe(
            &FakeCpuQueries {
                cores: 12,
                bf16_tiles: false,
            },
            &cpu::Probed::default(),
        )
        .expect("describe AArch64 SME2 CPU"),
    );
    let (sme2_target, sme2_caps) = cpu_target_from_props_with_features(
        Some(arm_props),
        CpuHostFeatures {
            is_aarch64: true,
            has_sme2: true,
            has_neon_sdot: true,
            has_avx512_vnni: false,
            simd_f32_lanes: 16,
        },
        16);
    assert_eq!(sme2_target.name, "cpu-sme2");
    assert!(
        sme2_target
            .supported_mmas
            .iter()
            .any(|s| s.m == 16 && s.n == 16 && s.k == 1 && s.a == MmaElem::BF16),
        "SME2 CPU must advertise 16x16x1 BF16 outer-product MMA: {:?}",
        sme2_target.supported_mmas
    );
    assert!(
        sme2_target
            .supported_mmas
            .iter()
            .any(|s| s.m == 16 && s.n == 16 && s.k == 4 && s.a == MmaElem::S8),
        "SME2 CPU must advertise 16x16x4 S8 outer-product MMA: {:?}",
        sme2_target.supported_mmas
    );
    assert!(matches!(
        sme2_caps.backend,
        BackendTarget::Cpu {
            has_sme2: true,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        }
    ));
}

#[test]
fn shape_proof_bits_distinguishes_arbitrary_format_divisors() {
    use seismic_loop_ir::TensorId;
    use seismic_runtime::compile_cache::ShapeProofBits;

    // 1. Quantized block/group divisors: NVFP4 (block=64, group=16) vs Q4_K (block=256).
    let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
    assert_eq!(nvfp4.elems_per_block(), 64);

    let mut ctx_nvfp4_k16 = LoweringContext::default();
    ctx_nvfp4_k16.abi.tensor_formats.insert(TensorId(0), nvfp4.clone());
    ctx_nvfp4_k16.abi.k_extent = Some(16);
    let proofs_nvfp4_k16 = ShapeProofBits::from_lowering_context(&ctx_nvfp4_k16);
    assert!(
        proofs_nvfp4_k16
            .divisibility_proofs
            .contains(&(ShapeProofBits::AXIS_K, 16)),
        "k=16 must prove group=16 divisibility for NVFP4: {:?}",
        proofs_nvfp4_k16.divisibility_proofs
    );
    assert!(
        !proofs_nvfp4_k16
            .divisibility_proofs
            .contains(&(ShapeProofBits::AXIS_K, 64)),
        "k=16 must not prove block=64 divisibility for NVFP4"
    );

    let mut ctx_nvfp4_k64 = LoweringContext::default();
    ctx_nvfp4_k64.abi.tensor_formats.insert(TensorId(0), nvfp4);
    ctx_nvfp4_k64.abi.k_extent = Some(64);
    let proofs_nvfp4_k64 = ShapeProofBits::from_lowering_context(&ctx_nvfp4_k64);
    assert!(
        proofs_nvfp4_k64
            .divisibility_proofs
            .contains(&(ShapeProofBits::AXIS_K, 64)),
        "k=64 must prove block=64 divisibility for NVFP4: {:?}",
        proofs_nvfp4_k64.divisibility_proofs
    );
    assert_ne!(proofs_nvfp4_k16, proofs_nvfp4_k64);

    // 2. Dense 16B alignment divisors: F32 (4 elems) vs F16 (8 elems).
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32");
    let f16_fmt = OperandFormat::from_registry_name("f16").expect("f16");

    let mut ctx_f32_k4 = LoweringContext::default();
    ctx_f32_k4.abi.tensor_formats.insert(TensorId(0), f32_fmt);
    ctx_f32_k4.abi.k_extent = Some(4);
    let proofs_f32_k4 = ShapeProofBits::from_lowering_context(&ctx_f32_k4);
    assert!(
        proofs_f32_k4
            .divisibility_proofs
            .contains(&(ShapeProofBits::AXIS_K, 4)),
        "F32 k=4 must prove 16B alignment (4 elems): {:?}",
        proofs_f32_k4.divisibility_proofs
    );

    let mut ctx_f16_k4 = LoweringContext::default();
    ctx_f16_k4.abi.tensor_formats.insert(TensorId(0), f16_fmt.clone());
    ctx_f16_k4.abi.k_extent = Some(4);
    let proofs_f16_k4 = ShapeProofBits::from_lowering_context(&ctx_f16_k4);
    assert!(
        !proofs_f16_k4
            .divisibility_proofs
            .contains(&(ShapeProofBits::AXIS_K, 8)),
        "F16 k=4 must NOT prove 16B alignment (8 elems): {:?}",
        proofs_f16_k4.divisibility_proofs
    );
    assert_ne!(proofs_f32_k4, proofs_f16_k4);

    let mut ctx_f16_k8 = LoweringContext::default();
    ctx_f16_k8.abi.tensor_formats.insert(TensorId(0), f16_fmt);
    ctx_f16_k8.abi.k_extent = Some(8);
    let proofs_f16_k8 = ShapeProofBits::from_lowering_context(&ctx_f16_k8);
    assert!(
        proofs_f16_k8
            .divisibility_proofs
            .contains(&(ShapeProofBits::AXIS_K, 8)),
        "F16 k=8 must prove 16B alignment (8 elems): {:?}",
        proofs_f16_k8.divisibility_proofs
    );

    // 3. Q4_K (elems_per_block = 256) distinguishes k=128 vs k=256.
    let q4k = OperandFormat::from_registry_name("q4k").expect("q4k");
    assert_eq!(q4k.elems_per_block(), 256);
    let mut ctx_q4k_128 = LoweringContext::default();
    ctx_q4k_128.abi.tensor_formats.insert(TensorId(0), q4k.clone());
    ctx_q4k_128.abi.k_extent = Some(128);
    let proofs_q4k_128 = ShapeProofBits::from_lowering_context(&ctx_q4k_128);
    assert!(!proofs_q4k_128
        .divisibility_proofs
        .contains(&(ShapeProofBits::AXIS_K, 256)));

    let mut ctx_q4k_256 = LoweringContext::default();
    ctx_q4k_256.abi.tensor_formats.insert(TensorId(0), q4k);
    ctx_q4k_256.abi.k_extent = Some(256);
    let proofs_q4k_256 = ShapeProofBits::from_lowering_context(&ctx_q4k_256);
    assert!(proofs_q4k_256
        .divisibility_proofs
        .contains(&(ShapeProofBits::AXIS_K, 256)));
}

#[test]
fn explicit_port_binding_slab_rows_per_slab_binds_single_and_multi_slab_and_fails_closed_when_unlinked()
{
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_lang::entry::{ElementBindings, PortBinding};
    use seismic_runtime::compile_bridge::compile_logical_entry;

    let (target, caps) = cuda_sm120_target(1);

    // 1. Single-slab entry with explicit `&slab(my_slab_div)` PLUS unrelated
    //    unused `u32` parameters compiles cleanly with `LoweringContext::default()`.
    let single_src = SourceSet::new(vec![SourceFile {
        path: "explicit_single_slab.seismic".into(),
        text: r#"
fn explicit_single_slab[M, T, W](
    src: &slab(my_slab_div) tensor[T, W] f32,
    dst: &mut tensor[M, W] f32,
    rows: &tensor[M] i32,
    unrelated_a: u32,
    my_slab_div: u32,
    unrelated_b: u32,
):
    for i in 0..M:
        let s = rows[i]
        parallel for c in 0..W:
            dst[i, c] = src[s, c]
"#
        .into(),
    }]);
    let single_mod = check_source(single_src).expect("check explicit_single_slab");
    let single_id = single_mod
        .entries()
        .iter()
        .find(|e| e.name == "explicit_single_slab")
        .unwrap()
        .id;
    let single_logical = single_mod
        .entry(single_id, &ElementBindings::default())
        .expect("instantiate explicit_single_slab");
    let my_div_id = single_logical
        .schema()
        .parameters()
        .iter()
        .find(|p| p.name == "my_slab_div")
        .unwrap()
        .id;
    assert_eq!(
        single_logical.schema().parameters()[0].binding,
        PortBinding::Slab {
            rows_per_slab: Some(my_div_id),
        }
    );
    let single_compiled = compile_logical_entry(
        &single_logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect("explicit &slab(my_slab_div) must compile without slab_rows_words even with unrelated unused u32 params");
    assert!(
        single_compiled
            .source
            .text
            .contains(".visible .entry explicit_single_slab"),
        "expected lowered PTX kernel for explicit_single_slab"
    );

    // 2. Multi-slab entry with equal leading extents `T`, distinct rows_per_slab
    //    params, and unrelated unused `u32` params compiles cleanly with
    //    `LoweringContext::default()`.
    let multi_src = SourceSet::new(vec![SourceFile {
        path: "explicit_multi_slab_equal_extent.seismic".into(),
        text: r#"
fn explicit_multi_slab[T, W](
    a: &slab(rows_a) tensor[T, W] f32,
    b: &slab(rows_b) tensor[T, W] f32,
    dst: &slab(rows_dst) mut tensor[T, W] f32,
    unused_tag_0: u32,
    rows_b: u32,
    rows_dst: u32,
    unused_tag_1: u32,
    rows_a: u32,
):
    for row in 0..T:
        parallel for col in 0..W:
            dst[row, col] = a[row, col] + b[row, col]
"#
        .into(),
    }]);
    let multi_mod = check_source(multi_src).expect("check explicit_multi_slab");
    let multi_id = multi_mod
        .entries()
        .iter()
        .find(|e| e.name == "explicit_multi_slab")
        .unwrap()
        .id;
    let multi_logical = multi_mod
        .entry(multi_id, &ElementBindings::default())
        .expect("instantiate explicit_multi_slab");
    let multi_compiled = compile_logical_entry(
        &multi_logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect("explicit multi-slab entry with equal leading extents must compile with LoweringContext::default()");
    assert!(
        multi_compiled
            .source
            .text
            .contains(".visible .entry explicit_multi_slab"),
        "expected lowered PTX kernel for explicit_multi_slab"
    );

    // 3. Unlinked single `&slab` WITH a single unreferenced `u32` parameter MUST
    //    fail closed (zero unreferenced-u32 guessing!).
    let unlinked_src = SourceSet::new(vec![SourceFile {
        path: "unlinked_single_slab.seismic".into(),
        text: r#"
fn unlinked_single_slab[M, T, W](
    src: &slab tensor[T, W] f32,
    dst: &mut tensor[M, W] f32,
    rows: &tensor[M] i32,
    maybe_rows_or_delay_ms: u32,
):
    for i in 0..M:
        let s = rows[i]
        parallel for c in 0..W:
            dst[i, c] = src[s, c]
"#
        .into(),
    }]);
    let unlinked_mod = check_source(unlinked_src).expect("check unlinked_single_slab");
    let unlinked_id = unlinked_mod
        .entries()
        .iter()
        .find(|e| e.name == "unlinked_single_slab")
        .unwrap()
        .id;
    let unlinked_logical = unlinked_mod
        .entry(unlinked_id, &ElementBindings::default())
        .expect("instantiate unlinked_single_slab");
    let unlinked_err = compile_logical_entry(
        &unlinked_logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect_err("unlinked &slab with 1 unreferenced u32 must fail closed without guessing");
    assert!(
        matches!(unlinked_err, CompileBridgeError::AbiMismatch { .. }),
        "expected AbiMismatch for unlinked single slab, got: {unlinked_err:?}"
    );

    // 4. Conflicting schema `PortBinding::Slab { rows_per_slab: Some(..) }` vs
    //    `LoweringContext::slab_rows_words` MUST fail closed.
    let mut conflict_ctx = LoweringContext::default();
    conflict_ctx
        .abi.slab_rows_words
        .insert(seismic_loop_ir::TensorId(0), 999);
    let conflict_err = compile_logical_entry(
        &single_logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &conflict_ctx,
    )
    .expect_err("conflicting schema rows_per_slab and slab_rows_words must fail closed");
    assert!(
        matches!(conflict_err, CompileBridgeError::AbiMismatch { .. }),
        "expected AbiMismatch for conflicting slab rows binding, got: {conflict_err:?}"
    );

    // 5. FourLayerCacheKey distinguishes entries whose only difference is which
    //    `u32` parameter supplies `PortBinding::Slab { rows_per_slab }`.
    let single_swapped_src = SourceSet::new(vec![SourceFile {
        path: "explicit_single_slab.seismic".into(),
        text: r#"
fn explicit_single_slab[M, T, W](
    src: &slab(unrelated_a) tensor[T, W] f32,
    dst: &mut tensor[M, W] f32,
    rows: &tensor[M] i32,
    unrelated_a: u32,
    my_slab_div: u32,
    unrelated_b: u32,
):
    for i in 0..M:
        let s = rows[i]
        parallel for c in 0..W:
            dst[i, c] = src[s, c]
"#
        .into(),
    }]);
    let swapped_mod = check_source(single_swapped_src).expect("check swapped single slab");
    let swapped_id = swapped_mod
        .entries()
        .iter()
        .find(|e| e.name == "explicit_single_slab")
        .unwrap()
        .id;
    let swapped_logical = swapped_mod
        .entry(swapped_id, &ElementBindings::default())
        .expect("instantiate swapped single slab");
    let key_a = seismic_runtime::compile_bridge::FourLayerCacheKey::try_from_inputs(
        &single_logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect("cache key for my_slab_div");
    let key_b = seismic_runtime::compile_bridge::FourLayerCacheKey::try_from_inputs(
        &swapped_logical,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
    )
    .expect("cache key for unrelated_a");
    assert_ne!(
        key_a, key_b,
        "FourLayerCacheKey must distinguish different PortBinding::Slab rows_per_slab parameter IDs"
    );
}

#[test]
fn rt3_dynamic_smem_bytes_zero_for_static_and_exact_for_cuda_extern_shared() {
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_runtime::compile_cache::{CompiledEntryCacheRecord, FourLayerCacheKey};
    use seismic_schedule::{ScheduledKernel, StepNode};

    fn make_staged_smem_entry(name: &str, elems: usize) -> LogicalEntry {
        let src = format!(
            "fn {name}(x: &tensor[1, {elems}] f32, out: &mut tensor[1] f32):\n\
             \x20   let mut tmp = tensor[1, {elems}] f32\n\
             \x20   parallel for i in 0..1:\n\
             \x20       parallel for j in 0..{elems}:\n\
             \x20           tmp[i, j] = x[i, j] + 1.0\n\
             \x20   parallel for i in 0..1:\n\
             \x20       let mut s = 0.0\n\
             \x20       for j in 0..{elems}:\n\
             \x20           s = s + tmp[i, j]\n\
             \x20       out[i] = s\n"
        );
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: format!("{name}.seismic"),
            text: src,
        }]))
        .unwrap_or_else(|e| panic!("check {name}: {e:?}"));
        let id = module.entries()[0].id;
        module
            .entry(id, &ElementBindings::default())
            .unwrap_or_else(|e| panic!("instantiate {name}: {e:?}"))
    }

    // 5120 f32 = 20 KiB (> 16 KiB Apple Silicon half-limit, <= 32 KiB Metal limit).
    let entry_20k = make_staged_smem_entry("smem_staged_20k", 5120);
    // 8192 f32 = 32 KiB (<= 48 KiB CUDA static .shared limit; > 255 regs/thread at 32 threads).
    let entry_32k = make_staged_smem_entry("smem_staged_32k", 8192);
    // 16384 f32 = 64 KiB (> 48 KiB CUDA static limit, <= 99 KiB SM120 CTA limit).
    let entry_64k = make_staged_smem_entry("smem_staged_64k", 16384);
    let options = ScheduleProgramOptions::for_tests();

    fn collect_launches(
        compiled: &seismic_runtime::compile_bridge::CompiledLogicalEntry,
    ) -> (Vec<&ScheduledKernel>, Vec<&seismic_native_target::ProgramSource>) {
        let kernels: Vec<&ScheduledKernel> = compiled
            .artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        let mut sources = Vec::with_capacity(1 + compiled.extra_sources.len());
        sources.push(&compiled.source);
        sources.extend(compiled.extra_sources.iter());
        assert_eq!(kernels.len(), sources.len());
        assert_eq!(kernels.len(), compiled.launch_dynamic_smem_bytes.len());
        (kernels, sources)
    }

    // 1. Metal kernel with `budget.smem_bytes == 20 KiB > 16 KiB` ALWAYS declares
    //    static `threadgroup uint8_t smem_arena[N];` in MSL, so
    //    `launch_dynamic_smem_bytes` must be strictly 0 (preventing 2x = 40 KiB
    //    threadgroup double-allocation that crashes Apple Silicon's 32 KiB limit).
    {
        let (mut target, caps) = metal_3_2_target(1);
        target.max_threads_per_cta = 32;
        let compiled = compile_logical_entry(
            &entry_20k,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &LoweringContext::default(),
        )
        .expect("Metal 20 KiB staged SMEM entry must compile");
        let (kernels, sources) = collect_launches(&compiled);
        assert!(
            kernels.iter().any(|k| k.budget().smem_bytes >= 20 * 1024),
            "Metal 20 KiB staged entry must privatize >= 20 KiB into threadgroup SMEM; budgets={:?}",
            kernels.iter().map(|k| k.budget().smem_bytes).collect::<Vec<_>>()
        );
        assert!(
            sources
                .iter()
                .any(|s| s.text.contains("threadgroup uint8_t smem_arena[")),
            "Metal kernel with smem_bytes > 0 must declare static smem_arena"
        );
        assert_eq!(
            compiled.launch_dynamic_smem_bytes,
            vec![0; kernels.len()],
            "Metal static threadgroup arena must emit dynamic_smem_bytes == 0 (no 2x double-alloc)"
        );
    }

    // 2. CUDA kernel with `0 < smem <= 48 KiB` (32 KiB) allocates static `.shared`,
    //    so `launch_dynamic_smem_bytes` must be strictly 0 (no 2x double-allocation).
    {
        let (mut target, caps) = cuda_sm120_target(1);
        target.max_threads_per_cta = 32;
        let compiled = compile_logical_entry(
            &entry_32k,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &LoweringContext::default(),
        )
        .expect("CUDA 32 KiB staged SMEM entry must compile");
        let (kernels, sources) = collect_launches(&compiled);
        assert!(
            kernels.iter().any(|k| k.budget().smem_bytes >= 32 * 1024),
            "expected CUDA 32 KiB launch with budget.smem_bytes >= 32 KiB; budgets={:?}",
            kernels.iter().map(|k| k.budget().smem_bytes).collect::<Vec<_>>()
        );
        assert!(
            kernels.iter().all(|k| k.budget().smem_bytes <= 49_152),
            "expected all CUDA 32 KiB launches <= 48 KiB for static .shared test"
        );
        assert!(
            sources.iter().any(|s| s.text.contains(".shared")),
            "expected static .shared declaration in PTX"
        );
        assert!(
            sources.iter().all(|s| !s.text.contains(".extern .shared")),
            "CUDA kernel <= 48 KiB must NOT promote to .extern .shared"
        );
        assert_eq!(
            compiled.launch_dynamic_smem_bytes,
            vec![0; kernels.len()],
            "CUDA static .shared kernel (<= 48 KiB) must emit dynamic_smem_bytes == 0"
        );
    }

    // 3. CUDA kernel promoted to `.extern .shared` (> 48 KiB, 64 KiB) must emit exact
    //    `dynamic_smem_bytes == PtxSignature.dynamic_smem_bytes` (> 49_152) and
    //    round-trip cleanly through `CompiledEntryCacheRecord`.
    {
        let (mut target, caps) = cuda_sm120_target(1);
        target.max_threads_per_cta = 32;
        let ctx = LoweringContext::default();
        let compiled = compile_logical_entry(
            &entry_64k,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &ctx,
        )
        .expect("CUDA SM120 64 KiB staged SMEM entry must compile");
        let (kernels, sources) = collect_launches(&compiled);

        let mut saw_promoted = false;
        for (idx, (kernel, src)) in kernels.iter().zip(sources.iter()).enumerate() {
            let dyn_bytes = compiled.launch_dynamic_smem_bytes[idx];
            if src.text.contains(".extern .shared") {
                saw_promoted = true;
                assert!(
                    src.text.contains("__seismic_dyn_smem[]"),
                    "promoted PTX must declare __seismic_dyn_smem[]"
                );
                assert!(
                    dyn_bytes > 49_152,
                    "CUDA .extern .shared kernel must report dynamic_smem_bytes > 48 KiB, got {dyn_bytes}"
                );
                assert!(
                    dyn_bytes >= kernel.budget().smem_bytes,
                    "emitter-aligned dynamic_smem_bytes ({dyn_bytes}) must never under-allocate budget ({})",
                    kernel.budget().smem_bytes
                );

                assert_eq!(
                    dyn_bytes,
                    64 * 1024,
                    "64 KiB promoted CUDA .extern .shared kernel must report exact 65536 dynamic_smem_bytes"
                );
                assert_eq!(
                    dyn_bytes,
                    compiled.launch_scratch_layouts[idx].scratch_smem_bytes,
                    "compile_bridge launch_dynamic_smem_bytes must match exact promoted SMEM arena size"
                );
            } else {
                assert_eq!(
                    dyn_bytes, 0,
                    "non-promoted CUDA launch {idx} must emit dynamic_smem_bytes == 0"
                );
            }
        }
        assert!(
            saw_promoted,
            "expected SM120 64 KiB staged SMEM entry to promote to .extern .shared (> 48 KiB); budgets={:?}",
            kernels.iter().map(|k| k.budget().smem_bytes).collect::<Vec<_>>()
        );

        // Verify Tier-2 cache record preserves `launch_dynamic_smem_bytes` identically
        // and fails closed on length mismatch.
        let key = FourLayerCacheKey::try_from_inputs(
            &entry_64k,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &ctx,
        )
        .expect("cache key");
        let record = CompiledEntryCacheRecord::from_compiled(key.clone(), &compiled);
        assert_eq!(
            record.launch_dynamic_smem_bytes,
            compiled.launch_dynamic_smem_bytes
        );
        let encoded = record.encode_bytes();
        let decoded = CompiledEntryCacheRecord::decode_bytes(&encoded, &key)
            .expect("decode persisted record");
        let hydrated = decoded.hydrate(&target).expect("hydrate persisted record");
        assert_eq!(
            hydrated.launch_dynamic_smem_bytes,
            compiled.launch_dynamic_smem_bytes
        );

        let mut corrupted = decoded;
        corrupted.launch_dynamic_smem_bytes.clear();
        assert!(
            corrupted.hydrate(&target).is_none(),
            "corrupted launch_dynamic_smem_bytes length must fail closed on hydrate"
        );
    }
}

#[test]
fn md4_host_port_preceding_device_ports_uses_schema_buffer_ordinals() {
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;

    // Schema-buffer ordinals:
    //   0: host_ctrl (&host tensor[4] i32) -- NOT bound on device
    //   1: x (&tensor[M, K] f16)           -- bound device ordinal 0
    //   2: w (&tensor[N, K] f16)           -- bound device ordinal 1
    //   3: result (tensor[M, N] f32)       -- bound device ordinal 2
    let src = "\
fn host_prefixed_linear[M, N, K](
    host_ctrl: &host tensor[4] i32,
    x: &tensor[M, K] f16,
    w: &tensor[N, K] f16,
    y: &mut tensor[M, N] f32,
):
    parallel for m in 0..M:
        parallel for n in 0..N:
            let mut acc = f32(0.0)
            for k in 0..K:
                acc = fma(f32(x[m, k]), f32(w[n, k]), acc)
            y[m, n] = acc
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "md4_host_prefixed.seismic".to_string(),
        text: src.to_string(),
    }]))
    .expect("check host_prefixed_linear");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "host_prefixed_linear")
        .expect("host_prefixed_linear entry");
    let entry = module
        .entry(info.id, &ElementBindings::new())
        .expect("instantiate host_prefixed_linear");

    let (target, caps) = cuda_sm120_target(16);
    let options = ScheduleProgramOptions::for_tests();
    let ctx = LoweringContext::default();
    let compiled = compile_logical_entry(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &ctx,
    )
    .expect("compile host_prefixed_linear on CUDA SM120");

    assert!(
        !compiled.origin_aligned_16b_ordinals.is_empty(),
        "tiled f16 contraction on SM120 must record 16-byte origin-aligned input ordinals"
    );
    assert!(
        !compiled.origin_aligned_16b_ordinals.contains(&0),
        "schema-buffer ordinal 0 is the `&host` port and must never be in origin_aligned_16b_ordinals: {:?}",
        compiled.origin_aligned_16b_ordinals
    );
    assert!(
        compiled.origin_aligned_16b_ordinals.contains(&1)
            && compiled.origin_aligned_16b_ordinals.contains(&2),
        "device inputs `x` (schema ordinal 1) and `w` (schema ordinal 2) must be recorded in schema-buffer ordinal space, got {:?}",
        compiled.origin_aligned_16b_ordinals
    );

    // 2. Runtime enforcement check on live GPU device (via NativeGraph, when available):
    //    - `host_ctrl` (schema ordinal 0) at byte_offset=4 (unaligned) with
    //      16B-aligned `x` (ordinal 1), `w` (ordinal 2), `y` (ordinal 3)
    //      must SUCCEED.
    //    - `w` (schema ordinal 2) at byte_offset=36 (unaligned, % 16 == 4)
    //      must FAIL CLOSED with `SubmissionFailed` identifying exact
    //      `buffer ordinal 2` when ordinal 2 is in `origin_aligned_16b_ordinals`.
    if let Some((_backend, device)) = open_gpu_test_device() {
        use seismic_lang::registry::representation;
        use seismic_runtime::api::kernel::{prepare_from_logical_entry, EncodedWorkflowArgs};
        use seismic_runtime::api::tensor::TensorInner;
        use seismic_runtime::api::CallError;
        use seismic_runtime::compile_bridge::form_compiled_logical_entry;
        use seismic_runtime::memory::Charges;
        use seismic_runtime::native::graph::NativeGraphDraft;
        use std::sync::Arc;

        let formed = form_compiled_logical_entry(
            &device,
            &entry,
            AdmitContract::Standard,
            16,
            &options,
            &ctx,
        )
        .expect("form host_prefixed_linear on live GPU");
        assert!(
            !formed.compiled.origin_aligned_16b_ordinals.contains(&0),
            "compiled entry must never treat host port ordinal 0 as 16B-aligned: {:?}",
            formed.compiled.origin_aligned_16b_ordinals
        );

        let (prepared, _artifact) = prepare_from_logical_entry(
            &device,
            &module,
            info.id,
            &entry,
            AdmitContract::Standard,
            16,
            &options,
            &ctx,
        )
        .expect("prepare host_prefixed_linear on live GPU");

        let m = 16u64;
        let n = 16u64;
        let k = 18u64; // 18 * 2 = 36 bytes/row (36 % 16 == 4 -> unaligned row-1 slice!)
        let i32_repr = representation("i32").expect("i32");
        let f16_repr = representation("f16").expect("f16");
        let f32_repr = representation("f32").expect("f32");
        let charges = Charges::tally(&device);

        let kernel = Arc::new(prepared);
        let mut draft = NativeGraphDraft::new(&device);
        let dims = [("M", m), ("N", n), ("K", k)];
        let host_port = draft
            .port_for(&kernel, "host_ctrl", &dims)
            .expect("host_ctrl port");
        let x_port = draft.port_for(&kernel, "x", &dims).expect("x port");
        let w_port = draft.port_for(&kernel, "w", &dims).expect("w port");
        let y_port = draft.port_for(&kernel, "y", &dims).expect("y port");

        let mut args = EncodedWorkflowArgs::new();
        args.push_result_tensor(host_port.reference());
        args.push_result_tensor(x_port.reference());
        args.push_result_tensor(w_port.reference());
        args.push_result_tensor(y_port.reference());
        let _out_ref = draft
            .enqueue(&kernel, args)
            .expect("enqueue host_prefixed_linear");
        let plan = Arc::new(draft.seal().expect("seal host_prefixed_linear"));

        let host_big = TensorInner::zeros(&charges, i32_repr, &[5]).expect("host_big");
        let host_unaligned = Arc::new(host_big.slice_leading(1, 5).expect("host slice offset=4"));
        let x_aligned = Arc::new(TensorInner::zeros(&charges, f16_repr, &[m, k]).expect("x"));
        let w_aligned = Arc::new(TensorInner::zeros(&charges, f16_repr, &[n, k]).expect("w"));
        let y_aligned = Arc::new(TensorInner::zeros(&charges, f32_repr, &[m, n]).expect("y"));
        let w_big = TensorInner::zeros(&charges, f16_repr, &[n + 1, k]).expect("w_big");
        let w_unaligned = Arc::new(w_big.slice_leading(1, n + 1).expect("w slice offset=36"));

        // Case A: unaligned host port (ordinal 0) + aligned device ports -> must succeed.
        {
            let mut bindings = plan.bindings();
            bindings
                .set(&charges, host_port, host_unaligned.clone())
                .expect("bind unaligned host_ctrl");
            bindings
                .set(&charges, x_port, x_aligned.clone())
                .expect("bind aligned x");
            bindings
                .set(&charges, w_port, w_aligned)
                .expect("bind aligned w");
            bindings
                .set(&charges, y_port, y_aligned.clone())
                .expect("bind aligned y");
            let mut slot = plan.new_slot(&charges).expect("slot");
            let outputs = plan.new_outputs(&charges).expect("outputs");
            let run = slot.attach(bindings, outputs).expect("attach");
            let (_outputs, completion) = run
                .submit()
                .expect("unaligned host port with aligned device ports must succeed");
            completion.wait().expect("wait");
        }

        // Case B: unaligned `w` (schema ordinal 2) -> must fail closed when ordinal 2 is required.
        if formed.compiled.origin_aligned_16b_ordinals.contains(&2) {
            let mut bindings = plan.bindings();
            bindings
                .set(&charges, host_port, host_unaligned)
                .expect("bind host_ctrl");
            bindings
                .set(&charges, x_port, x_aligned)
                .expect("bind aligned x");
            bindings
                .set(&charges, w_port, w_unaligned)
                .expect("bind unaligned w");
            bindings
                .set(&charges, y_port, y_aligned)
                .expect("bind aligned y");
            let mut slot = plan.new_slot(&charges).expect("slot");
            let outputs = plan.new_outputs(&charges).expect("outputs");
            let run = slot.attach(bindings, outputs).expect("attach");
            let err = run
                .submit()
                .err()
                .expect("unaligned `w` (schema ordinal 2) must fail closed");
            assert!(
                matches!(err, CallError::Execution(_)),
                "expected CallError::Execution on misaligned buffer ordinal 2, got {err:?}"
            );
            let msg = format!("{err:?}");
            assert!(
                msg.contains("buffer ordinal 2"),
                "error must identify exact schema buffer ordinal 2, got: {msg}"
            );
        }
    }
}

#[test]
fn ct6_cpu_target_forms_and_executes_through_compile_bridge() {
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_lang::registry::representation;
    use seismic_runtime::api::kernel::{
        prepare_from_logical_entry, EncodedScalar, EncodedWorkflowArgs,
    };
    use seismic_runtime::api::tensor::TensorInner;
    use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
    use seismic_runtime::compile_bridge::form_compiled_logical_entry;
    use seismic_runtime::devices::Devices;
    use seismic_runtime::memory::Charges;
    use seismic_runtime::native::graph::NativeGraphDraft;
    use std::sync::Arc;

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
        .expect("open local CPU device");

    let custom_src = "\
fn cpu_scale_add[N](x: &tensor[N] f32, out: &mut tensor[N] f32, alpha: f32, beta: f32):
    parallel for i in 0..N:
        out[i] = x[i] * alpha + beta
";
    let custom_mod = check_source(SourceSet::new(vec![SourceFile {
        path: "ct6_cpu_scale_add.seismic".to_string(),
        text: custom_src.to_string(),
    }]))
    .expect("check cpu_scale_add");
    let info = custom_mod
        .entries()
        .iter()
        .find(|e| e.name == "cpu_scale_add")
        .expect("cpu_scale_add entry");
    let logical = custom_mod
        .entry(info.id, &ElementBindings::new())
        .expect("instantiate cpu_scale_add");

    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    // 1. `form_compiled_logical_entry` must succeed on `OpenedKind::Cpu` (no UnsupportedTarget).
    let formed = form_compiled_logical_entry(
        &device,
        &logical,
        AdmitContract::Standard,
        1,
        &options,
        &lowering_ctx,
    )
    .expect("form_compiled_logical_entry must succeed on CPU");
    assert_eq!(formed.compiled.entry_name, "cpu_scale_add");
    assert!(
        formed.artifact_identity.0.starts_with("cpu;"),
        "expected cpu artifact identity, got `{}`",
        formed.artifact_identity.0
    );
    assert!(!formed.launches.is_empty());
    assert!(!formed.launches[0].artifact_key.as_str().is_empty());

    // 2. End-to-end prepare + execute on CPU verifies bit-exact numerical output.
    let (prepared, _artifact) = prepare_from_logical_entry(
        &device,
        &custom_mod,
        info.id,
        &logical,
        AdmitContract::Standard,
        1,
        &options,
        &lowering_ctx,
    )
    .expect("prepare_from_logical_entry for `cpu_scale_add` on CPU");

    let n = 64usize;
    let alpha = 2.5_f32;
    let beta = -1.25_f32;
    let f32_repr = representation("f32").expect("f32 representation");
    let charges = Charges::tally(&device);

    let kernel = Arc::new(prepared);
    let mut draft = NativeGraphDraft::new(&device);
    let dims = [("N", n as u64)];
    let x_port = draft.port_for(&kernel, "x", &dims).expect("x port");
    let out_port = draft.port_for(&kernel, "out", &dims).expect("out port");

    let mut args = EncodedWorkflowArgs::new();
    args.push_result_tensor(x_port.reference());
    args.push_result_tensor(out_port.reference());
    args.push_scalar(EncodedScalar::from_f32(alpha));
    args.push_scalar(EncodedScalar::from_f32(beta));
    draft
        .enqueue(&kernel, args)
        .expect("enqueue 4-layer compiled CPU kernel");
    let plan = Arc::new(draft.seal().expect("seal CPU NativeGraph"));

    let x_host: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 4.0).collect();
    let out_init = vec![-999.0_f32; n];
    let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_bytes: Vec<u8> = out_init.iter().flat_map(|v| v.to_le_bytes()).collect();

    let x_dev = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[n as u64], &x_bytes).expect("upload x"),
    );
    let out_dev = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[n as u64], &out_bytes).expect("upload out"),
    );

    let mut bindings = plan.bindings();
    bindings.set(&charges, x_port, x_dev).expect("bind x");
    bindings
        .set(&charges, out_port, out_dev.clone())
        .expect("bind out");

    let mut slot = plan.new_slot(&charges).expect("slot");
    let outputs = plan.new_outputs(&charges).expect("outputs");
    let run = slot.attach(bindings, outputs).expect("attach");
    let (_outputs, completion) = run.submit().expect("submit CPU NativeGraph");
    completion.wait().expect("wait for CPU completion");

    let got_bytes = out_dev.read_to_host().expect("read back CPU out");
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for i in 0..n {
        let expected = x_host[i] * alpha + beta;
        assert!(
            (got[i] - expected).abs() < 1e-5,
            "CPU compiled kernel mismatch at {i}: got {}, expected {expected}",
            got[i]
        );
    }
}

#[test]
fn ct6_vulkan_target_propagates_has_bf16_truthfully() {
    use seismic_lang::device::{vulkan, DeviceProperties, ProbeResult, Probes};
    use seismic_operand::MmaSpec;
    use seismic_runtime::compile_bridge::{vulkan_target_from_props, VulkanDeviceCaps};

    struct FakeVulkanQueries {
        coop_mat: bool,
    }
    impl vulkan::Queries for FakeVulkanQueries {
        fn amd_compute_units(&self) -> Option<u64> {
            Some(32)
        }
        fn nv_shader_sm_count(&self) -> Option<u64> {
            None
        }
        fn fallback_units(&self) -> Option<u64> {
            Some(32)
        }
        fn required_subgroup_32(&self) -> Option<u64> {
            Some(32)
        }
        fn fixed_subgroup_size(&self) -> Option<u64> {
            Some(32)
        }
        fn max_compute_work_group_invocations(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_compute_shared_memory_size(&self) -> Option<u64> {
            Some(49_152)
        }
        fn max_compute_work_group_count_x(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_compute_work_group_count_y(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_compute_work_group_count_z(&self) -> Option<u64> {
            Some(65_535)
        }
        fn shader_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_rounding_mode_rte_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn cooperative_matrix(&self) -> Option<bool> {
            Some(self.coop_mat)
        }
        fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> {
            Some(self.coop_mat)
        }
        fn shader_rounding_mode_rte_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_buffer_float32_atomic_add(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_shared_int64_atomics(&self) -> Option<bool> {
            Some(false)
        }
        fn shader_denorm_preserve_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_fma_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_subgroup_uniform_control_flow(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_maximal_reconvergence(&self) -> Option<bool> {
            Some(true)
        }
    }

    let mut probed = vulkan::Probed::default();
    probed
        .record("cooperative_matrix_f16", ProbeResult::Answer(1))
        .expect("record cooperative_matrix_f16 probe");

    let coop_props = DeviceProperties::Vulkan(
        vulkan::describe(&FakeVulkanQueries { coop_mat: true }, &probed)
            .expect("describe Vulkan with coop_mat"),
    );

    let f16_tuple = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::F16,
        b: MmaElem::F16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let bf16_tuple = MmaSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MmaElem::BF16,
        b: MmaElem::BF16,
        acc: MmaElem::F32,
        block_scaled: false,
    };
    let s8_tuple = MmaSpec {
        m: 16,
        n: 16,
        k: 32,
        a: MmaElem::S8,
        b: MmaElem::S8,
        acc: MmaElem::S32,
        block_scaled: false,
    };

    // 1. Unknown (`None`) must default conservatively to `has_bf16: false`,
    //    `has_int8_coop_mat: false`, and only the probed F16 16x16x16 MMA.
    let (t_none, c_none) = vulkan_target_from_props(Some(coop_props.clone()), None, 16);
    assert!(matches!(
        c_none.backend,
        BackendTarget::Vulkan {
            has_coop_mat: true,
            has_int8_coop_mat: false,
            has_bf16: false,
            ..
        }
    ));
    assert_eq!(t_none.supported_mmas, vec![f16_tuple]);

    // 2. Scalar `has_bf16: false` with F16-only coopmat must advertise F16 only.
    let caps_no_bf16 = VulkanDeviceCaps {
        supports_dual_wave: false,
        has_bf16: false,
        coop_mat_tuples: vec![f16_tuple],
    };
    let (t_false, c_false) =
        vulkan_target_from_props(Some(coop_props.clone()), Some(&caps_no_bf16), 16);
    assert!(matches!(
        c_false.backend,
        BackendTarget::Vulkan {
            has_coop_mat: true,
            has_int8_coop_mat: false,
            has_bf16: false,
            ..
        }
    ));
    assert_eq!(t_false.supported_mmas, vec![f16_tuple]);
    assert_eq!(t_false.supported_subgroup_sizes, [32, 32]);

    // 3. Scalar `has_bf16: true` + F16-only coopmat MUST propagate `has_bf16: true`
    //    for scalar ops, but MUST NOT synthesize/advertise a BF16 coopmat tuple!
    let caps_bf16_scalar_only = VulkanDeviceCaps {
        supports_dual_wave: true,
        has_bf16: true,
        coop_mat_tuples: vec![f16_tuple],
    };
    let (t_scalar_bf16, c_scalar_bf16) = vulkan_target_from_props(
        Some(coop_props.clone()),
        Some(&caps_bf16_scalar_only),
        16);
    assert!(matches!(
        c_scalar_bf16.backend,
        BackendTarget::Vulkan {
            has_coop_mat: true,
            has_int8_coop_mat: false,
            has_bf16: true,
            ..
        }
    ));
    assert_eq!(t_scalar_bf16.supported_subgroup_sizes, [32, 64]);
    assert_eq!(t_scalar_bf16.supported_mmas, vec![f16_tuple]);
    assert!(
        !t_scalar_bf16
            .supported_mmas
            .iter()
            .any(|m| m.a == MmaElem::BF16 || m.b == MmaElem::BF16),
        "scalar has_bf16 + F16-only coopmat must never advertise BF16 cooperative matrix: {:?}",
        t_scalar_bf16.supported_mmas
    );

    // 4. Scalar `has_bf16: true` + queried F16, BF16, and S8(16x16x32) tuples must
    //    propagate every queried tuple truthfully without fabricating shapes.
    let caps_full = VulkanDeviceCaps {
        supports_dual_wave: false,
        has_bf16: true,
        coop_mat_tuples: vec![f16_tuple, bf16_tuple, s8_tuple],
    };
    let (t_full, c_full) =
        vulkan_target_from_props(Some(coop_props), Some(&caps_full), 16);
    assert!(matches!(
        c_full.backend,
        BackendTarget::Vulkan {
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_bf16: true,
            ..
        }
    ));
    assert_eq!(t_full.supported_mmas, vec![f16_tuple, bf16_tuple, s8_tuple]);
}

/// CT-5: Multi-phase `StepGraph` containing `HostPublish`, `RequestPages`,
/// `AwaitPages`, and `HostWait` between two kernel launches lowers into two
/// contiguous `CompiledProtocolPhase`s with exact launch boundaries and
/// `TimelineNode` mappings.
#[test]
fn ct5_multi_phase_step_graph_protocol_lowers_with_exact_boundaries() {
    use seismic_loop_ir::{
        lift_entry, Block, ControlScopeId, PureExpr, SymExpr, TensorId, ValId, WorkDomainId,
    };
    use seismic_runtime::compile_bridge::lower_step_graph_protocol_plan;
    use seismic_runtime::native::timeline::TimelineNode;
    use seismic_schedule::{
        DispatchGrid, PageProtocolNode, PlanBuilder, PlanOptimality, ProtocolNode, ResourceBudget,
        ScheduledGraph, SlotRingLayout, StepEdgeKind,
    };

    let entry = std_entry("gelu", &bindings_for("gelu"));
    let mut program = lift_entry(&entry, AdmitContract::Standard);
    program.work_domains.clear();

    let empty_block = || Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts: Vec::new(),
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    let make_proto = |slot: u32, generation: u64| ProtocolNode {
        slot_tensor: TensorId(slot),
        stamp_expr: PureExpr::Val(ValId(0)),
        generation,
        slot_layout: SlotRingLayout::default(),
        failure_tensor: None,
        cancel_supported: true,
        slot_reusable_while_issued: false,
        on_success: empty_block(),
        on_failure: empty_block(),
    };

    let (target, _caps) = vulkan_1_3_target(1);
    let mut builder = PlanBuilder::new(&program, target);
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    let k0 = builder
        .push_kernel(
            ScheduledGraph { nodes: Vec::new() },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget,
        )
        .expect("push k0");
    let pub_id = builder.push_host_publish(make_proto(10, 1));
    let req_id = builder.push_request_pages(PageProtocolNode::new(make_proto(11, 2), 2));
    let await_id = builder.push_await_pages(PageProtocolNode::new(make_proto(11, 2), 2));
    let wait_id = builder.push_host_wait(make_proto(10, 1));
    let k1 = builder
        .push_kernel(
            ScheduledGraph { nodes: Vec::new() },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget,
        )
        .expect("push k1");

    builder.push_edge(k0, pub_id, StepEdgeKind::Data);
    builder.push_edge(k0, req_id, StepEdgeKind::Data);
    builder.push_edge(pub_id, wait_id, StepEdgeKind::PublishToWait);
    builder.push_edge(req_id, await_id, StepEdgeKind::RequestToAwait);
    builder.push_edge(await_id, k1, StepEdgeKind::Data);
    builder.push_edge(wait_id, k1, StepEdgeKind::Data);

    let artifact = builder
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("build multi-phase protocol StepGraph");

    let plan = lower_step_graph_protocol_plan("streamed_moe_step", &artifact)
        .expect("multi-phase protocol StepGraph must lower cleanly");
    assert_eq!(plan.launch_count, 2);
    assert!(plan.has_internal_protocol_boundaries());
    assert_eq!(plan.phases.len(), 2);
    assert_eq!(plan.phases[0].launch_range, 0..1);
    assert_eq!(plan.phases[1].launch_range, 1..2);
    assert!(plan.has_host_publish());
    assert!(plan.has_host_wait());
    assert!(plan.has_page_protocol());
    assert!(plan.requires_host_park());
    assert!(!plan.has_in_dispatch_wait);

    let boundary_steps: Vec<_> = plan.steps_at_boundary(1).collect();
    assert_eq!(boundary_steps.len(), 4);
    assert_eq!(boundary_steps[0].step_node, pub_id);
    assert_eq!(boundary_steps[0].timeline_node, TimelineNode::Publish);
    assert!(!boundary_steps[0].host_originated);
    assert_eq!(boundary_steps[1].step_node, req_id);
    assert_eq!(boundary_steps[1].timeline_node, TimelineNode::Signal);
    assert_eq!(boundary_steps[2].step_node, await_id);
    assert_eq!(boundary_steps[2].timeline_node, TimelineNode::Wait);
    assert_eq!(boundary_steps[3].step_node, wait_id);
    assert_eq!(boundary_steps[3].timeline_node, TimelineNode::Park);
}

/// CT-5 end-to-end integration test:
/// 1. A real `.seismic` entry with `&await` host-device protocol
///    (`load_acquire_u64`) compiles through the 4-layer compiler, round-trips
///    through `FourLayerCompileCache`, prepares via `prepare_from_logical_entry`
///    on CPU, wires cleanly through `NativeGraphDraft::enqueue_with_protocol`,
///    and seals into a `NativeGraphPlan`.
/// 2. A `CompiledEntryCacheRecord` carrying all four `StepNode` protocol kinds
///    (`HostPublish`, `HostWait`, `RequestPages`, `AwaitPages`) round-trips
///    through Tier-2 serialization/hydration and lowers cleanly via
///    `CompiledLogicalEntry::protocol_plan()` and
///    `validate_step_graph_for_native_route` without failing closed.
#[test]
fn ct5_protocol_entry_compiles_caches_prepares_and_seals_in_native_graph() {
    use seismic_lang::checked::{SourceFile, SourceSet};
    use seismic_lang::registry::representation;
    use seismic_loop_ir::{Block, ControlScopeId, PureExpr, TensorId, ValId, WorkDomainId};
    use seismic_runtime::api::kernel::{prepare_from_logical_entry, EncodedWorkflowArgs};
    use seismic_runtime::api::tensor::TensorInner;
    use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
    use seismic_runtime::compile_bridge::{
        compile_logical_entry_with_cache, validate_step_graph_for_native_route, CachedStepNode,
        CompiledProtocolKind, CompiledProtocolStep, FourLayerCompileCache,
    };
    use seismic_runtime::devices::Devices;
    use seismic_runtime::memory::Charges;
    use seismic_runtime::native::graph::NativeGraphDraft;
    use seismic_runtime::native::timeline::TimelineNode;
    use seismic_schedule::{
        PageProtocolNode, ProtocolNode, SlotRingLayout, StepEdge, StepEdgeKind, StepNodeId,
    };
    use std::sync::Arc;

    // Verify checker rejects immutable `&await` port with `await_slot` (watchdog writes SLOT_EXPIRED).
    let immut_await_src = "\
fn immut_await_step[N](slot: &await tensor[8] i32, x: &tensor[N] f32, out: &mut tensor[N] f32):
    let ok = await_slot(slot[0], u64(1))
    parallel for i in 0..N:
        if ok:
            out[i] = x[i] + 1.0
        else:
            out[i] = x[i]
";
    assert!(
        check_source(SourceSet::new(vec![SourceFile {
            path: "ct5_immut_await_slot.seismic".to_string(),
            text: immut_await_src.to_string(),
        }]))
        .is_err(),
        "`await_slot` must reject immutable `&await` port (requires `&await mut`)"
    );

    // Verify per-tensor wait coverage: awaiting `slot_a` does NOT cover a distinct
    // `&await` tensor `slot_b` that is acquired via `load_acquire_u64` without its own wait.
    let partial_wait_src = "\
fn partial_wait_step[N](slot_a: &await mut tensor[8] i32, slot_b: &await tensor[8] i32, x: &tensor[N] f32, out: &mut tensor[N] f32):
    let ok_a = await_slot(slot_a[0], u64(1))
    parallel for i in 0..N:
        let ans_b = load_acquire_u64(slot_b[2])
        if ok_a and ans_b == u64(1):
            out[i] = x[i] + 1.0
        else:
            out[i] = x[i]
";
    let partial_mod = check_source(SourceSet::new(vec![SourceFile {
        path: "ct5_partial_wait.seismic".to_string(),
        text: partial_wait_src.to_string(),
    }]))
    .expect("check ct5_partial_wait");
    let partial_info = partial_mod
        .entries()
        .iter()
        .find(|e| e.name == "partial_wait_step")
        .expect("partial_wait_step entry");
    let partial_logical = partial_mod
        .entry(partial_info.id, &ElementBindings::new())
        .expect("instantiate partial_wait_step");
    let (cuda_partial_target, cuda_partial_caps) = cuda_sm120_target(1);
    let partial_res = compile_logical_entry(
        &partial_logical,
        AdmitContract::Standard,
        &cuda_partial_target,
        cuda_partial_caps,
        &ScheduleProgramOptions::default(),
        &LoweringContext::default(),
    );
    assert!(
        matches!(partial_res, Err(CompileBridgeError::AbiMismatch { .. })),
        "awaiting slot_a must NOT cover uncovered awaited slot_b, got: {partial_res:?}"
    );

    let proto_src = "\
fn streamed_protocol_step[N](slot: &await mut tensor[8] i32, x: &tensor[N] f32, out: &mut tensor[N] f32):
    let ok = await_slot(slot[0], u64(1))
    parallel for i in 0..N:
        if ok:
            out[i] = x[i] + 1.0
        else:
            out[i] = x[i]
";
    // Verify fail-closed invariant: an `&await` entry with only bare `load_acquire_u64`
    // (neither `ProtocolNode` nor `await_slot`) MUST be rejected on in-dispatch polling targets.
    let unawaited_src = "\
fn unawaited_protocol_step[N](slot: &await tensor[4] i32, x: &tensor[N] f32, out: &mut tensor[N] f32):
    parallel for i in 0..N:
        let ans = load_acquire_u64(slot[2])
        if ans >= u64(1):
            out[i] = x[i] + 1.0
        else:
            out[i] = x[i]
";
    let unawaited_mod = check_source(SourceSet::new(vec![SourceFile {
        path: "ct5_unawaited_protocol.seismic".to_string(),
        text: unawaited_src.to_string(),
    }]))
    .expect("check ct5_unawaited_protocol");
    let unawaited_info = unawaited_mod
        .entries()
        .iter()
        .find(|e| e.name == "unawaited_protocol_step")
        .expect("unawaited_protocol_step entry");
    let unawaited_logical = unawaited_mod
        .entry(unawaited_info.id, &ElementBindings::new())
        .expect("instantiate unawaited_protocol_step");
    let (cuda_check_target, cuda_check_caps) = cuda_sm120_target(1);
    let fail_closed = compile_logical_entry(
        &unawaited_logical,
        AdmitContract::Standard,
        &cuda_check_target,
        cuda_check_caps,
        &ScheduleProgramOptions::default(),
        &LoweringContext::default(),
    );
    assert!(
        matches!(fail_closed, Err(CompileBridgeError::AbiMismatch { .. })),
        "bare &await entry without await_slot/ProtocolNode must fail closed on CUDA, got: {fail_closed:?}"
    );
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "ct5_streamed_protocol.seismic".to_string(),
        text: proto_src.to_string(),
    }]))
    .expect("check ct5_streamed_protocol");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "streamed_protocol_step")
        .expect("streamed_protocol_step entry");
    let logical = module
        .entry(info.id, &ElementBindings::new())
        .expect("instantiate streamed_protocol_step");

    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    // 1. Compile and cache `&await` + `load_acquire_u64` entry for CUDA SM120
    //    (`supports_in_dispatch_host_poll = true`) and verify warm cache hit +
    //    protocol plan round-trip.
    let (cuda_target, cuda_caps) = cuda_sm120_target(1);
    let cache = FourLayerCompileCache::new(Arc::new(MemoryStore::default()));
    let cold = compile_logical_entry_with_cache(
        &cache,
        &logical,
        AdmitContract::Standard,
        &cuda_target,
        cuda_caps,
        &options,
        &lowering_ctx,
    )
    .expect("compile &await protocol entry for CUDA SM120");
    let cold_plan = cold
        .protocol_plan()
        .expect("CUDA &await protocol entry must lower cleanly");
    assert!(
        cold_plan.has_in_dispatch_wait,
        "CUDA &await entry using await_slot must report has_in_dispatch_wait = true"
    );

    let warm = compile_logical_entry_with_cache(
        &cache,
        &logical,
        AdmitContract::Standard,
        &cuda_target,
        cuda_caps,
        &options,
        &lowering_ctx,
    )
    .expect("cache hit for &await protocol entry");
    assert_eq!(warm.protocol_steps, cold.protocol_steps);
    assert_eq!(
        warm.protocol_plan().expect("warm protocol plan"),
        cold_plan
    );

    // 2. Round-trip a Vulkan cached record containing HostPublish, HostWait,
    //    RequestPages, and AwaitPages through hydrate -> protocol_plan() +
    //    validate_step_graph_for_native_route() (must NOT fail closed on CT-5).
    let (vk_target, vk_caps) = vulkan_1_3_target(1);
    let gelu_entry = std_entry("gelu", &bindings_for("gelu"));
    let mut proto_record = cache
        .compile_logical_entry_record(
            &gelu_entry,
            AdmitContract::Standard,
            &vk_target,
            vk_caps,
            &options,
            &lowering_ctx,
        )
        .expect("record for Vulkan protocol round-trip");
    let empty_block = || Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: Vec::new(),
        stmts: Vec::new(),
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    let make_proto = |slot: u32, generation: u64| ProtocolNode {
        slot_tensor: TensorId(slot),
        stamp_expr: PureExpr::Val(ValId(0)),
        generation,
        slot_layout: SlotRingLayout::default(),
        failure_tensor: None,
        cancel_supported: true,
        slot_reusable_while_issued: false,
        on_success: empty_block(),
        on_failure: empty_block(),
    };
    let host_pub = make_proto(10, 1);
    let host_wait = make_proto(10, 1);
    let req_pages = PageProtocolNode::new(make_proto(11, 2), 2);
    let await_pages = PageProtocolNode::new(make_proto(11, 2), 2);

    let base_idx = proto_record.step_nodes.len();
    let pub_id = StepNodeId(base_idx);
    let wait_id = StepNodeId(base_idx + 1);
    let req_id = StepNodeId(base_idx + 2);
    let await_id = StepNodeId(base_idx + 3);
    proto_record
        .step_nodes
        .push(CachedStepNode::HostPublish(host_pub.clone()));
    proto_record
        .step_nodes
        .push(CachedStepNode::HostWait(host_wait.clone()));
    proto_record
        .step_nodes
        .push(CachedStepNode::RequestPages(req_pages.clone()));
    proto_record
        .step_nodes
        .push(CachedStepNode::AwaitPages(await_pages.clone()));
    proto_record.step_edges.push(StepEdge {
        from: StepNodeId(0),
        to: pub_id,
        kind: StepEdgeKind::Data,
    });
    proto_record.step_edges.push(StepEdge {
        from: pub_id,
        to: wait_id,
        kind: StepEdgeKind::PublishToWait,
    });
    proto_record.step_edges.push(StepEdge {
        from: StepNodeId(0),
        to: req_id,
        kind: StepEdgeKind::Data,
    });
    proto_record.step_edges.push(StepEdge {
        from: req_id,
        to: await_id,
        kind: StepEdgeKind::RequestToAwait,
    });
    proto_record.protocol_steps = vec![
        CompiledProtocolStep {
            step_node: pub_id,
            kind: CompiledProtocolKind::HostPublish(host_pub),
        },
        CompiledProtocolStep {
            step_node: wait_id,
            kind: CompiledProtocolKind::HostWait(host_wait),
        },
        CompiledProtocolStep {
            step_node: req_id,
            kind: CompiledProtocolKind::RequestPages(req_pages),
        },
        CompiledProtocolStep {
            step_node: await_id,
            kind: CompiledProtocolKind::AwaitPages(await_pages),
        },
    ];

    let hydrated = proto_record
        .hydrate(&vk_target)
        .expect("hydrate cached StepGraph with all 4 protocol node kinds");
    validate_step_graph_for_native_route(&hydrated.entry_name, &hydrated.artifact)
        .expect("CT-5: hydrated protocol StepGraph must pass native route validation");
    let hydrated_plan = hydrated
        .protocol_plan()
        .expect("CT-5: hydrated protocol StepGraph must lower into CompiledStepProtocolPlan");
    assert_eq!(hydrated_plan.steps.len(), 4);
    assert_eq!(hydrated_plan.steps[0].timeline_node, TimelineNode::Publish);
    assert_eq!(hydrated_plan.steps[1].timeline_node, TimelineNode::Park);
    assert_eq!(hydrated_plan.steps[2].timeline_node, TimelineNode::Signal);
    assert_eq!(hydrated_plan.steps[3].timeline_node, TimelineNode::Wait);

    // 3. Prepare end-to-end on a live CPU device (`prepare_from_logical_entry`)
    //    and wire through `NativeGraphDraft::enqueue_with_protocol` + `seal()`.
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
        .expect("open local CPU device");

    let (prepared, _artifact) = prepare_from_logical_entry(
        &device,
        &module,
        info.id,
        &logical,
        AdmitContract::Standard,
        1,
        &options,
        &lowering_ctx,
    )
    .expect("CT-5: prepare_from_logical_entry must succeed for &await protocol entry on CPU");

    let kernel = Arc::new(prepared);
    let mut draft = NativeGraphDraft::new(&device);
    let dims = [("N", 16u64)];
    let slot_port = draft.port_for(&kernel, "slot", &dims).expect("slot port");
    let x_port = draft.port_for(&kernel, "x", &dims).expect("x port");
    let out_port = draft.port_for(&kernel, "out", &dims).expect("out port");

    let mut args = EncodedWorkflowArgs::new();
    args.push_result_tensor(slot_port.reference());
    args.push_result_tensor(x_port.reference());
    args.push_result_tensor(out_port.reference());

    let enqueued = draft
        .enqueue_with_protocol(&kernel, args)
        .expect("enqueue_with_protocol must wire &await park port cleanly");
    let park_port = enqueued
        .in_dispatch_park
        .expect("expected park port for &await entry on CPU");

    let sealed = Arc::new(
        draft
            .seal()
            .expect("seal NativeGraphDraft containing &await 4-layer entry"),
    );
    let node_plan = sealed
        .node_protocol_plan(0)
        .expect("sealed node 0 protocol plan");
    assert_eq!(node_plan, kernel.protocol_plan());

    // 4. Execute the sealed NativeGraphPlan end-to-end on CPU with the park
    //    answered and verify exact numerical output (`out[i] == x[i] + 1.0`).
    let charges = Charges::tally(&device);
    let i32_repr = representation("i32").expect("i32 representation");
    let f32_repr = representation("f32").expect("f32 representation");
    let slot_words: [i32; 8] = [1, 0, 1, 0, 0, 0, 0, 0];
    let slot_bytes: Vec<u8> = slot_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let x_host: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
    let x_bytes: Vec<u8> = x_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_bytes: Vec<u8> = vec![-1.0_f32; 16]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let slot_dev = Arc::new(
        TensorInner::from_host(&charges, i32_repr, &[8], &slot_bytes).expect("upload slot"),
    );
    let x_dev = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[16], &x_bytes).expect("upload x"),
    );
    let out_dev = Arc::new(
        TensorInner::from_host(&charges, f32_repr, &[16], &out_bytes).expect("upload out"),
    );

    let mut bindings = sealed.bindings();
    bindings.set(&charges, slot_port, slot_dev).expect("bind slot");
    bindings.set(&charges, x_port, x_dev).expect("bind x");
    bindings
        .set(&charges, out_port, out_dev.clone())
        .expect("bind out");
    bindings.set_answered(park_port).expect("answer park");

    let mut slot = sealed.new_slot(&charges).expect("slot");
    let outputs = sealed.new_outputs(&charges).expect("outputs");
    let run = slot.attach(bindings, outputs).expect("attach");
    let (_out, completion) = run.submit().expect("submit CPU protocol graph");
    completion.wait().expect("wait CPU protocol graph");

    let got_bytes = out_dev.read_to_host().expect("readback out");
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    for (i, (&actual, &x)) in got.iter().zip(x_host.iter()).enumerate() {
        assert_eq!(actual, x + 1.0, "mismatch at index {i}");
    }
}

#[test]
fn cache_key_distinguishes_static_dimension_specializations_and_avoids_collision() {
    use std::collections::BTreeMap;
    use seismic_runtime::compile_cache::{FourLayerCacheKey, FourLayerCompileCache};

    let entry = std_entry("linear", &bindings_for("linear"));
    let (target, caps) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    let empty = BTreeMap::new();
    let mut statics_a = BTreeMap::new();
    statics_a.insert("K".to_owned(), 4096);
    statics_a.insert("N".to_owned(), 4096);

    let mut statics_b = BTreeMap::new();
    statics_b.insert("K".to_owned(), 4096);
    statics_b.insert("N".to_owned(), 11008);

    let mut statics_a_plus_unrelated = statics_a.clone();
    statics_a_plus_unrelated.insert("UNDECLARED_DIM_XYZ".to_owned(), 777);

    let key_empty = FourLayerCacheKey::try_from_inputs_with_statics(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
        &empty,
    )
    .expect("cache key for empty statics");
    let key_a = FourLayerCacheKey::try_from_inputs_with_statics(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
        &statics_a,
    )
    .expect("cache key for statics_a");
    let key_b = FourLayerCacheKey::try_from_inputs_with_statics(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
        &statics_b,
    )
    .expect("cache key for statics_b");
    let key_a_unrelated = FourLayerCacheKey::try_from_inputs_with_statics(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &options,
        &lowering_ctx,
        &statics_a_plus_unrelated,
    )
    .expect("cache key for statics_a + unrelated");

    assert_ne!(key_empty, key_a);
    assert_ne!(key_empty.statics_digest, key_a.statics_digest);
    assert_ne!(key_empty.artifact_key(), key_a.artifact_key());

    assert_ne!(key_a, key_b);
    assert_ne!(key_a.statics_digest, key_b.statics_digest);
    assert_ne!(key_a.artifact_key(), key_b.artifact_key());

    // Undeclared dimension names must not cause spurious cache misses.
    assert_eq!(key_a, key_a_unrelated);
    assert_eq!(key_a.artifact_key(), key_a_unrelated.artifact_key());

    // Verify FourLayerCompileCache compiles both specializations distinctly (zero collision).
    let cache = FourLayerCompileCache::in_memory();
    let _c_a = cache
        .compile_logical_entry_with_statics(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
            &statics_a,
        )
        .expect("compile linear with statics_a");
    let _c_b = cache
        .compile_logical_entry_with_statics(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
            &statics_b,
        )
        .expect("compile linear with statics_b");
    let stats = cache.stats();
    assert_eq!(
        stats.compiles, 2,
        "distinct static specializations must compile separately without colliding"
    );
    assert_eq!(stats.in_memory_hits, 0);

    // Re-querying statics_a must hit Tier 1 without recompiling.
    let _c_a2 = cache
        .compile_logical_entry_with_statics(
            &entry,
            AdmitContract::Standard,
            &target,
            caps,
            &options,
            &lowering_ctx,
            &statics_a,
        )
        .expect("cache hit for statics_a");
    assert_eq!(cache.stats().compiles, 2);
    assert_eq!(cache.stats().in_memory_hits, 1);
}

#[test]
fn lift_and_compile_with_statics_folds_composite_axes_while_keeping_dynamic_m() {
    use std::collections::BTreeMap;
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};
    use seismic_lang::entry::ElementBindings;
    use seismic_loop_ir::lift::try_lift_entry_with_statics;
    use seismic_loop_ir::{RegionParam, SymExpr};
    use seismic_runtime::compile_bridge::compile_logical_entry_uncached_with_statics;

    let src = r#"
fn static_axes_kernel[M, KV, G, P, S](
    x: &tensor[M, KV * G, 2 * P + S] f32,
    k_ref: &tensor[KV] f32,
    p_ref: &tensor[P] f32,
    s_ref: &tensor[S] f32,
    out: &mut tensor[M, KV * G, 2 * P + S] f32,
):
    for m in 0..M:
        for h in 0..KV * G:
            for d in 0..2 * P + S:
                out[m, h, d] = x[m, h, d] + k_ref[h % KV] + p_ref[d % P] + s_ref[d % S]
"#;
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "static_axes_kernel.seismic".to_owned(),
        text: src.to_owned(),
    }]))
    .expect("check static_axes_kernel");
    let entry_id = module
        .entry_named("static_axes_kernel")
        .expect("entry static_axes_kernel");
    let entry = module
        .entry(entry_id, &ElementBindings::new())
        .expect("logical_entry static_axes_kernel");

    let mut statics = BTreeMap::new();
    statics.insert("KV".to_owned(), 4);
    statics.insert("G".to_owned(), 4);
    statics.insert("P".to_owned(), 32);
    statics.insert("S".to_owned(), 192);

    let lifted = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &statics)
        .expect("lift static_axes_kernel with statics");
    let RegionParam::Tensor(x_tid) = lifted.params[0] else {
        panic!("param 0 must be tensor x");
    };
    assert_eq!(
        lifted.tensors[x_tid.0 as usize].view.extents,
        vec![
            SymExpr::Extent {
                tensor: x_tid,
                axis: 0,
            },
            SymExpr::Const(16),
            SymExpr::Const(256),
        ]
    );

    // Full 4-layer compile with statics must succeed and preserve ABI layout.
    let (target, caps) = cuda_sm120_target(1);
    let compiled = compile_logical_entry_uncached_with_statics(
        &entry,
        AdmitContract::Standard,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
        &LoweringContext::default(),
        &statics,
    )
    .expect("compile static_axes_kernel with statics");
    assert!(!compiled.launch_dispatches.is_empty());
}

#[test]
fn rms_norm_static_w_matches_dynamic_parity() {
    use seismic_lang::checked::NativeSpecialization;
    use seismic_runtime::api::kernel::{
        prepare_from_logical_entry, prepare_from_logical_entry_specialized, EncodedScalar,
        EncodedWorkflowArgs,
    };
    use seismic_runtime::api::tensor::TensorInner;
    use seismic_runtime::memory::Charges;
    use seismic_runtime::native::graph::NativeGraphDraft;
    use std::sync::Arc;

    let _guard = gpu_test_guard();
    let Some((_backend, device)) = open_gpu_test_device() else {
        return;
    };

    let module = check_source(seismic_std::sources()).expect("check embedded seismic-std");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "rms_norm")
        .expect("entry `rms_norm` in embedded seismic-std");
    let logical = module
        .entry(info.id, &bindings_for("rms_norm"))
        .expect("instantiate `rms_norm`");

    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    let (prep_no, _) = prepare_from_logical_entry(
        &device,
        &module,
        info.id,
        &logical,
        AdmitContract::Standard,
        1,
        &options,
        &lowering_ctx,
    )
    .expect("prep no");
    let kernel_no = Arc::new(prep_no);

    for &w in &[256usize, 4096usize] {
        let (prep_st, _) = prepare_from_logical_entry_specialized(
            &device,
            &module,
            info.id,
            &logical,
            &NativeSpecialization::new().with_static("W", w as u64),
            AdmitContract::Standard,
            1,
            &options,
            &lowering_ctx,
        )
        .expect("prep st");
        let kernel_st = Arc::new(prep_st);

        let run = |kernel: &Arc<seismic_runtime::api::kernel::NativePreparedAny>| -> Vec<f32> {
            let charges = Charges::tally(&device);
            let f32_repr = dense(DType::F32);
            let r = 1usize;
            let mut draft = NativeGraphDraft::new(&device);
            let dims = [("R", r as u64), ("W", w as u64)];
            let x_port = draft.port_for(kernel, "x", &dims).unwrap();
            let weight_port = draft.port_for(kernel, "weight", &dims).unwrap();
            let y_port = draft.port_for(kernel, "y", &dims).unwrap();
            let mut args = EncodedWorkflowArgs::new();
            args.push_result_tensor(x_port.reference());
            args.push_result_tensor(weight_port.reference());
            args.push_result_tensor(y_port.reference());
            args.push_scalar(EncodedScalar::from_f32(1e-5));
            draft.enqueue(kernel, args).unwrap();
            let plan = Arc::new(draft.seal().unwrap());
            let x_host: Vec<f32> = (0..w).map(|i| ((i as f32) * 0.13).sin()).collect();
            let w_host: Vec<f32> = (0..w).map(|i| 0.5 + (i as f32) / (w as f32)).collect();
            let y_init = vec![-999.0f32; w];
            let x_dev = Arc::new(
                TensorInner::from_host(&charges, f32_repr, &[1, w as u64], &f32_slice_to_bytes(&x_host))
                    .unwrap(),
            );
            let w_dev = Arc::new(
                TensorInner::from_host(&charges, f32_repr, &[w as u64], &f32_slice_to_bytes(&w_host))
                    .unwrap(),
            );
            let y_dev = Arc::new(
                TensorInner::from_host(&charges, f32_repr, &[1, w as u64], &f32_slice_to_bytes(&y_init))
                    .unwrap(),
            );
            let mut bindings = plan.bindings();
            bindings.set(&charges, x_port, x_dev).unwrap();
            bindings.set(&charges, weight_port, w_dev).unwrap();
            bindings.set(&charges, y_port, y_dev.clone()).unwrap();
            let mut slot = plan.new_slot(&charges).unwrap();
            let outputs = plan.new_outputs(&charges).unwrap();
            let run = slot.attach(bindings, outputs).unwrap();
            let (_outputs, completion) = run.submit().unwrap();
            completion.wait().unwrap();
            bytes_to_f32_vec(&y_dev.read_to_host().unwrap())
        };

        let y_no = run(&kernel_no);
        let y_st = run(&kernel_st);
        let mut max_d = 0.0f32;
        let mut max_i = 0usize;
        for (i, (&a, &b)) in y_no.iter().zip(y_st.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_d {
                max_d = d;
                max_i = i;
            }
        }
        assert!(
            max_d < 1e-4,
            "rms_norm static W={w} diverged from dynamic: max_abs_diff={max_d} at {max_i} (no={} st={})",
            y_no[max_i],
            y_st[max_i]
        );
    }
}

#[test]
fn phase_a_precision_contract_candidates_and_prepare_selected() {
    use seismic_lang::checked::{NativeSpecialization, SourceFile, SourceSet};
    use seismic_lang::precision::{
        CandidateToken, EmpiricalErrorObservation, MeasuredErrorSummary, ObservableTarget,
        PrecisionContract,
    };
    use seismic_runtime::api::kernel::{candidates, prepare_selected, prepare_with_precision};
    use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
    use seismic_runtime::compile_bridge::{
        candidates_for_logical_entry, compile_logical_entry_with_precision, digest_compiled_entry,
        form_selected_candidate, CompileBridgeError,
    };
    use seismic_runtime::devices::Devices;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let module = check_source(seismic_std::sources()).expect("check embedded seismic-std");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "gelu")
        .expect("entry `gelu` in embedded seismic-std");
    let logical = module
        .entry(info.id, &bindings_for("gelu"))
        .expect("instantiate `gelu`");
    let other_info = module
        .entries()
        .iter()
        .find(|e| e.name == "rms_norm")
        .expect("entry `rms_norm` in embedded seismic-std");
    let other_logical = module
        .entry(other_info.id, &bindings_for("rms_norm"))
        .expect("instantiate `rms_norm`");

    let devices = Devices::discover(&[]).expect("discover devices");
    let topology = devices.topology();
    let cpu_exec = topology
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Cpu)
        .expect("local CPU executor");
    let (target, caps) = target_from_topology(cpu_exec, 16);
    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();

    // 1. Direct compilation under Exact vs FidelityMargin::default()
    let compiled_exact = compile_logical_entry_with_precision(
        &logical,
        &PrecisionContract::Exact,
        &target,
        caps,
        &options,
        &lowering_ctx,
        &BTreeMap::new(),
    )
    .expect("compile_logical_entry_with_precision(Exact)");
    assert_eq!(compiled_exact.artifact.admit(), AdmitContract::Exact);

    let compiled_fm = compile_logical_entry_with_precision(
        &logical,
        &PrecisionContract::default_fidelity_margin(),
        &target,
        caps,
        &options,
        &lowering_ctx,
        &BTreeMap::new(),
    )
    .expect("compile_logical_entry_with_precision(FidelityMargin::default)");
    assert_eq!(compiled_fm.artifact.admit(), AdmitContract::Standard);

    // 2. Opaque CandidateMenu under Exact & FidelityMargin:
    //    No fabricated Bounded(0.001 / 0.008) bounds — any distinct lossy
    //    candidate starts as Unmeasured and does NOT satisfy any contract.
    let exact_set = candidates_for_logical_entry(
        &logical,
        &PrecisionContract::Exact,
        &target,
        caps,
        &options,
        &lowering_ctx,
        &BTreeMap::new(),
    )
    .expect("candidates_for_logical_entry(Exact)");
    assert!(!exact_set.candidates().is_empty());
    let fastest_exact = exact_set
        .fastest_admitted()
        .expect("Exact menu must contain an admitted Exact candidate");
    assert!(
        fastest_exact
            .errors
            .values()
            .all(|e| matches!(e, MeasuredErrorSummary::Exact)),
        "admitted Exact candidate must carry MeasuredErrorSummary::Exact"
    );
    for cand in exact_set.candidates() {
        for err in cand.errors.values() {
            assert!(
                !matches!(err, MeasuredErrorSummary::Bounded { .. }),
                "candidates must never carry fabricated static Bounded RMS estimates"
            );
        }
        if cand
            .errors
            .values()
            .any(|e| matches!(e, MeasuredErrorSummary::Unmeasured))
        {
            assert!(
                !cand.satisfies_contract,
                "Unmeasured candidate must not satisfy contract"
            );
        }
    }

    // 3. prepare_with_precision routes through candidate admission: without
    //    empirical measurements on a lossy candidate, it MUST admit Exact
    //    (never silently admitting an unmeasured lossy candidate!).
    let store = Arc::new(ProgramStore::new(Arc::new(MemoryStore::default())));
    let device = devices
        .open_backend_with(
            BackendName::Cpu,
            DeviceOptions {
                artifacts: Some(store),
                graph_cost: None,
            },
        )
        .expect("open local CPU device");
    let spec = NativeSpecialization::default();
    let fm = PrecisionContract::default_fidelity_margin();
    let (_prep_fm, art_fm) = prepare_with_precision(
        &device,
        &module,
        info.id,
        &logical,
        &spec,
        &fm,
        16,
        &options,
        &lowering_ctx,
    )
    .expect("prepare_with_precision(FidelityMargin::default)");
    assert_eq!(
        art_fm.admit(),
        AdmitContract::Exact,
        "prepare_with_precision must fall back to Exact when no lossy candidate has established evidence"
    );

    let mut cand_set = candidates(
        &device,
        &module,
        info.id,
        &logical,
        &spec,
        &fm,
        16,
        &options,
        &lowering_ctx,
    )
    .expect("device candidates()");
    let chosen = cand_set
        .fastest_admitted()
        .expect("FidelityMargin menu must have an admitted Exact candidate")
        .clone();
    assert!(
        chosen
            .errors
            .values()
            .all(|e| matches!(e, MeasuredErrorSummary::Exact)),
        "fastest_admitted without measurements must be Exact"
    );
    let (_prep_sel, art_sel) = prepare_selected(
        &device,
        &module,
        info.id,
        &logical,
        &spec,
        &cand_set,
        chosen.token,
        16,
    )
    .expect("prepare_selected(chosen.token) must succeed");
    assert_eq!(art_sel.admit(), AdmitContract::Exact);

    // 4. Finding #2: Domain binding & contract enforcement on prepare_selected / form_selected_candidate.
    // 4a. Unknown token fails closed.
    let bogus = CandidateToken::new(999_999, [0xAA; 32]);
    assert!(matches!(
        form_selected_candidate(&device, &logical, &cand_set, bogus, 16, spec.statics()),
        Err(CompileBridgeError::UnknownCandidateToken { .. })
    ));
    assert!(
        prepare_selected(
            &device, &module, info.id, &logical, &spec, &cand_set, bogus, 16
        )
        .is_err(),
        "unknown CandidateToken must fail closed"
    );

    // 4b. Mismatched entry fails closed.
    assert!(matches!(
        form_selected_candidate(
            &device,
            &other_logical,
            &cand_set,
            chosen.token,
            16,
            spec.statics()
        ),
        Err(CompileBridgeError::CandidateDomainMismatch { .. })
    ));
    assert!(
        prepare_selected(
            &device,
            &module,
            other_info.id,
            &other_logical,
            &spec,
            &cand_set,
            chosen.token,
            16
        )
        .is_err(),
        "mismatched entry must fail closed"
    );

    // 4c. Mismatched batch_m fails closed.
    assert!(matches!(
        form_selected_candidate(&device, &logical, &cand_set, chosen.token, 32, spec.statics()),
        Err(CompileBridgeError::CandidateDomainMismatch { .. })
    ));

    // 4d. Mismatched statics fails closed.
    let mut wrong_statics = BTreeMap::new();
    wrong_statics.insert("N".to_string(), 128);
    assert!(matches!(
        form_selected_candidate(&device, &logical, &cand_set, chosen.token, 16, &wrong_statics),
        Err(CompileBridgeError::CandidateDomainMismatch { .. })
    ));

    // 4e. Mismatched target/device fails closed (candidate compiled for CUDA target rejected on CPU device).
    let (cuda_target, cuda_caps) = cuda_sm120_target(16);
    let cuda_cand_set = candidates_for_logical_entry(
        &logical,
        &fm,
        &cuda_target,
        cuda_caps,
        &options,
        &lowering_ctx,
        spec.statics(),
    )
    .expect("candidates_for_logical_entry(CUDA)");
    let cuda_chosen = cuda_cand_set
        .fastest_admitted()
        .expect("CUDA menu must admit Exact candidate")
        .token;
    assert!(matches!(
        form_selected_candidate(&device, &logical, &cuda_cand_set, cuda_chosen, 16, spec.statics()),
        Err(CompileBridgeError::CandidateDomainMismatch { .. })
    ));

    // 4f. Finding #2: Record-port ABI digest mismatch fails closed in prepare_selected.
    let mut mismatched_abi_ctx = lowering_ctx.clone();
    mismatched_abi_ctx
        .abi
        .record_param_names
        .insert("x".to_string());
    let mismatched_abi_set = candidates(
        &device,
        &module,
        info.id,
        &logical,
        &spec,
        &fm,
        16,
        &options,
        &mismatched_abi_ctx,
    )
    .expect("candidates() with extra record_param_names");
    assert_ne!(
        mismatched_abi_set.domain().abi_digest,
        cand_set.domain().abi_digest,
        "CandidateSetDomain.abi_digest must distinguish record-port ABI declarations"
    );
    let mismatched_tok = mismatched_abi_set
        .fastest_admitted()
        .expect("mismatched_abi_set must have Exact candidate")
        .token;
    assert!(
        prepare_selected(
            &device,
            &module,
            info.id,
            &logical,
            &spec,
            &mismatched_abi_set,
            mismatched_tok,
            16,
        )
        .is_err(),
        "prepare_selected must fail closed when candidate set ABI differs from (module, entry) declared record ports"
    );

    // 4g. Candidate failing contract (`!satisfies_contract`) fails closed with CandidateContractUnsatisfied,
    //     and Finding #1: EmpiricalErrorObservation can ONLY mint MeasuredErrorSummary::Measured (never Exact).
    let unmeasured_tok = cand_set
        .candidates()
        .iter()
        .find(|c| !c.satisfies_contract)
        .map(|c| c.token);
    if let Some(tok) = unmeasured_tok {
        assert!(matches!(
            form_selected_candidate(&device, &logical, &cand_set, tok, 16, spec.statics()),
            Err(CompileBridgeError::CandidateContractUnsatisfied { .. })
        ));
        // Attaching EmpiricalErrorObservation within contract across every observable target
        // admits the candidate under FidelityMargin, while ONLY minting Measured (never Exact).
        let targets: Vec<ObservableTarget> = cand_set
            .resolve(&tok)
            .unwrap()
            .summary
            .errors
            .keys()
            .cloned()
            .collect();
        let measured: BTreeMap<ObservableTarget, EmpiricalErrorObservation> = targets
            .into_iter()
            .map(|t| {
                (
                    t,
                    EmpiricalErrorObservation {
                        relative_rms: 1e-4,
                        max_abs: 1e-4,
                        sample_count: 64,
                        exact_invariants_hold: true,
                    },
                )
            })
            .collect();
        let satisfied = cand_set
            .record_measured_errors(tok, measured, Some(250.0))
            .expect("record_measured_errors");
        assert!(satisfied, "measured error within margin must satisfy contract");
        assert!(
            cand_set
                .resolve(&tok)
                .unwrap()
                .summary
                .errors
                .values()
                .all(|e| matches!(e, MeasuredErrorSummary::Measured { .. })),
            "record_measured_errors must ONLY mint MeasuredErrorSummary::Measured, never Exact"
        );
        form_selected_candidate(&device, &logical, &cand_set, tok, 16, spec.statics())
            .expect("admitted measured candidate must form directly from retained artifact");
    } else {
        // If all candidates deduplicated into Exact on CPU, verify explicitly that
        // recording an invalid (sample_count=0) or out-of-margin empirical observation
        // flips satisfies_contract to false and causes CandidateContractUnsatisfied,
        // and that even 0.0 RMS empirical observation produces Measured (never Exact).
        let targets: Vec<ObservableTarget> = cand_set
            .resolve(&chosen.token)
            .unwrap()
            .summary
            .errors
            .keys()
            .cloned()
            .collect();
        let zero_empirical: BTreeMap<ObservableTarget, EmpiricalErrorObservation> = targets
            .iter()
            .cloned()
            .map(|t| {
                (
                    t,
                    EmpiricalErrorObservation {
                        relative_rms: 0.0,
                        max_abs: 0.0,
                        sample_count: 64,
                        exact_invariants_hold: true,
                    },
                )
            })
            .collect();
        let _ = cand_set
            .record_measured_errors(chosen.token, zero_empirical, None)
            .expect("record_measured_errors(0.0 empirical)");
        assert!(
            cand_set
                .resolve(&chosen.token)
                .unwrap()
                .summary
                .errors
                .values()
                .all(|e| matches!(e, MeasuredErrorSummary::Measured { .. })),
            "record_measured_errors must NEVER mint MeasuredErrorSummary::Exact"
        );

        let failing_obs: BTreeMap<ObservableTarget, EmpiricalErrorObservation> = targets
            .into_iter()
            .map(|t| {
                (
                    t,
                    EmpiricalErrorObservation {
                        relative_rms: 0.5,
                        max_abs: 0.5,
                        sample_count: 64,
                        exact_invariants_hold: true,
                    },
                )
            })
            .collect();
        let satisfied = cand_set
            .record_measured_errors(chosen.token, failing_obs, None)
            .expect("record_measured_errors(out-of-margin)");
        assert!(!satisfied);
        assert!(matches!(
            form_selected_candidate(&device, &logical, &cand_set, chosen.token, 16, spec.statics()),
            Err(CompileBridgeError::CandidateContractUnsatisfied { .. })
        ));
    }

    // 5. Finding #4: Non-empty global workspace arena reports non-zero
    //    CandidateSummary::workspace_bytes even when dynamic_smem_bytes == 0,
    //    and unbound host-only / metadata declarations are never swept into GPU workspace.
    let ws_src = "\
fn two_stage_with_host_meta(
    x: &tensor[1, 32768] f32,
    meta: &host tensor[4] i32,
    out: &mut tensor[1, 32768] f32,
):
    let mut mid = tensor[1, 32768] f32
    parallel for i in 0..1:
        parallel for j in 0..32768:
            mid[i, j] = x[i, j] + f32(1.0)
    parallel for i in 0..1:
        parallel for j in 0..32768:
            out[i, j] = mid[i, j] + mid[i, 32767 - j]
";
    let ws_module = check_source(SourceSet::new(vec![SourceFile {
        path: "two_stage_with_host_meta.seismic".into(),
        text: ws_src.into(),
    }]))
    .expect("check two_stage_with_host_meta");
    let ws_info = ws_module
        .entries()
        .iter()
        .find(|e| e.name == "two_stage_with_host_meta")
        .expect("two_stage_with_host_meta entry");
    let ws_logical = ws_module
        .entry(ws_info.id, &ElementBindings::new())
        .expect("instantiate two_stage_with_host_meta");
    let mut ws_statics = BTreeMap::new();
    ws_statics.insert("N".to_string(), 16384);
    let ws_set = candidates_for_logical_entry(
        &ws_logical,
        &PrecisionContract::Exact,
        &target,
        caps,
        &options,
        &lowering_ctx,
        &ws_statics,
    )
    .expect("candidates_for_logical_entry(two_stage_with_host_meta)");
    let ws_cand = ws_set
        .fastest_admitted()
        .expect("two_stage_with_host_meta must admit Exact candidate");
    let ws_resolved = ws_set.resolve(&ws_cand.token).expect("resolve ws candidate");
    assert_eq!(
        ws_cand.dynamic_smem_bytes, 0,
        "CPU target has zero dynamic SMEM"
    );
    assert!(
        !ws_resolved.compiled.scratch_buffers().is_empty(),
        "two-stage entry must allocate a global scratch workspace"
    );
    assert!(
        matches!(ws_cand.workspace_bytes, Some(bytes) if bytes > 0),
        "non-empty global workspace arena must report Some(> 0) CandidateSummary::workspace_bytes even when dynamic_smem_bytes == 0 (got {:?})",
        ws_cand.workspace_bytes
    );

    // 5b. Finding #3 witness: M=1 and scratch is 4 * T with unbound T ->
    //     workspace_bytes MUST report None (never silently substituting batch_m=1 to report 4 B).
    let sym_ws_src = "\
fn two_stage_symbolic_t[T](
    x: &tensor[1, T] f32,
    out: &mut tensor[1, T] f32,
):
    let mut mid = tensor[1, T] f32
    parallel for i in 0..1:
        parallel for j in 0..T:
            mid[i, j] = x[i, j] + f32(1.0)
    parallel for i in 0..1:
        parallel for j in 0..T:
            out[i, j] = mid[i, j] + mid[i, T - 1 - j]
";
    let sym_ws_module = check_source(SourceSet::new(vec![SourceFile {
        path: "two_stage_symbolic_t.seismic".into(),
        text: sym_ws_src.into(),
    }]))
    .expect("check two_stage_symbolic_t");
    let sym_ws_info = sym_ws_module
        .entries()
        .iter()
        .find(|e| e.name == "two_stage_symbolic_t")
        .expect("two_stage_symbolic_t entry");
    let sym_ws_logical = sym_ws_module
        .entry(sym_ws_info.id, &ElementBindings::new())
        .expect("instantiate two_stage_symbolic_t");
    let (target_m1, caps_m1) = target_from_topology(cpu_exec, 1);
    let sym_ws_set_unbound = candidates_for_logical_entry(
        &sym_ws_logical,
        &PrecisionContract::Exact,
        &target_m1,
        caps_m1,
        &options,
        &lowering_ctx,
        &BTreeMap::new(),
    )
    .expect("candidates_for_logical_entry(two_stage_symbolic_t, unbound T)");
    let sym_ws_cand_unbound = sym_ws_set_unbound
        .fastest_admitted()
        .expect("two_stage_symbolic_t must admit Exact candidate");
    let sym_ws_resolved = sym_ws_set_unbound
        .resolve(&sym_ws_cand_unbound.token)
        .expect("resolve symbolic ws candidate");
    assert!(
        !sym_ws_resolved.compiled.scratch_buffers().is_empty(),
        "two_stage_symbolic_t must allocate a symbolic scratch workspace"
    );
    assert_eq!(
        sym_ws_cand_unbound.workspace_bytes, None,
        "M=1 with unbound symbolic dim T in 4 * T scratch MUST report None (symbolic/unbounded), never Some(4)"
    );
    let mut bound_t = BTreeMap::new();
    bound_t.insert("T".to_string(), 1024);
    assert!(
        matches!(
            sym_ws_resolved.compiled.global_workspace_bytes(&bound_t),
            Some(bytes) if bytes >= 4096
        ),
        "binding T=1024 must evaluate 4 * T workspace to >= 4096 bytes, got {:?}",
        sym_ws_resolved.compiled.global_workspace_bytes(&bound_t)
    );

    // Unbound host-only metadata entry with zero GPU intermediates must allocate ZERO scratch buffers.
    let meta_only_src = "\
fn passthrough_with_host_meta[N](
    x: &tensor[N] f32,
    meta: &host tensor[4] i32,
    out: &mut tensor[N] f32,
):
    parallel for i in 0..N:
        out[i] = x[i] + f32(1.0)
";
    let meta_module = check_source(SourceSet::new(vec![SourceFile {
        path: "passthrough_with_host_meta.seismic".into(),
        text: meta_only_src.into(),
    }]))
    .expect("check passthrough_with_host_meta");
    let meta_info = meta_module
        .entries()
        .iter()
        .find(|e| e.name == "passthrough_with_host_meta")
        .expect("passthrough_with_host_meta entry");
    let meta_logical = meta_module
        .entry(meta_info.id, &ElementBindings::new())
        .expect("instantiate passthrough_with_host_meta");
    let meta_set = candidates_for_logical_entry(
        &meta_logical,
        &PrecisionContract::Exact,
        &target,
        caps,
        &options,
        &lowering_ctx,
        &ws_statics,
    )
    .expect("candidates_for_logical_entry(passthrough_with_host_meta)");
    let meta_cand = meta_set
        .fastest_admitted()
        .expect("passthrough_with_host_meta must admit Exact candidate");
    let meta_resolved = meta_set
        .resolve(&meta_cand.token)
        .expect("resolve meta candidate");
    assert!(
        meta_resolved.compiled.scratch_buffers().is_empty(),
        "host-only metadata parameter must never be swept into GPU scratch_buffers: {:?}",
        meta_resolved.compiled.scratch_buffers()
    );
    assert_eq!(meta_cand.workspace_bytes, Some(0));

    // 6. Finding #4 witness: two entries with byte-for-byte identical launch code
    //    but different HostWait protocol placement produce distinct formed-execution
    //    digests in both `digest_compiled_entry` and `NativePrepared::artifact_execution_digest`.
    {
        use seismic_loop_ir::{
            lift_entry, Block, ControlScopeId, PureExpr, SymExpr, TensorId, ValId, WorkDomainId,
        };
        use seismic_schedule::{
            DispatchGrid, PlanBuilder, PlanOptimality, ProtocolNode, ResourceBudget,
            ScheduledGraph, SlotRingLayout, StepEdgeKind,
        };
        let empty_block = || Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: Vec::new(),
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };
        let mut proto_program = lift_entry(&logical, AdmitContract::Exact);
        proto_program.work_domains.clear();
        let make_wait = || ProtocolNode {
            slot_tensor: TensorId(0),
            stamp_expr: PureExpr::Val(ValId(0)),
            generation: 1,
            slot_layout: SlotRingLayout::default(),
            failure_tensor: None,
            cancel_supported: true,
            slot_reusable_while_issued: false,
            on_success: empty_block(),
            on_failure: empty_block(),
        };
        let build_with_wait_placement = |wait_before_kernel: bool| {
            let mut b = PlanBuilder::new(&proto_program, target.clone());
            let k0 = b
                .push_kernel(
                    ScheduledGraph { nodes: Vec::new() },
                    DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                    [1, 1, 1],
                    ResourceBudget {
                        regs_per_thread: 16,
                        smem_bytes: 0,
                        min_ctas_per_sm: 1,
                        required_subgroup_size: None,
                    },
                )
                .expect("push k0");
            let w0 = b.push_host_wait(make_wait());
            if wait_before_kernel {
                b.push_edge(w0, k0, StepEdgeKind::Data);
            } else {
                b.push_edge(k0, w0, StepEdgeKind::Data);
            }
            Arc::new(
                b.finish(PlanOptimality::ExactWithinDomain {
                    treewidth: 1,
                    states: 1,
                })
                .expect("finish protocol artifact"),
            )
        };

        let mut entry_wait_before = compiled_exact.clone();
        entry_wait_before.artifact = build_with_wait_placement(true);
        let mut entry_wait_after = compiled_exact.clone();
        entry_wait_after.artifact = build_with_wait_placement(false);
        assert_eq!(entry_wait_before.source.text, entry_wait_after.source.text);
        assert_eq!(entry_wait_before.cpu_c_sources, entry_wait_after.cpu_c_sources);

        let dig_before = digest_compiled_entry(&entry_wait_before, &lowering_ctx.abi);
        let dig_after = digest_compiled_entry(&entry_wait_after, &lowering_ctx.abi);
        assert_ne!(
            dig_before, dig_after,
            "identical launch code with different HostWait protocol placement must produce distinct execution digests"
        );
    }
}
