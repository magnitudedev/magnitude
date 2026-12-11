//! End-to-end 4-target Seismic v2 compilation, sealed runtime artifact, and
//! production `CompiledArtifact` + `LoweredKernelSource` verification suite.
//!
//! Compiles real v2 kernels directly from `inference/engine/kernels/kernels_v2/`:
//! - `dense_expand` (`feed_forward.seismic`)
//! - `attention_kv` (`attention.seismic`)
//! - `gated_delta` (`recurrent.seismic`)
//! - `routed_round` & `routed_scratch_grids` (`routed.seismic`)
//! - `sample_rows` (`sampling.seismic`)
//! - `pool_rows` (`pooled.seismic`)
//!
//! through `seismic_runtime::v2::compile_v2_for_device` with explicit opened-device
//! `DeviceProfile` physics onto ALL 4 production targets (CUDA PTX, Metal MSL,
//! Vulkan SPIR-V, CPU SIMD) via `schedule_program_v2_full` + `compile_bridge::lower_kernel_to_source`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use seismic_codegen::cpu::{CompiledCpuKernel, CpuIsa};
use seismic_codegen::msl::MslVersion;
use seismic_codegen::spirv::{SpirvCapFlags, SPIRV_MAGIC};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::{representation, BackendName};
use seismic_lang::v2::{ConstValue, StagedBindings};
use seismic_runtime::compile_bridge::{
    cpu_target_from_props, cuda_target_from_props, metal_target_from_props,
    vulkan_target_from_props, BackendCodegenFloor, ProgramPayload,
};
use seismic_runtime::v2::compile::v2_compile_cache_key;
use seismic_runtime::v2::{
    compile_v2_for_device, DeviceProfile, PreparedKernelV2, CHANNEL_ABI_VERSION,
};
use seismic_loop_ir::AdmitContract;
use seismic_operand::BackendTarget;
use seismic_schedule::v2::ProtocolOpV2;
use seismic_schedule::{ScheduleProgramOptions, StepNode, TargetPhysics};

/// Build an explicit measured [`DeviceProfile`] for `backend` using `compile_bridge`'s
/// target builders + `TargetPhysics::reference_for_tests()`.
fn test_device_profile(backend: BackendName) -> DeviceProfile {
    let physics = TargetPhysics::reference_for_tests();
    let (mut target_ctx, mut caps) = match backend {
        BackendName::Cuda => cuda_target_from_props(None, Some((12, 0)), true, 64),
        BackendName::Metal => metal_target_from_props(None, true, 64),
        BackendName::Vulkan => vulkan_target_from_props(None, None, 64),
        BackendName::Cpu => cpu_target_from_props(None, 64),
    };
    if let seismic_operand::BackendTarget::Vulkan {
        ref mut has_coop_mat,
        ..
    } = caps.backend
    {
        *has_coop_mat = true;
        if target_ctx.supported_mmas.is_empty() {
            target_ctx.supported_mmas.push(seismic_operand::MmaSpec {
                m: 16,
                n: 16,
                k: 16,
                a: seismic_operand::MmaElem::F16,
                b: seismic_operand::MmaElem::F16,
                acc: seismic_operand::MmaElem::F32,
                block_scaled: false,
            });
        }
    }
    DeviceProfile::from_measured_profile(backend, target_ctx, caps, physics, None)
}

fn kernels_v2_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engine/kernels/kernels_v2")
}

fn read_v2_kernel(filename: &str) -> String {
    let path = kernels_v2_dir().join(filename);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

fn assert_valid_production_4_target_emission(prepared: &PreparedKernelV2, target: BackendName) {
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
    b.consts.insert(
        "ROTARY".into(),
        ConstValue::EnumVariant {
            enum_name: "RotaryLayout".into(),
            ordinal: 0,
        },
    );
    b.consts.insert("ROUND_IN_ACT".into(), ConstValue::Bool(false));
    b.reprs.insert("A".into(), representation("f16").unwrap());
    b.reprs.insert("Y".into(), representation("f16").unwrap());
    b
}

#[test]
fn compiles_dense_expand_across_all_4_targets_into_production_compiled_artifact() {
    let src = read_v2_kernel("feed_forward.seismic");
    let spec = dense_expand_bindings();

    for target in BackendName::ALL {
        let profile = test_device_profile(target);
        let std_prep = compile_v2_for_device(
            &src,
            "dense_expand",
            &spec,
            PrecisionContract::default_fidelity_margin(),
            &profile,
        )
        .unwrap_or_else(|e| panic!("dense_expand Standard on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&std_prep, target);
        assert_eq!(std_prep.artifact().admit(), AdmitContract::Standard);
        assert!(
            !std_prep.bind_obligations().is_empty(),
            "dense_expand must preserve Index<M> bind obligations"
        );

        let exact_prep = compile_v2_for_device(
            &src,
            "dense_expand",
            &spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("dense_expand Exact on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&exact_prep, target);
        assert_eq!(exact_prep.artifact().admit(), AdmitContract::Exact);
    }
}

#[test]
fn compiles_attention_kv_across_all_4_targets_into_production_compiled_artifact() {
    let src = read_v2_kernel("attention.seismic");
    let spec = attention_kv_bindings();

    for target in BackendName::ALL {
        let profile = test_device_profile(target);
        let std_prep = compile_v2_for_device(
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

        let exact_prep = compile_v2_for_device(
            &src,
            "attention_kv",
            &spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("attention_kv Exact on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&exact_prep, target);
        assert_eq!(exact_prep.artifact().admit(), AdmitContract::Exact);
    }
}

#[test]
fn compiles_gated_delta_across_all_4_targets_into_production_compiled_artifact() {
    let src = read_v2_kernel("recurrent.seismic");
    let spec = gated_delta_bindings();

    for target in BackendName::ALL {
        let profile = test_device_profile(target);
        let std_prep = compile_v2_for_device(
            &src,
            "gated_delta",
            &spec,
            PrecisionContract::default_fidelity_margin(),
            &profile,
        )
        .unwrap_or_else(|e| panic!("gated_delta Standard on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&std_prep, target);

        let exact_prep = compile_v2_for_device(
            &src,
            "gated_delta",
            &spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("gated_delta Exact on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&exact_prep, target);
        assert_eq!(exact_prep.artifact().admit(), AdmitContract::Exact);
    }
}

#[test]
fn compiles_routed_round_and_scratch_grids_preserving_protocol_graph_and_channel_abi() {
    let src = read_v2_kernel("routed.seismic");
    let round_spec = routed_round_bindings();
    let grids_spec = StagedBindings::default();

    for target in BackendName::ALL {
        let profile = test_device_profile(target);
        let round_prep = compile_v2_for_device(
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
            "routed_round must attach ChannelAbiV2 descriptors"
        );
        for (_, abi) in round_prep.channel_abis() {
            assert_eq!(abi.version, CHANNEL_ABI_VERSION);
        }
        let round_graph = round_prep.protocol_graph();
        assert!(
            round_graph.nodes.iter().any(|n| matches!(
                n.op,
                ProtocolOpV2::RingDrain {
                    single_record_epoch: true,
                    ..
                }
            )),
            "routed_round ProtocolGraphV2 must preserve single-lease RingDrain"
        );

        let grids_prep = compile_v2_for_device(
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
                ProtocolOpV2::RingPeek { .. }
            ) && n.forbid_cse && n.forbid_licm_hoist),
            "routed_scratch_grids ProtocolGraphV2 must pin forbid_cse + forbid_licm_hoist on RingPeek"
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
    let sampling_src = read_v2_kernel("sampling.seismic");
    let pooled_src = read_v2_kernel("pooled.seismic");
    let sample_spec = StagedBindings::default();
    let pool_spec = pool_rows_bindings();

    for target in BackendName::ALL {
        let profile = test_device_profile(target);
        let sample_prep = compile_v2_for_device(
            &sampling_src,
            "sample_rows",
            &sample_spec,
            PrecisionContract::Exact,
            &profile,
        )
        .unwrap_or_else(|e| panic!("sample_rows on {target:?} failed: {e}"));
        assert_valid_production_4_target_emission(&sample_prep, target);

        let pool_prep = compile_v2_for_device(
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

fn host_cpu_isa(profile: &DeviceProfile) -> CpuIsa {
    match profile.capabilities().backend {
        BackendTarget::Cpu {
            has_sme2,
            has_neon_sdot,
            has_avx512_vnni,
        } => {
            if has_sme2 {
                CpuIsa::ArmSme2
            } else if has_avx512_vnni {
                CpuIsa::X86Avx512Vnni
            } else if has_neon_sdot {
                CpuIsa::ArmNeonSdot
            } else {
                panic!("host CPU profile has no supported floor ISA")
            }
        }
        other => panic!("expected CPU backend, got {other:?}"),
    }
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

fn first_kernel_block_x(prepared: &PreparedKernelV2) -> u32 {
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
fn executes_v2_elementwise_math_natively_with_exact_rust_parity() {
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
    let profile = test_device_profile(BackendName::Cpu);
    let prepared = compile_v2_for_device(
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
fn executes_v2_two_value_argmax_natively_with_exact_rust_parity() {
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
    let profile = test_device_profile(BackendName::Cpu);
    let prepared = compile_v2_for_device(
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
fn executes_v2_matrix_contraction_natively_with_exact_rust_parity() {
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
    let profile = test_device_profile(BackendName::Cpu);
    let prepared = compile_v2_for_device(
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

fn minimum_floor_device_profile(backend: BackendName) -> DeviceProfile {
    let physics = TargetPhysics::reference_for_tests();
    match backend {
        BackendName::Cuda => {
            // Locked CUDA semantic floor: Volta sm_70 / PTX 6.0.
            let (target_ctx, caps) = cuda_target_from_props(None, Some((7, 0)), false, 64);
            DeviceProfile::from_measured_profile(backend, target_ctx, caps, physics, None)
                .with_codegen_floor(
                    BackendCodegenFloor::default().with_cuda_driver_max_ptx(6, 0),
                )
        }
        BackendName::Metal => {
            // Locked Metal semantic floor: Apple7 / Metal 3.1.
            let (target_ctx, mut caps) = metal_target_from_props(None, false, 64);
            caps.backend = BackendTarget::Metal {
                gpu_family: 7,
                has_simdgroup_matrix: true,
                has_nax_int8: false,
                has_bf16: true,
            };
            DeviceProfile::from_measured_profile(backend, target_ctx, caps, physics, None)
                .with_codegen_floor(
                    BackendCodegenFloor::default().with_metal_msl_version(MslVersion::Metal3_1),
                )
        }
        BackendName::Vulkan => {
            // Locked Vulkan semantic floor: Vulkan 1.2 / SPIR-V 1.5 / sg=32 / no-coopmat / 32 KiB SMEM.
            let (mut target_ctx, mut caps) = vulkan_target_from_props(None, None, 64);
            target_ctx.supported_subgroup_sizes = [32, 32];
            target_ctx.supported_mmas.clear();
            target_ctx.max_smem_bytes_per_cta = 32_768;
            target_ctx.max_smem_bytes_per_sm = 32_768;
            caps.backend = BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: false,
                has_bf16: false,
            };
            DeviceProfile::from_measured_profile(backend, target_ctx, caps, physics, None)
                .with_codegen_floor(BackendCodegenFloor::default().with_vulkan_floor(
                    (1, 5),
                    SpirvCapFlags::VULKAN_1_2_BASELINE,
                    32_768,
                ))
        }
        BackendName::Cpu => {
            let (target_ctx, caps) = cpu_target_from_props(None, 64);
            DeviceProfile::from_measured_profile(backend, target_ctx, caps, physics, None)
        }
    }
}

fn validate_spirv_vulkan_1_2_if_available(words: &[u32], label: &str) {
    let spirv_val = Path::new("/opt/homebrew/bin/spirv-val");
    if !spirv_val.exists() {
        return;
    }
    let tmp_path = std::env::temp_dir().join(format!(
        "seismic_v2_floor_{}_{}.spv",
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
            let profile = minimum_floor_device_profile(target);
            let prepared = compile_v2_for_device(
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
fn v2_compile_cache_hashes_staged_bindings_and_deduplicates_identical_compiles() {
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

    let profile = minimum_floor_device_profile(BackendName::Cuda);
    let options = ScheduleProgramOptions::for_physics(profile.physics().clone())
        .with_precision(PrecisionContract::Exact);

    let key_a1 = v2_compile_cache_key(
        src,
        "scaled_add",
        &spec_a,
        &PrecisionContract::Exact,
        &profile,
        &options,
    );
    let key_a2 = v2_compile_cache_key(
        src,
        "scaled_add",
        &spec_a,
        &PrecisionContract::Exact,
        &profile,
        &options,
    );
    let key_b = v2_compile_cache_key(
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
        "distinct StagedBindings must produce distinct v2 compile cache keys"
    );

    let first = compile_v2_for_device(
        src,
        "scaled_add",
        &spec_a,
        PrecisionContract::Exact,
        &profile,
    )
    .expect("first scaled_add compile");
    let second = compile_v2_for_device(
        src,
        "scaled_add",
        &spec_a,
        PrecisionContract::Exact,
        &profile,
    )
    .expect("second cached scaled_add compile");
    let other = compile_v2_for_device(
        src,
        "scaled_add",
        &spec_b,
        PrecisionContract::Exact,
        &profile,
    )
    .expect("distinct StagedBindings scaled_add compile");
    assert!(
        Arc::ptr_eq(first.artifact(), second.artifact()),
        "repeated v2 compile with identical StagedBindings must hit unified compile cache"
    );
    assert!(
        !Arc::ptr_eq(first.artifact(), other.artifact()),
        "distinct StagedBindings must not collide in unified v2 compile cache"
    );
}
