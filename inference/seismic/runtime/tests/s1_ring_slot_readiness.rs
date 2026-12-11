//! End-to-end verification of S1: Three-Owner Ring-Slot & Readiness Contract.
//!
//! 1. Owner 1 (`loop-ir` lift + `routed.seismic`):
//!    - All 5 corpus `await_slot` entries (`routed_down_sited`, `routed_output_sited`,
//!      `routed_output_streamed`, `routed_land`, `routed_round` — both symbolic and
//!      concrete `RegionWords { choices: 128, rounds: 64, flight: 4, sites: 2 }`)
//!      compile cleanly to PTX AND pass `compile_bridge` ABI verification.
//!    - `routed_round` checks `0 <= round_lane < LANES` instead of `% u32(LANES)`
//!      modulo aliasing; unguarded dynamic `round_lane` fails closed.
//! 2. Owner 2 (Runtime Bind — direct & graph):
//!    - `BindRequirement::RingSlotLayout` rejects `i32` subviews at `byte_offset = +4`
//!      in BOTH direct bind and graph bind.

use seismic_codegen::lower::LoweringContext;
use seismic_lang::checked::{check_source, SourceFile, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::{dense, representation, BackendName};
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::AdmitContract;
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_runtime::api::kernel::{
    call_native_answered, prepare_from_logical_entry, EncodedArgs, EncodedWorkflowArgs,
};
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::api::CallError;
use seismic_runtime::artifacts::{DeviceOptions, MemoryStore, ProgramStore};
use seismic_runtime::compile_bridge::{
    compile_logical_entry, compile_logical_entry_with_statics, form_compiled_logical_entry,
    CompileBridgeError,
};
use seismic_runtime::devices::Devices;
use seismic_runtime::memory::Charges;
use seismic_runtime::native::graph::NativeGraphDraft;
use seismic_schedule::{ScheduleProgramOptions, TargetContext, SM120_NVFP4_MMA};
use std::sync::Arc;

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

#[test]
fn s1_corpus_await_slot_entries_and_routed_land_round_compile_to_ptx() {
    let inf = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("seismic dir")
        .parent()
        .expect("inference dir")
        .to_path_buf();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    let loaded = load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .expect("load full corpus including routed.seismic");
    let module = &loaded.module;

    let (cuda_target, cuda_caps) = cuda_sm120_target(1);
    let options = ScheduleProgramOptions::for_tests();
    let gguf_nvfp4 = representation("gguf_nvfp4").expect("gguf_nvfp4 repr");
    let res_nvfp4 = representation("nvfp4g16@rows32").expect("nvfp4g16@rows32 repr");
    let bf16 = dense(DType::BF16);
    let f32_repr = dense(DType::F32);

    // 1. All 5 corpus `await_slot` entries (symbolic) MUST compile cleanly to PTX
    //    AND pass `compile_bridge` ABI verification (`find_uncovered_awaited_load_acquire`),
    //    emitting mandatory `ring_slot_layout_requirements`.
    for entry_name in [
        "routed_down_sited",
        "routed_output_sited",
        "routed_output_streamed",
        "routed_land",
        "routed_round",
    ] {
        let info = module
            .entries()
            .into_iter()
            .find(|e| e.name == entry_name)
            .unwrap_or_else(|| panic!("corpus entry {entry_name} must exist"));
        let mut bindings = ElementBindings::new();
        for p in &info.element_parameters {
            let repr = match p.as_str() {
                "SG" | "SU" | "SD" => gguf_nvfp4,
                "UG" | "UU" | "UD" | "EDW" | "SDW" => res_nvfp4,
                "R" => f32_repr,
                _ => bf16,
            };
            bindings = bindings.bind(p.as_str(), repr);
        }
        let logical = module
            .entry(info.id, &bindings)
            .unwrap_or_else(|e| panic!("instantiate {entry_name}: {e:?}"));
        let compiled = compile_logical_entry(
            &logical,
            AdmitContract::Standard,
            &cuda_target,
            cuda_caps,
            &options,
            &LoweringContext::default(),
        )
        .unwrap_or_else(|e| {
            panic!("S1: {entry_name} (symbolic) must compile to PTX cleanly, got: {e:?}")
        });
        assert!(
            compiled.source.text.contains(".entry "),
            "S1: {entry_name} must emit PTX .entry"
        );
        assert!(
            !compiled.ring_slot_layout_requirements.is_empty(),
            "S1: {entry_name} must emit RingSlotLayout bind requirements"
        );
        for req in &compiled.ring_slot_layout_requirements {
            assert!(req.contiguous && req.align_bytes >= 8);
        }
    }

    // 2. Concrete `routed_round` with RegionWords { choices: 128, rounds: 64, flight: 4, sites: 2 }
    //    (`FLIGHT = 4`, `LANES = ROUND_LANE(64) = 65` -> extent = 650).
    let round_info = module
        .entries()
        .into_iter()
        .find(|e| e.name == "routed_round")
        .expect("routed_round entry");
    let mut round_bindings = ElementBindings::new();
    for p in &round_info.element_parameters {
        let repr = match p.as_str() {
            "SG" | "SU" | "SD" => gguf_nvfp4,
            "UG" | "UU" | "UD" => res_nvfp4,
            _ => bf16,
        };
        round_bindings = round_bindings.bind(p.as_str(), repr);
    }
    let round_logical = module
        .entry(round_info.id, &round_bindings)
        .expect("instantiate routed_round");
    let mut round_statics = std::collections::BTreeMap::new();
    round_statics.insert("FLIGHT".to_string(), 4u64);
    round_statics.insert("LANES".to_string(), 65u64);
    let round_concrete = compile_logical_entry_with_statics(
        &round_logical,
        AdmitContract::Standard,
        &cuda_target,
        cuda_caps,
        &options,
        &LoweringContext::default(),
        &round_statics,
    )
    .expect("S1: concrete routed_round (FLIGHT=4, LANES=65) must compile to PTX cleanly");
    assert!(
        round_concrete.source.text.contains(".entry "),
        "concrete routed_round must emit PTX .entry"
    );

    // 3. Negative test: unguarded out-of-range lane in `routed_round` shape
    //    (without `0 <= round_lane and round_lane < i32(LANES)`) MUST fail closed!
    let unguarded_round_src = "\
fn unguarded_round[FLIGHT, LANES](
    scratch: &await mut tensor[FLIGHT, 10 * LANES] i32,
    round_lane: i32,
    out: &mut tensor[1] i32)
    where FLIGHT > 0 and FLIGHT < 65536 and LANES > 1:
    let lane = round_lane * 10
    if await_slot(scratch[0, lane], u64(1)):
        out[0] = 1
";
    let unguarded_mod = check_source(SourceSet::new(vec![SourceFile {
        path: "s1_unguarded_round.seismic".to_string(),
        text: unguarded_round_src.to_string(),
    }]))
    .expect("check s1_unguarded_round");
    let unguarded_info = unguarded_mod
        .entries()
        .iter()
        .find(|e| e.name == "unguarded_round")
        .expect("unguarded_round entry");
    let unguarded_logical = unguarded_mod
        .entry(unguarded_info.id, &ElementBindings::new())
        .expect("instantiate unguarded_round");
    let unguarded_res = compile_logical_entry(
        &unguarded_logical,
        AdmitContract::Standard,
        &cuda_target,
        cuda_caps,
        &options,
        &LoweringContext::default(),
    );
    assert!(
        matches!(unguarded_res, Err(CompileBridgeError::Codegen { .. })),
        "S1: unguarded out-of-range round_lane without `0 <= round_lane < LANES` must fail closed, got: {unguarded_res:?}"
    );
}

#[test]
fn s1_ring_slot_byte_offset_4_rejected_in_direct_and_graph_bind() {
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

    let src = "\
fn s1_ring_bind_check(slot: &await mut tensor[8] i32, out: &mut tensor[1] i32):
    let ok = await_slot(slot[0], u64(1))
    if ok:
        out[0] = 1
    else:
        out[0] = 0
";
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "s1_ring_bind_check.seismic".to_string(),
        text: src.to_string(),
    }]))
    .expect("check s1_ring_bind_check");
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == "s1_ring_bind_check")
        .expect("s1_ring_bind_check entry");
    let logical = module
        .entry(info.id, &ElementBindings::new())
        .expect("instantiate s1_ring_bind_check");

    let options = ScheduleProgramOptions::for_tests();
    let lowering_ctx = LoweringContext::default();
    let formed = form_compiled_logical_entry(
        &device,
        &logical,
        AdmitContract::Standard,
        1,
        &options,
        &lowering_ctx,
    )
    .expect("form s1_ring_bind_check on CPU");
    assert!(
        formed
            .compiled
            .ring_slot_layout_requirements
            .iter()
            .any(|r| r.ordinal == 0 && r.align_bytes >= 8 && r.contiguous && r.min_bytes >= 32),
        "S1: compiled entry must emit RingSlotLayout requirement for ordinal 0, got {:?}",
        formed.compiled.ring_slot_layout_requirements
    );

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
    .expect("prepare s1_ring_bind_check on CPU");
    let kernel = Arc::new(prepared);

    let charges = Charges::tally(&device);
    let i32_repr = representation("i32").expect("i32 repr");
    let slot_big = TensorInner::zeros(&charges, i32_repr, &[10]).expect("slot_big");
    // Subview starting at element 1 => byte_offset = +4 (NOT 8-byte aligned!).
    let slot_off4 = Arc::new(slot_big.slice_leading(1, 9).expect("slot slice byte_offset=4"));
    let out = Arc::new(TensorInner::zeros(&charges, i32_repr, &[1]).expect("out"));

    // 1. Direct bind MUST reject `byte_offset = +4` fail-closed.
    let mut direct_args = EncodedArgs::new();
    direct_args.push_tensor(slot_off4.clone());
    direct_args.push_tensor(out.clone());
    let direct_err = call_native_answered(&kernel, &charges, direct_args)
        .err()
        .expect("S1: direct bind must reject i32 ring-slot subview at byte_offset=+4");
    assert!(
        matches!(direct_err, CallError::Execution(_)),
        "expected CallError::Execution on direct bind byte_offset=+4, got {direct_err:?}"
    );
    let direct_msg = format!("{direct_err:?}");
    assert!(
        direct_msg.contains("aligned ring-slot origin") && direct_msg.contains("byte_offset=4"),
        "expected ring-slot origin alignment diagnostic, got: {direct_msg}"
    );

    // 2. Graph bind MUST reject `byte_offset = +4` fail-closed.
    let mut draft = NativeGraphDraft::new(&device);
    let slot_port = draft
        .port_for(&kernel, "slot", &[])
        .expect("slot port");
    let out_port = draft.port_for(&kernel, "out", &[]).expect("out port");
    let mut args = EncodedWorkflowArgs::new();
    args.push_result_tensor(slot_port.reference());
    args.push_result_tensor(out_port.reference());
    let enqueued = draft
        .enqueue_with_protocol(&kernel, args)
        .expect("enqueue_with_protocol");
    let plan = Arc::new(draft.seal().expect("seal"));

    let mut bindings = plan.bindings();
    if let Some(park_port) = enqueued.in_dispatch_park {
        let host_tl = seismic_runtime::native::timeline::TimelineHost::new(&device)
            .expect("park timeline");
        bindings
            .set_park(park_port, &host_tl)
            .expect("set park timeline");
    }
    bindings
        .set(&charges, slot_port, slot_off4)
        .expect("set slot_off4");
    bindings.set(&charges, out_port, out).expect("set out");
    let mut run_slot = plan.new_slot(&charges).expect("slot");
    let outputs = plan.new_outputs(&charges).expect("outputs");
    let run = run_slot.attach(bindings, outputs).expect("attach");
    let graph_err = run
        .submit()
        .err()
        .expect("S1: graph bind must reject i32 ring-slot subview at byte_offset=+4");
    assert!(
        matches!(graph_err, CallError::Execution(_)),
        "expected CallError::Execution on graph bind byte_offset=+4, got {graph_err:?}"
    );
    let graph_msg = format!("{graph_err:?}");
    assert!(
        graph_msg.contains("aligned ring-slot origin") && graph_msg.contains("byte_offset=4"),
        "expected graph ring-slot origin alignment diagnostic, got: {graph_msg}"
    );
}
