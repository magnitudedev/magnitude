use super::*;

#[test]
fn ptx_pdl_emits_programmatic_symbol_and_griddepcontrol_on_hopper_and_blackwell() {
    let emit_for = |target: PtxTarget, pdl_policy: crate::PdlPolicy| -> String {
        let e = PtxEmitter::new(target, "pdl_kernel", DirectLaunchAbi::new(1, 0));
        e.set_kernel_meta(KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy,
        });
        let base = e.load_buf_base(0);
        e.st_global_u32(base, e.const_u32(0), e.const_u32(1));
        e.finish()
    };

    let sym = ".visible .global .align 4 .u32 seismic_programmatic_dependency = 1;";

    for target in [PtxTarget::new(9, 0), PtxTarget::SM120] {
        let ptx = emit_for(target, crate::PdlPolicy::for_waves(1));
        assert_eq!(
            ptx.matches(sym).count(),
            1,
            "expected exactly one programmatic symbol on {:?}:\n{ptx}",
            target
        );
        let sym_pos = ptx.find(sym).expect("programmatic symbol present");
        let entry_pos = ptx.find(".visible .entry").expect("entry present");
        assert!(
            sym_pos < entry_pos,
            "programmatic symbol must be emitted at module scope before .visible .entry:\n{ptx}"
        );
        assert!(
            ptx.contains("griddepcontrol.wait;"),
            "expected griddepcontrol.wait on {:?}:\n{ptx}",
            target
        );
        assert!(
            ptx.contains("griddepcontrol.launch_dependents;"),
            "expected griddepcontrol.launch_dependents on {:?}:\n{ptx}",
            target
        );
    }

    // Disabled policy or multi-wave policy must emit neither symbol nor instructions.
    for policy in [crate::PdlPolicy::disabled(), crate::PdlPolicy::for_waves(2)] {
        let ptx = emit_for(PtxTarget::SM120, policy);
        assert!(
            !ptx.contains("seismic_programmatic_dependency"),
            "PDL symbol must not be emitted for {:?}:\n{ptx}",
            policy
        );
        assert!(
            !ptx.contains("griddepcontrol"),
            "griddepcontrol must not be emitted for {:?}:\n{ptx}",
            policy
        );
    }

    // Pre-Hopper (sm_89) must emit neither symbol nor instructions even with waves=1.
    let ptx_sm89 = emit_for(PtxTarget::from_sm_code(89), crate::PdlPolicy::for_waves(1));
    assert!(
        !ptx_sm89.contains("seismic_programmatic_dependency"),
        "sm_89 must not emit PDL symbol:\n{ptx_sm89}"
    );
    assert!(
        !ptx_sm89.contains("griddepcontrol"),
        "sm_89 must not emit griddepcontrol:\n{ptx_sm89}"
    );
}

#[test]
fn lower_scheduled_kernel_wires_pdl_griddepcontrol_on_sm120_and_never_sm86() {
    use seismic_operand::{DeviceSpec, DialectVersionFloor};
    use seismic_schedule::{MemoryEffect, PdlKernelContract, PdlRole, StepNode};

    // 1. Verify DeviceSpec::has_pdl() strictly gates on sm_90+.
    let sm120_spec = crate::lower::test_device::TestDeviceBuilder::cuda_sm120().build();
    assert!(sm120_spec.has_pdl(), "sm_120 DeviceSpec must have PDL");
    let sm86_spec = crate::lower::test_device::TestDeviceBuilder::cuda_sm86().build();
    assert!(!sm86_spec.has_pdl(), "sm_86 DeviceSpec must NOT have PDL");
    let make_cuda_spec = |sm_arch: u16| -> DeviceSpec {
        DeviceSpec::try_new(
            sm120_spec.device_id().clone(),
            sm120_spec.capabilities().clone(),
            sm120_spec.limits().clone(),
            DialectVersionFloor::CudaPtx {
                sm_arch,
                ptx_major: 8,
                ptx_minor: 5,
            },
            sm120_spec.hierarchy().clone(),
        )
        .expect("valid CUDA DeviceSpec")
    };
    assert!(make_cuda_spec(90).has_pdl(), "sm_90 must have PDL");
    assert!(make_cuda_spec(121).has_pdl(), "sm_121 must have PDL");
    assert!(!make_cuda_spec(89).has_pdl(), "sm_89 must NOT have PDL");

    // 2. Build a minimal 1D copy LoopProgram (1 global read + 1 global write).
    let input = crate::contraction::lift(
        "fn copy(src: &[64] f32, dst: &mut [64] f32) { par for i in 0..64 { dst[i] = src[i]; } }",
        "copy",
        Default::default(),
        seismic_lang::precision::PrecisionContract::Exact,
    );
    let (artifact, lowered, _, _) = seismic_runtime::execution::compile::inspect_program(
        &input,
        &sm120_spec,
        &seismic_schedule::ScheduleProgramOptions::for_device(&sm120_spec)
            .with_precision(input.precision.clone()),
    )
    .expect("compile copy");
    let program = lowered.program;
    let t_in = program.tensors[0].id;
    let t_out = program.tensors[1].id;
    let base_kernel = artifact
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k.clone()),
            _ => None,
        })
        .expect("scheduled kernel");

    let mut ctx = crate::lower::LoweringContext::default().with_program(&program);
    ctx.abi.tensor_ordinals.insert(t_in, 0);
    ctx.abi.tensor_ordinals.insert(t_out, 1);

    let with_contract = |role: PdlRole, waves: Option<u32>| {
        let mut proto = base_kernel.sync_protocol().clone();
        let mut effects = Vec::new();
        if role.allows_secondary() {
            effects.push(MemoryEffect::PdlWait {
                has_device_barrier: true,
            });
        }
        if role.allows_primary() {
            effects.push(MemoryEffect::PdlLaunchDependents {
                has_device_barrier: true,
            });
        }
        proto.pdl = Some(PdlKernelContract {
            role,
            producer_waves: waves,
            launch_post_dominated_by_exit: true,
            wait_dominates_primary_reads: true,
            effects,
        });
        base_kernel.with_sync_protocol(proto)
    };

    let lower_ptx = |target: PtxTarget, kernel: &seismic_schedule::ScheduledKernel| -> String {
        let e = PtxEmitter::new(target, "pdl_lowered", ctx.direct_launch_abi());
        crate::lower::lower_scheduled_kernel(&e, kernel, &ctx).expect("lower_scheduled_kernel");
        e.finish()
    };

    let sym = ".visible .global .align 4 .u32 seismic_programmatic_dependency = 1;";

    // 3. SM120 + PrimaryAndSecondary (waves=1): wait AFTER hoisted param loads and BEFORE
    //    first ld.global; launch_dependents AFTER final st.global and BEFORE ret.
    let k_both = with_contract(PdlRole::PrimaryAndSecondary, Some(1));
    let ptx_both = lower_ptx(PtxTarget::SM120, &k_both);
    assert_eq!(
        ptx_both.matches(sym).count(),
        1,
        "missing PDL symbol:\n{ptx_both}"
    );
    assert_eq!(
        ptx_both.matches("griddepcontrol.wait;").count(),
        1,
        "expected exactly one griddepcontrol.wait:\n{ptx_both}"
    );
    assert_eq!(
        ptx_both
            .matches("griddepcontrol.launch_dependents;")
            .count(),
        1,
        "expected exactly one griddepcontrol.launch_dependents:\n{ptx_both}"
    );
    let last_param_ld = ptx_both
        .rfind("ld.param.u64")
        .expect("hoisted buf base ld.param.u64");
    let wait_pos = ptx_both
        .find("griddepcontrol.wait;")
        .expect("griddepcontrol.wait");
    let first_gld = ptx_both.find("ld.global").expect("global load");
    let last_gst = ptx_both.rfind("st.global").expect("global store");
    let launch_pos = ptx_both
        .find("griddepcontrol.launch_dependents;")
        .expect("griddepcontrol.launch_dependents");
    let ret_pos = ptx_both.rfind("ret;").expect("ret");
    assert!(
        last_param_ld < wait_pos && wait_pos < first_gld,
        "griddepcontrol.wait must sit after hoisted param prologue and before first ld.global:\n{ptx_both}"
    );
    assert!(
        last_gst < launch_pos && launch_pos < ret_pos,
        "griddepcontrol.launch_dependents must sit after final st.global and before ret:\n{ptx_both}"
    );

    // 4. SM120 + Primary-only: emits launch_dependents only, NEVER wait.
    let k_primary = with_contract(PdlRole::Primary, Some(1));
    let ptx_primary = lower_ptx(PtxTarget::SM120, &k_primary);
    assert_eq!(ptx_primary.matches(sym).count(), 1);
    assert_eq!(ptx_primary.matches("griddepcontrol.wait;").count(), 0);
    assert_eq!(
        ptx_primary
            .matches("griddepcontrol.launch_dependents;")
            .count(),
        1
    );

    // 5. SM120 + Secondary-only: emits wait only, NEVER launch_dependents.
    let k_secondary = with_contract(PdlRole::Secondary, Some(1));
    let ptx_secondary = lower_ptx(PtxTarget::SM120, &k_secondary);
    assert_eq!(ptx_secondary.matches(sym).count(), 1);
    assert_eq!(ptx_secondary.matches("griddepcontrol.wait;").count(), 1);
    assert_eq!(
        ptx_secondary
            .matches("griddepcontrol.launch_dependents;")
            .count(),
        0
    );

    // 6. SM120 + multi-wave (waves=2): NEVER emits griddepcontrol or PDL symbol.
    let k_multi = with_contract(PdlRole::PrimaryAndSecondary, Some(2));
    let ptx_multi = lower_ptx(PtxTarget::SM120, &k_multi);
    assert!(
        !ptx_multi.contains("griddepcontrol"),
        "multi-wave must not emit PDL:\n{ptx_multi}"
    );
    assert!(
        !ptx_multi.contains("seismic_programmatic_dependency"),
        "multi-wave must not emit PDL symbol:\n{ptx_multi}"
    );

    // 7. SM86 (Ampere): NEVER emits griddepcontrol or PDL symbol, even if contracted.
    let ptx_sm86 = lower_ptx(PtxTarget::SM86, &k_both);
    assert!(
        !ptx_sm86.contains("griddepcontrol"),
        "sm_86 must NEVER emit PDL:\n{ptx_sm86}"
    );
    assert!(
        !ptx_sm86.contains("seismic_programmatic_dependency"),
        "sm_86 must NEVER emit PDL symbol:\n{ptx_sm86}"
    );
}

#[test]
fn ptx_pdl_global_mem_gate_enforced_across_all_global_ops() {
    let meta = KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    };
    let make_pre_wait = |name: &str| {
        let e = PtxEmitter::new(PtxTarget::SM90, name, DirectLaunchAbi::new(2, 0));
        e.set_kernel_meta(meta);
        e.begin_pdl_prologue().unwrap();
        e
    };

    // 1. Dependent load_acquire_u64 in PreWait fails closed.
    let e = make_pre_wait("pdl_ld_acq");
    let b0 = e.load_buf_base(0);
    let _ = e.load_acquire_u64(MemScope::Device, b0, e.const_u32(0)).unwrap();
    let err = e.try_finish_module().unwrap_err();
    assert!(err.contains("PdlPhase::PreWait"), "load_acquire_u64: {err}");

    // 2. Dependent ld_global_u8 in PreWait fails closed.
    let e = make_pre_wait("pdl_ld_u8");
    let b0 = e.load_buf_base(0);
    let _ = e.ld_global_u8(b0, e.const_u32(0));
    let err = e.try_finish_module().unwrap_err();
    assert!(err.contains("PdlPhase::PreWait"), "ld_global_u8: {err}");

    // 3. Dependent ld_global_u16 in PreWait fails closed.
    let e = make_pre_wait("pdl_ld_u16");
    let b0 = e.load_buf_base(0);
    let _ = e.ld_global_u16(b0, e.const_u32(0));
    let err = e.try_finish_module().unwrap_err();
    assert!(err.contains("PdlPhase::PreWait"), "ld_global_u16: {err}");

    // 4. store_release_u64 in PreWait fails closed.
    let e = make_pre_wait("pdl_st_rel");
    let b0 = e.load_buf_base(0);
    e.store_release_u64(MemScope::Device, b0, e.const_u32(0), e.const_u64(1))
        .unwrap();
    let err = e.try_finish_module().unwrap_err();
    assert!(err.contains("PdlPhase::PreWait"), "store_release_u64: {err}");

    // 5. atomic_rmw_u32 after launch_dependents fails closed.
    let e = make_pre_wait("pdl_atom_post");
    let b0 = e.load_buf_base(0);
    e.pdl_wait().unwrap();
    e.pdl_launch_dependents().unwrap();
    let _ = e
        .atomic_rmw_u32(AtomicRmw::AddU32, MemScope::Device, b0, e.const_u32(0), e.const_u32(1), None)
        .unwrap();
    let err = e.try_finish_module().unwrap_err();
    assert!(err.contains("PostLaunchDependents"), "atomic_rmw_u32: {err}");

    // 6. TMA cp.async.bulk.tensor.2d on dependent descriptor in PreWait fails closed.
    let e = make_pre_wait("pdl_tma_pre");
    let smem = e.shared_alloc("t", 128, 1024);
    let mbar = e.shared_alloc("m", 8, 8);
    let desc = e.load_tma_desc(0).unwrap();
    let z = e.const_u32(0);
    let p = e.elect_one_sync().unwrap();
    e.cp_async_bulk_tensor_2d(smem, desc, z, z, mbar, p).unwrap();
    let err = e.try_finish_module().unwrap_err();
    assert!(err.contains("PdlPhase::PreWait"), "cp_async_bulk_tensor_2d: {err}");

    // 7. Direct MMA global store after launch_dependents fails closed.
    let e = make_pre_wait("pdl_mma_st_post");
    let b0 = e.load_buf_base(0);
    let spec = test_matrix_atom(
        16,
        8,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixScaleSupport::None,
    );
    let acc = e.mma_zero(&spec).unwrap();
    e.pdl_wait().unwrap();
    e.pdl_launch_dependents().unwrap();
    e.mma_store_global_masked(
        &spec,
        &acc,
        b0,
        e.const_u32(0),
        e.const_u64(32),
        e.const_u32(16),
        e.const_u32(8),
    )
    .unwrap();
    let err = e.try_finish_module().unwrap_err();
    assert!(err.contains("PostLaunchDependents"), "mma_store_global_masked: {err}");
}
