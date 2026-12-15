use super::*;

#[test]
fn ptx_ordered_params_preserve_scalar_widths_and_pack_verified_entries() {
    let params = vec![PtxParam::U32(0), PtxParam::Buf(0), PtxParam::U64(1)];
    let e = PtxEmitter::with_params(PtxTarget::SM80, "publish", params.clone()).unwrap();
    let base = e.load_buf_base(0);
    let value = e.load_param_u32(0);
    let _epoch = e.load_param_u64(1);
    let offset = e.const_u32(0);
    let _seen = e.load_acquire_u32(MemScope::System, base, offset).unwrap();
    e.nanosleep(64);
    e.barrier_shared();
    e.fence_sc(MemScope::System);
    e.store_release_u32(MemScope::System, base, offset, value)
        .unwrap();
    let publish = e.try_finish_module().unwrap();
    assert_eq!(publish.signature.params, params);
    assert_eq!(publish.signature.total_param_bytes(), 24);
    assert_eq!(publish.barrier_sites.workgroup, 1);
    assert!(publish
        .ptx
        .contains(".param .u32 arg_0,\n    .param .u64 buf_0,\n    .param .u64 arg_1"));
    for op in [
        "ld.param.u64",
        "[arg_1]",
        "ld.acquire.sys.global.u32",
        "nanosleep.u32 64;",
        "bar.sync 0;",
        "fence.sc.sys;",
        "st.release.sys.global.u32",
    ] {
        assert!(publish.ptx.contains(op), "{op}");
    }
    assert!(!publish.ptx.contains("seismic_words"));

    let copy = PtxEmitter::with_params(PtxTarget::SM80, "copy", vec![PtxParam::Buf(0)]).unwrap();
    let window =
        Window16B::from_proven_alignment(copy.load_buf_base(0), copy.const_u32(16), 16, 16)
            .unwrap();
    let active = Some(copy.const_pred(true));
    let lanes = copy.ld_global_v4_f32(window, true, active);
    copy.st_global_v4_f32(window, lanes, active);
    let copy = copy.try_finish_module().unwrap();
    let packed = PtxModule::pack(&[publish.clone(), copy]).unwrap();
    assert_eq!(packed.matches(".visible .entry").count(), 2);
    assert_eq!(packed.matches(".version").count(), 1);
    assert!(packed.starts_with(".version 7.5\n.target sm_80\n"));
    assert!(packed.contains("@%p0 ld.global.cv.v4.f32"));
    assert!(packed.contains("@%p0 st.global.v4.f32 [%rd0+16]"));
    assert!(PtxModule::pack(&[publish.clone(), publish]).is_err());
    assert!(PtxEmitter::with_params(
        PtxTarget::SM80,
        "bad",
        vec![PtxParam::U64(0), PtxParam::U32(0)]
    )
    .is_err());
}

#[test]
fn finish_module_emits_typed_signature_matching_direct_launch_ptx_and_dynamic_smem() {
    let emitter = PtxEmitter::new(
        PtxArch::Sm120,
        "direct_launch_typed_abi",
        DirectLaunchAbi::new(3, 4),
    );
    let b2 = emitter.load_buf_base(2);
    let _u32_p = emitter.load_param_u32(0);
    let _tma = emitter.load_tma_desc(1).expect("SM120 TMA desc");
    let b0 = emitter.load_buf_base(0);
    let _f32_p = emitter.load_param_f32(1);
    let _u64_p = emitter.load_param_u64(3);
    let _smem = emitter.shared_alloc("big_arena", 128, 65_536);
    let z = emitter.const_u32(0);
    let v = emitter.ld_global_f32(b2, z);
    emitter.st_global_f32(b0, z, v);

    let module = emitter.finish_module();
    assert_eq!(module.signature, emitter.signature());
    assert_eq!(module.signature.entry_name, "direct_launch_typed_abi");
    assert_eq!(module.signature.dynamic_smem_bytes, 65_536);
    assert_eq!(
        module.signature.params,
        vec![
            PtxParam::Buf(0),
            PtxParam::Buf(1),
            PtxParam::Buf(2),
            PtxParam::RuntimeWords { bytes: 32 },
            PtxParam::RuntimeScalarResults,
            PtxParam::TensorMap(1),
        ]
    );
    let expected_header = concat!(
        ".visible .entry direct_launch_typed_abi(\n",
        "    .param .u64 buf_0,\n",
        "    .param .u64 buf_1,\n",
        "    .param .u64 buf_2,\n",
        "    .param .align 8 .b8 seismic_words[32],\n",
        "    .param .u64 seismic_scalar_results,\n",
        "    .param .align 64 .b8 tma_desc_1[128]\n",
        ")\n",
    );
    assert!(
        module.ptx.contains(expected_header),
        "expected header:\n{expected_header}\ngot:\n{}",
        module.ptx
    );
    assert!(
        module
            .ptx
            .contains(".extern .shared .align 128 .b8 __seismic_dyn_smem[];"),
        "expected dynamic shared arena:\n{}",
        module.ptx
    );
    assert!(
        !module.ptx.contains("// seismic:dynamic_smem_bytes="),
        "comment smuggling must be removed:\n{}",
        module.ptx
    );
}

#[test]
fn runtime_direct_launch_unblocks_tma_tensor_maps_with_typed_signature() {
    let abi = DirectLaunchAbi {
        buffer_count: 2,
        word_count: 3,
    };
    let emitter = PtxEmitter::new(PtxArch::Sm120, "runtime_tma_ws", abi);
    let _b0 = emitter.load_buf_base(0);
    let _w0 = emitter.load_param_u32(0);
    let tma0 = emitter
        .load_tma_desc(0)
        .expect("RuntimeDirectLaunch must support TMA desc 0 on SM120");
    let tma2 = emitter
        .load_tma_desc(2)
        .expect("RuntimeDirectLaunch must support TMA desc 2 on SM120");
    // Duplicate load must deduplicate in the emitted signature.
    let _tma0_again = emitter.load_tma_desc(0).expect("duplicate TMA desc 0 load");
    let smem = emitter.shared_alloc("tma_tile", 128, 1024);
    let mbar = emitter.shared_alloc("mbar", 8, 8);
    let z = emitter.const_u32(0);
    let pred = emitter.const_pred(true);
    emitter
        .cp_async_bulk_tensor_2d(smem, tma0, z, z, mbar, pred)
        .expect("emit TMA 2D load for desc 0");
    emitter
        .cp_async_bulk_tensor_2d(smem, tma2, z, z, mbar, pred)
        .expect("emit TMA 2D load for desc 2");

    let module = emitter.finish_module();
    assert_eq!(module.signature.entry_name, "runtime_tma_ws");
    assert_eq!(module.signature.dynamic_smem_bytes, 0);
    assert_eq!(
        module.signature.params,
        vec![
            PtxParam::Buf(0),
            PtxParam::Buf(1),
            PtxParam::RuntimeWords { bytes: 24 },
            PtxParam::RuntimeScalarResults,
            PtxParam::TensorMap(0),
            PtxParam::TensorMap(2),
        ]
    );
    let expected_header = concat!(
        ".visible .entry runtime_tma_ws(\n",
        "    .param .u64 buf_0,\n",
        "    .param .u64 buf_1,\n",
        "    .param .align 8 .b8 seismic_words[24],\n",
        "    .param .u64 seismic_scalar_results,\n",
        "    .param .align 64 .b8 tma_desc_0[128],\n",
        "    .param .align 64 .b8 tma_desc_2[128]\n",
        ")\n",
    );
    assert!(
        module.ptx.contains(expected_header),
        "expected RuntimeDirectLaunch TMA header:\n{expected_header}\ngot:\n{}",
        module.ptx
    );
    assert!(module.ptx.contains("mov.u64 %rd1, tma_desc_0;"));
    assert!(module
        .ptx
        .contains(&format!("cvta.param.u64 %rd{}, %rd1;", tma0.0)));
    assert!(module.ptx.contains("mov.u64 %rd3, tma_desc_2;"));
    assert!(module
        .ptx
        .contains(&format!("cvta.param.u64 %rd{}, %rd3;", tma2.0)));

    // Non-Blackwell targets must still fail closed on TMA descriptors.
    let sm86 = PtxEmitter::new(PtxArch::Sm86, "runtime_tma_sm86_fail", abi);
    assert!(
        sm86.load_tma_desc(0).is_err(),
        "SM86 RuntimeDirectLaunch must still fail closed on TMA descriptors"
    );
}

#[test]
fn try_finish_fails_closed_when_param_space_exceeds_4096_bytes() {
    // DirectLaunchAbi(0, 0) has RuntimeWords(8) + RuntimeScalarResults(8) = 16 B,
    // aligned up to 64 B for TensorMap(align 64).
    // 31 TensorMap params: 64 + 31 * 128 = 4032 B (<= 4096 B: must succeed).
    let ok_emitter = PtxEmitter::new(
        PtxArch::Sm120,
        "param_limit_ok_tma",
        DirectLaunchAbi::new(0, 0),
    );
    for ord in 0..31 {
        ok_emitter.load_tma_desc(ord).expect("SM120 TMA desc");
    }
    let ok_mod = ok_emitter
        .try_finish_module()
        .expect("31 TensorMaps == 4032 bytes must succeed");
    assert_eq!(ok_mod.signature.total_param_bytes(), 4032);

    // 32 TensorMap params: 64 + 32 * 128 = 4160 B (> 4096 B: must fail closed).
    let over_tma = PtxEmitter::new(
        PtxArch::Sm120,
        "param_limit_over_tma",
        DirectLaunchAbi::new(0, 0),
    );
    for ord in 0..32 {
        over_tma.load_tma_desc(ord).expect("SM120 TMA desc");
    }
    let err = over_tma
        .try_finish_module()
        .expect_err("32 TensorMaps == 4160 bytes must fail closed");
    assert!(
        err.contains("4096") && err.contains("4160"),
        "unexpected error message: {err}"
    );

    // DirectLaunchAbi with 513 words (4104 B) + bufs + scalar_results > 4096 B.
    let over_rt = PtxEmitter::new(
        PtxArch::Sm120,
        "param_limit_over_runtime_words",
        DirectLaunchAbi {
            buffer_count: 1,
            word_count: 513,
        },
    );
    let err = over_rt
        .try_finish()
        .expect_err("DirectLaunchAbi > 4096 B must fail closed");
    assert!(err.contains("4096"), "unexpected error message: {err}");
}
