use super::*;

#[test]
fn ptx_access_mode_checks_sm_driver_and_coherence_at_every_word_width() {
    for (target, version, supported) in [
        (PtxTarget::SM75, "6.5", false),
        (PtxTarget::SM80.with_driver_max_ptx(7, 3), "7.0", false),
        (PtxTarget::SM80.with_driver_max_ptx(7, 4), "7.4", true),
    ] {
        for mode in [AccessMode::Streaming, AccessMode::RetainHint] {
            let e = PtxEmitter::new(target, "load_modes", DirectLaunchAbi::new(2, 0));
            let offset = e.const_u32(0);
            for ordinal in [0, 1] {
                let base = e.load_buf_base(ordinal);
                if ordinal == 1 {
                    e.mark_ptr_system_coherent(base);
                }
                e.ld_global_u32_with_mode(base, offset, mode);
                e.ld_global_v2_u32_with_mode(base, offset, mode);
                e.ld_global_v4_u32_with_mode(Window16B::verified(base, offset, "aligned"), mode);
            }
            let text = e.try_finish().unwrap();
            assert!(text.contains(&format!(".version {version}\n")), "{text}");
            assert_eq!(
                text.matches("createpolicy.").count(),
                usize::from(supported),
                "{text}"
            );
            assert_eq!(
                text.matches("L2::cache_hint").count(),
                if supported { 3 } else { 0 },
                "{text}"
            );
            let modifier = match mode {
                _ if !supported => ".nc",
                AccessMode::Streaming => ".nc.L1::no_allocate.L2::cache_hint.L2::256B",
                AccessMode::RetainHint => ".nc.L2::cache_hint",
                AccessMode::Default => unreachable!(),
            };
            for suffix in [".u32", ".v2.u32", ".v4.u32"] {
                assert!(
                    text.contains(&format!("ld.global{modifier}{suffix} ")),
                    "{text}"
                );
                assert!(text.contains(&format!("ld.global{suffix} ")), "{text}");
            }
        }
        // An explicit ISA requirement cannot be downgraded like a hint.
        let e = PtxEmitter::new(target, "required_policy", DirectLaunchAbi::new(0, 0));
        e.state
            .borrow_mut()
            .require_isa_or_record(PtxInstReq::L2_CACHE_HINT, "createpolicy");
        assert_eq!(e.try_finish().is_ok(), supported);
    }
}

#[test]
fn ptx_access_mode_two_word_load_checks_pdl_dependencies() {
    let e = PtxEmitter::new(
        PtxTarget::SM90,
        "dependent_pair",
        DirectLaunchAbi::new(1, 0),
    );
    e.begin_pdl_prologue().unwrap();
    e.ld_global_v2_u32_with_mode(e.load_buf_base(0), e.const_u32(0), AccessMode::Streaming);
    e.pdl_wait().unwrap();
    let err = e.try_finish().unwrap_err();
    assert!(err.contains("ld_global_v2_u32"), "{err}");
}

#[test]
fn ptx_access_mode_emits_evict_last_for_retain_hint_and_evict_first_for_streaming() {
    let retain_emitter = PtxEmitter::new(PtxArch::Sm120, "test_retain", DirectLaunchAbi::new(2, 0));
    let ptr = retain_emitter.load_buf_base(0);
    let zero = retain_emitter.const_u32(0);
    let v = retain_emitter.ld_global_v4_u32_with_mode(
        Window16B::verified(ptr, zero, "ptx_test"),
        AccessMode::RetainHint,
    );
    let s = retain_emitter.ld_global_u32_with_mode(
        ptr,
        retain_emitter.const_u32(16),
        AccessMode::RetainHint,
    );
    let sum = retain_emitter.add_u32(v[0], s);
    retain_emitter.st_global_u32(retain_emitter.load_buf_base(1), zero, sum);
    let retain_ptx = retain_emitter.finish();
    assert!(
        retain_ptx.contains("createpolicy.fractional.L2::evict_last.b64"),
        "RetainHint must emit L2::evict_last policy:\n{retain_ptx}"
    );
    assert!(
        retain_ptx.contains("ld.global.nc.L2::cache_hint.v4.u32"),
        "RetainHint v4 load must use L2::cache_hint:\n{retain_ptx}"
    );
    assert!(
        !retain_ptx.contains("L2::evict_first"),
        "RetainHint kernel must not emit L2::evict_first:\n{retain_ptx}"
    );

    let stream_emitter = PtxEmitter::new(PtxArch::Sm120, "test_stream", DirectLaunchAbi::new(2, 0));
    let ptr = stream_emitter.load_buf_base(0);
    let zero = stream_emitter.const_u32(0);
    let v = stream_emitter.ld_global_v4_u32_with_mode(
        Window16B::verified(ptr, zero, "ptx_test"),
        AccessMode::Streaming,
    );
    stream_emitter.st_global_u32(stream_emitter.load_buf_base(1), zero, v[0]);
    let stream_ptx = stream_emitter.finish();
    assert!(
        stream_ptx.contains("createpolicy.fractional.L2::evict_first.b64"),
        "Streaming must emit L2::evict_first policy:\n{stream_ptx}"
    );
    assert!(
        !stream_ptx.contains("L2::evict_last"),
        "Streaming kernel must not emit L2::evict_last:\n{stream_ptx}"
    );

    let default_emitter =
        PtxEmitter::new(PtxArch::Sm120, "test_default", DirectLaunchAbi::new(2, 0));
    let ptr = default_emitter.load_buf_base(0);
    let zero = default_emitter.const_u32(0);
    let v = default_emitter.ld_global_v4_u32_with_mode(
        Window16B::verified(ptr, zero, "ptx_test"),
        AccessMode::Default,
    );
    default_emitter.st_global_u32(default_emitter.load_buf_base(1), zero, v[0]);
    let default_ptx = default_emitter.finish();
    assert!(
        !default_ptx.contains("L2::evict_first") && !default_ptx.contains("L2::evict_last"),
        "Default access mode must not emit L2 eviction policy:\n{default_ptx}"
    );
}

#[test]
fn ptx_barrier_explicit_and_per_storage_coherence() {
    let e = PtxEmitter::new(
        PtxArch::Sm120,
        "ptx_barrier_and_coherence",
        DirectLaunchAbi::new(2, 0),
    );
    e.set_buffer_coherence(0, StorageCoherence::Awaited);
    e.set_buffer_coherence(1, StorageCoherence::DeviceLocal);

    let awaited_buf = e.load_buf_base(0);
    let weights_buf = e.load_buf_base(1);
    let z = e.const_u32(0);
    let _a = e.ld_global_v4_u32(Window16B::verified(awaited_buf, z, "ptx_test"), true);
    let _w = e.ld_global_v4_u32(Window16B::verified(weights_buf, z, "ptx_test"), true);

    e.barrier_explicit(
        ExecScope::Workgroup,
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::Shared,
    );
    e.barrier_explicit(
        ExecScope::Workgroup,
        MemScope::Device,
        MemOrder::AcqRel,
        MemDomain::Device,
    );
    e.barrier_explicit(
        ExecScope::Workgroup,
        MemScope::System,
        MemOrder::AcqRel,
        MemDomain::SharedAndDevice,
    );
    e.barrier_explicit(
        ExecScope::Subgroup,
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::Shared,
    );

    let module = e.finish_module();
    assert_eq!(
        module.barrier_sites,
        crate::BarrierSites {
            workgroup: 3,
            subgroup: 1,
            async_wait: 0
        }
    );
    let ptx = module.ptx;
    // Awaited buf 0 suppresses .nc read-only cache hint; DeviceLocal buf 1 keeps .nc streaming hint.
    assert!(
        ptx.contains("ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd0];"),
        "Awaited buffer must not emit .nc streaming load:\n{ptx}"
    );
    assert!(
        ptx.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32"),
        "DeviceLocal buffer must keep .nc streaming load:\n{ptx}"
    );
    assert!(ptx.contains("membar.gl;\n    bar.sync 0;"), "{ptx}");
    assert!(ptx.contains("membar.sys;\n    bar.sync 0;"), "{ptx}");
    assert!(ptx.contains("bar.warp.sync 0xffffffff;"), "{ptx}");
}

#[test]
fn ptx_mark_ptr_system_coherent_suppresses_nc_on_indirect_record_port_pointer() {
    let e = PtxEmitter::new(
        PtxArch::Sm120,
        "ptx_indirect_coherent_ptr",
        DirectLaunchAbi::new(1, 1),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let rec_ptr = e.load_param_u64(0);
    let dev_ptr = e.load_buf_base(0);
    assert!(!e.is_base_system_coherent(rec_ptr));
    assert!(!e.is_base_system_coherent(dev_ptr));

    e.mark_ptr_system_coherent(rec_ptr);
    assert!(e.is_base_system_coherent(rec_ptr));

    // Rebase and select/carry through alloc_u64 + assign_u64.
    let off = e.const_u64(64);
    let rebased = e.add_base_u64(rec_ptr, off);
    assert!(e.is_base_system_coherent(rebased));

    let cell = e.alloc_u64(e.const_u64(0));
    assert!(!e.is_base_system_coherent(cell));
    e.assign_u64(cell, rebased);
    assert!(e.is_base_system_coherent(cell));

    let z = e.const_u32(0);
    let _r = e.ld_global_v4_u32(Window16B::verified(cell, z, "ptx_test"), true);
    let _d = e.ld_global_v4_u32(Window16B::verified(dev_ptr, z, "ptx_test"), true);

    let ptx = e.finish();
    // Indirect coherent pointer must NOT use `.nc` or `.nc.L1::no_allocate`.
    assert!(
        ptx.contains(&format!(
            "ld.global.v4.u32 {{%r1, %r2, %r3, %r4}}, [%rd{}];",
            cell.0
        )),
        "mark_ptr_system_coherent indirect pointer must suppress .nc streaming load:\n{ptx}"
    );
    // DeviceLocal buffer must still keep `.nc.L1::no_allocate`.
    assert!(
        ptx.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32"),
        "DeviceLocal buffer must keep .nc streaming load:\n{ptx}"
    );
}

#[test]
fn ptx_emits_native_ld_shared_u32x4_separately_from_emulated() {
    let emitter = PtxEmitter::new(
        PtxTarget::SM86,
        "ptx_ld_shared_v4",
        DirectLaunchAbi::new(1, 0),
    );
    assert!(emitter.supports_native_ld_shared_u32x4());
    let smem = emitter.shared_alloc("buf", 16, 64);
    let _native = emitter
        .ld_shared_u32x4_native(smem)
        .expect("PTX supports native ld.shared.v4.u32");
    let _emulated = emitter.ld_shared_u32x4_emulated(smem);
    let module = emitter.try_finish_module().expect("valid PTX module");
    assert_eq!(
        module.ptx.matches("ld.shared.v4.u32").count(),
        1,
        "ld_shared_u32x4_native must emit 1 ld.shared.v4.u32:\n{}",
        module.ptx
    );
    assert_eq!(
        module.ptx.matches("ld.shared.u32").count(),
        4,
        "ld_shared_u32x4_emulated must emit 4 scalar ld.shared.u32:\n{}",
        module.ptx
    );
}

#[test]
fn mbarrier_wait_sites_are_distinct_from_cta_barriers() {
    let e = PtxEmitter::new(PtxTarget::SM90, "async_wait", DirectLaunchAbi::new(0, 0));
    let mbar = e.shared_alloc("mbar", 8, 8);
    e.mbarrier_init(mbar, 1).unwrap();
    e.mbarrier_arrive(mbar, e.elect_one_sync().unwrap())
        .unwrap();
    e.mbarrier_wait_parity(mbar, e.const_u32(0)).unwrap();
    let module = e.finish_module();
    assert_eq!(
        module.barrier_sites,
        crate::BarrierSites {
            workgroup: 0,
            subgroup: 0,
            async_wait: 1
        }
    );
    assert!(module.ptx.contains("mbarrier.try_wait.parity"));
}

#[test]
fn mbarrier_arrive_expect_tx_uses_release_below_ptx_8_6_and_relaxed_at_8_6_plus() {
    // On PTX 8.0–8.5 (including Hopper `sm_90` baseline 8.3), `.relaxed` is rejected
    // by `ptxas`, so `mbarrier_arrive_expect_tx` MUST emit `.release` and stay <= 8.5.
    for minor in [0u8, 3, 5] {
        let e = PtxEmitter::new(
            PtxTarget::SM90.with_driver_max_ptx(8, minor),
            "tma_release",
            DirectLaunchAbi::new(1, 0),
        );
        let mbar = e.shared_alloc("mbar", 8, 8);
        let p = e.elect_one_sync().expect("elect.sync on sm_90");
        e.mbarrier_arrive_expect_tx(mbar, 1024, p)
            .expect("mbarrier_arrive_expect_tx on PTX 8.0..=8.5");
        let m = e.try_finish_module().expect("valid PTX module");
        assert!(
            m.ptx
                .contains("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64"),
            "PTX 8.{minor} must emit .release:\n{}",
            m.ptx
        );
        assert!(
            !m.ptx.contains("mbarrier.arrive.expect_tx.relaxed"),
            "PTX 8.{minor} must NOT emit .relaxed:\n{}",
            m.ptx
        );
    }

    // On PTX 8.6+ (`sm_90` with driver 8.6, `sm_100` with 8.6, `sm_120` with 8.7),
    // `.relaxed` is emitted and `.version` is raised to >= 8.6.
    for target in [
        PtxTarget::SM90.with_driver_max_ptx(8, 6),
        PtxTarget::SM100.with_driver_max_ptx(8, 6),
        PtxTarget::SM120.with_driver_max_ptx(8, 7),
    ] {
        let e = PtxEmitter::new(target, "tma_relaxed", DirectLaunchAbi::new(1, 0));
        let mbar = e.shared_alloc("mbar", 8, 8);
        let p = e.elect_one_sync().expect("elect.sync");
        e.mbarrier_arrive_expect_tx(mbar, 1024, p)
            .expect("mbarrier_arrive_expect_tx on PTX 8.6+");
        let m = e.try_finish_module().expect("valid PTX module");
        assert!(
            m.ptx
                .contains("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64"),
            "target {target:?} must emit .relaxed:\n{}",
            m.ptx
        );
        assert!(
            m.ptx.contains(".version 8.6\n") || m.ptx.contains(".version 8.7\n"),
            "target {target:?} must emit .version >= 8.6:\n{}",
            m.ptx
        );
    }
}

#[test]
fn tma_sm90_emits_forward_compat_sm90_while_setmaxnreg_requires_a_suffix() {
    // Plain 1-CTA TMA + mbarrier emits forward-compatible `.target sm_90` (NO `a`).
    let e_tma = PtxEmitter::new(PtxTarget::SM90, "tma_only", DirectLaunchAbi::new(1, 0));
    let mbar = e_tma.shared_alloc("mbar", 8, 8);
    e_tma.mbarrier_init(mbar, 1).unwrap();
    e_tma.fence_proxy_async_shared_cta().unwrap();
    let m_tma = e_tma.try_finish_module().unwrap();
    assert!(m_tma.ptx.contains(".target sm_90\n"), "{}", m_tma.ptx);

    // Adding `setmaxnreg` raises `.target sm_90a` and switches `.maxntid` -> `.reqntid`.
    let e_reg = PtxEmitter::new(
        PtxTarget::SM90,
        "tma_setmaxnreg",
        DirectLaunchAbi::new(1, 0),
    );
    e_reg.set_kernel_meta(KernelMeta {
        block_threads: 256,
        min_ctas_per_sm: 0,
        required_min_ctas_per_sm: 0,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    e_reg.set_max_nreg_dec(40).unwrap();
    let m_reg = e_reg.try_finish_module().unwrap();
    assert!(m_reg.ptx.contains(".target sm_90a\n"), "{}", m_reg.ptx);
    assert!(m_reg.ptx.contains(".reqntid 256, 1, 1\n"), "{}", m_reg.ptx);
}

#[test]
fn ptx_atomic_syntax_symmetric_fences_and_active_warp_mask() {
    // 1. All 7 AtomicRmw ops across Workgroup/Device/System emit legal
    //    `atom.acq_rel.{cta,gpu,sys}.global.<op>.<type>` (never `atom.global.<scope>`).
    let e = PtxEmitter::new(PtxTarget::SM90, "ptx_atom_syntax", DirectLaunchAbi::new(1, 0));
    e.set_kernel_meta(KernelMeta {
        block_threads: 16,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let one = e.const_u32(1);
    for scope in [MemScope::Workgroup, MemScope::Device, MemScope::System] {
        let _ = e.atomic_rmw_u32(AtomicRmw::AddU32, scope, base, z, one, None).unwrap();
        let _ = e.atomic_rmw_u32(AtomicRmw::ExchU32, scope, base, z, one, None).unwrap();
        let _ = e.atomic_rmw_u32(AtomicRmw::CasU32, scope, base, z, one, Some(z)).unwrap();
        let _ = e.atomic_rmw_u32(AtomicRmw::MaxU32, scope, base, z, one, None).unwrap();
        let _ = e.atomic_rmw_u32(AtomicRmw::MinU32, scope, base, z, one, None).unwrap();
        let _ = e.atomic_rmw_u32(AtomicRmw::MaxS32, scope, base, z, one, None).unwrap();
        let _ = e.atomic_rmw_u32(AtomicRmw::MinS32, scope, base, z, one, None).unwrap();
    }

    // 2. Symmetric Device/System fences before AND after `bar.sync 0;` and `bar.warp.sync`.
    e.barrier_explicit(ExecScope::Workgroup, MemScope::Device, MemOrder::AcqRel, MemDomain::Device);
    e.barrier_explicit(ExecScope::Workgroup, MemScope::System, MemOrder::AcqRel, MemDomain::Device);
    e.barrier_explicit(ExecScope::Subgroup, MemScope::Subgroup, MemOrder::AcqRel, MemDomain::Shared);
    let _p_elect = e.elect_one_sync().expect("elect.sync in uniform CF");

    let m = e.try_finish_module().expect("valid PTX module");
    assert!(
        !m.ptx.contains("atom.global."),
        "PTX must never emit illegal `atom.global.<scope>`:\n{}",
        m.ptx
    );
    for expected in [
        "atom.acq_rel.cta.global.add.u32 ",
        "atom.acq_rel.gpu.global.exch.b32 ",
        "atom.acq_rel.sys.global.cas.b32 ",
        "atom.acq_rel.gpu.global.max.u32 ",
        "atom.acq_rel.gpu.global.min.u32 ",
        "atom.acq_rel.sys.global.max.s32 ",
        "atom.acq_rel.sys.global.min.s32 ",
    ] {
        assert!(m.ptx.contains(expected), "missing `{expected}`:\n{}", m.ptx);
    }
    assert_eq!(
        m.ptx.matches("membar.gl;").count(),
        2,
        "Device barrier must emit symmetric pre+post membar.gl:\n{}",
        m.ptx
    );
    assert_eq!(
        m.ptx.matches("membar.sys;").count(),
        2,
        "System barrier must emit symmetric pre+post membar.sys:\n{}",
        m.ptx
    );
    // block_threads = 16 -> active_warp_mask = 0x0000ffff (NOT 0xffffffff).
    assert!(
        m.ptx.contains("bar.warp.sync 0x0000ffff;"),
        "expected 16-lane active mask in bar.warp.sync:\n{}",
        m.ptx
    );
    assert!(
        m.ptx.contains("elect.sync _|"),
        "expected elect.sync:\n{}",
        m.ptx
    );
    assert!(
        m.ptx.contains(", 0x0000ffff;"),
        "expected 16-lane active mask in elect.sync:\n{}",
        m.ptx
    );
    assert!(
        !m.ptx.contains("0xffffffff"),
        "16-thread CTA must never hardcode 0xffffffff:\n{}",
        m.ptx
    );

    // 3. elect.sync inside Thread-divergent CF must fail closed.
    let bad = PtxEmitter::new(PtxTarget::SM90, "elect_divergent", DirectLaunchAbi::new(1, 0));
    bad.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let p_div = bad.cmp_u32(SimtCmp::Lt, bad.tid_x(), bad.const_u32(16));
    bad.if_else(
        p_div,
        |b| {
            let _ = b.elect_one_sync()?;
            Ok(())
        },
        |_| Ok(()),
    )
    .unwrap();
    let err = bad
        .try_finish_module()
        .expect_err("elect.sync in Thread-divergent CF must fail closed");
    assert!(
        err.contains("elect.sync"),
        "expected divergent elect.sync error, got: {err}"
    );
}
