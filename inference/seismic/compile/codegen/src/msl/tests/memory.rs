//! Memory operations, coherence and scope controls.

use super::*;
#[test]
fn vector_loads_name_temporaries_and_use_their_components() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "vector_loads",
        DirectLaunchAbi::new(1, 0),
    );
    let base = e.load_buf_base(0);
    let off = e.const_u32(0);
    let wide = e.ld_global_v4_u32(Window16B::verified(base, off, "msl_test"), true);
    let pair = e.ld_global_v2_u32_with_mode(base, off, seismic_schedule::AccessMode::Streaming);
    let next = e.ld_global_v2_u32_with_mode(base, off, seismic_schedule::AccessMode::Default);
    let msl = e.try_finish().unwrap();
    for (id, words) in [wide.as_slice(), pair.as_slice(), next.as_slice()]
        .iter()
        .enumerate()
    {
        let n = words.len();
        let name = format!("v{n}_{id}");
        assert!(
            msl.contains(&format!(
                "const uint{n} {name} = *reinterpret_cast<device const uint{n}*>(buf_0);"
            )),
            "{msl}"
        );
        for (word, component) in words.iter().zip("xyzw".chars()) {
            assert!(
                msl.contains(&format!("uint u32_{} = {name}.{component};", word.0)),
                "{msl}"
            );
        }
    }
}

#[test]
fn device_atomics_use_valid_msl32_seq_cst_coherent_device_and_strong_cas() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "rt5_msl32_atomics",
        DirectLaunchAbi::new(1, 0),
    );
    let base = e.load_buf_base(0);
    let off = e.const_u32(0);

    let loaded = e
        .load_acquire_u64(MemScope::Device, base, off)
        .expect("device load_acquire_u64");
    e.store_release_u64(MemScope::Device, base, off, loaded)
        .expect("device store_release_u64");
    let cmp = e.const_u32(1);
    let val = e.const_u32(2);
    let _old = e
        .atomic_rmw_u32(
            AtomicRmw::CasU32,
            MemScope::Device,
            base,
            off,
            val,
            Some(cmp),
        )
        .expect("device CasU32");

    let msl = e.try_finish().expect("try_finish");

    // Device-scope atomics must not emit system-scope casts or unsupported
    // 64-bit `atomic_ulong` load/store calls.
    assert!(
        !msl.contains("static_cast<thread_scope>"),
        "device-scope MSL must not emit static_cast<thread_scope>:\n{msl}"
    );
    assert!(
        !msl.contains("coherent(system)"),
        "device-scope MSL must not emit coherent(system):\n{msl}"
    );
    assert!(
        !msl.contains("atomic_ulong"),
        "MSL 3.2 rejects atomic_load/store_explicit on atomic_ulong:\n{msl}"
    );

    // Must emit volatile coherent(device) device ulong* acquire/release paired
    // with seq_cst device fence and coherent(device) buffer qualification.
    assert!(
        msl.contains("#pragma METAL internals : enable"),
        "expected METAL internals pragma for coherent(device) + seq_cst:\n{msl}"
    );
    assert!(
        msl.contains("coherent(device) device uint8_t* buf_0 [[buffer(0)]]"),
        "expected coherent(device) buffer qualification:\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<const volatile coherent(device) device ulong*>(buf_0)"),
        "expected volatile coherent(device) device ulong* acquire load:\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<volatile coherent(device) device ulong*>(buf_0) = u64_0;"),
        "expected volatile coherent(device) device ulong* release store:\n{msl}"
    );
    assert!(
        msl.contains(
            "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);"
        ),
        "expected seq_cst device-scope atomic_thread_fence:\n{msl}"
    );

    // Strong CAS retry loop on top of atomic_compare_exchange_weak_explicit,
    // preserving coherent(device) device qualifier on the atomic pointer cast.
    assert!(
            msl.contains("while (!atomic_compare_exchange_weak_explicit(reinterpret_cast<coherent(device) device atomic_uint*>(buf_0), &u32_"),
            "expected strong-CAS retry loop with coherent(device) device atomic_uint*:\n{msl}"
        );
    assert!(
        msl.contains("== u32_1) {}"),
        "expected strong-CAS loop to retry only on spurious failure (old == expected):\n{msl}"
    );
}

#[test]
fn system_scope_atomics_emit_coherent_system_and_air_scope_3() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "as22_system_scope",
        DirectLaunchAbi::new(2, 0),
    );
    let base = e.load_buf_base(0);
    let off = e.const_u32(0);
    let v32 = e.const_u32(7);

    let loaded = e
        .load_acquire_u64(MemScope::System, base, off)
        .expect("MemScope::System load_acquire_u64");
    e.store_release_u64(MemScope::System, base, off, loaded)
        .expect("MemScope::System store_release_u64");
    let _old = e
        .atomic_rmw_u32(AtomicRmw::AddU32, MemScope::System, base, off, v32, None)
        .expect("MemScope::System atomic_rmw_u32");

    // A buffer touched by both Device and System scopes must promote to coherent(system).
    let mixed = e.load_buf_base(1);
    let _ = e
        .load_acquire_u64(MemScope::Device, mixed, off)
        .expect("Device load on mixed buf");
    let _ = e
        .atomic_rmw_u32(AtomicRmw::ExchU32, MemScope::System, mixed, off, v32, None)
        .expect("System RMW on mixed buf");

    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("#pragma METAL internals : enable"),
        "expected METAL internals pragma for coherent(system):\n{msl}"
    );
    assert!(
        msl.contains("coherent(system) device uint8_t* buf_0 [[buffer(0)]]"),
        "expected coherent(system) parameter qualification on buf_0:\n{msl}"
    );
    assert!(
        msl.contains("coherent(system) device uint8_t* buf_1 [[buffer(1)]]"),
        "expected mixed Device+System buffer buf_1 to promote to coherent(system):\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<const volatile coherent(system) device ulong*>(buf_0)"),
        "expected volatile coherent(system) device ulong* acquire load:\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<volatile coherent(system) device ulong*>(buf_0) = u64_0;"),
        "expected volatile coherent(system) device ulong* release store:\n{msl}"
    );
    assert!(
            msl.contains("atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));"),
            "expected seq_cst AIR scope 3 atomic_thread_fence:\n{msl}"
        );
    assert!(
        !msl.contains("atomic_ulong"),
        "MSL 3.2 rejects atomic_load/store_explicit on atomic_ulong:\n{msl}"
    );
}

#[test]
fn as49_msl_system_coherent_emits_directly_before_release_fence() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "as49_direct_coherent",
        DirectLaunchAbi::new(2, 0),
    );
    e.set_buffer_coherence(0, StorageCoherence::Awaited);
    e.set_buffer_coherence(1, StorageCoherence::Awaited);
    let payload = e.load_buf_base(0);
    let slot = e.load_buf_base(1);
    let z = e.const_u32(0);
    // Emit payload load & store BEFORE any MemScope::System atomic.
    let v = e.ld_global_u32(payload, z, false);
    e.st_global_u32(payload, z, v);
    e.store_release_u64(MemScope::System, slot, z, e.const_u64(7))
        .expect("store_release_u64");
    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("*reinterpret_cast<const volatile coherent(system) device uint*>("),
        "AS-49: load before release fence must be emitted directly with const volatile coherent(system):\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<volatile coherent(system) device uint*>("),
        "AS-49: store before release fence must be emitted directly with volatile coherent(system):\n{msl}"
    );
    assert!(
        msl.contains("coherent(system) device uint8_t*"),
        "AS-49: buffer parameter must be qualified coherent(system):\n{msl}"
    );
}

#[test]
fn per_storage_coherence_keeps_device_local_buffers_cached_alongside_awaited() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "per_storage_coherence",
        DirectLaunchAbi::new(3, 0),
    );
    e.set_buffer_coherence(0, StorageCoherence::Awaited);
    e.set_buffer_coherence(1, StorageCoherence::DeviceLocal);
    e.set_buffer_coherence(2, StorageCoherence::HostVisible);

    let awaited_buf = e.load_buf_base(0);
    let weights_buf = e.load_buf_base(1);
    let host_buf = e.load_buf_base(2);
    let z = e.const_u32(0);

    let _slot = e
        .load_acquire_u64(MemScope::System, awaited_buf, z)
        .unwrap();
    let _w = e.ld_global_v4_u32(Window16B::verified(weights_buf, z, "msl_test"), true);
    let _h = e.ld_global_u32(host_buf, z, false);
    let msl = e.try_finish().expect("try_finish");

    // Awaited buffer 0 gets coherent(system) device uint8_t*.
    assert!(
        msl.contains("coherent(system) device uint8_t* buf_0 [[buffer(0)]]"),
        "awaited buf_0 must be coherent(system):\n{msl}"
    );
    // DeviceLocal weight buffer 1 MUST stay plain cached `device const uint8_t*`!
    assert!(
        msl.contains("device const uint8_t* buf_1 [[buffer(1)]]"),
        "DeviceLocal buf_1 must remain cached device const:\n{msl}"
    );
    assert!(
        !msl.contains("coherent(system) device const uint8_t* buf_1")
            && !msl.contains("coherent(system) device uint8_t* buf_1"),
        "DeviceLocal buf_1 must NOT be downgraded to coherent(system):\n{msl}"
    );
    // Load from DeviceLocal buf_1 must be plain cached `device const uint4*` (no volatile/coherent).
    assert!(
        msl.contains("*reinterpret_cast<device const uint4*>(buf_1)"),
        "DeviceLocal load from buf_1 must stay cached device const:\n{msl}"
    );
    // HostVisible read-only buffer 2 gets `coherent(system) device const uint8_t*` and non-volatile coherent load.
    assert!(
        msl.contains("coherent(system) device const uint8_t* buf_2 [[buffer(2)]]"),
        "HostVisible read-only buf_2 must be coherent(system) device const:\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<const coherent(system) device uint*>(buf_2)"),
        "HostVisible load from buf_2 must be const coherent(system) device:\n{msl}"
    );
}

#[test]
fn msl_barrier_explicit_emits_exact_single_scoped_barriers() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_barrier_explicit",
        DirectLaunchAbi::new(0, 0),
    );
    e.barrier_explicit(
        ExecScope::Workgroup,
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::Shared,
    );
    e.barrier_explicit(
        ExecScope::Workgroup,
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::Device,
    );
    e.barrier_explicit(
        ExecScope::Workgroup,
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::SharedAndDevice,
    );
    e.barrier_explicit(
        ExecScope::Subgroup,
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::Shared,
    );
    e.barrier_explicit(
        ExecScope::Subgroup,
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::SharedAndDevice,
    );
    let module = e.try_finish_module().expect("try_finish_module");
    assert_eq!(
        module.barrier_sites,
        crate::BarrierSites {
            workgroup: 3,
            subgroup: 2,
            async_wait: 0
        }
    );
    let msl = module.msl;
    assert!(
        msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"),
        "{msl}"
    );
    assert!(
        msl.contains("threadgroup_barrier(mem_flags::mem_device);"),
        "{msl}"
    );
    assert!(
        msl.contains("threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
        "SharedAndDevice must emit a single combined barrier:\n{msl}"
    );
    assert!(
        msl.contains("simdgroup_barrier(mem_flags::mem_threadgroup);"),
        "{msl}"
    );
    assert!(
        msl.contains("simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"),
        "Subgroup SharedAndDevice must emit a single combined barrier:\n{msl}"
    );
}

#[test]
fn msl_scalar_coherence_propagates_across_select_u64_and_distinguishes_host_visible_vs_awaited() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_select_u64_coherence",
        DirectLaunchAbi::new(3, 1),
    );
    e.set_buffer_coherence(0, StorageCoherence::DeviceLocal);
    e.set_buffer_coherence(1, StorageCoherence::HostVisible);
    e.set_buffer_coherence(2, StorageCoherence::Awaited);

    let b_dev = e.load_buf_base(0);
    let b_host = e.load_buf_base(1);
    let b_wait = e.load_buf_base(2);
    let pred = e.cmp_u32(SimtCmp::Eq, e.const_u32(1), e.const_u32(1));
    let z = e.const_u32(0);

    // 1. select_u64 pattern (alloc_u64 + if_else assign_u64) between DeviceLocal and HostVisible:
    //    must promote to HostVisible (`const coherent(system) device uint*`), NOT volatile!
    let sel_host = e.alloc_u64(b_dev);
    e.if_else(
        pred,
        |b| {
            b.assign_u64(sel_host, b_host);
            Ok(())
        },
        |_| Ok(()),
    )
    .unwrap();
    assert!(e.is_base_system_coherent(sel_host));
    let v_host = e.ld_global_u32(sel_host, z, false);

    // 2. select_u64 pattern on a dynamically loaded scalar pointer marked via mark_ptr_system_coherent:
    //    must promote to Awaited (`const volatile coherent(system) device uint*`).
    let raw_ptr = e.load_param_u64(0);
    e.mark_ptr_system_coherent(raw_ptr);
    let sel_scalar = e.alloc_u64(e.const_u64(0));
    e.if_else(
        pred,
        |b| {
            b.assign_u64(sel_scalar, raw_ptr);
            Ok(())
        },
        |_| Ok(()),
    )
    .unwrap();
    assert!(e.is_base_system_coherent(sel_scalar));
    let v_scalar = e.ld_global_u32(sel_scalar, z, false);

    // 3. Awaited buffer carried through alloc_u64 stays Awaited (`volatile coherent(system)`).
    let carried_wait = e.alloc_u64(b_wait);
    assert!(e.is_base_system_coherent(carried_wait));
    let v_wait = e.ld_global_u32(carried_wait, z, false);

    let sum = e.add_u32(e.add_u32(v_host, v_scalar), v_wait);
    e.st_global_u32(b_dev, z, sum);

    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("*reinterpret_cast<const coherent(system) device uint*>(ptr_0)"),
        "HostVisible select_u64 pointer must emit non-volatile coherent(system):\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<const volatile coherent(system) device uint*>(u64_2)"),
        "Awaited scalar select_u64 pointer must emit volatile coherent(system):\n{msl}"
    );
    assert!(
        msl.contains("*reinterpret_cast<const volatile coherent(system) device uint*>(ptr_1)"),
        "Awaited carried buffer pointer must emit volatile coherent(system):\n{msl}"
    );
}

#[test]
fn m1_atomic_rmw_u32_preserves_coherent_qualifiers_and_system_fence() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "m1_atomic_rmw_coherence",
        DirectLaunchAbi::new(2, 0),
    );
    let dev_buf = e.load_buf_base(0);
    let sys_buf = e.load_buf_base(1);
    let off = e.const_u32(0);
    let v = e.const_u32(3);
    let cmp = e.const_u32(1);

    let _ = e
        .atomic_rmw_u32(AtomicRmw::AddU32, MemScope::Device, dev_buf, off, v, None)
        .unwrap();
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MaxS32, MemScope::Device, dev_buf, off, v, None)
        .unwrap();
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MinS32, MemScope::Device, dev_buf, off, v, None)
        .unwrap();

    let _ = e
        .atomic_rmw_u32(AtomicRmw::AddU32, MemScope::System, sys_buf, off, v, None)
        .unwrap();
    let _ = e
        .atomic_rmw_u32(AtomicRmw::ExchU32, MemScope::System, sys_buf, off, v, None)
        .unwrap();
    let _ = e
        .atomic_rmw_u32(
            AtomicRmw::CasU32,
            MemScope::System,
            sys_buf,
            off,
            v,
            Some(cmp),
        )
        .unwrap();
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MaxU32, MemScope::System, sys_buf, off, v, None)
        .unwrap();
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MinU32, MemScope::System, sys_buf, off, v, None)
        .unwrap();
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MaxS32, MemScope::System, sys_buf, off, v, None)
        .unwrap();
    let _ = e
        .atomic_rmw_u32(AtomicRmw::MinS32, MemScope::System, sys_buf, off, v, None)
        .unwrap();

    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("reinterpret_cast<coherent(device) device atomic_uint*>(buf_0)"),
        "Device RMW must preserve coherent(device) on atomic_uint*:\n{msl}"
    );
    assert!(
        msl.contains("reinterpret_cast<coherent(device) device atomic_int*>(buf_0)"),
        "Device signed RMW must preserve coherent(device) on atomic_int*:\n{msl}"
    );
    assert!(
        msl.contains("reinterpret_cast<coherent(system) device atomic_uint*>(buf_1)"),
        "System RMW must preserve coherent(system) on atomic_uint*:\n{msl}"
    );
    assert!(
        msl.contains("reinterpret_cast<coherent(system) device atomic_int*>(buf_1)"),
        "System signed RMW must preserve coherent(system) on atomic_int*:\n{msl}"
    );
    assert!(
        !msl.contains("reinterpret_cast<device atomic_uint*>")
            && !msl.contains("reinterpret_cast<device atomic_int*>"),
        "Device/System RMW must never strip coherent(...) qualifiers:\n{msl}"
    );
    let dev_fence =
        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);";
    assert!(
        msl.matches(dev_fence).count() >= 6,
        "Expected leading and trailing device-scope fences for all 3 MemScope::Device RMWs:\n{msl}"
    );
    let sys_fence = "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));";
    assert!(
        msl.matches(sys_fence).count() >= 14,
        "Expected leading and trailing system-scope fences for all 7 MemScope::System RMWs:\n{msl}"
    );
}

#[test]
fn workgroup_atomic_rmw_u32_emits_pre_and_post_threadgroup_fences() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "wg_atomic_rmw_fences",
        DirectLaunchAbi::new(1, 0),
    );
    let buf = e.load_buf_base(0);
    let off = e.const_u32(0);
    let v = e.const_u32(1);
    let _ = e
        .atomic_rmw_u32(AtomicRmw::AddU32, MemScope::Workgroup, buf, off, v, None)
        .unwrap();
    let msl = e.try_finish().expect("try_finish");
    let wg_fence =
        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);";
    assert_eq!(
        msl.matches(wg_fence).count(),
        2,
        "Workgroup atomic_rmw_u32 must emit pre and post threadgroup-scope fences:\n{msl}"
    );
}

#[test]
fn msl_symmetric_device_system_barrier_fences_and_max_smem_align() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_sym_fences_and_align",
        DirectLaunchAbi::new(1, 0),
    );
    let _s = e.shared_alloc("tile64", 64, 256);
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
        MemDomain::Device,
    );
    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("alignas(64) threadgroup uint8_t smem_arena["),
        "smem_arena must emit max requested alignment alignas(64):\n{msl}"
    );
    let dev_fence =
        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);";
    let sys_fence =
        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));";
    assert_eq!(
        msl.matches(dev_fence).count(),
        2,
        "MemScope::Device barrier must emit symmetric pre+post device fences:\n{msl}"
    );
    assert_eq!(
        msl.matches(sys_fence).count(),
        2,
        "MemScope::System barrier must emit symmetric pre+post system fences:\n{msl}"
    );
}
