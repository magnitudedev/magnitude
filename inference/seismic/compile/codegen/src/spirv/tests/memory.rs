use super::*;

#[test]
fn non_private_pointer_set_on_workgroup_and_bda_loads_and_stores() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "rt4_non_private_pointer",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let base = e.load_buf_base(0);
    let smem = e.shared_alloc("tile", 16, 64);
    let zero = e.const_u32(0);

    let g_u32 = e.ld_global_u32(base, zero, false);
    let g_f32 = e.ld_global_f32(base, e.const_u32(4));
    let g_v4 = e.ld_global_v4_u32(Window16B::verified(base, e.const_u32(16), "spirv_test"), true);

    e.st_shared_u32(smem, g_u32);
    e.st_shared_f32(e.add_u32(smem, e.const_u32(4)), g_f32);
    e.barrier();

    let s_u32 = e.ld_shared_u32(smem);
    let s_f32 = e.ld_shared_f32(e.add_u32(smem, e.const_u32(4)));
    let _s_u16 = e.ld_shared_u16(smem).expect("ld_shared_u16");

    e.st_global_u32(base, zero, e.add_u32(s_u32, g_v4[0]));
    e.st_global_f32(base, e.const_u32(4), s_f32);

    let module = e.finish();
    let insts = decode_words(&module.words);

    // Track pointer storage classes from OpTypePointer -> OpAccessChain / OpBitcast / OpConvertUToPtr.
    let mut ptr_type_sc: HashMap<u32, u32> = HashMap::new();
    let mut val_sc: HashMap<u32, u32> = HashMap::new();
    for inst in &insts {
        match inst.opcode {
            op::TYPE_POINTER => {
                ptr_type_sc.insert(inst.operands[0], inst.operands[1]);
            }
            op::VARIABLE => {
                val_sc.insert(inst.operands[1], inst.operands[2]);
            }
            op::ACCESS_CHAIN | op::CONVERT_U_TO_PTR => {
                if let Some(&sc_val) = ptr_type_sc.get(&inst.operands[0]) {
                    val_sc.insert(inst.operands[1], sc_val);
                }
            }
            _ => {}
        }
    }

    let mut wg_loads = 0usize;
    let mut wg_stores = 0usize;
    let mut bda_loads = 0usize;
    let mut bda_stores = 0usize;

    for inst in &insts {
        match inst.opcode {
            op::LOAD => {
                let ptr_id = inst.operands[2];
                let storage_class = val_sc.get(&ptr_id).copied();
                let mem_access = inst.operands.get(3).copied().unwrap_or(0);
                match storage_class {
                    Some(sc::WORKGROUP) => {
                        wg_loads += 1;
                        assert_ne!(
                            mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                            0,
                            "Workgroup OpLoad must set NonPrivatePointer (0x20), got 0x{mem_access:x}"
                        );
                    }
                    Some(sc::PHYSICAL_STORAGE_BUFFER) => {
                        bda_loads += 1;
                        assert_ne!(
                            mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                            0,
                            "PhysicalStorageBuffer OpLoad must set NonPrivatePointer (0x20), got 0x{mem_access:x}"
                        );
                    }
                    _ => {
                        assert_eq!(
                            mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                            0,
                            "non-shared/non-BDA OpLoad (sc={storage_class:?}) must not set NonPrivatePointer"
                        );
                    }
                }
            }
            op::STORE => {
                let ptr_id = inst.operands[0];
                let storage_class = val_sc.get(&ptr_id).copied();
                let mem_access = inst.operands.get(2).copied().unwrap_or(0);
                match storage_class {
                    Some(sc::WORKGROUP) => {
                        wg_stores += 1;
                        assert_ne!(
                            mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                            0,
                            "Workgroup OpStore must set NonPrivatePointer (0x20), got 0x{mem_access:x}"
                        );
                    }
                    Some(sc::PHYSICAL_STORAGE_BUFFER) => {
                        bda_stores += 1;
                        assert_ne!(
                            mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                            0,
                            "PhysicalStorageBuffer OpStore must set NonPrivatePointer (0x20), got 0x{mem_access:x}"
                        );
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    assert_eq!(wg_loads, 3, "expected 3 Workgroup OpLoads");
    assert_eq!(wg_stores, 2, "expected 2 Workgroup OpStores");
    // 1 BDA load for `load_buf_base(0)` from `arguments_addr` + 3 user global loads.
    assert_eq!(bda_loads, 4, "expected 4 PhysicalStorageBuffer OpLoads");
    assert_eq!(bda_stores, 2, "expected 2 PhysicalStorageBuffer OpStores");
}

#[test]
fn spirv_workgroup_barrier_scopes_to_global_stores() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spirv_wg_barrier_scope",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let smem = e.shared_alloc("s", 4, 256);
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    // 1. Explicit shared-memory-only barrier -> WORKGROUP_BARRIER.
    e.st_shared_u32(smem, z);
    e.barrier_shared();
    // 2. Full barrier (SharedAndDevice) -> VULKAN_BARRIER.
    let v = e.ld_global_u32(base, z, false);
    e.st_global_u32(base, z, v);
    e.barrier();
    // 3. Explicit shared-memory-only barrier -> WORKGROUP_BARRIER again.
    e.st_shared_u32(smem, v);
    e.barrier_shared();

    let module = e.finish();
    validate_with_spirv_val(&module);
    let bars = collect_control_barriers(&module);
    assert_eq!(
        bars,
        vec![
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
        ]
    );
}

#[test]
fn spirv_ld_global_u32_emits_single_load() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spirv_v2_u32_load",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let [lo, hi] = e.ld_global_v2_u32_with_mode(
        base,
        z,
        seismic_schedule::AccessMode::Streaming,
    );
    let sum = e.add_u32(lo, hi);
    e.st_global_u32(base, z, sum);

    let module = e.finish();
    let insts = decode_words(&module.words);
    let v2_type_id = insts
        .iter()
        .find(|i| i.opcode == op::TYPE_VECTOR && i.operands.len() == 3 && i.operands[2] == 2)
        .expect("must emit OpTypeVector u32 2")
        .operands[0];
    let v2_loads: Vec<_> = insts
        .iter()
        .filter(|i| i.opcode == op::LOAD && i.operands.first() == Some(&v2_type_id))
        .collect();
    assert_eq!(v2_loads.len(), 1, "must emit exactly one v2u32 OpLoad");
    assert_eq!(
        v2_loads[0].operands[3],
        MEM_ACCESS_ALIGNED | MEM_ACCESS_NONTEMPORAL | MEM_ACCESS_NON_PRIVATE_POINTER,
        "streaming v2u32 load must carry Aligned | NonTemporal | NonPrivatePointer"
    );
    assert_eq!(v2_loads[0].operands[4], 8, "v2u32 load must have 8-byte alignment");
}

/// mnnmhv #1 witness: under `OpMemoryModel PhysicalStorageBuffer64 Vulkan`,
/// subgroup and workgroup barriers after a `PhysicalStorageBuffer` store must
/// carry `MakeAvailable | MakeVisible` alongside `AcquireRelease | WorkgroupMemory | UniformMemory`
/// (and a subgroup barrier must NOT clear pending workgroup-wide visibility),
/// while subsequent pure-SMEM barriers stay scoped to `WorkgroupMemory`, and the
/// assembled SPIR-V module must pass `spirv-val --target-env vulkan1.3`.
#[test]
fn mnnmhv_1_spirv_barriers_carry_make_available_visible_and_pass_spirv_val() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "mnnmhv_1_vulkan_mem_model",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let v = e.ld_global_u32(base, z, false);
    e.st_global_u32(base, z, v);
    // Subgroup and workgroup full barriers emit VULKAN_BARRIER directly.
    SimtBuilder::subgroup_barrier(&e);
    e.barrier();
    // Explicit shared-only barriers emit WORKGROUP_BARRIER directly.
    e.barrier_explicit(
        ExecScope::Subgroup,
        MemScope::Subgroup,
        MemOrder::AcqRel,
        MemDomain::Shared,
    );
    e.barrier_shared();
    let module = e.finish();

    validate_with_spirv_val(&module);
    let bars = collect_control_barriers(&module);
    assert_eq!(
        bars,
        vec![
            (scope::SUBGROUP, scope::SUBGROUP, mem_sem::VULKAN_BARRIER),
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            (scope::SUBGROUP, scope::SUBGROUP, mem_sem::WORKGROUP_BARRIER),
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
        ]
    );
}

#[test]
fn spirv_barrier_scoping_handles_loops_nested_loops_and_branches() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spirv_barrier_cfg_scope",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let smem = e.shared_alloc("tile", 4, 256);
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let one = e.const_u32(1);
    let four = e.const_u32(4);

    // Case 1: Pure SMEM K-loop (`barrier_shared`) followed by epilogue global store.
    // Inner-loop shared barrier must stay WORKGROUP_BARRIER (no L0/L1 flush).
    e.for_loop_u32(z, four, one, None, |b, _| {
        let v = b.ld_global_u32(base, z, false);
        b.st_shared_u32(smem, v);
        b.barrier_shared();
        let _ = b.ld_shared_u32(smem);
        Ok(())
    })
    .unwrap();
    // Epilogue store after loop does NOT retroactively dirty the inner loop.
    e.st_global_u32(base, z, one);
    // Clear dirty state before Case 2.
    e.barrier();

    // Case 2: Loop-carried global store (barrier BEFORE st_global inside loop).
    // Backedge must retroactively upgrade barrier to VULKAN_BARRIER.
    e.for_loop_u32(z, four, one, None, |b, _| {
        b.barrier();
        b.st_global_u32(base, z, one);
        Ok(())
    })
    .unwrap();
    // Clear dirty state before Case 3.
    e.barrier();

    // Case 3: Nested loop where outer loop ends with st_global after inner SMEM loop.
    // Inner loop's barrier must be upgraded to VULKAN_BARRIER for the outer backedge.
    e.for_loop_u32(z, four, one, None, |b, _| {
        b.for_loop_u32(z, four, one, None, |b, _| {
            b.st_shared_u32(smem, one);
            b.barrier();
            Ok(())
        })?;
        b.st_global_u32(base, z, one);
        Ok(())
    })
    .unwrap();
    // Clear dirty state before Case 4.
    e.barrier();

    // Case 4: Branch where only `then` stores to global; post-merge barrier must be VULKAN_BARRIER.
    let pred = e.cmp_u32(SimtCmp::Eq, e.tid_x(), z);
    e.if_else(
        pred,
        |b| {
            b.st_global_u32(base, z, one);
            Ok(())
        },
        |_| Ok(()),
    )
    .unwrap();
    e.barrier();

    let module = e.finish();
    validate_with_spirv_val(&module);
    let bars = collect_control_barriers(&module);
    assert_eq!(
        bars,
        vec![
            // Case 1 inner loop: pure SMEM -> WORKGROUP_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
            // Case 1 post-epilogue clear -> VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            // Case 2 loop-carried -> upgraded to VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            // Case 2 post-loop clear -> VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            // Case 3 nested loop -> upgraded to VULKAN_BARRIER by outer backedge
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            // Case 3 post-outer clear -> VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            // Case 4 post-branch -> VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
        ]
    );
}

#[test]
fn mvpwnk_5_spirv_war_barrier_upgrades_to_vulkan_barrier() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "mvpwnk_5_war_barrier",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let smem = e.shared_alloc("s", 4, 256);
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let one = e.const_u32(1);
    let four = e.const_u32(4);

    // 1. Straight-line WAR: ld_global -> barrier() -> st_global MUST be VULKAN_BARRIER.
    let v = e.ld_global_u32(base, z, false);
    e.barrier();
    e.st_global_u32(base, z, v);

    // Clear dirty state.
    e.barrier();

    // 2. Explicit barrier_shared() between ld_global and st_global stays WORKGROUP_BARRIER.
    let v2 = e.ld_global_u32(base, z, false);
    e.st_shared_u32(smem, v2);
    e.barrier_shared();
    let s2 = e.ld_shared_u32(smem);
    e.st_global_u32(base, z, s2);

    // Clear dirty state.
    e.barrier();

    // 3. Loop-carried WAR: loop with ld_global -> barrier(), followed by post-loop st_global.
    e.for_loop_u32(z, four, one, None, |b, _| {
        let lv = b.ld_global_u32(base, z, false);
        b.st_shared_u32(smem, lv);
        b.barrier();
        Ok(())
    })
    .unwrap();
    e.st_global_u32(base, z, one);

    let module = e.finish();
    validate_with_spirv_val(&module);
    let bars = collect_control_barriers(&module);
    assert_eq!(
        bars,
        vec![
            // 1. Straight-line WAR -> upgraded to VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            // Clear after st_global -> VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            // 2. Explicit barrier_shared() -> stays WORKGROUP_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
            // Clear after st_global -> VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            // 3. Loop-carried WAR -> upgraded to VULKAN_BARRIER
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
        ]
    );
}

#[test]
fn spirv_barrier_explicit_emits_exact_vulkan_memory_model_scopes() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spirv_barrier_explicit",
        DirectLaunchAbi::new(0, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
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
        MemScope::Workgroup,
        MemOrder::AcqRel,
        MemDomain::SharedAndDevice,
    );
    e.barrier_explicit(
        ExecScope::Subgroup,
        MemScope::Subgroup,
        MemOrder::AcqRel,
        MemDomain::Shared,
    );
    e.barrier_explicit(
        ExecScope::Subgroup,
        MemScope::Subgroup,
        MemOrder::AcqRel,
        MemDomain::SharedAndDevice,
    );

    let module = e.finish();
    validate_with_spirv_val(&module);
    assert_eq!(module.barrier_sites, crate::BarrierSites { workgroup: 3, subgroup: 2, async_wait: 0 });
    let bars = collect_control_barriers(&module);
    assert_eq!(
        bars,
        vec![
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
            (scope::WORKGROUP, scope::DEVICE, mem_sem::DEVICE_BARRIER),
            (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            (scope::SUBGROUP, scope::SUBGROUP, mem_sem::WORKGROUP_BARRIER),
            (scope::SUBGROUP, scope::SUBGROUP, mem_sem::VULKAN_BARRIER),
        ]
    );
}

#[test]
fn spirv_coherence_strips_nontemporal_emits_volatile_and_passes_spirv_val() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spirv_coherence_modes",
        DirectLaunchAbi::new(3, 1),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    e.set_buffer_coherence(0, StorageCoherence::DeviceLocal);
    e.set_buffer_coherence(1, StorageCoherence::HostVisible);
    e.set_buffer_coherence(2, StorageCoherence::Awaited);

    let b_dev = e.load_buf_base(0);
    let b_host = e.load_buf_base(1);
    let b_wait = e.load_buf_base(2);
    let b_ind = e.load_param_u64(0);
    assert!(!e.is_base_system_coherent(b_dev));
    assert!(e.is_base_system_coherent(b_host));
    assert!(e.is_base_system_coherent(b_wait));
    assert!(!e.is_base_system_coherent(b_ind));
    e.mark_ptr_system_coherent(b_ind);
    assert!(e.is_base_system_coherent(b_ind));

    let z = e.const_u32(0);
    let v_dev = e.ld_global_u32_with_mode(b_dev, z, seismic_schedule::AccessMode::Streaming);
    let v_host = e.ld_global_u32_with_mode(b_host, z, seismic_schedule::AccessMode::Streaming);
    let v_wait = e.ld_global_u32_with_mode(b_wait, z, seismic_schedule::AccessMode::Streaming);
    let v_ind = e.ld_global_u32_with_mode(b_ind, z, seismic_schedule::AccessMode::Streaming);
    let sum = e.add_u32(e.add_u32(v_dev, v_host), e.add_u32(v_wait, v_ind));
    e.st_global_u32(b_dev, z, sum);

    let module = e.finish();
    validate_with_spirv_val(&module);
    let insts = decode_words(&module.words);
    let u32_ty = insts
        .iter()
        .find(|i| i.opcode == op::TYPE_INT && i.operands.len() == 3 && i.operands[1] == 32 && i.operands[2] == 0)
        .expect("u32 type")
        .operands[0];
    let u32_loads: Vec<u32> = insts
        .iter()
        .filter(|i| {
            i.opcode == op::LOAD
                && i.operands.first() == Some(&u32_ty)
                && i.operands.len() >= 4
        })
        .map(|i| i.operands[3])
        .collect();
    assert_eq!(
        u32_loads,
        vec![
            // DeviceLocal streaming keeps NonTemporal.
            MEM_ACCESS_ALIGNED | MEM_ACCESS_NONTEMPORAL | MEM_ACCESS_NON_PRIVATE_POINTER,
            // HostVisible streaming strips NonTemporal (without Volatile).
            MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
            // Awaited streaming strips NonTemporal and emits Volatile.
            MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
            // Indirect system-coherent pointer strips NonTemporal and emits Volatile.
            MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
        ]
    );
}

#[test]
fn spirv_atomic_rmw_emits_acq_rel_uniform_and_workgroup_semantics() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spv_atomic_acq_rel",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let one = e.const_u32(1);
    let a = e
        .atomic_rmw_u32(AtomicRmw::AddU32, MemScope::Device, base, z, one, None)
        .unwrap();
    let b = e
        .atomic_rmw_u32(AtomicRmw::CasU32, MemScope::Workgroup, base, z, a, Some(z))
        .unwrap();
    e.st_global_u32(base, z, b);

    let module = e.try_finish().expect("try_finish");
    validate_with_spirv_val(&module);
    let insts = decode_words(&module.words);
    let const_u32: HashMap<u32, u32> = insts
        .iter()
        .filter(|i| i.opcode == op::CONSTANT && i.operands.len() == 3)
        .map(|i| (i.operands[1], i.operands[2]))
        .collect();

    let add_inst = insts
        .iter()
        .find(|i| i.opcode == op::ATOMIC_I_ADD)
        .expect("OpAtomicIAdd");
    assert_eq!(const_u32[&add_inst.operands[3]], scope::DEVICE);
    assert_eq!(
        const_u32[&add_inst.operands[4]],
        mem_sem::ACQUIRE_RELEASE | mem_sem::UNIFORM_MEMORY
    );

    let cas_inst = insts
        .iter()
        .find(|i| i.opcode == op::ATOMIC_COMPARE_EXCHANGE)
        .expect("OpAtomicCompareExchange");
    assert_eq!(const_u32[&cas_inst.operands[3]], scope::WORKGROUP);
    assert_eq!(
        const_u32[&cas_inst.operands[4]],
        mem_sem::ACQUIRE_RELEASE | mem_sem::UNIFORM_MEMORY | mem_sem::WORKGROUP_MEMORY
    );
    assert_eq!(
        const_u32[&cas_inst.operands[5]],
        mem_sem::ACQUIRE | mem_sem::UNIFORM_MEMORY | mem_sem::WORKGROUP_MEMORY
    );
}
