use super::*;

#[test]
fn spirv_shifts_mask_count_mod_32() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spirv_shift_mask",
        DirectLaunchAbi::new(1, 2),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let a = e.load_param_u32(0);
    let sh = e.load_param_u32(1);
    let l = e.shl_u32(a, sh);
    let r = e.shr_u32(l, sh);
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    e.st_global_u32(base, z, r);

    let module = e.finish();
    let insts = decode_words(&module.words);
    let bit_and_count = insts.iter().filter(|i| i.opcode == op::BITWISE_AND).count();
    let shl_count = insts
        .iter()
        .filter(|i| i.opcode == op::SHIFT_LEFT_LOGICAL)
        .count();
    let shr_count = insts
        .iter()
        .filter(|i| i.opcode == op::SHIFT_RIGHT_LOGICAL)
        .count();
    assert!(
        bit_and_count >= 2 && shl_count >= 1 && shr_count >= 1,
        "SPIR-V shl_u32/shr_u32 must mask shift count with OpBitwiseAnd 31 before shifting"
    );
}

fn integer(inst: &DecodedInst, value: impl Fn(u32) -> u32) -> u32 {
    let a = &inst.operands;
    let x = value(a[2]);
    let y = value(a[3]);
    match inst.opcode {
        op::I_ADD => x.wrapping_add(y),
        op::I_SUB => x.wrapping_sub(y),
        op::I_MUL => x.wrapping_mul(y),
        op::BITWISE_AND => x & y,
        op::BITWISE_OR => x | y,
        op::BITWISE_XOR => x ^ y,
        op::SHIFT_LEFT_LOGICAL => x << y,
        op::SHIFT_RIGHT_LOGICAL => x >> y,
        op::I_EQUAL => u32::from(x == y),
        op::I_NOT_EQUAL => u32::from(x != y),
        op::U_GREATER_THAN => u32::from(x > y),
        op::U_GREATER_THAN_EQUAL => u32::from(x >= y),
        op::U_LESS_THAN => u32::from(x < y),
        op::U_LESS_THAN_EQUAL => u32::from(x <= y),
        op::SELECT => if x != 0 { y } else { value(a[4]) },
        opcode => panic!("unexpected word opcode {opcode}"),
    }
}

#[test]
fn exact_word_functions_share_code_and_preserve_payloads() {
    use seismic_lang::intrinsics::MathOp;
    use seismic_lang::reference_math::{ReferenceScalar, ScalarOp, evaluate, scalar_recipe};
    use seismic_lang::syntax::ast::BinaryOp;
    use seismic_lang::types::DType;

    // Decode only the straight-line integer operations permitted inside
    // a word function. A capture of any caller-local ID fails the lookup.
    fn execute(insts: &[DecodedInst], function: u32, args: &[u32]) -> u32 {
        let mut values = HashMap::new();
        let mut args = args.iter();
        let mut active = false;
        for inst in insts {
            let a = &inst.operands;
            match inst.opcode {
                op::CONSTANT if a.len() == 3 => { values.insert(a[1], a[2]); }
                op::FUNCTION => active = a[1] == function,
                _ if !active => continue,
                op::LABEL => {}
                op::FUNCTION_PARAMETER => { values.insert(a[1], *args.next().unwrap()); }
                op::RETURN_VALUE => {
                    assert!(args.next().is_none());
                    return values[&a[0]];
                }
                _ => {
                    let z = integer(inst, |id| values[&id]);
                    values.insert(a[1], z);
                }
            }
        }
        panic!("missing return from {function}")
    }

    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(), "exact_words", DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    e.set_exact_math(true);
    let out = e.load_buf_base(0);
    let add = scalar_recipe(ScalarOp::Binary(BinaryOp::Add), &[DType::F32; 2]);
    let sqrt = scalar_recipe(ScalarOp::Math(MathOp::Sqrt), &[DType::F32]);
    let fma = scalar_recipe(ScalarOp::Math(MathOp::Fma), &[DType::F32; 3]);
    let one = e.const_u32(1.0f32.to_bits());
    let slot = e.alloc_u32(one);
    // First encounter in a nested scope, then call with mutable arguments.
    e.if_else(e.cmp_u32(SimtCmp::Eq, e.tid_x(), e.const_u32(0)), |e| {
        let v = e.emit_word_recipe(&add, &[one, one])?;
        e.assign_u32(slot, v);
        Ok(())
    }, |_| Ok(())).unwrap();
    let mut v = slot;
    for _ in 1..64 {
        v = e.emit_word_recipe(&add, &[v, one]).unwrap();
    }
    let r = e.emit_word_recipe(&sqrt, &[v]).unwrap();
    let z = e.emit_word_recipe(&fma, &[r, v, one]).unwrap();
    e.st_global_u32(out, e.mul_u32(e.tid_x(), e.const_u32(4)), z);
    let module = e.finish();
    validate_with_spirv_val(&module);
    let insts = decode_words(&module.words);
    assert_eq!(insts.iter().filter(|i| i.opcode == op::FUNCTION).count(), 4);
    let calls: Vec<_> = insts.iter().filter(|i| i.opcode == op::FUNCTION_CALL).collect();
    assert_eq!(calls.len(), 66);
    assert!(calls[..64].iter().all(|i| i.operands[2] == calls[0].operands[2]));
    for (call, recipe, n) in [(calls[0], add, 2), (calls[64], sqrt, 1), (calls[65], fma, 3)] {
        assert_eq!(call.operands.len(), n + 3);
        for bits in [
            [0x3f80_0001, 0x3f7f_fffe, 0xbf80_0000],
            [0x0000_0001, 0x3f80_0000, 0x8000_0000],
            [0x8000_0000, 0x8000_0000, 0x8000_0000],
            [0x7f80_0001, 0xff80_0000, 0],
        ] {
            let inputs = bits.map(ReferenceScalar::F32);
            let expected = evaluate(&recipe, &inputs[..n]).unwrap().bits() as u32;
            assert_eq!(execute(&insts, call.operands[2], &bits[..n]), expected);
        }
    }
}

#[test]
fn set_exact_math_emits_no_contraction_decorations_and_validates() {
    let count_no_contraction = |exact: bool| -> usize {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "exact_math_spv",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        e.set_exact_math(exact);
        let out = e.load_buf_base(0);
        let x = e.const_f32(1.5);
        let y = e.const_f32(2.0);
        let a = e.add_f32(x, y);
        let b = e.mul_f32(a, y);
        let c = e.fma_f32(a, b, x);
        let d = e.exp_f32(c);
        let f = e.rsqrt_f32(d);
        let g = e.div_f32(f, y);
        e.st_global_f32(out, e.const_u32(0), g);
        let module = e.finish();
        validate_with_spirv_val(&module);
        decode_words(&module.words)
            .iter()
            .filter(|i| {
                i.opcode == op::DECORATE
                    && i.operands.len() == 2
                    && i.operands[1] == dec::NO_CONTRACTION
            })
            .count()
    };

    assert_eq!(
        count_no_contraction(false),
        0,
        "Standard mode must not emit OpDecorate NoContraction"
    );
    assert!(
        count_no_contraction(true) >= 6,
        "Exact mode must emit OpDecorate NoContraction on f32 arithmetic and transcendentals"
    );
}

#[test]
fn spirv_constant_shift_folds_mask() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "const_shift_spv",
        DirectLaunchAbi::new(1, 0),
    );
    let meta = KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    };
    e.set_kernel_meta(meta);
    let out = e.load_buf_base(0);
    let z = e.const_u32(0);
    let x = e.ld_global_u32(out, z, false);
    let c4 = e.const_u32(4);
    let c36 = e.const_u32(36); // folds mod 32 -> 4
    let a = e.shl_u32(x, c4);
    let b = e.shr_u32(a, c36);
    let c = e.shr_i32(b, c4);
    e.st_global_u32(out, z, c);
    let module = e.finish();
    validate_with_spirv_val(&module);
    let bitwise_ands = decode_words(&module.words)
        .iter()
        .filter(|i| i.opcode == op::BITWISE_AND)
        .count();
    assert_eq!(
        bitwise_ands, 0,
        "constant shifts must not emit OpBitwiseAnd mask"
    );

    // Dynamic shift still emits OpBitwiseAnd mask.
    let e_dyn = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "dyn_shift_spv",
        DirectLaunchAbi::new(1, 0),
    );
    e_dyn.set_kernel_meta(meta);
    let out2 = e_dyn.load_buf_base(0);
    let x2 = e_dyn.ld_global_u32(out2, e_dyn.const_u32(0), false);
    let dyn_sh = e_dyn.tid_x();
    let d = e_dyn.shr_u32(x2, dyn_sh);
    e_dyn.st_global_u32(out2, e_dyn.const_u32(0), d);
    let mod_dyn = e_dyn.finish();
    validate_with_spirv_val(&mod_dyn);
    let dyn_ands = decode_words(&mod_dyn.words)
        .iter()
        .filter(|i| i.opcode == op::BITWISE_AND)
        .count();
    assert_eq!(dyn_ands, 1, "dynamic shift must still mask with OpBitwiseAnd");
}

#[test]
fn spirv_sin_cos_emits_cody_waite_two_pi_reduction_and_validates() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "cody_waite_trig_spv",
        DirectLaunchAbi::new(1, 0),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let out = e.load_buf_base(0);
    let x = e.const_f32(131_072.0);
    let s = e.sin_f32(x);
    let c = e.cos_f32(x);
    let sum = e.add_f32(s, c);
    e.st_global_f32(out, e.const_u32(0), sum);
    let module = e.finish();
    validate_with_spirv_val(&module);

    let ext_ops: Vec<u32> = decode_words(&module.words)
        .iter()
        .filter(|i| i.opcode == op::EXT_INST && i.operands.len() >= 4)
        .map(|i| i.operands[3])
        .collect();
    assert_eq!(
        ext_ops,
        vec![
            glsl::F_ABS,
            glsl::ROUND_EVEN,
            glsl::FMA,
            glsl::FMA,
            glsl::SIN,
            glsl::F_ABS,
            glsl::ROUND_EVEN,
            glsl::FMA,
            glsl::FMA,
            glsl::COS,
        ],
        "sin_f32 and cos_f32 must each emit guarded 2-part FMA Cody-Waite 2*pi reduction before GLSL Sin/Cos"
    );
    let decoded = decode_words(&module.words);
    assert!(
        decoded.iter().any(|i| i.opcode == 188),
        "Cody-Waite fast path must guard |x| <= 524288.0 via Khronos OpFOrdLessThanEqual (188)"
    );
    assert!(
        decoded.iter().any(|i| i.opcode == op::SELECT),
        "Cody-Waite fast path must select between reduced and raw x via OpSelect"
    );
}

#[test]
fn spirv_supports_signed_dp4a_and_q8_0_subwarp_decode_emits_valid_sdot() {
    use crate::lower::{lower_scheduled_kernel, make_dynamic_k_kernel, QuantAccumulationAdmission};
    use seismic_lang::registry::dense;
    use seismic_lang::types::DType;
    use seismic_operand::recipe::{
        PackedDotSignMode, PackedDotSpec, StorageCapabilities, SubgroupContract, SubgroupOps,
    };
    use seismic_operand::{
        DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
        MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, OperandFormat, PhysicalIdentity,
    };
    use seismic_schedule::{verify_artifact, ScheduleProgramOptions};

    // 1. Direct SimtBuilder::supports_signed_dp4a() capability gating.
    let e_v13 = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "cap_v13",
        DirectLaunchAbi::new(1, 0),
    );
    assert!(
        e_v13.supports_signed_dp4a(),
        "Vulkan 1.3 target with DOT_4X8 + SUBGROUP_SHUFFLE must advertise supports_signed_dp4a()"
    );

    let e_v13_cm = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3_coop_mat(),
        "cap_v13_cm",
        DirectLaunchAbi::new(1, 0),
    );
    assert!(e_v13_cm.supports_signed_dp4a());

    let e_v12 = SpirvEmitter::new(
        SpirvTarget::vulkan_1_2(),
        "cap_v12",
        DirectLaunchAbi::new(1, 0),
    );
    assert!(
        !e_v12.supports_signed_dp4a(),
        "Vulkan 1.2 baseline without DOT_4X8 must NOT advertise supports_signed_dp4a()"
    );

    let e_no_dot = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3()
            .with_caps(SpirvCapFlags::VULKAN_1_3_BASELINE.without(SpirvCapFlags::DOT_4X8)),
        "cap_no_dot",
        DirectLaunchAbi::new(1, 0),
    );
    assert!(!e_no_dot.supports_signed_dp4a());

    let e_no_shfl = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3().with_caps(
            SpirvCapFlags::VULKAN_1_3_BASELINE.without(SpirvCapFlags::SUBGROUP_SHUFFLE),
        ),
        "cap_no_shfl",
        DirectLaunchAbi::new(1, 0),
    );
    assert!(!e_no_shfl.supports_signed_dp4a());

    // 2. End-to-end Q8_0 subwarp decode (M=1) on Vulkan 1.3 with DOT_4X8:
    //    must lower through the dp4a fast path, emit OpSDot + capabilities +
    //    SPV_KHR_integer_dot_product, and pass spirv-val.
    let precision = seismic_lang::precision::PrecisionContract::relative_rms(0.02).unwrap();
    assert!(precision.allows_i8_activation_quant());
    let input = crate::contraction::linear(
        ["1", "128", "256"], dense(DType::F32),
        OperandFormat::from_registry_name("gguf_q8_0").expect("gguf_q8_0").repr(),
        dense(DType::F32), precision.clone(),
    );
    let device = DeviceSpec::try_new(
        PhysicalIdentity::Registry(2),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: Vec::new(),
            packed_dots: vec![PackedDotSpec {
                lanes_per_acc: 4,
                input_bits: 8,
                intermediate_bits: 32,
                acc_bits: 32,
                saturates_intermediate: false,
                saturates_acc: false,
                packed_4x8_input: true,
                hardware_accelerated: true,
                sign_modes: vec![PackedDotSignMode::SignedSigned],
            }],
            storage: StorageCapabilities {
                storage_buffer_16bit: true,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: true,
                buffer_device_address: true,
                shader_int64: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: true,
                ..StorageCapabilities::default()
            },
            float_controls: FloatControlCapabilities::default(),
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
            max_smem_bytes_per_cta: 65_536,
            max_static_smem_bytes_per_cta: 65_536,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 256,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 16,
            supports_in_dispatch_host_poll: false,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: Some(65_536),
                    shared_pool_id: None,
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    shared_pool_id: None,
                },
            ],
            shared_pools: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..64).collect(),
        },
    )
    .expect("valid Vulkan 1.3 DeviceSpec");

    let options = ScheduleProgramOptions::for_device(&device).with_row_range(1..2);
    let (artifact, _, _, _) =
        seismic_runtime::execution::compile::inspect_program(&input, &device, &options)
            .expect("compile Vulkan decode");
    verify_artifact(&artifact).expect("verify");

    // Scheduling is free to choose another implementation. Exercise the same
    // contiguous four-row subwarp plan as the PTX instruction audit.
    let (kernel, mut ctx, _) = make_dynamic_k_kernel("gguf_q8_0", DType::F32, 128, Some(4));
    ctx.policy = ctx.policy.with_precision(precision)
        .with_quant_accum_admission(QuantAccumulationAdmission::QuantizedActI8);

    // With DOT_4X8 enabled: emits OpSDot + required capability/extension and validates.
    let target_dot = SpirvTarget::from_device_spec(&device).expect("SpirvTarget");
    let emitter_dot =
        SpirvEmitter::new(target_dot, "vk_q8_0_subwarp_dp4a", ctx.direct_launch_abi());
    assert!(emitter_dot.supports_signed_dp4a());
    lower_scheduled_kernel(&emitter_dot, &kernel, &ctx).expect("lower q8_0 with DOT_4X8");
    let mod_dot = emitter_dot.try_finish().expect("try_finish DOT_4X8");
    let insts_dot = decode_words(&mod_dot.words);
    let sdot_count = insts_dot.iter().filter(|i| i.opcode == op::S_DOT).count();
    assert!(
        sdot_count >= 1,
        "Q8_0 subwarp decode with DOT_4X8 must emit OpSDot, got {sdot_count}"
    );
    assert!(
        insts_dot
            .iter()
            .any(|i| i.opcode == op::CAPABILITY && i.operands == [cap::DOT_PRODUCT]),
        "OpSDot module must declare OpCapability DotProduct"
    );
    assert!(
        insts_dot.iter().any(|i| {
            i.opcode == op::CAPABILITY && i.operands == [cap::DOT_PRODUCT_INPUT_4X8_BIT_PACKED]
        }),
        "OpSDot module must declare OpCapability DotProductInput4x8BitPacked"
    );
    assert!(
        has_extension(&insts_dot, "SPV_KHR_integer_dot_product"),
        "OpSDot module must declare SPV_KHR_integer_dot_product"
    );
    validate_with_spirv_val(&mod_dot);

    // With DOT_4X8 absent: falls back cleanly without OpSDot and still validates.
    let emitter_no_dot = SpirvEmitter::new(
        target_dot.with_caps(target_dot.caps.without(SpirvCapFlags::DOT_4X8)),
        "vk_q8_0_no_dp4a",
        ctx.direct_launch_abi(),
    );
    assert!(!emitter_no_dot.supports_signed_dp4a());
    lower_scheduled_kernel(&emitter_no_dot, &kernel, &ctx).expect("lower q8_0 without DOT_4X8");
    let mod_no_dot = emitter_no_dot.try_finish().expect("try_finish no DOT_4X8");
    let insts_no_dot = decode_words(&mod_no_dot.words);
    assert_eq!(
        insts_no_dot.iter().filter(|i| i.opcode == op::S_DOT).count(),
        0,
        "without DOT_4X8, Q8_0 decode must not emit OpSDot"
    );
    validate_with_spirv_val(&mod_no_dot);
}

#[test]
fn half_conversion_without_float16_matches_binary16_bits() {
    use seismic_lang::narrow_float::{f16_bits, f16_to_f32};
    let baseline = SpirvTarget::vulkan_1_2();
    let target = baseline.with_caps(baseline.caps.without(SpirvCapFlags::FLOAT16));
    let e = SpirvEmitter::new(target, "half_bits", DirectLaunchAbi::new(1, 0));
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let lo = e.const_f32(1.25);
    let hi = e.const_f32(-2.5);
    let scalar = e.cvt_f32_to_f16(lo);
    let pair = e.pack_f32x2_to_f16x2_u32(lo, hi).unwrap();
    let canonical = crate::half::encode(&e, lo, crate::half::Nan::Canonical);
    let _ = e.cvt_f16_to_f32(scalar);
    let _ = e.unpack_f16x2_to_f32(pair);
    let module = e.finish();
    validate_with_spirv_val(&module);
    let insts = decode_words(&module.words);
    assert!(!insts.iter().any(|i|
        (i.opcode == op::CAPABILITY && i.operands[0] == cap::FLOAT16)
        || (i.opcode == op::TYPE_FLOAT && i.operands[1] == 16)
        || matches!(i.opcode, op::F_CONVERT | op::BRANCH_CONDITIONAL)));
    assert_eq!(insts.iter().filter(|i| i.opcode == op::EXT_INST
        && i.operands[3] == glsl::UNPACK_HALF2X16).count(), 2);
    assert_eq!(insts.iter().filter(|i| i.opcode == op::COMPOSITE_EXTRACT)
        .map(|i| i.operands[3]).collect::<Vec<_>>(), [0, 0, 1]);

    // Replay the actual emitted integer instructions with varying SSA inputs.
    let id = |r| match r {
        SpirvRef::Ssa(x) => x as usize,
        SpirvRef::Var(_) => panic!("expected SSA"),
    };
    let mut values = vec![0u32; module.words[3] as usize];
    for i in &insts {
        if i.opcode == op::CONSTANT && i.operands.len() == 3 {
            values[i.operands[1] as usize] = i.operands[2];
        }
    }
    let start = insts.iter().position(|i| i.opcode == op::BITCAST).unwrap();
    let end = insts.iter().position(|i| i.opcode == op::BITWISE_OR
        && i.operands[1] as usize == id(canonical.0)).unwrap();
    let mut check = |bits: u32| {
        let other = bits ^ 0x8000_0000;
        values[id(lo.0)] = bits;
        values[id(hi.0)] = other;
        for i in &insts[start..=end] {
            let a = &i.operands;
            let val = |x: u32| values[x as usize];
            let z = match i.opcode {
                op::BITCAST => val(a[2]),
                op::U_CONVERT => val(a[2]) & 0xffff,
                op::EXT_INST if a[3] == glsl::UMIN => val(a[4]).min(val(a[5])),
                op::EXT_INST if a[3] == glsl::UMAX => val(a[4]).max(val(a[5])),
                _ => integer(i, val),
            };
            values[a[1] as usize] = z;
        }
        let expected = |x: u32| {
            let f = f32::from_bits(x);
            let payload = if f.is_nan() { (x >> 13) & 0x3ff } else { 0 };
            u32::from(f16_bits(f)) | payload
        };
        assert_eq!(values[scalar.0 as usize], expected(bits), "{bits:08x}");
        assert_eq!(values[id(pair.0)], expected(bits) | (expected(other) << 16), "{bits:08x}");
        assert_eq!(values[id(canonical.0)], u32::from(f16_bits(f32::from_bits(bits))), "{bits:08x}");
    };
    for h in 0..=u16::MAX {
        check(f16_to_f32(h).to_bits());
    }
    for h in 0..0x7bffu16 {
        let mid = ((f16_to_f32(h) + f16_to_f32(h + 1)) * 0.5).to_bits();
        for bits in [mid - 1, mid, mid + 1] {
            check(bits);
        }
    }
    for bits in [1, 0x007f_ffff, 0x477f_efff, 0x477f_f000, 0x477f_f001,
        0x7f7f_ffff, 0x7f80_0001, 0x7fff_ffff, 0xff80_0001] {
        check(bits);
    }
}

#[test]
fn half_conversion_needs_only_the_selected_storage_capabilities() {
    let target = SpirvTarget::vulkan_1_2();
    for native in [true, false] {
        let caps = if native {
            target.caps
        } else {
            target.caps.without(SpirvCapFlags::FLOAT16).without(SpirvCapFlags::INT16)
        };
        let e = SpirvEmitter::new(target.with_caps(caps), "half_storage", DirectLaunchAbi::new(1, 0));
        e.set_kernel_meta(KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let value = e.const_f32(1.25);
        if native {
            let _ = e.cvt_f16_to_f32(e.cvt_f32_to_f16(value));
        }
        let pair = e.pack_f32x2_to_f16x2_u32(value, value).unwrap();
        let _ = e.unpack_f16x2_to_f32(pair);
        let module = e.finish();
        validate_with_spirv_val(&module);
        let insts = decode_words(&module.words);
        for capability in [cap::FLOAT16, cap::INT16] {
            assert_eq!(insts.iter().any(|i| i.opcode == op::CAPABILITY
                && i.operands[0] == capability), native);
        }
        assert_eq!(insts.iter().filter(|i| i.opcode == op::F_CONVERT).count(),
            if native { 4 } else { 0 });
    }
}

#[test]
fn spirv_prmt_sign_ext_exact_max_nan_div64_guard_and_word_recipe_scope() {
    let e = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spv_arith_hardening",
        DirectLaunchAbi::new(1, 2),
    );
    e.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    e.set_exact_math(true);

    let base = e.load_buf_base(0);
    let a = e.load_param_u32(0);
    let b = e.load_param_u32(1);
    // 1. prmt_u32 with bit-3 sign-extension selectors (0x8, 0x9, 0xA, 0xB).
    let prmt = e.prmt_u32(a, b, 0xBA98);
    // 2. exact_math max_f32 NaN propagation.
    let fa = e.load_param_f32(0);
    let fb = e.load_param_f32(1);
    let mx = e.max_f32(fa, fb);
    // 3. 64-bit div_u64 / rem_u64 / rem_u64_u32 zero-divisor guards.
    let u64_a = e.load_param_u64(0);
    let u64_b = e.load_param_u64(1);
    let q = e.div_u64(u64_a, u64_b);
    let r = e.rem_u64(u64_a, u64_b);
    let r0 = e.rem_u64_u32(u64_a, 0);
    let out = e.add_u32(prmt, e.add_u32(e.cvt_u64_to_u32(e.sub_u64(q, r)), r0));
    e.st_global_u32(base, e.const_u32(0), out);
    e.st_global_f32(base, e.const_u32(4), mx);

    let module = e.try_finish().expect("try_finish");
    validate_with_spirv_val(&module);
    let insts = decode_words(&module.words);
    assert_eq!(
        insts.iter().filter(|i| i.opcode == op::SHIFT_RIGHT_ARITHMETIC).count(),
        4,
        "prmt_u32 with 4 sign-extending nibbles must emit 4 OpShiftRightArithmetic instructions"
    );
    assert_eq!(
        insts.iter().filter(|i| i.opcode == op::IS_NAN).count(),
        2,
        "exact_math max_f32 must emit 2 OpIsNan checks"
    );
    assert!(
        insts.iter().any(|i| i.opcode == op::LOGICAL_OR),
        "exact_math max_f32 must combine OpIsNan results with OpLogicalOr"
    );
    assert_eq!(
        insts.iter().filter(|i| i.opcode == op::U_DIV).count(),
        1
    );
    assert_eq!(
        insts.iter().filter(|i| i.opcode == op::U_MOD).count(),
        1,
        "rem_u64_u32(_, 0) must not emit OpUMod with 0 divisor"
    );
    // 2 OpINotEqual for div_u64 + rem_u64 zero guards.
    assert_eq!(
        insts.iter().filter(|i| i.opcode == op::I_NOT_EQUAL).count(),
        2,
        "div_u64 and rem_u64 must each emit OpINotEqual zero-divisor guard"
    );

    // 4. SpirvFunctionScope: a word recipe that allocates Function OpVariables (via loop/cell)
    //    places those OpVariables inside the helper function right after its entry OpLabel,
    //    NOT leaked into `main`, and passes `spirv-val`.
    use seismic_lang::intrinsics::MathOp;
    use seismic_lang::reference_math::{ScalarOp, scalar_recipe};
    use seismic_lang::types::DType;
    let e2 = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "spv_word_fn_scope",
        DirectLaunchAbi::new(1, 1),
    );
    e2.set_kernel_meta(KernelMeta {
        block_threads: 32,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let fma_recipe = scalar_recipe(ScalarOp::Math(MathOp::Fma), &[DType::F32; 3]);
    let b2 = e2.load_buf_base(0);
    let x = e2.load_param_u32(0);
    // Pre-cache constants in main before lowering word recipe to verify cached-constant
    // entry definition across swapped SpirvFunctionScope verifiers.
    let c0 = e2.const_u32(0);
    let c1 = e2.const_u32(1);
    let res = e2.emit_word_recipe(&fma_recipe, &[x, c1, c0]).expect("word recipe");
    e2.st_global_u32(b2, c0, res);
    let mod2 = e2.try_finish().expect("try_finish word recipe");
    validate_with_spirv_val(&mod2);
    let insts2 = decode_words(&mod2.words);
    // Verify every OpVariable with StorageClass::Function appears immediately after
    // its enclosing function's entry OpLabel (no leaked helper vars in main).
    let mut in_fn = false;
    let mut allow_fn_var = false;
    for inst in &insts2 {
        match inst.opcode {
            op::FUNCTION => {
                in_fn = true;
                allow_fn_var = false;
            }
            op::FUNCTION_END => {
                in_fn = false;
                allow_fn_var = false;
            }
            op::LABEL => {
                if in_fn {
                    allow_fn_var = true;
                }
            }
            op::VARIABLE if in_fn => {
                assert!(
                    allow_fn_var,
                    "Function OpVariable emitted outside entry OpLabel prefix"
                );
            }
            _ if in_fn && inst.opcode != op::FUNCTION_PARAMETER => {
                allow_fn_var = false;
            }
            _ => {}
        }
    }
}
