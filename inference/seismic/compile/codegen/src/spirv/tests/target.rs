use super::*;

#[test]
fn maximal_reconvergence_extension_and_mode_are_gated() {
    let meta = KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    };
    let enabled = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "reconv_on",
        DirectLaunchAbi::new(0, 0),
    )
    .with_maximal_reconvergence(true);
    enabled.set_kernel_meta(meta);
    let branch_then_shuffle = |emit: &SpirvEmitter<'_>| {
        let pred = emit.cmp_u32(crate::SimtCmp::Lt, emit.tid_x(), emit.const_u32(3));
        emit.if_else(pred, |_| Ok(()), |_| Ok(())).unwrap();
        emit.shfl_bfly_f32(emit.const_f32(1.0), 1);
    };
    for shuffle in [false, true] {
        let straight = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(), "straight", DirectLaunchAbi::new(0, 0),
        );
        straight.set_kernel_meta(meta);
        if shuffle {
            straight.shfl_bfly_f32(straight.const_f32(1.0), 1);
        }
        let module = straight.finish();
        let insts = decode_words(&module.words);
        assert!(!has_extension(&insts, "SPV_KHR_maximal_reconvergence"));
        assert!(!has_execution_mode(&insts, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR));
        assert_eq!(module.words[1], SPIRV_VERSION_1_5);
    }
    branch_then_shuffle(&enabled);
    let mod_on = enabled.finish();
    let insts_on = decode_words(&mod_on.words);
    assert!(
        has_extension(&insts_on, "SPV_KHR_maximal_reconvergence"),
        "enabled emitter must emit SPV_KHR_maximal_reconvergence"
    );
    assert!(
        has_execution_mode(&insts_on, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR),
        "enabled emitter must emit MaximallyReconvergesKHR"
    );

    let disabled = SpirvEmitter::new(
        SpirvTarget::vulkan_1_3(),
        "reconv_off",
        DirectLaunchAbi::new(0, 0),
    )
    .with_maximal_reconvergence(false);
    disabled.set_kernel_meta(meta);
    assert!(!disabled.maximal_reconvergence_enabled());
    branch_then_shuffle(&disabled);
    let mod_off = disabled.finish();
    let insts_off = decode_words(&mod_off.words);
    assert!(
        !has_extension(&insts_off, "SPV_KHR_maximal_reconvergence"),
        "disabled emitter must omit SPV_KHR_maximal_reconvergence"
    );
    assert!(
        !has_execution_mode(&insts_off, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR),
        "disabled emitter must omit MaximallyReconvergesKHR"
    );
}

#[test]
fn spirv_16_wave64_full_participation_without_legacy_full_flag() {
    use seismic_lang::device::{SubgroupContract, SubgroupStageMode};
    let spec = test_vulkan_spec(
        seismic_operand::recipe::StorageCapabilities {
            shader_int64: true,
            ..Default::default()
        },
        FloatControlCapabilities::default(),
        vec![],
        vec![],
        SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: false,
        },
        32_768,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1, api_minor: 3, spirv_major: 1, spirv_minor: 6,
        },
    );
    let target = SpirvTarget::from_device_spec_with_subgroup_size(&spec, Some(64)).unwrap();
    let emit = |block_threads| {
        let e = SpirvEmitter::new(target, "wave64", DirectLaunchAbi::new(0, 0));
        e.set_kernel_meta(KernelMeta {
            block_threads,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(64),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        e.shfl_bfly_f32(e.const_f32(1.0), 1);
        e.try_finish()
    };
    let module = emit(128).unwrap();
    assert_eq!(module.words[1], SPIRV_VERSION_1_6);
    assert_eq!(module.subgroup_mode, SubgroupStageMode::Pinned {
        size: 64, require_full_subgroups: true,
    });
    assert!(!has_extension(&decode_words(&module.words), "SPV_KHR_maximal_reconvergence"));
    validate_with_spirv_val(&module);
    assert!(emit(96).unwrap_err().contains("full Vulkan subgroups"));
}

#[test]
fn device_matrix_atom_vulkan_checks_tuple_feature_width_and_spirv_15() {
    use seismic_operand::recipe::{StorageCapabilities, SubgroupContract};

    let half = MatrixAtomSpec {
        required_subgroup_size: Some(32),
        ..test_coop_mat_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false)
    };
    let make = |subgroup, shader_float16| test_vulkan_spec(
        StorageCapabilities {
            shader_float16,
            shader_int64: true,
            shader_int8: true,
            ..StorageCapabilities::default()
        },
        FloatControlCapabilities::default(),
        vec![],
        vec![half.clone()],
        subgroup,
        32_768,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1, api_minor: 2, spirv_major: 1, spirv_minor: 5,
        },
    );
    let fixed = make(SubgroupContract::GuaranteedFixed(32), true);
    let target = SpirvTarget::from_device_spec(&fixed).unwrap();
    let abi = DirectLaunchAbi::new(1, 0);
    let emit = SpirvEmitter::new(target, "vulkan_exact_set", abi);
    let meta = KernelMeta {
        block_threads: 64,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 32_768,
        pdl_policy: crate::PdlPolicy::disabled(),
    };
    emit.set_kernel_meta(meta);
    for missing in [
        MatrixAtomSpec { m: 8, ..half.clone() },
        MatrixAtomSpec { acc: MatrixElem::F16, ..half.clone() },
        MatrixAtomSpec { saturating_accumulation: true, ..half.clone() },
        MatrixAtomSpec { required_subgroup_size: None, ..half.clone() },
        MatrixAtomSpec { scope: MatrixAtomScope::Thread, ..half.clone() },
        MatrixAtomSpec { mode_edge_index: Some(0), ..half.clone() },
        test_coop_mat_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, false),
    ] {
        assert!(emit.mma_zero(&missing).is_err(), "accepted {missing:?}");
    }
    let tile = MmaOperand::SmemTile {
        offset: emit.shared_alloc("tile", 16, 512),
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };
    let acc = emit.mma_zero(&half).unwrap();
    emit.mma_step(&half, &tile, &tile, acc, None).unwrap();
    let module = emit.try_finish().unwrap();
    assert_eq!(module.words[1], SPIRV_VERSION_1_5);
    assert_eq!(module.subgroup_mode.required_width(), Some(32));
    validate_with_spirv_val(&module);

    for missing in [SpirvCapFlags::BDA, SpirvCapFlags::INT64] {
        let target = target.with_caps(target.caps.without(missing));
        let emit = SpirvEmitter::new(target, "missing_address_feature", abi);
        emit.set_kernel_meta(meta);
        assert!(emit.try_finish().unwrap_err().contains("BDA and Int64"));
    }

    let no_half = make(SubgroupContract::GuaranteedFixed(32), false);
    let target = SpirvTarget::from_device_spec(&no_half).unwrap();
    assert!(SpirvEmitter::new(target, "no_half", abi).mma_zero(&half).is_err());

    let variable = make(SubgroupContract::VariableDomain { min: 32, max: 64 }, true);
    assert!(!variable.capabilities().has_matrix_atom(&half));
    assert!(!variable.matrix_atom_handle(0).unwrap().is_subgroup_legal());
    assert!(SpirvTarget::from_device_spec_with_subgroup_size(&variable, Some(32)).is_err());
    let pin_only = make(SubgroupContract::RequestableSet {
        sizes: vec![32, 64], require_full_subgroups: false,
    }, true);
    let target = SpirvTarget::from_device_spec_with_subgroup_size(&pin_only, Some(32)).unwrap();
    let independent = SpirvEmitter::new(target, "pinned_independent", abi);
    independent.set_kernel_meta(meta);
    assert_eq!(independent.try_finish().unwrap().subgroup_mode.required_width(), Some(32));
    let collective = SpirvEmitter::new(target, "missing_full_guarantee", abi);
    collective.set_kernel_meta(meta);
    collective.mma_zero(&half).unwrap();
    assert!(collective.try_finish().unwrap_err().contains("full Vulkan subgroups"));
    let requestable = make(SubgroupContract::RequestableSet {
        sizes: vec![32, 64], require_full_subgroups: true,
    }, true);
    for spec in [&variable, &requestable] {
        let target = SpirvTarget::from_device_spec_with_subgroup_size(spec, None).unwrap();
        let emit = SpirvEmitter::new(target, "independent", abi);
        emit.set_kernel_meta(meta);
        let module = emit.try_finish().unwrap();
        assert_eq!(module.subgroup_mode.required_width(), None);
        assert!(!module.reads_subgroups);
    }
    for width in [32, 64] {
        let target = SpirvTarget::from_device_spec_with_subgroup_size(&requestable, Some(width))
            .unwrap();
        let emit = SpirvEmitter::new(target, "pin_width", abi);
        emit.set_kernel_meta(meta);
        assert_eq!(emit.mma_zero(&half).is_ok(), width == 32);
        assert_eq!(emit.try_finish().unwrap().subgroup_mode.required_width(), Some(width));
    }
}

#[test]
fn spirv_target_and_caps_derive_from_device_spec() {
    use seismic_operand::recipe::{PackedDotSpec, StorageCapabilities, SubgroupContract};
    let make_spec = test_vulkan_spec;

    let full_storage = StorageCapabilities {
        workgroup_explicit_layout_16bit: true,
        shader_int8: true,
        shader_int16: true,
        shader_float16: true,
        shader_int64: true,
        buffer_int64_atomics: true,
        shader_fma_float16: true,
        shader_fma_float32: true,
        shader_fma_float64: true,
        ..StorageCapabilities::default()
    };
    let bf16_atom = MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 16,
        a: MatrixElem::BF16,
        b: MatrixElem::BF16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(64),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let mixed_dot = PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![
            PackedDotSignMode::SignedSigned,
            PackedDotSignMode::MixedSignedness,
        ],
    };
    let pos_spec = make_spec(
        full_storage,
        FloatControlCapabilities::default(),
        vec![mixed_dot],
        vec![bf16_atom],
        SubgroupContract::GuaranteedFixed(64),
        65_536,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
    );
    let pos_target = SpirvTarget::from_device_spec(&pos_spec).expect("valid Vulkan 1.3 spec");
    assert_eq!(pos_target.subgroup_size, 64);
    assert_eq!(pos_target.max_smem_bytes, 65_536);
    assert_eq!(pos_target.max_spirv_version, (1, 6));
    assert!(pos_target.caps.contains(SpirvCapFlags::COOP_MAT_KHR));
    for flag in [
        SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT,
        SpirvCapFlags::DOT_4X8,
        SpirvCapFlags::DOT_4X8_MIXED_SIGN,
        SpirvCapFlags::INT8,
        SpirvCapFlags::INT16,
        SpirvCapFlags::FLOAT16,
        SpirvCapFlags::BF16_KHR,
        SpirvCapFlags::COOP_MAT_KHR,
        SpirvCapFlags::BDA,
        SpirvCapFlags::INT64,
        SpirvCapFlags::INT64_ATOMICS,
        SpirvCapFlags::FMA_KHR,
        SpirvCapFlags::FMA_KHR_F16,
        SpirvCapFlags::FMA_KHR_F64,
        SpirvCapFlags::SUBGROUP_SHUFFLE,
    ] {
        assert!(
            pos_target.caps.contains(flag),
            "expected flag {flag:?} to be set from DeviceSpec"
        );
    }
    assert!(
        !pos_target.caps.contains(SpirvCapFlags::DOT_4X8_UNSIGNED),
        "DOT_4X8_UNSIGNED must not be minted when UnsignedUnsigned is absent"
    );

    // Storage8/16-only + BDA-only device MUST NEVER mint arithmetic, Int64,
    // Int64Atomics, BDA (without shader_int64), or OpFmaKHR capabilities.
    let storage_only = StorageCapabilities::default();
    let storage_only_spec = make_spec(
        storage_only,
        FloatControlCapabilities::default(),
        Vec::new(),
        Vec::new(),
        SubgroupContract::GuaranteedFixed(32),
        32_768,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
    );
    let storage_only_target =
        SpirvTarget::from_device_spec(&storage_only_spec).expect("valid Vulkan 1.3 spec");
    for forbidden in [
        SpirvCapFlags::INT8,
        SpirvCapFlags::INT16,
        SpirvCapFlags::FLOAT16,
        SpirvCapFlags::INT64,
        SpirvCapFlags::INT64_ATOMICS,
        SpirvCapFlags::BDA,
        SpirvCapFlags::FMA_KHR,
        SpirvCapFlags::FMA_KHR_F16,
        SpirvCapFlags::FMA_KHR_F64,
    ] {
        assert!(
            !storage_only_target.caps.contains(forbidden),
            "Storage8/16 + BDA alone must NOT mint {forbidden:?}"
        );
    }

    // BDA + shader_int64 (without buffer/workgroup int64 atomics) mints BDA + INT64
    // but MUST NOT mint INT64_ATOMICS.
    let bda_no_atomics = StorageCapabilities {
        buffer_device_address: true,
        shader_int64: true,
        buffer_int64_atomics: false,
        workgroup_int64_atomics: false,
        ..StorageCapabilities::default()
    };
    let bda_spec = make_spec(
        bda_no_atomics,
        FloatControlCapabilities::default(),
        Vec::new(),
        Vec::new(),
        SubgroupContract::GuaranteedFixed(32),
        32_768,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
    );
    let bda_target = SpirvTarget::from_device_spec(&bda_spec).expect("valid Vulkan 1.3 spec");
    assert!(bda_target.caps.contains(SpirvCapFlags::BDA));
    assert!(bda_target.caps.contains(SpirvCapFlags::INT64));
    assert!(!bda_target.caps.contains(SpirvCapFlags::INT64_ATOMICS));

    // Per-sign-tuple packed dot: UnsignedUnsigned-only MUST NOT mint DOT_4X8 (S8xS8)
    // or DOT_4X8_MIXED_SIGN.
    let unsigned_only_dot = PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![PackedDotSignMode::UnsignedUnsigned],
    };
    let udot_spec = make_spec(
        bda_no_atomics,
        FloatControlCapabilities::default(),
        vec![unsigned_only_dot],
        Vec::new(),
        SubgroupContract::GuaranteedFixed(32),
        32_768,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
    );
    let udot_target = SpirvTarget::from_device_spec(&udot_spec).expect("valid Vulkan 1.3 spec");
    assert!(udot_target.caps.contains(SpirvCapFlags::DOT_4X8_UNSIGNED));
    assert!(!udot_target.caps.contains(SpirvCapFlags::DOT_4X8));
    assert!(!udot_target.caps.contains(SpirvCapFlags::DOT_4X8_MIXED_SIGN));

    // Negative: no explicit 16-bit WG layout, no BDA, no dots, no coopmat.
    let neg_storage = StorageCapabilities {
        storage_buffer_16bit: false,
        workgroup_16bit: false,
        workgroup_explicit_layout_16bit: false,
        buffer_device_address: false,
        descriptor_only_fallback: true,
        ..StorageCapabilities::default()
    };
    let neg_spec = make_spec(
        neg_storage,
        FloatControlCapabilities::default(),
        Vec::new(),
        Vec::new(),
        SubgroupContract::GuaranteedFixed(32),
        32_768,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 2,
            spirv_major: 1,
            spirv_minor: 5,
        },
    );
    let neg_target = SpirvTarget::from_device_spec(&neg_spec).expect("valid Vulkan 1.2 spec");
    assert_eq!(neg_target.max_spirv_version, (1, 5));
    assert!(!neg_target.caps.contains(SpirvCapFlags::COOP_MAT_KHR));
    assert!(!neg_target.caps.contains(SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT));
    assert!(!neg_target.caps.contains(SpirvCapFlags::DOT_4X8));
    assert!(!neg_target.caps.contains(SpirvCapFlags::DOT_4X8_MIXED_SIGN));
    assert!(!neg_target.caps.contains(SpirvCapFlags::BDA));
    assert!(!neg_target.caps.contains(SpirvCapFlags::INT16));
    assert!(!neg_target.caps.contains(SpirvCapFlags::FLOAT16));
    assert!(!neg_target.caps.contains(SpirvCapFlags::BF16_KHR));
    assert!(!neg_target.caps.contains(SpirvCapFlags::COOP_MAT_KHR));

    // Fail-closed on non-Vulkan dialect floor and SPIR-V < 1.5.
    let cuda_spec = make_spec(
        full_storage,
        FloatControlCapabilities::default(),
        Vec::new(),
        Vec::new(),
        SubgroupContract::GuaranteedFixed(32),
        49_152,
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
    );
    assert!(SpirvTarget::from_device_spec(&cuda_spec).is_err());

    let old_spv_spec = make_spec(
        full_storage,
        FloatControlCapabilities::default(),
        Vec::new(),
        Vec::new(),
        SubgroupContract::GuaranteedFixed(32),
        49_152,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 1,
            spirv_major: 1,
            spirv_minor: 4,
        },
    );
    assert!(SpirvTarget::from_device_spec(&old_spv_spec).is_err());
}
