//! Matrix descriptors, execution groups and cooperative accumulators.

use super::*;
#[test]
fn msl_constant_shift_bfloat2_pack_and_nax_static_padded_extents() {
    let spec = test_metal_atom(
        32,
        32,
        32,
        MatrixElem::BF16,
        MatrixElem::BF16,
        MatrixElem::F32,
    );
    let device = test_metal_device_spec(10, 4, 0, vec![spec.clone()]);
    let e = MslEmitter::from_device_spec(&device, "isa_wins_msl", DirectLaunchAbi::new(1, 0))
        .expect("Metal 4.0 emitter");
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let x = e.ld_global_u32(base, z, false);
    let s1 = e.shl_u32(x, e.const_u32(4));
    let s2 = e.shr_u32(s1, e.const_u32(35)); // folds mod 32 -> 3
    let s3 = e.shr_i32(s2, e.const_u32(8));
    let dyn_s = e.shr_u32(s3, e.tid_x());
    let packed_bf16 = e
        .pack_f32x2_to_bf16x2_u32(e.const_f32(1.0), e.const_f32(-2.0))
        .expect("pack bf16");
    e.st_global_u32(base, z, e.xor_u32(dyn_s, packed_bf16));

    // Padded 32x32x32 BF16 SMEM tiles (64B + 16B = 80B = 40 elems) must use static extents, not dextents.
    let smem_a = e.shared_alloc("a_pad", 16, 32 * 80);
    let smem_b = e.shared_alloc("b_pad", 16, 32 * 80);
    let acc = e.mma_zero_atom(&spec).expect("mma_zero_atom");
    let a_op = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 80,
        transpose: false,
        elem_dtype: MatrixElem::BF16,
    };
    let b_op = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 80,
        transpose: true,
        elem_dtype: MatrixElem::BF16,
    };
    let _acc = e
        .mma_step_atom(&spec, &a_op, &b_op, acc, None)
        .expect("mma_step_atom");

    let msl = e.try_finish().expect("try_finish");
    assert!(msl.contains("<< 4u;"), "expected immediate << 4u:\n{msl}");
    assert!(msl.contains(">> 3u;"), "expected folded >> 3u:\n{msl}");
    assert!(
        msl.contains(">> 8u)"),
        "expected immediate signed >> 8u:\n{msl}"
    );
    assert_eq!(
        msl.matches("& 31u").count(),
        1,
        "only the dynamic shift should emit & 31u:\n{msl}"
    );
    assert!(
        msl.contains("as_type<uint>(bfloat2(bfloat("),
        "pack_f32x2_to_bf16x2_u32 must emit bfloat2 vector pack:\n{msl}"
    );
    assert!(
        msl.contains("metal::extents<int32_t, 40, 32>"),
        "padded SMEM NAX tile must use static metal::extents<int32_t, 40, 32>:\n{msl}"
    );
    assert!(
        !msl.contains("metal::dextents"),
        "padded SMEM NAX tile must not degrade to runtime dextents:\n{msl}"
    );
}

#[test]
fn msl_nax_mma_fold_s32_to_f32_folds_in_cooperative_tensor_without_tg_sram_or_barriers() {
    let s32_spec = test_metal_atom(32, 32, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32);
    let f32_spec = test_metal_atom(
        32,
        32,
        32,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
    );
    let device = test_metal_device_spec(10, 4, 0, vec![s32_spec.clone(), f32_spec.clone()]);
    let e = MslEmitter::from_device_spec(&device, "nax_fold_s32", DirectLaunchAbi::new(1, 0))
        .expect("Metal 4.0 emitter");
    let smem_a = e.shared_alloc("a_s8", 16, 32 * 32);
    let smem_b = e.shared_alloc("b_s8", 16, 32 * 32);
    let acc_s32 = e.mma_zero_atom(&s32_spec).expect("s32 zero");
    let acc_f32 = e.mma_zero_atom(&f32_spec).expect("f32 zero");
    let a_op = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::S8,
    };
    let b_op = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 32,
        transpose: true,
        elem_dtype: MatrixElem::S8,
    };
    let mut acc_s32 = e
        .mma_step_atom(&s32_spec, &a_op, &b_op, acc_s32, None)
        .expect("nax s8 step");
    let mut acc_f32 = acc_f32;
    e.mma_fold_s32_to_f32_atom(
        &s32_spec,
        &f32_spec,
        &mut acc_s32,
        &mut acc_f32,
        crate::MmaFoldScales::Uniform {
            scale_a: e.const_f32(0.25),
            scale_b: e.const_f32(0.5),
            bias: Some(e.const_f32(-0.125)),
        },
    )
    .expect("mma_fold_s32_to_f32_atom");
    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("fma(float(nax_acc_0[nax_fi_"),
        "expected in-register cooperative_tensor fma fold:\n{msl}"
    );
    assert!(
        msl.contains("nax_acc_0[nax_fi_") && msl.contains("] = 0;"),
        "expected in-register s32 accumulator zeroing:\n{msl}"
    );
    assert!(
        !msl.contains("threadgroup_barrier") && !msl.contains(".store("),
        "mma_fold_s32_to_f32 must emit 0 TG-SRAM stores and 0 barriers:\n{msl}"
    );
}

#[test]
fn msl_nax_mma_fold_s32_to_f32_per_row_col_uses_multidimensional_index_and_rejects_fragment2x2() {
    let s32_spec = test_metal_atom(32, 32, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32);
    let f32_spec = test_metal_atom(
        32,
        32,
        32,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
    );
    let device = test_metal_device_spec(10, 4, 0, vec![s32_spec.clone(), f32_spec.clone()]);
    let e = MslEmitter::from_device_spec(&device, "nax_fold_row_col", DirectLaunchAbi::new(2, 0))
        .expect("Metal 4.0 emitter");
    let mut acc_s32 = e.mma_zero_atom(&s32_spec).expect("s32 zero");
    let mut acc_f32 = e.mma_zero_atom(&f32_spec).expect("f32 zero");
    let sa_base = e.load_buf_base(0);
    let sb_base = e.load_buf_base(1);
    e.mma_fold_s32_to_f32_atom(
        &s32_spec,
        &f32_spec,
        &mut acc_s32,
        &mut acc_f32,
        crate::MmaFoldScales::PerRowColGlobal {
            scale_a_base: sa_base,
            scale_a_byte_off: e.const_u32(0),
            scale_b_base: sb_base,
            scale_b_byte_off: e.const_u32(0),
            bias: None,
        },
    )
    .expect("PerRowColGlobal fold");
    // Fragment2x2 must fail closed on opaque NAX cooperative_tensor.
    let err = e
        .mma_fold_s32_to_f32_atom(
            &s32_spec,
            &f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::Fragment2x2 {
                a_scales: [e.const_f32(1.0), e.const_f32(2.0)],
                b_scales: [e.const_f32(1.0), e.const_f32(3.0)],
                biases: None,
            },
        )
        .expect_err("Fragment2x2 must be rejected on Metal NAX");
    assert!(err.contains("Fragment2x2"), "unexpected error: {err}");
    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("get_multidimensional_index"),
        "PerRowColGlobal must query cooperative_tensor coordinates:\n{msl}"
    );
    assert!(
        msl.contains("nax_sa_") && msl.contains("nax_sb_"),
        "PerRowColGlobal must load distinct per-row and per-col scales:\n{msl}"
    );
}

#[test]
fn m3_m4_half_bfloat_accumulators_and_nax_execution_simdgroups() {
    // M3 on Metal 3.2 simdgroup_matrix: F16 -> F16 and BF16 -> BF16.
    for (elem, ty_str, zero_str) in [
        (MatrixElem::F16, "half", "half(0.0h)"),
        (MatrixElem::BF16, "bfloat", "bfloat(0.0f)"),
    ] {
        let spec = test_metal_atom(8, 8, 8, elem, elem, elem);
        let device = test_metal_device_spec(9, 3, 2, vec![spec.clone()]);
        let e = MslEmitter::from_device_spec(
            &device,
            format!("m3_sg_{ty_str}"),
            DirectLaunchAbi::new(1, 0),
        )
        .expect("Metal 3.2 emitter");
        let smem = e.shared_alloc("tile", 16, 8 * 16);
        let sg_stage = e.shared_alloc("mma_sg_stage", 16, 8 * 8 * 2);
        e.bind_mma_subgroup_stage(sg_stage, 8 * 8 * 2)
            .expect("bind planned mma_sg_stage");
        let acc = e.mma_zero_atom(&spec).expect("mma_zero_atom 16-bit acc");
        let tile = MmaOperand::SmemTile {
            offset: smem,
            row_stride_bytes: 16,
            transpose: false,
            elem_dtype: elem,
        };
        let acc = e
            .mma_step_atom(&spec, &tile, &tile, acc, None)
            .expect("mma_step_atom");
        e.mma_store_shared_atom(&spec, &acc, smem, e.const_u32(16))
            .expect("mma_store_shared_atom");
        let dst = e.load_buf_base(0);
        e.mma_store_global_masked_atom(
            &spec,
            &acc,
            dst,
            e.const_u32(0),
            e.const_u64(32),
            e.const_u32(6),
            e.const_u32(6),
        )
        .expect("mma_store_global_masked_atom");
        let msl = e.try_finish().expect("try_finish");
        assert!(
                msl.contains(&format!(
                    "simdgroup_matrix<{ty_str}, 8, 8> sg_acc_0 = make_filled_simdgroup_matrix<{ty_str}, 8, 8>({zero_str});"
                )),
                "expected {ty_str} simdgroup_matrix accumulator:\n{msl}"
            );
        assert!(
            msl.contains(&format!("reinterpret_cast<threadgroup {ty_str}*>("))
                && msl.contains("/ 2u)"),
            "expected 2-byte stride division in mma_store_shared for {ty_str}:\n{msl}"
        );
        assert!(
            msl.contains(&format!("reinterpret_cast<device {ty_str}*>("))
                && msl.contains("/ 2ul)")
                && msl.contains("* 2ul;"),
            "expected 2-byte strides in mma_store_global_masked for {ty_str}:\n{msl}"
        );
    }

    // M3 + M4 on Metal 4.0 NAX: F16 -> F16 with execution_simdgroups<4>.
    let mut spec = test_metal_atom(
        64, 64, 32, MatrixElem::F16, MatrixElem::F16, MatrixElem::F16,
    );
    spec.scope = MatrixAtomScope::Threadgroup { simdgroups: std::num::NonZeroU8::new(4).unwrap() };
    spec.required_subgroup_size = Some(32);
    let device = test_metal_device_spec(10, 4, 0, vec![spec.clone()]);
    let e = MslEmitter::from_device_spec(&device, "m4_nax_4sg_f16", DirectLaunchAbi::new(1, 0))
        .expect("Metal 4.0 emitter");
    e.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 0,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let acc = e.mma_zero_atom(&spec).expect("nax f16 acc");
    let dst = e.load_buf_base(0);
    e.mma_store_global_masked_atom(
        &spec,
        &acc,
        dst,
        e.const_u32(0),
        e.const_u64(128),
        e.const_u32(64),
        e.const_u32(64),
    )
    .expect("nax store_global_masked");
    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("metal::execution_simdgroups<4>"),
        "expected parameterized execution_simdgroups<4>:\n{msl}"
    );
    assert!(
        msl.contains("get_destination_cooperative_tensor<nax_ta_t_0, nax_tb_t_0, half>()"),
        "expected half cooperative_tensor destination:\n{msl}"
    );
    assert!(
        msl.contains("/ 2ul)") && msl.contains("* 2ul;"),
        "expected 2-byte stride math for NAX F16 accumulator:\n{msl}"
    );

    for block_threads in [0, 32, 96, 160, 256] {
        let wrong = MslEmitter::from_device_spec(&device, "bad_group", DirectLaunchAbi::new(1, 0)).unwrap();
        wrong.set_kernel_meta(KernelMeta {
            block_threads,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        assert!(wrong.mma_zero_atom(&spec).is_err());
    }
}

#[test]
fn msl_simdgroup_mma_rejects_mismatched_output_cast_and_unsupported_acc() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_sg_cast_reject",
        DirectLaunchAbi::new(1, 0),
    );
    let spec_f32 = test_metal_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let acc = e.mma_zero(&spec_f32).expect("8x8x8 F16->F32 acc");
    let dst = e.load_buf_base(0);
    let err = e
        .mma_store_as(
            &spec_f32,
            &acc,
            MatrixElem::F16,
            dst,
            e.const_u32(0),
            e.const_u64(16),
            e.const_u32(8),
            e.const_u32(8),
        )
        .unwrap_err();
    assert!(
        err.contains("Simdgroup8x8") && err.contains("register cast"),
        "Simdgroup8x8 must reject mismatched output element type: {err}"
    );

    let bad_acc = test_metal_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::U8);
    assert!(e.mma_zero(&bad_acc).is_err());
}
