use super::*;

#[test]
fn hopper_wgmma_smem_descriptor_bit_layout_and_validation() {
    // Non-monotonic swizzle encoding: 0=None, 1=128B, 2=64B, 3=32B.
    assert_eq!(
        PtxWgmmaSwizzle::from_swizzle_bytes(0),
        Ok(PtxWgmmaSwizzle::None)
    );
    assert_eq!(
        PtxWgmmaSwizzle::from_swizzle_bytes(128),
        Ok(PtxWgmmaSwizzle::B128)
    );
    assert_eq!(
        PtxWgmmaSwizzle::from_swizzle_bytes(64),
        Ok(PtxWgmmaSwizzle::B64)
    );
    assert_eq!(
        PtxWgmmaSwizzle::from_swizzle_bytes(32),
        Ok(PtxWgmmaSwizzle::B32)
    );
    assert!(PtxWgmmaSwizzle::from_swizzle_bytes(16).is_err());

    // Verify exact bit fields:
    // smem_addr = 0x1000 -> >>4 = 0x100 in [13:0]
    // lbo_bytes = 0x0080 -> >>4 = 0x008 in [29:16]
    // sbo_bytes = 0x0400 -> >>4 = 0x040 in [45:32]
    // base_offset = 5    -> 5 in [51:49]
    // swizzle = B128 (1) -> 1 in [63:62]
    let desc = encode_wgmma_smem_desc(0x1000, 128, 1024, 5, PtxWgmmaSwizzle::B128).unwrap();
    assert_eq!(desc & 0x3FFF, 0x100);
    assert_eq!((desc >> 16) & 0x3FFF, 0x008);
    assert_eq!((desc >> 32) & 0x3FFF, 0x040);
    assert_eq!((desc >> 46) & 0x7, 0); // Hopper reserved bits [48:46] MUST be 0
    assert_eq!((desc >> 49) & 0x7, 5);
    assert_eq!((desc >> 62) & 0x3, 1);

    // 32B swizzle must encode 3 (11b), NOT 1 (CUtensorMapSwizzle trap!).
    let desc32 = encode_wgmma_smem_desc(0, 16, 256, 0, PtxWgmmaSwizzle::B32).unwrap();
    assert_eq!((desc32 >> 62) & 0x3, 3);

    // Alignment & range rejections.
    assert!(encode_wgmma_smem_desc(8, 16, 256, 0, PtxWgmmaSwizzle::None).is_err());
    assert!(encode_wgmma_smem_desc(0, 12, 256, 0, PtxWgmmaSwizzle::None).is_err());
    assert!(encode_wgmma_smem_desc(0, 16, 20, 0, PtxWgmmaSwizzle::None).is_err());
    assert!(encode_wgmma_smem_desc(0x4_0000, 16, 256, 0, PtxWgmmaSwizzle::None).is_err());
    assert!(encode_wgmma_smem_desc(0, 16, 256, 8, PtxWgmmaSwizzle::None).is_err());
}

#[test]
fn hopper_wgmma_isa_emission_gating_fence_wait_and_acc_bijection() {
    let f16_f32 = test_wgmma_atom(16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let f16_f16 = test_wgmma_atom(16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F16);
    let bf16_f32 = test_wgmma_atom(8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32);
    let fp8_f32 = test_wgmma_atom(
        16,
        32,
        MatrixElem::F8E4M3,
        MatrixElem::F8E5M2,
        MatrixElem::F32,
    );
    let mut s8_sat = test_wgmma_atom(8, 32, MatrixElem::S8, MatrixElem::U8, MatrixElem::S32);
    s8_sat.saturating_accumulation = true;

    // Capability gating: wgmma is sm_90a ONLY (rejected on sm_89, sm_100, sm_120, and PTX < 8.0).
    for bad_target in [
        PtxTarget::SM89,
        PtxTarget::SM100,
        PtxTarget::SM120,
        PtxTarget::SM90.with_driver_max_ptx(7, 8),
    ] {
        let e = PtxEmitter::new(bad_target, "wgmma_bad", DirectLaunchAbi::new(1, 0));
        assert!(!e.supports_wgmma());
        assert!(!e.supports_matrix_atom(&f16_f32));
        assert!(e.wgmma_zero_acc(&f16_f32).is_err());
        assert!(e.wgmma_fence().is_err());
        assert!(e.wgmma_commit_group().is_err());
        assert!(e.wgmma_wait_group(0).is_err());
    }

    // Valid sm_90 emission raises `.target sm_90a` and `.version >= 8.0`.
    let e = PtxEmitter::new(PtxTarget::SM90, "wgmma_ok", DirectLaunchAbi::new(1, 0));
    assert!(e.supports_wgmma());
    assert!(e.supports_matrix_atom(&f16_f32));

    let smem_a = e.shared_alloc("tile_a", 128, 2048);
    let smem_b = e.shared_alloc("tile_b", 128, 2048);
    let desc_a = e
        .make_wgmma_smem_desc(smem_a, 16, 1024, 0, PtxWgmmaSwizzle::B128)
        .unwrap();
    let desc_a_next = e.advance_wgmma_smem_desc(desc_a, 32).unwrap();
    let desc_b = e
        .make_wgmma_smem_desc(smem_b, 16, 1024, 0, PtxWgmmaSwizzle::B128)
        .unwrap();

    // Accumulator register counts: F32 = N/2, F16x2 = N/4, S32 = N/2.
    let acc_f32 = e.wgmma_zero_acc(&f16_f32).unwrap();
    assert_eq!(acc_f32.reg_count(), 8); // N=16 -> 8 f32 regs/thread
    let acc_f16 = e.wgmma_zero_acc(&f16_f16).unwrap();
    assert_eq!(acc_f16.reg_count(), 4); // N=16 -> 4 f16x2 regs/thread
    let acc_bf16 = e.wgmma_zero_acc(&bf16_f32).unwrap();
    assert_eq!(acc_bf16.reg_count(), 4); // N=8 -> 4 f32 regs/thread
    let acc_fp8 = e.wgmma_zero_acc(&fp8_f32).unwrap();
    assert_eq!(acc_fp8.reg_count(), 8);
    let acc_s8 = e.wgmma_zero_acc(&s8_sat).unwrap();
    assert_eq!(acc_s8.reg_count(), 4);

    // Verify exact (row, col) bijection across all 128 warpgroup threads for F32 (64 x 16 = 1024 elems).
    let mut seen_f32 = std::collections::HashSet::new();
    for warp in 0..4u32 {
        for lane in 0..32u32 {
            for r in 0..acc_f32.reg_count() {
                let (row, col) = acc_f32.lane_coord(warp, lane, r).unwrap();
                assert!(row < 64 && col < 16);
                assert!(
                    seen_f32.insert((row, col)),
                    "duplicate coord ({row}, {col})"
                );
            }
        }
    }
    assert_eq!(seen_f32.len(), 64 * 16);

    // Verify exact (row, col) bijection for F16x2 (64 x 16 = 1024 elems, 2 per reg).
    let mut seen_f16 = std::collections::HashSet::new();
    for warp in 0..4u32 {
        for lane in 0..32u32 {
            for r in 0..acc_f16.reg_count() {
                let (row, col_lo) = acc_f16.lane_coord(warp, lane, r).unwrap();
                assert!(row < 64 && col_lo + 1 < 16);
                assert!(seen_f16.insert((row, col_lo)));
                assert!(seen_f16.insert((row, col_lo + 1)));
            }
        }
    }
    assert_eq!(seen_f16.len(), 64 * 16);

    // Fence -> SS FP16 -> RS FP16 -> SS BF16 -> SS FP8 -> SS INT8.satfinite -> commit -> wait 0.
    e.wgmma_fence().unwrap();
    let acc_f32 = e
        .wgmma_mma_async(
            &f16_f32,
            PtxWgmmaOperandA::SmemDesc(desc_a),
            desc_b,
            acc_f32,
            PtxWgmmaScaleD::Clear,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaLayout::KMajor,
            PtxWgmmaLayout::MnMajor,
        )
        .unwrap();
    let z = e.const_u32(0);
    let _acc_f32 = e
        .wgmma_mma_async(
            &f16_f32,
            PtxWgmmaOperandA::RegFrag([z, z, z, z]),
            desc_b,
            acc_f32,
            PtxWgmmaScaleD::Accumulate,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaImmScale::Neg1,
            PtxWgmmaLayout::KMajor,
            PtxWgmmaLayout::MnMajor,
        )
        .unwrap();
    let _acc_f16 = e
        .wgmma_mma_async(
            &f16_f16,
            PtxWgmmaOperandA::SmemDesc(desc_a_next),
            desc_b,
            acc_f16,
            PtxWgmmaScaleD::Accumulate,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaLayout::KMajor,
            PtxWgmmaLayout::KMajor,
        )
        .unwrap();
    let _acc_bf16 = e
        .wgmma_mma_async(
            &bf16_f32,
            PtxWgmmaOperandA::SmemDesc(desc_a),
            desc_b,
            acc_bf16,
            PtxWgmmaScaleD::Accumulate,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaLayout::KMajor,
            PtxWgmmaLayout::KMajor,
        )
        .unwrap();

    // FP8 rejects MnMajor layout.
    assert!(e
        .wgmma_mma_async(
            &fp8_f32,
            PtxWgmmaOperandA::SmemDesc(desc_a),
            desc_b,
            acc_fp8.clone(),
            PtxWgmmaScaleD::Accumulate,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaLayout::MnMajor,
            PtxWgmmaLayout::KMajor,
        )
        .is_err());
    let _acc_fp8 = e
        .wgmma_mma_async(
            &fp8_f32,
            PtxWgmmaOperandA::SmemDesc(desc_a),
            desc_b,
            acc_fp8,
            PtxWgmmaScaleD::Accumulate,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaLayout::KMajor,
            PtxWgmmaLayout::KMajor,
        )
        .unwrap();

    // INT8 rejects negative scale and MnMajor.
    assert!(e
        .wgmma_mma_async(
            &s8_sat,
            PtxWgmmaOperandA::SmemDesc(desc_a),
            desc_b,
            acc_s8.clone(),
            PtxWgmmaScaleD::Accumulate,
            PtxWgmmaImmScale::Neg1,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaLayout::KMajor,
            PtxWgmmaLayout::KMajor,
        )
        .is_err());
    let _acc_s8 = e
        .wgmma_mma_async(
            &s8_sat,
            PtxWgmmaOperandA::SmemDesc(desc_a),
            desc_b,
            acc_s8,
            PtxWgmmaScaleD::Accumulate,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaImmScale::Pos1,
            PtxWgmmaLayout::KMajor,
            PtxWgmmaLayout::KMajor,
        )
        .unwrap();

    e.wgmma_commit_group().unwrap();
    assert!(e.wgmma_wait_group(64).is_err());
    e.wgmma_wait_group(0).unwrap();

    let m = e.try_finish_module().expect("valid sm_90a wgmma module");
    assert!(m.ptx.contains(".target sm_90a\n"), "{}", m.ptx);
    assert!(m.ptx.contains("wgmma.fence.sync.aligned;"), "{}", m.ptx);
    assert!(
        m.ptx.contains("wgmma.commit_group.sync.aligned;"),
        "{}",
        m.ptx
    );
    assert!(
        m.ptx.contains("wgmma.wait_group.sync.aligned 0;"),
        "{}",
        m.ptx
    );
    assert!(
        m.ptx
            .contains("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "),
        "{}",
        m.ptx
    );
    // SS has trailing `0, 1, 1, 0, 1;` while RS omits imm-trans-a and has `1, 1, -1, 1;`.
    assert!(m.ptx.contains(", 0, 1, 1, 0, 1;"), "{}", m.ptx);
    assert!(m.ptx.contains(", 1, 1, -1, 1;"), "{}", m.ptx);
    assert!(
        m.ptx
            .contains("wgmma.mma_async.sync.aligned.m64n16k16.f16.f16.f16 "),
        "{}",
        m.ptx
    );
    assert!(
        m.ptx
            .contains("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "),
        "{}",
        m.ptx
    );
    assert!(
        m.ptx
            .contains("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e5m2 "),
        "{}",
        m.ptx
    );
    assert!(
        m.ptx
            .contains("wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.u8.satfinite "),
        "{}",
        m.ptx
    );
}

#[test]
fn hopper_wgmma_rejects_unswizzled_flat_row_major_and_accepts_explicit_layouts() {
    let spec = test_wgmma_atom(16, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let e = PtxEmitter::new(PtxTarget::SM90, "wgmma_layout_gate", DirectLaunchAbi::new(1, 0));
    let smem_a = e.shared_alloc("a", 128, 4096);
    let smem_b = e.shared_alloc("b", 128, 4096);
    let tile_a_32 = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };
    let tile_b_32 = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F16,
    };

    // Unswizzled flat row-major tile with row_stride_bytes >= 32 MUST be rejected.
    let acc = e.mma_zero(&spec).unwrap();
    let err = e
        .mma_step_warpgroup_atom(&spec, &tile_a_32, &tile_b_32, acc, 0, 0)
        .unwrap_err();
    assert!(
        err.contains("CoreMatrixInterleaved") && err.contains("row_stride_bytes=32B"),
        "unexpected wgmma no-swizzle rejection: {err}"
    );

    // Explicit RowMajorSwizzled(B32) succeeds.
    let acc2 = e.mma_zero(&spec).unwrap();
    let acc2 = e
        .mma_step_warpgroup_with_layout(
            &spec,
            &tile_a_32,
            &tile_b_32,
            acc2,
            Some(PtxWgmmaSmemLayout::RowMajorSwizzled(PtxWgmmaSwizzleWidth::B32)),
            PtxWgmmaSmemLayout::RowMajorSwizzled(PtxWgmmaSwizzleWidth::B32),
        )
        .expect("RowMajorSwizzled(B32) must succeed");

    // Explicit CoreMatrixInterleaved { lbo_bytes, sbo_bytes } succeeds.
    let _acc3 = e
        .mma_step_warpgroup_with_layout(
            &spec,
            &tile_a_32,
            &tile_b_32,
            acc2,
            Some(PtxWgmmaSmemLayout::CoreMatrixInterleaved {
                lbo_bytes: 128,
                sbo_bytes: 128,
            }),
            PtxWgmmaSmemLayout::CoreMatrixInterleaved {
                lbo_bytes: 128,
                sbo_bytes: 128,
            },
        )
        .expect("CoreMatrixInterleaved must succeed");
    e.wgmma_commit_group().unwrap();
    e.wgmma_wait_group(0).unwrap();
    let m = e.try_finish_module().expect("valid wgmma module");
    assert!(m.ptx.contains("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "));
}
