use super::*;

#[test]
fn ptx_mma_fold_s32_to_f32_folds_in_registers_without_smem_or_barriers() {
    let e = PtxEmitter::new(
        PtxTarget::SM120,
        "test_fold_s32",
        DirectLaunchAbi::new(1, 0),
    );
    let s32_spec = test_matrix_atom(
        16,
        8,
        32,
        MatrixElem::S8,
        MatrixElem::S8,
        MatrixElem::S32,
        MatrixScaleSupport::None,
    );
    let f32_spec = test_matrix_atom(
        16,
        8,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixScaleSupport::None,
    );
    let acc_s32 = e.mma_zero_atom(&s32_spec).expect("s32 zero");
    let acc_f32 = e.mma_zero_atom(&f32_spec).expect("f32 zero");
    let a_frag = e
        .mma_pack_fragment_elem(
            MmaFragRole::A,
            MatrixElem::S8,
            &[
                e.const_u32(1),
                e.const_u32(2),
                e.const_u32(3),
                e.const_u32(4),
            ],
        )
        .expect("pack A");
    let b_frag = e
        .mma_pack_fragment_elem(
            MmaFragRole::B,
            MatrixElem::S8,
            &[e.const_u32(5), e.const_u32(6)],
        )
        .expect("pack B");
    let mut acc_s32 = e
        .mma_step_atom(
            &s32_spec,
            &MmaOperand::OpaqueFragment(a_frag),
            &MmaOperand::OpaqueFragment(b_frag),
            acc_s32,
            None,
        )
        .expect("s8 mma_step");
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
    .expect("mma_fold_s32_to_f32");
    assert!(matches!(acc_f32, PtxMmaAcc::F32x4 { .. }));
    assert!(matches!(acc_s32, PtxMmaAcc::S32x4 { .. }));
    let dst = e.load_buf_base(0);
    e.mma_store_global_masked_atom(
        &f32_spec,
        &acc_f32,
        dst,
        e.const_u32(0),
        e.const_u64(32),
        e.const_u32(16),
        e.const_u32(8),
    )
    .expect("store f32");
    let ptx = e.finish();
    assert!(
        ptx.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"),
        "expected S8 MMA instruction:\n{ptx}"
    );
    assert!(
        ptx.contains("cvt.rn.f32.s32"),
        "expected in-register s32->f32 conversion:\n{ptx}"
    );
    assert!(
        ptx.contains("fma.rn.f32"),
        "expected in-register FMA fold:\n{ptx}"
    );
    assert!(
        !ptx.contains("st.shared") && !ptx.contains("ld.shared") && !ptx.contains("bar.sync"),
        "mma_fold_s32_to_f32 must emit 0 SMEM ops and 0 barriers:\n{ptx}"
    );
}

#[test]
fn ptx_mma_fold_s32_to_f32_fragment_2x2_applies_distinct_row_col_scales() {
    // Astra mcsgv5 (1): PTX m16n8k32 holds 2 distinct A rows (r0, r1) x 2 distinct B cols
    // (c0, c1). With a_scales = [1, 2] and b_scales = [1, 3], the 4 accumulator registers
    // MUST receive 4 distinct outer-product scales [1*1=1, 1*3=3, 2*1=2, 2*3=6].
    let e = PtxEmitter::new(
        PtxTarget::SM120,
        "test_fold_2x2",
        DirectLaunchAbi::new(1, 0),
    );
    let s32_spec = test_matrix_atom(
        16,
        8,
        32,
        MatrixElem::S8,
        MatrixElem::S8,
        MatrixElem::S32,
        MatrixScaleSupport::None,
    );
    let f32_spec = test_matrix_atom(
        16,
        8,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixScaleSupport::None,
    );
    let mut acc_s32 = e.mma_zero_atom(&s32_spec).expect("s32 zero");
    let mut acc_f32 = e.mma_zero_atom(&f32_spec).expect("f32 zero");
    let a0 = e.const_f32(1.0);
    let a1 = e.const_f32(2.0);
    let b0 = e.const_f32(1.0);
    let b1 = e.const_f32(3.0);
    e.mma_fold_s32_to_f32_atom(
        &s32_spec,
        &f32_spec,
        &mut acc_s32,
        &mut acc_f32,
        crate::MmaFoldScales::Fragment2x2 {
            a_scales: [a0, a1],
            b_scales: [b0, b1],
            biases: None,
        },
    )
    .expect("Fragment2x2 fold");
    let ptx = e.finish();
    // Verify all 4 distinct outer-product muls (a0*b0, a0*b1, a1*b0, a1*b1) are emitted,
    // and each of the 4 fma.rn.f32 instructions uses its own distinct scale register.
    let mul_lines: Vec<&str> = ptx.lines().filter(|l| l.contains("mul.rn.f32")).collect();
    assert_eq!(
        mul_lines.len(),
        4,
        "expected 4 distinct outer-product scale muls for [1,2] x [1,3] -> [1,3,2,6]:\n{ptx}"
    );
    assert!(
        mul_lines[0].contains(&format!("%f{}, %f{}", a0.0, b0.0)),
        "reg 0 (r0,c0) must use a0*b0 (1*1=1): {}",
        mul_lines[0]
    );
    assert!(
        mul_lines[1].contains(&format!("%f{}, %f{}", a0.0, b1.0)),
        "reg 1 (r0,c1) must use a0*b1 (1*3=3): {}",
        mul_lines[1]
    );
    assert!(
        mul_lines[2].contains(&format!("%f{}, %f{}", a1.0, b0.0)),
        "reg 2 (r1,c0) must use a1*b0 (2*1=2): {}",
        mul_lines[2]
    );
    assert!(
        mul_lines[3].contains(&format!("%f{}, %f{}", a1.0, b1.0)),
        "reg 3 (r1,c1) must use a1*b1 (2*3=6): {}",
        mul_lines[3]
    );
    let fma_lines: Vec<&str> = ptx.lines().filter(|l| l.contains("fma.rn.f32")).collect();
    assert_eq!(fma_lines.len(), 4, "expected 4 FMA folds:\n{ptx}");
    let mut scale_regs = std::collections::HashSet::new();
    for line in &fma_lines {
        let parts: Vec<&str> = line.split(',').collect();
        scale_regs.insert(parts[2].trim());
    }
    assert_eq!(
        scale_regs.len(),
        4,
        "each of the 4 FMA instructions must use a distinct per-coordinate scale reg:\n{ptx}"
    );
    // Clearing S32 accumulators MUST target `%rs<id>` (signed S32 regs), NEVER `%r<id>`
    // (which would clobber live U32 registers such as SMEM offsets or loop bounds!).
    assert!(
        !ptx.lines().any(|l| {
            let t = l.trim();
            t.starts_with("mov.s32 %r") && !t.starts_with("mov.s32 %rs")
        }),
        "mma_fold_s32_to_f32 must NEVER emit `mov.s32 %r<u32>` (clobbers live U32 regs!):\n{ptx}"
    );
    let clear_s32_lines: Vec<&str> = ptx
        .lines()
        .filter(|l| l.trim().starts_with("mov.s32 %rs") && l.trim().ends_with(", 0;"))
        .collect();
    assert!(
        clear_s32_lines.len() >= 8, // 4 from mma_zero + 4 from mma_fold_s32_to_f32
        "expected S32 accumulator clears on %rs regs, got {}:\n{ptx}",
        clear_s32_lines.len()
    );
}

#[test]
fn sm70_m8n8k4_store_map_bijection_and_ptx_emission() {
    // 1. Verify exact 32-lane x 8-register bijection onto 16x16 macro-tile
    // with zero collisions and zero omissions, plus per-QuadPair 8x8 coverage.
    let mut macro_hits = [[0u32; 16]; 16];
    let mut qp_hits = [[[0u32; 8]; 8]; 4];
    for lane in 0..32u32 {
        let qp = ((lane & 0xF) >> 2) as usize;
        let qp_row_off = (qp >> 1) as u32 * 8;
        let qp_col_off = (qp & 1) as u32 * 8;
        for reg_idx in 0..8u32 {
            let (row, col) = sm70_m8n8k4_store_coord(lane, reg_idx);
            assert!(row < 16 && col < 16, "coord out of 16x16: ({row}, {col})");
            macro_hits[row as usize][col as usize] += 1;
            assert!(
                row >= qp_row_off && row < qp_row_off + 8 && col >= qp_col_off && col < qp_col_off + 8,
                "lane {lane} (qp={qp}) reg {reg_idx} mapped outside its QP 8x8 tile: ({row}, {col})"
            );
            qp_hits[qp][(row - qp_row_off) as usize][(col - qp_col_off) as usize] += 1;
        }
        // Contiguous v2 pairs: (d0,d1), (d2,d3), (d4,d5), (d6,d7).
        for pair in 0..4u32 {
            let (r0, c0) = sm70_m8n8k4_store_coord(lane, pair * 2);
            let (r1, c1) = sm70_m8n8k4_store_coord(lane, pair * 2 + 1);
            assert_eq!(r0, r1, "pair {pair} must share row");
            assert_eq!(c0 & 1, 0, "pair {pair} low col must be even");
            assert_eq!(c1, c0 + 1, "pair {pair} must be adjacent columns");
        }
    }
    for r in 0..16 {
        for c in 0..16 {
            assert_eq!(
                macro_hits[r][c], 1,
                "16x16 macro-tile cell ({r}, {c}) hit {} times (expected 1)",
                macro_hits[r][c]
            );
        }
    }
    for qp in 0..4 {
        for r in 0..8 {
            for c in 0..8 {
                assert_eq!(
                    qp_hits[qp][r][c], 1,
                    "QP{qp} 8x8 cell ({r}, {c}) hit {} times (expected 1)",
                    qp_hits[qp][r][c]
                );
            }
        }
    }

    // Concrete PTX ISA 6.4+ QP0 reference vectors (lanes 0, 1, 2, 19).
    let lane_coords = |lane: u32| -> [(u32, u32); 8] {
        std::array::from_fn(|i| sm70_m8n8k4_store_coord(lane, i as u32))
    };
    assert_eq!(
        lane_coords(0),
        [
            (0, 0),
            (0, 1),
            (2, 0),
            (2, 1),
            (0, 4),
            (0, 5),
            (2, 4),
            (2, 5)
        ]
    );
    assert_eq!(
        lane_coords(1),
        [
            (1, 0),
            (1, 1),
            (3, 0),
            (3, 1),
            (1, 4),
            (1, 5),
            (3, 4),
            (3, 5)
        ]
    );
    assert_eq!(
        lane_coords(2),
        [
            (0, 2),
            (0, 3),
            (2, 2),
            (2, 3),
            (0, 6),
            (0, 7),
            (2, 6),
            (2, 7)
        ]
    );
    assert_eq!(
        lane_coords(19),
        [
            (5, 2),
            (5, 3),
            (7, 2),
            (7, 3),
            (5, 6),
            (5, 7),
            (7, 6),
            (7, 7)
        ]
    );

    // 2. Verify valid PTX emission for both mma_store_shared and mma_store_global_masked on sm_70.
    let emitter = PtxEmitter::new(
        PtxTarget::SM70,
        "sm70_m8n8k4_store_test",
        DirectLaunchAbi::new(1, 0),
    );
    let spec = test_matrix_atom(
        8,
        8,
        4,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixScaleSupport::None,
    );
    let acc = emitter.mma_zero_atom(&spec).expect("sm_70 mma_zero");
    let smem = emitter.shared_alloc("out_tile", 16, 16 * 16 * 4);
    let stride_u32 = emitter.const_u32(16 * 4);
    emitter
        .mma_store_shared_atom(&spec, &acc, smem, stride_u32)
        .expect("sm_70 mma_store_shared must succeed");

    let dst_base = emitter.load_buf_base(0);
    let dst_off = emitter.const_u32(0);
    let stride_u64 = emitter.const_u64(16 * 4);
    let valid_m = emitter.const_u32(16);
    let valid_n = emitter.const_u32(16);
    emitter
        .mma_store_global_masked_atom(&spec, &acc, dst_base, dst_off, stride_u64, valid_m, valid_n)
        .expect("sm_70 mma_store_global_masked must succeed");

    let module = emitter.try_finish_module().expect("valid sm_70 PTX module");
    assert!(module.ptx.contains(".target sm_70"), "{}", module.ptx);
    assert_eq!(
        module.ptx.matches("st.shared.f32").count(),
        8,
        "expected 8 st.shared.f32 stores for F32x8:\n{}",
        module.ptx
    );
    assert_eq!(
        module.ptx.matches("st.global.v2.f32").count(),
        4,
        "expected 4 vectorized st.global.v2.f32 stores for F32x8:\n{}",
        module.ptx
    );
    assert_eq!(
        module.ptx.matches("st.global.f32").count(),
        8,
        "expected 8 masked fallback st.global.f32 stores for F32x8:\n{}",
        module.ptx
    );
}

#[test]
fn missing_mma_arms_fp8_sm89_int8_sm75_f16_acc_and_mxfp4_2x_selector_validation() {
    // 1. sm_89+ dense FP8 m16n8k32 (e4m3/e5m2, f32 & f16 acc, PTX 8.4+).
    let fp8_f32_spec = test_matrix_atom(
        16,
        8,
        32,
        MatrixElem::F8E4M3,
        MatrixElem::F8E4M3,
        MatrixElem::F32,
        MatrixScaleSupport::None,
    );
    let fp8_f16_spec = MatrixAtomSpec {
        acc: MatrixElem::F16,
        ..fp8_f32_spec.clone()
    };
    // Rejected on sm_86 and on sm_89 with PTX < 8.4.
    assert!(
        PtxEmitter::new(PtxTarget::SM86, "fp8_bad_sm", DirectLaunchAbi::new(1, 0))
            .mma_zero_atom(&fp8_f32_spec)
            .is_err()
    );
    assert!(PtxEmitter::new(
        PtxTarget::SM89.with_driver_max_ptx(8, 3),
        "fp8_bad_ptx",
        DirectLaunchAbi::new(1, 0),
    )
    .mma_zero_atom(&fp8_f32_spec)
    .is_err());
    let e89 = PtxEmitter::new(PtxTarget::SM89, "fp8_ok", DirectLaunchAbi::new(1, 0));
    let z = e89.const_u32(0);
    let a4 = e89
        .mma_pack_fragment_elem(MmaFragRole::A, MatrixElem::F8E4M3, &[z, z, z, z])
        .unwrap();
    let b2 = e89
        .mma_pack_fragment_elem(MmaFragRole::B, MatrixElem::F8E4M3, &[z, z])
        .unwrap();
    let acc_f32 = e89.mma_zero_atom(&fp8_f32_spec).unwrap();
    e89.mma_step_atom(
        &fp8_f32_spec,
        &MmaOperand::OpaqueFragment(a4),
        &MmaOperand::OpaqueFragment(b2),
        acc_f32,
        None,
    )
    .unwrap();
    for mixed in [
        MatrixAtomSpec {
            b: MatrixElem::F8E5M2,
            ..fp8_f32_spec
        },
        MatrixAtomSpec {
            a: MatrixElem::F8E5M2,
            ..fp8_f16_spec
        },
    ] {
        let lhs = e89
            .mma_pack_fragment_elem(MmaFragRole::A, mixed.a, &[z; 4])
            .unwrap();
        let rhs = e89
            .mma_pack_fragment_elem(MmaFragRole::B, mixed.b, &[z; 2])
            .unwrap();
        e89.mma_step_atom(
            &mixed,
            &MmaOperand::OpaqueFragment(lhs),
            &MmaOperand::OpaqueFragment(rhs),
            e89.mma_zero_atom(&mixed).unwrap(),
            None,
        )
        .unwrap();
    }
    let m89 = e89.try_finish_module().unwrap();
    assert!(m89.ptx.contains(".version 8.4\n"), "{}", m89.ptx);
    assert!(
        m89.ptx
            .contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"),
        "{}",
        m89.ptx
    );
    assert!(
        m89.ptx
            .contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32"),
        "{}",
        m89.ptx
    );
    assert!(
        m89.ptx
            .contains("mma.sync.aligned.m16n8k32.row.col.f16.e5m2.e4m3.f16"),
        "{}",
        m89.ptx
    );

    // 2. sm_75+ INT8 m8n8k16 (2x s32 acc, 1-word A and B).
    let s8_sm75_spec = test_matrix_atom(
        8,
        8,
        16,
        MatrixElem::S8,
        MatrixElem::S8,
        MatrixElem::S32,
        MatrixScaleSupport::None,
    );
    assert!(
        PtxEmitter::new(PtxTarget::SM70, "s8_bad", DirectLaunchAbi::new(1, 0))
            .mma_zero_atom(&s8_sm75_spec)
            .is_err()
    );
    let e75 = PtxEmitter::new(PtxTarget::SM75, "s8_ok", DirectLaunchAbi::new(1, 0));
    let z75 = e75.const_u32(0);
    let a1 = e75
        .mma_pack_fragment_elem(MmaFragRole::A, MatrixElem::S8, &[z75])
        .unwrap();
    let b1 = e75
        .mma_pack_fragment_elem(MmaFragRole::B, MatrixElem::S8, &[z75])
        .unwrap();
    let acc75 = e75.mma_zero_atom(&s8_sm75_spec).unwrap();
    let _acc75 = e75
        .mma_step_atom(
            &s8_sm75_spec,
            &MmaOperand::OpaqueFragment(a1),
            &MmaOperand::OpaqueFragment(b1),
            acc75,
            None,
        )
        .unwrap();
    let m75 = e75.try_finish_module().unwrap();
    assert!(
        m75.ptx
            .contains("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32"),
        "{}",
        m75.ptx
    );

    // 3. sm_80+ f16-acc m16n8k16.row.col.f16.f16.f16.f16 (PtxMmaAcc::F16x2).
    let f16_acc_spec = test_matrix_atom(
        16,
        8,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixScaleSupport::None,
    );
    let e80 = PtxEmitter::new(PtxTarget::SM80, "f16_acc_ok", DirectLaunchAbi::new(1, 0));
    let z80 = e80.const_u32(0);
    let a4_80 = e80
        .mma_pack_fragment_elem(MmaFragRole::A, MatrixElem::F16, &[z80, z80, z80, z80])
        .unwrap();
    let b2_80 = e80
        .mma_pack_fragment_elem(MmaFragRole::B, MatrixElem::F16, &[z80, z80])
        .unwrap();
    let acc80 = e80.mma_zero_atom(&f16_acc_spec).unwrap();
    assert!(matches!(acc80, PtxMmaAcc::F16x2 { .. }));
    let _acc80 = e80
        .mma_step_atom(
            &f16_acc_spec,
            &MmaOperand::OpaqueFragment(a4_80),
            &MmaOperand::OpaqueFragment(b2_80),
            acc80,
            None,
        )
        .unwrap();
    let m80 = e80.try_finish_module().unwrap();
    assert!(
        m80.ptx
            .contains("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16"),
        "{}",
        m80.ptx
    );

    // 4. sm_120a MXFP4 scale_vec::2X + `{byte_id, tid}` range validation.
    let mxfp4_spec = test_matrix_atom(
        16,
        8,
        64,
        MatrixElem::MxFp4,
        MatrixElem::MxFp4,
        MatrixElem::F32,
        MatrixScaleSupport::BlockScaled {
            group_elems: 32,
            scale_vec_factor: 2,
            scale_format: MatrixScaleFormat::Ue8m0,
        },
    );
    let e120 = PtxEmitter::new(PtxTarget::SM120, "mxfp4_2x_ok", DirectLaunchAbi::new(1, 0));
    let z120 = e120.const_u32(0);
    let a4_mx = e120
        .mma_pack_fragment_elem(MmaFragRole::A, MatrixElem::MxFp4, &[z120, z120, z120, z120])
        .unwrap();
    let b2_mx = e120
        .mma_pack_fragment_elem(MmaFragRole::B, MatrixElem::MxFp4, &[z120, z120])
        .unwrap();
    let acc120 = e120.mma_zero_atom(&mxfp4_spec).unwrap();
    // Valid `{byte_id, tid}`: a in {0, 2} x {0..=1}, b in {0, 2} x {0..=3}.
    let mk_scales = |a_selector, b_selector| MmaScaleOperand {
        scale_a: z120,
        scale_b: z120,
        mode: ScaleVecMode::MxVec2xUe8m0,
        a_selector,
        b_selector,
    };
    let acc120 = e120
        .mma_step_atom(
            &mxfp4_spec,
            &MmaOperand::OpaqueFragment(a4_mx.clone()),
            &MmaOperand::OpaqueFragment(b2_mx.clone()),
            acc120,
            Some(mk_scales([2, 1], [2, 3])),
        )
        .unwrap();
    // Invalid byte_id=1 for 2X must be rejected.
    assert!(e120
        .mma_step_atom(
            &mxfp4_spec,
            &MmaOperand::OpaqueFragment(a4_mx.clone()),
            &MmaOperand::OpaqueFragment(b2_mx.clone()),
            acc120.clone(),
            Some(mk_scales([1, 0], [2, 3])),
        )
        .is_err());
    // Invalid tid_a=2 (> 1) must be rejected.
    assert!(e120
        .mma_step_atom(
            &mxfp4_spec,
            &MmaOperand::OpaqueFragment(a4_mx),
            &MmaOperand::OpaqueFragment(b2_mx),
            acc120,
            Some(mk_scales([0, 2], [2, 3])),
        )
        .is_err());
    let m120 = e120.try_finish_module().unwrap();
    assert!(
        m120.ptx.contains("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0"),
        "{}",
        m120.ptx
    );
    assert!(
        m120.ptx.contains("{2, 1}") && m120.ptx.contains("{2, 3}"),
        "{}",
        m120.ptx
    );
}

#[test]
fn exact_mma_scales_round_separately_and_explicit_fma_stays_fused() {
    let spec = test_matrix_atom(
        16,
        8,
        16,
        MatrixElem::F16,
        MatrixElem::F16,
        MatrixElem::F32,
        MatrixScaleSupport::None,
    );
    for exact in [false, true] {
        let e = PtxEmitter::new(PtxTarget::SM86, "scale_rows", DirectLaunchAbi::new(1, 0));
        e.set_exact_math(exact);
        let acc = e.mma_zero_atom(&spec).unwrap();
        let a = e.const_f32(1.5);
        let b = e.const_f32(0.5);
        assert_eq!(
            e.mma_scale_rows_atom(&spec, acc.clone(), a, b).unwrap(),
            acc
        );
        let fused = e.fma_f32(a, b, a);
        e.st_global_f32(e.load_buf_base(0), e.const_u32(0), fused);
        let module = e.try_finish_module().unwrap();
        assert_eq!(module.disable_fmad, exact);
        assert_eq!(validate_separate_rounding(&module.ptx).is_ok(), exact);
        assert_eq!(
            module.ptx.matches("mul.rn.f32 ").count(),
            if exact { 4 } else { 0 }
        );
        assert_eq!(
            module.ptx.matches("mul.f32 ").count(),
            if exact { 0 } else { 4 }
        );
        assert_eq!(module.ptx.matches("fma.rn.f32 ").count(), 1);
    }
}

#[test]
fn blackwell_sm120_sm121_mxfp8_block_scale_and_8bit_ldmatrix_trans_guard() {
    let mxfp8_spec = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 32,
        a: MatrixElem::MxFp8,
        b: MatrixElem::MxFp8,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::BlockScaled {
            group_elems: 32,
            scale_vec_factor: 1,
            scale_format: MatrixScaleFormat::Ue8m0,
        },
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    // MXFP8 block-scaled MMA is supported on sm_120a and sm_121a (and rejected on sm_90 / sm_89).
    for (target, expected_ver, expected_tgt) in [
        (PtxTarget::SM120, ".version 8.7\n", ".target sm_120a\n"),
        (PtxTarget::SM121, ".version 8.8\n", ".target sm_121a\n"),
    ] {
        let e = PtxEmitter::new(target, "mxfp8_blk", DirectLaunchAbi::new(1, 0));
        assert!(e.supports_matrix_atom(&mxfp8_spec));
        let acc = e.mma_zero(&mxfp8_spec).unwrap();
        let a_w = [
            e.const_u32(1),
            e.const_u32(2),
            e.const_u32(3),
            e.const_u32(4),
        ];
        let b_w = [e.const_u32(5), e.const_u32(6)];
        let a_op = MmaOperand::OpaqueFragment(
            e.mma_pack_fragment(MmaFragRole::A, MatrixElem::MxFp8, &a_w)
                .unwrap(),
        );
        let b_op = MmaOperand::OpaqueFragment(
            e.mma_pack_fragment(MmaFragRole::B, MatrixElem::MxFp8, &b_w)
                .unwrap(),
        );
        let sc =
            MmaScaleOperand::for_spec(&mxfp8_spec, e.const_u32(0x7f), e.const_u32(0x7f)).unwrap();
        assert_eq!(sc.mode, ScaleVecMode::MxVec1xUe8m0);
        let _ = e
            .mma_step(&mxfp8_spec, &a_op, &b_op, acc, Some(sc))
            .unwrap();
        let m = e.try_finish_module().unwrap();
        assert!(m.ptx.contains(expected_ver), "{}", m.ptx);
        assert!(m.ptx.contains(expected_tgt), "{}", m.ptx);
        assert!(
            m.ptx.contains(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0"
            ),
            "{}",
            m.ptx
        );
    }

    // Rejected on sm_90 and sm_86.
    for bad in [PtxTarget::SM90, PtxTarget::SM86] {
        let e = PtxEmitter::new(bad, "mxfp8_bad", DirectLaunchAbi::new(1, 0));
        assert!(!e.supports_matrix_atom(&mxfp8_spec));
        assert!(e.mma_zero(&mxfp8_spec).is_err());
    }

    // 8-bit `ldmatrix.trans.m8n8.shared.b16` guard: must fail closed for FP8/S8 B with transpose=false.
    let fp8_dense = MatrixAtomSpec::new_dense(
        16,
        8,
        32,
        MatrixElem::F8E4M3,
        MatrixElem::F8E4M3,
        MatrixElem::F32,
        MatrixAtomScope::Subgroup,
        Some(32),
        MatrixLayoutTransparency::ExplicitLaneMap,
    );
    let e = PtxEmitter::new(
        PtxTarget::SM120,
        "fp8_trans_guard",
        DirectLaunchAbi::new(1, 0),
    );
    let smem_a = e.shared_alloc("sa", 16, 1024);
    let smem_b = e.shared_alloc("sb", 16, 1024);
    let acc = e.mma_zero(&fp8_dense).unwrap();
    let a_ok = MmaOperand::SmemTile {
        offset: smem_a,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F8E4M3,
    };
    let b_bad = MmaOperand::SmemTile {
        offset: smem_b,
        row_stride_bytes: 32,
        transpose: false,
        elem_dtype: MatrixElem::F8E4M3,
    };
    let err = e
        .mma_step(&fp8_dense, &a_ok, &b_bad, acc, None)
        .expect_err("ldmatrix.trans.b16 must fail closed on 8-bit FP8 B");
    assert!(err.contains("corrupts 8-bit/4-bit"), "{err}");
}

#[test]
fn ptx_mma_zero_resets_each_product() {
    let e = PtxEmitter::new(PtxTarget::SM80, "product", DirectLaunchAbi::new(1, 0));
    let f = test_matrix_atom(
        16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, MatrixScaleSupport::None,
    );
    let i = test_matrix_atom(
        16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, MatrixScaleSupport::None,
    );
    // One CTA can run many independent QK and PV products. Each accumulator
    // is written in place and must start from zero on every dynamic iteration.
    e.for_loop_u32(e.const_u32(0), e.const_u32(2), e.const_u32(1), None, |b, _| {
        b.mma_zero_atom(&f)?;
        b.mma_zero_atom(&i)?;
        Ok(())
    }).unwrap();
    let ptx = e.try_finish().unwrap();
    let body = ptx.split_once("L_for_head_").unwrap().1
        .split_once("bra L_for_head_").unwrap().0;
    for op in ["mov.f32 %f", "mov.s32 %rs"] {
        assert_eq!(body.matches(op).count(), 4, "{ptx}");
    }
}
