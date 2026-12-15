use super::*;

#[test]
fn ptx_shifts_mask_count_mod_32_and_trig_uses_cody_waite_reduction() {
    let emitter = PtxEmitter::new(
        PtxArch::Sm120,
        "ptx_shift_and_trig",
        DirectLaunchAbi::new(1, 3),
    );
    let a = emitter.load_param_u32(0);
    let sh = emitter.load_param_u32(1);
    let l = emitter.shl_u32(a, sh);
    let r = emitter.shr_u32(l, sh);
    let x = emitter.load_param_f32(2);
    let s = emitter.sin_f32(x);
    let c = emitter.cos_f32(x);
    let sum = emitter.add_f32(s, c);
    let out = emitter.load_buf_base(0);
    let z = emitter.const_u32(0);
    emitter.st_global_u32(out, z, r);
    emitter.st_global_f32(out, z, sum);

    let ptx = emitter.try_finish().expect("valid PTX");
    assert!(
        ptx.matches("and.b32 ").count() >= 2 && ptx.contains(", 31;"),
        "PTX shl_u32/shr_u32 must mask shift count with `& 31`:\n{ptx}"
    );
    assert!(
        ptx.matches("cvt.rni.f32.f32").count() == 2
            && ptx.matches("fma.rn.f32").count() == 4
            && ptx.contains("sin.approx.f32")
            && ptx.contains("cos.approx.f32"),
        "PTX sin_f32/cos_f32 must emit Cody-Waite 2*pi reduction before sin/cos.approx.f32:\n{ptx}"
    );

    // Verify Cody-Waite reduction accuracy at 128K RoPE position.
    const INV_TWO_PI: f32 = (1.0_f64 / std::f64::consts::TAU) as f32;
    const TWO_PI_HI: f32 = std::f64::consts::TAU as f32;
    const TWO_PI_LO: f32 = (std::f64::consts::TAU - (TWO_PI_HI as f64)) as f32;
    for &pos in &[0.0_f32, 32768.0, 131072.0, -131072.5] {
        let k = (pos * INV_TWO_PI).round_ties_even();
        let r1 = k.mul_add(-TWO_PI_HI, pos);
        let red = k.mul_add(-TWO_PI_LO, r1);
        let ref_sin = (pos as f64).sin() as f32;
        let ref_cos = (pos as f64).cos() as f32;
        assert!(
            (red.sin() - ref_sin).abs() < 1e-5,
            "sin({pos}) drift: reduced={} vs ref={}",
            red.sin(),
            ref_sin
        );
        assert!(
            (red.cos() - ref_cos).abs() < 1e-5,
            "cos({pos}) drift: reduced={} vs ref={}",
            red.cos(),
            ref_cos
        );
    }
}

#[test]
fn ptx_native_f16x2_unpack_ieee_cmp_and_sat_cvt() {
    let emitter = PtxEmitter::new(
        PtxArch::Sm120,
        "native_float_ops",
        DirectLaunchAbi::new(0, 0),
    );
    let packed = emitter.const_u32(0x3C00_3800);
    let [lo, hi] = emitter.unpack_f16x2_to_f32(packed);
    let p_eq = emitter.cmp_f32_ieee(SimtCmp::Eq, lo, hi).unwrap();
    let p_ne = emitter.cmp_f32_ieee(SimtCmp::Ne, lo, hi).unwrap();
    let p_lt = emitter.cmp_f32_ieee(SimtCmp::Lt, lo, hi).unwrap();
    let _ = emitter.and_pred(emitter.and_pred(p_eq, p_ne), p_lt);
    let _ = emitter.cvt_f32_to_u32_rz_sat(lo).unwrap();
    let _ = emitter.cvt_f32_to_s32_rz_sat(hi).unwrap();
    let ptx = emitter.finish();
    assert!(
        ptx.contains("mov.b32 {%rh0, %rh1}, %r0;"),
        "missing packed f16x2 unpack:\n{ptx}"
    );
    assert!(ptx.contains("setp.eq.f32"), "missing setp.eq.f32:\n{ptx}");
    assert!(
        ptx.contains("setp.neu.f32"),
        "missing unordered setp.neu.f32:\n{ptx}"
    );
    assert!(ptx.contains("setp.lt.f32"), "missing setp.lt.f32:\n{ptx}");
    assert!(
        ptx.contains("cvt.rzi.u32.f32"),
        "missing cvt.rzi.u32.f32:\n{ptx}"
    );
    assert!(
        ptx.contains("cvt.rzi.s32.f32"),
        "missing cvt.rzi.s32.f32:\n{ptx}"
    );
    assert!(
        ptx.contains("setp.num.f32"),
        "missing NaN guard setp.num.f32:\n{ptx}"
    );
}

#[test]
fn set_exact_math_uses_rn_rsqrt_and_non_ftz_exp2() {
    let emit_with = |exact: bool| -> String {
        let e = PtxEmitter::new(
            PtxTarget::SM120,
            "exact_math_ptx",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        e.set_exact_math(exact);
        let out = e.load_buf_base(0);
        let x = e.const_f32(1.5);
        let e1 = e.exp2_f32(x);
        let e2 = e.exp2_f32(e1);
        let r = e.rsqrt_f32(e2);
        e.st_global_f32(out, e.const_u32(0), r);
        e.finish()
    };

    let fast = emit_with(false);
    assert!(
        fast.contains("ex2.approx.f32"),
        "Standard SM120 mode should emit ex2.approx.f32:\n{fast}"
    );
    assert!(
        fast.contains("rsqrt.approx.f32"),
        "Standard mode should emit rsqrt.approx.f32:\n{fast}"
    );

    let exact = emit_with(true);
    assert!(
        exact.contains("ex2.approx.f32"),
        "Exact mode should emit non-ftz ex2.approx.f32:\n{exact}"
    );
    assert!(
        !exact.contains("rsqrt.approx.f32"),
        "Exact mode must NOT emit rsqrt.approx.f32:\n{exact}"
    );
    assert!(
        exact.contains("sqrt.rn.f32") && exact.contains("rcp.rn.f32"),
        "Exact mode must emit IEEE sqrt.rn.f32 + rcp.rn.f32 for rsqrt:\n{exact}"
    );
}

#[test]
fn exact_math_log_cos_sin_never_emit_approx_instructions() {
    let emit_with = |exact: bool| -> String {
        let e = PtxEmitter::new(
            PtxTarget::SM120,
            "exact_trig_log_ptx",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_exact_math(exact);
        let out = e.load_buf_base(0);
        let x = e.ld_global_f32(out, e.const_u32(0));
        let l = e.log_f32(x);
        let c = e.cos_f32(l);
        let s = e.sin_f32(c);
        e.st_global_f32(out, e.const_u32(0), s);
        e.finish()
    };

    let fast = emit_with(false);
    assert!(fast.contains("lg2.approx.f32"), "{fast}");
    assert!(fast.contains("cos.approx.f32"), "{fast}");
    assert!(fast.contains("sin.approx.f32"), "{fast}");

    let exact = emit_with(true);
    assert!(
        !exact.contains("lg2.approx")
            && !exact.contains("cos.approx")
            && !exact.contains("sin.approx"),
        "Exact mode log/cos/sin must NEVER emit .approx PTX instructions:\n{exact}"
    );
}

#[test]
fn exact_exp_f32_uses_cody_waite_and_distinguishes_adjacent_inputs() {
    let emit_exp = |exact: bool| -> String {
        let e = PtxEmitter::new(
            PtxTarget::SM120,
            "exact_exp_ptx",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_exact_math(exact);
        let out = e.load_buf_base(0);
        let x = e.ld_global_f32(out, e.const_u32(0));
        let y = e.exp_f32(x);
        e.st_global_f32(out, e.const_u32(0), y);
        e.finish()
    };

    let fast = emit_exp(false);
    assert!(
        fast.contains("ex2.approx.f32"),
        "Standard mode should use fast ex2.approx.f32:\n{fast}"
    );

    let exact = emit_exp(true);
    assert!(
        !exact.contains("ex2.approx"),
        "Exact mode exp_f32 must NOT collapse via x * LOG2_E -> ex2.approx:\n{exact}"
    );
    assert!(
        exact.contains("0f3F317200")
            && exact.contains("0f35BFBE8E")
            && exact.contains("0f3E2AAA8F")
            && exact.contains("0fBB355215")
            && exact.contains("0f7FC00000")
            && exact.contains("div.rn.f32")
            && !exact.contains("fma.rn.f32"),
        "Exact mode exp_f32 must emit the exact Sun/FreeBSD language recipe (no FMA, canonical qNaN):\n{exact}"
    );

    // Verify the exact language recipe evaluated with identical IEEE-754 f32 ops
    // matches source bit-for-bit on `-0.3f`, adjacent `0x42480002` vs `0x42480003`,
    // and canonicalizes NaN payloads (`0x7fc00001 -> 0x7fc00000`).
    let eval_exact_ptx_exp = |bits: u32| -> u32 {
        let x = f32::from_bits(bits);
        let abs_bits = bits & 0x7FFF_FFFF;
        let negative = (bits & 0x8000_0000) != 0;
        let nan = abs_bits > 0x7F80_0000;
        let overflow = !negative && abs_bits >= 0x42B1_7218;
        let underflow = negative && abs_bits > 0x42CF_F1B5;
        let reduces = abs_bits > 0x3EB1_7218;
        let medium = abs_bits < 0x3F85_1592;
        let tiny = abs_bits < 0x3900_0000;

        let medium_hi = x - f32::from_bits(if negative { 0xBF31_7200 } else { 0x3F31_7200 });
        let medium_lo = f32::from_bits(if negative { 0xB5BF_BE8E } else { 0x35BF_BE8E });
        let medium_k = if negative { -1i32 } else { 1i32 };

        let half = f32::from_bits(if negative { 0xBF00_0000 } else { 0x3F00_0000 });
        let large_k_arg = f32::from_bits(0x3FB8_AA3B) * x + half;
        let large_k = if large_k_arg.is_nan() {
            0i32
        } else {
            large_k_arg as i32
        };
        let large_kf = large_k as f32;
        let large_hi = x - large_kf * f32::from_bits(0x3F31_7200);
        let large_lo = large_kf * f32::from_bits(0x35BF_BE8E);

        let hi = if medium { medium_hi } else { large_hi };
        let lo = if medium { medium_lo } else { large_lo };
        let k = if reduces {
            if medium {
                medium_k
            } else {
                large_k
            }
        } else {
            0
        };
        let r = if reduces { hi - lo } else { x };

        let one = 1.0f32;
        let two = 2.0f32;
        let t = r * r;
        let c = r - t * (f32::from_bits(0x3E2A_AA8F) + t * f32::from_bits(0xBB35_5215));
        let rc = r * c;
        let unreduced = one - ((rc / (c - two)) - r);
        let y = one - ((lo - (rc / (two - c))) - hi);

        let deep = k < -125;
        let field = k + if deep { 227 } else { 127 };
        let twopk = f32::from_bits((field as u32) << 23);
        let mut scaled = y * twopk;
        if deep {
            scaled *= f32::from_bits(0x0D80_0000);
        }
        if k == 128 {
            scaled = (y * two) * f32::from_bits(0x7F00_0000);
        }
        let mut ordinary = if k == 0 { unreduced } else { scaled };
        if tiny {
            ordinary = one + x;
        }
        if overflow {
            ordinary = f32::from_bits(0x7F80_0000);
        }
        if underflow {
            ordinary = 0.0f32;
        }
        if nan {
            0x7FC0_0000
        } else {
            ordinary.to_bits()
        }
    };
    assert_eq!(
        eval_exact_ptx_exp((-0.3f32).to_bits()),
        0x3f3d_a643,
        "exp(-0.3f) must match language source bit-for-bit (0x3f3da643)"
    );
    let out_a = eval_exact_ptx_exp(0x4248_0002);
    let out_b = eval_exact_ptx_exp(0x4248_0003);
    assert_eq!(out_a, 0x638c_8865, "0x42480002 must yield 0x638c8865");
    assert_eq!(out_b, 0x638c_8888, "0x42480003 must yield 0x638c8888");
    assert_ne!(out_a, out_b);
    assert_eq!(
        eval_exact_ptx_exp(0x7fc0_0001),
        0x7fc0_0000,
        "NaN payload 0x7fc00001 must canonicalize to 0x7fc00000"
    );
}

#[test]
fn ptx_constant_shift_folding_and_native_signed_atomics() {
    let e = PtxEmitter::new(
        PtxTarget::from_sm_code(120),
        "shift_and_atom_s32",
        DirectLaunchAbi::new(1, 0),
    );
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let x = e.ld_global_u32(base, z, false);
    let c4 = e.const_u32(4);
    let c35 = e.const_u32(35); // folds mod 32 -> 3
    let shl = e.shl_u32(x, c4);
    let shr = e.shr_u32(shl, c35);
    let ash = e.shr_i32(shr, c4);
    let dyn_sh = e.tid_x();
    let dyn_res = e.shr_u32(ash, dyn_sh);
    let max_old = e
        .atomic_rmw_u32(AtomicRmw::MaxS32, MemScope::Device, base, z, dyn_res, None)
        .expect("MaxS32");
    let min_old = e
        .atomic_rmw_u32(
            AtomicRmw::MinS32,
            MemScope::Device,
            base,
            e.const_u32(4),
            max_old,
            None,
        )
        .expect("MinS32");
    e.st_global_u32(base, e.const_u32(8), min_old);
    let ptx = e.finish();

    // Constant shifts emit immediate shift amounts with zero `and.b32 ..., 31`.
    assert!(ptx.contains("shl.b32 %r"), "missing shl.b32:\n{ptx}");
    assert!(ptx.contains(", 4;"), "expected immediate shift 4:\n{ptx}");
    assert!(
        ptx.contains("shr.u32 %r") && ptx.contains(", 3;"),
        "expected shift 35 folded to immediate 3:\n{ptx}"
    );
    assert!(
        ptx.contains("shr.s32 %r") && ptx.contains(", 4;"),
        "expected shr.s32 immediate 4:\n{ptx}"
    );
    // Only the 1 dynamic shift should emit `and.b32 ..., 31;`.
    assert_eq!(
        ptx.matches(", 31;").count(),
        1,
        "expected exactly 1 dynamic shift mask:\n{ptx}"
    );
    // Native signed atomics with legal PTX syntax (`atom.acq_rel.{scope}.global.<op>.<type>`).
    assert!(
        ptx.contains("atom.acq_rel.gpu.global.max.s32 "),
        "expected native atom.acq_rel.gpu.global.max.s32:\n{ptx}"
    );
    assert!(
        ptx.contains("atom.acq_rel.gpu.global.min.s32 "),
        "expected native atom.acq_rel.gpu.global.min.s32:\n{ptx}"
    );
    assert!(
        !ptx.contains("atom.global."),
        "must never emit illegal atom.global.<scope> syntax:\n{ptx}"
    );
    assert!(
        !ptx.contains("cas.b32"),
        "MaxS32/MinS32 must not emit CAS retry loop:\n{ptx}"
    );
}

#[test]
fn ptx_div_rem_u64_emit_zero_divisor_guards_and_unknown_sm_fails_closed() {
    let e = PtxEmitter::new(PtxTarget::SM86, "div_rem_u64_guard", DirectLaunchAbi::new(1, 2));
    let base = e.load_buf_base(0);
    let a = e.load_param_u64(0);
    let b = e.load_param_u64(1);
    let q = e.div_u64(a, b);
    let r = e.rem_u64(a, b);
    let r0 = e.rem_u64_u32(a, 0);
    let sum = e.add_u32(e.cvt_u64_to_u32(e.sub_u64(q, r)), r0);
    e.st_global_u32(base, e.const_u32(0), sum);
    let m = e.try_finish_module().expect("valid PTX");
    assert_eq!(
        m.ptx.matches("setp.ne.u64 ").count(),
        2,
        "div_u64 and rem_u64 must each guard zero divisor with setp.ne.u64:\n{}",
        m.ptx
    );
    assert!(
        m.ptx.contains("selp.u64 ") && m.ptx.contains("div.u64 ") && m.ptx.contains("rem.u64 "),
        "div_u64/rem_u64 must substitute safe divisor 1 and return 0 on b==0:\n{}",
        m.ptx
    );

    // Unknown SM fails closed with zero hardcoded fallback literals.
    let unknown = PtxTarget::from_sm_code(999);
    assert!(unknown.try_max_smem_bytes().is_none());
    assert!(unknown.try_max_ctas_per_sm().is_none());
    assert!(unknown.try_max_warps_per_sm().is_none());
    assert!(unknown.try_baseline_ptx_version().is_none());
    let bad = PtxEmitter::new(unknown, "bad_sm", DirectLaunchAbi::new(1, 0));
    assert!(bad.try_finish_module().is_err());
}

#[test]
fn sm86_e2m1x2_f16x2_lut_emits_prmt_lop3_and_matches_all_256_bytes_bit_exact() {
    let emitter = PtxEmitter::new(
        PtxArch::Sm86,
        "test_e2m1_lut_sm86",
        DirectLaunchAbi {
            buffer_count: 1,
            word_count: 0,
        },
    );
    let base = emitter.load_buf_base(0);
    let tid = emitter.tid_x();
    let word = emitter.ld_global_u32(base, tid, false);
    let zero_h2 = emitter.bitcast_u32_to_f16x2(emitter.const_u32(0));
    let mut h2_acc = zero_h2;
    for pair_idx in 0..4u8 {
        assert!(
            emitter.cvt_e2m1x2_f16x2(word, pair_idx).is_err(),
            "sm_86 must not emit SM120-only cvt.rn.f16x2.e2m1x2"
        );
        let decoded = emitter
            .decode_e2m1x2_f16x2_lut(word, pair_idx)
            .expect("PtxEmitter must provide fast prmt.b32 LUT decode on sm_86");
        // Feed decoded F16x2 directly into `fma_f16x2` so `EmissionVerifier::new_strict()`
        // verifies both the SSA use of `word` and the SSA def of `decoded`.
        h2_acc = emitter.fma_f16x2(decoded, decoded, h2_acc);
        let u = emitter
            .bitcast_f16x2_to_u32(decoded)
            .expect("bitcast_f16x2_to_u32");
        emitter.st_global_u32(base, emitter.const_u32(u32::from(pair_idx) * 4), u);
    }
    let f_scalar = emitter
        .decode_e2m1_f32(word)
        .expect("PtxEmitter must provide fast prmt.b32 scalar E2M1 decode on sm_86");
    let f_sum = emitter.add_f32(emitter.f16x2_sum_to_f32(h2_acc), f_scalar);
    emitter.st_global_f32(base, emitter.const_u32(16), f_sum);
    let ptx = emitter.finish();
    assert!(
        ptx.contains("prmt.b32") && ptx.contains("0x3E3C3800, 0x46444240"),
        "sm_86 LUT decode must use prmt.b32 8-byte LUT:\n{ptx}"
    );
    assert!(
        ptx.contains("lop3.b32"),
        "sm_86 LUT decode must use lop3.b32:\n{ptx}"
    );
    assert!(
        !ptx.contains("bra ")
            && !ptx.contains("setp.")
            && !ptx.contains("selp.")
            && !ptx.contains("ld.shared")
            && !ptx.contains("ld.const")
            && !ptx.contains("cvt.rn.f16x2.e2m1x2"),
        "sm_86 LUT decode must have 0 branches/predicates/SMEM/const loads and 0 SM120 cvt:\n{ptx}"
    );

    // Exhaustive numerical + bit-exact verification of all 16 E2M1 4-bit codes (`0x0..=0xF`)
    // against exact IEEE-754 values `[±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6]`.
    const E2M1_F16_BITS: [u16; 16] = [
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600, 0x8000, 0xB800, 0xBC00,
        0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
    ];
    const E2M1_F32_VALUES: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for code in 0..16usize {
        let h = E2M1_F16_BITS[code];
        let sign = u32::from((h >> 15) & 1) << 31;
        let exp = u32::from((h >> 10) & 0x1F);
        let frac = u32::from(h & 0x3FF);
        let f32_bits = if exp == 0 {
            sign
        } else {
            sign | ((exp + 112) << 23) | (frac << 13)
        };
        assert_eq!(
            f32_bits,
            E2M1_F32_VALUES[code].to_bits(),
            "E2M1 code 0x{code:X} F16 table entry must match exact IEEE-754 value"
        );
    }
    let prmt_lut = |sel: u32| -> u32 {
        let table: [u8; 8] = [0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46];
        let mut out = 0u32;
        for byte_i in 0..4u32 {
            let idx = ((sel >> (byte_i * 4)) & 0x7) as usize;
            out |= u32::from(table[idx]) << (byte_i * 8);
        }
        out
    };
    let shift_i32 = |v: u32, delta: i32| -> u32 {
        if delta == 0 {
            v
        } else if delta > 0 {
            v << (delta as u32)
        } else {
            v >> ((-delta) as u32)
        }
    };
    for pair_idx in 0..4u8 {
        let p = i32::from(pair_idx) * 8;
        for byte in 0..=255u32 {
            // Fill other bytes with non-zero noise to verify zero bit-bleed across bytes.
            let noise = 0xA55A_FF3Cu32 & !(0xFFu32 << (u32::from(pair_idx) * 8));
            let packed = noise | (byte << (u32::from(pair_idx) * 8));
            let t0_raw = shift_i32(packed, 4 - p);
            let t1_raw = shift_i32(packed, 8 - p);
            let t0 = t0_raw & 0x0070;
            let sel = t0 | (t1_raw & 0x7000);
            let mag = prmt_lut(sel);
            let sg0 = shift_i32(packed, 12 - p);
            let sg1 = shift_i32(packed, 24 - p);
            let with_s0 = mag | (sg0 & 0x8000);
            let got = with_s0 | (sg1 & 0x8000_0000);
            let lo = E2M1_F16_BITS[(byte & 0xF) as usize];
            let hi = E2M1_F16_BITS[((byte >> 4) & 0xF) as usize];
            let expected = u32::from(lo) | (u32::from(hi) << 16);
            assert_eq!(
                got, expected,
                "bit-exact mismatch for pair_idx={pair_idx}, byte=0x{byte:02X}: got 0x{got:08X}, expected 0x{expected:08X}"
            );
        }
    }
}

#[test]
fn exact_math_sets_disable_fmad_and_emits_nan_propagating_max_f32() {
    let build = |target: PtxTarget, exact: bool| -> PtxModule {
        let e = PtxEmitter::new(target, "exact_max", DirectLaunchAbi::new(1, 0));
        e.set_exact_math(exact);
        let out = e.load_buf_base(0);
        let a = e.const_f32(1.0);
        let b = e.const_f32(2.0);
        let m = e.max_f32(a, b);
        e.st_global_f32(out, e.const_u32(0), m);
        e.try_finish_module().expect("valid PTX module")
    };

    // Standard mode: disable_fmad=false, plain max.f32.
    let std_m = build(PtxTarget::SM86, false);
    assert!(!std_m.disable_fmad);
    assert!(std_m.ptx.contains("max.f32 "), "{}", std_m.ptx);
    assert!(!std_m.ptx.contains("max.NaN.f32"), "{}", std_m.ptx);

    // Exact mode on sm_80+: disable_fmad=true, native max.NaN.f32.
    let exact_sm80 = build(PtxTarget::SM80, true);
    assert!(exact_sm80.disable_fmad);
    assert!(
        exact_sm80.ptx.contains("max.NaN.f32 "),
        "{}",
        exact_sm80.ptx
    );

    // Exact mode on sm_75: disable_fmad=true, NaN-propagating emulation (no max.NaN.f32!).
    let exact_sm75 = build(PtxTarget::SM75, true);
    assert!(exact_sm75.disable_fmad);
    assert!(
        !exact_sm75.ptx.contains("max.NaN.f32"),
        "{}",
        exact_sm75.ptx
    );
    assert!(
        exact_sm75.ptx.contains("setp.nan.f32 ") && exact_sm75.ptx.contains("selp.f32 "),
        "{}",
        exact_sm75.ptx
    );
}
