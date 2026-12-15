//! SSA scopes, exact word functions and scalar math.

use std::fmt::Write as _;

use super::*;
#[test]
fn nested_block_ssa_declarations_hoist_to_function_scope_and_shifts_mask_mod_32() {
    // 1. Cross-branch non-dominating uses of SSA values in `st_global_f32` must fail closed.
    let bad = MslEmitter::new(
        MslVersion::Metal3_2,
        "rt11_msl_non_dominating_reject",
        DirectLaunchAbi::new(1, 1),
    );
    let base = bad.load_buf_base(0);
    let z = bad.const_u32(0);
    let cond = bad.cmp_u32(SimtCmp::Eq, bad.tid_x(), z);
    let mut escaped_f32 = None;
    let mut escaped_ptr = None;
    bad.if_else(
        cond,
        |b| {
            let ptr = b.add_base_u64(base, b.const_u64(4));
            let val = b.ld_global_f32(ptr, z);
            escaped_f32 = Some(val);
            escaped_ptr = Some(ptr);
            Ok(())
        },
        |_| Ok(()),
    )
    .expect("if_else");
    bad.st_global_f32(escaped_ptr.unwrap(), z, escaped_f32.unwrap());
    let err = bad
        .try_finish()
        .expect_err("non-dominating cross-branch use in st_global_f32 must fail closed");
    assert!(
        err.contains("non-dominating use"),
        "expected non-dominating use error, got: {err}"
    );

    // 2. Properly structured mutable cells + nested shift masking emit valid MSL.
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "rt11_msl_scope_and_shifts",
        DirectLaunchAbi::new(1, 1),
    );
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let out_ptr = e.alloc_u64(base);
    let out_val = e.alloc_f32(e.const_f32(0.0));
    let cond = e.cmp_u32(SimtCmp::Eq, e.tid_x(), z);
    e.if_else(
        cond,
        |b| {
            let ptr = b.add_base_u64(base, b.const_u64(4));
            let val = b.ld_global_f32(ptr, z);
            let shifted = b.shl_u32(b.const_u32(1), b.load_param_u32(0));
            let unshifted = b.shr_u32(shifted, b.load_param_u32(0));
            b.st_global_u32(base, z, unshifted);
            b.assign_u64(out_ptr, ptr);
            b.assign_f32(out_val, val);
            Ok(())
        },
        |_| Ok(()),
    )
    .expect("if_else");
    e.st_global_f32(out_ptr, z, out_val);

    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("<< (u32_") && msl.contains("& 31u)") && msl.contains(">> (u32_"),
        "MSL shl_u32/shr_u32 must mask shift count with `& 31u`:\n{msl}"
    );
}

#[test]
fn metal_exact_word_functions_are_local_and_reused() {
    use seismic_lang::intrinsics::MathOp;
    use seismic_lang::reference_math::{ScalarOp, scalar_recipe};
    use seismic_lang::syntax::ast::BinaryOp;
    use seismic_lang::types::DType;

    let e = MslEmitter::new(MslVersion::Metal3_2, "math", DirectLaunchAbi::new(1, 0));
    e.set_exact_math(true);
    let add = scalar_recipe(ScalarOp::Binary(BinaryOp::Add), &[DType::F32; 2]);
    let fma = scalar_recipe(ScalarOp::Math(MathOp::Fma), &[DType::F32; 3]);
    let one = e.const_u32(1.0f32.to_bits());
    let cell = e.alloc_u32(one);
    e.if_else(
        e.cmp_u32(SimtCmp::Eq, e.tid_x(), e.const_u32(0)),
        |e| {
            let v = e.emit_word_recipe(&add, &[one, one])?;
            e.assign_u32(cell, v);
            Ok(())
        },
        |_| Ok(()),
    )
    .unwrap();
    let mut value = cell;
    for _ in 1..64 {
        value = e.emit_word_recipe(&add, &[value, one]).unwrap();
    }
    let result = e.emit_word_recipe(&fma, &[one, value, cell]).unwrap();
    e.st_global_u32(
        e.load_buf_base(0),
        e.mul_u32(e.tid_x(), e.const_u32(4)),
        result,
    );
    let module = e.try_finish_module().unwrap();
    assert!(module.require_safe_math);
    assert_eq!(module.required_version, MslVersion::Metal3_1);
    let (header, body) = module.msl.split_once("kernel void math(").unwrap();
    let (_, helpers) = header.split_once("using namespace metal;").unwrap();
    assert_eq!(helpers.matches("static inline uint ").count(), 2);
    assert!(helpers.contains("math_word_0(uint u32_0, uint u32_1)"));
    assert!(helpers.contains("math_word_1(uint u32_0, uint u32_1, uint u32_2)"));
    assert_eq!(body.matches("math_word_0(").count(), 64);
    assert_eq!(body.matches("math_word_1(").count(), 1);

    // The helpers are pure unsigned C++ expressions. Evaluate the emitted
    // bodies with Clang at compile time without a Metal device.
    #[cfg(target_os = "macos")]
    {
        use seismic_lang::reference_math::{ReferenceScalar, evaluate};
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let mut source = String::from("using uint = unsigned int;\n");
        source.push_str(&helpers.replace("static inline", "constexpr"));
        for [x, y, z] in [
            [0x3f80_0001, 0x3f7f_fffe, 0xbf80_0000],
            [1, 0x3f80_0000, 0x8000_0000],
            [0x8000_0000, 0x8000_0000, 0x8000_0000],
            [0x7f80_0001, 0xff80_0000, 0],
        ] {
            let args = [x, y, z].map(ReferenceScalar::F32);
            let sum = evaluate(&add, &args[..2]).unwrap().bits();
            let fused = evaluate(&fma, &args).unwrap().bits();
            writeln!(source, "static_assert(math_word_0({x}u,{y}u) == {sum}u);").unwrap();
            writeln!(
                source,
                "static_assert(math_word_1({x}u,{y}u,{z}u) == {fused}u);"
            )
            .unwrap();
        }
        let mut child = Command::new("clang++")
            .args(["-std=c++17", "-fsyntax-only", "-x", "c++", "-"])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(source.as_bytes())
            .unwrap();
        assert!(child.wait().unwrap().success());
    }
}

#[test]
fn set_exact_math_toggles_metal_precise_transcendentals() {
    let emit_with = |exact: bool| -> String {
        let e = MslEmitter::new(
            MslVersion::Metal3_2,
            "exact_math_msl",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_exact_math(exact);
        let out = e.load_buf_base(0);
        let x = e.const_f32(1.5);
        let a = e.exp_f32(x);
        let b = e.exp2_f32(a);
        let c = e.log_f32(b);
        let d = e.cos_f32(c);
        let f = e.sin_f32(d);
        let g = e.rsqrt_f32(f);
        let h = e.sqrt_f32(g);
        e.st_global_f32(out, e.const_u32(0), h);
        e.try_finish().expect("try_finish")
    };

    let fast = emit_with(false);
    assert!(
        !fast.contains("metal::precise::"),
        "Standard mode must NOT emit metal::precise:: transcendentals:\n{fast}"
    );
    assert!(fast.contains("exp(f32_"), "fast exp missing:\n{fast}");
    assert!(fast.contains("exp2(f32_"), "fast exp2 missing:\n{fast}");
    assert!(fast.contains("rsqrt(f32_"), "fast rsqrt missing:\n{fast}");

    let exact = emit_with(true);
    for name in [
        "metal::precise::exp(",
        "metal::precise::exp2(",
        "metal::precise::log(",
        "metal::precise::cos(",
        "metal::precise::sin(",
        "metal::precise::rsqrt(",
        "metal::precise::sqrt(",
    ] {
        assert!(
            exact.contains(name),
            "Exact mode must emit {name}:\n{exact}"
        );
    }
}

#[test]
fn m2_non_escaping_inner_block_ssa_stays_block_local_without_prolog_hoisting() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "m2_scoped_ssa",
        DirectLaunchAbi::new(1, 0),
    );
    let base = e.load_buf_base(0);
    let z = e.const_u32(0);
    let limit = e.const_u32(8);
    let step = e.const_u32(1);
    let acc = e.alloc_f32(e.const_f32(0.0));

    e.for_loop_u32(z, limit, step, None, |b, i| {
        let off = b.mul_u32(i, b.const_u32(4));
        let local_ptr = b.add_base_u64(base, b.cvt_u32_to_u64(off));
        let loaded = b.ld_global_f32(local_ptr, z);
        let scaled = b.fma_f32(loaded, b.const_f32(2.0), acc);
        b.assign_f32(acc, scaled);
        Ok(())
    })
    .expect("for_loop_u32");
    e.st_global_f32(base, z, acc);

    let msl = e.try_finish().expect("try_finish");
    let loop_pos = msl.find("for (uint ").expect("for loop present");
    let prolog = &msl[..loop_pos];
    let loop_body = &msl[loop_pos..];

    // Non-escaping loop-local SSA temporaries and pointers must NOT be hoisted
    // to mutable function-scope prolog declarations.
    assert!(
        !prolog.contains("ptr_0 = nullptr;"),
        "non-escaping loop-local ptr must not be hoisted to prolog:\n{msl}"
    );
    assert!(
        !prolog.contains("    float f32_2 = 0.0f;\n")
            && !prolog.contains("    float f32_3 = 0.0f;\n"),
        "non-escaping loop-local f32 temporaries must not be hoisted to prolog:\n{msl}"
    );
    assert!(
        loop_body.contains("        auto ptr_0 = "),
        "non-escaping loop-local ptr must be declared block-locally with auto:\n{msl}"
    );
    assert!(
        loop_body.contains("        const float f32_"),
        "non-escaping loop-local f32 temporaries must be declared block-locally as const:\n{msl}"
    );
    assert!(
        loop_body.contains("        const uint u32_"),
        "non-escaping loop-local u32 temporaries must be declared block-locally as const:\n{msl}"
    );
}

#[test]
fn msl_exact_max_f32_nan_propagation_and_u64_div_rem_zero_guards() {
    let e = MslEmitter::new(
        MslVersion::Metal3_2,
        "msl_exact_max_and_div64",
        DirectLaunchAbi::new(1, 2),
    );
    e.set_exact_math(true);
    let base = e.load_buf_base(0);
    let a = e.load_param_u64(0);
    let b = e.load_param_u64(1);
    let q = e.div_u64(a, b);
    let r = e.rem_u64(a, b);
    let r0 = e.rem_u64_u32(a, 0);
    let fa = e.load_param_f32(0);
    let fb = e.load_param_f32(1);
    let mx = e.max_f32(fa, fb);
    e.st_global_u32(base, e.const_u32(0), e.add_u32(e.cvt_u64_to_u32(e.sub_u64(q, r)), r0));
    e.st_global_f32(base, e.const_u32(4), mx);
    let msl = e.try_finish().expect("try_finish");
    assert!(
        msl.contains("isnan(") && msl.contains("fmax("),
        "exact_math max_f32 must propagate NaN via isnan check:\n{msl}"
    );
    assert!(
        msl.contains("!= 0ul) ? (") && msl.contains(" / ") && msl.contains(" % "),
        "div_u64/rem_u64 must emit zero-divisor guards:\n{msl}"
    );
}
