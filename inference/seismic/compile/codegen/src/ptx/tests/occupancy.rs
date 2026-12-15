use super::*;
use crate::ptx::occupancy::{cap_min_ctas_per_sm_for_regs, estimate_ptx_peak_live_regs};

#[test]
fn minnctapersm_capped_by_exact_ptx_liveness_and_never_forces_spills() {
    // 1. Low-register kernel (<= 64 live 32-bit regs) with 128 threads preserves `.minnctapersm 8`.
    let low = PtxEmitter::new(
        PtxArch::Sm120,
        "low_reg_kernel",
        DirectLaunchAbi {
            buffer_count: 2,
            word_count: 1,
        },
    );
    low.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 8,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let b0 = low.load_buf_base(0);
    let b1 = low.load_buf_base(1);
    let tid = low.tid_x();
    // Many single-def immediate constants must NOT inflate live register count.
    let mut acc = low.ld_global_u32(b0, tid, false);
    for c in 1u32..40 {
        acc = low.add_u32(acc, low.const_u32(c));
    }
    low.st_global_u32(b1, tid, acc);
    let low_ptx = low.finish();
    assert!(
        low_ptx.contains(".minnctapersm 8\n"),
        "low-reg kernel must preserve .minnctapersm 8:\n{low_ptx}"
    );

    // 2. High-register kernel (~96+ simultaneously live F32 regs across a loop) requesting
    //    `.minnctapersm 12` at 128 threads (which would force 40 regs/thread and massive
    //    local-memory spilling) MUST be capped to <= 5 CTAs/SM (`65536 / (128 * 96) = 5`).
    let high = PtxEmitter::new(
        PtxArch::Sm120,
        "high_reg_kernel",
        DirectLaunchAbi {
            buffer_count: 2,
            word_count: 1,
        },
    );
    high.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 12,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let hb0 = high.load_buf_base(0);
    let hb1 = high.load_buf_base(1);
    let htid = high.tid_x();
    let mut live_regs = Vec::with_capacity(96);
    for i in 0..96u32 {
        let off = high.add_u32(htid, high.const_u32(i * 4));
        live_regs.push(high.ld_global_f32(hb0, off));
    }
    let sum_cell = high.alloc_f32(high.const_f32(0.0));
    high.for_loop_u32(
        high.const_u32(0),
        high.const_u32(4),
        high.const_u32(1),
        None,
        |b, _| {
            for &r in &live_regs {
                b.assign_f32(sum_cell, b.add_f32(sum_cell, r));
            }
            Ok(())
        },
    )
    .unwrap();
    high.st_global_f32(hb1, htid, sum_cell);
    let high_ptx = high.finish();
    let min_ctas_line = high_ptx
        .lines()
        .find(|l| l.starts_with(".minnctapersm "))
        .expect("expected .minnctapersm directive");
    let emitted_ctas: u32 = min_ctas_line
        .trim_start_matches(".minnctapersm ")
        .trim()
        .parse()
        .unwrap();
    assert!(
        emitted_ctas <= 5,
        "96+ live-reg kernel at 128 threads must cap .minnctapersm <= 5 (got {emitted_ctas})"
    );

    // 3. mk2vs4 #1: Explicit required_min_ctas_per_sm floor (e.g. 8) must NEVER
    //    be silently lowered by register-liveness capping, while any opportunistic
    //    boost above it (12 -> 8) is still clamped down to the explicit floor.
    let required_floor = PtxEmitter::new(
        PtxArch::Sm120,
        "required_floor_kernel",
        DirectLaunchAbi {
            buffer_count: 2,
            word_count: 1,
        },
    );
    required_floor.set_kernel_meta(KernelMeta {
        block_threads: 128,
        min_ctas_per_sm: 12,
        required_min_ctas_per_sm: 8,
        required_subgroup_size: Some(32),
        max_smem_bytes: 0,
        pdl_policy: crate::PdlPolicy::disabled(),
    });
    let rb0 = required_floor.load_buf_base(0);
    let rb1 = required_floor.load_buf_base(1);
    let rtid = required_floor.tid_x();
    let mut rlive = Vec::with_capacity(96);
    for i in 0..96u32 {
        let off = required_floor.add_u32(rtid, required_floor.const_u32(i * 4));
        rlive.push(required_floor.ld_global_f32(rb0, off));
    }
    let rsum = required_floor.alloc_f32(required_floor.const_f32(0.0));
    required_floor
        .for_loop_u32(
            required_floor.const_u32(0),
            required_floor.const_u32(4),
            required_floor.const_u32(1),
            None,
            |b, _| {
                for &r in &rlive {
                    b.assign_f32(rsum, b.add_f32(rsum, r));
                }
                Ok(())
            },
        )
        .unwrap();
    required_floor.st_global_f32(rb1, rtid, rsum);
    let floor_ptx = required_floor.finish();
    assert!(
        floor_ptx.contains(".minnctapersm 8\n"),
        "explicit required_min_ctas_per_sm=8 must never be silently lowered below 8 (and opportunistic 12 clamps to 8):\n{floor_ptx}"
    );
}

/// Astra `m7bh9q #3`: `mbarrier.init.shared::cta.b64 [%r], count` (and any
/// `[%r]` memory-operand-first instruction) USES `[%r]` rather than defining
/// `%r`, so `%r` stays live before the `mbarrier.init` instruction.
#[test]
fn m7bh9q_3_mbarrier_init_uses_address_reg_not_def() {
    let ptx_body = r#"
            mov.u32 %r0, %tid.x;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r2, %ntid.x;
            mbarrier.init.shared::cta.b64 [%r0], 128;
            add.u32 %r3, %r1, %r2;
            st.global.u32 [%rd0], %r3;
            ret;
        "#;
    // At `mbarrier.init`, `%r0`, `%r1`, `%r2`, and `%rd0` (2x 32-bit regs)
    // must all be simultaneously live = 5 regs. If `mbarrier.init` wrongly
    // treated `[%r0]` as a def, `%r0` would be dead before `mbarrier.init`
    // and peak would drop.
    let peak = estimate_ptx_peak_live_regs(ptx_body);
    assert_eq!(
        peak, 5,
        "mbarrier.init [%r0] must treat %r0 as a USE (live with %r1, %r2, %rd0 -> peak 5), got {peak}"
    );
}

/// Astra `m7bh9q #3`: Predicated writes (`@%p0 mov.u32 %r0, %r1;`) are
/// conditional defs and MUST NOT kill the prior value of `%r0` on the false
/// path, so `%r0` remains simultaneously live with `%r1` and `%r2`.
#[test]
fn m7bh9q_3_predicated_write_does_not_kill_prior_value() {
    let ptx_body = r#"
            mov.u32 %r0, %tid.x;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r2, %ntid.x;
            @%p0 mov.u32 %r0, %r1;
            add.u32 %r3, %r0, %r2;
            st.global.u32 [%rd0], %r3;
            ret;
        "#;
    // Before `@%p0 mov.u32 %r0, %r1`, `%r0` (needed if !%p0), `%r1`, `%r2`,
    // and `%rd0` (width 2) are all simultaneously live = 5 regs.
    // If the predicated write killed `%r0`, live_before would only be
    // `{%r1, %r2, %rd0}` = 4 regs.
    let peak = estimate_ptx_peak_live_regs(ptx_body);
    assert_eq!(
        peak, 5,
        "predicated write @%p0 mov %r0, %r1 must not kill prior %r0 (peak 5), got {peak}"
    );
}

/// Astra `m7bh9q #3`: Immediate-constant `mov`s used in register-only
/// operands (`fma`, `mma`, `shfl`, etc.) MUST NOT be zero-weighted.
#[test]
fn m7bh9q_3_imm_const_used_in_reg_only_operand_not_zero_weighted() {
    let ptx_body = r#"
            mov.f32 %f0, 0f3f800000;
            fma.rn.f32 %f1, %f2, %f3, %f0;
            st.global.f32 [%rd0], %f1;
            ret;
        "#;
    // At `fma.rn.f32`, `%f0`, `%f2`, `%f3`, and `%rd0` (width 2) are all
    // simultaneously live = 5 regs (if `%f0` were zero-weighted, peak would be 4).
    let peak = estimate_ptx_peak_live_regs(ptx_body);
    assert_eq!(
        peak, 5,
        "constant %f0 used in fma.rn.f32 must not be zero-weighted (peak 5), got {peak}"
    );
}

#[test]
fn minnctapersm_clamps_to_arch_max_ctas_and_max_warps_per_sm() {
    let tiny_body = "    mov.u32 %r0, %tid.x;\n";
    // Warp ceiling: 256 threads = 8 warps/CTA.
    // sm_75: 32/8 = 4; sm_86/sm_89/sm_120: 48/8 = 6; sm_80/sm_90/sm_100: 64/8 = 8.
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM75, tiny_body, 256, 12, 1),
        4
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM86, tiny_body, 256, 12, 1),
        6
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM89, tiny_body, 256, 12, 1),
        6
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM120, tiny_body, 256, 12, 1),
        6
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM80, tiny_body, 256, 12, 1),
        8
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM90, tiny_body, 256, 12, 1),
        8
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM100, tiny_body, 256, 12, 1),
        8
    );

    // Max CTAs/SM ceiling: 32 threads = 1 warp/CTA.
    // sm_75: 16; sm_80: 32; sm_86: 16; sm_89: 24; sm_90/sm_100/sm_120: 32.
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM75, tiny_body, 32, 40, 1),
        16
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM80, tiny_body, 32, 40, 1),
        32
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM86, tiny_body, 32, 40, 1),
        16
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM89, tiny_body, 32, 40, 1),
        24
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM90, tiny_body, 32, 40, 1),
        32
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM100, tiny_body, 32, 40, 1),
        32
    );
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM120, tiny_body, 32, 40, 1),
        32
    );

    // Even when required_min_ctas exceeds hardware ceiling, clamp to physical max.
    assert_eq!(
        cap_min_ctas_per_sm_for_regs(PtxTarget::SM75, tiny_body, 256, 8, 6),
        4
    );
}

#[test]
fn tcgen05_dealloc_liveness_treats_tmem_addr_as_use_not_def() {
    let body = "\
            mov.u32 %r0, %tid.x;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r2, %ntid.x;
            tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r0, 128;
            add.u32 %r3, %r1, %r2;
            ret;
        ";
    // At `tcgen05.dealloc`, %r0, %r1, %r2 must all be simultaneously live = 3 regs.
    let peak = estimate_ptx_peak_live_regs(body);
    assert!(
        peak >= 3,
        "tcgen05.dealloc must treat %r0 as a USE (live with %r1, %r2 -> peak >= 3), got {peak}"
    );
}

#[test]
fn predicated_ret_preserves_fallthrough_liveness_across_exit_guard() {
    // Registers defined before `@!%p0 ret;` and used after it MUST remain live across
    // the predicated exit (never treated as unconditional `falls_through = false`).
    let body = "\
            mov.u32 %r0, %tid.x;
            setp.lt.u32 %p0, %r0, 16;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r2, %ctaid.y;
            mov.u32 %r3, %ctaid.z;
            mov.u32 %r4, %ntid.x;
            @!%p0 ret;
            add.u32 %r5, %r1, %r2;
            add.u32 %r6, %r3, %r4;
            add.u32 %r7, %r5, %r6;
            ret;
        ";
    let peak = estimate_ptx_peak_live_regs(body);
    assert!(
        peak >= 4,
        "predicated `@!%p0 ret;` must preserve fall-through CFG so %r1..%r4 stay live (peak >= 4), got {peak}"
    );
}
