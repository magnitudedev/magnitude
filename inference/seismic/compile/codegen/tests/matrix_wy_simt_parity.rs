//! Forced `SimtBuilder` Matrix-State Chunked WY numerical parity & multi-backend
//! emission gate (`CPU VM + PTX + MSL + Vulkan SPIR-V + spirv-val`).
//!
//! Compares ALL output rows AND terminal state `S_end` emitted by
//! `lower_matrix_rank1_chunked_wy` against the exact serial `gated_delta`
//! reference (`max_abs_err < 1e-4`, finite check first) across:
//! - Nonzero `S_0`
//! - `k == q` (diagonal `j == t` excluded from innovation, included in output & state)
//! - `d_t == 0.0` inside a chunk AND on chunk boundaries (`t = C - 1` and `t = C`)
//! - `len = 0, 1, C - 1, C, C + 1, 2*C + 5`
//! - Odd `W = 48`, `W = 96`, and partial `BV` (`W = 40` with `BV = 16`)
//! - `B = 2` ragged slots with untouched sentinel gaps (including `len == 0` identity copy)
//! - PTX (`SM86`/`SM120`), MSL (`Metal3_2`), and Vulkan SPIR-V (`spirv-val --target-env vulkan1.3`)
//!   at `BV = 16, W_cap = 128, C = 16, block = 128` consuming `LaunchLocalSmemLayout` strictly.

use std::collections::HashMap;
use std::process::Command;

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_matrix_rank1_chunked_wy, MatrixRank1ChunkedWySpec};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_codegen::DirectLaunchAbi;
use seismic_schedule::scratch::solve_launch_local_layout;
use seismic_schedule::planning::providers::scan_wy::{
    build_matrix_wy_local_temps, build_matrix_wy_phase_plan, MatrixWyTileConfig,
};

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u32_to_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Deterministic pseudo-random f32 in `[-scale, scale]`.
fn det_f32(seed: u64, scale: f32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

/// Exact serial `gated_delta` reference oracle (`to_loop_ir.rs:5450-5750`):
/// For each token `t`:
///   1. `proj[r] = sum_c (S[r, c] * d_t) * k_t[c]`
///   2. `u[r]    = b_t * (v_t[r] - proj[r])`  (NO own decay `d_t`!)
///   3. `S[r, c] = S[r, c] * d_t + u[r] * k_t[c]`
///   4. `y_t[r]  = sum_c S[r, c] * q_t[c]`
#[allow(clippy::too_many_arguments)]
fn ref_serial_gated_delta(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d: &[f32],
    b: &[f32],
    s0: &[f32],
    seg_starts: &[u32],
    seg_lens: &[u32],
    m: usize,
    nv: usize,
    nk: usize,
    w: usize,
    grouped_heads: bool,
    sentinel: f32,
) -> (Vec<f32>, Vec<f32>) {
    let num_slots = seg_starts.len();
    let mut out = vec![sentinel; m * nv * w];
    let mut dst_state = s0.to_vec();

    for slot in 0..num_slots {
        let start = seg_starts[slot] as usize;
        let len = seg_lens[slot] as usize;
        for vh in 0..nv {
            let kh = if grouped_heads {
                vh / (nv / nk)
            } else {
                vh % nk
            };
            let st_base = (slot * nv + vh) * w * w;
            let mut s = dst_state[st_base..st_base + w * w].to_vec();

            for step in 0..len {
                let row = start + step;
                let d_t = d[row * nv + vh];
                let b_t = b[row * nv + vh];
                let k_off = (row * nk + kh) * w;
                let q_off = (row * nk + kh) * w;
                let v_off = (row * nv + vh) * w;
                let o_off = (row * nv + vh) * w;

                for r in 0..w {
                    let mut proj = 0.0f32;
                    for c in 0..w {
                        proj += (s[r * w + c] * d_t) * k[k_off + c];
                    }
                    let u_r = b_t * (v[v_off + r] - proj);
                    for c in 0..w {
                        s[r * w + c] = s[r * w + c] * d_t + u_r * k[k_off + c];
                    }
                    let mut y_r = 0.0f32;
                    for c in 0..w {
                        y_r += s[r * w + c] * q[q_off + c];
                    }
                    out[o_off + r] = y_r;
                }
            }
            dst_state[st_base..st_base + w * w].copy_from_slice(&s);
        }
    }

    (out, dst_state)
}

#[allow(clippy::too_many_arguments)]
fn run_matrix_wy_cpu_parity_case(
    label: &str,
    chunk_c: u32,
    bv: u32,
    w_cap: u32,
    w: usize,
    nv: usize,
    nk: usize,
    grouped_heads: bool,
    seg_starts: &[u32],
    seg_lens: &[u32],
    m: usize,
    k_eq_q: bool,
    zero_decay_rows: &[usize],
) {
    let num_slots = seg_starts.len();
    let sentinel = -777.25f32;

    // Build deterministic normalized inputs (L2-normalized k, q as in gated_delta,
    // nonzero S_0, decays in [0.2, 0.95] with explicit 0.0 overrides).
    let mut k = vec![0.0f32; m * nk * w];
    let mut q = vec![0.0f32; m * nk * w];
    for row in 0..m {
        for kh in 0..nk {
            let base = (row * nk + kh) * w;
            let mut k_sq = 0.0f32;
            let mut q_sq = 0.0f32;
            for c in 0..w {
                let kv = det_f32((row as u64) * 1009 + (kh as u64) * 131 + c as u64 + 1, 1.0);
                let qv = if k_eq_q {
                    kv
                } else {
                    det_f32(
                        (row as u64) * 2027 + (kh as u64) * 257 + c as u64 + 9999,
                        1.0,
                    )
                };
                k[base + c] = kv;
                q[base + c] = qv;
                k_sq += kv * kv;
                q_sq += qv * qv;
            }
            let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
            let q_inv = if k_eq_q {
                k_inv
            } else {
                1.0 / ((q_sq + 1e-6).sqrt() * (w as f32).sqrt())
            };
            for c in 0..w {
                k[base + c] *= k_inv;
                q[base + c] *= q_inv;
            }
        }
    }

    let mut v = vec![0.0f32; m * nv * w];
    let mut d = vec![0.0f32; m * nv];
    let mut b = vec![0.0f32; m * nv];
    for row in 0..m {
        for vh in 0..nv {
            for c in 0..w {
                v[(row * nv + vh) * w + c] =
                    det_f32((row as u64) * 3037 + (vh as u64) * 503 + c as u64 + 77, 0.8);
            }
            let d_val = if zero_decay_rows.contains(&row) {
                0.0f32
            } else {
                0.55 + 0.35 * det_f32((row as u64) * 4099 + vh as u64 + 13, 1.0).abs()
            };
            d[row * nv + vh] = d_val;
            b[row * nv + vh] =
                0.25 + 0.55 * det_f32((row as u64) * 5003 + vh as u64 + 29, 1.0).abs();
        }
    }

    let mut s0 = vec![0.0f32; num_slots * nv * w * w];
    for i in 0..s0.len() {
        s0[i] = det_f32(i as u64 + 424242, 0.35);
    }

    let (ref_out, ref_state) = ref_serial_gated_delta(
        &q,
        &k,
        &v,
        &d,
        &b,
        &s0,
        seg_starts,
        seg_lens,
        m,
        nv,
        nk,
        w,
        grouped_heads,
        sentinel,
    );

    // Solve CTA-local SMEM layout strictly through solve_launch_local_layout.
    let cpu_isa = CpuIsa::ArmNeonSdot;
    let block_threads = cpu_isa.native_simd_lanes();
    let tile_cfg = MatrixWyTileConfig {
        chunk_c,
        bv,
        w_cap,
        block_threads,
        subgroup_width: block_threads,
    };
    let reqs = build_matrix_wy_local_temps(&tile_cfg, label);
    let solved = solve_launch_local_layout(&reqs, 128 * 1024, &|_| None)
        .unwrap_or_else(|e| panic!("{label}: solve_launch_local_layout failed: {e}"));

    let (phases, fences) =
        build_matrix_wy_phase_plan(&tile_cfg, &solved.layout, &solved.derived_fences);
    let spec = MatrixRank1ChunkedWySpec {
        phases,
        grouped_heads,
        q_buf: 0,
        k_buf: 1,
        v_buf: 2,
        d_buf: 3,
        b_buf: 4,
        s0_buf: 5,
        dst_state_buf: 6,
        out_buf: 7,
        seg_starts_buf: 8,
        seg_lens_buf: 9,
        w_word: 0,
        nv_word: 1,
        nk_word: 2,
    };

    let emitter = CpuSimdEmitter::new(cpu_isa, &format!("matrix_wy_{label}"));
    lower_matrix_rank1_chunked_wy(&emitter, &spec, &solved.layout, &fences)
        .unwrap_or_else(|e| panic!("{label}: lower_matrix_rank1_chunked_wy failed: {e}"));

    let mut mem = CpuExecMemory::default();
    let init_dst_state = vec![-999.0f32; s0.len()];
    let init_out = vec![sentinel; m * nv * w];
    let buffers = [
        f32_to_bytes(&q),
        f32_to_bytes(&k),
        f32_to_bytes(&v),
        f32_to_bytes(&d),
        f32_to_bytes(&b),
        f32_to_bytes(&s0),
        f32_to_bytes(&init_dst_state),
        f32_to_bytes(&init_out),
        u32_to_bytes(seg_starts),
        u32_to_bytes(seg_lens),
    ];
    for (ord, buf) in buffers.into_iter().enumerate() {
        mem.set_bytes(ord, buf);
    }

    let mut u32_params = HashMap::new();
    u32_params.insert(0usize, w as u32);
    u32_params.insert(1usize, nv as u32);
    u32_params.insert(2usize, nk as u32);

    let gx = (w as u32).div_ceil(bv);
    let gy = nv as u32;
    let gz = num_slots as u32;

    for cz in 0..gz {
        for cy in 0..gy {
            for cx in 0..gx {
                let params = CpuExecParams {
                    u32_params: u32_params.clone(),
                    ctaid: [cx, cy, cz],
                    tid_base: 0,
                    ..Default::default()
                };
                emitter
                    .execute(&mut mem, &params)
                    .unwrap_or_else(|e| panic!("{label} CTA [{cx},{cy},{cz}] exec failed: {e}"));
            }
        }
    }

    let got_state = bytes_to_f32(mem.bytes(6).unwrap());
    let got_out = bytes_to_f32(mem.bytes(7).unwrap());

    assert_eq!(got_out.len(), ref_out.len(), "{label}: out length mismatch");
    assert_eq!(
        got_state.len(),
        ref_state.len(),
        "{label}: state length mismatch"
    );

    let mut max_out_err = 0.0f32;
    for (idx, (&g, &r)) in got_out.iter().zip(ref_out.iter()).enumerate() {
        assert!(
            g.is_finite() && r.is_finite(),
            "{label}: non-finite out at {idx}: got={g}, ref={r}"
        );
        let err = (g - r).abs();
        if err > max_out_err {
            max_out_err = err;
        }
    }
    assert!(
        max_out_err < 1e-4,
        "{label}: output max_abs_err = {max_out_err} >= 1e-4"
    );

    let mut max_state_err = 0.0f32;
    for (idx, (&g, &r)) in got_state.iter().zip(ref_state.iter()).enumerate() {
        assert!(
            g.is_finite() && r.is_finite(),
            "{label}: non-finite state at {idx}: got={g}, ref={r}"
        );
        let err = (g - r).abs();
        if err > max_state_err {
            max_state_err = err;
        }
    }
    assert!(
        max_state_err < 1e-4,
        "{label}: terminal state max_abs_err = {max_state_err} >= 1e-4"
    );
}

#[test]
fn matrix_wy_cpu_vm_parity_all_lengths_zero_decay_k_eq_q_odd_w_partial_bv_and_ragged_gaps() {
    // 1. All lengths: len = 0, 1, C-1, C, C+1, 2C+5 with C = 4, nonzero S_0, k == q,
    //    and d_t == 0.0 inside chunk (row 2) AND on chunk boundaries (row 3 = C-1, row 4 = C).
    let c = 4u32;
    for &len in &[0u32, 1, c - 1, c, c + 1, 2 * c + 5] {
        let m = (len as usize).max(1) + 2;
        run_matrix_wy_cpu_parity_case(
            &format!("len_{len}_k_eq_q_zero_decay"),
            c,
            8,
            16,
            16,
            2,
            1,
            true,
            &[1],
            &[len],
            m,
            true,
            &[1 + 2, 1 + (c as usize - 1), 1 + (c as usize)],
        );
    }

    // 2. Odd W = 48 (BV = 16 -> 3 full tiles) and partial BV (W = 40, BV = 16 -> 3 tiles, last has 8 rows).
    run_matrix_wy_cpu_parity_case(
        "odd_w48_partial_chunk",
        8,
        16,
        64,
        48,
        2,
        2,
        false,
        &[0],
        &[11],
        11,
        false,
        &[3, 7, 8],
    );
    run_matrix_wy_cpu_parity_case(
        "partial_bv_w40",
        8,
        16,
        64,
        40,
        1,
        1,
        true,
        &[0],
        &[9],
        9,
        true,
        &[4],
    );

    // 3. Odd W = 96 with w_cap = 128, BV = 16, C = 8, len = 10 (crosses chunk boundary).
    run_matrix_wy_cpu_parity_case(
        "odd_w96_wcap128",
        8,
        16,
        128,
        96,
        1,
        1,
        true,
        &[0],
        &[10],
        10,
        false,
        &[7, 8],
    );

    // 4. B = 2 ragged slots with gaps:
    //    - slot 0: start = 2, len = 13 (2*4 + 5)
    //    - gap at rows 0..2 and 15..19 (must preserve sentinel -777.25!)
    //    - slot 1: start = 19, len = 0 (exact identity copy s0 -> dst_state!)
    run_matrix_wy_cpu_parity_case(
        "ragged_b2_with_gap_and_empty_slot",
        4,
        8,
        16,
        16,
        2,
        1,
        true,
        &[2, 19],
        &[13, 0],
        22,
        false,
        &[4, 5, 6],
    );

    // 5. B = 2 ragged slots both active with gap between them.
    run_matrix_wy_cpu_parity_case(
        "ragged_b2_both_active_with_gap",
        4,
        8,
        16,
        16,
        2,
        1,
        true,
        &[1, 14],
        &[9, 5],
        20,
        true,
        &[3, 4, 17],
    );
}

#[test]
fn matrix_wy_emits_valid_ptx_msl_and_spirv_vulkan13_at_bv16_w128_block128() {
    let chunk_c = 16u32;
    let bv = 16u32;
    let w_cap = 128u32;
    let block_threads = 128u32;

    let tile_cfg = MatrixWyTileConfig {
        chunk_c,
        bv,
        w_cap,
        block_threads,
        subgroup_width: 32,
    };
    let reqs = build_matrix_wy_local_temps(
        &tile_cfg,
        "matrix_wy_gpu_emit",
    );
    let solved = solve_launch_local_layout(&reqs, 32 * 1024, &|_| None)
        .expect("BV=16, W=128, C=16 must fit within 32 KiB SMEM");

    let (phases, fences) =
        build_matrix_wy_phase_plan(&tile_cfg, &solved.layout, &solved.derived_fences);
    let spec = MatrixRank1ChunkedWySpec {
        phases,
        grouped_heads: true,
        q_buf: 0,
        k_buf: 1,
        v_buf: 2,
        d_buf: 3,
        b_buf: 4,
        s0_buf: 5,
        dst_state_buf: 6,
        out_buf: 7,
        seg_starts_buf: 8,
        seg_lens_buf: 9,
        w_word: 0,
        nv_word: 1,
        nk_word: 2,
    };
    let abi = DirectLaunchAbi::new(10, 3);

    // 1. CUDA PTX (SM86 and SM120)
    for target in [PtxTarget::SM86, PtxTarget::new(12, 0)] {
        let ptx_em = PtxEmitter::new(target, "matrix_wy_rank1", abi);
        lower_matrix_rank1_chunked_wy(&ptx_em, &spec, &solved.layout, &fences)
            .expect("PTX lower_matrix_rank1_chunked_wy");
        let ptx = ptx_em.finish();
        let expected_slab = format!(
            ".shared .align 16 .b8 planned_smem_arena[{}]",
            solved.layout.total_smem_bytes
        );
        assert!(
            ptx.contains(&expected_slab),
            "PTX must emit single slab matching LaunchLocalSmemLayout::total_smem_bytes ({expected_slab})"
        );
        assert!(ptx.contains("shfl.sync.bfly.b32"), "PTX must use subgroup shuffle");
        assert!(ptx.contains("bar.sync"), "PTX must emit CTA barriers");
        assert!(ptx.contains("%laneid"), "PTX must use physical subgroup_lane_id");
    }

    // 2. Apple Metal MSL (Metal 3.2)
    let msl_em = MslEmitter::new(MslVersion::Metal3_2, "matrix_wy_rank1", abi);
    lower_matrix_rank1_chunked_wy(&msl_em, &spec, &solved.layout, &fences)
        .expect("MSL lower_matrix_rank1_chunked_wy");
    let msl = msl_em.finish();
    assert!(msl.contains("threadgroup"), "MSL must emit threadgroup SMEM");
    assert!(msl.contains("simd_shuffle_xor"), "MSL must use simd_shuffle_xor");
    assert!(msl.contains("threadgroup_barrier"), "MSL must emit threadgroup_barrier");
    assert!(
        msl.contains("thread_index_in_simdgroup") && msl.contains("simdgroup_index_in_threadgroup"),
        "MSL must use physical subgroup lane/id builtins"
    );

    // 3. Vulkan SPIR-V 1.3 + spirv-val verification
    let spv_em = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), "matrix_wy_rank1", abi);
    lower_matrix_rank1_chunked_wy(&spv_em, &spec, &solved.layout, &fences)
        .expect("SPIR-V lower_matrix_rank1_chunked_wy");
    let spv_mod = spv_em.finish();
    assert!(!spv_mod.words.is_empty(), "SPIR-V output must be non-empty");

    let spv_bytes: Vec<u8> = spv_mod
        .words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let tmp_spv = std::env::temp_dir().join("seismic_matrix_wy_rank1.spv");
    std::fs::write(&tmp_spv, &spv_bytes).expect("write temp SPIR-V");
    let out = Command::new("/opt/homebrew/bin/spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&tmp_spv)
        .output()
        .expect("invoke /opt/homebrew/bin/spirv-val");
    let _ = std::fs::remove_file(&tmp_spv);
    assert!(
        out.status.success(),
        "spirv-val --target-env vulkan1.3 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
