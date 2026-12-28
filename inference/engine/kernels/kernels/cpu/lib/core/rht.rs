// Exact 256-lane block-diagonal randomized Walsh-Hadamard transform (`rht256`).
//
// Row-vector convention: `R = (1/16) * D * H_256`, where `H_256 = H_2^{\otimes 8}`
// in Sylvester order and `D[lane] in {-1, +1}` is generated deterministically via
// SplitMix64 over canonical little-endian 18-byte tuples:
// `(seed: u64, layer: u32, role_id: u8, block_idx: u32, lane: u8)`.

pub const BLOCK_SIZE: usize = 256;
pub const ROLE_UP: u32 = 0;
pub const ROLE_DOWN: u32 = 1;
/// Pure self-inverse Walsh-Hadamard (`D = +1`, no sign flips).
pub const ROLE_WHT256: u32 = 2;
/// Universal fixed 256-bit `RHT256` sign mask (`RHT256_NEG_MASK`, `seed = 0x52485432`).
pub const ROLE_RHT256_FIXED: u32 = 3;
/// Sentinel `layer` value selecting pure `WHT256` (`D = +1`) in kernels whose
/// role is fixed (e.g. `routed_experts`, `routed_experts_up`).
pub const LAYER_WHT256: u32 = u32::MAX;
/// Sentinel `layer` value selecting universal fixed `RHT256` (`RHT256_NEG_MASK`).
pub const LAYER_RHT256_FIXED: u32 = u32::MAX - 1;
/// Canonical fixed seed (`"RHT2"`) selecting `RHT256_NEG_MASK` across all layers and roles.
pub const RHT256_FIXED_SEED: u64 = 0x5248_5432;
/// Universal fixed 256-bit `RHT256` negate mask: bit `i` == 1 flips the sign bit of `i % 256`.
pub const RHT256_NEG_MASK: [u32; 8] = [
    0x20BC_34D8, 0xF2B4_2B43, 0x7C17_2A2E, 0x06F6_B8B3,
    0x927E_0481, 0xA67B_A805, 0x2A8A_92A0, 0x363B_B1DB,
];

/// Precomputed per-lane IEEE-754 sign-bit XOR masks derived from `RHT256_NEG_MASK`
/// for branchless SIMD sign flips (`0x8000_0000` where bit `i` is set, else `0`).
const RHT256_SIGN_XOR: [u32; BLOCK_SIZE] = {
    let mut table = [0u32; BLOCK_SIZE];
    let mut i = 0usize;
    while i < BLOCK_SIZE {
        if ((RHT256_NEG_MASK[i >> 5] >> (i & 31)) & 1) != 0 {
            table[i] = 0x8000_0000;
        }
        i += 1;
    }
    table
};

const SM_ADD: u64 = 0x9E37_79B9_7F4A_7C15;
const SM_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SM_M2: u64 = 0x94D0_49BB_1331_11EB;

#[inline(always)]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(SM_ADD);
    x = (x ^ (x >> 30)).wrapping_mul(SM_M1);
    x = (x ^ (x >> 27)).wrapping_mul(SM_M2);
    x ^ (x >> 31)
}

#[inline(always)]
pub const fn block_hash_prefix(seed: u64, layer: u32, role_id: u32, block_idx: u32) -> u64 {
    let h0 = splitmix64(seed);
    let w1 = (layer as u64)
        | (((role_id & 0xFF) as u64) << 32)
        | (((block_idx as u64) & 0x00FF_FFFF) << 40);
    splitmix64(h0 ^ w1)
}

#[inline(always)]
pub const fn lane_sign(h1: u64, block_idx: u32, lane: u8) -> f32 {
    let w2 = (((block_idx >> 24) & 0xFF) as u64) | ((lane as u64) << 8);
    let h2 = splitmix64(h1 ^ w2);
    if (h2 & 1) == 0 { 1.0 } else { -1.0 }
}

#[inline(always)]
pub const fn fixed_lane_negated(lane: u8) -> bool {
    ((RHT256_NEG_MASK[(lane >> 5) as usize] >> (lane & 31)) & 1) != 0
}

#[inline(always)]
pub const fn sign(seed: u64, layer: u32, role_id: u32, block_idx: u32, lane: u8) -> f32 {
    if role_id == ROLE_WHT256 || layer == LAYER_WHT256 {
        1.0
    } else if role_id == ROLE_RHT256_FIXED || layer == LAYER_RHT256_FIXED || seed == RHT256_FIXED_SEED {
        if fixed_lane_negated(lane) { -1.0 } else { 1.0 }
    } else {
        lane_sign(block_hash_prefix(seed, layer, role_id, block_idx), block_idx, lane)
    }
}

/// Apply exact 8-stage `H_256` butterfly and `1/16` scaling in-place to `buf`
/// using register-resident passes (bit-for-bit identical pairwise order to the
/// 8-stage radix-2 Sylvester butterfly).
#[inline(always)]
fn fwht256_butterfly_and_scale(buf: &mut [f32; BLOCK_SIZE]) {
    const SCALE: f32 = 1.0 / 16.0;

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ptr = buf.as_mut_ptr();
        // Pass 1: stages 1, 2, 4, 8 in registers per 16-element chunk.
        for c in 0..16usize {
            let p = ptr.add(16 * c);
            let a0 = vld1q_f32(p);
            let a1 = vld1q_f32(p.add(4));
            let a2 = vld1q_f32(p.add(8));
            let a3 = vld1q_f32(p.add(12));

            // Stage 1 (stride 1)
            let e0 = vuzp1q_f32(a0, a1);
            let o0 = vuzp2q_f32(a0, a1);
            let s0 = vaddq_f32(e0, o0);
            let d0 = vsubq_f32(e0, o0);
            let b0 = vzip1q_f32(s0, d0);
            let b1 = vzip2q_f32(s0, d0);

            let e1 = vuzp1q_f32(a2, a3);
            let o1 = vuzp2q_f32(a2, a3);
            let s1 = vaddq_f32(e1, o1);
            let d1 = vsubq_f32(e1, o1);
            let b2 = vzip1q_f32(s1, d1);
            let b3 = vzip2q_f32(s1, d1);

            // Stage 2 (stride 2)
            let l0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(b0), vreinterpretq_f64_f32(b1)));
            let h0 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(b0), vreinterpretq_f64_f32(b1)));
            let s0 = vaddq_f32(l0, h0);
            let d0 = vsubq_f32(l0, h0);
            let c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(s0), vreinterpretq_f64_f32(d0)));
            let c1 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(s0), vreinterpretq_f64_f32(d0)));

            let l1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(b2), vreinterpretq_f64_f32(b3)));
            let h1 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(b2), vreinterpretq_f64_f32(b3)));
            let s1 = vaddq_f32(l1, h1);
            let d1 = vsubq_f32(l1, h1);
            let c2 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(s1), vreinterpretq_f64_f32(d1)));
            let c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(s1), vreinterpretq_f64_f32(d1)));

            // Stage 4 (stride 4)
            let (t0, t1) = (vaddq_f32(c0, c1), vsubq_f32(c0, c1));
            let (t2, t3) = (vaddq_f32(c2, c3), vsubq_f32(c2, c3));

            // Stage 8 (stride 8)
            vst1q_f32(p, vaddq_f32(t0, t2));
            vst1q_f32(p.add(4), vaddq_f32(t1, t3));
            vst1q_f32(p.add(8), vsubq_f32(t0, t2));
            vst1q_f32(p.add(12), vsubq_f32(t1, t3));
        }

        // Pass 2: stages 16, 32, 64, 128 + scale in 16 NEON registers per 4-lane stripe.
        let vscale = vdupq_n_f32(SCALE);
        for j in (0..16usize).step_by(4) {
            let mut v = [vdupq_n_f32(0.0); 16];
            for k in 0..16usize {
                v[k] = vld1q_f32(ptr.add(16 * k + j));
            }
            // Stage 16
            for k in (0..16usize).step_by(2) {
                let (a, b) = (v[k], v[k + 1]);
                v[k] = vaddq_f32(a, b);
                v[k + 1] = vsubq_f32(a, b);
            }
            // Stage 32
            for k in (0..16usize).step_by(4) {
                for o in 0..2usize {
                    let (a, b) = (v[k + o], v[k + o + 2]);
                    v[k + o] = vaddq_f32(a, b);
                    v[k + o + 2] = vsubq_f32(a, b);
                }
            }
            // Stage 64
            for k in (0..16usize).step_by(8) {
                for o in 0..4usize {
                    let (a, b) = (v[k + o], v[k + o + 4]);
                    v[k + o] = vaddq_f32(a, b);
                    v[k + o + 4] = vsubq_f32(a, b);
                }
            }
            // Stage 128 + 1/16 scale
            for o in 0..8usize {
                let (a, b) = (v[o], v[o + 8]);
                vst1q_f32(ptr.add(16 * o + j), vmulq_f32(vaddq_f32(a, b), vscale));
                vst1q_f32(ptr.add(16 * (o + 8) + j), vmulq_f32(vsubq_f32(a, b), vscale));
            }
        }
        return;
    }

    // Portable register-resident 3-pass FWHT256 (auto-vectorizes to 16-wide AVX-512
    // or 8-wide AVX2 under the caller's `#[target_feature]` with zero register spills).
    #[allow(unreachable_code)]
    {
        // Pass 1: stages 1, 2, 4, 8 per 16-element chunk.
        for chunk in buf.chunks_exact_mut(16) {
            let mut t = [0.0f32; 16];
            // Stage 1
            for i in (0..16).step_by(2) {
                let (a, b) = (chunk[i], chunk[i + 1]);
                t[i] = a + b;
                t[i + 1] = a - b;
            }
            // Stage 2
            for i in (0..16).step_by(4) {
                for o in 0..2 {
                    let (a, b) = (t[i + o], t[i + o + 2]);
                    t[i + o] = a + b;
                    t[i + o + 2] = a - b;
                }
            }
            // Stage 4
            for i in (0..16).step_by(8) {
                for o in 0..4 {
                    let (a, b) = (t[i + o], t[i + o + 4]);
                    t[i + o] = a + b;
                    t[i + o + 4] = a - b;
                }
            }
            // Stage 8
            for o in 0..8 {
                let (a, b) = (t[o], t[o + 8]);
                chunk[o] = a + b;
                chunk[o + 8] = a - b;
            }
        }
        // Pass 2: stages 16 & 32 fused per 64-element block (4 × 16-wide vector regs).
        for blk in buf.chunks_exact_mut(64) {
            for j in 0..16 {
                let (x0, x1, x2, x3) = (blk[j], blk[16 + j], blk[32 + j], blk[48 + j]);
                let (s01, d01) = (x0 + x1, x0 - x1);
                let (s23, d23) = (x2 + x3, x2 - x3);
                blk[j] = s01 + s23;
                blk[16 + j] = d01 + d23;
                blk[32 + j] = s01 - s23;
                blk[48 + j] = d01 - d23;
            }
        }
        // Pass 3: stages 64 & 128 + 1/16 scale fused across all 4 × 64-element blocks.
        for j in 0..64 {
            let (x0, x1, x2, x3) = (buf[j], buf[64 + j], buf[128 + j], buf[192 + j]);
            let (s01, d01) = (x0 + x1, x0 - x1);
            let (s23, d23) = (x2 + x3, x2 - x3);
            buf[j] = (s01 + s23) * SCALE;
            buf[64 + j] = (d01 + d23) * SCALE;
            buf[128 + j] = (s01 - s23) * SCALE;
            buf[192 + j] = (d01 - d23) * SCALE;
        }
    }
}

/// Apply exact `block_fwht_256` in-place to a single 256-element FP32 block:
/// `x' = ((x * D) @ H_256) * (1/16)`.
#[inline(always)]
pub fn transform_block_f32(
    buf: &mut [f32; BLOCK_SIZE],
    seed: u64,
    layer: u32,
    role_id: u32,
    block_idx: u32,
) {
    if role_id == ROLE_WHT256 || layer == LAYER_WHT256 {
        // Pure WHT256 (D = +1).
    } else if role_id == ROLE_RHT256_FIXED || layer == LAYER_RHT256_FIXED || seed == RHT256_FIXED_SEED {
        // Branchless SIMD XOR with precomputed 256-lane sign mask.
        for i in 0..BLOCK_SIZE {
            buf[i] = f32::from_bits(buf[i].to_bits() ^ RHT256_SIGN_XOR[i]);
        }
    } else {
        let h1 = block_hash_prefix(seed, layer, role_id, block_idx);
        for (lane, val) in buf.iter_mut().enumerate() {
            *val *= lane_sign(h1, block_idx, lane as u8);
        }
    }
    fwht256_butterfly_and_scale(buf);
}

/// Apply exact `block_fwht_256` in-place to a row whose length is a multiple of 256.
#[inline(always)]
pub fn transform_row_f32(
    row: &mut [f32],
    seed: u64,
    layer: u32,
    role_id: u32,
    block_offset: u32,
) {
    assert_eq!(
        row.len() % BLOCK_SIZE,
        0,
        "block_fwht_256 requires width divisible by 256"
    );
    for (idx, chunk) in row.chunks_exact_mut(BLOCK_SIZE).enumerate() {
        let block: &mut [f32; BLOCK_SIZE] = chunk.try_into().expect("256-element chunk");
        transform_block_f32(block, seed, layer, role_id, block_offset.wrapping_add(idx as u32));
    }
}

/// Apply static basis mode (`0`: identity, `1`: universal fixed RHT256_NEG_MASK,
/// `2`: pure WHT256 D=+1) in-place to an F32 row whose width is divisible by 256.
#[inline(always)]
pub fn transform_row_mode_f32(row: &mut [f32], mode: u32) {
    match mode {
        0 => {}
        1 => transform_row_f32(row, RHT256_FIXED_SEED, 0, ROLE_RHT256_FIXED, 0),
        2 => transform_row_f32(row, 0, 0, ROLE_WHT256, 0),
        other => panic!("unsupported static RHT mode {other}"),
    }
}

/// Apply exact inverse static basis mode in-place to a single 256-element FP32 block:
/// - `mode == 0`: identity
/// - `mode == 1`: `x = ((y @ H_256) * (1/16)) * D` (inverse universal fixed `RHT256_NEG_MASK`)
/// - `mode == 2`: `x = (y @ H_256) * (1/16)` (self-inverse `WHT256`, `D = +1`)
#[inline(always)]
pub fn inverse_transform_block_mode_f32(buf: &mut [f32; BLOCK_SIZE], mode: u32) {
    match mode {
        0 => {}
        1 => {
            fwht256_butterfly_and_scale(buf);
            for i in 0..BLOCK_SIZE {
                buf[i] = f32::from_bits(buf[i].to_bits() ^ RHT256_SIGN_XOR[i]);
            }
        }
        2 => {
            fwht256_butterfly_and_scale(buf);
        }
        other => panic!("unsupported inverse static RHT mode {other}"),
    }
}

/// Apply exact inverse static basis mode (`0`: identity, `1`: inverse fixed RHT256,
/// `2`: WHT256) in-place to an F32 row whose width is divisible by 256.
#[inline(always)]
pub fn inverse_transform_row_mode_f32(row: &mut [f32], mode: u32) {
    if mode == 0 {
        return;
    }
    assert_eq!(
        row.len() % BLOCK_SIZE,
        0,
        "inverse block_fwht_256 requires width divisible by 256"
    );
    for chunk in row.chunks_exact_mut(BLOCK_SIZE) {
        let block: &mut [f32; BLOCK_SIZE] = chunk.try_into().expect("256-element chunk");
        inverse_transform_block_mode_f32(block, mode);
    }
}

/// Apply static basis mode in-place and re-round every value to activation element `A`
/// (matching `block_fwht_256` output publication bit-for-bit).
#[inline(always)]
pub fn transform_row_mode_published<A: seismic::cpu::Dense>(row: &mut [f32], mode: u32) {
    if mode == 0 {
        return;
    }
    transform_row_mode_f32(row, mode);
    for value in row.iter_mut() {
        *value = super::activation::publish::<A>(*value);
    }
}
