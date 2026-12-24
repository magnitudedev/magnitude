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
        for (word_idx, &mask) in RHT256_NEG_MASK.iter().enumerate() {
            let base = word_idx * 32;
            for bit in 0..32usize {
                if ((mask >> bit) & 1) != 0 {
                    buf[base + bit] = f32::from_bits(buf[base + bit].to_bits() ^ 0x8000_0000);
                }
            }
        }
    } else {
        let h1 = block_hash_prefix(seed, layer, role_id, block_idx);
        for (lane, val) in buf.iter_mut().enumerate() {
            *val *= lane_sign(h1, block_idx, lane as u8);
        }
    }
    let mut stride = 1usize;
    while stride < BLOCK_SIZE {
        let step = stride * 2;
        let mut base = 0usize;
        while base < BLOCK_SIZE {
            for j in 0..stride {
                let a = buf[base + j];
                let b = buf[base + j + stride];
                buf[base + j] = a + b;
                buf[base + j + stride] = a - b;
            }
            base += step;
        }
        stride = step;
    }
    const SCALE: f32 = 1.0 / 16.0;
    for val in buf.iter_mut() {
        *val *= SCALE;
    }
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
