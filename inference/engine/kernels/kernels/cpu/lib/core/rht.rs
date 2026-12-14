// Exact 256-lane block-diagonal randomized Walsh-Hadamard transform (`rht256`).
//
// Row-vector convention: `R = (1/16) * D * H_256`, where `H_256 = H_2^{\otimes 8}`
// in Sylvester order and `D[lane] in {-1, +1}` is generated deterministically via
// SplitMix64 over canonical little-endian 18-byte tuples:
// `(seed: u64, layer: u32, role_id: u8, block_idx: u32, lane: u8)`.

pub const BLOCK_SIZE: usize = 256;
pub const ROLE_UP: u32 = 0;
pub const ROLE_DOWN: u32 = 1;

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
pub const fn sign(seed: u64, layer: u32, role_id: u32, block_idx: u32, lane: u8) -> f32 {
    lane_sign(block_hash_prefix(seed, layer, role_id, block_idx), block_idx, lane)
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
    let h1 = block_hash_prefix(seed, layer, role_id, block_idx);
    for (lane, val) in buf.iter_mut().enumerate() {
        *val *= lane_sign(h1, block_idx, lane as u8);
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
