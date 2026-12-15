//! Exact block rotation in row-vector order, `(x D) H₂⁸ / 16`.
//! The host executes the same unsigned word recipe the front end lifts to SSA.

pub const BLOCK_SIZE: usize = 256;
pub const STRIDES: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    Up = 0,
    Down = 1,
}

/// Operations on wrapping 64-bit words. Each emitted result can be reused by
/// both arms of a shift-xor without duplicating the preceding expression.
pub enum Word<W> {
    Xor(W, W),
    Mask(W, u64),
    Add(W, u64),
    Mul(W, u64),
    Shl(W, u32),
    Shr(W, u32),
}

fn mix<W: Clone>(x: W, emit: &mut impl FnMut(Word<W>) -> W) -> W {
    let mut x = emit(Word::Add(x, 0x9e37_79b9_7f4a_7c15));
    for (shift, factor) in [(30, 0xbf58_476d_1ce4_e5b9), (27, 0x94d0_49bb_1331_11eb)] {
        let high = emit(Word::Shr(x.clone(), shift));
        let folded = emit(Word::Xor(x, high));
        x = emit(Word::Mul(folded, factor));
    }
    let high = emit(Word::Shr(x.clone(), 31));
    emit(Word::Xor(x, high))
}

/// Little-endian encoding of `(seed: u64, layer: u32, role: u8, block: u32,
/// lane: u8)`. The first two words are constant across a block. The shift
/// by 40 discards the high byte of the block, which starts the third word.
pub fn block_prefix<W: Clone>(
    seed: W,
    layer: W,
    role: W,
    block: W,
    emit: &mut impl FnMut(Word<W>) -> W,
) -> W {
    let h = mix(seed, emit);
    let role = emit(Word::Mask(role, 0xff));
    let role = emit(Word::Shl(role, 32));
    let low_block = emit(Word::Shl(block.clone(), 40));
    let h = emit(Word::Xor(h, layer));
    let h = emit(Word::Xor(h, role));
    let h = emit(Word::Xor(h, low_block));
    let h = mix(h, emit);
    let high_block = emit(Word::Shr(block, 24));
    emit(Word::Xor(h, high_block))
}

/// Zero encodes +1, one encodes −1.
pub fn sign_bit<W: Clone>(prefix: W, lane: W, emit: &mut impl FnMut(Word<W>) -> W) -> W {
    let lane = emit(Word::Mask(lane, 0xff));
    let lane = emit(Word::Shl(lane, 8));
    let h = emit(Word::Xor(prefix, lane));
    let h = mix(h, emit);
    emit(Word::Mask(h, 1))
}

#[inline]
pub fn evaluate(op: Word<u64>) -> u64 {
    match op {
        Word::Xor(a, b) => a ^ b,
        Word::Mask(a, b) => a & b,
        Word::Add(a, b) => a.wrapping_add(b),
        Word::Mul(a, b) => a.wrapping_mul(b),
        Word::Shl(a, b) => a << b,
        Word::Shr(a, b) => a >> b,
    }
}

pub fn transform_block_f32(block: &mut [f32; BLOCK_SIZE], seed: u64, layer: u32, role: Role, block_idx: u32) {
    let prefix = block_prefix(seed, layer.into(), role as u64, block_idx.into(), &mut evaluate);
    for (lane, x) in block.iter_mut().enumerate() {
        let negative = sign_bit(prefix, lane as u64, &mut evaluate) as u32;
        *x *= f32::from_bits(1.0f32.to_bits() | (negative << 31));
    }
    for stride in STRIDES {
        for group in block.chunks_exact_mut(2 * stride) {
            let (left, right) = group.split_at_mut(stride);
            for (a, b) in left.iter_mut().zip(right) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
    }
    for x in block {
        *x *= 1.0 / 16.0;
    }
}

pub fn transform_row_f32(row: &mut [f32], seed: u64, layer: u32, role: Role, block_offset: u32) {
    let (blocks, tail) = row.as_chunks_mut::<BLOCK_SIZE>();
    assert!(tail.is_empty(), "rotation requires complete 256-element blocks");
    for (i, block) in blocks.iter_mut().enumerate() {
        transform_block_f32(block, seed, layer, role, block_offset.wrapping_add(i as u32));
    }
}
