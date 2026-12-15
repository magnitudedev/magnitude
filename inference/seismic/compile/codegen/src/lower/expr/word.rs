//! Wrapping U64 operations shared by source lowering and generated service probes.
use super::{u64_join, u64_split, SimtBuilder, SimtCmp};

pub(super) fn product<B: SimtBuilder>(b: &B, a: B::U64, c: B::U64) -> B::U64 {
    let (a_hi, a_lo) = u64_split(b, a);
    let (c_hi, c_lo) = u64_split(b, c);
    let lo_prod = b.mul_wide_u32(a_lo, c_lo);
    let cross = b.add_u32(b.mul_u32(a_hi, c_lo), b.mul_u32(a_lo, c_hi));
    b.add_base_u64(lo_prod, u64_join(b, cross, b.const_u32(0)))
}

pub(super) fn bit_and<B: SimtBuilder>(b: &B, a: B::U64, c: B::U64) -> B::U64 {
    let (a_hi, a_lo) = u64_split(b, a);
    let (c_hi, c_lo) = u64_split(b, c);
    u64_join(b, b.and_u32(a_hi, c_hi), b.and_u32(a_lo, c_lo))
}

pub(super) fn bit_xor<B: SimtBuilder>(b: &B, a: B::U64, c: B::U64) -> B::U64 {
    let (a_hi, a_lo) = u64_split(b, a);
    let (c_hi, c_lo) = u64_split(b, c);
    u64_join(b, b.xor_u32(a_hi, c_hi), b.xor_u32(a_lo, c_lo))
}

pub(super) fn shl<B: SimtBuilder>(b: &B, a: B::U64, k: u32) -> B::U64 {
    match k {
        0 => a,
        32 => u64_join(b, b.cvt_u64_to_u32(a), b.const_u32(0)),
        k if k < 32 => {
            let (a_hi, a_lo) = u64_split(b, a);
            let hi = b.or_u32(
                b.shl_u32(a_hi, b.const_u32(k)),
                b.shr_u32(a_lo, b.const_u32(32 - k)),
            );
            let lo = b.shl_u32(a_lo, b.const_u32(k));
            u64_join(b, hi, lo)
        }
        k if k < 64 => {
            let lo = b.cvt_u64_to_u32(a);
            u64_join(b, b.shl_u32(lo, b.const_u32(k - 32)), b.const_u32(0))
        }
        _ => b.const_u64(0),
    }
}

pub(super) fn shr<B: SimtBuilder>(b: &B, a: B::U64, k: u32) -> B::U64 {
    match k {
        0 => a,
        32 => {
            let (a_hi, _) = u64_split(b, a);
            b.cvt_u32_to_u64(a_hi)
        }
        k if k < 32 => {
            let (a_hi, a_lo) = u64_split(b, a);
            let hi = b.shr_u32(a_hi, b.const_u32(k));
            let lo = b.or_u32(
                b.shr_u32(a_lo, b.const_u32(k)),
                b.shl_u32(a_hi, b.const_u32(32 - k)),
            );
            u64_join(b, hi, lo)
        }
        k if k < 64 => {
            let (a_hi, _) = u64_split(b, a);
            b.cvt_u32_to_u64(b.shr_u32(a_hi, b.const_u32(k - 32)))
        }
        _ => b.const_u64(0),
    }
}

/// Emit the sign expression using exactly the source recipe and word lowering.
pub fn emit_rht_sign<B: SimtBuilder>(
    b: &B,
    seed: B::U64,
    layer: B::U32,
    role: B::U32,
    block: B::U32,
    lane: B::U32,
) -> B::F32 {
    use seismic_lang::rht::{block_prefix, sign_bit, Word};
    let mut emit = |op| match op {
        Word::Xor(a, c) => bit_xor(b, a, c),
        Word::Mask(a, c) => bit_and(b, a, b.const_u64(c)),
        Word::Mul(a, c) => product(b, a, b.const_u64(c)),
        Word::Add(a, c) => b.add_base_u64(a, b.const_u64(c)),
        Word::Shl(a, k) => shl(b, a, k),
        Word::Shr(a, k) => shr(b, a, k),
    };
    let prefix = block_prefix(
        seed,
        b.cvt_u32_to_u64(layer),
        b.cvt_u32_to_u64(role),
        b.cvt_u32_to_u64(block),
        &mut emit,
    );
    let bit = sign_bit(prefix, b.cvt_u32_to_u64(lane), &mut emit);
    b.selp_f32(
        b.const_f32(1.),
        b.const_f32(-1.),
        b.cmp_u64(SimtCmp::Eq, bit, b.const_u64(0)),
    )
}
