//! Independent textbook GGML/llama.cpp v0.9.0 reference dequantizer.
//!
//! Operates directly on raw GGUF block bytes using only [`crate::tables`] and
//! [`crate::Encoding`]. Used as the independent ground-truth oracle for raw-block
//! parity tests.

use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KVALUES_IQ4NL,
    KVALUES_MXFP4,
};
use crate::Encoding;

// Static slice aliases prevent debug-build stack materialization of large `const` arrays.
static IQ1S_REF: &[u64] = &IQ1S_GRID;
static IQ2S_REF: &[u64] = &IQ2S_GRID;
static IQ2XS_REF: &[u64] = &IQ2XS_GRID;
static IQ2XXS_REF: &[u64] = &IQ2XXS_GRID;
static IQ3S_REF: &[u32] = &IQ3S_GRID;
static IQ3XXS_REF: &[u32] = &IQ3XXS_GRID;
static IQ4NL_REF: &[i8] = &KVALUES_IQ4NL;
static MXFP4_REF: &[i8] = &KVALUES_MXFP4;

/// Exact IEEE-754 binary16 -> binary32 conversion.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from((h >> 15) & 1);
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        return f32::from_bits((sign << 31) | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | (0xFF << 23) | (mant << 13));
    }
    f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
}

/// Exact bfloat16 -> binary32 conversion.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// `ggml_e8m0_to_fp32_half(x)`: `2^(x - 128)` for `MXFP4` where `KVALUES_MXFP4` is doubled.
#[inline]
pub fn e8m0_to_f32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << u32::from(x)
    } else {
        (u32::from(x) - 1) << 23
    };
    f32::from_bits(bits)
}

/// OCP MX `E8M0` scale byte -> binary32 (`2^(x - 127)`, `0xFF` -> `NaN`).
#[inline]
pub fn e8m0_to_f32(x: u8) -> f32 {
    match x {
        0 => f32::from_bits(0x0040_0000),
        0xFF => f32::NAN,
        e => f32::from_bits(u32::from(e) << 23),
    }
}

/// `ggml` NVFP4 `UE4M3` scale byte -> halved binary32 (`0.5 * ue4m3`) for `KVALUES_MXFP4`.
#[inline]
pub fn ue4m3_to_f32_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = i32::from((x >> 3) & 0x0F);
    let man = f32::from(x & 0x07);
    let raw = if exp == 0 {
        man * 2.0f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    };
    raw * 0.5
}

/// OCP `F8_E4M3` byte -> binary32 (`0x7F` / `0xFF` -> `NaN`).
#[inline]
pub fn e4m3_to_f32(x: u8) -> f32 {
    let sign = if (x & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let mag = x & 0x7F;
    if mag == 0x7F {
        return f32::NAN;
    }
    let exp = i32::from(mag >> 3);
    let man = f32::from(mag & 0x07);
    let val = if exp == 0 {
        man * 2.0f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * val
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f16_le(bytes: &[u8], off: usize) -> f32 {
    f16_to_f32(read_u16_le(bytes, off))
}

#[inline]
fn iq_parity_neg(sign7: u8, lane: usize) -> bool {
    if lane < 7 {
        ((sign7 >> lane) & 1) != 0
    } else {
        (sign7.count_ones() & 1) != 0
    }
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

fn dequantize_q4_0(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    for j in 0..16 {
        let b = raw_blk[2 + j];
        out[j] = d * f32::from((b & 0x0F) as i8 - 8);
        out[j + 16] = d * f32::from((b >> 4) as i8 - 8);
    }
}

fn dequantize_q4_1(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let m = read_f16_le(raw_blk, 2);
    for j in 0..16 {
        let b = raw_blk[4 + j];
        out[j] = d * f32::from(b & 0x0F) + m;
        out[j + 16] = d * f32::from(b >> 4) + m;
    }
}

fn dequantize_q5_0(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let qh = read_u32_le(raw_blk, 2);
    for j in 0..16 {
        let b = raw_blk[6 + j];
        let xh0 = ((qh >> j) << 4) & 0x10;
        let xh1 = (qh >> (j + 12)) & 0x10;
        let x0 = ((u32::from(b & 0x0F) | xh0) as i32) - 16;
        let x1 = ((u32::from(b >> 4) | xh1) as i32) - 16;
        out[j] = d * (x0 as f32);
        out[j + 16] = d * (x1 as f32);
    }
}

fn dequantize_q5_1(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let m = read_f16_le(raw_blk, 2);
    let qh = read_u32_le(raw_blk, 4);
    for j in 0..16 {
        let b = raw_blk[8 + j];
        let xh0 = ((qh >> j) << 4) & 0x10;
        let xh1 = (qh >> (j + 12)) & 0x10;
        let x0 = u32::from(b & 0x0F) | xh0;
        let x1 = u32::from(b >> 4) | xh1;
        out[j] = d * (x0 as f32) + m;
        out[j + 16] = d * (x1 as f32) + m;
    }
}

fn dequantize_q2_k(raw_blk: &[u8], out: &mut [f32]) {
    let scales = &raw_blk[0..16];
    let qs = &raw_blk[16..80];
    let d = read_f16_le(raw_blk, 80);
    let dmin = read_f16_le(raw_blk, 82);
    let mut y = 0usize;
    let mut is = 0usize;
    for n in (0..256).step_by(128) {
        let q = &qs[n / 4..n / 4 + 32];
        let mut shift = 0u32;
        for _j in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * f32::from(sc & 0x0F);
            let ml = dmin * f32::from(sc >> 4);
            for &qb in &q[0..16] {
                out[y] = dl * f32::from((qb >> shift) & 3) - ml;
                y += 1;
            }
            let sc = scales[is];
            is += 1;
            let dl = d * f32::from(sc & 0x0F);
            let ml = dmin * f32::from(sc >> 4);
            for &qb in &q[16..32] {
                out[y] = dl * f32::from((qb >> shift) & 3) - ml;
                y += 1;
            }
            shift += 2;
        }
    }
}

fn dequantize_q3_k(raw_blk: &[u8], out: &mut [f32]) {
    let hmask = &raw_blk[0..32];
    let qs = &raw_blk[32..96];
    let scales_raw = &raw_blk[96..108];
    let d_all = read_f16_le(raw_blk, 108);

    let mut scales = [0i8; 16];
    for i in 0..8 {
        let lo = scales_raw[i] & 0x0F;
        let hi = (scales_raw[8 + (i % 4)] >> (2 * (i / 4))) & 0x03;
        scales[i] = ((lo | (hi << 4)) as i8) - 32;
    }
    for i in 8..16 {
        let lo = scales_raw[i - 8] >> 4;
        let hi = (scales_raw[8 + (i % 4)] >> (2 * (i / 4))) & 0x03;
        scales[i] = ((lo | (hi << 4)) as i8) - 32;
    }

    let mut y = 0usize;
    let mut is = 0usize;
    let mut m = 1u8;
    for n in (0..256).step_by(128) {
        let q = &qs[n / 4..n / 4 + 32];
        let mut shift = 0u32;
        for _j in 0..4 {
            let dl = d_all * f32::from(scales[is]);
            is += 1;
            for l in 0..16 {
                let q2 = (q[l] >> shift) & 3;
                let q_val = (q2 as i8) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                out[y] = dl * f32::from(q_val);
                y += 1;
            }
            let dl = d_all * f32::from(scales[is]);
            is += 1;
            for l in 16..32 {
                let q2 = (q[l] >> shift) & 3;
                let q_val = (q2 as i8) - if (hmask[l] & m) != 0 { 0 } else { 4 };
                out[y] = dl * f32::from(q_val);
                y += 1;
            }
            shift += 2;
            m <<= 1;
        }
    }
}

fn dequantize_q4_k(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let dmin = read_f16_le(raw_blk, 2);
    let scales = &raw_blk[4..16];
    let qs = &raw_blk[16..144];
    let mut y = 0usize;
    let mut is = 0usize;
    for j in (0..256).step_by(64) {
        let q = &qs[j / 2..j / 2 + 32];
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * f32::from(sc1);
        let mn1 = dmin * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let mn2 = dmin * f32::from(m2);
        for &qb in q {
            out[y] = d1 * f32::from(qb & 0x0F) - mn1;
            out[y + 32] = d2 * f32::from(qb >> 4) - mn2;
            y += 1;
        }
        y += 32;
        is += 2;
    }
}

fn dequantize_q5_k(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let dmin = read_f16_le(raw_blk, 2);
    let scales = &raw_blk[4..16];
    let qh = &raw_blk[16..48];
    let qs = &raw_blk[48..176];
    let mut y = 0usize;
    let mut is = 0usize;
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    for j in (0..256).step_by(64) {
        let ql = &qs[j / 2..j / 2 + 32];
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * f32::from(sc1);
        let mn1 = dmin * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let mn2 = dmin * f32::from(m2);
        for l in 0..32 {
            let q_lo = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
            let q_hi = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
            out[y + l] = d1 * f32::from(q_lo) - mn1;
            out[y + l + 32] = d2 * f32::from(q_hi) - mn2;
        }
        y += 64;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn dequantize_q6_k(raw_blk: &[u8], out: &mut [f32]) {
    let ql = &raw_blk[0..128];
    let qh = &raw_blk[128..192];
    let scales = &raw_blk[192..208];
    let d = read_f16_le(raw_blk, 208);
    for half in 0..2 {
        let ql_h = &ql[half * 64..half * 64 + 64];
        let qh_h = &qh[half * 32..half * 32 + 32];
        let sc_h = &scales[half * 8..half * 8 + 8];
        let y_base = half * 128;
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i8 - 32;
            let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32;
            let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
            let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32;
            out[y_base + l] = (d * f32::from(sc_h[is] as i8)) * f32::from(q1);
            out[y_base + l + 32] = (d * f32::from(sc_h[is + 2] as i8)) * f32::from(q2);
            out[y_base + l + 64] = (d * f32::from(sc_h[is + 4] as i8)) * f32::from(q3);
            out[y_base + l + 96] = (d * f32::from(sc_h[is + 6] as i8)) * f32::from(q4);
        }
    }
}

fn dequantize_iq2_xxs(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let qs = &raw_blk[2..66];
    for ib32 in 0..8 {
        let sub = &qs[ib32 * 8..ib32 * 8 + 8];
        let aux32 = read_u32_le(sub, 4);
        let db = d * (0.5 + ((aux32 >> 28) & 0x0F) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_REF[sub[l] as usize];
            let sign7 = ((aux32 >> (7 * l)) & 0x7F) as u8;
            for j in 0..8 {
                let mag = ((grid >> (8 * j)) & 0xFF) as u8;
                let v = db * f32::from(mag);
                out[ib32 * 32 + l * 8 + j] = if iq_parity_neg(sign7, j) { -v } else { v };
            }
        }
    }
}

fn dequantize_iq2_xs(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let qs = &raw_blk[2..66];
    let scales = &raw_blk[66..74];
    for ib32 in 0..8 {
        let sc_byte = scales[ib32];
        let db0 = d * (0.5 + f32::from(sc_byte & 0x0F)) * 0.25;
        let db1 = d * (0.5 + f32::from(sc_byte >> 4)) * 0.25;
        for l in 0..4 {
            let db = if l < 2 { db0 } else { db1 };
            let w = read_u16_le(qs, (ib32 * 4 + l) * 2);
            let grid = IQ2XS_REF[(w & 511) as usize];
            let sign7 = ((w >> 9) & 0x7F) as u8;
            for j in 0..8 {
                let mag = ((grid >> (8 * j)) & 0xFF) as u8;
                let v = db * f32::from(mag);
                out[ib32 * 32 + l * 8 + j] = if iq_parity_neg(sign7, j) { -v } else { v };
            }
        }
    }
}

fn dequantize_iq2_s(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let qs = &raw_blk[2..34];
    let signs = &raw_blk[34..66];
    let qh = &raw_blk[66..74];
    let scales = &raw_blk[74..82];
    for ib32 in 0..8 {
        let sc_byte = scales[ib32];
        let db0 = d * (0.5 + f32::from(sc_byte & 0x0F)) * 0.25;
        let db1 = d * (0.5 + f32::from(sc_byte >> 4)) * 0.25;
        let qh_b = qh[ib32];
        for l in 0..4 {
            let db = if l < 2 { db0 } else { db1 };
            let grp = ib32 * 4 + l;
            let idx = usize::from(qs[grp]) | (usize::from((qh_b >> (2 * l)) & 0x03) << 8);
            let grid = IQ2S_REF[idx];
            let s_byte = signs[grp];
            for j in 0..8 {
                let mag = ((grid >> (8 * j)) & 0xFF) as u8;
                let v = db * f32::from(mag);
                out[grp * 8 + j] = if ((s_byte >> j) & 1) != 0 { -v } else { v };
            }
        }
    }
}

fn dequantize_iq3_xxs(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let qs = &raw_blk[2..66];
    let scales = &raw_blk[66..98];
    for ib32 in 0..8 {
        let aux32 = read_u32_le(scales, ib32 * 4);
        let db = d * (0.5 + ((aux32 >> 28) & 0x0F) as f32) * 0.5;
        for l in 0..4 {
            let g0 = IQ3XXS_REF[qs[ib32 * 8 + 2 * l] as usize];
            let g1 = IQ3XXS_REF[qs[ib32 * 8 + 2 * l + 1] as usize];
            let sign7 = ((aux32 >> (7 * l)) & 0x7F) as u8;
            for j in 0..4 {
                let mag = ((g0 >> (8 * j)) & 0xFF) as u8;
                let v = db * f32::from(mag);
                out[ib32 * 32 + l * 8 + j] = if iq_parity_neg(sign7, j) { -v } else { v };
            }
            for j in 0..4 {
                let mag = ((g1 >> (8 * j)) & 0xFF) as u8;
                let v = db * f32::from(mag);
                out[ib32 * 32 + l * 8 + 4 + j] =
                    if iq_parity_neg(sign7, 4 + j) { -v } else { v };
            }
        }
    }
}

fn dequantize_iq3_s(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let qs = &raw_blk[2..66];
    let qh = &raw_blk[66..74];
    let signs = &raw_blk[74..106];
    let scales = &raw_blk[106..110];
    for ib32 in 0..8 {
        let sc4 = (scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0F;
        let db = d * (1.0 + 2.0 * f32::from(sc4));
        let qh_b = qh[ib32];
        for l in 0..4 {
            let grp = ib32 * 4 + l;
            let idx0 = usize::from(qs[2 * grp]) | (usize::from((qh_b >> (2 * l)) & 1) << 8);
            let idx1 =
                usize::from(qs[2 * grp + 1]) | (usize::from((qh_b >> (2 * l + 1)) & 1) << 8);
            let g0 = IQ3S_REF[idx0];
            let g1 = IQ3S_REF[idx1];
            let s_byte = signs[grp];
            for j in 0..4 {
                let mag = ((g0 >> (8 * j)) & 0xFF) as u8;
                let v = db * f32::from(mag);
                out[grp * 8 + j] = if ((s_byte >> j) & 1) != 0 { -v } else { v };
            }
            for j in 0..4 {
                let mag = ((g1 >> (8 * j)) & 0xFF) as u8;
                let v = db * f32::from(mag);
                out[grp * 8 + 4 + j] = if ((s_byte >> (4 + j)) & 1) != 0 { -v } else { v };
            }
        }
    }
}

fn dequantize_iq4_xs(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let scales_h = read_u16_le(raw_blk, 2);
    let scales_l = &raw_blk[4..8];
    let qs = &raw_blk[8..136];
    for ib in 0..8 {
        let ls_lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
        let ls_hi = ((scales_h >> (2 * ib)) & 0x03) as u8;
        let ls = ((ls_lo | (ls_hi << 4)) as i8) - 32;
        let dl = d * f32::from(ls);
        let q = &qs[ib * 16..ib * 16 + 16];
        for j in 0..16 {
            let b = q[j];
            out[ib * 32 + j] = dl * f32::from(IQ4NL_REF[(b & 0x0F) as usize]);
            out[ib * 32 + 16 + j] = dl * f32::from(IQ4NL_REF[(b >> 4) as usize]);
        }
    }
}

fn dequantize_iq1_s(raw_blk: &[u8], out: &mut [f32]) {
    let d = read_f16_le(raw_blk, 0);
    let qs = &raw_blk[2..34];
    let qh = &raw_blk[34..50];
    for ib32 in 0..8 {
        let qh_w = read_u16_le(qh, ib32 * 2);
        let ls = (qh_w >> 12) & 0x07;
        let dl = d * f32::from(2 * ls + 1);
        let delta = if (qh_w & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
        for l in 0..4 {
            let grp = ib32 * 4 + l;
            let idx = usize::from(qs[grp]) | (usize::from((qh_w >> (3 * l)) & 0x07) << 8);
            let grid = IQ1S_REF[idx];
            for j in 0..8 {
                let g = ((grid >> (8 * j)) & 0xFF) as u8 as i8;
                out[grp * 8 + j] = dl * (f32::from(g) + delta);
            }
        }
    }
}

fn dequantize_iq1_m(raw_blk: &[u8], out: &mut [f32]) {
    let qs = &raw_blk[0..32];
    let qh = &raw_blk[32..48];
    let scales = &raw_blk[48..56];
    let sc0 = read_u16_le(scales, 0);
    let sc1 = read_u16_le(scales, 2);
    let sc2 = read_u16_le(scales, 4);
    let sc3 = read_u16_le(scales, 6);
    let d_bits = ((sc0 & 0xF000) >> 12)
        | ((sc1 & 0xF000) >> 8)
        | ((sc2 & 0xF000) >> 4)
        | (sc3 & 0xF000);
    let d = f16_to_f32(d_bits);
    let sc_words = [sc0, sc1, sc2, sc3];

    for ib in 0..16 {
        let sc_w = sc_words[ib / 4];
        let ls = (sc_w >> (3 * (ib % 4))) & 0x07;
        let dl = d * f32::from(2 * ls + 1);
        for l in 0..2 {
            let grp = ib * 2 + l;
            let qh_b = (qh[grp / 2] >> (4 * (grp % 2))) & 0x0F;
            let idx = usize::from(qs[grp]) | (usize::from(qh_b & 0x07) << 8);
            let delta = if (qh_b & 0x08) != 0 { -0.125f32 } else { 0.125f32 };
            let grid = IQ1S_REF[idx];
            for j in 0..8 {
                let g = ((grid >> (8 * j)) & 0xFF) as u8 as i8;
                out[grp * 8 + j] = dl * (f32::from(g) + delta);
            }
        }
    }
}

fn dequantize_tq1_0(raw_blk: &[u8], out: &mut [f32]) {
    let qs = &raw_blk[0..48];
    let qh = &raw_blk[48..52];
    let d = read_f16_le(raw_blk, 52);
    const POW3: [u16; 5] = [1, 3, 9, 27, 81];
    let mut y = 0usize;
    for &pow3 in &POW3 {
        for &qb in &qs[0..32] {
            let q = (((u16::from(qb) * pow3) & 0xFF) * 3) >> 8;
            out[y] = d * f32::from(q as i8 - 1);
            y += 1;
        }
    }
    for &pow3 in &POW3 {
        for &qb in &qs[32..48] {
            let q = (((u16::from(qb) * pow3) & 0xFF) * 3) >> 8;
            out[y] = d * f32::from(q as i8 - 1);
            y += 1;
        }
    }
    for &pow3 in &POW3[0..4] {
        for &hb in qh {
            let q = (((u16::from(hb) * pow3) & 0xFF) * 3) >> 8;
            out[y] = d * f32::from(q as i8 - 1);
            y += 1;
        }
    }
}

fn dequantize_tq2_0(raw_blk: &[u8], out: &mut [f32]) {
    let qs = &raw_blk[0..64];
    let d = read_f16_le(raw_blk, 64);
    let mut y = 0usize;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..chunk * 32 + 32];
        for grp in 0..4 {
            let shift = 2 * grp;
            for &qb in q {
                let v = ((qb >> shift) & 0x03) as i8 - 1;
                out[y] = d * f32::from(v);
                y += 1;
            }
        }
    }
}

/// Dequantize a single raw GGML block of `encoding` into `out`.
pub fn dequantize_block(encoding: Encoding, raw_blk: &[u8], out: &mut [f32]) -> Result<(), String> {
    let be = encoding.block_elements() as usize;
    let rbb = encoding.block_bytes() as usize;
    if raw_blk.len() < rbb {
        return Err(format!(
            "{} block too short: got {}, need {rbb}",
            encoding.ggml_name(),
            raw_blk.len()
        ));
    }
    if out.len() < be {
        return Err(format!(
            "{} output slice too short: got {}, need {be}",
            encoding.ggml_name(),
            out.len()
        ));
    }

    match encoding {
        Encoding::F32 => {
            out[0] = f32::from_le_bytes([raw_blk[0], raw_blk[1], raw_blk[2], raw_blk[3]]);
        }
        Encoding::F16 => out[0] = read_f16_le(raw_blk, 0),
        Encoding::BF16 => out[0] = bf16_to_f32(read_u16_le(raw_blk, 0)),
        Encoding::F8E4M3 => out[0] = e4m3_to_f32(raw_blk[0]),
        Encoding::Q4_0 => dequantize_q4_0(raw_blk, out),
        Encoding::Q4_1 => dequantize_q4_1(raw_blk, out),
        Encoding::Q5_0 => dequantize_q5_0(raw_blk, out),
        Encoding::Q5_1 => dequantize_q5_1(raw_blk, out),
        Encoding::Q8_0 | Encoding::Q8_1 => {
            let d = read_f16_le(raw_blk, 0);
            let qs_off = if encoding == Encoding::Q8_1 { 4 } else { 2 };
            for j in 0..32 {
                out[j] = d * f32::from(raw_blk[qs_off + j] as i8);
            }
        }
        Encoding::Q8K => {
            let d = f32::from_le_bytes([raw_blk[0], raw_blk[1], raw_blk[2], raw_blk[3]]);
            for j in 0..256 {
                out[j] = d * f32::from(raw_blk[4 + j] as i8);
            }
        }
        Encoding::Q2K => dequantize_q2_k(raw_blk, out),
        Encoding::Q3K => dequantize_q3_k(raw_blk, out),
        Encoding::Q4K => dequantize_q4_k(raw_blk, out),
        Encoding::Q5K => dequantize_q5_k(raw_blk, out),
        Encoding::Q6K => dequantize_q6_k(raw_blk, out),
        Encoding::Iq2Xxs => dequantize_iq2_xxs(raw_blk, out),
        Encoding::Iq2Xs => dequantize_iq2_xs(raw_blk, out),
        Encoding::Iq2S => dequantize_iq2_s(raw_blk, out),
        Encoding::Iq3Xxs => dequantize_iq3_xxs(raw_blk, out),
        Encoding::Iq3S => dequantize_iq3_s(raw_blk, out),
        Encoding::Iq4Nl => {
            let d = read_f16_le(raw_blk, 0);
            let qs = &raw_blk[2..18];
            for j in 0..16 {
                let b = qs[j];
                out[j] = d * f32::from(IQ4NL_REF[(b & 0x0F) as usize]);
                out[j + 16] = d * f32::from(IQ4NL_REF[(b >> 4) as usize]);
            }
        }
        Encoding::Iq4Xs => dequantize_iq4_xs(raw_blk, out),
        Encoding::Iq1S => dequantize_iq1_s(raw_blk, out),
        Encoding::Iq1M => dequantize_iq1_m(raw_blk, out),
        Encoding::Mxfp4 => {
            let d = e8m0_to_f32_half(raw_blk[0]);
            let qs = &raw_blk[1..17];
            for j in 0..16 {
                let b = qs[j];
                out[j] = d * f32::from(MXFP4_REF[(b & 0x0F) as usize]);
                out[j + 16] = d * f32::from(MXFP4_REF[(b >> 4) as usize]);
            }
        }
        Encoding::Nvfp4 => {
            let d_bytes = &raw_blk[0..4];
            let qs = &raw_blk[4..36];
            for sub in 0..4 {
                let d = ue4m3_to_f32_half(d_bytes[sub]);
                let q = &qs[sub * 8..sub * 8 + 8];
                for j in 0..8 {
                    let b = q[j];
                    out[sub * 16 + j] = d * f32::from(MXFP4_REF[(b & 0x0F) as usize]);
                    out[sub * 16 + 8 + j] = d * f32::from(MXFP4_REF[(b >> 4) as usize]);
                }
            }
        }
        Encoding::Q1_0 => {
            let d = read_f16_le(raw_blk, 0);
            let qs = &raw_blk[2..18];
            for j in 0..16 {
                let b = qs[j];
                for bit in 0..8 {
                    out[j * 8 + bit] = if ((b >> bit) & 1) != 0 { d } else { -d };
                }
            }
        }
        Encoding::Q2_0 => {
            let d = read_f16_le(raw_blk, 0);
            let qs = &raw_blk[2..18];
            for j in 0..16 {
                let b = qs[j];
                for slot in 0..4 {
                    let q = ((b >> (2 * slot)) & 0x03) as i8 - 1;
                    out[j * 4 + slot] = d * f32::from(q);
                }
            }
        }
        Encoding::Tq1_0 => dequantize_tq1_0(raw_blk, out),
        Encoding::Tq2_0 => dequantize_tq2_0(raw_blk, out),
        other => {
            return Err(format!(
                "unsupported encoding {:?} in ggml reference dequantizer",
                other
            ));
        }
    }

    Ok(())
}

/// Dequantize a 32-element `MXFP8` (`e8m0: u8 @ 0, qs: e4m3[32] @ 1`) raw block into `out`.
pub fn dequantize_mxfp8_block(raw_blk: &[u8], out: &mut [f32]) -> Result<(), String> {
    if raw_blk.len() < 33 {
        return Err(format!(
            "MXFP8 block too short: got {}, need 33",
            raw_blk.len()
        ));
    }
    if out.len() < 32 {
        return Err(format!(
            "MXFP8 output slice too short: got {}, need 32",
            out.len()
        ));
    }
    let d = e8m0_to_f32(raw_blk[0]);
    for i in 0..32 {
        out[i] = d * e4m3_to_f32(raw_blk[1 + i]);
    }
    Ok(())
}

/// Dequantize `num_elems` elements (rounded up to whole blocks) of `encoding` from `raw`.
pub fn dequantize_blocks(encoding: Encoding, raw: &[u8], num_elems: usize) -> Result<Vec<f32>, String> {
    let be = encoding.block_elements() as usize;
    let rbb = encoding.block_bytes() as usize;
    let n_blocks = num_elems.div_ceil(be);
    let need = n_blocks * rbb;
    if raw.len() < need {
        return Err(format!(
            "{} buffer too short: got {}, need {need}",
            encoding.ggml_name(),
            raw.len()
        ));
    }
    let mut out = vec![0.0f32; n_blocks * be];
    for b in 0..n_blocks {
        dequantize_block(
            encoding,
            &raw[b * rbb..(b + 1) * rbb],
            &mut out[b * be..(b + 1) * be],
        )?;
    }
    out.truncate(num_elems);
    Ok(out)
}
