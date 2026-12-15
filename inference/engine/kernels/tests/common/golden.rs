//! Stable digest of a published result or storage plane. The golden files
//! store two independent 64-bit multiply-xorshift lanes as 32 hex digits.
pub fn hash(bytes: &[u8]) -> String {
    let mix = |mut x: u64| {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51afd7ed558ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
        x ^ (x >> 33)
    };
    let (mut a, mut b) = (0x243f_6a88_85a3_08d3u64, 0x1319_8a2e_0370_7344u64);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        a = mix(a ^ word).wrapping_add(0x9e37_79b9_7f4a_7c15);
        b = mix(b.rotate_left(29) ^ word.wrapping_mul(0x2545_f491_4f6c_dd1d));
    }
    let mut tail = [0u8; 8];
    tail[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
    let word = u64::from_le_bytes(tail);
    a = mix(a ^ word ^ bytes.len() as u64);
    b = mix(b ^ word.rotate_left(17) ^ (bytes.len() as u64).wrapping_mul(3));
    format!("{a:016x}{b:016x}")
}
