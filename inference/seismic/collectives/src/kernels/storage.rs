//! Collective storage codecs. Reduction operands widen to FP32 before arithmetic.
//! An exact copy instead moves raw bits, including NaN payloads and signed zero.

use crate::dtype::CollectiveDType;
use seismic_codegen::ptx::{PtxEmitter, PtxF32, PtxU32, PtxU64};
use seismic_codegen::{SimtBuilder, Window16B};

pub(super) fn load(b: &PtxEmitter<'_>, base: PtxU64, dtype: CollectiveDType) -> PtxF32 {
    let zero = b.const_u32(0);
    match dtype {
        CollectiveDType::F32 => b.ld_global_f32(base, zero),
        CollectiveDType::F16 => b.cvt_f16_to_f32(b.ld_global_u16(base, zero)),
        CollectiveDType::Bf16 => b.cvt_bf16_to_f32(b.ld_global_u16(base, zero)),
    }
}

pub(super) fn store(b: &PtxEmitter<'_>, base: PtxU64, dtype: CollectiveDType, value: PtxF32) {
    let zero = b.const_u32(0);
    match dtype {
        CollectiveDType::F32 => b.st_global_f32(base, zero, value),
        CollectiveDType::F16 => b.st_global_u16(base, zero, b.cvt_f32_to_f16(value)),
        CollectiveDType::Bf16 => b.st_global_u16(base, zero, b.cvt_f32_to_bf16(value)),
    }
}

// The launch plan selects v4 only for aligned, complete packets. In these entries
// the guarded count and index are both in packets, including the FP32 side of a pack.
fn packet(b: &PtxEmitter<'_>, base: PtxU64) -> Window16B<PtxU64, PtxU32> {
    Window16B::verified(
        base,
        b.const_u32(0),
        "collective v4 dispatch and packet index guard",
    )
}

pub(super) fn load_f32x4(b: &PtxEmitter<'_>, base: PtxU64) -> [PtxF32; 4] {
    b.ld_global_v4_f32(packet(b, base), false, None)
}

pub(super) fn store_f32x4(b: &PtxEmitter<'_>, base: PtxU64, values: [PtxF32; 4]) {
    b.st_global_v4_f32(packet(b, base), values, None);
}

pub(super) fn load_bf16x4(b: &PtxEmitter<'_>, base: PtxU64) -> [PtxF32; 4] {
    unpack_bf16x4(b, b.ld_global_v2_u32(base, b.const_u32(0), false))
}

pub(super) fn unpack_bf16x4(b: &PtxEmitter<'_>, words: [PtxU32; 2]) -> [PtxF32; 4] {
    let shift = b.const_u32(16);
    let mask = b.const_u32(0xffff_0000);
    let [[x, y], [z, w]] = words.map(|word| {
        [
            b.bitcast_u32_to_f32(b.shl_u32(word, shift)),
            b.bitcast_u32_to_f32(b.and_u32(word, mask)),
        ]
    });
    [x, y, z, w]
}

pub(super) fn store_bf16x4(
    b: &PtxEmitter<'_>,
    base: PtxU64,
    [x, y, z, w]: [PtxF32; 4],
) -> Result<(), String> {
    let words = [
        b.pack_f32x2_to_bf16x2_u32(x, y)?,
        b.pack_f32x2_to_bf16x2_u32(z, w)?,
    ];
    b.st_global_v2_u32(base, b.const_u32(0), words);
    Ok(())
}

pub(super) fn copy(b: &PtxEmitter<'_>, vector: bool, bf16: bool) -> Result<(), String> {
    let i = super::thread_index(b, b.load_param_u32(0))?;
    let dst = |stride| super::offset(b, b.load_buf_base(0), i, stride);
    let src = |stride| super::offset(b, b.load_buf_base(1), i, stride);
    match (vector, bf16) {
        (true, false) => {
            let words = b.ld_global_v4_u32(packet(b, src(16)), false);
            b.st_global_v4_u32(packet(b, dst(16)), words);
        }
        (false, false) => {
            let zero = b.const_u32(0);
            b.st_global_u16(dst(2), zero, b.ld_global_u16(src(2), zero));
        }
        (true, true) => store_bf16x4(b, dst(8), load_f32x4(b, src(16)))?,
        (false, true) => {
            let value = load(b, src(4), CollectiveDType::F32);
            store(b, dst(2), CollectiveDType::Bf16, value);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::generated_entry;

    #[test]
    fn packed_copy_preserves_lane_order() {
        let entry = generated_entry("seismic_copy_f32_to_bf16_v4");
        let registers = |op: &str| {
            entry
                .lines()
                .find(|line| line.contains(op))
                .unwrap()
                .split_once('{')
                .unwrap()
                .1
                .split_once('}')
                .unwrap()
                .0
                .split(',')
                .map(str::trim)
                .collect::<Vec<_>>()
        };
        let input = registers("ld.global.v4.f32");
        let output = registers("st.global.v2.u32");
        assert_eq!((input.len(), output.len()), (4, 2));
        for (word, pair) in output.iter().zip(input.chunks_exact(2)) {
            // PTX cvt packs its second source into the low half of the destination.
            assert!(
                entry.contains(&format!(
                    "cvt.rn.bf16x2.f32 {word}, {}, {};",
                    pair[1], pair[0]
                )),
                "{entry}"
            );
        }
    }

    #[test]
    fn copy_guards_complete_packets_and_scalar_tails_before_access() {
        for (name, read, write, conversion, count) in [
            (
                "seismic_copy_u16",
                "ld.global.u16",
                "st.global.u16",
                "cvt.rn.",
                0,
            ),
            (
                "seismic_copy_v4_u32",
                "ld.global.v4.u32",
                "st.global.v4.u32",
                "cvt.rn.",
                0,
            ),
            (
                "seismic_copy_f32_to_bf16",
                "ld.global.f32",
                "st.global.u16",
                "cvt.rn.bf16.f32",
                1,
            ),
            (
                "seismic_copy_f32_to_bf16_v4",
                "ld.global.v4.f32",
                "st.global.v2.u32",
                "cvt.rn.bf16x2.f32",
                2,
            ),
        ] {
            let entry = generated_entry(name);
            let (guard, body) = entry.split_once("ret;").expect("guarded lane exit");
            assert!(
                guard.contains("setp.lt.u32") && guard.contains("@!"),
                "{entry}"
            );
            assert!(!guard.contains(".global."), "{entry}");
            assert_eq!(body.matches("ld.global").count(), 1, "{entry}");
            assert_eq!(body.matches("st.global").count(), 1, "{entry}");
            assert!(body.contains(read) && body.contains(write), "{entry}");
            assert_eq!(body.matches(conversion).count(), count, "{entry}");
        }
    }
}
