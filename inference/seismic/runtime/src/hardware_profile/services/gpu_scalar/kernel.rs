//! One scalar operation per lane and iteration.
//!
//! Exhaustive over [`GpuScalarOp`] (zero wildcard `_ =>` arms).
//! Narrow F16/BF16 loads and stores pack consecutive 2-byte elements.
use super::super::scalar;
use crate::hardware_profile::{CompiledProbeSource, emit_probe_for_backend, probe_meta};
use seismic_codegen::{DirectLaunchAbi, SimtBuilder, SimtCmp};
use seismic_lang::{
    registry::{bf16_round, f16_bits, f16_round, f16_to_f32},
    rht,
    types::DType,
};
use seismic_operand::{
    CpuScalarOp, DeviceSpec, GpuNarrowCvtOp, GpuScalarOp, GpuUniversalScalarOp,
};
use std::sync::OnceLock;

// An odd period keeps power-of-two grid strides out of phase.
pub(super) const PERIOD: u32 = scalar::ELEMENTS - 1;
pub(super) const DIVISOR_BITS: u32 = scalar::DIVISOR.to_bits();

const RHT_SEED: u64 = 0x1234_5678_9abc_def0;
const RHT_LAYER: u32 = 3;
const RHT_ROLE: u32 = 1;
const RHT_BLOCK: u32 = 0xff00_0007;

/// Input byte width per element in `buf_0` (2 bytes for packed F16/BF16 loads, 4 bytes otherwise).
pub(super) fn in_width_bytes(op: GpuScalarOp) -> u64 {
    match op {
        GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F16ToF32 | GpuNarrowCvtOp::Bf16ToF32) => 2,
        GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F32ToF16 | GpuNarrowCvtOp::F32ToBf16) => 4,
        GpuScalarOp::Universal(
            GpuUniversalScalarOp::StrictDivF32
            | GpuUniversalScalarOp::StrictSqrtF32
            | GpuUniversalScalarOp::StrictNegF32
            | GpuUniversalScalarOp::StrictExpF32
            | GpuUniversalScalarOp::StrictMaxF32
            | GpuUniversalScalarOp::StrictTanhF32
            | GpuUniversalScalarOp::StrictUpperF32
            | GpuUniversalScalarOp::StrictLowerF32
            | GpuUniversalScalarOp::F16Roundtrip
            | GpuUniversalScalarOp::Bf16Roundtrip
            | GpuUniversalScalarOp::I32ToF32
            | GpuUniversalScalarOp::RhtSign
            | GpuUniversalScalarOp::RsqrtF32
            | GpuUniversalScalarOp::DivF32
            | GpuUniversalScalarOp::Exp2F32
            | GpuUniversalScalarOp::BitOrU32
            | GpuUniversalScalarOp::CmpSelectF32
            | GpuUniversalScalarOp::CmpSelectI32,
        ) => 4,
    }
}

/// Output byte width per element in `buf_1` (2 bytes for packed F16/BF16 stores, 4 bytes otherwise).
pub(super) fn out_width_bytes(op: GpuScalarOp) -> u64 {
    match op {
        GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F32ToF16 | GpuNarrowCvtOp::F32ToBf16) => 2,
        GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F16ToF32 | GpuNarrowCvtOp::Bf16ToF32) => 4,
        GpuScalarOp::Universal(
            GpuUniversalScalarOp::StrictDivF32
            | GpuUniversalScalarOp::StrictSqrtF32
            | GpuUniversalScalarOp::StrictNegF32
            | GpuUniversalScalarOp::StrictExpF32
            | GpuUniversalScalarOp::StrictMaxF32
            | GpuUniversalScalarOp::StrictTanhF32
            | GpuUniversalScalarOp::StrictUpperF32
            | GpuUniversalScalarOp::StrictLowerF32
            | GpuUniversalScalarOp::F16Roundtrip
            | GpuUniversalScalarOp::Bf16Roundtrip
            | GpuUniversalScalarOp::I32ToF32
            | GpuUniversalScalarOp::RhtSign
            | GpuUniversalScalarOp::RsqrtF32
            | GpuUniversalScalarOp::DivF32
            | GpuUniversalScalarOp::Exp2F32
            | GpuUniversalScalarOp::BitOrU32
            | GpuUniversalScalarOp::CmpSelectF32
            | GpuUniversalScalarOp::CmpSelectI32,
        ) => 4,
    }
}

pub(super) fn is_native_approx(op: GpuScalarOp) -> bool {
    match op {
        GpuScalarOp::Universal(
            GpuUniversalScalarOp::RsqrtF32
            | GpuUniversalScalarOp::DivF32
            | GpuUniversalScalarOp::Exp2F32,
        ) => true,
        GpuScalarOp::Universal(
            GpuUniversalScalarOp::StrictDivF32
            | GpuUniversalScalarOp::StrictSqrtF32
            | GpuUniversalScalarOp::StrictNegF32
            | GpuUniversalScalarOp::StrictExpF32
            | GpuUniversalScalarOp::StrictMaxF32
            | GpuUniversalScalarOp::StrictTanhF32
            | GpuUniversalScalarOp::StrictUpperF32
            | GpuUniversalScalarOp::StrictLowerF32
            | GpuUniversalScalarOp::F16Roundtrip
            | GpuUniversalScalarOp::Bf16Roundtrip
            | GpuUniversalScalarOp::I32ToF32
            | GpuUniversalScalarOp::RhtSign
            | GpuUniversalScalarOp::BitOrU32
            | GpuUniversalScalarOp::CmpSelectF32
            | GpuUniversalScalarOp::CmpSelectI32,
        )
        | GpuScalarOp::NarrowCvt(
            GpuNarrowCvtOp::F16ToF32
            | GpuNarrowCvtOp::F32ToF16
            | GpuNarrowCvtOp::Bf16ToF32
            | GpuNarrowCvtOp::F32ToBf16,
        ) => false,
    }
}

pub(super) fn to_cpu_scalar_op(op: GpuScalarOp) -> CpuScalarOp {
    match op {
        GpuScalarOp::Universal(u) => match u {
            GpuUniversalScalarOp::StrictDivF32 => CpuScalarOp::StrictDivF32,
            GpuUniversalScalarOp::StrictSqrtF32 => CpuScalarOp::StrictSqrtF32,
            GpuUniversalScalarOp::StrictNegF32 => CpuScalarOp::StrictNegF32,
            GpuUniversalScalarOp::StrictExpF32 => CpuScalarOp::StrictExpF32,
            GpuUniversalScalarOp::StrictMaxF32 => CpuScalarOp::StrictMaxF32,
            GpuUniversalScalarOp::StrictTanhF32 => CpuScalarOp::StrictTanhF32,
            GpuUniversalScalarOp::StrictUpperF32 => CpuScalarOp::StrictUpperF32,
            GpuUniversalScalarOp::StrictLowerF32 => CpuScalarOp::StrictLowerF32,
            GpuUniversalScalarOp::F16Roundtrip => CpuScalarOp::F16Roundtrip,
            GpuUniversalScalarOp::Bf16Roundtrip => CpuScalarOp::Bf16Roundtrip,
            GpuUniversalScalarOp::I32ToF32 => CpuScalarOp::I32ToF32,
            GpuUniversalScalarOp::RhtSign => CpuScalarOp::RhtSign,
            GpuUniversalScalarOp::RsqrtF32 => CpuScalarOp::RsqrtF32,
            GpuUniversalScalarOp::DivF32 => CpuScalarOp::DivF32,
            GpuUniversalScalarOp::Exp2F32 => CpuScalarOp::Exp2F32,
            GpuUniversalScalarOp::BitOrU32 => CpuScalarOp::BitOrU32,
            GpuUniversalScalarOp::CmpSelectF32 => CpuScalarOp::CmpSelectF32,
            GpuUniversalScalarOp::CmpSelectI32 => CpuScalarOp::CmpSelectI32,
        },
        GpuScalarOp::NarrowCvt(n) => match n {
            GpuNarrowCvtOp::F16ToF32 => CpuScalarOp::F16ToF32,
            GpuNarrowCvtOp::F32ToF16 => CpuScalarOp::F32ToF16,
            GpuNarrowCvtOp::Bf16ToF32 => CpuScalarOp::Bf16ToF32,
            GpuNarrowCvtOp::F32ToBf16 => CpuScalarOp::F32ToBf16,
        },
    }
}

pub(super) fn param_words(op: GpuScalarOp, count: u64, stride_bytes_u32: u64) -> [u64; 6] {
    let word2 = match op {
        GpuScalarOp::Universal(GpuUniversalScalarOp::StrictLowerF32) => {
            u64::from((-scalar::DIVISOR).to_bits())
        }
        GpuScalarOp::Universal(GpuUniversalScalarOp::RhtSign) => u64::from(RHT_BLOCK),
        GpuScalarOp::Universal(GpuUniversalScalarOp::BitOrU32) => u64::from(scalar::BITOR_MASK),
        GpuScalarOp::Universal(GpuUniversalScalarOp::CmpSelectI32) => {
            u64::from(scalar::CMP_SELECT_I32_BOUND as u32)
        }
        GpuScalarOp::Universal(
            GpuUniversalScalarOp::StrictDivF32
            | GpuUniversalScalarOp::StrictSqrtF32
            | GpuUniversalScalarOp::StrictNegF32
            | GpuUniversalScalarOp::StrictExpF32
            | GpuUniversalScalarOp::StrictMaxF32
            | GpuUniversalScalarOp::StrictTanhF32
            | GpuUniversalScalarOp::StrictUpperF32
            | GpuUniversalScalarOp::F16Roundtrip
            | GpuUniversalScalarOp::Bf16Roundtrip
            | GpuUniversalScalarOp::I32ToF32
            | GpuUniversalScalarOp::RsqrtF32
            | GpuUniversalScalarOp::DivF32
            | GpuUniversalScalarOp::Exp2F32
            | GpuUniversalScalarOp::CmpSelectF32,
        )
        | GpuScalarOp::NarrowCvt(
            GpuNarrowCvtOp::F16ToF32
            | GpuNarrowCvtOp::F32ToF16
            | GpuNarrowCvtOp::Bf16ToF32
            | GpuNarrowCvtOp::F32ToBf16,
        ) => u64::from(DIVISOR_BITS),
    };
    [
        count,
        stride_bytes_u32,
        word2,
        RHT_SEED,
        u64::from(RHT_LAYER),
        u64::from(RHT_ROLE),
    ]
}

fn kernel<B: SimtBuilder>(b: &B, op: GpuScalarOp, block: u32) -> Result<(), String> {
    use GpuNarrowCvtOp::*;
    use GpuScalarOp::{NarrowCvt, Universal};
    use GpuUniversalScalarOp::*;

    b.set_exact_math(!is_native_approx(op));
    b.set_kernel_meta(probe_meta(block, 1));
    let input = b.load_buf_base(0);
    let output = b.load_buf_base(1);
    let count = b.load_param_u32(0);
    let stride = b.load_param_u32(1);
    let param2 = b.load_param_u32(2);
    let tid = b.add_u32(b.mul_u32(b.ctaid_x(), b.const_u32(block)), b.tid_x());
    let start = b.mul_u32(tid, b.const_u32(4));

    let rht_params = if matches!(op, Universal(RhtSign)) {
        Some((
            b.load_param_u64(3),
            b.load_param_u32(4),
            b.load_param_u32(5),
        ))
    } else {
        None
    };

    b.for_loop_u32(b.const_u32(0), count, b.const_u32(1), None, |b, i| {
        let offset = b.add_u32(start, b.mul_u32(i, stride));
        match op {
            NarrowCvt(F16ToF32) => {
                let half_offset = b.shr_u32(offset, b.const_u32(1));
                let half = b.ld_global_u16(input, half_offset);
                b.st_global_f32(output, offset, b.cvt_f16_to_f32(half));
            }
            NarrowCvt(F32ToF16) => {
                let x = b.ld_global_f32(input, offset);
                let half_offset = b.shr_u32(offset, b.const_u32(1));
                b.st_global_u16(output, half_offset, b.cvt_f32_to_f16(x));
            }
            NarrowCvt(Bf16ToF32) => {
                let half_offset = b.shr_u32(offset, b.const_u32(1));
                let half = b.ld_global_u16(input, half_offset);
                b.st_global_f32(output, offset, b.cvt_bf16_to_f32(half));
            }
            NarrowCvt(F32ToBf16) => {
                let x = b.ld_global_f32(input, offset);
                let half_offset = b.shr_u32(offset, b.const_u32(1));
                b.st_global_u16(output, half_offset, b.cvt_f32_to_bf16(x));
            }
            Universal(F16Roundtrip) => {
                let result = seismic_codegen::lower::emit_storage_rounding(
                    b,
                    b.ld_global_f32(input, offset),
                    DType::F16,
                    true,
                )?;
                b.st_global_f32(output, offset, result);
            }
            Universal(Bf16Roundtrip) => {
                let result = seismic_codegen::lower::emit_storage_rounding(
                    b,
                    b.ld_global_f32(input, offset),
                    DType::BF16,
                    true,
                )?;
                b.st_global_f32(output, offset, result);
            }
            Universal(RsqrtF32) => {
                let x = b.ld_global_f32(input, offset);
                b.st_global_f32(output, offset, b.rsqrt_f32(x));
            }
            Universal(DivF32) => {
                let x = b.ld_global_f32(input, offset);
                b.st_global_f32(output, offset, b.div_f32(x, b.bitcast_u32_to_f32(param2)));
            }
            Universal(Exp2F32) => {
                let x = b.ld_global_f32(input, offset);
                b.st_global_f32(output, offset, b.exp2_f32(x));
            }
            Universal(I32ToF32) => {
                let x = seismic_codegen::lower::i32_bits_to_f32(
                    b,
                    b.ld_global_u32(input, offset, false),
                );
                b.st_global_f32(output, offset, x);
            }
            Universal(RhtSign) => {
                let (seed, layer, role) = rht_params.expect("RhtSign params");
                let lane = b.ld_global_u32(input, offset, false);
                let sign = seismic_codegen::lower::emit_rht_sign(b, seed, layer, role, param2, lane);
                b.st_global_f32(output, offset, sign);
            }
            Universal(StrictUpperF32) => {
                let x = b.bitcast_u32_to_f32(b.ld_global_u32(input, offset, false));
                let bound = b.bitcast_u32_to_f32(param2);
                let choose = seismic_codegen::lower::cmp_f32_ordered(b, SimtCmp::Gt, x, bound);
                b.st_global_u32(output, offset, b.bitcast_f32_to_u32(b.selp_f32(bound, x, choose)));
            }
            Universal(StrictLowerF32) => {
                let x = b.bitcast_u32_to_f32(b.ld_global_u32(input, offset, false));
                let bound = b.bitcast_u32_to_f32(param2);
                let choose = seismic_codegen::lower::cmp_f32_ordered(b, SimtCmp::Lt, x, bound);
                b.st_global_u32(output, offset, b.bitcast_f32_to_u32(b.selp_f32(bound, x, choose)));
            }
            Universal(BitOrU32) => {
                let x = b.ld_global_u32(input, offset, false);
                b.st_global_u32(output, offset, b.or_u32(x, param2));
            }
            Universal(CmpSelectF32) => {
                let x = b.bitcast_u32_to_f32(b.ld_global_u32(input, offset, false));
                let bound = b.bitcast_u32_to_f32(param2);
                let choose = seismic_codegen::lower::cmp_f32_ordered(b, SimtCmp::Gt, x, bound);
                b.st_global_u32(output, offset, b.bitcast_f32_to_u32(b.selp_f32(x, bound, choose)));
            }
            Universal(CmpSelectI32) => {
                let x = b.ld_global_u32(input, offset, false);
                let sign = b.const_u32(0x8000_0000);
                let choose = b.cmp_u32(
                    SimtCmp::Gt,
                    b.xor_u32(x, sign),
                    b.xor_u32(param2, sign),
                );
                b.st_global_u32(output, offset, b.selp_u32(x, param2, choose));
            }
            Universal(
                StrictDivF32
                | StrictSqrtF32
                | StrictNegF32
                | StrictExpF32
                | StrictMaxF32
                | StrictTanhF32,
            ) => {
                let (recipe, arity) = scalar::arithmetic_recipe(to_cpu_scalar_op(op));
                let x = b.ld_global_u32(input, offset, false);
                let result = b.emit_word_recipe(&recipe, &[x, param2][..arity])?;
                b.st_global_u32(output, offset, result);
            }
        }
        Ok(())
    })
}

fn symbol_name(op: GpuScalarOp) -> String {
    match op {
        GpuScalarOp::Universal(u) => format!("seismic_probe_gpu_{u:?}"),
        GpuScalarOp::NarrowCvt(n) => format!("seismic_probe_gpu_{n:?}"),
    }
}

pub(super) fn emit(
    spec: &DeviceSpec,
    op: GpuScalarOp,
    block: u32,
) -> Result<CompiledProbeSource, String> {
    emit_probe_for_backend(
        spec,
        &symbol_name(op),
        DirectLaunchAbi::new(2, 6),
        block,
        |b| kernel(b, op, block),
        |b| kernel(b, op, block),
        |b| kernel(b, op, block),
    )
}

pub(super) fn words(op: GpuScalarOp, idx: u32) -> (u32, u32) {
    use GpuNarrowCvtOp::*;
    use GpuScalarOp::{NarrowCvt, Universal};
    use GpuUniversalScalarOp::*;

    let i = idx % PERIOD;
    match op {
        Universal(I32ToF32) => {
            let x = i.wrapping_mul(0x9e37_79b9);
            (x, (x as i32 as f32).to_bits())
        }
        Universal(RhtSign) => {
            static PREFIX: OnceLock<u64> = OnceLock::new();
            let prefix = *PREFIX.get_or_init(|| {
                rht::block_prefix(
                    RHT_SEED,
                    u64::from(RHT_LAYER),
                    u64::from(RHT_ROLE),
                    u64::from(RHT_BLOCK),
                    &mut rht::evaluate,
                )
            });
            let lane = i.wrapping_mul(0x9e37_79b9);
            let neg = rht::sign_bit(prefix, u64::from(lane), &mut rht::evaluate);
            let expected = if neg == 0 {
                1f32.to_bits()
            } else {
                (-1f32).to_bits()
            };
            (lane, expected)
        }
        Universal(RsqrtF32 | DivF32 | Exp2F32) => scalar::native_words(to_cpu_scalar_op(op), i),
        Universal(BitOrU32 | CmpSelectF32 | CmpSelectI32) => {
            scalar::bitwise_cmp_words(to_cpu_scalar_op(op), i)
        }
        NarrowCvt(F16ToF32) => {
            let half = f16_bits(scalar::input(i, 13));
            (u32::from(half), f16_to_f32(half).to_bits())
        }
        NarrowCvt(F32ToF16) => {
            let x = scalar::input(i, 13);
            (x.to_bits(), u32::from(f16_bits(x)))
        }
        NarrowCvt(Bf16ToF32) => {
            let half = scalar::bf16_bits(scalar::input(i, 16));
            (u32::from(half), u32::from(half) << 16)
        }
        NarrowCvt(F32ToBf16) => {
            let x = scalar::input(i, 16);
            (x.to_bits(), u32::from(scalar::bf16_bits(x)))
        }
        Universal(F16Roundtrip) => {
            let x = match i {
                0 => f32::from_bits(0xffc0_1234),
                1 => -0.,
                2 => 2f32.powi(-24),
                _ => scalar::input(i, 13),
            };
            let y = if x.is_nan() {
                0x7fc0_0000
            } else {
                f16_round(x).to_bits()
            };
            (x.to_bits(), y)
        }
        Universal(Bf16Roundtrip) => {
            let x = match i {
                0 => f32::from_bits(0xffc0_1234),
                1 => -0.,
                2 => 2f32.powi(-24),
                _ => scalar::input(i, 16),
            };
            let y = if x.is_nan() {
                0x7fc0_0000
            } else {
                bf16_round(x).to_bits()
            };
            (x.to_bits(), y)
        }
        Universal(
            StrictDivF32
            | StrictSqrtF32
            | StrictNegF32
            | StrictExpF32
            | StrictMaxF32
            | StrictTanhF32
            | StrictUpperF32
            | StrictLowerF32,
        ) => {
            let cpu_op = to_cpu_scalar_op(op);
            static TABLES: [OnceLock<[(u32, u32); 16]>; CpuScalarOp::COUNT] =
                [const { OnceLock::new() }; CpuScalarOp::COUNT];
            let table = TABLES[cpu_op.ordinal()].get_or_init(|| {
                let (xs, ys, d) = scalar::arithmetic_samples(cpu_op);
                let expected_div = if matches!(op, Universal(StrictLowerF32)) {
                    (-scalar::DIVISOR).to_bits()
                } else {
                    DIVISOR_BITS
                };
                assert_eq!(d.to_bits(), expected_div);
                std::array::from_fn(|j| (xs[j].to_bits(), ys[j]))
            });
            // Scramble lookup order so adjacent iterations at a power-of-two
            // stride cannot keep consuming identical values in each lane.
            table[(i.wrapping_mul(0x9e37_79b9) >> 28) as usize]
        }
    }
}

/// Dialect contract bounds `(relative_error, absolute_ulps)` for GPU native
/// scalar operations on exact centers vs off-center inputs.
fn native_bounds(
    spec: &DeviceSpec,
    op: GpuScalarOp,
    off_center: bool,
) -> Result<(f64, f64), String> {
    use seismic_operand::DialectVersionFloor::*;
    use GpuNarrowCvtOp::*;
    use GpuScalarOp::{NarrowCvt, Universal};
    use GpuUniversalScalarOp::*;

    match (spec.dialect_floor(), op) {
        (CudaPtx { .. }, Universal(RsqrtF32)) => Ok((2.0_f64.powf(-22.9), 0.0)),
        (CudaPtx { .. }, Universal(DivF32)) => Ok((0.0, 0.0)),
        (CudaPtx { .. }, Universal(Exp2F32)) => Ok((2.0_f64.powf(-22.0), 0.0)),
        (MetalMsl { .. }, Universal(DivF32)) => Ok((0.0, 0.0)),
        (MetalMsl { .. }, Universal(RsqrtF32)) => Ok((0.0, if off_center { 1.0 } else { 0.0 })),
        (MetalMsl { .. }, Universal(Exp2F32)) => Ok((0.0, 3.0)),
        (VulkanSpirv { .. }, Universal(RsqrtF32)) => Ok((0.0, 2.0)),
        (VulkanSpirv { .. }, Universal(DivF32)) => Ok((0.0, 2.5)),
        (VulkanSpirv { .. }, Universal(Exp2F32)) => Ok((0.0, if off_center { 4.0 } else { 19.0 })),
        (CpuIsa { .. }, Universal(RsqrtF32 | DivF32 | Exp2F32))
        | (
            CudaPtx { .. } | MetalMsl { .. } | VulkanSpirv { .. } | CpuIsa { .. },
            Universal(
                StrictDivF32
                | StrictSqrtF32
                | StrictNegF32
                | StrictExpF32
                | StrictMaxF32
                | StrictTanhF32
                | StrictUpperF32
                | StrictLowerF32
                | F16Roundtrip
                | Bf16Roundtrip
                | I32ToF32
                | RhtSign
                | BitOrU32
                | CmpSelectF32
                | CmpSelectI32,
            )
            | NarrowCvt(F16ToF32 | F32ToF16 | Bf16ToF32 | F32ToBf16),
        ) => Err(format!("no native GPU scalar law for {op:?}")),
    }
}

/// Native service probes only (exact centers). The exact recipe never enters
/// this verifier. Both inputs and their mathematical results are positive
/// normal binary32; the oracle constructs them without any rounding ambiguity.
pub(super) fn verify_native(
    spec: &DeviceSpec,
    op: GpuScalarOp,
    expected: &[u8],
    received: &[u8],
) -> Result<u32, String> {
    if !is_native_approx(op)
        || expected.len() != received.len()
        || expected.is_empty()
        || expected.len() % 4 != 0
    {
        return Err(format!("invalid {op:?} native scalar evidence"));
    }
    let (relative, absolute_ulps) = native_bounds(spec, op, false)?;
    let mut peak = 0;
    for (lane, (ex, got)) in expected
        .chunks_exact(4)
        .zip(received.chunks_exact(4))
        .enumerate()
    {
        let a = u32::from_le_bytes(ex.try_into().unwrap());
        let b = u32::from_le_bytes(got.try_into().unwrap());
        let center = f64::from(f32::from_bits(a));
        let result = f64::from(f32::from_bits(b));
        if !f32::from_bits(a).is_normal() || center <= 0.0 || !result.is_finite() {
            return Err(format!(
                "{op:?} invalid witness lane {lane}: {b:#010x} vs {a:#010x}"
            ));
        }
        // For a representable positive center the smaller adjacent spacing
        // is always the distance to the previous float. At a power of two
        // one upward step spans *two* such ULPs.
        let ulp = center - f64::from(f32::from_bits(a - 1));
        let error = (result - center).abs();
        let bound = relative * center + absolute_ulps * ulp;
        if error > bound {
            return Err(format!(
                "{op:?} lane {lane} returned {b:#010x}, expected {a:#010x}, error {} ULP exceeds {} ULP",
                error / ulp,
                bound / ulp
            ));
        }
        peak = peak.max((error / ulp) as u32);
    }
    Ok(peak)
}

/// Independent off-center verification against exact `f64` references with
/// contract-derived bounds (never widens exact-center tolerances).
pub(super) fn verify_native_off_center(
    spec: &DeviceSpec,
    op: GpuScalarOp,
    exact_refs: &[f64],
    received: &[u8],
) -> Result<u32, String> {
    if !is_native_approx(op)
        || exact_refs.is_empty()
        || received.len() != exact_refs.len() * 4
    {
        return Err(format!("invalid {op:?} off-center native evidence"));
    }
    let (relative, absolute_ulps) = native_bounds(spec, op, true)?;
    let label = format!("{op:?}(off-center)");
    let mut peak = 0u32;
    for (lane, (&exact_f64, got)) in exact_refs.iter().zip(received.chunks_exact(4)).enumerate() {
        let actual_bits = u32::from_le_bytes(got.try_into().unwrap());
        let ulp = scalar::verify_native_f64(
            &label,
            lane,
            actual_bits,
            exact_f64,
            relative,
            absolute_ulps,
        )?;
        peak = peak.max(ulp);
    }
    Ok(peak)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_native_scalar_checks_residual_and_rejects_stale_or_truncated_output() {
        use crate::compile_bridge::{
            cuda_device_spec_from_props, metal_device_spec_from_props,
            vulkan_device_spec_from_props,
        };
        use GpuScalarOp::Universal;
        use GpuUniversalScalarOp::{DivF32, Exp2F32, RsqrtF32, StrictDivF32};

        let cuda = cuda_device_spec_from_props(None, Some((8, 6)));
        let metal = metal_device_spec_from_props(None, false);
        let vulkan = vulkan_device_spec_from_props(None);
        for op in [Universal(RsqrtF32), Universal(DivF32)] {
            let (_, y) = words(op, 123);
            let center = y.to_le_bytes();
            for spec in [&cuda, &metal, &vulkan] {
                let check = |actual: &[u8]| verify_native(spec, op, &center, actual);
                assert_eq!(check(&center), Ok(0));
                assert!(check(&(y - 3).to_le_bytes()).is_err());
                assert!(check(&(!y).to_le_bytes()).is_err());
                assert!(check(&center[..3]).is_err());
                assert!(verify_native(spec, Universal(StrictDivF32), &center, &center).is_err());
            }
            let above = (y + 1).to_le_bytes();
            assert!(verify_native(&metal, op, &center, &above).is_err());
            let cuda_result = verify_native(&cuda, op, &center, &above);
            if op == Universal(RsqrtF32) {
                assert_eq!(cuda_result, Ok(2));
                assert_eq!(
                    verify_native(&cuda, op, &center, &(y - 2).to_le_bytes()),
                    Ok(2)
                );
                assert!(verify_native(&cuda, op, &center, &(y + 2).to_le_bytes()).is_err());
                assert_eq!(verify_native(&vulkan, op, &center, &above), Ok(2));
                assert!(verify_native(&vulkan, op, &center, &(y + 2).to_le_bytes()).is_err());
            } else {
                assert!(cuda_result.is_err());
                assert_eq!(
                    verify_native(&vulkan, op, &center, &(y - 2).to_le_bytes()),
                    Ok(2)
                );
            }
        }
        // Exp2F32 off-center contract bounds across CUDA / Metal / Vulkan.
        let exp2_samples = scalar::native_off_center_samples(CpuScalarOp::Exp2F32);
        let exact_refs: Vec<f64> = exp2_samples.iter().map(|&(_, y)| y).collect();
        let exact_bytes: Vec<u8> = exact_refs
            .iter()
            .flat_map(|&y| (y as f32).to_bits().to_le_bytes())
            .collect();
        for spec in [&cuda, &metal, &vulkan] {
            assert!(verify_native_off_center(spec, Universal(Exp2F32), &exact_refs, &exact_bytes).is_ok());
            let mut bad = exact_bytes.clone();
            let corrupt = ((exact_refs[0] as f32).to_bits() + 8).to_le_bytes();
            bad[..4].copy_from_slice(&corrupt);
            assert!(verify_native_off_center(spec, Universal(Exp2F32), &exact_refs, &bad).is_err());
        }
    }

    #[test]
    fn gpu_scalar_kernels_form_and_verify_all_advertised_operations() {
        use crate::compile_bridge::{
            cuda_device_spec_from_props, metal_device_spec_from_props,
            vulkan_device_spec_from_props,
        };
        use GpuNarrowCvtOp::*;
        use GpuScalarOp::{NarrowCvt, Universal};
        use GpuUniversalScalarOp::*;

        let specs = [
            cuda_device_spec_from_props(None, Some((8, 6))),
            cuda_device_spec_from_props(None, Some((12, 0))),
            metal_device_spec_from_props(None, true),
            vulkan_device_spec_from_props(None),
        ];
        for spec in &specs {
            let ops = spec.gpu_scalar_ops();
            // Every GPU advertises all 15 universal scalar operations.
            for u in GpuUniversalScalarOp::ALL {
                assert!(ops.contains(&Universal(u)), "missing universal {u:?}");
            }
            for op in ops {
                let compiled = emit(spec, op, 64)
                    .unwrap_or_else(|e| panic!("{:?} {op:?}: {e}", spec.dialect_floor()));
                assert!(!compiled.source.text.is_empty());
                assert!((0..PERIOD).any(|i| {
                    let (input, expected) = words(op, i);
                    input != expected
                }));
            }
        }
        // Packed 2-byte widths on narrow loads and stores.
        assert_eq!(in_width_bytes(NarrowCvt(F16ToF32)), 2);
        assert_eq!(out_width_bytes(NarrowCvt(F16ToF32)), 4);
        assert_eq!(in_width_bytes(NarrowCvt(Bf16ToF32)), 2);
        assert_eq!(out_width_bytes(NarrowCvt(Bf16ToF32)), 4);
        assert_eq!(in_width_bytes(NarrowCvt(F32ToF16)), 4);
        assert_eq!(out_width_bytes(NarrowCvt(F32ToF16)), 2);
        assert_eq!(in_width_bytes(NarrowCvt(F32ToBf16)), 4);
        assert_eq!(out_width_bytes(NarrowCvt(F32ToBf16)), 2);

        // Halfway rounding cases to even significand for both BF16 and F16.
        assert_eq!(words(NarrowCvt(F32ToBf16), 2).1, 0x3f80);
        assert_eq!(words(NarrowCvt(F32ToBf16), 6).1, 0x3f82);
        assert_eq!(words(Universal(Bf16Roundtrip), 0).1, 0x7fc0_0000);
        assert_eq!(words(Universal(Bf16Roundtrip), 1).1, 0x8000_0000);
        assert_eq!(words(Universal(F16Roundtrip), 0).1, 0x7fc0_0000);
        assert_eq!(words(Universal(F16Roundtrip), 1).1, 0x8000_0000);

        for (op, x, expected) in [
            (Universal(StrictDivF32), 3.25f32, 1.0f32),
            (Universal(StrictSqrtF32), 0.25, 0.5),
            (Universal(StrictNegF32), 0., -0.),
            (Universal(StrictExpF32), 0., 1.),
            (Universal(StrictUpperF32), 8.0, 3.25),
            (Universal(StrictLowerF32), -12.0, -3.25),
            (Universal(StrictMaxF32), 8.0, 8.0),
        ] {
            assert!(
                (0..PERIOD).any(|i| words(op, i) == (x.to_bits(), expected.to_bits())),
                "missing expected witness for {op:?}"
            );
        }
    }
}
