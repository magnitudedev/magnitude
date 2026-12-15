//! Exact CPU conversions. Each timed worker executes the emitted active-width
//! body with distinct input and result addresses for every conversion.
//! Pool submission, operand construction and verification are outside it.

use super::{verify_timed, ProbeContext};
use seismic_codegen::{cpu::CpuSimdEmitter, SimtBuilder};
use seismic_cpu::Executor;
use seismic_lang::registry::{bf16_round, f16_bits, f16_round, f16_to_f32};
use seismic_lang::types::DType;
use seismic_operand::{CpuScalarOp, SampledRate};

use super::super::scalar::{bf16_bits, input, ELEMENTS};

struct Window {
    narrow: Vec<u16>,
    wide: Vec<f32>,
}

impl Window {
    fn prepare(op: CpuScalarOp, worker: usize, window: usize, active: u32) -> Self {
        use CpuScalarOp::*;
        let phase = (worker + window) as u32;
        let (narrow, wide) = (0..ELEMENTS.next_multiple_of(active))
            .map(|i| {
                let j = (i + phase) % ELEMENTS;
                match op {
                    F16ToF32 => (f16_bits(input(j, 13)), f32::NAN),
                    Bf16ToF32 => (bf16_bits(input(j, 16)), f32::NAN),
                    F32ToF16 => (u16::MAX, input(j, 13)),
                    F32ToBf16 => (u16::MAX, input(j, 16)),
                    _ => unreachable!("not a conversion"),
                }
            })
            .unzip();
        Self { narrow, wide }
    }

    fn correct(&self, op: CpuScalarOp) -> bool {
        use CpuScalarOp::*;
        self.narrow
            .iter()
            .zip(&self.wide)
            .all(|(&bits, &x)| match op {
                F16ToF32 => x.to_bits() == f16_to_f32(bits).to_bits(),
                Bf16ToF32 => x.to_bits() == u32::from(bits) << 16,
                F32ToF16 => bits == f16_bits(x),
                F32ToBf16 => bits == bf16_bits(x),
                _ => unreachable!("not a conversion"),
            })
    }
}

pub(super) fn compile(
    spec: &seismic_operand::DeviceSpec,
    op: CpuScalarOp,
) -> super::NativeProgram {
    use CpuScalarOp::*;
    let b = CpuSimdEmitter::from_device_spec(spec, format!("seismic_probe_{op:?}"))?;
    b.set_kernel_meta(crate::hardware_profile::probe_meta(b.subgroup_size(), b.subgroup_size()));
    b.set_exact_math(true);
    let peer = b.load_buf_base(0);
    let wide = b.load_buf_base(1);
    let lane = b.tid_x();
    let width = b.load_param_u32(0);
    b.for_loop_u32(
        b.const_u32(0),
        b.load_param_u32(1),
        b.const_u32(1),
        None,
        |b, i| {
            let index = b.add_u32(b.mul_u32(i, width), lane);
            let a = b.mul_u32(index, b.const_u32(2));
            let z = b.mul_u32(index, b.const_u32(4));
            match op {
                F16ToF32 => b.st_global_f32(wide, z, b.cvt_f16_to_f32(b.ld_global_u16(peer, a))),
                Bf16ToF32 => b.st_global_f32(wide, z, b.cvt_bf16_to_f32(b.ld_global_u16(peer, a))),
                F32ToF16 => b.st_global_u16(peer, a, b.cvt_f32_to_f16(b.ld_global_f32(wide, z))),
                F32ToBf16 => b.st_global_u16(peer, a, b.cvt_f32_to_bf16(b.ld_global_f32(wide, z))),
                I32ToF32 => b.st_global_f32(peer, z,
                    seismic_codegen::lower::i32_bits_to_f32(b, b.ld_global_u32(wide, z, false))),
                F16Roundtrip | Bf16Roundtrip => {
                    let ty = if op == F16Roundtrip {
                        DType::F16
                    } else {
                        DType::BF16
                    };
                    let rounded = seismic_codegen::lower::emit_storage_rounding(
                        b,
                        b.ld_global_f32(wide, z),
                        ty,
                        true,
                    )?;
                    b.st_global_f32(peer, z, rounded);
                }
                _ => return Err(format!("expected a CPU conversion, got {op:?}")),
            }
            Ok(())
        },
    )?;
    b.compile_native_cached()
}

pub(super) fn measure(
    ctx: &ProbeContext<'_>,
    executor: &Executor,
    op: CpuScalarOp,
    active: u32,
) -> Result<SampledRate, String> {
    use CpuScalarOp::*;
    let kernel = ctx.scalar_program(op, compile)?;
    let packets = u64::from(ELEMENTS.div_ceil(active));
    let words = [u64::from(active), packets];
    if op == I32ToF32 {
        return verify_timed(ctx, executor, op, active, packets,
            |worker, window| {
                let source = (0..ELEMENTS.next_multiple_of(active)).map(|i|
                    i.wrapping_add((worker + window) as u32).wrapping_mul(0x9e37_79b9) as i32
                ).collect::<Vec<_>>();
                (source, vec![f32::NAN; ELEMENTS.next_multiple_of(active) as usize])
            },
            |(source, dest)| {
                let bufs = [dest.as_mut_ptr() as u64, source.as_ptr() as u64];
                // SAFETY: each active lane accesses one private 32-bit word per packet.
                unsafe { kernel.call(&bufs, &words, [0; 3], active) };
            },
            |(source, dest)| source.iter().zip(dest).all(|(&x, &y)| (x as f32).to_bits() == y.to_bits()),
        );
    }
    // RoundTo returns a widened, NaN-canonicalized F32. It writes a
    // different element width than an explicit narrowing cast.
    if matches!(op, F16Roundtrip | Bf16Roundtrip) {
        let (shift, round) = if op == F16Roundtrip {
            (13, f16_round as fn(f32) -> f32)
        } else {
            (16, bf16_round as fn(f32) -> f32)
        };
        return verify_timed(
            ctx,
            executor,
            op,
            active,
            packets,
            |worker, window| {
                let phase = (worker + window) as u32;
                let mut source: Vec<_> = (0..ELEMENTS.next_multiple_of(active))
                    .map(|i| input((i + phase) % ELEMENTS, shift))
                    .collect();
                // Exact RoundTo canonicalizes a NaN even when the target
                // storage instruction preserves its sign or payload.
                source[0] = f32::from_bits(0xffc0_1234);
                source[1] = -0.;
                source[2] = 2f32.powi(-24);
                (source, vec![f32::from_bits(u32::MAX); ELEMENTS.next_multiple_of(active) as usize])
            },
            |(src, dst)| {
                let bufs = [dst.as_mut_ptr() as u64, src.as_ptr() as u64];
                // SAFETY: each active lane iteration reads and writes
                // one separate F32 at the same in-bounds index.
                unsafe { kernel.call(&bufs, &words, [0; 3], active) };
            },
            |(src, dst)| {
                src.iter().zip(dst).all(|(&x, &y)| {
                    let expected = if x.is_nan() {
                        0x7fc0_0000
                    } else {
                        round(x).to_bits()
                    };
                    y.to_bits() == expected
                })
            },
        );
    }
    verify_timed(
        ctx,
        executor,
        op,
        active,
        packets,
        |worker, window| Window::prepare(op, worker, window, active),
        |data| {
            let bufs = [
                data.narrow.as_mut_ptr() as u64,
                data.wide.as_mut_ptr() as u64,
            ];
            // SAFETY: private disjoint worker buffers have the same padded size.
            // The two words describe the active width and packet count.
            unsafe { kernel.call(&bufs, &words, [0; 3], active) };
        },
        |data| data.correct(op),
    )
}

#[cfg(test)]
#[test]
fn conversion_operands_cover_both_rounding_directions_and_reject_skipped_work() {
    use CpuScalarOp::*;
    for (shift, encode) in [(13, f16_bits as fn(f32) -> u16), (16, bf16_bits)] {
        let vals: Vec<_> = (0..8).map(|i| encode(input(i, shift))).collect();
        let one = vals[0];
        assert_eq!(
            vals,
            [one, one, one, one + 1, one + 1, one + 1, one + 2, one + 2]
        );
        assert_eq!(input(ELEMENTS / 2, shift), -1.);
    }
    for op in [F16ToF32, Bf16ToF32, F32ToF16, F32ToBf16] {
        let mut data = Window::prepare(op, 1, 2, 1);
        assert!(!data.correct(op));
        for (bits, x) in data.narrow.iter_mut().zip(&mut data.wide) {
            match op {
                F16ToF32 => *x = f16_to_f32(*bits),
                Bf16ToF32 => *x = f32::from_bits(u32::from(*bits) << 16),
                F32ToF16 => *bits = f16_bits(*x),
                F32ToBf16 => *bits = bf16_bits(*x),
                _ => unreachable!(),
            }
        }
        assert!(data.correct(op));
        data.narrow[ELEMENTS as usize / 2] ^= 1;
        assert!(!data.correct(op));
    }
}
