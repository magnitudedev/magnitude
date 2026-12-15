//! Dynamic signed Euclidean quotient and remainder. Use exactly the lowering
//! selected for checked signed operands, with a different divisor per lane.
use super::{verify_timed, NativeProgram, ProbeContext};
use seismic_codegen::{cpu::CpuSimdEmitter, SimtBuilder};
use seismic_cpu::Executor;
use seismic_operand::{CpuScalarOp, DeviceSpec, SampledRate};

fn compile(spec: &DeviceSpec, op: CpuScalarOp) -> NativeProgram {
    let b = CpuSimdEmitter::from_device_spec(spec, format!("seismic_probe_{op:?}"))?;
    b.set_kernel_meta(crate::hardware_profile::probe_meta(
        b.subgroup_size(),
        b.subgroup_size(),
    ));
    b.set_exact_math(true);
    let lhs = b.load_buf_base(0);
    let rhs = b.load_buf_base(1);
    let out = b.load_buf_base(2);
    let width = b.load_param_u32(0);
    b.for_loop_u32(
        b.const_u32(0),
        b.load_param_u32(1),
        b.const_u32(1),
        None,
        |b, i| {
            let index = b.add_u32(b.mul_u32(i, width), b.tid_x());
            let offset = b.mul_u32(index, b.const_u32(4));
            let value = seismic_codegen::lower::emit_divrem_i32(
                b,
                b.ld_global_u32(lhs, offset, false),
                b.ld_global_u32(rhs, offset, false),
                None,
                op == CpuScalarOp::RemI32,
            )?;
            b.st_global_u32(out, offset, value);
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
    let compiled = ctx.scalar_program(op, compile)?;
    let packets = 8192u32.div_ceil(active);
    let words = [u64::from(active), u64::from(packets)];
    verify_timed(
        ctx,
        executor,
        op,
        active,
        u64::from(packets),
        |worker, window| {
            let (lhs, rhs): (Vec<_>, Vec<_>) = (0..packets * active)
                .map(|i| {
                    let seed = i.wrapping_add((worker + window) as u32);
                    let x = seed.wrapping_mul(0x9e37_79b9) as i32;
                    let y = (seed % 8191 + 2) as i32;
                    (x, if seed & 1 == 0 { y } else { -y })
                })
                .unzip();
            // |divisor| >= 2: neither operation can yield i32::MIN.
            let output = vec![i32::MIN; lhs.len()];
            (lhs, rhs, output)
        },
        |(lhs, rhs, output)| {
            let bufs = [
                lhs.as_ptr() as u64,
                rhs.as_ptr() as u64,
                output.as_mut_ptr() as u64,
            ];
            // SAFETY: the generated loop addresses packets * active distinct
            // words of each buffer. All three allocations outlive the call.
            unsafe { compiled.call(&bufs, &words, [0; 3], active) };
        },
        |(lhs, rhs, output)| {
            lhs.iter().zip(rhs).zip(output).all(|((&a, &b), &actual)| {
                actual
                    == if op == CpuScalarOp::RemI32 {
                        a.rem_euclid(b)
                    } else {
                        a.div_euclid(b)
                    }
            })
        },
    )
}
