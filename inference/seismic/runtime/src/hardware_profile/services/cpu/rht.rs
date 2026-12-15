//! Generated randomized sign, measured per active packet. The seed, layer,
//! role and block are uniform arguments; lane varies within the block.
use super::{verify_timed, NativeProgram, ProbeContext};
use seismic_codegen::{cpu::CpuSimdEmitter, SimtBuilder};
use seismic_cpu::Executor;
use seismic_lang::rht;
use seismic_operand::{CpuScalarOp, DeviceSpec, SampledRate};

fn compile(spec: &DeviceSpec, op: CpuScalarOp) -> NativeProgram {
    let b = CpuSimdEmitter::from_device_spec(spec, format!("seismic_probe_{op:?}"))?;
    b.set_kernel_meta(crate::hardware_profile::probe_meta(
        b.subgroup_size(),
        b.subgroup_size(),
    ));
    b.set_exact_math(true);
    let out = b.load_buf_base(0);
    let width = b.load_param_u32(0);
    let seed = b.load_param_u64(2);
    let layer = b.load_param_u32(3);
    let role = b.load_param_u32(4);
    let block = b.load_param_u32(5);
    b.for_loop_u32(
        b.const_u32(0),
        b.load_param_u32(1),
        b.const_u32(1),
        None,
        |b, i| {
            let index = b.add_u32(b.mul_u32(i, width), b.tid_x());
            let sign = seismic_codegen::lower::emit_rht_sign(b, seed, layer, role, block, index);
            b.st_global_u32(
                out,
                b.mul_u32(index, b.const_u32(4)),
                b.bitcast_f32_to_u32(sign),
            );
            Ok(())
        },
    )?;
    b.compile_native_cached()
}

pub(super) fn measure(
    ctx: &ProbeContext<'_>,
    executor: &Executor,
    active: u32,
) -> Result<SampledRate, String> {
    let op = CpuScalarOp::RhtSign;
    let compiled = ctx.scalar_program(op, compile)?;
    let packets = 8192u32.div_ceil(active);
    verify_timed(
        ctx,
        executor,
        op,
        active,
        u64::from(packets),
        |worker, window| {
            let seed = ((worker as u64) << 32) ^ window as u64;
            let words = [
                active as u64,
                packets as u64,
                seed,
                worker as u64,
                window as u64 & 1,
                0xff00_0000 | window as u64,
            ];
            let output = vec![0u32; (packets * active) as usize];
            (words, output)
        },
        |(words, output)| {
            // SAFETY: every active lane writes its own element in the complete, live output allocation.
            unsafe { compiled.call(&[output.as_mut_ptr() as u64], words, [0; 3], active) };
        },
        |(words, output)| {
            let prefix =
                rht::block_prefix(words[2], words[3], words[4], words[5], &mut rht::evaluate);
            output.iter().enumerate().all(|(lane, &actual)| {
                let neg = rht::sign_bit(prefix, lane as u64, &mut rht::evaluate);
                actual
                    == if neg == 0 {
                        1f32.to_bits()
                    } else {
                        (-1f32).to_bits()
                    }
            })
        },
    )
}
