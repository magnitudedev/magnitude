//! One uniform activation packet per CPU SIMD instruction group. Compile
//! once for all prefixes. The uniform selector is outside each counted loop.
use super::{protocol, NativeProgram, ProbeContext};
use crate::hardware_profile::cpu::{checked_body_seconds, observations};
use seismic_codegen::{cpu::CpuSimdEmitter, SimtBuilder, SimtCmp};
use seismic_cpu::Executor;
use seismic_lang::cpu::{code, scale_on, F32Grid, CPU_Q8_GROUP};
use seismic_operand::{DeviceSpec, SampledRate};

const WIDTH: u32 = CPU_Q8_GROUP as u32;
const WORDS: u32 = WIDTH / 4 + 1;

fn compile(spec: &DeviceSpec) -> NativeProgram {
    let b = CpuSimdEmitter::from_device_spec(spec, "seismic_probe_cpu_q8")?;
    b.set_kernel_meta(crate::hardware_profile::probe_meta(
        b.subgroup_size(),
        b.subgroup_size(),
    ));
    b.set_exact_math(true);
    let input = b.load_buf_base(0);
    let output = b.load_buf_base(1);
    let count = b.load_param_u32(1);
    let prefix = b.load_param_u32(0);
    for valid in 1..=WIDTH {
        b.if_else(
            b.cmp_u32(SimtCmp::Eq, prefix, b.const_u32(valid)),
            |b| {
                b.for_loop_u32(b.const_u32(0), count, b.const_u32(1), None, |b, i| {
                    let src = b.add_base_u64(input, b.mul_wide_u32(i, b.const_u32(4 * valid)));
                    let (words, scale) = b.quantize_cpu_q8(src, valid)?;
                    let start = b.mul_u32(i, b.const_u32(4 * WORDS));
                    for (j, w) in words
                        .into_iter()
                        .chain([b.bitcast_f32_to_u32(scale)])
                        .enumerate()
                    {
                        b.st_global_u32(output, b.add_u32(start, b.const_u32(4 * j as u32)), w);
                    }
                    Ok(())
                })
            },
            |_| Ok(()),
        )?;
    }
    b.compile_native_cached()
}

fn expected(input: &[f32], valid: u32) -> Vec<u32> {
    let mut out = Vec::new();
    for values in input.chunks_exact(valid as usize) {
        let peak = values.iter().map(|v| v.abs()).fold(0., f32::max);
        let scale = scale_on::<F32Grid>(peak);
        let mut bytes = [0; WIDTH as usize];
        for (byte, &x) in bytes.iter_mut().zip(values) {
            *byte = code(x, scale) as u8;
        }
        out.extend(
            bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap())),
        );
        out.push(scale.to_bits());
    }
    out
}

pub(super) fn measure(
    ctx: &ProbeContext<'_>,
    executor: &Executor,
    valid: u32,
) -> Result<SampledRate, String> {
    let kernel = ctx
        .q8
        .get_or_init(|| compile(ctx.spec))
        .as_deref()
        .map_err(Clone::clone)?;
    // Same activation volume as the conversion and division windows for
    // full packets. Preserve that packet count for partial groups.
    let packets = 8192 / WIDTH;
    let params = [u64::from(valid), u64::from(packets)];
    let mut window = 0;
    let seconds = observations(|| {
        window += 1;
        checked_body_seconds(
            executor,
            |worker| {
                let x: Vec<_> = (0..packets * valid)
                    .map(|i| {
                        i.wrapping_add((worker + window) as u32)
                            .wrapping_mul(0x9e37_79b9) as i32 as f32
                    })
                    .collect();
                let reference = expected(&x, valid);
                let out: Vec<u32> = reference.iter().map(|v| !v).collect();
                (x, reference, out)
            },
            |(x, _, out)| {
                let bufs = [x.as_ptr() as u64, out.as_mut_ptr() as u64];
                // SAFETY: each packet reads valid floats and stores eight
                // words and one scale. A single active lane writes the uniform result.
                unsafe { kernel.call(&bufs, &params, [0; 3], 1) };
            },
            |(_, expected, out)| expected == out,
        )
    })
    .map_err(|e| e.to_string())?;
    let events = (packets as u64)
        .checked_mul(executor.workers() as u64)
        .ok_or("CPU Q8 count overflow")?;
    ctx.record("cpu_q8", (valid, events, seconds));
    protocol::body(events as f64, seconds)
}
