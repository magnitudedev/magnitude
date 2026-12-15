//! CPU services outside the common hardware profile, measured on the same
//! physical worker cohort. SMT siblings are separate execution choices.
mod conversion;
mod integer;
mod q8;
mod rht;

use super::super::cpu::{body_seconds, checked_body_seconds, observations};
use super::super::protocol;
use super::ProbeContext;
use super::scalar::{arithmetic_recipe, arithmetic_samples};
use crate::backends::OpenedKind;
use seismic_codegen::cpu::CompiledCpuKernel;
use seismic_cpu::native::amx::{TileProbe, TileProduct};
use seismic_cpu::{Executor, VectorProduct};
use seismic_operand::recipe::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, PackedDotSignMode,
};
use seismic_operand::{CpuScalarOp, DeviceSpec, LegalMatrixAtomId, PhysicalService, SampledRate};
use std::num::NonZeroUsize;
use std::sync::Arc;

pub(super) type NativeProgram = Result<Arc<CompiledCpuKernel>, String>;

/// The native cache keeps weak references. Keep one program per operation
/// alive for this calibration; active widths and trip counts are ABI inputs.
pub(super) type ScalarPrograms = [std::cell::OnceCell<NativeProgram>; CpuScalarOp::COUNT];

impl ProbeContext<'_> {
    fn scalar_program(
        &self,
        op: CpuScalarOp,
        compile: fn(&DeviceSpec, CpuScalarOp) -> NativeProgram,
    ) -> Result<&CompiledCpuKernel, String> {
        self.cpu_programs[op.ordinal()]
            .get_or_init(|| {
                let start = std::time::Instant::now();
                let program = compile(self.spec, op);
                self.record("cpu_program", (op, start.elapsed().as_secs_f64()));
                program
            })
            .as_deref()
            .map_err(Clone::clone)
    }
}

pub(super) fn measure(
    ctx: &ProbeContext<'_>,
    service: PhysicalService,
) -> Result<SampledRate, String> {
    use PhysicalService::*;
    let OpenedKind::Cpu(opened) = ctx.kind else {
        return Err("CPU service requires an opened CPU pool".into());
    };
    let executor = opened.executor();
    match service {
        GpuScalar(_) | GpuGroup | GpuFmaStep | GpuFmaWave => {
            Err("GPU service unavailable on CPU".into())
        }
        DramRead | L2Read | Launch | VectorF32 => ctx.common(service),
        CpuTileSession => {
            let input = ctx
                .spec
                .amx_tile_input()
                .ok_or("no AMX tile session on this CPU")?;
            let job = tile_probe(input)?;
            let pairs = 1024;
            let seconds = observations(|| {
                body_seconds(executor, |_| {
                    for _ in 0..pairs {
                        drop(job.session());
                    }
                })
            })
            .map_err(|e| e.to_string())?;
            ctx.record("cpu_tile_sessions", (pairs, executor.workers(), seconds));
            protocol::body((pairs * executor.workers()) as f64, seconds)
        }
        CpuQ8(valid) => q8::measure(ctx, executor, valid),
        CpuScalar(op, active) => {
            use CpuScalarOp::*;
            match op {
                RhtSign => rht::measure(ctx, executor, active),
                DivI32 | RemI32 => integer::measure(ctx, executor, op, active),
                RsqrtF32 | DivF32 | Exp2F32 | StrictDivF32 | StrictSqrtF32 | StrictNegF32
                | StrictExpF32 | StrictMaxF32 | StrictTanhF32 | StrictUpperF32
                | StrictLowerF32 | BitOrU32 | CmpSelectF32 | CmpSelectI32 => {
                    arithmetic(ctx, executor, op, active)
                }
                F16ToF32 | Bf16ToF32 | F32ToF16 | F32ToBf16 | F16Roundtrip | Bf16Roundtrip
                | I32ToF32 => conversion::measure(ctx, executor, op, active),
            }
        }
        LoadStore => load_store(executor, ctx),
        Matrix(id) => matrix(executor, ctx.spec, id),
        PackedIntDot(index, sign) => packed(executor, ctx.spec, index, sign),
        WorkgroupMemory | WorkgroupBarrier | SubgroupBarrier => {
            Err("CPU pool has no independent hardware workgroup or subgroup service".into())
        }
    }
}

/// Measure one issued read and write per copied byte, without attributing
/// traffic to a memory tier. Keep both buffers local and verify every copied
/// byte outside the timed body so the compiler cannot elide copies.
fn load_store(executor: &Executor, ctx: &ProbeContext<'_>) -> Result<SampledRate, String> {
    const BYTES: usize = seismic_cpu::SCRATCH_ALIGNMENT as usize;
    const COPIES: usize = 128;
    let seconds = observations(|| {
        checked_body_seconds(
            executor,
            |item| {
                let mut source = [0u8; BYTES];
                for (k, slot) in source.iter_mut().enumerate() {
                    *slot = (item as u8).wrapping_add(k as u8) | 1;
                }
                let dest = source.map(|b| !b);
                (source, dest)
            },
            |(source, dest)| {
                for _ in 0..COPIES {
                    dest.copy_from_slice(std::hint::black_box(&*source));
                    std::hint::black_box(&*dest);
                }
            },
            |(source, dest)| source == dest,
        )
    })
    .map_err(|e| e.to_string())?;
    let work = (executor.workers() * BYTES * COPIES * 2) as f64;
    ctx.record("cpu_load_store", (work, seconds));
    protocol::body(work, seconds)
}

fn vector(executor: &Executor, product: VectorProduct) -> Result<SampledRate, String> {
    let job = executor.vector_product(product)?;
    let rounds = NonZeroUsize::new(1 << 15).unwrap();
    let seconds = observations(|| body_seconds(executor, |_| job.run(rounds)))
        .map_err(|e| e.to_string())?;
    protocol::body(
        (job.products(rounds.get()) * executor.workers() * 2) as f64,
        seconds,
    )
}

fn packed(
    executor: &Executor,
    spec: &DeviceSpec,
    index: usize,
    sign: PackedDotSignMode,
) -> Result<SampledRate, String> {
    // Single shared PackedDotSpec eligibility witness via `DeviceSpec::legal_packed_dots`.
    let legal = spec
        .legal_packed_dots()
        .into_iter()
        .find(|d| d.capability_index() == index && d.sign() == sign)
        .ok_or_else(|| format!("no matching CPU dot probe for index={index} {sign:?}"))?;
    vector(
        executor,
        match legal.sign() {
            PackedDotSignMode::SignedSigned => VectorProduct::Signed,
            PackedDotSignMode::UnsignedUnsigned => VectorProduct::Unsigned,
            PackedDotSignMode::MixedSignedness => VectorProduct::Mixed,
        },
    )
}

fn matrix(
    executor: &Executor,
    spec: &DeviceSpec,
    id: LegalMatrixAtomId,
) -> Result<SampledRate, String> {
    let legal = spec
        .legal_matrix_atom(id)
        .ok_or_else(|| format!("missing CPU matrix atom {id:?}"))?;
    let atom = legal.spec();
    let caps = spec.capabilities();
    use MatrixElem::{BF16, F32};
    if *atom
        == MatrixAtomSpec::new_dense(
            1,
            16,
            2,
            BF16,
            BF16,
            F32,
            MatrixAtomScope::Thread,
            None,
            MatrixLayoutTransparency::ExplicitLaneMap,
        )
    {
        return vector(executor, VectorProduct::Bf16);
    }
    let job = tile_probe(
        atom.amx_input(&caps.execution_mode_edges)
            .ok_or_else(|| format!("unsupported CPU matrix atom {atom:?}"))?,
    )?;
    let rounds = NonZeroUsize::new(1 << 10).unwrap();
    let seconds = observations(|| {
        checked_body_seconds(
            executor,
            |_| job.session(),
            |session| session.run(rounds),
            |_| true,
        )
    })
    .map_err(|e| e.to_string())?;
    protocol::body(
        (job.products(rounds) * executor.workers() * 2) as f64,
        seconds,
    )
}

fn tile_probe(input: MatrixElem) -> Result<TileProbe, String> {
    TileProbe::new(match input {
        MatrixElem::BF16 => TileProduct::Bf16,
        MatrixElem::F16 => TileProduct::F16,
        MatrixElem::S8 => TileProduct::I8,
        _ => return Err(format!("unsupported AMX input {input:?}")),
    })
}

/// Observe only the generated worker body. Each worker owns its buffers,
/// prepares fresh operands and checks every output before publication.
fn verify_timed<T>(
    ctx: &ProbeContext<'_>,
    executor: &Executor,
    service: CpuScalarOp,
    active: u32,
    events_per_run: u64,
    prepare: impl Fn(usize, usize) -> T + Sync,
    run: impl Fn(&mut T) + Sync,
    verify: impl Fn(&T) -> bool + Sync,
) -> Result<SampledRate, String> {
    let mut window = 0;
    let seconds = observations(|| {
        window += 1;
        checked_body_seconds(executor, |item| prepare(item, window), &run, &verify)
    })
    .map_err(|e| format!("{service:?}: {e}"))?;
    let events = events_per_run
        .checked_mul(executor.workers() as u64)
        .ok_or("CPU scalar service count overflow")?;
    ctx.record("cpu_scalar", (service, active, events, seconds));
    protocol::body(events as f64, seconds)
}

fn compile_arithmetic(spec: &DeviceSpec, service: CpuScalarOp) -> NativeProgram {
    use seismic_codegen::{SimtBuilder, cpu::CpuSimdEmitter};
    use CpuScalarOp::*;
    let b = CpuSimdEmitter::from_device_spec(spec, "scalar_arithmetic")?;
    b.set_exact_math(!matches!(service, RsqrtF32 | DivF32 | Exp2F32));
    b.set_kernel_meta(crate::hardware_profile::probe_meta(
        b.subgroup_size(),
        b.subgroup_size(),
    ));
    let width = b.load_param_u32(1);
    let input = b.load_buf_base(0);
    let output = b.load_buf_base(1);
    let divisor = b.load_param_u32(0);
    let comparison = match service {
        StrictUpperF32 => Some(seismic_codegen::SimtCmp::Gt),
        StrictLowerF32 => Some(seismic_codegen::SimtCmp::Lt),
        _ => None,
    };
    b.for_loop_u32(
        b.const_u32(0),
        b.load_param_u32(2),
        b.const_u32(1),
        None,
        |b, i| {
            let offset = b.mul_u32(b.add_u32(b.mul_u32(i, width), b.tid_x()), b.const_u32(4));
            let x = b.ld_global_u32(input, offset, false);
            let result = if let Some(cmp) = comparison {
                let x = b.bitcast_u32_to_f32(x);
                let bound = b.bitcast_u32_to_f32(divisor);
                let choose = seismic_codegen::lower::cmp_f32_ordered(b, cmp, x, bound);
                b.bitcast_f32_to_u32(b.selp_f32(bound, x, choose))
            } else if service == BitOrU32 {
                b.or_u32(x, divisor)
            } else if service == CmpSelectF32 {
                let xf = b.bitcast_u32_to_f32(x);
                let bound = b.bitcast_u32_to_f32(divisor);
                let choose =
                    seismic_codegen::lower::cmp_f32_ordered(b, seismic_codegen::SimtCmp::Gt, xf, bound);
                b.bitcast_f32_to_u32(b.selp_f32(xf, bound, choose))
            } else if service == CmpSelectI32 {
                let sign = b.const_u32(0x8000_0000);
                let choose = b.cmp_u32(
                    seismic_codegen::SimtCmp::Gt,
                    b.xor_u32(x, sign),
                    b.xor_u32(divisor, sign),
                );
                b.selp_u32(x, divisor, choose)
            } else if matches!(service, RsqrtF32 | DivF32 | Exp2F32) {
                let x = b.bitcast_u32_to_f32(x);
                b.bitcast_f32_to_u32(match service {
                    RsqrtF32 => b.rsqrt_f32(x),
                    DivF32 => b.div_f32(x, b.bitcast_u32_to_f32(divisor)),
                    Exp2F32 => b.exp2_f32(x),
                    _ => unreachable!(),
                })
            } else {
                let (recipe, arity) = arithmetic_recipe(service);
                b.emit_word_recipe(&recipe, &[x, divisor][..arity])?
            };
            b.st_global_u32(output, offset, result);
            Ok(())
        },
    )?;
    b.compile_native_cached()
}

fn arithmetic(
    ctx: &ProbeContext<'_>,
    executor: &Executor,
    service: CpuScalarOp,
    active: u32,
) -> Result<SampledRate, String> {
    let packets = 8192u32.div_ceil(active);
    let compiled = ctx.scalar_program(service, compile_arithmetic)?;
    use CpuScalarOp::*;
    let is_native = matches!(service, RsqrtF32 | DivF32 | Exp2F32);

    // Independent off-center verification pass for native ops against exact f64
    // references under contract-derived CPU bounds (0 / 2 / 4 ULP), without
    // widening the bit-exact center checks below.
    if is_native {
        let samples = super::scalar::native_off_center_samples(service);
        let max_ulps = super::scalar::cpu_native_off_center_ulps(service);
        let check_packets = (samples.len() as u32).div_ceil(active);
        let total = (check_packets * active) as usize;
        let off_in: Vec<f32> = (0..total)
            .map(|i| samples[i % samples.len()].0)
            .collect();
        let mut off_out = vec![u32::MAX; total];
        let bufs = [off_in.as_ptr() as u64, off_out.as_mut_ptr() as u64];
        let words = [
            u64::from(super::scalar::DIVISOR.to_bits()),
            u64::from(active),
            u64::from(check_packets),
        ];
        // SAFETY: `off_in` and `off_out` hold `check_packets * active` elements.
        unsafe { compiled.call(&bufs, &words, [0; 3], active) };
        let label = format!("CPU {service:?}(off-center, active={active})");
        for (i, &actual_bits) in off_out.iter().enumerate() {
            let exact = samples[i % samples.len()].1;
            super::scalar::verify_native_f64(&label, i, actual_bits, exact, 0.0, max_ulps)?;
        }
    }

    let (inputs, expected, divisor_bits) = match service {
        RsqrtF32 | DivF32 | Exp2F32 => {
            let words = std::array::from_fn(|i| super::scalar::native_words(service, i as u32));
            (
                words.map(|(x, _)| x),
                words.map(|(_, y)| y),
                super::scalar::DIVISOR.to_bits(),
            )
        }
        BitOrU32 | CmpSelectF32 | CmpSelectI32 => {
            let words =
                std::array::from_fn(|i| super::scalar::bitwise_cmp_words(service, i as u32));
            let param_bits = match service {
                BitOrU32 => super::scalar::BITOR_MASK,
                CmpSelectF32 => super::scalar::DIVISOR.to_bits(),
                CmpSelectI32 => super::scalar::CMP_SELECT_I32_BOUND as u32,
                _ => unreachable!(),
            };
            (words.map(|(x, _)| x), words.map(|(_, y)| y), param_bits)
        }
        _ => {
            let (xs, ys, d) = arithmetic_samples(service);
            (xs.map(f32::to_bits), ys, d.to_bits())
        }
    };
    struct Work {
        input: Vec<u32>,
        output: Vec<u32>,
        offset: usize,
    }
    verify_timed(
        ctx,
        executor,
        service,
        active,
        u64::from(packets),
        |worker, window| Work {
            input: (0..packets * active)
                .map(|i| inputs[(i as usize + worker + window) % inputs.len()])
                .collect(),
            output: vec![u32::MAX; (packets * active) as usize],
            offset: worker + window,
        },
        |work| {
            let bufs = [work.input.as_ptr() as u64, work.output.as_mut_ptr() as u64];
            let words = [
                u64::from(divisor_bits),
                u64::from(active),
                u64::from(packets),
            ];
            // SAFETY: The retained compiled function uses exactly active lanes.
            // Both arrays live across all iterations, each accessing a disjoint packet.
            unsafe { compiled.call(&bufs, &words, [0; 3], active) };
        },
        |work| {
            work.output
                .iter()
                .enumerate()
                .all(|(i, &bits)| bits == expected[(i + work.offset) % expected.len()])
        },
    )
}
