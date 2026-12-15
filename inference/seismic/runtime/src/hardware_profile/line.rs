//! Development-only parameter sweeps over the runtime's hardware probes.
use super::*;
use super::cpu::cpu_seconds;
use crate::{api::CallError, memory::Charges};
use seismic_measure::{Gauge, Pending, Unformed, Work};
use seismic_operand::recipe::MatrixScaleSupport;
use seismic_topology::{BackendName, PhysicalIdentity};


/// An operand type the forms multiply in, whose peak the line holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    /// Fused f32 multiply-adds.
    F32,
    /// 16-bit matrix multiply-adds into f32: Metal's half simdgroup
    /// matrices, CUDA's bf16 MMA, Vulkan's f16 cooperative matrices.
    Matrix,
    /// f32 matrix multiply-adds into f32: Metal's float simdgroup matrices,
    /// the operand of its token-packing form, whose every multiply-add
    /// carries two products (so that form's floor is half its products
    /// over this peak).
    MatrixF32,
    /// int8 multiply-adds into i32: CUDA's s8 MMA, the CPU tier's
    /// quantized dots.
    Int8,
}

impl Operand {
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Matrix => "matrix",
            Self::MatrixF32 => "matrix_f32",
            Self::Int8 => "int8",
        }
    }
}

/// Values read in one 16-byte round by 32 lanes. Shorter subgroups
/// perform more rounds over the same logical row.
pub const ROW_GROUP_VALUES: u64 = 32 * 4;

/// One point's workload, independent of its number of parallel chains.
#[derive(Clone, Copy, Debug)]
pub enum Probe {
    Rows {
        rows: u64,
        columns: u64,
        sets: u64,
    },
    Peak {
        operand: Operand,
        lanes: u64,
        steps: u64,
    },
}

impl Probe {
    pub fn name(self) -> &'static str {
        match self {
            Self::Rows { .. } => "line_stream",
            Self::Peak {
                operand: Operand::F32,
                ..
            } => "line_f32",
            Self::Peak {
                operand: Operand::Matrix,
                ..
            } => "line_matrix",
            Self::Peak {
                operand: Operand::MatrixF32,
                ..
            } => "line_matrix_f32",
            Self::Peak {
                operand: Operand::Int8,
                ..
            } => "line_int8",
        }
    }

    pub fn unrolls(self, backend: BackendName) -> &'static [u64] {
        use BackendName::*;
        match self {
            Self::Rows { .. } if backend == Cpu => &[],
            Self::Rows { columns, .. } => {
                let all = &[1, 2, 4, 8, 16];
                &all[..all
                    .iter()
                    .take_while(|&&n| columns % (ROW_GROUP_VALUES * n) == 0)
                    .count()]
            }
            Self::Peak { operand, .. } => match (operand, backend) {
                (Operand::Matrix, Cpu)
                | (Operand::MatrixF32, Cpu | Cuda | Vulkan)
                | (Operand::Int8, Metal | Vulkan) => &[],
                (_, Cpu) => seismic_cpu::PEAK_CHAINS,
                (Operand::F32, Cuda) => &[1, 2, 4, 8, 16, 32, 64, 128],
                _ => &[1, 2, 4, 8, 16, 32],
            },
        }
    }
}

/// Rotation storage belongs to the open device and is reused across row sizes.
pub struct LineProbes {
    charges: Charges,
    sources: Vec<Arc<Allocation>>,
    bytes: u64,
}

impl LineProbes {
    pub fn new(charges: &Charges) -> Self {
        Self {
            charges: charges.clone(),
            sources: Vec::new(),
            bytes: 0,
        }
    }

    pub fn prepare(&mut self, probe: Probe, unroll: u64) -> Result<LineWork, Unformed<String>> {
        let device = self.charges.device();
        let backend = device.info().backend();
        if !probe.unrolls(backend).contains(&unroll) {
            return Err(Unformed::Never(format!(
                "{} has no {unroll}-way probe on {backend:?}",
                probe.name()
            )));
        }
        let chains = unroll as u32;
        let work = match (&device.kind, probe) {
            (
                OpenedKind::Cpu(opened),
                Probe::Peak {
                    operand,
                    lanes,
                    steps,
                },
            ) => {
                let operand = match operand {
                    Operand::F32 => seismic_cpu::PeakOperand::F32,
                    Operand::Int8 => seismic_cpu::PeakOperand::Int8,
                    Operand::Matrix | Operand::MatrixF32 => unreachable!("no CPU matrix unroll"),
                };
                Kernel::Cpu(
                    opened.executor().peak(operand, lanes, steps, chains)
                        .map_err(Unformed::Never)?,
                )
            }
            (_, probe) => {
                let allocate = |bytes| {
                    self.charges
                        .allocate(bytes, 256)
                        .map_err(|e| Unformed::Now(e.to_string()))
                };
                if let Probe::Peak {
                    operand: Operand::Matrix,
                    ..
                } = probe
                {
                    if matches!(&device.properties, DeviceProperties::Metal(props) if props.tensor_ops.holds())
                    {
                        return Err(Unformed::Never(
                            "the active tensor path is outside the simdgroup matrix probe".into(),
                        ));
                    }
                }
                let gpu = gpu_probe(
                    &device.kind,
                    &device.programs,
                    device.device_spec(),
                    probe,
                    chains,
                )?;
                let mut buffers = Vec::new();
                if let Probe::Rows {
                    rows,
                    columns,
                    sets,
                } = probe
                {
                    let bytes = rows * columns * 4;
                    if self.bytes != bytes {
                        self.sources.clear();
                        self.bytes = bytes;
                    }
                    while (self.sources.len() as u64) < sets {
                        let src = allocate(bytes)?;
                        let mut stage=host_scratch::<u8>(&device.memory,STAGING_BYTES.min(bytes as usize)).map_err(|e| Unformed::Now(e.to_string()))?;
                        init_stream_probe_buffer(&src, bytes, &mut stage)
                            .map_err(|e| Unformed::Now(e.to_string()))?;
                        self.sources.push(src);
                    }
                    for src in self.sources.iter().take(sets as usize) {
                        buffers.push(vec![src.clone(), allocate(gpu.sink_bytes)?]);
                    }
                } else {
                    buffers.push(vec![allocate(gpu.sink_bytes)?]);
                }
                Kernel::Gpu {
                    gpu,
                    buffers: Arc::new(buffers),
                }
            }
        };
        Ok(LineWork {
            charges: self.charges.clone(),
            work,
            probe,
            unroll,
        })
    }
}

struct GpuProbe {
    prepared: Arc<PreparedGpuProbe>,
    sink_bytes: u64,
    words: Vec<u64>,
    groups: u64,
    threads: u32,
}

enum Kernel {
    Cpu(seismic_cpu::CpuProbe),
    Gpu {
        gpu: GpuProbe,
        buffers: Arc<Vec<Vec<Arc<Allocation>>>>,
    },
}

/// A measured rotation. GPU seconds are observed by the backend's device clock.
pub struct LineWork {
    charges: Charges,
    work: Kernel,
    probe: Probe,
    unroll: u64,
}

/// Retain the rotation and prepared program until the observed backend submission
/// retires. The session can queue its next sample before waiting on the lead.
pub struct LineSample {
    read: GpuSample,
    _buffers: Option<Arc<Vec<Vec<Arc<Allocation>>>>>,
    _prepared: Option<Arc<PreparedGpuProbe>>,
}
impl Pending<CallError> for LineSample {
    fn seconds(&self) -> Result<f64, CallError> {
        (self.read)().map_err(CallError::Execution)
    }
    fn wait(&self) -> Result<(), CallError> {
        self.seconds().map(|_| ())
    }
}

impl Gauge<CallError> for LineWork {
    fn submit(&self, passes: usize) -> Result<Box<dyn Pending<CallError>>, CallError> {
        Ok(Box::new(Work::submit(self, passes)?))
    }
}

impl Work for LineWork {
    type Error = CallError;
    type Pending = LineSample;
    type Clock = PhysicalIdentity;

    fn submit(&self, passes: usize) -> Result<LineSample, CallError> {
        let device = self.charges.device();
        match (&self.work, &device.kind) {
            (Kernel::Cpu(cpu), OpenedKind::Cpu(opened)) => {
                let mut elapsed = 0.;
                for _ in 0..passes {
                    elapsed += cpu_seconds(opened.executor(), cpu).map_err(CallError::Execution)?;
                }
                Ok(LineSample {
                    read: Box::new(move || Ok(elapsed)),
                    _buffers: None,
                    _prepared: None,
                })
            }
            (Kernel::Gpu { gpu, buffers }, _) => {
                let views = buffers
                    .iter()
                    .map(|set| set.iter().map(AsRef::as_ref).collect::<Vec<&Allocation>>())
                    .collect::<Vec<_>>();
                let rotation = views.iter().map(Vec::as_slice).collect::<Vec<_>>();
                submit_gpu_batch(
                    &device.kind,
                    &gpu.prepared,
                    &rotation,
                    false,
                    &gpu.words,
                    [gpu.groups, 1, 1],
                    [u64::from(gpu.threads), 1, 1],
                    passes,
                )
                .map(|read| LineSample {
                    read,
                    _buffers: Some(buffers.clone()),
                    _prepared: Some(gpu.prepared.clone()),
                })
                .map_err(CallError::Execution)
            }
            _ => unreachable!("a CPU measurement owns its open CPU device"),
        }
    }
    fn calls_per_pass(&self) -> usize {
        match &self.work {
            Kernel::Cpu(_) => 1,
            Kernel::Gpu { buffers, .. } => buffers.len(),
        }
    }
    fn submit_cold(&self, passes: usize) -> Result<LineSample, CallError> {
        Work::submit(self, passes)
    }
    fn cold_calls_per_pass(&self) -> usize {
        self.calls_per_pass()
    }
    fn clock(&self) -> Option<PhysicalIdentity> {
        let device = self.charges.device();
        matches!(&self.work, Kernel::Gpu { .. }).then(|| {
            device
                .topology
                .physical_device(device.info().physical())
                .expect("opened device belongs to its topology")
                .identity()
                .clone()
        })
    }
    fn gauge(&self) -> Result<Box<dyn Gauge<CallError>>, CallError> {
        Ok(Box::new(
            LineProbes::new(&self.charges)
                .prepare(self.probe, self.unroll)
                .map_err(|e| match e {
                    Unformed::Never(e) | Unformed::Now(e) => {
                        CallError::Execution(ExecutionError::SubmissionFailed(e))
                    }
                })?,
        ))
    }
}

struct EmittedGpuProbe {
    source: CompiledProbeSource,
    sink_bytes: u64,
    words: Vec<u64>,
    groups: u64,
    threads: u32,
}

fn gpu_probe(
    kind: &OpenedKind,
    programs: &DevicePrograms,
    device: &DeviceSpec,
    probe: Probe,
    chains: u32,
) -> Result<GpuProbe, Unformed<String>> {
    let emitted = emit_gpu_probe(device, probe, chains).map_err(Unformed::Never)?;
    let prepared = Arc::new(
        PreparedGpuProbe::prepare_one(kind, programs, &emitted.source)
            .map_err(|e| Unformed::Now(e.to_string()))?,
    );
    Ok(GpuProbe {
        prepared,
        sink_bytes: emitted.sink_bytes,
        words: emitted.words,
        groups: emitted.groups,
        threads: emitted.threads,
    })
}

fn emit_gpu_probe(
    device: &DeviceSpec,
    probe: Probe,
    chains: u32,
) -> Result<EmittedGpuProbe, String> {
    let subgroup = device.capabilities().subgroup.preferred_fixed_width()
        .ok_or("line requires a fixed subgroup width")?;
    let limit = device
        .limits()
        .max_threads_per_cta
        .min(device.limits().max_local_size[0])
        .min(256);
    let lanes = match probe {
        Probe::Rows { rows, .. } => rows
            .checked_mul(u64::from(subgroup.min(32)))
            .ok_or("stream grid overflows")?,
        Probe::Peak { lanes, .. } => lanes,
    };
    let mut threads = 256;
    while threads > 1 && (threads > limit || lanes % u64::from(threads) != 0) {
        threads /= 2;
    }
    if !subgroup.is_power_of_two()
        || threads < subgroup
        || lanes / u64::from(threads) > u64::from(device.limits().max_grid_dim[0])
    {
        return Err("line requires complete hardware subgroups".into());
    }
    let ptx = matches!(device.dialect_floor(), seismic_operand::DialectVersionFloor::CudaPtx { .. });
    let emit = |abi, kernel: &GpuKernel| {
        emit_probe_for_backend(
            device,
            probe.name(),
            abi,
            threads,
            |b| kernel.emit(b, threads, subgroup, chains, ptx),
            |b| kernel.emit(b, threads, subgroup, chains, ptx),
            |b| kernel.emit(b, threads, subgroup, chains, ptx),
        )
    };
    let (source, sink_bytes, words) = match probe {
        Probe::Rows {
            rows,
            columns,
            sets,
        } => {
            if sets == 0
                || rows == 0
                || columns == 0
                || rows > u64::from(u32::MAX) / 4 / columns
                || columns % (ROW_GROUP_VALUES * u64::from(chains)) != 0
            {
                return Err("stream requires addressable rows and complete vector rounds".into());
            }
            (
                emit(DirectLaunchAbi::new(2, 0), &GpuKernel::Rows(columns as u32))?,
                rows * 4,
                vec![],
            )
        }
        Probe::Peak {
            operand,
            lanes,
            steps,
        } => {
            if lanes == 0
                || lanes > u64::from(u32::MAX) / 4
                || steps == 0
                || steps > u64::from(u32::MAX)
            {
                return Err("peak shape exceeds the probe ABI".into());
            }
            if operand == Operand::F32 {
                if steps % u64::from(chains) != 0 {
                    return Err("incomplete FMA round".into());
                }
                let words = vec![
                    steps / u64::from(chains),
                    u64::from(PROBE_FMA_SEED_A.to_bits()),
                    u64::from(PROBE_FMA_SEED_C.to_bits()),
                    u64::from(PROBE_FMA_SEED_X0.to_bits()),
                ];
                (
                    emit(DirectLaunchAbi::new(1, 4), &GpuKernel::Fma)?,
                    lanes * 4,
                    words,
                )
            } else {
                let spec = matrix_atom(device, operand, subgroup)
                    .ok_or_else(|| format!("no qualified {operand:?} atom"))?;
                let (rows, cols) = matrix::output_shape(spec, ptx);
                let tile = u64::from(rows) * u64::from(cols);
                let round = tile * u64::from(spec.k) * u64::from(chains);
                let work = steps * u64::from(subgroup);
                if round == 0 || work % round != 0 {
                    return Err("incomplete MMA round".into());
                }
                let sink = (lanes / u64::from(subgroup)) * tile * u64::from(chains)
                    * u64::from(MatrixAtomSpec::elem_min_bytes(spec.acc));
                let words = matrix::words(spec, chains, work / round);
                (
                    emit(DirectLaunchAbi::new(1, words.len()), &GpuKernel::Mma(spec))?,
                    sink,
                    words,
                )
            }
        }
    };

    Ok(EmittedGpuProbe {
        source,
        sink_bytes,
        words,
        groups: lanes / u64::from(threads),
        threads,
    })
}

fn matrix_atom(device: &DeviceSpec, operand: Operand, subgroup: u32) -> Option<&MatrixAtomSpec> {
    let (input, accumulator) = match operand {
        Operand::Matrix => (
            if matches!(device.dialect_floor(), DialectVersionFloor::CudaPtx { .. }) {
                MatrixElem::BF16
            } else {
                MatrixElem::F16
            },
            MatrixElem::F32,
        ),
        Operand::MatrixF32 => (MatrixElem::F32, MatrixElem::F32),
        Operand::Int8 => (MatrixElem::S8, MatrixElem::S32),
        Operand::F32 => unreachable!("vector probe"),
    };
    device
        .capabilities()
        .matrix_atoms
        .iter()
        .filter(|atom| {
            atom.scope == seismic_operand::recipe::MatrixAtomScope::Subgroup
                && atom
                    .required_subgroup_size
                    .is_none_or(|width| width == subgroup)
                && !atom.saturating_accumulation
                && atom.scale_support == MatrixScaleSupport::None
                && (atom.a, atom.b, atom.acc) == (input, input, accumulator)
        })
        .max_by_key(|atom| atom.m * atom.n * atom.k)
}

enum GpuKernel<'a> {
    Rows(u32),
    Fma,
    Mma(&'a MatrixAtomSpec),
}

impl GpuKernel<'_> {
    fn emit<B: SimtBuilder>(
        &self,
        b: &B,
        threads: u32,
        subgroup: u32,
        chains: u32,
        ptx: bool,
    ) -> Result<(), String> {
        match self {
            Self::Rows(columns) => emit_rows(b, threads, subgroup, *columns, chains),
            Self::Fma => emit_vec_fma(b, threads, subgroup, chains),
            Self::Mma(spec) => emit_tc_mma(b, spec, threads, subgroup, chains, 1, ptx),
        }
    }
}

/// Each logical group of up to 32 lanes reads one row. Keep the vector loads independent
/// and store one observable reduction per row, including on 64-lane hardware.
fn emit_rows<B: SimtBuilder>(
    b: &B,
    threads: u32,
    subgroup: u32,
    columns: u32,
    chains: u32,
) -> Result<(), String> {
    b.set_kernel_meta(probe_meta(threads, subgroup));
    let src = b.load_buf_base(0);
    let dst = b.load_buf_base(1);
    let width = subgroup.min(32);
    let lane = b.and_u32(b.subgroup_lane_id(), b.const_u32(width - 1));
    let group = b.add_u32(
        b.mul_u32(b.ctaid_x(), b.const_u32(threads / subgroup)),
        b.subgroup_id(),
    );
    let row = b.add_u32(
        b.mul_u32(group, b.const_u32(subgroup / width)),
        b.shr_u32(b.subgroup_lane_id(), b.const_u32(width.trailing_zeros())),
    );
    let first = b.add_u32(b.mul_u32(row, b.const_u32(columns / 4)), lane);
    let partial = (0..chains)
        .map(|_| b.alloc_u32(b.const_u32(0)))
        .collect::<Vec<_>>();
    b.for_loop_u32(
        first,
        b.add_u32(first, b.const_u32(columns / 4)),
        b.const_u32(chains * width),
        None,
        |b, base| {
            let mut vectors = Vec::with_capacity(chains as usize);
            for i in 0..chains {
                let offset = b.shl_u32(b.add_u32(base, b.const_u32(i * width)), b.const_u32(4));
                let window = seismic_codegen::Window16B::from_proven_alignment(src, offset, 16, 16)
                    .map_err(|e| format!("stream row alignment: {e}"))?;
                vectors.push(b.ld_global_v4_u32(window, true));
            }
            for (&acc, v) in partial.iter().zip(vectors) {
                let sum = b.add_u32(b.add_u32(v[0], v[1]), b.add_u32(v[2], v[3]));
                b.assign_u32(acc, b.add_u32(acc, sum));
            }
            Ok(())
        },
    )?;
    let mut sum = partial
        .into_iter()
        .reduce(|a, c| b.add_u32(a, c))
        .expect("nonzero unroll");
    for delta in [16, 8, 4, 2, 1].into_iter().filter(|&delta| delta < width) {
        let value = b.shfl_bfly_f32(b.bitcast_u32_to_f32(sum), delta);
        sum = b.add_u32(sum, b.bitcast_f32_to_u32(value));
    }
    b.if_else(
        b.cmp_u32(SimtCmp::Eq, lane, b.const_u32(0)),
        |b| {
            b.st_global_u32(dst, b.shl_u32(row, b.const_u32(2)), sum);
            Ok(())
        },
        |_| Ok(()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_unrolls_only_cover_whole_rows() {
        let short = Probe::Rows {
            rows: 256,
            columns: 512,
            sets: 2,
        };
        let long = Probe::Rows {
            rows: 256,
            columns: 2048,
            sets: 2,
        };
        assert_eq!(short.unrolls(BackendName::Vulkan), &[1, 2, 4]);
        assert_eq!(long.unrolls(BackendName::Metal), &[1, 2, 4, 8, 16]);
        assert!(short.unrolls(BackendName::Cpu).is_empty());
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let row = emit_gpu_probe(&device, short, 4).unwrap();
        assert_eq!(row.groups * u64::from(row.threads), 256 * 32);
        assert_eq!(row.sink_bytes, 256 * 4);
        assert!(emit_gpu_probe(&device, short, 8).is_err());
    }

    #[test]
    fn fma_unroll_preserves_the_credited_operation_count() {
        let device = crate::compile_bridge::cuda_device_spec_from_props(None, Some((8, 6)));
        let peak = Probe::Peak {
            operand: Operand::F32,
            lanes: 1024,
            steps: 4096,
        };
        for chains in [1, 8] {
            let probe = emit_gpu_probe(&device, peak, chains).unwrap();
            assert_eq!(
                probe.groups * u64::from(probe.threads) * probe.words[0] * u64::from(chains),
                1024 * 4096
            );
        }
    }
}
