//! Shared inputs and numerical references for projection tests. The reference
//! reads each stored weight and its declared operand recipe independently.
//! It makes no assumptions about the scheduler's choice of tiles or launches.
#![allow(dead_code, unused_imports)]
#[path = "../common/bound.rs"]
pub mod bound;
#[path = "../gguf_formats/mod.rs"]
pub mod gguf_formats;
#[path = "../operands/mod.rs"]
mod operands;
#[path = "../common/tensors.rs"]
pub mod tensors;

pub use bound::{assert_within, Float, Form, Library, Products};
pub(crate) use gguf_formats::gguf_format_tests;
pub use gguf_formats::{Format, Rng};
pub use seismic::kernel::{CertifiedTensor, F32Bits, RowRegime};
pub use seismic::{BackendName, Device, Element, Layout, PrecisionContract, Tensor};
pub use seismic_lang::{registry::bf16_round, types::DType};
pub use tensors::*;

pub const EPSILON: f32 = 1e-6;

pub fn cuda() -> Option<Device> {
    seismic_native_tests::devices(&[BackendName::Cuda])
        .into_iter()
        .next()
}

pub fn regime(m: usize) -> RowRegime {
    [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill]
        .into_iter()
        .find(|r| r.served_row_range().unwrap().contains(&(m as u64)))
        .unwrap_or_default()
}

/// Detect prequantization as a separate producer or inline in a scheduled
/// contraction. A packed B matrix alone says nothing about operand A.
pub fn quantizes_activation(program: &seismic::kernel::PreparedCompiledKernel) -> bool {
    use seismic_operand::recipe::OperandView;
    use seismic_schedule::{ScheduledNodeKind, StepNode};
    program.artifact().step_graph().nodes().iter().any(|step| {
        let StepNode::Kernel(kernel) = step else {
            return false;
        };
        !kernel.prequant_acts().is_empty()
            || kernel.graph().nodes.iter().any(|node| match &node.kind {
                ScheduledNodeKind::PreQuantizeActI8 { .. } => true,
                ScheduledNodeKind::Contract { recipes, .. } => recipes
                    .iter()
                    .any(|(_, recipe)| recipe.view() == OperandView::QuantizeActivationI8),
                _ => false,
            })
    })
}

/// Check the actual emitted modules for an exact program, including both
/// device math flags and the uncontracted arithmetic on PTX.
pub fn check_exact(program: &seismic::kernel::PreparedCompiledKernel) {
    assert!(
        program.precision().is_exact(),
        "expected exact bounds for every observable: {:?}",
        program.precision(),
    );
    assert!(!program.artifact().is_authored());
    assert!(!quantizes_activation(program), "exact activation quantization");
    for step in program.artifact().step_graph().nodes() {
        let seismic_schedule::StepNode::Kernel(kernel) = step else {
            continue;
        };
        for node in &kernel.graph().nodes {
            if let seismic_schedule::ScheduledNodeKind::Contract { recipes, .. } = &node.kind {
                for (_, recipe) in recipes {
                    assert!(recipe.exact_legal(), "illegal exact recipe {recipe:?}");
                }
            }
        }
    }
    assert!(!program.lowered_kernels().is_empty());
    for launch in program.lowered_kernels() {
        match program.target() {
            BackendName::Cuda => {
                assert!(launch.disable_fmad);
                let ptx = launch.payload.as_text().unwrap();
                assert!(ptx.contains(".entry"));
                for op in ["rsqrt.approx.", "ex2.approx.", "lg2.approx."] {
                    assert!(!ptx.contains(op), "exact {} emitted {op}", program.entry_name());
                }
            }
            BackendName::Metal => {
                assert!(launch.require_safe_math);
                assert!(!launch.payload.as_text().unwrap().contains("fast::"));
            }
            BackendName::Vulkan => assert_eq!(
                launch.payload.as_spirv_words().unwrap().first(),
                Some(&0x07230203)
            ),
            BackendName::Cpu => assert!(
                launch.cpu_c_source.is_some()
                    || launch.payload.as_text().is_some_and(|text| !text.is_empty())
            ),
        }
    }
}
pub fn poison(device: &Device, dtype: DType, shape: &[u64]) -> Tensor {
    tensor(
        device,
        dtype,
        shape,
        &vec![f32::NAN; shape.iter().product::<u64>() as usize],
    )
}
pub fn bf16_tensor(device: &Device, shape: &[u64], values: &[f32]) -> Tensor {
    tensor(device, DType::BF16, shape, values)
}
pub fn read_bf16(t: &Tensor) -> Vec<f32> {
    read_floats(DType::BF16, t)
}

pub struct Weight {
    pub tensor: Tensor,
    pub values: Vec<f64>,
}

impl Weight {
    pub fn packed(device: &Device, format: Format, layout: Layout, shape: &[u64], external: &[u8]) -> Self {
        let element = format.element(layout);
        let bytes = element.repack_host(format.source(), shape, external).unwrap();
        let values = element.decode_host(shape, &bytes).unwrap();
        let tensor = Tensor::from_host(&seismic::Charges::tally(device), element, shape, &bytes).unwrap();
        Self { tensor, values }
    }

    pub fn new(device: &Device, format: Option<Format>, shape: &[u64], seed: u64) -> Self {
        match format {
            Some(fmt) => {
                let external = fmt.external(&mut Rng::new(seed), shape, 0.05);
                Self::packed(device, fmt, device.backend().resident_layout(), shape, &external)
            }
            None => {
                let values = stored(
                    DType::BF16,
                    &pattern(shape.iter().product::<u64>() as usize, seed as u32, 0.05),
                );
                let tensor = bf16_tensor(device, shape, &values);
                Self {
                    tensor,
                    values: values.into_iter().map(f64::from).collect(),
                }
            }
        }
    }

    /// [rows, groups, k] through [groups, n, k]. The f64 dot product is
    /// independent of the backend. Propagate input rounding through each
    /// weight's own row recipe and through individual output products.
    pub fn project(&self, x: &[f32], slack: &[f64], groups: usize, k: usize, scale: Option<f32>) -> Vec<Sum> {
        let n = self.values.len() / (groups * k);
        assert_eq!(self.values.len(), groups * n * k);
        assert_eq!(x.len() % (groups * k), 0);
        let (x, slack) =
            operands::recipe_rows_with_slack(x, slack, k, self.tensor.element().operand_recipe());
        let mut out = Vec::with_capacity(x.len() / k * n);
        for (i, (row, dx)) in x.chunks_exact(k).zip(slack.chunks_exact(k)).enumerate() {
            let start = (i % groups) * n * k;
            for col in self.values[start..start + n * k].chunks_exact(k) {
                let value = row.iter().zip(col).map(|(&a, &w)| f64::from(a) * w).sum::<f64>();
                let input = dx.iter().zip(col).map(|(d, w)| d * w.abs()).sum::<f64>();
                let error = Form::F32.exact(&Products::of(row, col)) + input * (1. + bound::gamma(k));
                let sum = if let Some(s) = scale {
                    let v = value * f64::from(s);
                    Sum {
                        value: v,
                        error: Float::F32.rounded_from_exact(error * f64::from(s).abs(), v),
                    }
                } else {
                    Sum { value, error }
                };
                out.push(sum);
            }
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Sum {
    pub value: f64,
    pub error: f64,
}
impl Sum {
    pub fn published(self, output: DType) -> Self {
        let float = match output {
            DType::BF16 => Float::Bf16,
            DType::F16 => Float::F16,
            DType::F32 => return self,
            _ => panic!("non-float output"),
        };
        Self {
            error: float.rounded_from_exact(self.error, self.value),
            ..self
        }
    }
    pub fn residual(self, r: f32) -> Self {
        let value = self.value + f64::from(r);
        Self {
            value,
            error: Float::F32.rounded_from_exact(self.error, value),
        }
    }
}
pub fn check(label: &str, actual: &[f32], expected: &[Sum]) {
    let (values, errors): (Vec<_>, Vec<_>) = expected.iter().map(|v| (v.value, v.error)).unzip();
    assert_within(label, actual, &values, &errors);
}

/// The host uses f64 RMS and includes the device's entire f32 summation
/// window when determining which inputs may flip one BF16 rounding step.
pub fn normalized(device: &Device, hidden: &[f32], norm: &[f32], indices: &[u32]) -> (Vec<f32>, Vec<f64>) {
    normalized_at(device, hidden, norm, indices, EPSILON)
}

pub fn normalized_at(
    device: &Device,
    hidden: &[f32],
    norm: &[f32],
    indices: &[u32],
    epsilon: f32,
) -> (Vec<f32>, Vec<f64>) {
    let k = norm.len();
    let window = Library::of(device.backend()).rms(k).max(Float::F32.unit());
    indices
        .iter()
        .flat_map(|&id| {
            let row = &hidden[id as usize * k..][..k];
            let inv = (row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / k as f64
                + f64::from(epsilon))
            .sqrt()
            .recip();
            row.iter().zip(norm).map(move |(&v, &g)| {
                let x = f64::from(v) * inv * f64::from(g);
                (bf16_round(x as f32), Float::Bf16.flip(x, window))
            })
        })
        .unzip()
}

pub mod blocks;
pub mod dense;
pub mod readout;
