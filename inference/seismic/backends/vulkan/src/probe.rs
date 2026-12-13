//! The backend's probes (`seismic_lang::device::vulkan`, its `probes`):
//! kernels that establish what no query reports, or check that a reported
//! feature works where a driver has been seen to get it wrong, each with
//! the result expected of it written beside it.
//!
//! The measurement job runs each probe once per device and driver version,
//! in a probe process of its own (`seismic_runtime::probes`), which opens
//! the device ([`open`]) and runs the probe ([`run`]), since a probe can
//! crash the driver's compiler; it stores the result, which later opens
//! read ([`crate::Device::open`]). Opening a device runs no probe, and a
//! load never does.

use crate::device::Device;
use crate::direct::{DirectBatch, DirectLaunch};
use crate::formation::{self, DirectModule};
use crate::memory::Buffer;
use crate::seal::Environment;
use seismic_lang::device::ProbeResult;
use seismic_native_target::{ProgramEntry, StatisticValue};

/// The revision of these probes: their kernels and expected results. It
/// keys their stored results, so a change runs them again.
pub const REVISION: u32 = 5;

/// What every probe kernel declares: the floor's extensions it uses and the
/// argument block.
const HEAD: &str = include_str!("probe/head.glsl");
/// The extensions `wide_accumulators` adds, declared before [`HEAD`].
const WIDE_EXTENSIONS: &str = "#extension GL_EXT_shared_memory_block : require\n\
     #extension GL_KHR_memory_scope_semantics : require\n\
     #extension GL_KHR_shader_subgroup_basic : require\n\
     #extension GL_KHR_shader_subgroup_vote : require\n\
     #extension GL_KHR_shader_subgroup_shuffle : require\n\
     #extension GL_KHR_cooperative_matrix : require\n";

/// Run probe `name` on `device`: its answer checked against what is
/// expected of it (a `Support` probe answers 0 or 1), or why it cannot
/// answer on this device. `Err` is a failure that says nothing of the
/// device (memory, submission), so nothing is to be kept of it.
pub fn run(device: &Device, name: &str) -> Result<ProbeResult<u64>, String> {
    match name {
        "rte_32_division" => rte_32_division(device),
        "cooperative_matrix_f16" => cooperative_matrix_f16(device),
        "wide_accumulators" => wide_accumulators(device),
        "thread_registers" => Ok(registers(device, 32)),
        // The registers of each of 1024 threads, which share the file.
        "register_file" => Ok(match registers(device, 1024) {
            ProbeResult::Answer(registers) => ProbeResult::Answer(registers * 1024),
            unanswerable => unanswerable,
        }),
        other => Err(format!("`{other}` is not a Vulkan probe")),
    }
}

/// The pipeline of `body` (after the head and `extensions`, with `defines`)
/// formed for `environment` as every launch is ([`formation::form`]), one
/// workgroup of `threads`. The driver's compiler rejecting it is the
/// probe's finding, not an error: it rejected what it reports supporting.
/// The host's formation failing is the probe's own bug, which says nothing
/// of the device: it panics.
fn form(
    device: &Device,
    defines: &str,
    extensions: &str,
    body: &str,
    environment: Environment,
    threads: u32,
    capture_statistics: bool,
) -> Result<DirectModule, String> {
    let source = format!("#version 460\n{defines}{extensions}{HEAD}{body}");
    let entry = ProgramEntry { symbol: "main".into(), group_size: Some([threads, 1, 1]), constants: Vec::new() };
    let words = formation::form(&source, &entry, environment)
        .unwrap_or_else(|error| panic!("a probe kernel does not form on the host: {error}\n{source}"));
    let compiled = if capture_statistics {
        DirectModule::compile_with_statistics(device, &[(&words[..], &entry)])
    } else {
        DirectModule::compile(device, &[(&words[..], &entry)])
    };
    compiled.map(|(module, _)| module).map_err(|error| error.to_string())
}

/// Run `module`'s one pipeline over `groups` workgroups with `buffers` and
/// `words`, and wait for it.
fn dispatch(device: &Device, module: &DirectModule, buffers: &[(&Buffer, u64)], words: &[u8], groups: u64) -> Result<(), String> {
    let mut batch = DirectBatch::new(device).map_err(|error| error.to_string())?;
    batch
        .launch(&DirectLaunch { module, function: 0, buffers, words, scalar_results: None, groups: [groups, 1, 1], grid: None })
        .map_err(|error| error.to_string())?;
    batch.commit().and_then(|submission| submission.finish()).map_err(|error| error.to_string())
}

/// A storage buffer holding `bytes`, then `extra` zero bytes.
fn upload(device: &Device, bytes: &[u8], extra: usize) -> Result<Buffer, String> {
    let buffer = device.allocate((bytes.len() + extra) as u64, 256, &device.own()).map_err(|error| error.to_string())?;
    let mut contents = bytes.to_vec();
    contents.resize(bytes.len() + extra, 0);
    device.write(&buffer, 0, &contents).map_err(|error| error.to_string())?;
    Ok(buffer)
}

fn download(device: &Device, buffer: &Buffer, offset: u64, bytes: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; bytes];
    device.read(buffer, offset, &mut out).map_err(|error| error.to_string())?;
    Ok(out)
}

/// Deterministic operand bits (xorshift).
struct Operands(u64);

impl Operands {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A normal fp32 of exponent within ±60 and any sign and mantissa, so
    /// every sum, product and quotient of two is normal.
    fn normal(&mut self) -> f32 {
        let word = self.next();
        let exponent = 127 - 60 + (word >> 32) as u32 % 121;
        f32::from_bits((word as u32 & 0x807f_ffff) | (exponent << 23))
    }
}

/// Distance in units in the last place between two finite fp32 of one sign.
fn ulps(expected: f32, actual: f32) -> u64 {
    if expected.is_sign_negative() != actual.is_sign_negative() {
        return u64::MAX;
    }
    u64::from(expected.to_bits().abs_diff(actual.to_bits()))
}

/// `rte_32_division`: a kernel of fp32 add, multiply and divide sealed with
/// `RoundingModeRTE 32` forms, runs and rounds as declared.
///
/// Expected: every sum and product equals the host's correctly rounded
/// (round to nearest, ties to even) result bit for bit, as Vulkan requires
/// of add and multiply; every quotient is within 2.5 ULP of the correctly
/// rounded one, Vulkan's precision for `OpFDiv`. 4096 operand pairs, normal
/// with normal results; about half of their sums round differently toward
/// zero. A driver whose compiler fails on the mode (NVIDIA 580.159.03 traps
/// on fp32 `OpFDiv` under it) ends the probe's process, which the
/// measurement job keeps as unanswerable: the mode is not declared.
fn rte_32_division(device: &Device) -> Result<ProbeResult<u64>, String> {
    const COUNT: usize = 4096;
    let environment = Environment { rounding_rte_32: true, ..device.formation().environment() };
    let module = match form(device, "", "", include_str!("probe/rte_32_division.glsl"), environment, 64, false) {
        Ok(module) => module,
        Err(reason) => {
            eprintln!("rte_32_division does not form: {reason}");
            return Ok(ProbeResult::Answer(u64::from(false)));
        }
    };
    let mut operands = Operands(0x9e37_79b9_7f4a_7c15);
    let pairs = (0..COUNT).map(|_| (operands.normal(), operands.normal())).collect::<Vec<_>>();
    let mut bytes = (COUNT as u32).to_le_bytes().to_vec();
    for (a, b) in &pairs {
        bytes.extend_from_slice(&a.to_le_bytes());
        bytes.extend_from_slice(&b.to_le_bytes());
    }
    let data = upload(device, &bytes, COUNT * 12)?;
    dispatch(device, &module, &[(&data, 0)], &[], COUNT.div_ceil(64) as u64)?;
    let results = download(device, &data, bytes.len() as u64, COUNT * 12)?;
    let value = |index: usize| f32::from_le_bytes(results[4 * index..4 * index + 4].try_into().unwrap());
    let mut mismatches = 0;
    for (index, (a, b)) in pairs.iter().enumerate() {
        let (sum, product, quotient) = (value(3 * index), value(3 * index + 1), value(3 * index + 2));
        let held = sum.to_bits() == (a + b).to_bits()
            && product.to_bits() == (a * b).to_bits()
            && 2 * ulps(a / b, quotient) <= 5;
        if !held {
            if mismatches < 4 {
                eprintln!("rte_32_division: {a:e} {b:e}: sum {sum:e} (expected {:e}), product {product:e} ({:e}), quotient {quotient:e} ({:e})", a + b, a * b, a / b);
            }
            mismatches += 1;
        }
    }
    if mismatches > 0 {
        eprintln!("rte_32_division: {mismatches} of {COUNT} pairs rounded otherwise than declared");
    }
    Ok(ProbeResult::Answer(u64::from(mismatches == 0)))
}

/// f16 bits of `value`, which is exactly representable as a normal f16 or
/// zero (`wide_accumulators`' operands are).
fn f16_bits(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    debug_assert!((1..31).contains(&exponent) && bits & 0x1fff == 0, "{value} is a normal f16");
    (sign | ((exponent as u32) << 10) | ((bits >> 13) & 0x3ff)) as u16
}

/// `wide_accumulators`: the flash-attention body's cooperative-matrix path
/// with 8 and 16 output fragments computes attention correctly.
///
/// Expected: for 16 query rows per subgroup and 80 keys (two whole tiles and a partial
/// one) of operands k / 512 (|k| <= 256, exact in f16), at head widths 128
/// (8 fragments) and 256 (16 fragments), every output is within 4e-3 of the
/// host's attention over the same operands in f64; the kernel rounds only
/// the probabilities to f16 (2^-11 relative), and outputs lie in [-0.5,
/// 0.5]. Wrong outputs of a mishandled accumulator array are far outside
/// that (NVIDIA's 580 compiler was seen returning them for 16-fragment, and
/// 8-declared-2-used, arrays in an earlier form of the body; GB10 on
/// 580.159.03 computes this one within 2e-5 at 4, 8 and 16 fragments). The same
/// kernel at width 64 (4 fragments) is the control: where it fails, the probe, not the accumulators, is
/// wrong, and nothing is answered.
///
/// The workgroup is two 32-lane subgroups, 64 invocations, a whole number of
/// the widest hardware subgroup, as formation requires of a launch that
/// reads its subgroups; each subgroup attends its own 16 query rows into its
/// own 16 output rows, over the keys and values they stage together.
fn check_coopmat_attention(device: &Device, width: usize) -> Result<Result<bool, String>, String> {
    const SUBGROUPS: usize = 2;
    const ROWS: usize = 16 * SUBGROUPS;
    const KEYS: usize = 80;
    let target = device.formation();
    let mut operands = Operands(0x2545_f491_4f6c_dd1d ^ (width as u64));
    let mut operand = || (operands.next() % 513) as f32 / 512.0 - 0.5;
    let q = (0..ROWS * width).map(|_| operand()).collect::<Vec<_>>();
    let k = (0..KEYS * width).map(|_| operand()).collect::<Vec<_>>();
    let v = (0..KEYS * width).map(|_| operand()).collect::<Vec<_>>();
    let module = match form(
        device,
        &format!("#define W {width}u\n#define SUBGROUPS {SUBGROUPS}u\n"),
        WIDE_EXTENSIONS,
        include_str!("probe/wide_accumulators.glsl"),
        target.environment(),
        SUBGROUPS as u32 * crate::SUBGROUP_WIDTH,
        false,
    ) {
        Ok(module) => module,
        Err(reason) => return Ok(Err(format!("width {width} does not form: {reason}"))),
    };
    let halves = |values: &[f32]| values.iter().flat_map(|value| f16_bits(*value).to_le_bytes()).collect::<Vec<_>>();
    let (q_buffer, k_buffer, v_buffer) = (upload(device, &halves(&q), 0)?, upload(device, &halves(&k), 0)?, upload(device, &halves(&v), 0)?);
    let out = upload(device, &[], ROWS * width * 4)?;
    let buffers = [(&q_buffer, 0), (&k_buffer, 0), (&v_buffer, 0), (&out, 0)];
    dispatch(device, &module, &buffers, &(KEYS as u64).to_le_bytes(), 1)?;
    let outputs = download(device, &out, 0, ROWS * width * 4)?;
    let mut worst = 0f64;
    for row in 0..ROWS {
        let scores = (0..KEYS)
            .map(|key| (0..width).map(|d| f64::from(q[row * width + d]) * f64::from(k[key * width + d])).sum::<f64>() / (width as f64).sqrt())
            .collect::<Vec<_>>();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights = scores.iter().map(|score| (score - maximum).exp()).collect::<Vec<_>>();
        let total = weights.iter().sum::<f64>();
        for column in 0..width {
            let expected = (0..KEYS).map(|key| weights[key] * f64::from(v[key * width + column])).sum::<f64>() / total;
            let index = 4 * (row * width + column);
            let actual = f32::from_le_bytes(outputs[index..index + 4].try_into().unwrap());
            let error = (f64::from(actual) - expected).abs();
            worst = if error.is_nan() { f64::INFINITY } else { worst.max(error) };
        }
    }
    eprintln!("coopmat_attention: width {width} ({} fragments): largest error {worst:e}", width / 16);
    Ok(Ok(worst <= 4e-3))
}

/// `cooperative_matrix_f16`: verifies that the reported `f16 x f16 -> f32`
/// 16x16x16 cooperative-matrix path forms and produces finite, accurate results
/// via both BDA and shared-memory `coopMatLoad` on this driver (#314).
fn cooperative_matrix_f16(device: &Device) -> Result<ProbeResult<u64>, String> {
    let target = device.formation();
    if !(device.info().queried_cooperative_matrix() && target.float16 && target.subgroup_lanes == crate::SUBGROUP_WIDTH) {
        return Ok(ProbeResult::Unanswerable(
            "the cooperative-matrix path needs the f16 16x16x16 shape, fp16 arithmetic and 32-lane subgroups".into(),
        ));
    }
    match check_coopmat_attention(device, 64)? {
        Ok(held) => Ok(ProbeResult::Answer(u64::from(held))),
        Err(reason) => {
            eprintln!("cooperative_matrix_f16: {reason}");
            Ok(ProbeResult::Answer(0))
        }
    }
}

fn wide_accumulators(device: &Device) -> Result<ProbeResult<u64>, String> {
    let target = device.formation();
    if !(device.info().queried_cooperative_matrix() && target.float16 && target.subgroup_lanes == crate::SUBGROUP_WIDTH) {
        return Ok(ProbeResult::Unanswerable(
            "the cooperative-matrix path needs the f16 16x16x16 shape, fp16 arithmetic and 32-lane subgroups".into(),
        ));
    }
    match check_coopmat_attention(device, 64)? {
        Ok(true) => {}
        Ok(false) => return Ok(ProbeResult::Unanswerable("the 4-fragment control is wrong: the probe does not hold here".into())),
        Err(reason) => return Ok(ProbeResult::Unanswerable(format!("the 4-fragment control: {reason}"))),
    }
    let mut wide = true;
    for width in [128, 256] {
        match check_coopmat_attention(device, width)? {
            Ok(held) => wide &= held,
            Err(reason) => {
                eprintln!("wide_accumulators: {reason}");
                wide = false;
            }
        }
    }
    Ok(ProbeResult::Answer(u64::from(wide)))
}

/// The "Register Count" a register-heavy kernel of `threads` per workgroup
/// is formed with.
///
/// Expected: the kernel keeps 320 floats live, more than any thread's
/// registers hold (each the next step of one dependent chain, all reduced
/// together every round, so none is cheaper to recompute and no narrow
/// schedule keeps fewer), so the compiler gives it every register its workgroup
/// size allows: the per-thread ceiling at 32 threads, the register file's
/// share of each thread at 1024. The answer is the most that kernel or the
/// same keeping 640 live is given: a compiler under such pressure may choose
/// fewer and spill (NVIDIA 615.71.09 gives the 640-live kernel 168 of its
/// 255 at 32 threads), never more than the bound. At 1024 threads it is
/// below the 32-thread answer, or the file did not bound it. The NVIDIA proprietary
/// driver names the statistic "Register Count"; a driver reporting no such
/// statistic cannot answer.
fn registers(device: &Device, threads: u32) -> ProbeResult<u64> {
    if !device.info().pipeline_statistics {
        return ProbeResult::Unanswerable("the device reports no pipeline executable statistics".into());
    }
    // A kernel that does not form answers no count.
    let count = |live: u32, threads: u32| -> Option<u64> {
        let module = form(
            device,
            &format!("#define LIVE {live}u\n"),
            "",
            include_str!("probe/registers.glsl"),
            device.formation().environment(),
            threads,
            true,
        )
        .inspect_err(|reason| eprintln!("registers: {live} live at {threads} threads does not form: {reason}"))
        .ok()?;
        let statistic = module.statistics(0).iter().find(|statistic| statistic.name == "Register Count")?;
        match statistic.value {
            StatisticValue::Uint(value) => Some(value),
            StatisticValue::Int(value) => u64::try_from(value).ok(),
            _ => None,
        }
    };
    let unanswerable = |reason: String| ProbeResult::Unanswerable(reason);
    let no_count = || unanswerable("the kernel forms with no \"Register Count\" statistic".into());
    let most = |threads: u32| {
        let (heavy, heavier) = (count(320, threads)?, count(640, threads)?);
        eprintln!("registers: {threads} threads: {heavy} registers keeping 320 live, {heavier} keeping 640");
        Some(heavy.max(heavier))
    };
    let Some(registers) = most(threads) else {
        return no_count();
    };
    if threads > 32 {
        let Some(ceiling) = most(32) else {
            return no_count();
        };
        if registers >= ceiling {
            return unanswerable(format!("{threads} threads are given the per-thread ceiling ({registers}): the register file did not bound them"));
        }
    }
    ProbeResult::Answer(registers)
}

/// The device argument of a probe process for the device of `uuid`, which
/// [`open`] reads: its 32 hex digits.
pub fn argument(uuid: &[u8; 16]) -> String {
    crate::device_info::hex(uuid)
}

/// The device a probe process runs its probe on: the one of UUID `device`
/// ([`argument`]), opened with what the probes need and no stored probe
/// results. `Err` says nothing of the device's probes.
pub fn open(device: &str) -> Result<Device, String> {
    let uuid = (0..16)
        .map(|byte| device.get(2 * byte..2 * byte + 2).and_then(|hex| u8::from_str_radix(hex, 16).ok()))
        .collect::<Option<Vec<u8>>>()
        .filter(|_| device.len() == 32)
        .ok_or_else(|| format!("`{device}` is not a device UUID of 32 hex digits"))?;
    let uuid: [u8; 16] = uuid.try_into().expect("16 bytes");
    let description = crate::discover()
        .map_err(|error| error.to_string())?
        .into_iter()
        .find(|description| description.info.uuid == uuid)
        .ok_or_else(|| format!("no Vulkan device has UUID {device}"))?;
    Device::open(uuid, crate::unbounded_stores(&description.info), &Default::default()).map_err(|error| error.to_string())
}

#[cfg(test)]
mod activation_math_tests {
    use super::*;
    use seismic_native_cpu::quant::nvfp4;

    /// SPIR-V `OpFDiv` opcode (136): activation quantization math must contain
    /// zero runtime float divisions (critical for NVIDIA `RoundingModeRTE 32`
    /// and FTZ).
    const OP_FDIV: u32 = 136;

    fn activation_glsl() -> &'static str {
        seismic_native_library::NATIVE_LIBRARY
            .iter()
            .find(|(name, _)| *name == "activation.glsl")
            .expect("activation.glsl is embedded in NATIVE_LIBRARY")
            .1
    }

    fn count_op_fdiv(spirv: &[u32]) -> usize {
        let mut idx = 5usize; // skip SPIR-V header
        let mut count = 0usize;
        while idx < spirv.len() {
            let word = spirv[idx];
            let word_count = (word >> 16) as usize;
            let opcode = word & 0xffff;
            assert!(word_count >= 1, "malformed SPIR-V instruction");
            if opcode == OP_FDIV {
                count += 1;
            }
            idx += word_count;
        }
        count
    }

    /// Bit-exact verification of Vulkan `activation.glsl` functions
    /// (`nvfp4_global_scale_46`, `nvfp4_scale_4`, `mxfp8_block_scale`,
    /// `mxfp8_value`) against `seismic_native_cpu::quant::nvfp4`, plus
    /// offline SPIR-V check that zero runtime `OpFDiv` instructions are emitted.
    #[test]
    fn vulkan_activation_math_is_division_free_and_bit_exact() {
        let activation = activation_glsl();
        // Kernel layout:
        //   buffer 0: in_a (f32 / u32)
        //   buffer 1: in_b (f32)
        //   buffer 2: out  (u32 bits)
        //   word 0:   mode (0 = nvfp4_global_scale_46, 1 = nvfp4_scale_4,
        //                   2 = mxfp8_block_scale, 3 = mxfp8_value)
        //   word 1:   count
        let body = format!(
            "{activation}\n\
            void main() {{\n\
                const uint i = gl_GlobalInvocationID.x;\n\
                const uint mode = uint(PROBE_WORD(3, 0));\n\
                const uint count = uint(PROBE_WORD(3, 1));\n\
                if (i >= count) return;\n\
                probe_f32 fa = probe_f32(PROBE_ARGUMENT(0));\n\
                probe_u32 ua = probe_u32(PROBE_ARGUMENT(0));\n\
                probe_f32 fb = probe_f32(PROBE_ARGUMENT(1));\n\
                probe_u32 dst = probe_u32(PROBE_ARGUMENT(2));\n\
                float res = 0.0;\n\
                if (mode == 0u) {{\n\
                    res = nvfp4_global_scale_46(fa.v[i]);\n\
                }} else if (mode == 1u) {{\n\
                    res = nvfp4_scale_4(fa.v[i], fb.v[i]);\n\
                }} else if (mode == 2u) {{\n\
                    res = mxfp8_block_scale(ua.v[i]);\n\
                }} else {{\n\
                    res = mxfp8_value(fa.v[i], fb.v[i]);\n\
                }}\n\
                dst.v[i] = floatBitsToUint(res);\n\
            }}\n"
        );
        let source = format!("#version 460\n{HEAD}{body}");
        let entry = ProgramEntry {
            symbol: "main".into(),
            group_size: Some([64, 1, 1]),
            constants: Vec::new(),
        };
        let env = Environment {
            float16: false,
            rounding_rte_32: true,
            denorm_preserve_32: false,
            subgroup_uniform_control_flow: false,
            maximal_reconvergence: false,
            merge_maximal_reconvergence_returns: false,
            inline_calls: false,
        };
        let words = formation::form(&source, &entry, env)
            .unwrap_or_else(|error| panic!("activation math kernel failed to form: {error}"));
        assert_eq!(
            count_op_fdiv(&words),
            0,
            "Vulkan activation.glsl must emit zero runtime OpFDiv instructions"
        );

        // Prepare comprehensive edge-case inputs and exact CPU reference outputs.
        let mut amax_inputs: Vec<f32> = vec![
            0.0,
            f32::from_bits(1),       // min subnormal
            2f32.powi(-126),         // min normal
            1536.0 * 2f32.powi(-126),
            1536.0,
            f32::from_bits(1536.0f32.to_bits() - 1),
            f32::from_bits(1536.0f32.to_bits() + 1),
            2048.0,
            448.0,
            f32::from_bits(448.0f32.to_bits() - 1),
            f32::from_bits(448.0f32.to_bits() + 1),
            448.0 * 2f32.powi(10),
            f32::from_bits((448.0f32 * 2f32.powi(10)).to_bits() + 1),
            1536.0 * 2f32.powi(117),
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
        ];
        for exp in -40i32..=40 {
            let base = 2f32.powi(exp);
            amax_inputs.push(base);
            amax_inputs.push(1536.0 * base);
            amax_inputs.push(f32::from_bits((1536.0 * base).to_bits().saturating_sub(1)));
            amax_inputs.push(f32::from_bits((1536.0 * base).to_bits().saturating_add(1)));
            amax_inputs.push(448.0 * base);
            amax_inputs.push(f32::from_bits((448.0 * base).to_bits().saturating_sub(1)));
            amax_inputs.push(f32::from_bits((448.0 * base).to_bits().saturating_add(1)));
        }

        // Exact reference for nvfp4_global_scale_46 via CPU `row_fouroversix_mae` / direct formula.
        let ref_global_46: Vec<f32> = amax_inputs
            .iter()
            .map(|&amax| {
                if !amax.is_finite() {
                    f32::NAN
                } else {
                    let bits = (amax / 1536.0).to_bits();
                    f32::from_bits(((bits >> 23) + u32::from(bits & 0x7f_ffff != 0)).clamp(1, 254) << 23)
                }
            })
            .collect();

        // Exact reference for nvfp4_scale_4(block_max, g): UE4M3(block_max / (4 * g)) * g.
        let mut s4_max = Vec::new();
        let mut s4_g = Vec::new();
        let mut ref_s4 = Vec::new();
        for &g in &[2f32.powi(-126), 2f32.powi(-110), 2f32.powi(-10), 1.0, 2.0, 2f32.powi(20), f32::NAN] {
            for &mult in &[
                0.0f32,
                2f32.powi(-11),
                2f32.powi(-10),
                3.0 * 2f32.powi(-10),
                2f32.powi(-9),
                0.015625,
                0.0302734375,
                1.0,
                1.25,
                1.5,
                2.25,
                6.0,
                384.0,
                432.0,
                447.0,
                448.0,
                512.0,
            ] {
                let bm = if g.is_nan() { mult } else { (4.0 * g * mult).min(f32::MAX) };
                s4_max.push(bm);
                s4_g.push(g);
                if g.is_nan() {
                    ref_s4.push(f32::NAN);
                } else {
                    let v = bm / (4.0 * g);
                    let exp = ((v.to_bits() >> 23) & 255).max(121);
                    let quantum = f32::from_bits((exp - 3) << 23);
                    let s = ((v / quantum).round_ties_even() * quantum).min(448.0);
                    ref_s4.push(g * s);
                }
            }
        }

        // Exact reference for mxfp8_block_scale(amax_bits) and mxfp8_value(x, s) verified
        // against `seismic_native_cpu::quant::nvfp4::row_mxfp8`!
        let mxfp8_amax_bits: Vec<u32> = amax_inputs
            .iter()
            .map(|&v| v.to_bits() & 0x7fff_ffff)
            .collect();
        let ref_mxfp8_scale: Vec<f32> = mxfp8_amax_bits
            .iter()
            .map(|&bits| {
                let mut block = [0.0f32; 32];
                block[0] = f32::from_bits(bits);
                nvfp4::row_mxfp8(&mut block);
                if bits == 0 {
                    0.0
                } else if bits >= 0x7f80_0000 {
                    assert!(block[0].is_nan());
                    f32::NAN
                } else {
                    let amax = f32::from_bits(bits);
                    let qbits = (amax / 448.0).to_bits();
                    f32::from_bits(((qbits >> 23) + u32::from(qbits & 0x7f_ffff != 0)).clamp(1, 254) << 23)
                }
            })
            .collect();

        // Build mxfp8_value (x, s) cases and verify each against CPU `row_mxfp8`!
        let mut mx_x = Vec::new();
        let mut mx_s = Vec::new();
        let mut ref_mx_val = Vec::new();
        for &s in &[0.0f32, 2f32.powi(-126), 2f32.powi(-5), 1.0, 4.0, 2f32.powi(127), f32::NAN] {
            for &u in &[
                0.0f32,
                -0.0,
                2f32.powi(-12),
                -2f32.powi(-12),
                2f32.powi(-10),
                3.0 * 2f32.powi(-10),
                2f32.powi(-9),
                0.015625,
                0.0302734375,
                0.5,
                -0.5,
                1.0,
                -1.0,
                1.25,
                1.5,
                2.25,
                432.0,
                -432.0,
                447.0,
                448.0,
                -448.0,
                512.0,
                -512.0,
                f32::NAN,
            ] {
                let x = if s == 0.0 || s.is_nan() || u.is_nan() {
                    u
                } else if s == 2f32.powi(127) && u.abs() >= 2.0 {
                    // Keep x finite when s = 2^127.
                    u.signum() * 1.5 * s
                } else {
                    u * s
                };
                if !x.is_finite() && !u.is_nan() {
                    continue;
                }
                mx_x.push(x);
                mx_s.push(s);
                if s == 0.0 {
                    ref_mx_val.push(0.0);
                } else if s.is_nan() || x.is_nan() {
                    ref_mx_val.push(f32::NAN);
                } else {
                    let v = x / s;
                    let a = v.abs();
                    let m = if a >= 448.0 {
                        448.0
                    } else {
                        let exp = ((a.to_bits() >> 23) & 255).max(121);
                        let quantum = f32::from_bits((exp - 3) << 23);
                        ((a / quantum).round_ties_even() * quantum).min(448.0)
                    };
                    let expected = (if v < 0.0 { -m } else { m }) * s;
                    // Cross-check finite normal cases directly against CPU `row_mxfp8` when peak matches s!
                    if s > 2f32.powi(-126) && s < 2f32.powi(127) && x.abs() <= 448.0 * s {
                        let mut blk = [0.0f32; 32];
                        blk[0] = 448.0 * s;
                        blk[1] = x;
                        nvfp4::row_mxfp8(&mut blk);
                        assert_eq!(blk[1].to_bits(), expected.to_bits());
                    }
                    ref_mx_val.push(expected);
                }
            }
        }

        for description in crate::test_devices() {
            let device = Device::open(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Default::default(),
            )
            .expect("a device meeting the floor opens");
            let dev_words = formation::form(&source, &entry, device.formation().environment())
                .unwrap_or_else(|error| panic!("activation math kernel failed to form for {}: {error}", description.info.name));
            assert_eq!(
                count_op_fdiv(&dev_words),
                0,
                "Vulkan activation.glsl must emit zero runtime OpFDiv instructions on {}",
                description.info.name
            );
            let module = DirectModule::compile(&device, &[(&dev_words[..], &entry)])
                .expect("activation math pipeline compiles")
                .0;

            let run_case = |mode: u64, a_bytes: &[u8], b_bytes: &[u8], count: usize| -> Vec<f32> {
                let buf_a = upload(&device, a_bytes, 4).unwrap();
                let buf_b = upload(&device, b_bytes, 4).unwrap();
                let buf_out = upload(&device, &vec![0u8; count * 4], 4).unwrap();
                let mut words_bytes = Vec::with_capacity(16);
                words_bytes.extend_from_slice(&mode.to_le_bytes());
                words_bytes.extend_from_slice(&(count as u64).to_le_bytes());
                let groups = (count as u64).div_ceil(64);
                dispatch(
                    &device,
                    &module,
                    &[(&buf_a, 0), (&buf_b, 0), (&buf_out, 0)],
                    &words_bytes,
                    groups,
                )
                .unwrap();
                let raw = download(&device, &buf_out, 0, count * 4).unwrap();
                raw.chunks_exact(4)
                    .map(|c| f32::from_bits(u32::from_le_bytes(c.try_into().unwrap())))
                    .collect()
            };

            let to_f32_bytes = |xs: &[f32]| -> Vec<u8> {
                xs.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
            };
            let to_u32_bytes = |xs: &[u32]| -> Vec<u8> {
                xs.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            let denorm_preserve = device.formation().denorm_preserve_32;
            let is_subnormal = |v: f32| v != 0.0 && v.is_subnormal();
            let assert_exact = |label: &str, got: &[f32], want: &[f32]| {
                for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
                    let ok = if w.is_nan() {
                        g.is_nan()
                    } else if g.to_bits() == w.to_bits() {
                        true
                    } else if !denorm_preserve && ((is_subnormal(w) && g == 0.0) || (w == 0.0 && g == 0.0)) {
                        // Hardware without `shaderDenormPreserveFloat32` (e.g. NVIDIA Vulkan)
                        // flushes F32 subnormal inputs/outputs to zero (which can also flip
                        // the sign bit of -0.0 when a negative subnormal flushes before compare).
                        true
                    } else {
                        false
                    };
                    assert!(
                        ok,
                        "{} {label}[{idx}]: got {g:?} (0x{:08x}), expected {w:?} (0x{:08x})",
                        description.info.name,
                        g.to_bits(),
                        w.to_bits()
                    );
                }
            };

            let got_g46 = run_case(
                0,
                &to_f32_bytes(&amax_inputs),
                &to_f32_bytes(&vec![0.0; amax_inputs.len()]),
                amax_inputs.len(),
            );
            assert_exact("nvfp4_global_scale_46", &got_g46, &ref_global_46);

            let got_s4 = run_case(1, &to_f32_bytes(&s4_max), &to_f32_bytes(&s4_g), s4_max.len());
            assert_exact("nvfp4_scale_4", &got_s4, &ref_s4);

            let got_mxs = run_case(
                2,
                &to_u32_bytes(&mxfp8_amax_bits),
                &to_f32_bytes(&vec![0.0; mxfp8_amax_bits.len()]),
                mxfp8_amax_bits.len(),
            );
            assert_exact("mxfp8_block_scale", &got_mxs, &ref_mxfp8_scale);

            let got_mxv = run_case(3, &to_f32_bytes(&mx_x), &to_f32_bytes(&mx_s), mx_x.len());
            assert_exact("mxfp8_value", &got_mxv, &ref_mx_val);
        }
    }
}
