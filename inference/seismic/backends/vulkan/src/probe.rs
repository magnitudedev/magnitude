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
pub const REVISION: u32 = 8;

/// What every probe kernel declares: the floor's extensions it uses and the
/// argument block.
const HEAD: &str = include_str!("probe/head.glsl");
/// The floor subgroup extensions `logical_subgroup_ops` adds before [`HEAD`].
const SUBGROUP_EXTENSIONS: &str = "#extension GL_KHR_shader_subgroup_basic : require\n\
     #extension GL_KHR_shader_subgroup_vote : require\n\
     #extension GL_KHR_shader_subgroup_arithmetic : require\n\
     #extension GL_KHR_shader_subgroup_ballot : require\n\
     #extension GL_KHR_shader_subgroup_shuffle : require\n\
     #extension GL_KHR_shader_subgroup_shuffle_relative : require\n\
     #extension GL_KHR_shader_subgroup_clustered : require\n";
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
        "float16_arithmetic" => float16_arithmetic(device),
        "logical_subgroup_ops" => logical_subgroup_ops(device),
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

/// Exact IEEE-754 binary16 -> binary32 widening over all 65,536 bit patterns
/// (normals, subnormals, ±0, ±Inf, NaN).
fn f16_to_f32_exact(value: u16) -> f32 {
    let sign = u32::from(value & 0x8000) << 16;
    let exp = u32::from((value >> 10) & 0x1f);
    let mant = u32::from(value & 0x03ff);
    if exp == 0x1f {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    if exp != 0 {
        return f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13));
    }
    if mant == 0 {
        return f32::from_bits(sign);
    }
    let shift = 10 - (31 - mant.leading_zeros());
    f32::from_bits(sign | ((113 - shift) << 23) | (((mant << shift) & 0x03ff) << 13))
}

/// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even (normals,
/// subnormals, ±0, ±65504, overflow to ±Inf, ±Inf, NaN).
fn f32_to_f16_rte(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        let payload = if mantissa == 0 {
            0
        } else {
            0x0200 | (mantissa >> 13) as u16
        };
        return sign | 0x7c00 | payload;
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let half = (((unbiased + 15) as u32) << 10) | (mantissa >> 13);
        let dropped = mantissa & 0x1fff;
        let round_up = dropped > 0x1000 || (dropped == 0x1000 && (half & 1) == 1);
        return sign | (half + u32::from(round_up)) as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    let full = mantissa | 0x0080_0000;
    let shift = (-unbiased - 14 + 13) as u32;
    let half = full >> shift;
    let dropped = full & ((1u32 << shift) - 1);
    let midpoint = 1u32 << (shift - 1);
    let round_up = dropped > midpoint || (dropped == midpoint && (half & 1) == 1);
    sign | (half + u32::from(round_up)) as u16
}

/// Exact IEEE-754 binary64 -> binary16 round-to-nearest-even (used for native
/// `float16_t` `a * b + c` reference where `f64` holds any exact sum of two
/// `f16` values with zero double rounding).
fn f64_to_f16_rte(value: f64) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = bits & 0x000f_ffff_ffff_ffff;
    if exponent == 0x7ff {
        return sign | if mantissa == 0 { 0x7c00 } else { 0x7e00 };
    }
    let unbiased = exponent - 1023;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let half = (((unbiased + 15) as u32) << 10) | ((mantissa >> 42) as u32);
        let dropped = mantissa & ((1u64 << 42) - 1);
        let midpoint = 1u64 << 41;
        let round_up = dropped > midpoint || (dropped == midpoint && (half & 1) == 1);
        return sign | (half + u32::from(round_up)) as u16;
    }
    if unbiased < -25 {
        return sign;
    }
    let full = mantissa | (1u64 << 52);
    let shift = (-unbiased - 14 + 42) as u32;
    let half = (full >> shift) as u32;
    let dropped = full & ((1u64 << shift) - 1);
    let midpoint = 1u64 << (shift - 1);
    let round_up = dropped > midpoint || (dropped == midpoint && (half & 1) == 1);
    sign | (half + u32::from(round_up)) as u16
}

fn is_f16_subnormal(bits: u16) -> bool {
    (bits & 0x7c00) == 0 && (bits & 0x03ff) != 0
}

fn f16_bits_match(actual: u16, expected: u16) -> bool {
    if (expected & 0x7fff) > 0x7c00 {
        (actual & 0x7fff) > 0x7c00
    } else {
        actual == expected
    }
}

fn f32_bits_match(actual: u32, expected: u32) -> bool {
    if f32::from_bits(expected).is_nan() {
        f32::from_bits(actual).is_nan()
    } else {
        actual == expected
    }
}

struct Float16MixCase {
    ha: u16,
    hb: u16,
    hc: u16,
    c32: f32,
    native_ok: bool,
}

struct Float16ProbeInputs {
    enc: Vec<f32>,
    pack8: Vec<[f32; 8]>,
    mix: Vec<Float16MixCase>,
}

/// Build the deterministic test vectors for `float16_arithmetic` (shared by
/// the hardware probe and the software-FP16 fallback test).
fn build_float16_probe_inputs() -> Float16ProbeInputs {
    // 1. Encode edge cases: normals, ties-to-even, subnormals, subnormal->normal
    //    carry, underflow to ±0, ±0, ±65504, overflow (>65504), ±Inf, NaN.
    let mut enc_inputs: Vec<f32> = vec![
        0.0,
        -0.0,
        2f32.powi(-26),                          // underflows to +0.0
        -2f32.powi(-26),                         // underflows to -0.0
        2f32.powi(-25),                          // exact tie to even -> +0.0
        -2f32.powi(-25),                         // exact tie to even -> -0.0
        f32::from_bits(2f32.powi(-25).to_bits() + 1),  // rounds up to min subnormal 0x0001
        -f32::from_bits(2f32.powi(-25).to_bits() + 1), // rounds down to -min subnormal 0x8001
        2f32.powi(-24),                          // min subnormal 0x0001
        -2f32.powi(-24),                         // -min subnormal 0x8001
        3.0 * 2f32.powi(-25),                    // tie to even (1.5 * 2^-24) -> 0x0002
        5.0 * 2f32.powi(-25),                    // tie to even (2.5 * 2^-24) -> 0x0002
        7.0 * 2f32.powi(-25),                    // tie to even (3.5 * 2^-24) -> 0x0004
        f16_to_f32_exact(0x03ff),                // max subnormal
        -f16_to_f32_exact(0x03ff),               // -max subnormal
        f16_to_f32_exact(0x03ff) + 2f32.powi(-25), // tie to even -> carry into min normal 0x0400
        -(f16_to_f32_exact(0x03ff) + 2f32.powi(-25)), // -carry into -min normal 0x8400
        f16_to_f32_exact(0x0400),                // min normal 2^-14
        -f16_to_f32_exact(0x0400),
        1.0,
        -1.0,
        1.0 + 2f32.powi(-11),                    // exact tie at even mantissa -> 1.0 (0x3c00)
        1.0 + 3.0 * 2f32.powi(-11),              // exact tie at odd mantissa -> 1.0 + 2^-9 (0x3c02)
        f32::from_bits((1.0 + 2f32.powi(-11)).to_bits() + 1), // just above tie -> 0x3c01
        f32::from_bits((1.0 + 2f32.powi(-11)).to_bits() - 1), // just below tie -> 0x3c00
        -(1.0 + 2f32.powi(-11)),
        -(1.0 + 3.0 * 2f32.powi(-11)),
        65504.0,
        -65504.0,
        65519.996,                               // largest f32 below overflow midpoint -> 65504.0
        -65519.996,
        65520.0,                                 // exact overflow midpoint (tie to even -> +Inf)
        -65520.0,                                // exact overflow midpoint (tie to even -> -Inf)
        65536.0,
        -65536.0,
        1e20,
        -1e20,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_5678),
    ];
    let mut rng = Operands(0x4f1b_bcd1_91a7_3c05);
    while enc_inputs.len() < 1024 {
        let w = rng.next();
        // Cover exponents -26..=17 (underflow, subnormal, normal, overflow).
        let unbiased = (w >> 40) as i32 % 44 - 26;
        let exp = (unbiased + 127) as u32;
        let sign = ((w >> 63) as u32) << 31;
        let mant = (w as u32) & 0x007f_ffff;
        enc_inputs.push(f32::from_bits(sign | (exp << 23) | mant));
    }

    // 2. Pack8 / Split8 groups of 8 f32s (even = [0..4], odd = [4..8]).
    let pack8_groups: Vec<[f32; 8]> = enc_inputs
        .chunks_exact(8)
        .map(|chunk| chunk.try_into().expect("8 floats"))
        .collect();

    // 3. Mixed-width and native fp16 FMA / mul-add triples (`v_mad_mix_f32`,
    //    `v_mad_mixlo_f16`, non-contracted `a * b + c`).
    let edge_halves: [u16; 16] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // min subnormal (+2^-24)
        0x8001, // -min subnormal
        0x03ff, // max subnormal
        0x0400, // min normal (+2^-14)
        0x3c00, // +1.0
        0xbc00, // -1.0
        0x3e00, // +1.5
        0xc000, // -2.0
        0x3800, // +0.5
        0x7bff, // +65504.0
        0xfbff, // -65504.0
        0x7c00, // +Inf
        0xfc00, // -Inf
        0x7e00, // qNaN
    ];
    let mut mix_inputs: Vec<Float16MixCase> = Vec::new();
    let push_mix = |out: &mut Vec<Float16MixCase>, ha: u16, hb: u16, hc: u16, c32: f32| {
        let a = f64::from(f16_to_f32_exact(ha));
        let b = f64::from(f16_to_f32_exact(hb));
        let c = f64::from(f16_to_f32_exact(hc));
        let p16 = f64_to_f16_rte(a * b);
        let s16 = f64_to_f16_rte(f64::from(f16_to_f32_exact(p16)) + c);
        // Only check pure `float16_t` `a16 * b16 + c16` when no operand or
        // intermediate is a nonzero f16 subnormal (Vulkan without
        // `DenormPreserve 16` permits flushing f16 arithmetic subnormals,
        // while f16<->f32 conversions and mixed-width f32 FMA must remain
        // exact over subnormals too).
        let native_ok = !is_f16_subnormal(ha)
            && !is_f16_subnormal(hb)
            && !is_f16_subnormal(hc)
            && !is_f16_subnormal(p16)
            && !is_f16_subnormal(s16);
        out.push(Float16MixCase { ha, hb, hc, c32, native_ok });
    };
    // Explicit overflow/rounding/sign edge triples.
    for &(ha, hb, hc, c32) in &[
        (0x7bff, 0x3c00, 0x0000, 0.0f32),     // 65504 * 1 + 0 = 65504
        (0x7bff, 0x3c00, 0x4c00, 16.0),       // 65504 * 1 + 16 = 65520 -> +Inf in f16, 65520 in f32
        (0xfbff, 0x3c00, 0xcc00, -16.0),      // -65504 * 1 - 16 = -65520 -> -Inf in f16, -65520 in f32
        (0x7bff, 0x3800, 0x77ff, 32752.0),    // 65504 * 0.5 + 32752 = 65504
        (0x0001, 0x0001, 0x0000, 0.0),        // subnormal * subnormal = 2^-48 (normal f32, 0 in f16)
        (0x0001, 0x3c00, 0x0001, f16_to_f32_exact(0x0001)), // 2^-24 + 2^-24 = 2^-23
        (0x03ff, 0x3c00, 0x0001, f16_to_f32_exact(0x0001)), // max subnormal + min subnormal = min normal
        (0x8000, 0x3c00, 0x8000, -0.0),       // (-0.0 * 1.0) + (-0.0) = -0.0
        (0x0000, 0x3c00, 0x8000, -0.0),       // (+0.0 * 1.0) + (-0.0) = +0.0
        (0x7c00, 0x0000, 0x3c00, 1.0),        // Inf * 0 + 1 = NaN
        (0x7e00, 0x3c00, 0x0000, 0.0),        // NaN * 1 + 0 = NaN
        (0x3c00, 0x3c00, 0x7e01, f32::NAN),   // 1 * 1 + NaN = NaN
    ] {
        push_mix(&mut mix_inputs, ha, hb, hc, c32);
    }
    // Cross-product of representative edge halves.
    for (ia, &ha) in edge_halves.iter().enumerate() {
        for (ib, &hb) in edge_halves.iter().enumerate() {
            let hc = edge_halves[(ia + ib) % edge_halves.len()];
            push_mix(&mut mix_inputs, ha, hb, hc, f16_to_f32_exact(hc));
        }
    }
    // Deterministic random finite/subnormal triples.
    while mix_inputs.len() < 1024 {
        let w = rng.next();
        let make_half = |raw: u16| {
            let exp = (raw >> 10) & 0x1f;
            if exp == 0x1f { raw & 0xfbff } else { raw }
        };
        let ha = make_half(w as u16);
        let hb = make_half((w >> 16) as u16);
        let hc = make_half((w >> 32) as u16);
        let c32 = f16_to_f32_exact(hc) + ((w >> 48) as i16 as f32) * 0.125;
        push_mix(&mut mix_inputs, ha, hb, hc, c32);
    }

    Float16ProbeInputs {
        enc: enc_inputs,
        pack8: pack8_groups,
        mix: mix_inputs,
    }
}

/// Run the `float16_arithmetic` probe body with either hardware fp16
/// (`hardware_float16 = true`, the real probe) or the software `vulkan_prelude`
/// path (`hardware_float16 = false`, unit test verification). Returns the
/// number of bit-exact mismatches across all four sub-checks.
fn run_float16_check(device: &Device, hardware_float16: bool) -> Result<Result<usize, String>, String> {
    const COUNT_DEC: usize = 65_536;
    let Float16ProbeInputs {
        enc: enc_inputs,
        pack8: pack8_groups,
        mix: mix_inputs,
    } = build_float16_probe_inputs();
    let count_enc = enc_inputs.len();
    let count_pack8 = pack8_groups.len();
    let count_mix = mix_inputs.len();

    let environment = Environment {
        float16: hardware_float16,
        ..device.formation().environment()
    };
    let defines = format!("#define PROBE_FLOAT16 {}\n", u32::from(hardware_float16));
    let module = match form(
        device,
        &defines,
        "",
        include_str!("probe/float16_arithmetic.glsl"),
        environment,
        64,
        false,
    ) {
        Ok(module) => module,
        Err(reason) => return Ok(Err(reason)),
    };

    let enc_bytes: Vec<u8> = enc_inputs
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let enc_buf = upload(device, &enc_bytes, count_enc * 4)?;
    let dec_buf = upload(device, &[], COUNT_DEC * 4)?;

    let pack8_bytes: Vec<u8> = pack8_groups
        .iter()
        .flat_map(|group| {
            let mut words = [0u32; 12];
            for j in 0..8 {
                words[j] = group[j].to_bits();
            }
            for lane in 0..4 {
                let lo = u32::from(f32_to_f16_rte(group[lane]));
                let hi = u32::from(f32_to_f16_rte(group[4 + lane]));
                words[8 + lane] = lo | (hi << 16);
            }
            words.into_iter().flat_map(u32::to_le_bytes)
        })
        .collect();
    let pack8_buf = upload(device, &pack8_bytes, count_pack8 * 12 * 4)?;

    let mix_bytes: Vec<u8> = mix_inputs
        .iter()
        .flat_map(|case| {
            let w0 = u32::from(case.ha) | (u32::from(case.hb) << 16);
            let w1 = u32::from(case.hc) | (u32::from(case.native_ok) << 16);
            let w2 = case.c32.to_bits();
            let w3 = 0u32;
            [w0, w1, w2, w3].into_iter().flat_map(u32::to_le_bytes)
        })
        .collect();
    let mix_buf = upload(device, &mix_bytes, count_mix * 4 * 4)?;

    let mut words = Vec::with_capacity(32);
    for count in [count_enc, COUNT_DEC, count_pack8, count_mix] {
        words.extend_from_slice(&(count as u64).to_le_bytes());
    }
    let max_count = count_enc.max(COUNT_DEC).max(count_pack8).max(count_mix);
    dispatch(
        device,
        &module,
        &[(&enc_buf, 0), (&dec_buf, 0), (&pack8_buf, 0), (&mix_buf, 0)],
        &words,
        max_count.div_ceil(64) as u64,
    )?;

    let read_u32s = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let enc_out = read_u32s(&download(device, &enc_buf, enc_bytes.len() as u64, count_enc * 4)?);
    let dec_out = read_u32s(&download(device, &dec_buf, 0, COUNT_DEC * 4)?);
    let pack8_out = read_u32s(&download(device, &pack8_buf, pack8_bytes.len() as u64, count_pack8 * 12 * 4)?);
    let mix_out = read_u32s(&download(device, &mix_buf, mix_bytes.len() as u64, count_mix * 4 * 4)?);

    let mut mismatches = 0usize;
    let mut report = |msg: String| {
        if mismatches < 8 {
            eprintln!("float16_arithmetic: {msg}");
        }
        mismatches += 1;
    };

    for (idx, (&x, &got)) in enc_inputs.iter().zip(&enc_out).enumerate() {
        let want = f32_to_f16_rte(x);
        if got > 0xffff || !f16_bits_match(got as u16, want) {
            report(format!(
                "f32_to_f16[{idx}] ({x:e}, 0x{:08x}): got 0x{got:04x}, expected 0x{want:04x}",
                x.to_bits()
            ));
        }
    }

    for (h, &got) in dec_out.iter().enumerate() {
        let want = f16_to_f32_exact(h as u16).to_bits();
        if !f32_bits_match(got, want) {
            report(format!(
                "f16_to_f32[0x{h:04x}]: got 0x{got:08x}, expected 0x{want:08x}"
            ));
        }
    }

    for (idx, group) in pack8_groups.iter().enumerate() {
        let base = idx * 12;
        for lane in 0..4 {
            let even_f16 = f32_to_f16_rte(group[lane]);
            let odd_f16 = f32_to_f16_rte(group[4 + lane]);
            let got_word = pack8_out[base + lane];
            let got_lo = (got_word & 0xffff) as u16;
            let got_hi = (got_word >> 16) as u16;
            if !f16_bits_match(got_lo, even_f16) || !f16_bits_match(got_hi, odd_f16) {
                report(format!(
                    "element_pack8[{idx}].{lane}: got (0x{got_lo:04x}, 0x{got_hi:04x}), expected (0x{even_f16:04x}, 0x{odd_f16:04x})"
                ));
            }
            let got_even = pack8_out[base + 4 + lane];
            let want_even = f16_to_f32_exact(even_f16).to_bits();
            if !f32_bits_match(got_even, want_even) {
                report(format!(
                    "element_split8[{idx}].even[{lane}]: got 0x{got_even:08x}, expected 0x{want_even:08x}"
                ));
            }
            let got_odd = pack8_out[base + 8 + lane];
            let want_odd = f16_to_f32_exact(odd_f16).to_bits();
            if !f32_bits_match(got_odd, want_odd) {
                report(format!(
                    "element_split8[{idx}].odd[{lane}]: got 0x{got_odd:08x}, expected 0x{want_odd:08x}"
                ));
            }
        }
    }

    for (idx, &Float16MixCase { ha, hb, hc, c32, native_ok }) in mix_inputs.iter().enumerate() {
        let base = idx * 4;
        let af = f16_to_f32_exact(ha);
        let bf = f16_to_f32_exact(hb);
        let cf = f16_to_f32_exact(hc);
        // Every product of two finite f16 values is exact in f32 (22-bit mantissa,
        // exponent in [-48, 30]), so fused `fma(af, bf, c)` and unfused `af * bf + c`
        // agree bit-for-bit regardless of `VK_KHR_shader_fma`.
        let want_mix_f32 = (af * bf + c32).to_bits();
        let want_mix_f16 = f32_to_f16_rte(af * bf + cf);
        let got_mix_f32 = mix_out[base];
        let got_mix_f16 = mix_out[base + 1];
        let got_muladd_f32 = mix_out[base + 2];
        let got_native_f16 = mix_out[base + 3];
        if !f32_bits_match(got_mix_f32, want_mix_f32) {
            report(format!(
                "v_mad_mix_f32[{idx}] (0x{ha:04x}*0x{hb:04x}+{c32:e}): got 0x{got_mix_f32:08x}, expected 0x{want_mix_f32:08x}"
            ));
        }
        if got_mix_f16 > 0xffff || !f16_bits_match(got_mix_f16 as u16, want_mix_f16) {
            report(format!(
                "v_mad_mixlo_f16[{idx}] (0x{ha:04x}*0x{hb:04x}+0x{hc:04x}): got 0x{got_mix_f16:04x}, expected 0x{want_mix_f16:04x}"
            ));
        }
        if !f32_bits_match(got_muladd_f32, want_mix_f32) {
            report(format!(
                "muladd_f32[{idx}] (0x{ha:04x}*0x{hb:04x}+{c32:e}): got 0x{got_muladd_f32:08x}, expected 0x{want_mix_f32:08x}"
            ));
        }
        if native_ok {
            let p16 = f64_to_f16_rte(f64::from(af) * f64::from(bf));
            let want_native_f16 = f64_to_f16_rte(f64::from(f16_to_f32_exact(p16)) + f64::from(cf));
            if got_native_f16 > 0xffff || !f16_bits_match(got_native_f16 as u16, want_native_f16) {
                report(format!(
                    "native_f16[{idx}] (0x{ha:04x}*0x{hb:04x}+0x{hc:04x}): got 0x{got_native_f16:04x}, expected 0x{want_native_f16:04x}"
                ));
            }
        }
    }

    if mismatches > 0 {
        eprintln!("float16_arithmetic: {mismatches} bit-exact mismatches (hardware_float16={hardware_float16})");
    }
    Ok(Ok(mismatches))
}

/// `float16_arithmetic`: verifies that `OpCapability Float16` with
/// `RoundingModeRTE 16` and `SignedZeroInfNanPreserve 16` forms and matches
/// the host IEEE-754 f16 reference bit-for-bit across `seismic_f32_to_f16`,
/// `seismic_f16_to_f32` (all 65,536 halves), `element_pack8`/`element_split8`,
/// and mixed-width/native `fma`/`v_mad_mix` patterns (#615).
///
/// If a driver/compiler fails this probe, `properties.float16` stays false and
/// `vulkan_prelude.glsl` automatically uses the proven software FP16 path.
fn float16_arithmetic(device: &Device) -> Result<ProbeResult<u64>, String> {
    if !device.info().queried_float16() {
        return Ok(ProbeResult::Unanswerable(
            "the device does not report shaderFloat16 with RTE and SignedZeroInfNanPreserve for fp16".into(),
        ));
    }
    match run_float16_check(device, true)? {
        Ok(mismatches) => Ok(ProbeResult::Answer(u64::from(mismatches == 0))),
        Err(reason) => {
            eprintln!("float16_arithmetic does not form: {reason}");
            Ok(ProbeResult::Answer(0))
        }
    }
}

/// Run `probe/logical_subgroup_ops.glsl` for `subgroup_lanes` (32 or 64) with
/// an already-compiled `DirectModule`, verifying bit-exact agreement across
/// all 128 invocations (4 logical 32-lane subgroups).
fn execute_logical_subgroup_check(
    device: &Device,
    module: &DirectModule,
    subgroup_lanes: u32,
) -> Result<usize, String> {
    const THREADS: usize = 128;
    const LOGICAL_SUBGROUPS: usize = 4;
    const LANES: usize = 32;
    const OUT_STRIDE: usize = 25;

    let mut in_u32 = [0u32; THREADS];
    let mut in_i32 = [0i32; THREADS];
    let mut in_f32 = [0f32; THREADS];
    let mut flags = [0u32; THREADS];
    let mut shfl_a = [0u32; THREADS];
    let mut shfl_b = [0u32; THREADS];
    let mut edge_f32 = [0f32; THREADS];

    // Asymmetric per-logical-subgroup ranges and predicates so any cross-half
    // leakage between lanes 0..31 and lanes 32..63 on Wave64 fails immediately.
    let u32_bases: [u32; LOGICAL_SUBGROUPS] = [100, 500, 900, 20];
    let i32_bases: [i32; LOGICAL_SUBGROUPS] = [-500, 200, 600, -100];
    let f32_bases: [f32; LOGICAL_SUBGROUPS] = [-64.0, 10.0, 100.0, -12.0];
    let ballot_masks: [u32; LOGICAL_SUBGROUPS] = [0xa55a_1234, 0x5aa5_fedc, 0x8000_0001, 0x0001_8000];

    for sg in 0..LOGICAL_SUBGROUPS {
        for lane in 0..LANES {
            let tid = sg * LANES + lane;
            in_u32[tid] = u32_bases[sg] + lane as u32;
            in_i32[tid] = i32_bases[sg] + lane as i32;
            in_f32[tid] = f32_bases[sg] + (lane as f32) * 0.25;
            let pred_all_a = match sg {
                0 | 3 => true,
                1 => lane != 17,
                2 => lane != 0,
                _ => unreachable!(),
            };
            let pred_all_b = match sg {
                1 | 2 => true,
                0 | 3 => lane != 31,
                _ => unreachable!(),
            };
            let pred_ballot = ((ballot_masks[sg] >> lane) & 1) != 0;
            flags[tid] = u32::from(pred_all_a)
                | (u32::from(pred_all_b) << 1)
                | (u32::from(pred_ballot) << 2);
            shfl_a[tid] = (LANES - 1 - lane) as u32;
            shfl_b[tid] = ((lane * 7 + sg * 5 + 3) & 31) as u32;
            edge_f32[tid] = match sg {
                0 => if lane == 0 { f32::NEG_INFINITY } else { -1.0 + lane as f32 },
                1 => if lane == 0 { f32::INFINITY } else { 10.0 + lane as f32 },
                2 => if lane == 31 { f32::INFINITY } else { -100.0 + lane as f32 },
                3 => if lane == 31 { f32::NEG_INFINITY } else { 5.0 + lane as f32 },
                _ => unreachable!(),
            };
        }
    }

    let mut input_bytes = Vec::with_capacity(THREADS * 7 * 4);
    for &v in &in_u32 {
        input_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &in_i32 {
        input_bytes.extend_from_slice(&(v as u32).to_le_bytes());
    }
    for &v in &in_f32 {
        input_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    for &v in &flags {
        input_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &shfl_a {
        input_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &shfl_b {
        input_bytes.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &edge_f32 {
        input_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    let in_buf = upload(device, &input_bytes, 0)?;
    let out_buf = upload(device, &[], THREADS * OUT_STRIDE * 4)?;
    dispatch(device, module, &[(&in_buf, 0), (&out_buf, 0)], &[], 1)?;
    let raw = download(device, &out_buf, 0, THREADS * OUT_STRIDE * 4)?;
    let out: Vec<u32> = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let mut mismatches = 0usize;
    let mut check = |tid: usize, label: &str, got: u32, want: u32| {
        if got != want {
            if mismatches < 8 {
                eprintln!("logical_subgroup_ops (lanes={subgroup_lanes}) tid={tid} {label}: got 0x{got:08x}, expected 0x{want:08x}");
            }
            mismatches += 1;
        }
    };

    for sg in 0..LOGICAL_SUBGROUPS {
        let range = sg * LANES..(sg + 1) * LANES;
        let want_add_u32: u32 = in_u32[range.clone()].iter().copied().sum();
        let want_add_i32: i32 = in_i32[range.clone()].iter().copied().sum();
        let want_add_f32: f32 = in_f32[range.clone()].iter().copied().sum();
        let want_min_u32: u32 = in_u32[range.clone()].iter().copied().min().unwrap();
        let want_min_i32: i32 = in_i32[range.clone()].iter().copied().min().unwrap();
        let want_min_f32: f32 = in_f32[range.clone()].iter().copied().fold(f32::INFINITY, f32::min);
        let want_max_u32: u32 = in_u32[range.clone()].iter().copied().max().unwrap();
        let want_max_i32: i32 = in_i32[range.clone()].iter().copied().max().unwrap();
        let want_max_f32: f32 = in_f32[range.clone()].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let want_all_a = flags[range.clone()].iter().all(|f| (f & 1) != 0);
        let want_all_b = flags[range.clone()].iter().all(|f| (f & 2) != 0);
        let want_all_bits = u32::from(want_all_a) | (u32::from(want_all_b) << 1);
        let want_ballot = ballot_masks[sg];
        let want_edge_min_f32: f32 = edge_f32[range.clone()].iter().copied().fold(f32::INFINITY, f32::min);
        let want_edge_max_f32: f32 = edge_f32[range.clone()].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let want_steer_odd = if (sg & 1) == 1 { want_add_f32.to_bits() } else { 0u32 };
        let want_steer_even = if (sg & 1) == 0 { want_add_f32.to_bits() } else { 0u32 };
        let want_hw_first = if subgroup_lanes == 64 {
            ((sg & !1usize) as u32) * 1000 + 7
        } else {
            (sg as u32) * 1000 + 7
        };
        let mut excl_prefix = 0u32;

        for lane in 0..LANES {
            let tid = sg * LANES + lane;
            let base = tid * OUT_STRIDE;
            let want_shfl_u32 = in_u32[sg * LANES + shfl_a[tid] as usize];
            let want_shfl_f32 = in_f32[sg * LANES + shfl_b[tid] as usize].to_bits();
            let want_excl_up = excl_prefix;
            excl_prefix = excl_prefix.wrapping_add(in_u32[tid]);
            let want_shfl_down = if lane + 5 < LANES {
                in_u32[sg * LANES + lane + 5]
            } else {
                in_u32[tid] + 10_000
            };
            check(tid, "gl_SubgroupSize", out[base], subgroup_lanes);
            check(tid, "SEISMIC_SUBGROUPS", out[base + 1], LOGICAL_SUBGROUPS as u32);
            check(tid, "subgroup_add_u32", out[base + 2], want_add_u32);
            check(tid, "subgroup_add_i32", out[base + 3], want_add_i32 as u32);
            check(tid, "subgroup_add_f32", out[base + 4], want_add_f32.to_bits());
            check(tid, "subgroup_min_u32", out[base + 5], want_min_u32);
            check(tid, "subgroup_min_i32", out[base + 6], want_min_i32 as u32);
            check(tid, "subgroup_min_f32", out[base + 7], want_min_f32.to_bits());
            check(tid, "subgroup_max_u32", out[base + 8], want_max_u32);
            check(tid, "subgroup_max_i32", out[base + 9], want_max_i32 as u32);
            check(tid, "subgroup_max_f32", out[base + 10], want_max_f32.to_bits());
            check(tid, "subgroup_all", out[base + 11], want_all_bits);
            check(tid, "shuffle_u32", out[base + 12], want_shfl_u32);
            check(tid, "shuffle_f32", out[base + 13], want_shfl_f32);
            check(tid, "ballot", out[base + 14], want_ballot);
            check(tid, "butterfly_sum_f32", out[base + 15], want_add_f32.to_bits());
            check(tid, "butterfly_max_f32", out[base + 16], want_max_f32.to_bits());
            check(tid, "subgroup_lane", out[base + 17], ((sg as u32) << 8) | (lane as u32));
            check(tid, "shuffle_up_excl_u32", out[base + 18], want_excl_up);
            check(tid, "shuffle_down_u32", out[base + 19], want_shfl_down);
            check(tid, "edge_min_f32", out[base + 20], want_edge_min_f32.to_bits());
            check(tid, "edge_max_f32", out[base + 21], want_edge_max_f32.to_bits());
            check(tid, "steer_odd_sum_f32", out[base + 22], want_steer_odd);
            check(tid, "steer_even_sum_f32", out[base + 23], want_steer_even);
            check(tid, "hardware_first_u32", out[base + 24], want_hw_first);
        }
    }

    if mismatches > 0 {
        eprintln!("logical_subgroup_ops (lanes={subgroup_lanes}): {mismatches} mismatches");
    }
    Ok(mismatches)
}

/// `logical_subgroup_ops`: verifies Seismic's 32-lane logical subgroup
/// contract (`seismic_subgroup_add/min/max/all`, `seismic_shuffle`,
/// `seismic_ballot`, and xor-butterfly sum/max) across lanes 0..31 and
/// (on 64-lane hardware) lanes 32..63 against host bit-exact reference (#615).
fn logical_subgroup_ops(device: &Device) -> Result<ProbeResult<u64>, String> {
    let lanes = device.formation().subgroup_lanes;
    let defines = format!("#define SEISMIC_SUBGROUP_LANES {lanes}\n");
    let module = match form(
        device,
        &defines,
        SUBGROUP_EXTENSIONS,
        include_str!("probe/logical_subgroup_ops.glsl"),
        device.formation().environment(),
        128,
        false,
    ) {
        Ok(module) => module,
        Err(reason) => {
            eprintln!("logical_subgroup_ops (lanes={lanes}) does not form: {reason}");
            return Ok(ProbeResult::Answer(0));
        }
    };
    let mismatches = execute_logical_subgroup_check(device, &module, lanes)?;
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
        Environment { float16: true, ..target.environment() },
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
    if !(device.info().queried_cooperative_matrix() && device.info().queried_float16() && target.subgroup_lanes == crate::SUBGROUP_WIDTH) {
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
    if !(device.info().queried_cooperative_matrix() && device.info().queried_float16() && target.subgroup_lanes == crate::SUBGROUP_WIDTH) {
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

#[cfg(test)]
mod capability_probe_tests {
    use super::*;
    use crate::device_info::Probed;
    use seismic_lang::device::Probes;

    /// SPIR-V `OpCapability` (17) and `Float16` (9) / `OpExecutionMode` (16) /
    /// `RoundingModeRTE` (4462) / `SignedZeroInfNanPreserve` (4461).
    const OP_CAPABILITY: u32 = 17;
    const OP_EXECUTION_MODE: u32 = 16;
    const CAPABILITY_FLOAT16: u32 = 9;
    const MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
    const MODE_ROUNDING_MODE_RTE: u32 = 4462;

    fn has_float16_spirv(spirv: &[u32]) -> bool {
        let mut idx = 5usize;
        while idx < spirv.len() {
            let word = spirv[idx];
            let count = (word >> 16) as usize;
            let opcode = word & 0xffff;
            if opcode == OP_CAPABILITY && spirv[idx + 1] == CAPABILITY_FLOAT16 {
                return true;
            }
            if opcode == OP_EXECUTION_MODE
                && count >= 4
                && matches!(spirv[idx + 2], MODE_ROUNDING_MODE_RTE | MODE_SIGNED_ZERO_INF_NAN_PRESERVE)
                && spirv[idx + 3] == 16
            {
                return true;
            }
            idx += count;
        }
        false
    }

    #[test]
    fn host_f16_reference_matches_seismic_native_cpu_exhaustively() {
        for bits in 0u16..=u16::MAX {
            let got = f16_to_f32_exact(bits);
            let want = seismic_native_cpu::element::f16_to_f32(bits);
            assert!(
                f32_bits_match(got.to_bits(), want.to_bits()),
                "f16_to_f32 mismatch at 0x{bits:04x}: got 0x{:08x}, want 0x{:08x}",
                got.to_bits(),
                want.to_bits()
            );
            if !got.is_nan() {
                assert_eq!(f32_to_f16_rte(got), bits, "f32_to_f16 round-trip 0x{bits:04x}");
                assert_eq!(f64_to_f16_rte(f64::from(got)), bits, "f64_to_f16 round-trip 0x{bits:04x}");
            }
        }
        let Float16ProbeInputs { enc: enc_inputs, .. } = build_float16_probe_inputs();
        for x in enc_inputs {
            let got = f32_to_f16_rte(x);
            let want = seismic_native_cpu::element::f32_to_f16(x);
            assert!(
                f16_bits_match(got, want),
                "f32_to_f16 mismatch for {x:e} (0x{:08x}): got 0x{got:04x}, want 0x{want:04x}",
                x.to_bits()
            );
            let got64 = f64_to_f16_rte(f64::from(x));
            assert!(
                f16_bits_match(got64, want),
                "f64_to_f16 mismatch for {x:e}: got 0x{got64:04x}, want 0x{want:04x}"
            );
        }
    }

    #[test]
    fn software_float16_path_emits_zero_float16_capabilities_or_modes() {
        let source = format!(
            "#version 460\n#define PROBE_FLOAT16 0\n{HEAD}{}",
            include_str!("probe/float16_arithmetic.glsl")
        );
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
            .expect("software fp16 kernel forms cleanly without float16");
        assert!(
            !has_float16_spirv(&words),
            "software fp16 path must emit zero OpCapability Float16 or 16-bit float execution modes"
        );
    }

    #[test]
    fn float16_arithmetic_and_software_fallback_pass_on_hardware() {
        for description in crate::test_devices() {
            // Opening with unrun Probed simulates probe::open (float16_arithmetic not yet answered).
            let device = Device::open_isolated(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Probed::default(),
            )
            .expect("a device meeting the floor opens");

            if description.info.queried_float16() {
                let result = run(&device, "float16_arithmetic").expect("float16_arithmetic probe runs");
                assert_eq!(
                    result,
                    ProbeResult::Answer(1),
                    "float16_arithmetic probe must pass on {}",
                    description.info.name
                );
            } else {
                let result = run(&device, "float16_arithmetic").expect("float16_arithmetic probe runs");
                assert!(matches!(result, ProbeResult::Unanswerable(_)));
            }

            // Simulate a failing float16_arithmetic probe: FormationTarget.float16 becomes false
            // and the proven software FP16 path executes bit-for-bit accurately on hardware.
            let mut failed_fp16 = Probed::default();
            failed_fp16
                .record("float16_arithmetic", ProbeResult::Answer(0))
                .unwrap();
            let fallback_device = Device::open_isolated(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &failed_fp16,
            )
            .expect("failed float16 probe still opens device on software FP16 path");
            assert!(
                !fallback_device.formation().float16,
                "failed float16_arithmetic probe must set FormationTarget.float16 = false on {}",
                description.info.name
            );
            assert!(!fallback_device.formation().matrix);
            let sw_mismatches = run_float16_check(&fallback_device, false)
                .expect("software fp16 dispatch runs")
                .expect("software fp16 pipeline compiles");
            assert_eq!(
                sw_mismatches, 0,
                "software fp16 path must be bit-exact on {}",
                description.info.name
            );
        }
    }

    /// Verify that `logical_subgroup_ops.glsl` forms cleanly for both 32-lane
    /// and 64-lane hardware subgroups, exercises both `OpGroupNonUniformShuffleUp`
    /// and `OpGroupNonUniformShuffleDown`, and never bitwise-ORs a high-half
    /// (>= 0x10000) constant with `SubgroupLocalInvocationId` (which Intel Arc
    /// Battlemage `igvk64.dll` 32.0.101.9261 drops the upper 16 bits of, #747).
    #[test]
    fn logical_subgroup_ops_spirv_avoids_high_const_or_with_subgroup_lane_id() {
        const OP_DECORATE: u32 = 71;
        const OP_CONSTANT: u32 = 43;
        const OP_LOAD: u32 = 61;
        const OP_BITWISE_OR: u32 = 197;
        const OP_SHUFFLE_UP: u32 = 347;
        const OP_SHUFFLE_DOWN: u32 = 348;
        const DECORATION_BUILTIN: u32 = 11;
        const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

        // Probe REVISION must be >= 8 to invalidate cached 0.3.44 revision-7
        // failures on Intel Arc B580 (#747).
        const { assert!(REVISION >= 8) };

        let entry = ProgramEntry {
            symbol: "main".into(),
            group_size: Some([128, 1, 1]),
            constants: Vec::new(),
        };

        for lanes in [32u32, 64u32] {
            let source = format!(
                "#version 460\n#define SEISMIC_SUBGROUP_LANES {lanes}\n{SUBGROUP_EXTENSIONS}{HEAD}{}",
                include_str!("probe/logical_subgroup_ops.glsl")
            );
            let words = formation::form(
                &source,
                &entry,
                crate::device_info::FormationTarget::FLOOR.environment(),
            )
            .unwrap_or_else(|err| panic!("logical_subgroup_ops (lanes={lanes}) must form: {err}"));

            let insts = crate::seal::instructions(&words).expect("valid SPIR-V");
            let mut lane_vars = std::collections::HashSet::new();
            let mut lane_loads = std::collections::HashSet::new();
            let mut high_consts = std::collections::HashSet::new();
            let mut has_shuffle_up = false;
            let mut has_shuffle_down = false;

            for inst in &insts {
                let w = &words[inst.start..inst.start + inst.words];
                match inst.opcode {
                    OP_DECORATE
                        if w.len() >= 4
                            && w[2] == DECORATION_BUILTIN
                            && w[3] == BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID =>
                    {
                        lane_vars.insert(w[1]);
                    }
                    OP_CONSTANT if w.len() == 4 && (w[3] & 0xffff_0000) != 0 => {
                        high_consts.insert(w[2]);
                    }
                    OP_LOAD if w.len() >= 4 && lane_vars.contains(&w[3]) => {
                        lane_loads.insert(w[2]);
                    }
                    OP_BITWISE_OR if w.len() >= 5 => {
                        let (a, b) = (w[3], w[4]);
                        let hits_hazard = (high_consts.contains(&a) && lane_loads.contains(&b))
                            || (high_consts.contains(&b) && lane_loads.contains(&a));
                        assert!(
                            !hits_hazard,
                            "logical_subgroup_ops (lanes={lanes}) must not OpBitwiseOr a high-half constant with SubgroupLocalInvocationId (#747)"
                        );
                    }
                    OP_SHUFFLE_UP => has_shuffle_up = true,
                    OP_SHUFFLE_DOWN => has_shuffle_down = true,
                    _ => {}
                }
            }

            assert!(
                has_shuffle_up && has_shuffle_down,
                "logical_subgroup_ops (lanes={lanes}) must retain both OpGroupNonUniformShuffleUp and OpGroupNonUniformShuffleDown"
            );
        }
    }

    #[test]
    fn logical_subgroup_ops_passes_wave32_and_wave64_on_hardware_and_refuses_failed_probe() {
        for description in crate::test_devices() {
            let device = Device::open_isolated(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &Probed::default(),
            )
            .expect("a device meeting the floor opens");

            // 1. Default probe on the device's configured subgroup width (32 or 64).
            let result = run(&device, "logical_subgroup_ops").expect("logical_subgroup_ops runs");
            assert_eq!(
                result,
                ProbeResult::Answer(1),
                "logical_subgroup_ops must pass on {} (lanes={})",
                description.info.name,
                device.formation().subgroup_lanes
            );

            // 2. When hardware supports 64-lane subgroups (e.g. AMD RDNA with
            //    min=32, max=64), also compile and execute the real Wave64
            //    (`SEISMIC_SUBGROUP_LANES=64`, `subgroupClustered*`, lanes 0..31
            //    + 32..63) kernel on real hardware.
            let (min_sg, max_sg) = description.info.queried_subgroup_size_bounds();
            if device.formation().subgroup_lanes == 32 && min_sg <= 64 && max_sg >= 64 {
                let source = format!(
                    "#version 460\n#define SEISMIC_SUBGROUP_LANES 64\n{SUBGROUP_EXTENSIONS}{HEAD}{}",
                    include_str!("probe/logical_subgroup_ops.glsl")
                );
                let entry = ProgramEntry {
                    symbol: "main".into(),
                    group_size: Some([128, 1, 1]),
                    constants: Vec::new(),
                };
                let words = formation::form(&source, &entry, device.formation().environment())
                    .expect("Wave64 logical_subgroup_ops forms cleanly");
                let (module, _) = DirectModule::compile_with_subgroup_size(&device, &[(&words[..], &entry)], Some(64))
                    .expect("Wave64 logical_subgroup_ops compiles with required_subgroup_size=64");
                let mismatches = execute_logical_subgroup_check(&device, &module, 64)
                    .expect("Wave64 logical_subgroup_ops dispatches");
                assert_eq!(
                    mismatches, 0,
                    "Wave64 logical_subgroup_ops must be bit-exact across lanes 0..31 and 32..63 on {}",
                    description.info.name
                );
            }

            // 3. A failed logical_subgroup_ops probe surfaces an explicit OpenError::Floor
            //    diagnostic rather than silently opening a broken driver.
            let mut failed_sg = Probed::default();
            failed_sg
                .record("logical_subgroup_ops", ProbeResult::Answer(0))
                .unwrap();
            let err = Device::open_isolated(
                description.info.uuid,
                crate::unbounded_stores(&description.info),
                &failed_sg,
            )
            .err()
            .expect("failed logical_subgroup_ops probe must refuse opening");
            assert!(
                matches!(err, crate::OpenError::Floor(ref msg) if msg.contains("logical_subgroup_ops")),
                "unexpected error for failed logical_subgroup_ops probe: {err:?}"
            );
        }
    }
}
