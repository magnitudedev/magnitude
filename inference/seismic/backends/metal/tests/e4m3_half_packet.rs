//! Direct raw-half-lane verification of Metal `HalfPacket<E4M3Codes, E8M0Scale>::values_half4`
//! bypassing GEMM accumulation: checks all 256 E4M3 codes (with mixed neighboring lanes) across
//! fast-path and boundary E8M0 scales, verifying exact FP16 bits (including signed zero) and NaN
//! classification against an independent IEEE-754 reference.
#![cfg(target_os = "macos")]

use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResourceOptions, MTLSize,
};
use seismic_lang::registry::f16_bits;
use seismic_lang::source::{expand_includes_with_library, NativeAssetFile};
use seismic_native_library::NATIVE_LIBRARY;

fn ref_e4m3(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (code >> 3) & 0x0f;
    let mant = code & 0x07;
    if exp == 0x0f && mant == 0x07 {
        f32::NAN
    } else if exp == 0 {
        sign * f32::from(mant) * 2f32.powi(-9)
    } else {
        sign * (1.0 + f32::from(mant) / 8.0) * 2f32.powi(i32::from(exp) - 7)
    }
}

fn ref_e8m0(scale: u8) -> f32 {
    if scale == 255 {
        f32::NAN
    } else if scale == 0 {
        // Metal F32 arithmetic flushes F32 subnormals (2^-127 -> 0.0f) in E8M0Scale::value(0).
        0.0f32
    } else {
        f32::from_bits(u32::from(scale) << 23)
    }
}

fn is_f16_nan(bits: u16) -> bool {
    (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0
}

#[test]
fn mxfp8_half_packet_raw_lanes_match_reference_on_boundaries_and_signed_zeros() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        return;
    };
    let shader = r#"
#include <seismic/packets.h>

typedef packets::Packet<packets::detail::Planes<8, 0>, packets::detail::E4M3Codes,
    packets::detail::Direct<packets::detail::E8M0Scale, 32u, false, 32u, 0>,
    packets::detail::Forms<false, 0u, 0u, 0u, false, false, false, 0u, false>> Mxfp8Packet;
typedef packets::HalfPacket<Mxfp8Packet> HP;

kernel void decode_raw_mxfp8(
    device const uint4 *code_packets [[buffer(0)]],
    device const uint *scales [[buffer(1)]],
    device ushort *out_bits [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    typename HP::half_packet hp;
    hp.codes = code_packets[gid];
    hp.e8m0 = scales[gid];
    half4 lo0, hi0, lo1, hi1;
    HP::values_half4(hp, 0u, lo0, hi0);
    HP::values_half4(hp, 1u, lo1, hi1);
    device ushort4 *dst = reinterpret_cast<device ushort4 *>(out_bits + gid * 16u);
    dst[0] = as_type<ushort4>(lo0);
    dst[1] = as_type<ushort4>(hi0);
    dst[2] = as_type<ushort4>(lo1);
    dst[3] = as_type<ushort4>(hi1);
}
"#;
    let asset = NativeAssetFile {
        path: std::path::PathBuf::from("e4m3_half_packet.metal"),
        text: shader.to_owned(),
    };
    let (body, _, _) =
        expand_includes_with_library(&asset, "h", &[], NATIVE_LIBRARY)
            .expect("expand <seismic/packets.h>");
    let preamble = r#"#include <metal_stdlib>
using namespace metal;
#define SEISMIC_GRID_SIGNS_NONE 0
#define SEISMIC_GRID_SIGNS_PARITY_PLUS7 1
#define SEISMIC_GRID_SIGNS_EXPLICIT8 2
#define SEISMIC_CODES_UNSIGNED 1
#define SEISMIC_CODES_OFFSET 2
#define SEISMIC_CODES_ODD 3
#define SEISMIC_CODES_TWOS 4
#define SEISMIC_CODES_TABLE 5
#define SEISMIC_CODES_E4M3 6
#define SEISMIC_CODES_GRID 7
#define SEISMIC_SCALE_F16 1
#define SEISMIC_SCALE_BF16 2
#define SEISMIC_SCALE_F32 3
#define SEISMIC_SCALE_E8M0 4
#define SEISMIC_SCALE_UE4M3 5
#define SEISMIC_COEFF_DIRECT 1
#define SEISMIC_COEFF_HIER 2
#define SEISMIC_BIAS_KIND_MINIMUM 1
#define SEISMIC_BIAS_KIND_SIGNED 2
"#;
    let expanded = format!("{preamble}{body}");

    let options = MTLCompileOptions::new();
    options.setMathMode(MTLMathMode::Safe);
    options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(&expanded), Some(&options))
        .expect("compile raw mxfp8 half-packet Metal shader");
    let func = library
        .newFunctionWithName(&NSString::from_str("decode_raw_mxfp8"))
        .expect("decode_raw_mxfp8 function");
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&func)
        .expect("pipeline");

    // Fast-path boundaries (105, 134), adjacent fallback boundaries (104, 135),
    // gradual underflow (112: 0x01 * 2^-15 = 2^-24), unit (127), extremes (0, 254, 255).
    let scales: &[u8] = &[0, 104, 105, 112, 127, 134, 135, 254, 255];
    // Two orderings of all 256 codes (16 packets of 16 bytes each):
    // 1) sequential 0..255, 2) mixed neighboring lanes (bijection (i * 73 + 19) & 0xff).
    let mut code_packets: Vec<[u8; 16]> = Vec::new();
    let mut packet_scales: Vec<u32> = Vec::new();
    for &scale in scales {
        for ordering in 0..2u32 {
            for pkt in 0..16u32 {
                let mut bytes = [0u8; 16];
                for lane in 0..16u32 {
                    let idx = pkt * 16 + lane;
                    bytes[lane as usize] = if ordering == 0 {
                        idx as u8
                    } else {
                        ((idx * 73 + 19) & 0xff) as u8
                    };
                }
                code_packets.push(bytes);
                packet_scales.push(u32::from(scale));
            }
        }
    }

    let count = code_packets.len();
    let code_bytes: Vec<u8> = code_packets.iter().flat_map(|p| *p).collect();
    let scale_bytes: Vec<u8> = packet_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let opts = MTLResourceOptions::StorageModeShared;
    let code_buf = unsafe {
        device
            .newBufferWithBytes_length_options(
                std::ptr::NonNull::new(code_bytes.as_ptr() as *mut _).unwrap(),
                code_bytes.len(),
                opts,
            )
            .unwrap()
    };
    let scale_buf = unsafe {
        device
            .newBufferWithBytes_length_options(
                std::ptr::NonNull::new(scale_bytes.as_ptr() as *mut _).unwrap(),
                scale_bytes.len(),
                opts,
            )
            .unwrap()
    };
    let out_buf = device.newBufferWithLength_options(count * 16 * 2, opts).unwrap();

    let queue = device.newCommandQueue().unwrap();
    let cmd = queue.commandBuffer().unwrap();
    let enc = cmd.computeCommandEncoder().unwrap();
    enc.setComputePipelineState(&pipeline);
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&code_buf), 0, 0);
        enc.setBuffer_offset_atIndex(Some(&scale_buf), 0, 1);
        enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 2);
    }
    enc.dispatchThreads_threadsPerThreadgroup(
        MTLSize { width: count, height: 1, depth: 1 },
        MTLSize { width: 1, height: 1, depth: 1 },
    );
    enc.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    assert!(cmd.error().is_none(), "{:?}", cmd.error());

    let actual = unsafe {
        std::slice::from_raw_parts(out_buf.contents().as_ptr() as *const u16, count * 16)
    };
    for (p, (&codes, &scale_u32)) in code_packets.iter().zip(packet_scales.iter()).enumerate() {
        let scale = scale_u32 as u8;
        let s = ref_e8m0(scale);
        for (lane, &code) in codes.iter().enumerate() {
            let got = actual[p * 16 + lane];
            let expected_f32 = ref_e4m3(code) * s;
            if expected_f32.is_nan() {
                assert!(
                    is_f16_nan(got),
                    "scale={scale} code=0x{code:02x} lane={lane}: expected NaN, got 0x{got:04x}"
                );
            } else {
                let want = f16_bits(expected_f32);
                assert_eq!(
                    got, want,
                    "scale={scale} code=0x{code:02x} lane={lane}: got 0x{got:04x}, expected 0x{want:04x} (f32={expected_f32})"
                );
            }
        }
    }
}
