//! Single-authority `OperandFormat`, `BlockPlaneLayout`, and generic plane-driven
//! block decoder (`decode_block_from_planes`).
//!
//! Every format is resolved through `seismic-lang::registry` and `magnitude-ggml::Encoding`
//! with exact physical block geometry — never fabricating `1 elem / 1 byte` for packed
//! or external formats.

use magnitude_ggml::reference::{bf16_to_f32, e4m3_to_f32, e8m0_to_f32, f16_to_f32, ue4m3_to_f32_half};
use magnitude_ggml::tables::KVALUES_MXFP4;
use magnitude_ggml::Encoding;
use seismic_lang::ids::RepresentationId;
use seismic_lang::registry::{
    CodeInterpretation, FloatCodeFormat, PackedPacketLayout, PlaneEncoding, PlaneInfo,
    RepresentationKind,
};
use seismic_lang::types::DType;

/// Bit-lane ordering inside a packed code plane (`Q4_K`, `Q3_K`, `Q5_K`, `Q6_K`,
/// `Q2_K`, `NVFP4`, `MXFP8`, `Q8_0`, `K8V4`).
///
/// One plane descriptor drives both bit-exact generic decoding (`decode_block_from_planes`)
/// and vectorized SWAR / native codegen in `seismic-codegen`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum NibbleOrder {
    /// Adjacent elements occupy consecutive bit fields of consecutive bytes.
    Sequential,
    /// GGML split-slice layout: `lanes_per_byte = 8 / bit_width` slices of `half_elems`
    /// elements share the same `half_elems` bytes (e.g. `NVFP4`: 4-bit `half_elems = 8`;
    /// `Q4_K`/`Q5_K`: 4-bit `half_elems = 32`; `Q6_K` `ql`: 4-bit `half_elems = 64`;
    /// `Q2_K`/`Q3_K` `qs` & `Q6_K` `qh`: 2-bit `half_elems = 32`;
    /// `Q3_K` `hmask` & `Q5_K` `qh`: 1-bit `half_elems = 32`).
    SplitHalves { half_elems: u16 },
    /// Offline Marlin-interleaved 128-bit nibble layout for zero-shuffle `v4.u32` SWAR.
    Interleaved128,
}

/// How the combined integer code `low | (high << low_bits_width)` maps to `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum CodeSemantics {
    /// Unsigned integer code `0..(1 << bits)`.
    Unsigned,
    /// Unsigned integer code minus a constant offset (e.g. `Q3_K`: 4, `Q6_K`: 32, `Q4_0`: 8).
    Offset(i16),
    /// Two's-complement signed 8-bit integer (`Q8_0`, `q8g32s`).
    SignedI8,
    /// Odd integer code `2 * (raw - k) + 1` (e.g. `q1g128`: `Odd(1)` -> `-1` / `+1`).
    Odd(i16),
    /// Lookup codebook table `table[raw]` (e.g. `iq4g32s`, `iq4xs`: `KVALUES_IQ4NL`).
    Table(&'static [i8]),
    /// Vector-quantized grid entry coding `GRID_VALUES` elements (`iq2xs`, `iq3xxs`, `iq1s`, etc.).
    Grid {
        grid: &'static seismic_lang::registry::GridCodes,
        entry_bits: u8,
    },
    /// OCP / GGML 4-bit E2M1 minifloat (`NVFP4`, `MXFP4`).
    FloatE2M1,
    /// OCP 8-bit E4M3 minifloat (`MXFP8`).
    FloatE4M3,
}

/// How local sub-block scale/min codes in a registry hierarchical `coefficients` plane decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum CoeffSemantics {
    /// Unsigned integer code `0..(1 << bits)`.
    Unsigned,
    /// Unsigned integer code minus a constant offset (e.g. `q3k`, `iq4xs`: 32).
    Offset(i16),
    /// Two's-complement signed 8-bit integer (e.g. `q6k`).
    SignedI8,
    /// Odd integer code `2 * (raw - k) + 1` (e.g. `iq2xs`, `iq3s`: `Odd(0)` -> `2s + 1`).
    Odd(i16),
    /// Signed-local encoding (`LocalBias::Signed`, e.g. `iq1s`): low `scale_bits`
    /// carry an `Odd(odd_offset)` scale code and the top bit carries the bias sign.
    SignedLocalOdd { scale_bits: u8, odd_offset: i16 },
}

/// Sign applied to a stored direct bias field (`scale * code + bias` vs `scale * code - bias`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum BiasSign {
    Add,
    Sub,
}

/// Typed physical location and sign of a direct per-group bias field.
///
/// Pairing `offset` and `sign` inside `Option<BiasField>` eliminates the
/// illegal `(bias_offset: None, add_bias: true)` state and prevents callers
/// from confusing bias presence with bias sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct BiasField {
    pub offset: u16,
    pub sign: BiasSign,
}

/// How each sub-block's `(scale, bias)` pair is decoded from raw block bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum ScaleLayout {
    /// Single `f16` scale per block, plus optional `f16` bias (e.g. `Q4_1`/`K8V4`).
    DirectF16 {
        scale_offset: u16,
        bias_offset: Option<BiasField>,
    },
    /// Direct `bf16` scale per group, plus optional `bf16` bias (e.g. `q4g64`).
    DirectBf16 {
        scale_offset: u16,
        bias_offset: Option<BiasField>,
    },
    /// Direct `f32` scale per group, plus optional `f32` bias (e.g. `q8g32`, `fp8g128`).
    DirectF32 {
        scale_offset: u16,
        bias_offset: Option<BiasField>,
    },
    /// One `UE4M3` scale byte per sub-block (`NVFP4`: 4 bytes at offset 0, 16 elems/group).
    DirectUe4m3 { offset: u16 },
    /// One `E8M0` scale byte per sub-block (`MXFP8`: 1 byte at offset 0, 32 elems/group).
    DirectE8m0 { offset: u16 },
    /// `Q2_K`: `f16` super-scale `d` + `f16` super-min `dmin` + 16 packed 4-bit `(scale, min)` bytes.
    SuperF16Packed4ScaleMin {
        d_offset: u16,
        dmin_offset: u16,
        scales_offset: u16,
    },
    /// `Q4_K` / `Q5_K`: `f16` super-scale `d` + `f16` super-min `dmin` + 12 packed 6-bit `(scale, min)` bytes.
    SuperF16Packed6ScaleMin {
        d_offset: u16,
        dmin_offset: u16,
        scales_offset: u16,
    },
    /// `Q3_K`: `f16` super-scale `d` + 12 packed 6-bit offset-32 scale bytes (16 sub-blocks).
    SuperF16Packed6Offset32 {
        d_offset: u16,
        scales_offset: u16,
    },
    /// `Q6_K`: `f16` super-scale `d` + 16 signed `i8` sub-scales.
    SuperF16SignedI8 {
        d_offset: u16,
        scales_offset: u16,
    },
    /// Generic registry-derived hierarchical scale plane (`coefficients` + `scale_factor`
    /// + optional `bias_factor`), shared by all resident K-quant and IQ representations
    /// (`q4k@*`, `q5k@*`, `q6k@*`, `q3k@*`, `q2k@*`, `iq4xs@*`, `iq2xs@*`, `iq2xxs@*`,
    /// `iq2s@*`, `iq1m@*`, `iq1s@*`, `iq3xxs@*`, `iq3s@*`, etc.).
    HierarchicalPacked {
        scale_factor_offset: u16,
        bias_factor_offset: Option<u16>,
        factor_is_f32: bool,
        /// Exact power-of-two scaling `2^factor_exponent` on the super-block factor
        /// (e.g. `-3` for `IQ2_XXS`, `IQ2_S`, `IQ1_M`; `0` for K-quants, `IQ2_XS`,
        /// `IQ1_S`, `IQ3_XXS`, `IQ3_S`).
        factor_exponent: i8,
        coeff_offset: u16,
        coeff_bits: u8,
        coeff_fields: u8,
        coeff_semantics: CoeffSemantics,
        subtract_bias: bool,
        /// Optional signed-local bias exponent `2^(factor_exponent + signed_bias_exponent)`
        /// applied to the sign-flipped local scale code (e.g. `Some(-3)` for `IQ1_S`,
        /// producing `±d * (2s + 1) * 1/8` from the top sign bit of `SignedLocalOdd`).
        signed_bias_exponent: Option<i8>,
    },
}

/// Complete physical bit-plane descriptor for a quantized block.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct BlockPlaneLayout {
    pub low_bits_offset: u16,
    pub low_bits_width: u8,
    pub high_bits_offset: Option<u16>,
    pub high_bits_width: u8,
    pub high_bits_order: NibbleOrder,
    pub scale_offset: Option<u16>,
    pub scale_bits: u8,
    pub min_offset: Option<u16>,
    pub min_bits: u8,
    pub nibble_order: NibbleOrder,
    pub group_elems: u16,
    pub code_semantics: CodeSemantics,
    pub scale_layout: ScaleLayout,
}

impl BlockPlaneLayout {
    /// True iff this interleaved block layout proves 16-byte alignment for 128-bit
    /// `ld.global.v4.u32` code loads (`low_bits_offset % 16 == 0 && bytes_per_block % 16 == 0`).
    pub const fn is_16b_aligned_block(&self, bytes_per_block: u32) -> bool {
        self.low_bits_offset % 16 == 0 && bytes_per_block % 16 == 0
    }

    /// Single-authority proof that every stored code in this block layout maps
    /// losslessly to a signed 8-bit integer (`i8`), returning the integer
    /// `code_multiplier` folded into the group scale:
    ///
    /// - `SignedI8` (`Q8_0` / `q8g32s`): `Some(1)` (identity `i8`)
    /// - `Unsigned` (`Q4_K` / `Q5_K` / `q4g32a`, `1..=7` bits): `Some(1)` (`0..=127` fits `i8`; min/offset folded via `x_sum`)
    /// - `Offset(bias)` (`Q4_0` / `Q6_K` / `Q3_K` / `q4g32s` / `q6g16s`): `Some(1)` when `[-bias, (1 << bits) - 1 - bias] ⊆ [-128, 127]`
    /// - `FloatE2M1` (`NVFP4` / `MXFP4`): `Some(2)` (`2 × E2M1 -> {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}`, `0.5` folded into group scale)
    pub const fn exact_signed_i8_multiplier(&self) -> Option<u8> {
        let total_bits = self.low_bits_width.saturating_add(self.high_bits_width);
        match self.code_semantics {
            CodeSemantics::SignedI8 => Some(1),
            CodeSemantics::Unsigned => {
                if total_bits > 0 && total_bits <= 7 {
                    Some(1)
                } else {
                    None
                }
            }
            CodeSemantics::Offset(bias) => {
                if total_bits > 0 && total_bits <= 8 {
                    let max_code = (1i32 << total_bits) - 1;
                    let lo = -(bias as i32);
                    let hi = max_code - (bias as i32);
                    if lo >= i8::MIN as i32 && hi <= i8::MAX as i32 {
                        Some(1)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            CodeSemantics::FloatE2M1 => Some(2),
            CodeSemantics::Odd(_)
            | CodeSemantics::Table(_)
            | CodeSemantics::Grid { .. }
            | CodeSemantics::FloatE4M3 => None,
        }
    }
}

/// Single-authority reference to a stored tensor format.
///
/// Private fields enforce that `(repr, kind, ggml, planes)` are always resolved
/// together through canonical constructors — pairing `F32` with `Q4_K` is
/// unrepresentable by construction.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct OperandFormat {
    repr: RepresentationId,
    name: &'static str,
    kind: RepresentationKind,
    ggml: Option<Encoding>,
    elems_per_block: u32,
    bytes_per_block: u32,
    planes: Option<BlockPlaneLayout>,
}

/// Canonicalize user/GGUF format aliases onto `seismic-lang::registry` names.
fn canonical_registry_name(name: &str) -> &str {
    match name {
        "q8_0" => "gguf_q8_0",
        "q4_k" => "gguf_q4_k",
        "q3_k" => "gguf_q3_k",
        "q5_k" => "gguf_q5_k",
        "q6_k" => "gguf_q6_k",
        "q2_k" => "gguf_q2_k",
        "q4_0" => "gguf_q4_0",
        "q4_1" => "gguf_q4_1",
        "q5_0" => "gguf_q5_0",
        "q5_1" => "gguf_q5_1",
        "nvfp4" => "gguf_nvfp4",
        "mxfp4" => "gguf_mxfp4",
        // K8V4 uses 4-bit unsigned + f16 scale/min for the V cache plane (identical to q4g32 / Q4_1).
        "k8v4" => "q4g32",
        other => other,
    }
}

/// Structural classification of a `PackedPacketLayout`'s planes by ABI position
/// and `PlaneEncoding` (zero string plane-name matching).
enum PacketScalePlanes<'a> {
    BlockFloat(&'a PlaneInfo),
    Direct {
        scale: &'a PlaneInfo,
        bias: Option<&'a PlaneInfo>,
    },
    Hierarchical {
        coeffs: &'a PlaneInfo,
        scale_factor: &'a PlaneInfo,
        bias_factor: Option<&'a PlaneInfo>,
    },
}

/// Classify a registry `PackedPacketLayout` into `(code_plane, scale_planes)`
/// purely from canonical ABI plane order and typed `PlaneEncoding`s.
fn classify_packet_planes(packet: &PackedPacketLayout) -> Option<(&PlaneInfo, PacketScalePlanes<'_>)> {
    let (code_plane, rest) = packet.planes.split_first()?;
    let scale_planes = match rest {
        [scales]
            if matches!(
                scales.encoding,
                PlaneEncoding::FloatCode {
                    format: FloatCodeFormat::UE4M3 | FloatCodeFormat::E8M0
                }
            ) =>
        {
            PacketScalePlanes::BlockFloat(scales)
        }
        [scale] if matches!(scale.encoding, PlaneEncoding::Dense(_)) => {
            PacketScalePlanes::Direct { scale, bias: None }
        }
        [scale, bias]
            if matches!(scale.encoding, PlaneEncoding::Dense(_))
                && matches!(bias.encoding, PlaneEncoding::Dense(_)) =>
        {
            PacketScalePlanes::Direct {
                scale,
                bias: Some(bias),
            }
        }
        [coeffs, scale_factor]
            if matches!(
                coeffs.encoding,
                PlaneEncoding::Packed { .. } | PlaneEncoding::SignedLocal { .. }
            ) && matches!(scale_factor.encoding, PlaneEncoding::Dense(_)) =>
        {
            PacketScalePlanes::Hierarchical {
                coeffs,
                scale_factor,
                bias_factor: None,
            }
        }
        [coeffs, scale_factor, bias_factor]
            if matches!(
                coeffs.encoding,
                PlaneEncoding::Packed { .. } | PlaneEncoding::SignedLocal { .. }
            ) && matches!(scale_factor.encoding, PlaneEncoding::Dense(_))
                && matches!(bias_factor.encoding, PlaneEncoding::Dense(_)) =>
        {
            PacketScalePlanes::Hierarchical {
                coeffs,
                scale_factor,
                bias_factor: Some(bias_factor),
            }
        }
        _ => return None,
    };
    Some((code_plane, scale_planes))
}

/// Derive a physical `BlockPlaneLayout` directly from a registry
/// `PackedPacketLayout` (shared by both `RepresentationKind::Packed` and
/// `RepresentationKind::PackedRows`, including `q4g64`, `nvfp4g16*`,
/// `nvfp4g16*@mma16`, `q4k@mma16`, `q5k@mma16`, `q6k@mma16`, `q3k@mma16`,
/// `q2k@mma16`, `q8g32s@mma16`, `mxfp8g32@mma16`, `mxfp4g32`, `fp8g128`, etc.)
/// with zero format-name or plane-name string matching.
fn derive_planes_from_packet(
    packet: &PackedPacketLayout,
    decode_axes: Option<&seismic_lang::registry::DecodeAxes>,
) -> Option<BlockPlaneLayout> {
    let (code_plane, scale_planes) = classify_packet_planes(packet)?;
    let low_bits_offset = u16::try_from(code_plane.offset).ok()?;
    let (low_bits_width, code_semantics) = match &code_plane.encoding {
        PlaneEncoding::FloatCode {
            format: FloatCodeFormat::E2M1,
        } => (4u8, CodeSemantics::FloatE2M1),
        PlaneEncoding::FloatCode {
            format: FloatCodeFormat::E4M3,
        } => (8u8, CodeSemantics::FloatE4M3),
        PlaneEncoding::Packed {
            bits,
            interpretation,
        } => {
            let width = u8::try_from(*bits).ok()?;
            let sem = match interpretation {
                CodeInterpretation::Unsigned => CodeSemantics::Unsigned,
                CodeInterpretation::Offset(off) => {
                    CodeSemantics::Offset(i16::try_from(*off).ok()?)
                }
                CodeInterpretation::TwosComplement if *bits == 8 => CodeSemantics::SignedI8,
                CodeInterpretation::Odd(k) => CodeSemantics::Odd(i16::try_from(*k).ok()?),
                CodeInterpretation::Table(cb) => CodeSemantics::Table(cb.values),
                _ => return None,
            };
            (width, sem)
        }
        PlaneEncoding::Grid(grid) => {
            let entry_bits = u8::try_from(grid.entry_bits).ok()?;
            let width = u8::try_from(
                grid.entry_bits
                    .div_ceil(seismic_lang::registry::GRID_VALUES),
            )
            .ok()?;
            (width, CodeSemantics::Grid { grid, entry_bits })
        }
        _ => return None,
    };

    match scale_planes {
        // 1. Block-float scale plane (UE4M3 or E8M0).
        PacketScalePlanes::BlockFloat(scales) => {
            let scale_offset = u16::try_from(scales.offset).ok()?;
            let scale_bits = u8::try_from(scales.entry_bits).ok()?;
            let group_elems = u16::try_from(scales.group).ok()?;
            let scale_layout = match scales.encoding {
                PlaneEncoding::FloatCode {
                    format: FloatCodeFormat::UE4M3,
                } => ScaleLayout::DirectUe4m3 {
                    offset: scale_offset,
                },
                PlaneEncoding::FloatCode {
                    format: FloatCodeFormat::E8M0,
                } => ScaleLayout::DirectE8m0 {
                    offset: scale_offset,
                },
                _ => unreachable!(),
            };
            Some(BlockPlaneLayout {
                low_bits_offset,
                low_bits_width,
                high_bits_offset: None,
                high_bits_width: 0,
                high_bits_order: NibbleOrder::Sequential,
                scale_offset: Some(scale_offset),
                scale_bits,
                min_offset: None,
                min_bits: 0,
                nibble_order: NibbleOrder::Sequential,
                group_elems,
                code_semantics,
                scale_layout,
            })
        }

        // 2. Direct stored dense scale plane (F16 / BF16 / F32) + optional bias plane.
        PacketScalePlanes::Direct {
            scale: scales,
            bias: bias_plane,
        } => {
            let PlaneEncoding::Dense(scale_dtype) = scales.encoding else {
                unreachable!();
            };
            let scale_offset = u16::try_from(scales.offset).ok()?;
            let scale_bits = u8::try_from(scales.entry_bits).ok()?;
            let group_elems = u16::try_from(scales.group).ok()?;
            let (bias_field, min_offset, min_bits) = match bias_plane {
                Some(b) => {
                    let off = u16::try_from(b.offset).ok()?;
                    (
                        Some(BiasField {
                            offset: off,
                            sign: BiasSign::Add,
                        }),
                        Some(off),
                        u8::try_from(b.entry_bits).ok()?,
                    )
                }
                None => (None, None, 0),
            };
            let scale_layout = match scale_dtype {
                DType::F16 => ScaleLayout::DirectF16 {
                    scale_offset,
                    bias_offset: bias_field,
                },
                DType::BF16 => ScaleLayout::DirectBf16 {
                    scale_offset,
                    bias_offset: bias_field,
                },
                DType::F32 => ScaleLayout::DirectF32 {
                    scale_offset,
                    bias_offset: bias_field,
                },
                _ => return None,
            };
            Some(BlockPlaneLayout {
                low_bits_offset,
                low_bits_width,
                high_bits_offset: None,
                high_bits_width: 0,
                high_bits_order: NibbleOrder::Sequential,
                scale_offset: Some(scale_offset),
                scale_bits,
                min_offset,
                min_bits,
                nibble_order: NibbleOrder::Sequential,
                group_elems,
                code_semantics,
                scale_layout,
            })
        }

        // 3. Hierarchical scale planes (`coefficients` + `scale_factor` + optional `bias_factor`),
        //    shared by all resident K-quant and IQ representations (`q4k@*`, `q5k@*`, `q6k@*`,
        //    `q3k@*`, `q2k@*`, `iq4xs@*`, `iq2xs@*`, `iq1s@*`, etc.).
        PacketScalePlanes::Hierarchical {
            coeffs,
            scale_factor,
            bias_factor,
        } => {
            let PlaneEncoding::Dense(factor_dtype) = scale_factor.encoding else {
                unreachable!();
            };
            let factor_is_f32 = match factor_dtype {
                DType::F16 => false,
                DType::F32 => true,
                _ => return None,
            };
            let scale_factor_offset = u16::try_from(scale_factor.offset).ok()?;
            let bias_factor_offset = match bias_factor {
                Some(bf) => Some(u16::try_from(bf.offset).ok()?),
                None => None,
            };
            let coeff_offset = u16::try_from(coeffs.offset).ok()?;
            let coeff_fields = u8::try_from(coeffs.fields).ok()?;
            let group_elems = u16::try_from(coeffs.group).ok()?;
            let (coeff_bits, coeff_semantics) = match &coeffs.encoding {
                PlaneEncoding::Packed {
                    bits,
                    interpretation,
                } => {
                    let cbits = u8::try_from(*bits).ok()?;
                    let sem = match interpretation {
                        CodeInterpretation::Unsigned => CoeffSemantics::Unsigned,
                        CodeInterpretation::Offset(off) => {
                            CoeffSemantics::Offset(i16::try_from(*off).ok()?)
                        }
                        CodeInterpretation::TwosComplement if *bits == 8 => {
                            CoeffSemantics::SignedI8
                        }
                        CodeInterpretation::Odd(k) => {
                            CoeffSemantics::Odd(i16::try_from(*k).ok()?)
                        }
                        _ => return None,
                    };
                    (cbits, sem)
                }
                PlaneEncoding::SignedLocal {
                    scale_bits,
                    interpretation,
                } => {
                    let sbits = u8::try_from(*scale_bits).ok()?;
                    let odd_offset = match interpretation {
                        CodeInterpretation::Odd(k) => i16::try_from(*k).ok()?,
                        _ => return None,
                    };
                    let cbits = u8::try_from(coeffs.entry_bits).ok()?;
                    (
                        cbits,
                        CoeffSemantics::SignedLocalOdd {
                            scale_bits: sbits,
                            odd_offset,
                        },
                    )
                }
                _ => unreachable!(),
            };
            let min_bits = if bias_factor_offset.is_some() {
                coeff_bits
            } else {
                0
            };
            let (factor_exponent, signed_bias_exponent, subtract_bias) =
                match decode_axes.map(|a| &a.coding) {
                    Some(seismic_lang::registry::CodingAxes::Hierarchical {
                        exponent,
                        locals,
                        ..
                    }) => {
                        let fe = i8::try_from(*exponent).ok()?;
                        let (sbe, sub) = match locals.bias() {
                            Some(seismic_lang::registry::LocalBias::Signed { exponent: be }) => {
                                (Some(i8::try_from(be).ok()?), false)
                            }
                            Some(seismic_lang::registry::LocalBias::Minimum(sign)) => {
                                (None, sign == seismic_lang::registry::MinimumSign::Subtract)
                            }
                            None => (None, false),
                        };
                        (fe, sbe, sub)
                    }
                    _ => (0, None, bias_factor_offset.is_some()),
                };
            Some(BlockPlaneLayout {
                low_bits_offset,
                low_bits_width,
                high_bits_offset: None,
                high_bits_width: 0,
                high_bits_order: NibbleOrder::Sequential,
                scale_offset: Some(coeff_offset),
                scale_bits: coeff_bits,
                min_offset: bias_factor_offset,
                min_bits,
                nibble_order: NibbleOrder::Sequential,
                group_elems,
                code_semantics,
                scale_layout: ScaleLayout::HierarchicalPacked {
                    scale_factor_offset,
                    bias_factor_offset,
                    factor_is_f32,
                    factor_exponent,
                    coeff_offset,
                    coeff_bits,
                    coeff_fields,
                    coeff_semantics,
                    subtract_bias,
                    signed_bias_exponent,
                },
            })
        }
    }
}

#[cfg(test)]
mod plane_role_tests {
    use super::*;

    #[test]
    fn derive_planes_from_packet_ignores_plane_name_strings() {
        for name in ["nvfp4g16a4", "q4g32", "q4k@mma16"] {
            let fmt = OperandFormat::from_registry_name(name).expect("registered format");
            let packet = match fmt.kind() {
                RepresentationKind::Packed(p) => p.clone(),
                RepresentationKind::PackedRows(r) => r.packet.clone(),
                other => panic!("expected packed/rows for {name}, got {other:?}"),
            };
            let axes = seismic_lang::registry::coding_axes(fmt.repr());
            let baseline = derive_planes_from_packet(&packet, axes.as_ref())
                .unwrap_or_else(|| panic!("baseline derivation failed for {name}"));
            let mut renamed = packet;
            for plane in &mut renamed.planes {
                plane.name = "renamed_plane";
            }
            let derived = derive_planes_from_packet(&renamed, axes.as_ref())
                .unwrap_or_else(|| panic!("derivation must not depend on plane names for {name}"));
            assert_eq!(derived, baseline);
        }
    }
}

/// Resolve the matching `ggml::Encoding` and `BlockPlaneLayout` for a canonical
/// `seismic-lang` representation name and its registry `RepresentationKind`.
///
/// Single-owner authority split:
/// - `RepresentationKind::Packed` / `RepresentationKind::PackedRows`: plane layouts
///   are ALWAYS derived from `seismic-lang::registry` via [`derive_planes_from_packet`]
///   (zero hardcoded or shadowed overrides).
/// - `RepresentationKind::External`: GGUF wire layouts only.
/// - `RepresentationKind::Dense`: scalar dense encoding only.
fn resolve_ggml_and_planes(
    repr: RepresentationId,
    canonical_name: &str,
    kind: &RepresentationKind,
) -> (Option<Encoding>, Option<BlockPlaneLayout>) {
    match kind {
        RepresentationKind::Dense(dtype) => {
            let ggml = match dtype {
                DType::F32 => Some(Encoding::F32),
                DType::F16 => Some(Encoding::F16),
                DType::BF16 => Some(Encoding::BF16),
                DType::I32 => Some(Encoding::I32),
                _ => None,
            };
            (ggml, None)
        }
        RepresentationKind::Packed(packet) => {
            let axes = seismic_lang::registry::coding_axes(repr);
            (None, derive_planes_from_packet(packet, axes.as_ref()))
        }
        RepresentationKind::PackedRows(rows) => {
            let axes = seismic_lang::registry::coding_axes(repr);
            (None, derive_planes_from_packet(&rows.packet, axes.as_ref()))
        }
        RepresentationKind::External(_) => match canonical_name {
            "gguf_nvfp4" => (
                Some(Encoding::Nvfp4),
                Some(BlockPlaneLayout {
                    low_bits_offset: 4,
                    low_bits_width: 4,
                    high_bits_offset: None,
                    high_bits_width: 0,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(0),
                    scale_bits: 8,
                    min_offset: None,
                    min_bits: 0,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 8 },
                    group_elems: 16,
                    code_semantics: CodeSemantics::FloatE2M1,
                    scale_layout: ScaleLayout::DirectUe4m3 { offset: 0 },
                }),
            ),
            "gguf_mxfp4" => (
                Some(Encoding::Mxfp4),
                Some(BlockPlaneLayout {
                    low_bits_offset: 1,
                    low_bits_width: 4,
                    high_bits_offset: None,
                    high_bits_width: 0,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(0),
                    scale_bits: 8,
                    min_offset: None,
                    min_bits: 0,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 16 },
                    group_elems: 32,
                    code_semantics: CodeSemantics::FloatE2M1,
                    scale_layout: ScaleLayout::DirectE8m0 { offset: 0 },
                }),
            ),
            "gguf_q8_0" => (
                Some(Encoding::Q8_0),
                Some(BlockPlaneLayout {
                    low_bits_offset: 2,
                    low_bits_width: 8,
                    high_bits_offset: None,
                    high_bits_width: 0,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(0),
                    scale_bits: 16,
                    min_offset: None,
                    min_bits: 0,
                    nibble_order: NibbleOrder::Sequential,
                    group_elems: 32,
                    code_semantics: CodeSemantics::SignedI8,
                    scale_layout: ScaleLayout::DirectF16 {
                        scale_offset: 0,
                        bias_offset: None,
                    },
                }),
            ),
            "gguf_q4_k" => (
                Some(Encoding::Q4K),
                Some(BlockPlaneLayout {
                    low_bits_offset: 16,
                    low_bits_width: 4,
                    high_bits_offset: None,
                    high_bits_width: 0,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(4),
                    scale_bits: 6,
                    min_offset: Some(2),
                    min_bits: 6,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 32 },
                    group_elems: 32,
                    code_semantics: CodeSemantics::Unsigned,
                    scale_layout: ScaleLayout::SuperF16Packed6ScaleMin {
                        d_offset: 0,
                        dmin_offset: 2,
                        scales_offset: 4,
                    },
                }),
            ),
            "gguf_q5_k" => (
                Some(Encoding::Q5K),
                Some(BlockPlaneLayout {
                    low_bits_offset: 48,
                    low_bits_width: 4,
                    high_bits_offset: Some(16),
                    high_bits_width: 1,
                    high_bits_order: NibbleOrder::SplitHalves { half_elems: 32 },
                    scale_offset: Some(4),
                    scale_bits: 6,
                    min_offset: Some(2),
                    min_bits: 6,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 32 },
                    group_elems: 32,
                    code_semantics: CodeSemantics::Unsigned,
                    scale_layout: ScaleLayout::SuperF16Packed6ScaleMin {
                        d_offset: 0,
                        dmin_offset: 2,
                        scales_offset: 4,
                    },
                }),
            ),
            "gguf_q3_k" => (
                Some(Encoding::Q3K),
                Some(BlockPlaneLayout {
                    low_bits_offset: 32,
                    low_bits_width: 2,
                    high_bits_offset: Some(0),
                    high_bits_width: 1,
                    high_bits_order: NibbleOrder::SplitHalves { half_elems: 32 },
                    scale_offset: Some(96),
                    scale_bits: 6,
                    min_offset: None,
                    min_bits: 0,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 32 },
                    group_elems: 16,
                    code_semantics: CodeSemantics::Offset(4),
                    scale_layout: ScaleLayout::SuperF16Packed6Offset32 {
                        d_offset: 108,
                        scales_offset: 96,
                    },
                }),
            ),
            "gguf_q6_k" => (
                Some(Encoding::Q6K),
                Some(BlockPlaneLayout {
                    low_bits_offset: 0,
                    low_bits_width: 4,
                    high_bits_offset: Some(128),
                    high_bits_width: 2,
                    high_bits_order: NibbleOrder::SplitHalves { half_elems: 32 },
                    scale_offset: Some(192),
                    scale_bits: 8,
                    min_offset: None,
                    min_bits: 0,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 64 },
                    group_elems: 16,
                    code_semantics: CodeSemantics::Offset(32),
                    scale_layout: ScaleLayout::SuperF16SignedI8 {
                        d_offset: 208,
                        scales_offset: 192,
                    },
                }),
            ),
            "gguf_q2_k" => (
                Some(Encoding::Q2K),
                Some(BlockPlaneLayout {
                    low_bits_offset: 16,
                    low_bits_width: 2,
                    high_bits_offset: None,
                    high_bits_width: 0,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(0),
                    scale_bits: 4,
                    min_offset: Some(82),
                    min_bits: 4,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 32 },
                    group_elems: 16,
                    code_semantics: CodeSemantics::Unsigned,
                    scale_layout: ScaleLayout::SuperF16Packed4ScaleMin {
                        d_offset: 80,
                        dmin_offset: 82,
                        scales_offset: 0,
                    },
                }),
            ),
            "gguf_q4_1" => (
                Some(Encoding::Q4_1),
                Some(BlockPlaneLayout {
                    low_bits_offset: 4,
                    low_bits_width: 4,
                    high_bits_offset: None,
                    high_bits_width: 0,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(0),
                    scale_bits: 16,
                    min_offset: Some(2),
                    min_bits: 16,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 16 },
                    group_elems: 32,
                    code_semantics: CodeSemantics::Unsigned,
                    scale_layout: ScaleLayout::DirectF16 {
                        scale_offset: 0,
                        bias_offset: Some(BiasField {
                            offset: 2,
                            sign: BiasSign::Add,
                        }),
                    },
                }),
            ),
            "gguf_q4_0" => (
                Some(Encoding::Q4_0),
                Some(BlockPlaneLayout {
                    low_bits_offset: 2,
                    low_bits_width: 4,
                    high_bits_offset: None,
                    high_bits_width: 0,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(0),
                    scale_bits: 16,
                    min_offset: None,
                    min_bits: 0,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 16 },
                    group_elems: 32,
                    code_semantics: CodeSemantics::Offset(8),
                    scale_layout: ScaleLayout::DirectF16 {
                        scale_offset: 0,
                        bias_offset: None,
                    },
                }),
            ),
            "gguf_q5_0" => (
                Some(Encoding::Q5_0),
                Some(BlockPlaneLayout {
                    low_bits_offset: 6,
                    low_bits_width: 4,
                    high_bits_offset: Some(2),
                    high_bits_width: 1,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(0),
                    scale_bits: 16,
                    min_offset: None,
                    min_bits: 0,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 16 },
                    group_elems: 32,
                    code_semantics: CodeSemantics::Offset(16),
                    scale_layout: ScaleLayout::DirectF16 {
                        scale_offset: 0,
                        bias_offset: None,
                    },
                }),
            ),
            "gguf_q5_1" => (
                Some(Encoding::Q5_1),
                Some(BlockPlaneLayout {
                    low_bits_offset: 8,
                    low_bits_width: 4,
                    high_bits_offset: Some(4),
                    high_bits_width: 1,
                    high_bits_order: NibbleOrder::Sequential,
                    scale_offset: Some(0),
                    scale_bits: 16,
                    min_offset: Some(2),
                    min_bits: 16,
                    nibble_order: NibbleOrder::SplitHalves { half_elems: 16 },
                    group_elems: 32,
                    code_semantics: CodeSemantics::Unsigned,
                    scale_layout: ScaleLayout::DirectF16 {
                        scale_offset: 0,
                        bias_offset: Some(BiasField {
                            offset: 2,
                            sign: BiasSign::Add,
                        }),
                    },
                }),
            ),
            _ => (None, None),
        },
    }
}

impl OperandFormat {
    /// Look up a registered format by name directly from `seismic-lang`'s single
    /// representation registry, reading its true physical block geometry and
    /// attaching its canonical `ggml::Encoding` and `BlockPlaneLayout`.
    pub fn from_registry_name(name: &str) -> Result<Self, String> {
        let canonical = canonical_registry_name(name);
        let repr = seismic_lang::registry::representation(canonical)
            .ok_or_else(|| format!("unknown representation '{name}' (canonical '{canonical}')"))?;
        let info = seismic_lang::registry::representation_info(repr);
        let kind = info.kind.clone();
        let (ggml, planes) = resolve_ggml_and_planes(repr, canonical, &kind);
        let (elems_per_block, bytes_per_block) = match &kind {
            RepresentationKind::Dense(dtype) => (1, dense_dtype_bytes(*dtype)),
            RepresentationKind::External(ext) => (ext.logical_group, ext.packet_size),
            RepresentationKind::Packed(p) => (p.group, p.packet_size),
            RepresentationKind::PackedRows(r) => (r.packet.group, r.packet.packet_size),
        };
        Ok(Self {
            repr,
            name: info.name,
            kind,
            ggml,
            elems_per_block,
            bytes_per_block,
            planes,
        })
    }

    /// Resolve a `magnitude_ggml::Encoding` through the single registry authority.
    pub fn from_encoding(enc: Encoding) -> Result<Self, String> {
        let name = match enc {
            Encoding::F32 => "f32",
            Encoding::F16 => "f16",
            Encoding::BF16 => "bf16",
            Encoding::I32 => "i32",
            Encoding::Nvfp4 => "gguf_nvfp4",
            Encoding::Q8_0 => "gguf_q8_0",
            Encoding::Q4K => "gguf_q4_k",
            Encoding::Q3K => "gguf_q3_k",
            Encoding::Q5K => "gguf_q5_k",
            Encoding::Q6K => "gguf_q6_k",
            Encoding::Q2K => "gguf_q2_k",
            Encoding::Q4_0 => "gguf_q4_0",
            Encoding::Q4_1 => "gguf_q4_1",
            Encoding::Q5_0 => "gguf_q5_0",
            Encoding::Q5_1 => "gguf_q5_1",
            Encoding::Mxfp4 => "gguf_mxfp4",
            other => {
                return Err(format!(
                    "encoding {:?} has no canonical seismic-operand mapping",
                    other
                ))
            }
        };
        Self::from_registry_name(name)
    }

    pub fn dense(repr: RepresentationId, dtype: DType) -> Self {
        let info = seismic_lang::registry::representation_info(repr);
        let ggml = match dtype {
            DType::F32 => Some(Encoding::F32),
            DType::F16 => Some(Encoding::F16),
            DType::BF16 => Some(Encoding::BF16),
            DType::I32 => Some(Encoding::I32),
            _ => None,
        };
        Self {
            repr,
            name: info.name,
            kind: RepresentationKind::Dense(dtype),
            ggml,
            elems_per_block: 1,
            bytes_per_block: dense_dtype_bytes(dtype),
            planes: None,
        }
    }

    pub fn from_ggml(
        repr: RepresentationId,
        kind: RepresentationKind,
        enc: Encoding,
        planes: Option<BlockPlaneLayout>,
    ) -> Result<Self, String> {
        if let RepresentationKind::Dense(dtype) = kind {
            let matches_dense = matches!(
                (dtype, enc),
                (DType::F32, Encoding::F32)
                    | (DType::F16, Encoding::F16)
                    | (DType::BF16, Encoding::BF16)
                    | (DType::I32, Encoding::I32)
            );
            if !matches_dense {
                return Err(format!(
                    "Dense({dtype:?}) cannot be paired with mismatched encoding {enc:?}"
                ));
            }
        }
        let info = seismic_lang::registry::representation_info(repr);
        let resolved_planes = planes.or_else(|| resolve_ggml_and_planes(repr, info.name, &kind).1);
        Ok(Self {
            repr,
            name: info.name,
            kind,
            ggml: Some(enc),
            elems_per_block: enc.block_elements() as u32,
            bytes_per_block: enc.block_bytes() as u32,
            planes: resolved_planes,
        })
    }

    pub fn repr(&self) -> RepresentationId {
        self.repr
    }
    pub fn name(&self) -> &'static str {
        self.name
    }
    pub fn kind(&self) -> &RepresentationKind {
        &self.kind
    }
    pub fn ggml(&self) -> Option<Encoding> {
        self.ggml
    }
    pub fn elems_per_block(&self) -> u32 {
        self.elems_per_block
    }
    pub fn bytes_per_block(&self) -> u32 {
        self.bytes_per_block
    }
    pub fn planes(&self) -> Option<&BlockPlaneLayout> {
        self.planes.as_ref()
    }

    /// True iff every finite value decoded from this format is provably bounded
    /// within the IEEE-754 binary16 finite range `[-65504.0, 65504.0]` without
    /// overflow or lossy clamping.
    ///
    /// Used by MMA admission so `MatrixElem::F16` B-fragment narrowing is only
    /// Maximum representable code magnitude `max |code|` for a quantized format,
    /// or `None` for dense / grid / invalid-width formats.
    pub fn max_code_abs(&self) -> Option<f64> {
        let planes = self.planes.as_ref()?;
        let total_bits = u32::from(planes.low_bits_width) + u32::from(planes.high_bits_width);
        if total_bits == 0 || total_bits > 16 {
            return None;
        }
        let max_raw = (1i64 << total_bits) - 1;
        let max_code_abs: f64 = match planes.code_semantics {
            CodeSemantics::FloatE2M1 => 6.0,
            CodeSemantics::FloatE4M3 => 448.0,
            CodeSemantics::SignedI8 => 128.0,
            CodeSemantics::Unsigned => max_raw as f64,
            CodeSemantics::Offset(off) => {
                let o = i64::from(off);
                (max_raw - o).abs().max(o.abs()) as f64
            }
            CodeSemantics::Odd(off) => {
                let o = i64::from(off);
                let hi = (2 * (max_raw - o) + 1).abs();
                let lo = (2 * (-o) + 1).abs();
                hi.max(lo) as f64
            }
            CodeSemantics::Table(tbl) => tbl
                .iter()
                .map(|&v| (v as i32).unsigned_abs())
                .max()
                .unwrap_or(0) as f64,
            CodeSemantics::Grid { .. } => return None,
        };
        Some(max_code_abs)
    }

    /// True iff every representable decoded value of this format is guaranteed
    /// to fit within finite IEEE-754 `F16` (`[-65504, 65504]`).
    ///
    /// Single-owner range gate for unconditional `MatrixElem::F16` narrowing:
    /// wider quantized formats (e.g. `q8g32s`, `q4k`, `q5k`, `q6k`) require
    /// either `MatrixElem::BF16`, `F32` streaming, or bind-time proof of
    /// [`crate::recipe::BindRequirement::DecodedWeightFitsF16`].
    pub fn decoded_range_fits_f16(&self) -> bool {
        const F16_MAX: f64 = 65_504.0;
        const UE4M3_MAX: f64 = 448.0;
        match &self.kind {
            RepresentationKind::Dense(DType::F16) => true,
            RepresentationKind::Dense(_) => false,
            RepresentationKind::Packed(_)
            | RepresentationKind::PackedRows(_)
            | RepresentationKind::External(_) => {
                let Some(planes) = self.planes.as_ref() else {
                    return false;
                };
                let Some(max_code_abs) = self.max_code_abs() else {
                    return false;
                };
                let (max_scale_abs, max_bias_abs) = match planes.scale_layout {
                    ScaleLayout::DirectUe4m3 { .. } => (UE4M3_MAX, 0.0),
                    ScaleLayout::DirectF16 { bias_offset, .. } => {
                        (F16_MAX, if bias_offset.is_some() { F16_MAX } else { 0.0 })
                    }
                    ScaleLayout::DirectBf16 { .. }
                    | ScaleLayout::DirectF32 { .. }
                    | ScaleLayout::DirectE8m0 { .. }
                    | ScaleLayout::SuperF16Packed4ScaleMin { .. }
                    | ScaleLayout::SuperF16Packed6ScaleMin { .. }
                    | ScaleLayout::SuperF16Packed6Offset32 { .. }
                    | ScaleLayout::SuperF16SignedI8 { .. }
                    | ScaleLayout::HierarchicalPacked { .. } => return false,
                };
                max_code_abs * max_scale_abs + max_bias_abs <= F16_MAX
            }
        }
    }

/// Exact IEEE-754 binary16 -> binary32 decode for bind-time scale/bias range proofs.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Check the bind-time F16 range bound
    /// `max_block_scale * max_code_abs + max_bias <= 65504.0`.
    pub fn check_decoded_weight_range_fits_f16(
        max_block_scale: f64,
        max_code_abs: f64,
        max_bias: f64,
    ) -> Result<(), String> {
        const F16_MAX: f64 = 65_504.0;
        if !max_block_scale.is_finite() || !max_code_abs.is_finite() || !max_bias.is_finite() {
            return Err(format!(
                "DecodedWeightFitsF16 failed: non-finite bound (scale={max_block_scale}, code={max_code_abs}, bias={max_bias})"
            ));
        }
        let max_val = max_block_scale.abs() * max_code_abs.abs() + max_bias.abs();
        if max_val <= F16_MAX {
            Ok(())
        } else {
            Err(format!(
                "DecodedWeightFitsF16 failed: max |decoded| = {max_val:.3} > {F16_MAX} \
                 (scale={max_block_scale}, max_code={max_code_abs}, bias={max_bias})"
            ))
        }
    }

    /// Scan a single packet-form block's scale/bias fields and return
    /// `(max_scale_abs, max_bias_abs)` for that block.
    fn scan_block_scale_bias(
        &self,
        planes: &BlockPlaneLayout,
        block: &[u8],
        bi: usize,
    ) -> Result<(f64, f64), String> {
        let bpb = block.len();
        let read_f16 = |block: &[u8], off: u16| -> Result<f64, String> {
            let o = usize::from(off);
            let pair = block.get(o..o + 2).ok_or_else(|| {
                format!("DecodedWeightFitsF16: f16 offset {o} out of block bounds ({bpb})")
            })?;
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            Ok(f64::from(Self::f16_bits_to_f32(bits)))
        };
        let read_bf16 = |block: &[u8], off: u16| -> Result<f64, String> {
            let o = usize::from(off);
            let pair = block.get(o..o + 2).ok_or_else(|| {
                format!("DecodedWeightFitsF16: bf16 offset {o} out of block bounds ({bpb})")
            })?;
            let bits = u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16;
            Ok(f64::from(f32::from_bits(bits)))
        };
        let read_f32 = |block: &[u8], off: u16| -> Result<f64, String> {
            let o = usize::from(off);
            let quad = block.get(o..o + 4).ok_or_else(|| {
                format!("DecodedWeightFitsF16: f32 offset {o} out of block bounds ({bpb})")
            })?;
            Ok(f64::from(f32::from_le_bytes([
                quad[0], quad[1], quad[2], quad[3],
            ])))
        };

        let num_subs = || -> Result<usize, String> {
            let group = usize::from(planes.group_elems);
            let elems = usize::try_from(self.elems_per_block)
                .map_err(|_| "elems_per_block exceeds usize".to_string())?;
            if group == 0 || elems == 0 || elems % group != 0 {
                return Err(format!(
                    "DecodedWeightFitsF16: invalid block geometry elems={elems}, group={group} for '{}'",
                    self.name()
                ));
            }
            Ok(elems / group)
        };
        let read_seq_bits = |base_offset: u16, bit_width: u8, idx: usize| -> Result<u8, String> {
            let base = usize::from(base_offset);
            let w = usize::from(bit_width);
            if w == 0 || w > 8 {
                return Err(format!(
                    "DecodedWeightFitsF16: invalid coeff bit width {w} for '{}'",
                    self.name()
                ));
            }
            let mask = if w == 8 { 0xFFu8 } else { (1u8 << w) - 1 };
            let bit_pos = idx * w;
            let byte_idx = base + (bit_pos >> 3);
            let shift = bit_pos & 7;
            if shift + w <= 8 {
                let b = *block.get(byte_idx).ok_or_else(|| {
                    format!(
                        "DecodedWeightFitsF16: coeff byte offset {byte_idx} out of block bounds ({bpb})"
                    )
                })?;
                Ok((b >> shift) & mask)
            } else {
                let b0 = *block.get(byte_idx).ok_or_else(|| {
                    format!(
                        "DecodedWeightFitsF16: coeff byte offset {byte_idx} out of block bounds ({bpb})"
                    )
                })?;
                let b1 = *block.get(byte_idx + 1).ok_or_else(|| {
                    format!(
                        "DecodedWeightFitsF16: coeff byte offset {} out of block bounds ({bpb})",
                        byte_idx + 1
                    )
                })?;
                let word = u16::from(b0) | (u16::from(b1) << 8);
                Ok(((word >> shift) as u8) & mask)
            }
        };

        let (s_abs, b_abs) = match planes.scale_layout {
            ScaleLayout::DirectF16 {
                scale_offset,
                bias_offset,
            } => {
                let s = read_f16(block, scale_offset)?;
                let b = match bias_offset {
                    Some(bf) => read_f16(block, bf.offset)?,
                    None => 0.0,
                };
                (s, b)
            }
            ScaleLayout::DirectBf16 {
                scale_offset,
                bias_offset,
            } => {
                let s = read_bf16(block, scale_offset)?;
                let b = match bias_offset {
                    Some(bf) => read_bf16(block, bf.offset)?,
                    None => 0.0,
                };
                (s, b)
            }
            ScaleLayout::DirectF32 {
                scale_offset,
                bias_offset,
            } => {
                let s = read_f32(block, scale_offset)?;
                let b = match bias_offset {
                    Some(bf) => read_f32(block, bf.offset)?,
                    None => 0.0,
                };
                (s, b)
            }
            ScaleLayout::SuperF16Packed4ScaleMin {
                d_offset,
                dmin_offset,
                ..
            } => {
                let d = read_f16(block, d_offset)?;
                let dmin = read_f16(block, dmin_offset)?;
                (d * 15.0, dmin * 15.0)
            }
            ScaleLayout::SuperF16Packed6ScaleMin {
                d_offset,
                dmin_offset,
                ..
            } => {
                let d = read_f16(block, d_offset)?;
                let dmin = read_f16(block, dmin_offset)?;
                (d * 63.0, dmin * 63.0)
            }
            ScaleLayout::SuperF16Packed6Offset32 { d_offset, .. } => {
                let d = read_f16(block, d_offset)?;
                (d * 32.0, 0.0)
            }
            ScaleLayout::SuperF16SignedI8 {
                d_offset,
                scales_offset,
            } => {
                let d = read_f16(block, d_offset)?;
                let so = usize::from(scales_offset);
                let sub_scales = block.get(so..so + 16).ok_or_else(|| {
                    format!("DecodedWeightFitsF16: Q6_K scales_offset {so} out of bounds")
                })?;
                let max_sub = sub_scales
                    .iter()
                    .map(|&v| i32::from(v as i8).unsigned_abs())
                    .max()
                    .unwrap_or(0) as f64;
                (d * max_sub, 0.0)
            }
            ScaleLayout::DirectUe4m3 { offset } => {
                let subs = num_subs()?;
                let base = usize::from(offset);
                let mut max_s = 0.0f64;
                for sub in 0..subs {
                    let byte = *block.get(base + sub).ok_or_else(|| {
                        format!(
                            "DecodedWeightFitsF16: UE4M3 offset {} out of block bounds ({bpb})",
                            base + sub
                        )
                    })?;
                    let s = f64::from(ue4m3_to_f32(byte));
                    if !s.is_finite() {
                        return Err(format!(
                            "DecodedWeightFitsF16 failed at block {bi} sub-block {sub} of '{}': non-finite UE4M3 scale byte 0x{byte:02x}",
                            self.name()
                        ));
                    }
                    max_s = max_s.max(s.abs());
                }
                (max_s, 0.0)
            }
            ScaleLayout::DirectE8m0 { offset } => {
                let subs = num_subs()?;
                let base = usize::from(offset);
                let mut max_s = 0.0f64;
                for sub in 0..subs {
                    let byte = *block.get(base + sub).ok_or_else(|| {
                        format!(
                            "DecodedWeightFitsF16: E8M0 offset {} out of block bounds ({bpb})",
                            base + sub
                        )
                    })?;
                    let s = f64::from(e8m0_to_f32(byte));
                    if !s.is_finite() {
                        return Err(format!(
                            "DecodedWeightFitsF16 failed at block {bi} sub-block {sub} of '{}': non-finite E8M0 scale byte 0x{byte:02x}",
                            self.name()
                        ));
                    }
                    max_s = max_s.max(s.abs());
                }
                (max_s, 0.0)
            }
            ScaleLayout::HierarchicalPacked {
                scale_factor_offset,
                bias_factor_offset,
                factor_is_f32,
                factor_exponent,
                coeff_offset,
                coeff_bits,
                coeff_fields,
                coeff_semantics,
                subtract_bias: _,
                signed_bias_exponent,
            } => {
                let read_factor = |off: u16| -> Result<f64, String> {
                    if factor_is_f32 {
                        read_f32(block, off)
                    } else {
                        read_f16(block, off)
                    }
                };
                let d = read_factor(scale_factor_offset)?;
                if !d.is_finite() {
                    return Err(format!(
                        "DecodedWeightFitsF16 failed at block {bi} of '{}': non-finite scale factor={d}",
                        self.name()
                    ));
                }
                let dmin = match bias_factor_offset {
                    Some(bo) => {
                        let v = read_factor(bo)?;
                        if !v.is_finite() {
                            return Err(format!(
                                "DecodedWeightFitsF16 failed at block {bi} of '{}': non-finite bias factor={v}",
                                self.name()
                            ));
                        }
                        Some(v)
                    }
                    None => None,
                };
                let subs = num_subs()?;
                let fields = usize::from(coeff_fields.max(1));
                let factor_pow = if factor_exponent != 0 {
                    2.0f64.powi(i32::from(factor_exponent))
                } else {
                    1.0f64
                };
                let signed_bias_pow = signed_bias_exponent.map(|be| {
                    let total_exp = i32::from(factor_exponent) + i32::from(be);
                    if total_exp != 0 {
                        2.0f64.powi(total_exp)
                    } else {
                        1.0f64
                    }
                });
                let mut max_s = 0.0f64;
                let mut max_b = 0.0f64;
                for sub in 0..subs {
                    let sc_raw = read_seq_bits(coeff_offset, coeff_bits, sub * fields)?;
                    let sc_mag = f64::from(decode_coeff(coeff_semantics, sc_raw));
                    let scale = (d * sc_mag) * factor_pow;
                    let bias = if let Some(sb_pow) = signed_bias_pow {
                        (d * sc_mag) * sb_pow
                    } else if let Some(dm) = dmin {
                        let mn_raw = read_seq_bits(coeff_offset, coeff_bits, sub * fields + 1)?;
                        let mn_mag = f64::from(decode_coeff(coeff_semantics, mn_raw));
                        (dm * mn_mag) * factor_pow
                    } else {
                        0.0f64
                    };
                    if !scale.is_finite() || !bias.is_finite() {
                        return Err(format!(
                            "DecodedWeightFitsF16 failed at block {bi} sub-block {sub} of '{}': non-finite scale={scale} or bias={bias}",
                            self.name()
                        ));
                    }
                    max_s = max_s.max(scale.abs());
                    max_b = max_b.max(bias.abs());
                }
                (max_s, max_b)
            }
        };
        if !s_abs.is_finite() || !b_abs.is_finite() {
            return Err(format!(
                "DecodedWeightFitsF16 failed at block {bi} of '{}': non-finite scale={s_abs} or bias={b_abs}",
                self.name()
            ));
        }
        Ok((s_abs.abs(), b_abs.abs()))
    }

    fn verify_packet_bytes_fits_f16(
        &self,
        planes: &BlockPlaneLayout,
        max_code_abs: f64,
        packet_bytes: &[u8],
    ) -> Result<(), String> {
        let bpb = usize::try_from(self.bytes_per_block())
            .map_err(|_| "bytes_per_block exceeds usize".to_string())?;
        if bpb == 0 || packet_bytes.len() % bpb != 0 {
            return Err(format!(
                "DecodedWeightFitsF16: buffer length {} is not a multiple of block size {} for '{}'",
                packet_bytes.len(),
                bpb,
                self.name()
            ));
        }
        let mut max_scale_abs = 0.0f64;
        let mut max_bias_abs = 0.0f64;
        for (bi, block) in packet_bytes.chunks_exact(bpb).enumerate() {
            let (s_abs, b_abs) = self.scan_block_scale_bias(planes, block, bi)?;
            max_scale_abs = max_scale_abs.max(s_abs);
            max_bias_abs = max_bias_abs.max(b_abs);
        }
        Self::check_decoded_weight_range_fits_f16(max_scale_abs, max_code_abs, max_bias_abs)
    }

    /// Prove [`crate::recipe::BindRequirement::DecodedWeightFitsF16`] at
    /// bind/load time by scanning block scales and biases in `bytes` for a
    /// tensor of shape `extents` (respecting planar/row-packed layouts such as
    /// `q8g32s@rows16`).
    ///
    /// Fails closed if any block has a non-finite scale/bias or if
    /// `max_block_scale * max_code_abs + max_bias > 65504.0`.
    pub fn verify_decoded_weight_fits_f16_for_extents(
        &self,
        extents: &[u64],
        bytes: &[u8],
    ) -> Result<(), String> {
        if self.decoded_range_fits_f16() {
            return Ok(());
        }
        let planes = self.planes.as_ref().ok_or_else(|| {
            format!(
                "DecodedWeightFitsF16 unsupported for non-quantized format '{}'",
                self.name()
            )
        })?;
        let max_code_abs = self.max_code_abs().ok_or_else(|| {
            format!(
                "DecodedWeightFitsF16 unsupported for code semantics of '{}'",
                self.name()
            )
        })?;
        if let RepresentationKind::PackedRows(row_layout) = &self.kind {
            let (&logical_k, leading) = extents.split_last().ok_or_else(|| {
                format!(
                    "DecodedWeightFitsF16: empty extents for PackedRows format '{}'",
                    self.name()
                )
            })?;
            let need = row_layout.bytes(extents).ok_or_else(|| {
                format!(
                    "DecodedWeightFitsF16: invalid extents {extents:?} for PackedRows format '{}'",
                    self.name()
                )
            })?;
            let need_usize = usize::try_from(need)
                .map_err(|_| "PackedRows byte length exceeds usize".to_string())?;
            if bytes.len() != need_usize {
                return Err(format!(
                    "DecodedWeightFitsF16: buffer length {} != expected {} bytes for '{}' extents={extents:?}",
                    bytes.len(),
                    need_usize,
                    self.name()
                ));
            }
            let geometry = row_layout.geometry(logical_k).ok_or_else(|| {
                format!(
                    "DecodedWeightFitsF16: failed to compute RowGeometry for '{}' k={logical_k}",
                    self.name()
                )
            })?;
            let rows = leading
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("DecodedWeightFitsF16: row count overflow for '{}'", self.name()))?;
            let packets_per_row = row_layout.packet.packet_extent(logical_k);
            let bpb = usize::try_from(self.bytes_per_block())
                .map_err(|_| "bytes_per_block exceeds usize".to_string())?;

            // Fast zero-copy path for flat `Rows16` layouts whose non-code
            // coefficient planes are `RowPlaneContent::Groups`: scan only the
            // scale/super planes in-place without touching or copying code bytes.
            let is_flat_rows16_groups =
                row_layout.layout == seismic_lang::registry::Layout::Rows16
                    && row_layout.planes.iter().all(|rp| {
                        matches!(
                            rp.content,
                            seismic_lang::registry::RowPlaneContent::Codes { .. }
                                | seismic_lang::registry::RowPlaneContent::Grids { .. }
                                | seismic_lang::registry::RowPlaneContent::GridHigh { .. }
                                | seismic_lang::registry::RowPlaneContent::Groups { .. }
                        )
                    });
            if is_flat_rows16_groups {
                let mut pkt = vec![0u8; bpb];
                let mut max_scale_abs = 0.0f64;
                let mut max_bias_abs = 0.0f64;
                let mut bi = 0usize;
                for row in 0..rows {
                    let row_base = row * geometry.stride;
                    for packet in 0..packets_per_row {
                        pkt.fill(0);
                        for (plane_idx, rp) in row_layout.planes.iter().enumerate() {
                            if let seismic_lang::registry::RowPlaneContent::Groups {
                                planes: pkt_planes,
                                ..
                            } = &rp.content
                            {
                                let mut src_off = (row_base
                                    + geometry.offsets[plane_idx]
                                    + packet * u64::from(rp.bytes_per_group))
                                    as usize;
                                for &pp_idx in pkt_planes {
                                    let pp = &row_layout.packet.planes[pp_idx as usize];
                                    let len = pp.bytes_per_group as usize;
                                    let dst_off = pp.offset as usize;
                                    let src = bytes.get(src_off..src_off + len).ok_or_else(|| {
                                        format!(
                                            "DecodedWeightFitsF16: scale plane slice {}..{} out of bounds ({}) for '{}'",
                                            src_off,
                                            src_off + len,
                                            bytes.len(),
                                            self.name()
                                        )
                                    })?;
                                    let dst = pkt.get_mut(dst_off..dst_off + len).ok_or_else(|| {
                                        format!(
                                            "DecodedWeightFitsF16: packet offset {}..{} out of bounds ({bpb}) for '{}'",
                                            dst_off,
                                            dst_off + len,
                                            self.name()
                                        )
                                    })?;
                                    dst.copy_from_slice(src);
                                    src_off += len;
                                }
                            }
                        }
                        let (s_abs, b_abs) = self.scan_block_scale_bias(planes, &pkt, bi)?;
                        max_scale_abs = max_scale_abs.max(s_abs);
                        max_bias_abs = max_bias_abs.max(b_abs);
                        bi += 1;
                    }
                }
                return Self::check_decoded_weight_range_fits_f16(
                    max_scale_abs,
                    max_code_abs,
                    max_bias_abs,
                );
            }

            // General PackedRows layouts (e.g. Mma16 TileFactors, Rows8, Rows32):
            // unpack through the single registry authority and scan packet blocks.
            let unpacked = row_layout.packets(extents, bytes);
            return self.verify_packet_bytes_fits_f16(planes, max_code_abs, &unpacked);
        }

        self.verify_packet_bytes_fits_f16(planes, max_code_abs, bytes)
    }

    /// Prove [`crate::recipe::BindRequirement::DecodedWeightFitsF16`] at
    /// bind/load time by scanning packet-form block scales and biases in `bytes`.
    ///
    /// For `PackedRows` layouts (such as `q8g32s@rows16`), call
    /// [`Self::verify_decoded_weight_fits_f16_for_extents`] instead.
    pub fn verify_decoded_weight_fits_f16(&self, bytes: &[u8]) -> Result<(), String> {
        if self.decoded_range_fits_f16() {
            return Ok(());
        }
        if matches!(self.kind, RepresentationKind::PackedRows(_)) {
            return Err(format!(
                "DecodedWeightFitsF16: PackedRows format '{}' requires tensor extents (use verify_decoded_weight_fits_f16_for_extents)",
                self.name()
            ));
        }
        let planes = self.planes.as_ref().ok_or_else(|| {
            format!(
                "DecodedWeightFitsF16 unsupported for non-quantized format '{}'",
                self.name()
            )
        })?;
        let max_code_abs = self.max_code_abs().ok_or_else(|| {
            format!(
                "DecodedWeightFitsF16 unsupported for code semantics of '{}'",
                self.name()
            )
        })?;
        self.verify_packet_bytes_fits_f16(planes, max_code_abs, bytes)
    }

    /// Signed four-byte dot path with an independent scale per 32
    /// contiguous values. A bias would require an extra activation sum.
    pub fn supports_subwarp_q8_dot(&self) -> bool {
        use seismic_lang::registry::Layout;
        let Some(p) = self.planes() else { return false };
        if self.elems_per_block() != 32 || p.group_elems != 32
            || p.low_bits_width != 8 || p.high_bits_width != 0
            || !matches!(p.code_semantics, CodeSemantics::SignedI8 | CodeSemantics::Offset(128))
            || !matches!(p.scale_layout, ScaleLayout::DirectF16 { bias_offset: None, .. }
                | ScaleLayout::DirectBf16 { bias_offset: None, .. }
                | ScaleLayout::DirectF32 { bias_offset: None, .. })
        {
            return false;
        }
        match self.kind() {
            RepresentationKind::PackedRows(rows) => matches!(rows.layout, Layout::Rows8 | Layout::Rows16),
            RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
                let alignment = self.bytes_per_block() | u32::from(p.low_bits_offset);
                p.nibble_order == NibbleOrder::Sequential
                    && (alignment % 4 == 0 || (alignment % 2 == 0 && p.low_bits_offset >= 2))
            }
            _ => false,
        }
    }

    /// Return the mandatory bind-time proof requirements if this format's
    /// `(CodeSemantics, ScaleLayout, RepresentationKind)` natively supports
    /// block-scaled hardware MMA for `elem`, or `None` if it is incompatible.
    ///
    /// Driven purely by structural plane semantics and row-packing metadata
    /// (zero format-name matching):
    /// - `MatrixElem::NvFp4`: `FloatE2M1` + `DirectUe4m3` (16-elem groups) on an
    ///   external GGUF block or an `fp4_mma`-packed row layout -> requires
    ///   [`crate::recipe::BindRequirement::NvFp4ScaleBit7Clear`].
    /// - `MatrixElem::MxFp4`: `FloatE2M1` + `DirectE8m0` (32-elem groups) on an
    ///   external block or an `fp4_mma`-packed row layout -> no extra bit-7 gate.
    /// - `MatrixElem::MxFp8`: `FloatE4M3` + `DirectE8m0` (32-elem groups) on an
    ///   external block or packed row layout -> no extra bit-7 gate.
    pub fn block_scale_mma_requirements(
        &self,
        elem: crate::recipe::MatrixElem,
    ) -> Option<Vec<crate::recipe::BindRequirement>> {
        use crate::recipe::{BindRequirement, MatrixElem};

        let planes = self.planes.as_ref()?;
        match elem {
            MatrixElem::NvFp4 => {
                let layout_ok = match &self.kind {
                    RepresentationKind::External(_) => true,
                    RepresentationKind::PackedRows(r) => r.fp4_mma,
                    _ => false,
                };
                if layout_ok
                    && matches!(planes.code_semantics, CodeSemantics::FloatE2M1)
                    && matches!(planes.scale_layout, ScaleLayout::DirectUe4m3 { .. })
                    && planes.group_elems == 16
                {
                    Some(vec![BindRequirement::NvFp4ScaleBit7Clear])
                } else {
                    None
                }
            }
            MatrixElem::MxFp4 => {
                let layout_ok = match &self.kind {
                    RepresentationKind::External(_) | RepresentationKind::Packed(_) => true,
                    RepresentationKind::PackedRows(r) => r.fp4_mma,
                    _ => false,
                };
                if layout_ok
                    && matches!(planes.code_semantics, CodeSemantics::FloatE2M1)
                    && matches!(planes.scale_layout, ScaleLayout::DirectE8m0 { .. })
                    && planes.group_elems == 32
                {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            MatrixElem::MxFp8 => {
                let layout_ok = matches!(
                    &self.kind,
                    RepresentationKind::External(_)
                        | RepresentationKind::Packed(_)
                        | RepresentationKind::PackedRows(_)
                );
                if layout_ok
                    && matches!(planes.code_semantics, CodeSemantics::FloatE4M3)
                    && matches!(planes.scale_layout, ScaleLayout::DirectE8m0 { .. })
                    && planes.group_elems == 32
                {
                    Some(Vec::new())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Derive per-plane [`crate::PhysicalOperandMapping`]s (`AffineOuterMap + LinearLayoutF2 +
    /// ValidityPredicate`) directly from this format's physical block/resident geometry.
    ///
    /// Automatically instantiates `SplitHalves` GF(2) permutation matrices for GGUF formats
    /// (`gguf_nvfp4`, `gguf_q4_0`, `gguf_q4_k`, `gguf_q6_k`, `gguf_q3_k`, `gguf_q5_k`, `gguf_q2_k`)
    /// and the native 12-bit `nvfp4g16a4@mma16` layout for resident `PackedRows`.
    pub fn physical_mappings(
        &self,
        k_elems: u64,
        base_align: u64,
        alloc_bytes: Option<u64>,
    ) -> Result<Vec<crate::PhysicalOperandMapping>, String> {
        use crate::layout::LinearLayoutF2;
        use crate::repack::{ResidentCodeOrder, ResidentRowGeometry};
        use crate::{
            AffineOuterMap, OuterAxis, OuterAxisKind, PhysicalOperandMapping, PlaneId,
            ValidityPredicate,
        };

        let planes = self
            .planes
            .as_ref()
            .ok_or_else(|| format!("format '{}' has no packed block planes", self.name))?;

        if let RepresentationKind::PackedRows(row_layout) = &self.kind {
            if let Ok(geom) = ResidentRowGeometry::from_packed_rows(row_layout, planes, k_elems) {
                if geom.code_order == ResidentCodeOrder::Mma16Fp4BFragment {
                    let tile_code_bytes =
                        geom.tile_rows * u64::from(geom.code_bytes_per_block);
                    let outer = AffineOuterMap {
                        plane: PlaneId::CodeLow,
                        plane_base_offset: geom.code_plane_offset_in_tile,
                        base_align,
                        inner_byte_bits: tile_code_bytes.trailing_zeros() as u8,
                        axes: vec![
                            OuterAxis {
                                kind: OuterAxisKind::RowOrTileN,
                                elem_span: geom.tile_rows,
                                byte_stride: geom.tile_stride_bytes,
                            },
                            OuterAxis {
                                kind: OuterAxisKind::SuperblockK,
                                elem_span: u64::from(geom.elems_per_block),
                                byte_stride: tile_code_bytes,
                            },
                        ],
                        alloc_bytes,
                    };
                    let validity = ValidityPredicate::for_dims(
                        1,
                        geom.tile_rows,
                        u64::from(geom.elems_per_block),
                        None,
                        None,
                        Some(k_elems),
                    );
                    return Ok(vec![PhysicalOperandMapping {
                        outer,
                        inner: LinearLayoutF2::nvfp4g16a4_mma16(),
                        validity,
                    }]);
                }
            }
        }

        let elem_span = u64::from(self.elems_per_block);
        let block_bytes = u64::from(self.bytes_per_block);
        let blocks_per_row = k_elems.div_ceil(elem_span);
        let row_bytes = blocks_per_row
            .checked_mul(block_bytes)
            .ok_or_else(|| "physical_mappings row byte stride overflow".to_string())?;
        let validity = ValidityPredicate::for_dims(1, 1, elem_span, None, None, Some(k_elems));
        let axes = vec![
            OuterAxis {
                kind: OuterAxisKind::RowOrTileN,
                elem_span: 1,
                byte_stride: row_bytes,
            },
            OuterAxis {
                kind: OuterAxisKind::SuperblockK,
                elem_span,
                byte_stride: block_bytes,
            },
        ];

        let mut mappings = Vec::new();
        let low_inner_bytes = (elem_span * u64::from(planes.low_bits_width)) / 8;
        if !low_inner_bytes.is_power_of_two() {
            return Err(format!(
                "format '{}' low code plane bytes ({low_inner_bytes}) is not a power of two",
                self.name
            ));
        }
        let low_inner = match planes.nibble_order {
            NibbleOrder::SplitHalves { half_elems } => LinearLayoutF2::from_split_halves(
                planes.low_bits_width,
                half_elems,
                self.elems_per_block,
                false,
            )?,
            NibbleOrder::Sequential => {
                LinearLayoutF2::from_sequential_codes(planes.low_bits_width, self.elems_per_block)?
            }
            NibbleOrder::Interleaved128 => LinearLayoutF2::from_interleaved128(
                planes.low_bits_width,
                self.elems_per_block,
                false,
            )?,
        };
        mappings.push(PhysicalOperandMapping {
            outer: AffineOuterMap {
                plane: PlaneId::CodeLow,
                plane_base_offset: u64::from(planes.low_bits_offset),
                base_align,
                inner_byte_bits: low_inner_bytes.trailing_zeros() as u8,
                axes: axes.clone(),
                alloc_bytes,
            },
            inner: low_inner,
            validity: validity.clone(),
        });

        if let Some(hi_off) = planes.high_bits_offset {
            if planes.high_bits_width > 0 {
                let hi_inner_bytes = (elem_span * u64::from(planes.high_bits_width)) / 8;
                if !hi_inner_bytes.is_power_of_two() {
                    return Err(format!(
                        "format '{}' high code plane bytes ({hi_inner_bytes}) is not a power of two",
                        self.name
                    ));
                }
                let hi_inner = match planes.high_bits_order {
                    NibbleOrder::SplitHalves { half_elems } => LinearLayoutF2::from_split_halves(
                        planes.high_bits_width,
                        half_elems,
                        self.elems_per_block,
                        true,
                    )?,
                    NibbleOrder::Sequential => LinearLayoutF2::from_sequential_codes(
                        planes.high_bits_width,
                        self.elems_per_block,
                    )?,
                    NibbleOrder::Interleaved128 => LinearLayoutF2::from_interleaved128(
                        planes.high_bits_width,
                        self.elems_per_block,
                        true,
                    )?,
                };
                mappings.push(PhysicalOperandMapping {
                    outer: AffineOuterMap {
                        plane: PlaneId::CodeHigh,
                        plane_base_offset: u64::from(hi_off),
                        base_align,
                        inner_byte_bits: hi_inner_bytes.trailing_zeros() as u8,
                        axes,
                        alloc_bytes,
                    },
                    inner: hi_inner,
                    validity,
                });
            }
        }

        Ok(mappings)
    }

    /// Code-plane bytes per storage block: for split-plane `PackedRows` formats this is
    /// the code plane's `bytes_per_group` (e.g. `32` for `nvfp4g16a4@mma16`, `% 16 == 0`);
    /// for interleaved block formats (`gguf_nvfp4`, `nvfp4g16a4`) this is `bytes_per_block`.
    pub fn code_plane_bytes_per_block(&self) -> Option<u32> {
        match &self.kind {
            RepresentationKind::PackedRows(r) => r.planes.first().map(|p| p.bytes_per_group),
            _ if self.planes.is_some() => Some(self.bytes_per_block),
            _ => None,
        }
    }

    /// True iff `self` guarantees 16-byte-aligned code loads (`ld.global.v4.u32`):
    /// - For split-plane `PackedRows` formats (`nvfp4g16a4@mma16`, `nvfp4g16a4@rows16`, etc.):
    ///   code plane starts at offset `0` (`% 16 == 0`), row/tile strides are 16B-aligned,
    ///   and `code_bytes_per_block % 16 == 0`.
    /// - For interleaved block formats: `low_bits_offset % 16 == 0 && bytes_per_block % 16 == 0`.
    pub fn supports_16b_code_loads(&self) -> bool {
        match &self.kind {
            RepresentationKind::PackedRows(r) => r.planes.first().is_some_and(|p| {
                matches!(
                    p.content,
                    seismic_lang::registry::RowPlaneContent::Codes { shift: 0, .. }
                ) && p.bytes_per_group % 16 == 0
            }),
            _ => self
                .planes
                .as_ref()
                .is_some_and(|p| p.is_16b_aligned_block(self.bytes_per_block)),
        }
    }

    /// Derive the single-owner, checked 64-bit symbolic [`crate::PhysicalAddressPlan`]
    /// directly from this format's registry representation kind (zero format-name hardcoding).
    pub fn physical_address_plan(&self) -> Result<crate::PhysicalAddressPlan, String> {
        crate::PhysicalAddressPlan::from_format(self)
    }

    /// Derive shape-independent (K-only) split-plane geometry for a resident `PackedRows` format.
    pub fn resident_row_geometry(
        &self,
        k_elems: u64,
    ) -> Result<crate::repack::ResidentRowGeometry, String> {
        let RepresentationKind::PackedRows(row_layout) = &self.kind else {
            return Err(format!(
                "format '{}' is not a PackedRows resident layout",
                self.name
            ));
        };
        let planes = self.planes.as_ref().ok_or_else(|| {
            format!(
                "format '{}' has no BlockPlaneLayout descriptor",
                self.name
            )
        })?;
        crate::repack::ResidentRowGeometry::from_packed_rows(row_layout, planes, k_elems)
    }

    /// Derive complete tensor-level split-plane geometry and alignment proofs for a resident
    /// `PackedRows` tensor of `extents` (`[..., N, K]`).
    pub fn resident_planes(
        &self,
        extents: &[u64],
    ) -> Result<crate::repack::ResidentPlaneLayout, String> {
        crate::repack::ResidentPlaneLayout::from_format(self, extents)
    }

    /// Reference decode of one block, delegated directly to `magnitude_ggml::reference`
    /// so compiler decode tests can never drift from the single format authority.
    pub fn decode_block_reference(&self, block_bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
        if block_bytes.len() < self.bytes_per_block as usize {
            return Err(format!(
                "short block for '{}': need {} bytes, got {}",
                self.name,
                self.bytes_per_block,
                block_bytes.len()
            ));
        }
        if out.len() < self.elems_per_block as usize {
            return Err(format!(
                "short output for '{}': need {} elems, got {}",
                self.name,
                self.elems_per_block,
                out.len()
            ));
        }
        let blk = &block_bytes[..self.bytes_per_block as usize];
        if let Some(enc) = self.ggml {
            return magnitude_ggml::reference::dequantize_block(enc, blk, out);
        }
        if let Some(planes) = self.planes.as_ref() {
            if planes.code_semantics == CodeSemantics::FloatE2M1
                && planes.nibble_order == NibbleOrder::Sequential
                && self.elems_per_block == 64
                && self.bytes_per_block == 36
            {
                if let ScaleLayout::DirectUe4m3 { offset } = planes.scale_layout {
                    if offset == 32 && planes.low_bits_offset == 0 {
                        let pkt: &[u8; 36] = blk.try_into().expect("36-byte NVFP4 packet");
                        let mut gguf_blk = [0u8; 36];
                        crate::repack::repack_packet_to_gguf_nvfp4_block(pkt, &mut gguf_blk);
                        return magnitude_ggml::reference::dequantize_block(
                            Encoding::Nvfp4,
                            &gguf_blk,
                            out,
                        );
                    }
                    let scale_off = offset as usize;
                    let code_off = planes.low_bits_offset as usize;
                    let mut gguf_blk = [0u8; 36];
                    gguf_blk[0..4].copy_from_slice(&blk[scale_off..scale_off + 4]);
                    for g in 0..4usize {
                        for j in 0..8usize {
                            let e_lo = g * 16 + j;
                            let e_hi = g * 16 + 8 + j;
                            let lo = (blk[code_off + (e_lo >> 1)] >> ((e_lo & 1) * 4)) & 0x0F;
                            let hi = (blk[code_off + (e_hi >> 1)] >> ((e_hi & 1) * 4)) & 0x0F;
                            gguf_blk[4 + g * 8 + j] = lo | (hi << 4);
                        }
                    }
                    return magnitude_ggml::reference::dequantize_block(
                        Encoding::Nvfp4,
                        &gguf_blk,
                        out,
                    );
                }
            }
            if planes.code_semantics == CodeSemantics::FloatE4M3 && self.bytes_per_block == 33 {
                if let ScaleLayout::DirectE8m0 { offset } = planes.scale_layout {
                    if offset == 0 && planes.low_bits_offset == 1 {
                        return magnitude_ggml::reference::dequantize_mxfp8_block(blk, out);
                    }
                    let mut ggml_blk = [0u8; 33];
                    ggml_blk[0] = blk[offset as usize];
                    let code_off = planes.low_bits_offset as usize;
                    ggml_blk[1..33].copy_from_slice(&blk[code_off..code_off + 32]);
                    return magnitude_ggml::reference::dequantize_mxfp8_block(&ggml_blk, out);
                }
            }
        }
        Err(format!(
            "format '{}' has no magnitude_ggml::reference decoder",
            self.name
        ))
    }

    /// Generic plane-driven block decoder driven solely by `self.planes` (or `Dense` dtype).
    ///
    /// Strictly slices `block_bytes` to `self.bytes_per_block` so no read can ever
    /// cross past the block boundary (verified with `PROT_NONE` guard pages).
    pub fn decode_block_from_planes(
        &self,
        block_bytes: &[u8],
        out: &mut [f32],
    ) -> Result<(), String> {
        let need_bytes = self.bytes_per_block as usize;
        let need_elems = self.elems_per_block as usize;
        if block_bytes.len() < need_bytes {
            return Err(format!(
                "short block for '{}': need {need_bytes} bytes, got {}",
                self.name,
                block_bytes.len()
            ));
        }
        if out.len() < need_elems {
            return Err(format!(
                "short output for '{}': need {need_elems} elems, got {}",
                self.name,
                out.len()
            ));
        }
        let blk = &block_bytes[..need_bytes];

        if let RepresentationKind::Dense(dtype) = self.kind {
            out[0] = match dtype {
                DType::F32 => f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]),
                DType::F16 => f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])),
                DType::BF16 => bf16_to_f32(u16::from_le_bytes([blk[0], blk[1]])),
                DType::I32 => i32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]) as f32,
                other => {
                    return Err(format!(
                        "dense dtype {other:?} unsupported by decode_block_from_planes"
                    ))
                }
            };
            return Ok(());
        }

        let planes = self.planes.as_ref().ok_or_else(|| {
            format!(
                "format '{}' has no BlockPlaneLayout descriptor",
                self.name
            )
        })?;
        decode_planes(blk, planes, need_elems, out);
        Ok(())
    }

    /// Decode a complete stored tensor (including multi-block, multi-row
    /// `PackedRows` layouts such as `nvfp4g16a4@mma16` and `nvfp4g16@mma16`)
    /// into row-major `f32` values using the registry layout and `BlockPlaneLayout`.
    pub fn decode_stored_from_planes(
        &self,
        extents: &[u64],
        stored_bytes: &[u8],
        out: &mut [f32],
    ) -> Result<(), String> {
        let (&last_extent, leading) = extents
            .split_last()
            .ok_or_else(|| format!("format '{}': extents must be non-empty", self.name))?;
        let rows: usize = leading
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
            .ok_or_else(|| format!("format '{}': row count overflow", self.name))?;
        let cols = usize::try_from(last_extent)
            .map_err(|_| format!("format '{}': column extent overflow", self.name))?;
        let total_elems = rows
            .checked_mul(cols)
            .ok_or_else(|| format!("format '{}': element count overflow", self.name))?;
        if out.len() < total_elems {
            return Err(format!(
                "short output for '{}': need {total_elems} elems, got {}",
                self.name,
                out.len()
            ));
        }

        if matches!(&self.kind, RepresentationKind::PackedRows(_))
            && self.elems_per_block == crate::repack::GGUF_NVFP4_BLOCK_ELEMS as u32
            && self.planes.as_ref().is_some_and(|p| {
                p.code_semantics == CodeSemantics::FloatE2M1
                    && matches!(p.scale_layout, ScaleLayout::DirectUe4m3 { .. })
            })
        {
            if let Ok(layout) = self.resident_planes(extents) {
                return crate::repack::decode_resident_nvfp4(&layout, stored_bytes, out);
            }
        }

        let bpe = self.elems_per_block as usize;
        let bpb = self.bytes_per_block as usize;
        let blocks_per_row = cols.div_ceil(bpe);

        let owned_packets;
        let packet_bytes: &[u8] = match &self.kind {
            RepresentationKind::PackedRows(row_layout) => {
                let need = row_layout.bytes(extents).ok_or_else(|| {
                    format!(
                        "format '{}': invalid extents {extents:?} for PackedRowLayout",
                        self.name
                    )
                })? as usize;
                if stored_bytes.len() < need {
                    return Err(format!(
                        "short stored buffer for '{}': need {need} bytes, got {}",
                        self.name,
                        stored_bytes.len()
                    ));
                }
                owned_packets = row_layout.packets(extents, &stored_bytes[..need]);
                &owned_packets
            }
            _ => {
                let need = rows
                    .checked_mul(blocks_per_row)
                    .and_then(|n| n.checked_mul(bpb))
                    .ok_or_else(|| format!("format '{}': byte count overflow", self.name))?;
                if stored_bytes.len() < need {
                    return Err(format!(
                        "short stored buffer for '{}': need {need} bytes, got {}",
                        self.name,
                        stored_bytes.len()
                    ));
                }
                &stored_bytes[..need]
            }
        };

        let mut tmp = vec![0.0f32; bpe];
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let blk_idx = r * blocks_per_row + b;
                let blk = &packet_bytes[blk_idx * bpb..(blk_idx + 1) * bpb];
                self.decode_block_from_planes(blk, &mut tmp)?;
                let col_start = b * bpe;
                let count = (cols - col_start).min(bpe);
                let dst_start = r * cols + col_start;
                out[dst_start..dst_start + count].copy_from_slice(&tmp[..count]);
            }
        }
        Ok(())
    }
}

pub(crate) const fn dense_dtype_bytes(dtype: DType) -> u32 {
    match dtype {
        DType::Bool => 1,
        DType::F16 | DType::BF16 => 2,
        DType::F32 | DType::I32 | DType::U32 => 4,
        DType::U64 => 8,
    }
}

#[inline]
fn read_u16_le(blk: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([blk[off], blk[off + 1]])
}

#[inline]
fn extract_plane_bits(
    blk: &[u8],
    base_offset: u16,
    bit_width: u8,
    order: NibbleOrder,
    elem: usize,
) -> u8 {
    let base = base_offset as usize;
    let w = bit_width as usize;
    let mask = if w == 8 { 0xFFu8 } else { (1u8 << w) - 1 };
    match order {
        NibbleOrder::Sequential => {
            let bit_pos = elem * w;
            let byte_idx = base + (bit_pos >> 3);
            let shift = bit_pos & 7;
            if shift + w <= 8 {
                (blk[byte_idx] >> shift) & mask
            } else {
                let word = u16::from(blk[byte_idx]) | (u16::from(blk[byte_idx + 1]) << 8);
                ((word >> shift) as u8) & mask
            }
        }
        NibbleOrder::SplitHalves { half_elems } => {
            let slice_elems = half_elems as usize;
            let lanes_per_byte = 8 / w;
            let chunk_elems = lanes_per_byte * slice_elems;
            let chunk = elem / chunk_elems;
            let in_chunk = elem % chunk_elems;
            let slice = in_chunk / slice_elems;
            let lane = in_chunk % slice_elems;
            let byte = blk[base + chunk * slice_elems + lane];
            (byte >> (slice * w)) & mask
        }
        NibbleOrder::Interleaved128 => {
            let word = elem / 8;
            let slot = elem % 8;
            let nib = (slot % 4) * 2 + (slot / 4);
            let byte = blk[base + word * 4 + (nib / 2)];
            (byte >> ((nib % 2) * 4)) & 0x0F
        }
    }
}

/// Orthogonal 1x OCP/GGML 4-bit E2M1 decode (`{0.0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}`,
/// mapping `-0.0` (`0x8`) -> `+0.0`).
#[inline]
pub(crate) fn e2m1_to_f32(raw: u8) -> f32 {
    0.5 * f32::from(KVALUES_MXFP4[(raw & 0x0F) as usize])
}

/// Orthogonal 1x NVFP4 UE4M3 scale byte decode (`2.0 * ue4m3_to_f32_half`, matching
/// `seismic-codegen`'s `decode_ue4m3_to_f32` bit-for-bit across all 256 byte values).
#[inline]
pub(crate) fn ue4m3_to_f32(raw: u8) -> f32 {
    2.0 * ue4m3_to_f32_half(raw)
}

#[inline]
fn decode_code(semantics: CodeSemantics, raw: u8) -> f32 {
    match semantics {
        CodeSemantics::Unsigned => f32::from(raw),
        CodeSemantics::Offset(bias) => f32::from(i16::from(raw) - bias),
        CodeSemantics::SignedI8 => f32::from(raw as i8),
        CodeSemantics::Odd(k) => f32::from(2 * (i16::from(raw) - k) + 1),
        CodeSemantics::Table(table) => f32::from(table[usize::from(raw) % table.len()]),
        CodeSemantics::Grid { .. } => {
            unreachable!("grid codes must be decoded via GridCodes::code in decode_planes")
        }
        CodeSemantics::FloatE2M1 => e2m1_to_f32(raw),
        CodeSemantics::FloatE4M3 => e4m3_to_f32(raw),
    }
}

#[inline]
fn decode_coeff(semantics: CoeffSemantics, raw: u8) -> f32 {
    match semantics {
        CoeffSemantics::Unsigned => f32::from(raw),
        CoeffSemantics::Offset(bias) => f32::from(i16::from(raw) - bias),
        CoeffSemantics::SignedI8 => f32::from(raw as i8),
        CoeffSemantics::Odd(k) => f32::from(2 * (i16::from(raw) - k) + 1),
        CoeffSemantics::SignedLocalOdd {
            scale_bits,
            odd_offset,
        } => {
            let mask = (1u8 << scale_bits) - 1;
            f32::from(2 * (i16::from(raw & mask) - odd_offset) + 1)
        }
    }
}

#[inline]
fn decode_group_scale_bias(blk: &[u8], layout: ScaleLayout, sub: usize) -> (f32, Option<f32>) {
    match layout {
        ScaleLayout::DirectF16 {
            scale_offset,
            bias_offset,
        } => {
            let d = f16_to_f32(read_u16_le(blk, scale_offset as usize + sub * 2));
            let bias = bias_offset.map(|bf| {
                let m = f16_to_f32(read_u16_le(blk, bf.offset as usize + sub * 2));
                match bf.sign {
                    BiasSign::Add => m,
                    BiasSign::Sub => -m,
                }
            });
            (d, bias)
        }
        ScaleLayout::DirectBf16 {
            scale_offset,
            bias_offset,
        } => {
            let d = bf16_to_f32(read_u16_le(blk, scale_offset as usize + sub * 2));
            let bias = bias_offset.map(|bf| {
                let m = bf16_to_f32(read_u16_le(blk, bf.offset as usize + sub * 2));
                match bf.sign {
                    BiasSign::Add => m,
                    BiasSign::Sub => -m,
                }
            });
            (d, bias)
        }
        ScaleLayout::DirectF32 {
            scale_offset,
            bias_offset,
        } => {
            let off = scale_offset as usize + sub * 4;
            let d = f32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let bias = bias_offset.map(|bf| {
                let boff = bf.offset as usize + sub * 4;
                let m =
                    f32::from_le_bytes([blk[boff], blk[boff + 1], blk[boff + 2], blk[boff + 3]]);
                match bf.sign {
                    BiasSign::Add => m,
                    BiasSign::Sub => -m,
                }
            });
            (d, bias)
        }
        ScaleLayout::DirectUe4m3 { offset } => (ue4m3_to_f32(blk[offset as usize + sub]), None),
        ScaleLayout::DirectE8m0 { offset } => (e8m0_to_f32(blk[offset as usize + sub]), None),
        ScaleLayout::SuperF16Packed4ScaleMin {
            d_offset,
            dmin_offset,
            scales_offset,
        } => {
            let d = f16_to_f32(read_u16_le(blk, d_offset as usize));
            let dmin = f16_to_f32(read_u16_le(blk, dmin_offset as usize));
            let sc = blk[scales_offset as usize + sub];
            (d * f32::from(sc & 0x0F), Some(-(dmin * f32::from(sc >> 4))))
        }
        ScaleLayout::SuperF16Packed6ScaleMin {
            d_offset,
            dmin_offset,
            scales_offset,
        } => {
            let d = f16_to_f32(read_u16_le(blk, d_offset as usize));
            let dmin = f16_to_f32(read_u16_le(blk, dmin_offset as usize));
            let scales = &blk[scales_offset as usize..scales_offset as usize + 12];
            let (sc, mn) = if sub < 4 {
                (scales[sub] & 63, scales[sub + 4] & 63)
            } else {
                let s = (scales[sub + 4] & 0x0F) | ((scales[sub - 4] >> 6) << 4);
                let m = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
                (s, m)
            };
            (d * f32::from(sc), Some(-(dmin * f32::from(mn))))
        }
        ScaleLayout::SuperF16Packed6Offset32 {
            d_offset,
            scales_offset,
        } => {
            let d = f16_to_f32(read_u16_le(blk, d_offset as usize));
            let scales = &blk[scales_offset as usize..scales_offset as usize + 12];
            let lo = if sub < 8 {
                scales[sub] & 0x0F
            } else {
                scales[sub - 8] >> 4
            };
            let hi = (scales[8 + (sub % 4)] >> (2 * (sub / 4))) & 0x03;
            let sc = ((lo | (hi << 4)) as i8) - 32;
            (d * f32::from(sc), None)
        }
        ScaleLayout::SuperF16SignedI8 {
            d_offset,
            scales_offset,
        } => {
            let d = f16_to_f32(read_u16_le(blk, d_offset as usize));
            let sc = blk[scales_offset as usize + sub] as i8;
            (d * f32::from(sc), None)
        }
        ScaleLayout::HierarchicalPacked {
            scale_factor_offset,
            bias_factor_offset,
            factor_is_f32,
            factor_exponent,
            coeff_offset,
            coeff_bits,
            coeff_fields,
            coeff_semantics,
            subtract_bias,
            signed_bias_exponent,
        } => {
            let read_factor = |off: u16| -> f32 {
                let o = off as usize;
                if factor_is_f32 {
                    f32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]])
                } else {
                    f16_to_f32(read_u16_le(blk, o))
                }
            };
            let d = read_factor(scale_factor_offset);
            let fields = usize::from(coeff_fields.max(1));
            let sc_raw = extract_plane_bits(
                blk,
                coeff_offset,
                coeff_bits,
                NibbleOrder::Sequential,
                sub * fields,
            );
            let factor_pow = if factor_exponent != 0 {
                2.0f32.powi(i32::from(factor_exponent))
            } else {
                1.0f32
            };
            let sc_mag = decode_coeff(coeff_semantics, sc_raw);
            let scale = if factor_exponent != 0 {
                (d * sc_mag) * factor_pow
            } else {
                d * sc_mag
            };
            let bias = if let Some(be) = signed_bias_exponent {
                let signed_mag = match coeff_semantics {
                    CoeffSemantics::SignedLocalOdd { scale_bits, .. } => {
                        if ((sc_raw >> scale_bits) & 1) != 0 {
                            -sc_mag
                        } else {
                            sc_mag
                        }
                    }
                    _ => sc_mag,
                };
                let total_exp = i32::from(factor_exponent) + i32::from(be);
                let val = d * signed_mag;
                Some(if total_exp != 0 {
                    val * 2.0f32.powi(total_exp)
                } else {
                    val
                })
            } else {
                bias_factor_offset.map(|bo| {
                    let dmin = read_factor(bo);
                    let mn_raw = extract_plane_bits(
                        blk,
                        coeff_offset,
                        coeff_bits,
                        NibbleOrder::Sequential,
                        sub * fields + 1,
                    );
                    let val = if factor_exponent != 0 {
                        (dmin * decode_coeff(coeff_semantics, mn_raw)) * factor_pow
                    } else {
                        dmin * decode_coeff(coeff_semantics, mn_raw)
                    };
                    if subtract_bias { -val } else { val }
                })
            };
            (scale, bias)
        }
    }
}

fn decode_planes(blk: &[u8], planes: &BlockPlaneLayout, elems: usize, out: &mut [f32]) {
    let group = planes.group_elems as usize;
    if let CodeSemantics::Grid { grid, entry_bits } = planes.code_semantics {
        let base_bit = usize::from(planes.low_bits_offset) * 8;
        let width = usize::from(entry_bits);
        let grid_vals = seismic_lang::registry::GRID_VALUES as usize;
        for (elem, dst) in out.iter_mut().enumerate().take(elems) {
            let entry_idx = elem / grid_vals;
            let lane = (elem % grid_vals) as u32;
            let start_bit = base_bit + entry_idx * width;
            let mut entry_raw = 0u32;
            for bi in 0..width {
                let bit_pos = start_bit + bi;
                let bit = (blk[bit_pos / 8] >> (bit_pos % 8)) & 1;
                entry_raw |= u32::from(bit) << bi;
            }
            let q_val = grid.code(entry_raw, lane) as f32;
            let (scale, bias) = decode_group_scale_bias(blk, planes.scale_layout, elem / group);
            *dst = match bias {
                Some(b) => scale * q_val + b,
                None => scale * q_val,
            };
        }
        return;
    }
    for (elem, dst) in out.iter_mut().enumerate().take(elems) {
        let low = extract_plane_bits(
            blk,
            planes.low_bits_offset,
            planes.low_bits_width,
            planes.nibble_order,
            elem,
        );
        let high = match planes.high_bits_offset {
            Some(off) if planes.high_bits_width > 0 => extract_plane_bits(
                blk,
                off,
                planes.high_bits_width,
                planes.high_bits_order,
                elem,
            ),
            _ => 0,
        };
        let raw_code = if planes.high_bits_width > 0 {
            low | (high << planes.low_bits_width)
        } else {
            low
        };
        let q_val = decode_code(planes.code_semantics, raw_code);
        let (scale, bias) = decode_group_scale_bias(blk, planes.scale_layout, elem / group);
        *dst = match bias {
            Some(b) => scale * q_val + b,
            None => scale * q_val,
        };
    }
}

#[cfg(test)]
mod decoded_f16_layout_tests {
    use super::*;

    #[test]
    fn q8g32s_rows16_1x96_verifies_through_planar_scale_layout() {
        let fmt = OperandFormat::from_registry_name("q8g32s@rows16")
            .expect("q8g32s@rows16 must be registered");
        let extents = [1u64, 96u64];
        let RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("expected PackedRows for q8g32s@rows16");
        };
        let byte_len = row_layout.bytes(&extents).expect("valid extents") as usize;
        assert_eq!(byte_len, 112, "q8g32s@rows16 [1, 96] must occupy 112 bytes");

        // All-zero 112-byte row: not a multiple of 34-byte packet size, must pass via planar layout.
        let mut buf = vec![0u8; byte_len];
        fmt.verify_decoded_weight_fits_f16_for_extents(&extents, &buf)
            .expect("all-zero q8g32s@rows16 [1, 96] row must pass DecodedWeightFitsF16");

        // Write an overflowing F16 scale (1024.0f16 = 0x6400 -> 1024 * 127 = 130048 > 65504)
        // into group 2's scale slot in the scale plane (offset 96 + 2 * 2 = 100).
        let geom = row_layout.geometry(96).expect("valid row geometry");
        let scale_off = geom.offsets[1] as usize + 2 * 2;
        buf[scale_off..scale_off + 2].copy_from_slice(&0x6400u16.to_le_bytes());
        let err = fmt
            .verify_decoded_weight_fits_f16_for_extents(&extents, &buf)
            .expect_err("q8g32s@rows16 [1, 96] with scale=1024.0 must fail DecodedWeightFitsF16");
        assert!(
            err.contains("DecodedWeightFitsF16"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn direct_bias_field_distinguishes_presence_from_sign() {
        let repr = seismic_lang::registry::representation("gguf_q4_1").expect("gguf_q4_1");
        let base_planes = BlockPlaneLayout {
            low_bits_offset: 4,
            low_bits_width: 4,
            high_bits_offset: None,
            high_bits_width: 0,
            high_bits_order: NibbleOrder::Sequential,
            scale_offset: Some(0),
            scale_bits: 16,
            min_offset: Some(2),
            min_bits: 16,
            nibble_order: NibbleOrder::SplitHalves { half_elems: 16 },
            group_elems: 32,
            code_semantics: CodeSemantics::Unsigned,
            scale_layout: ScaleLayout::DirectF16 {
                scale_offset: 0,
                bias_offset: Some(BiasField {
                    offset: 2,
                    sign: BiasSign::Sub,
                }),
            },
        };
        let fmt_sub = OperandFormat::from_ggml(
            repr,
            seismic_lang::registry::representation_info(repr).kind.clone(),
            Encoding::Q4_1,
            Some(base_planes.clone()),
        )
        .unwrap();
        // Scale = 1.0 (0x3c00), bias = 65504.0 (0x7bff), code max = 15 ->
        // max |decoded| = 1.0 * 15 + 65504.0 = 65519.0 > 65504.0: MUST fail F16 check
        // even though sign is BiasSign::Sub!
        let mut blk = [0u8; 20];
        blk[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        blk[2..4].copy_from_slice(&0x7bffu16.to_le_bytes());
        assert!(
            fmt_sub.verify_decoded_weight_fits_f16(&blk).is_err(),
            "Sub bias must still be scanned and counted in DecodedWeightFitsF16"
        );
        // Decode sign must negate the bias for BiasSign::Sub.
        let mut out = [0.0f32; 32];
        blk[2..4].copy_from_slice(&0x4000u16.to_le_bytes()); // f16 2.0
        blk[4] = 0x03; // elem 0 = 3
        fmt_sub.decode_block_from_planes(&blk, &mut out).unwrap();
        assert_eq!(out[0], 1.0 * 3.0 - 2.0);

        // Absent bias (bias_offset: None) must NOT read bytes at scale_offset + 2
        // even if those bytes contain NaN (0x7e00).
        let mut no_bias_planes = base_planes;
        no_bias_planes.scale_layout = ScaleLayout::DirectF16 {
            scale_offset: 0,
            bias_offset: None,
        };
        no_bias_planes.min_offset = None;
        let fmt_no_bias = OperandFormat::from_ggml(
            repr,
            seismic_lang::registry::representation_info(repr).kind.clone(),
            Encoding::Q4_1,
            Some(no_bias_planes),
        )
        .unwrap();
        blk[2..4].copy_from_slice(&0x7e00u16.to_le_bytes()); // NaN at scale_offset + 2
        fmt_no_bias
            .verify_decoded_weight_fits_f16(&blk)
            .expect("absent bias must not read scale_offset + 2");
    }

    #[test]
    fn interleaved128_physical_mapping_matches_extract_plane_bits_and_fails_closed() {
        let repr = seismic_lang::registry::representation("gguf_q4_0").expect("gguf_q4_0");
        let planes = BlockPlaneLayout {
            low_bits_offset: 2,
            low_bits_width: 4,
            high_bits_offset: None,
            high_bits_width: 0,
            high_bits_order: NibbleOrder::Sequential,
            scale_offset: Some(0),
            scale_bits: 16,
            min_offset: None,
            min_bits: 0,
            nibble_order: NibbleOrder::Interleaved128,
            group_elems: 32,
            code_semantics: CodeSemantics::Offset(8),
            scale_layout: ScaleLayout::DirectF16 {
                scale_offset: 0,
                bias_offset: None,
            },
        };
        let fmt = OperandFormat::from_ggml(
            repr,
            seismic_lang::registry::representation_info(repr).kind.clone(),
            Encoding::Q4_0,
            Some(planes.clone()),
        )
        .unwrap();
        let mappings = fmt
            .physical_mappings(32, 16, None)
            .expect("4-bit Interleaved128 must produce exact GF(2) mapping");
        assert_eq!(mappings.len(), 1);
        let inner = &mappings[0].inner;
        let seq = crate::layout::LinearLayoutF2::from_sequential_codes(4, 32).unwrap();
        assert_ne!(
            inner, &seq,
            "Interleaved128 physical mapping must not silently emit Sequential"
        );

        // Exhaustively verify every (word, bit_in_word) matches extract_plane_bits.
        let mut blk = [0u8; 18];
        for (i, b) in blk[2..].iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(37)).wrapping_add(13);
        }
        for word in 0..4u64 {
            let word_bytes = u32::from_le_bytes([
                blk[2 + (word as usize) * 4],
                blk[2 + (word as usize) * 4 + 1],
                blk[2 + (word as usize) * 4 + 2],
                blk[2 + (word as usize) * 4 + 3],
            ]);
            for bit_in_word in 0..32u64 {
                let in_vec = bit_in_word | (word << 5);
                let out_vec = inner.apply(in_vec);
                let code_bit = (out_vec & 0x3) as u8;
                let elem = (out_vec >> 2) as usize;
                let expected_bit =
                    (extract_plane_bits(&blk, 2, 4, NibbleOrder::Interleaved128, elem) >> code_bit)
                        & 1;
                let actual_bit = ((word_bytes >> bit_in_word) & 1) as u8;
                assert_eq!(
                    actual_bit, expected_bit,
                    "Interleaved128 mismatch at word={word}, bit_in_word={bit_in_word} -> elem={elem}, code_bit={code_bit}"
                );
            }
        }

        // Non-4-bit Interleaved128 must fail closed with Err.
        let mut bad_planes = planes;
        bad_planes.low_bits_width = 2;
        let bad_fmt = OperandFormat::from_ggml(
            repr,
            seismic_lang::registry::representation_info(repr).kind.clone(),
            Encoding::Q4_0,
            Some(bad_planes),
        )
        .unwrap();
        assert!(
            bad_fmt.physical_mappings(32, 16, None).is_err(),
            "non-4-bit Interleaved128 must fail closed"
        );
    }

    #[test]
    fn hierarchical_packed_kquants_rows16_verify_valid_and_reject_overflow() {
        // Every resident K-quant `@rows16` format uses `ScaleLayout::HierarchicalPacked`.
        for name in [
            "q2k@rows16",
            "q3k@rows16",
            "q4k@rows16",
            "q5k@rows16",
            "q6k@rows16",
        ] {
            let fmt = OperandFormat::from_registry_name(name)
                .unwrap_or_else(|e| panic!("{name} must be registered: {e}"));
            let extents = [2u64, 512u64];
            let RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
                panic!("expected PackedRows for {name}");
            };
            let planes = fmt.planes().expect("quantized planes");
            let ScaleLayout::HierarchicalPacked {
                scale_factor_offset,
                bias_factor_offset,
                factor_is_f32,
                coeff_offset,
                ..
            } = planes.scale_layout
            else {
                panic!("expected HierarchicalPacked for {name}, got {:?}", planes.scale_layout);
            };
            assert!(!factor_is_f32, "{name} super-block factors are f16");

            // Helper to write a packet-space byte slice into `(row, packet)` of a `Rows16` buffer.
            let geom = row_layout.geometry(extents[1]).expect("valid row geometry");
            let write_pkt_field = |buf: &mut [u8], row: u64, packet: u64, pkt_off: u16, data: &[u8]| {
                for (plane_idx, rp) in row_layout.planes.iter().enumerate() {
                    if let seismic_lang::registry::RowPlaneContent::Groups {
                        planes: pkt_planes,
                        ..
                    } = &rp.content
                    {
                        let mut dst_off = (row * geom.stride
                            + geom.offsets[plane_idx]
                            + packet * u64::from(rp.bytes_per_group))
                            as usize;
                        for &pp_idx in pkt_planes {
                            let pp = &row_layout.packet.planes[pp_idx as usize];
                            let len = pp.bytes_per_group as usize;
                            let pp_start = pp.offset as usize;
                            let pp_end = pp_start + len;
                            let want = pkt_off as usize;
                            if want >= pp_start && want + data.len() <= pp_end {
                                let rel = want - pp_start;
                                buf[dst_off + rel..dst_off + rel + data.len()]
                                    .copy_from_slice(data);
                                return;
                            }
                            dst_off += len;
                        }
                    }
                }
                panic!("{name}: failed to locate packet offset {pkt_off} in Rows16 group planes");
            };

            let byte_len = row_layout.bytes(&extents).expect("valid extents") as usize;

            // 1. Valid buffer: small f16 super-scale (1.0 = 0x3c00) + non-zero coeffs fits F16.
            let mut valid = vec![0u8; byte_len];
            for row in 0..2 {
                for pkt in 0..2 {
                    write_pkt_field(&mut valid, row, pkt, scale_factor_offset, &0x3c00u16.to_le_bytes());
                    if let Some(bo) = bias_factor_offset {
                        write_pkt_field(&mut valid, row, pkt, bo, &0x3800u16.to_le_bytes());
                    }
                    write_pkt_field(&mut valid, row, pkt, coeff_offset, &[0x03u8]);
                }
            }
            fmt.verify_decoded_weight_fits_f16_for_extents(&extents, &valid)
                .unwrap_or_else(|e| panic!("{name} valid buffer must pass: {e}"));

            // 2. Overflow via scale: f16 max (65504.0 = 0x7bff) + non-zero sub-scale coeff -> rejected.
            let mut overflow_scale = valid.clone();
            write_pkt_field(
                &mut overflow_scale,
                1,
                1,
                scale_factor_offset,
                &0x7bffu16.to_le_bytes(),
            );
            // Set coeff byte 0 to 0x7F (non-zero for Unsigned, Offset(32), and SignedI8).
            write_pkt_field(&mut overflow_scale, 1, 1, coeff_offset, &[0x7Fu8]);
            let err = fmt
                .verify_decoded_weight_fits_f16_for_extents(&extents, &overflow_scale)
                .expect_err(&format!("{name} overflowing scale must be rejected"));
            assert!(err.contains("DecodedWeightFitsF16"), "{name}: unexpected error {err}");

            // 3. Overflow via bias (for formats with bias_factor_offset: q2k/q4k/q5k):
            if let Some(bo) = bias_factor_offset {
                let mut overflow_bias = valid.clone();
                write_pkt_field(&mut overflow_bias, 0, 1, bo, &0x7bffu16.to_le_bytes());
                // Set first two bytes of coeff plane to 0xFF so both scale and bias coeffs are non-zero.
                write_pkt_field(&mut overflow_bias, 0, 1, coeff_offset, &[0xFFu8, 0xFFu8]);
                let err = fmt
                    .verify_decoded_weight_fits_f16_for_extents(&extents, &overflow_bias)
                    .expect_err(&format!("{name} overflowing bias must be rejected"));
                assert!(err.contains("DecodedWeightFitsF16"), "{name}: unexpected error {err}");
            }

            // 4. Non-finite super-scale (NaN = 0x7e00) must fail closed even with zero coeffs.
            let mut nan_scale = vec![0u8; byte_len];
            write_pkt_field(&mut nan_scale, 0, 0, scale_factor_offset, &0x7e00u16.to_le_bytes());
            let err = fmt
                .verify_decoded_weight_fits_f16_for_extents(&extents, &nan_scale)
                .expect_err(&format!("{name} NaN super-scale must be rejected"));
            assert!(err.contains("non-finite"), "{name}: unexpected error {err}");
        }
    }

    #[test]
    fn direct_e8m0_mxfp4g32_rows16_verifies_valid_and_rejects_overflow_and_nan() {
        let fmt = OperandFormat::from_registry_name("mxfp4g32@rows16")
            .expect("mxfp4g32@rows16 must be registered");
        let extents = [2u64, 96u64];
        let RepresentationKind::PackedRows(row_layout) = fmt.kind() else {
            panic!("expected PackedRows for mxfp4g32@rows16");
        };
        let geom = row_layout.geometry(extents[1]).expect("valid row geometry");
        let byte_len = row_layout.bytes(&extents).expect("valid extents") as usize;
        let scale_plane_idx = row_layout
            .planes
            .iter()
            .position(|rp| matches!(rp.content, seismic_lang::registry::RowPlaneContent::Groups { .. }))
            .expect("mxfp4g32@rows16 must have Groups scale plane");

        let scale_off = |row: u64, pkt: u64| -> usize {
            (row * geom.stride
                + geom.offsets[scale_plane_idx]
                + pkt * u64::from(row_layout.planes[scale_plane_idx].bytes_per_group))
                as usize
        };

        // 1. Valid: E8M0 = 140 -> scale = 2^(140-127) = 8192.0; 8192 * 6.0 = 49152.0 <= 65504.0.
        let mut buf = vec![0u8; byte_len];
        for row in 0..2 {
            for pkt in 0..3 {
                buf[scale_off(row, pkt)] = 140;
            }
        }
        fmt.verify_decoded_weight_fits_f16_for_extents(&extents, &buf)
            .expect("mxfp4g32@rows16 with E8M0=140 (49152 <= 65504) must pass");

        // 2. Overflow: E8M0 = 141 -> scale = 2^14 = 16384.0; 16384 * 6.0 = 98304.0 > 65504.0.
        let mut overflow = buf.clone();
        overflow[scale_off(1, 2)] = 141;
        let err = fmt
            .verify_decoded_weight_fits_f16_for_extents(&extents, &overflow)
            .expect_err("mxfp4g32@rows16 with E8M0=141 (98304 > 65504) must fail");
        assert!(err.contains("DecodedWeightFitsF16"), "unexpected error: {err}");

        // 3. NaN: E8M0 = 0xFF -> NaN -> must fail closed.
        let mut nan_buf = buf;
        nan_buf[scale_off(0, 1)] = 0xFF;
        let err = fmt
            .verify_decoded_weight_fits_f16_for_extents(&extents, &nan_buf)
            .expect_err("mxfp4g32@rows16 with E8M0=0xFF (NaN) must fail");
        assert!(err.contains("non-finite"), "unexpected error: {err}");
    }
}
