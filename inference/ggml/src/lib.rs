//! The ggml tensor types a GGUF file stores, their block geometry, and ggml's
//! lookup tables (`tables`): the one statement of them the GGUF reader, the
//! kernel registry and every backend's native library read.

use serde::{Deserialize, Serialize};

pub mod tables;

/// Canonical fixed seed (`"RHT2"`) selecting the universal 256-bit `RHT256`
/// diagonal sign mask (`RHT256_NEG_MASK`) shared across all layers and roles.
pub const RHT256_FIXED_SEED: u64 = 0x5248_5432;

/// Universal fixed 256-bit `RHT256` negate mask (8 little-endian `u32` words):
/// bit `i % 32` of word `i / 32` equals `1` iff element `i % 256` flips its
/// IEEE-754 sign bit (`^ 0x8000_0000`) before the first WHT256 butterfly stage.
pub const RHT256_NEG_MASK: [u32; 8] = [
    0x20BC_34D8, 0xF2B4_2B43, 0x7C17_2A2E, 0x06F6_B8B3,
    0x927E_0481, 0xA67B_A805, 0x2A8A_92A0, 0x363B_B1DB,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum Encoding {
    // Numeric IDs, block element counts, and serialized block sizes below are
    // pinned to ggml/llama.cpp commit
    // cd959bae99ff4bed22bef2604f45241c09bbb8c8 (v0.9.0):
    //   ggml/include/ggml.h (`enum ggml_type`)
    //   ggml/src/ggml-common.h (`QK_*` and `block_*` definitions)
    // Every type a GGUF file can store is listed, so any valid header
    // parses. Keep this container description independent from numerical
    // import support: accepting a directory entry does not imply that an
    // execution backend can decode it. Retired ids (4, 5, 31-33, 36-38) are
    // not valid in GGUF files.
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    BF16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Mxfp4 = 39,
    Nvfp4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    /// OCP E4M3, one byte a value with no block scale; a weight's scales, when it has them,
    /// are a tensor of their own.
    F8E4M3 = 43,
    /// Elastic Matryoshka SignSwap trellis (`L=10, K=4, V=4`, `8:4:2:1` binary planes,
    /// 1 UE4M3 scale + packed 10-bit init states + `p * 32` B MSB-first nibble planes per 256w).
    /// Tensor type IDs live in the private `10100 + bits` namespace (`10105`/`10107` reserved
    /// for `EQ5`/`EQ7`).
    Elastic1 = 10101,
    Elastic2 = 10102,
    Elastic3 = 10103,
    Elastic4 = 10104,
    /// Residual Elastic zero-LUT Chunk 1 per 256w:
    /// - `Elastic6` (`197 B`, 6.156 bpw): `Elastic2` Chunk 0 (`68 B`, 2 LUTs) + 1 B relative
    ///   UE4M3 scale `S_lo = (S_hi / 16) * UE4M3(bytes[68])` + 128 B packed 4-bit symmetric
    ///   mid-riser residual `q_lo = 2*c - 15` (`bytes[69..197]`).
    /// - `Elastic8` (`263 B`, 8.219 bpw): `Elastic4` Chunk 0 (`134 B`, 4 LUTs) + 1 B relative
    ///   UE4M3 scale `S_lo = (S_hi / 16) * UE4M3(bytes[134])` + 128 B packed 4-bit symmetric
    ///   mid-riser residual `q_lo = 2*c - 15` (`bytes[135..263]`).
    Elastic6 = 10106,
    Elastic8 = 10108,
}

impl Encoding {
    /// Every encoding, in ggml id order.
    pub const ALL: [Self; 42] = [
        Self::F32,
        Self::F16,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q8_1,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
        Self::Q8K,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq1S,
        Self::Iq4Nl,
        Self::Iq3S,
        Self::Iq2S,
        Self::Iq4Xs,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F64,
        Self::Iq1M,
        Self::BF16,
        Self::Tq1_0,
        Self::Tq2_0,
        Self::Mxfp4,
        Self::Nvfp4,
        Self::Q1_0,
        Self::Q2_0,
        Self::F8E4M3,
        Self::Elastic1,
        Self::Elastic2,
        Self::Elastic3,
        Self::Elastic4,
        Self::Elastic6,
        Self::Elastic8,
    ];

    /// Whether `self` is an Elastic trellis weight encoding (`EQ1..EQ8`).
    pub const fn is_elastic(self) -> bool {
        matches!(
            self,
            Self::Elastic1
                | Self::Elastic2
                | Self::Elastic3
                | Self::Elastic4
                | Self::Elastic6
                | Self::Elastic8
        )
    }

    /// The encoding of ggml type id `id`; `None` for an id no GGUF file may
    /// store.
    pub fn from_id(id: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|encoding| *encoding as u32 == id)
    }

    /// The ggml type name (`ggml_type_name`), as GGUF tooling prints it.
    pub const fn ggml_name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::Iq1M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::Mxfp4 => "MXFP4",
            Self::Nvfp4 => "NVFP4",
            Self::Q1_0 => "Q1_0",
            Self::Q2_0 => "Q2_0",
            Self::F8E4M3 => "F8_E4M3",
            Self::Elastic1 => "EQ1",
            Self::Elastic2 => "EQ2",
            Self::Elastic3 => "EQ3",
            Self::Elastic4 => "EQ4",
            Self::Elastic6 => "EQ6",
            Self::Elastic8 => "EQ8",
        }
    }

    pub const fn block_elements(self) -> u64 {
        match self {
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::F64
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F8E4M3 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::Iq4Nl
            | Self::Mxfp4 => 32,
            Self::Nvfp4 | Self::Q2_0 => 64,
            Self::Q1_0 => 128,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3Xxs
            | Self::Iq3S
            | Self::Iq1S
            | Self::Iq1M
            | Self::Iq4Xs
            | Self::Tq1_0
            | Self::Tq2_0
            | Self::Elastic1
            | Self::Elastic2
            | Self::Elastic3
            | Self::Elastic4
            | Self::Elastic6
            | Self::Elastic8 => 256,
        }
    }

    pub const fn block_bytes(self) -> u64 {
        match self {
            Self::I8 | Self::F8E4M3 => 1,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::Q4_0 | Self::Iq4Nl | Self::Q1_0 | Self::Q2_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Mxfp4 => 17,
            Self::Elastic1 => 35,
            Self::Nvfp4 => 36,
            Self::Iq1S => 50,
            Self::Tq1_0 => 54,
            Self::Iq1M => 56,
            Self::Iq2Xxs | Self::Tq2_0 => 66,
            Self::Elastic2 => 68,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Q2K => 84,
            Self::Iq3Xxs => 98,
            Self::Elastic3 => 101,
            Self::Q3K | Self::Iq3S => 110,
            Self::Elastic4 => 134,
            Self::Iq4Xs => 136,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Elastic6 => 197,
            Self::Q6K => 210,
            Self::Elastic8 => 263,
            Self::Q8K => 292,
        }
    }
}
