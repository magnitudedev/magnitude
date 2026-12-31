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
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    BF16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Nvfp4,
    Q1_0,
    Q2_0,
    /// OCP E4M3, one byte a value with no block scale; a weight's scales, when it has them,
    /// are a tensor of their own.
    F8E4M3,
    /// Elastic Matryoshka SignSwap trellis (`L=10, K=4, V=4`, `8:4:2:1` binary planes,
    /// `G=256`, `RHT256`). Tensor type IDs live in the private `10100 + bits` namespace:
    /// - `EQ1..EQ4` (`10101..10104`): `[ TrellisBank(p) ]` (`35 / 68 / 101 / 134 B/256w`)
    /// - `EQ5..EQ8` (`10105..10108`): `[ TrellisBank(4) | TrellisBank(p - 4) ]`
    ///   (`169 / 202 / 235 / 268 B/256w`, strictly nested Dual-Bank with zero extra LUTs)
    Elastic1,
    Elastic2,
    Elastic3,
    Elastic4,
    Elastic5,
    Elastic6,
    Elastic7,
    Elastic8,
    /// Temporary read-only compatibility for legacy V3 zero-LUT residual Elastic blocks
    /// stored on wire tag `10106` (`197 B/256w`, public `Qwen4-35B-A3B-Magnitude`) and
    /// `10108` (`263 B/256w`). `from_id` always returns canonical Dual-Bank
    /// `Elastic6`/`Elastic8`; the GGUF reader selects these only when a tensor's span
    /// unambiguously matches `197 B` / `263 B` per 256w block.
    Elastic6Legacy,
    Elastic8Legacy,
}

impl Encoding {
    /// Every encoding, in ggml id order (canonical Dual-Bank `EQ1..EQ8`, followed by
    /// read-only legacy compatibility variants `Elastic6Legacy`/`Elastic8Legacy`).
    pub const ALL: [Self; 46] = [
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
        Self::Elastic5,
        Self::Elastic6,
        Self::Elastic7,
        Self::Elastic8,
        Self::Elastic6Legacy,
        Self::Elastic8Legacy,
    ];

    /// The GGUF/ggml wire type ID for `self`. Legacy compatibility variants share the
    /// canonical wire IDs `10106` (`EQ6`) and `10108` (`EQ8`) without burning extra IDs.
    pub const fn ggml_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::Iq1M => 29,
            Self::BF16 => 30,
            Self::Tq1_0 => 34,
            Self::Tq2_0 => 35,
            Self::Mxfp4 => 39,
            Self::Nvfp4 => 40,
            Self::Q1_0 => 41,
            Self::Q2_0 => 42,
            Self::F8E4M3 => 43,
            Self::Elastic1 => 10101,
            Self::Elastic2 => 10102,
            Self::Elastic3 => 10103,
            Self::Elastic4 => 10104,
            Self::Elastic5 => 10105,
            Self::Elastic6 | Self::Elastic6Legacy => 10106,
            Self::Elastic7 => 10107,
            Self::Elastic8 | Self::Elastic8Legacy => 10108,
        }
    }

    /// Temporary legacy read-only encoding sharing the same GGUF wire ID as `self`, if any.
    pub const fn legacy_compat(self) -> Option<Self> {
        match self {
            Self::Elastic6 => Some(Self::Elastic6Legacy),
            Self::Elastic8 => Some(Self::Elastic8Legacy),
            _ => None,
        }
    }

    /// Whether `self` is an Elastic trellis weight encoding (`EQ1..EQ8` or legacy `EQ6`/`EQ8`).
    pub const fn is_elastic(self) -> bool {
        matches!(
            self,
            Self::Elastic1
                | Self::Elastic2
                | Self::Elastic3
                | Self::Elastic4
                | Self::Elastic5
                | Self::Elastic6
                | Self::Elastic7
                | Self::Elastic8
                | Self::Elastic6Legacy
                | Self::Elastic8Legacy
        )
    }

    /// The canonical encoding of ggml type id `id`; `None` for an id no GGUF file may
    /// store. For `10106` and `10108`, returns canonical Dual-Bank `Elastic6` / `Elastic8`.
    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            16 => Some(Self::Iq2Xxs),
            17 => Some(Self::Iq2Xs),
            18 => Some(Self::Iq3Xxs),
            19 => Some(Self::Iq1S),
            20 => Some(Self::Iq4Nl),
            21 => Some(Self::Iq3S),
            22 => Some(Self::Iq2S),
            23 => Some(Self::Iq4Xs),
            24 => Some(Self::I8),
            25 => Some(Self::I16),
            26 => Some(Self::I32),
            27 => Some(Self::I64),
            28 => Some(Self::F64),
            29 => Some(Self::Iq1M),
            30 => Some(Self::BF16),
            34 => Some(Self::Tq1_0),
            35 => Some(Self::Tq2_0),
            39 => Some(Self::Mxfp4),
            40 => Some(Self::Nvfp4),
            41 => Some(Self::Q1_0),
            42 => Some(Self::Q2_0),
            43 => Some(Self::F8E4M3),
            10101 => Some(Self::Elastic1),
            10102 => Some(Self::Elastic2),
            10103 => Some(Self::Elastic3),
            10104 => Some(Self::Elastic4),
            10105 => Some(Self::Elastic5),
            10106 => Some(Self::Elastic6),
            10107 => Some(Self::Elastic7),
            10108 => Some(Self::Elastic8),
            _ => None,
        }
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
            Self::Elastic5 => "EQ5",
            Self::Elastic6 => "EQ6",
            Self::Elastic7 => "EQ7",
            Self::Elastic8 => "EQ8",
            Self::Elastic6Legacy => "EQ6_LEGACY",
            Self::Elastic8Legacy => "EQ8_LEGACY",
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
            | Self::Elastic5
            | Self::Elastic6
            | Self::Elastic7
            | Self::Elastic8
            | Self::Elastic6Legacy
            | Self::Elastic8Legacy => 256,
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
            Self::Elastic5 => 169,
            Self::Q5K => 176,
            Self::Elastic6Legacy => 197,
            Self::Elastic6 => 202,
            Self::Q6K => 210,
            Self::Elastic7 => 235,
            Self::Elastic8Legacy => 263,
            Self::Elastic8 => 268,
            Self::Q8K => 292,
        }
    }
}
