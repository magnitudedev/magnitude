//! `MetalDeviceInfo`: every Metal-specific target capability and limit planning and native
//! compilation consume, gathered once at device open (spec §4.1).
//!
//! These are immutable observations, not a live device or native artifact.
//! Pipeline-specific resource limits still come from authoritative reflection
//! after compilation. Device discovery alone does not establish that every
//! constructible kernel satisfies those limits.

use seismic_lang::types::DType;
use std::collections::BTreeSet;

pub use seismic_lang::device::metal::Properties;

/// Vendor GPU families are observations used to derive device capabilities; they never
/// appear in kernel source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MetalFamily {
    Metal3,
    Metal4,
    Apple(u8),
    Mac2,
}

impl MetalFamily {
    pub fn label(self) -> String {
        match self {
            Self::Metal3 => "metal3".into(),
            Self::Metal4 => "metal4".into(),
            Self::Apple(generation) => format!("apple{generation}"),
            Self::Mac2 => "mac2".into(),
        }
    }
}

/// The Metal Shading Language version the device's compiler accepts, as
/// established by a compile probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum LanguageVersion {
    V2_3,
    V2_4,
    V3_0,
    V3_1,
    V3_2,
    V4_0,
    V4_1,
}

impl LanguageVersion {
    pub fn label(self) -> &'static str {
        match self {
            Self::V2_3 => "2.3",
            Self::V2_4 => "2.4",
            Self::V3_0 => "3.0",
            Self::V3_1 => "3.1",
            Self::V3_2 => "3.2",
            Self::V4_0 => "4.0",
            Self::V4_1 => "4.1",
        }
    }
}

/// One multiply-accumulate dtype combination the native compiler accepts
/// for `simdgroup_multiply_accumulate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct MatrixCombination {
    pub accumulator: DType,
    pub left: DType,
    pub right: DType,
}

/// A 32³ homogeneous MPP pipeline that formed at the requested scope.
/// Formation alone says nothing about its hardware instruction path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct TensorGeometry {
    pub element: TensorElement,
    pub scope: TensorScope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum TensorElement { Half, Bfloat, SignedByte }

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum TensorScope {
    Simdgroup,
    Threadgroup(std::num::NonZeroU8),
}

/// Complete Metal capabilities and limits of one device.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalDeviceInfo {
    pub(crate) device_name: String,
    pub(crate) architecture: String,
    /// Exact operating-system build string returned by `NSProcessInfo`; the
    /// Metal compiler/runtime and display driver ship as part of this image.
    pub(crate) operating_system: String,
    pub(crate) registry_id: u64,
    pub(crate) unified_memory: bool,
    pub(crate) families: BTreeSet<MetalFamily>,
    pub(crate) language: LanguageVersion,
    /// `MTLDevice.maxThreadsPerThreadgroup`, per axis.
    pub(crate) max_threads_per_threadgroup: [u64; 3],
    /// Device-wide ceiling on total threads per threadgroup, observed from a
    /// trivial compute pipeline's `maxTotalThreadsPerThreadgroup` (<= 1024).
    pub(crate) max_total_threads_per_threadgroup: u64,
    /// `MTLDevice.maxBufferLength`.
    pub max_buffer_bytes: u64,
    /// `MTLDevice.heapBufferSizeAndAlignWithLength:options:` alignment for
    /// the shared buffer class used by the production allocator.
    pub buffer_alignment: u64,
    /// Scalar dtypes the compiler accepts in `simd_sum/max/min/shuffle`.
    pub(crate) scalar_collective_dtypes: BTreeSet<DType>,
    /// Whether `bfloat` arithmetic compiles at the probed language version.
    pub(crate) bfloat_arithmetic: bool,
    /// Element dtypes accepted for `simdgroup_matrix` declaration, load and
    /// store.
    pub(crate) matrix_dtypes: BTreeSet<DType>,
    /// Multiply-accumulate combinations the compiler accepts.
    pub(crate) matrix_combinations: BTreeSet<MatrixCombination>,
    pub(crate) tensor_geometries: BTreeSet<TensorGeometry>,
    /// The device's properties (`seismic_lang::device::metal`): its
    /// threadgroup memory and whether it executes Metal 4 tensor operations
    /// (`matmul2d` on threadgroup and device tensors into cooperative
    /// destinations) on its matrix hardware.
    pub(crate) properties: Properties,
    /// Buffer argument-table entries of one compute pipeline (Metal: 31).
    pub(crate) argument_table_entries: u32,
    /// Argument-table entries this backend reserves for its own kernel
    /// arguments (parameter words, side/status, participant scratch, and
    /// register scratch).
    pub(crate) reserved_argument_entries: u32,
    pub(crate) backend_revision: &'static str,
}

/// Buffer entries of one compute pipeline's argument table.
pub const ARGUMENT_TABLE_ENTRIES: u32 = 31;
/// Entries this backend reserves beyond the kernel's bindings: the
/// parameter word block, the side (status + result slots) block, the
/// participant scratch block, and the register scratch block.
pub const RESERVED_ARGUMENT_ENTRIES: u32 = 4;
/// The emitted MSL launch ABI represents grid coordinates with `uint3`.
/// This is a language-level representability bound, not a guessed hardware
/// limit.
pub const MSL_GRID_INDEX_MAX: u64 = u32::MAX as u64;
/// Architectural Metal `MTLComputeCommandEncoder::setBytes:length:atIndex:`
/// inline parameter byte limit.
pub const MAX_SET_BYTES_LENGTH: u32 = 4096;

impl MetalDeviceInfo {
    /// The device identity fields that distinguish GPU performance behavior, for keying
    /// per-device native tuning: device, architecture and families.
    pub fn tuning_material(&self) -> String {
        let families = self
            .families
            .iter()
            .map(|family| family.label())
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "metal;{};{};{families}",
            self.device_name, self.architecture
        )
    }

    /// The operating-system build that ships the Metal compiler.
    pub fn operating_system(&self) -> &str {
        &self.operating_system
    }

    /// The device's properties.
    pub fn properties(&self) -> &Properties {
        &self.properties
    }

    /// `MTLDevice.maxThreadsPerThreadgroup`, per axis `[x, y, z]`.
    pub fn max_threads_per_threadgroup(&self) -> [u64; 3] {
        self.max_threads_per_threadgroup
    }

    /// Device-wide ceiling on total threads per threadgroup observed from a
    /// compute pipeline's `maxTotalThreadsPerThreadgroup`.
    pub fn max_total_threads_per_threadgroup(&self) -> u64 {
        self.max_total_threads_per_threadgroup
    }

    /// Whether `bfloat` arithmetic compiled at the probed language version.
    pub fn bfloat_arithmetic(&self) -> bool {
        self.bfloat_arithmetic
    }

    /// Highest observed Apple Silicon GPU family generation (`7` for M1, `8`
    /// for M2, `9` for M3, `10` for M4/M5), or `0` if none was observed.
    pub fn apple_gpu_family(&self) -> u8 {
        self.families
            .iter()
            .filter_map(|family| match family {
                MetalFamily::Apple(generation) => Some(*generation),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// Multiply-accumulate combinations the Metal compiler accepted during probing.
    pub fn matrix_combinations(&self) -> &BTreeSet<MatrixCombination> {
        &self.matrix_combinations
    }

    /// Whether Metal 4 NAX `32x32x32` `S8 x S8 -> S32` `matmul2d` formed a
    /// compute pipeline on this GPU during device probing.
    pub fn tensor_int8_matmul_forms(&self) -> bool {
        self.tensor_geometries.iter().any(|g| g.element == TensorElement::SignedByte)
    }

    pub fn tensor_geometries(&self) -> &BTreeSet<TensorGeometry> {
        &self.tensor_geometries
    }

    /// The Metal Shading Language version accepted by the device's compiler.
    pub fn language(&self) -> LanguageVersion {
        self.language
    }

    /// Whether the Metal 3.2 `coherent(system)` capability is available above
    /// the Metal 3.1 baseline.
    pub fn supports_coherent_system(&self) -> bool {
        self.language >= LanguageVersion::V3_2
    }

    /// Whether Metal 4.0 NAX (`matmul2d` tensor operations) is available above
    /// the Metal 3.1 baseline.
    pub fn supports_nax(&self) -> bool {
        self.language >= LanguageVersion::V4_0 && self.properties.tensor_ops.holds()
    }

    /// Every device capability and limit, serialized deterministically for the profile fingerprint.
    pub fn fingerprint_material(&self) -> String {
        let families = self
            .families
            .iter()
            .map(|family| family.label())
            .collect::<Vec<_>>()
            .join(",");
        let dtypes = |set: &BTreeSet<DType>| {
            set.iter()
                .map(|dtype| dtype.name())
                .collect::<Vec<_>>()
                .join(",")
        };
        let combinations = self
            .matrix_combinations
            .iter()
            .map(|c| {
                format!(
                    "{}:{}:{}",
                    c.accumulator.name(),
                    c.left.name(),
                    c.right.name()
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "backend={};arch={};os={};unified={};families={families};msl={};threads={:?};\
             max_total_threads={};buffer={};alignment={};scalar={};bfloat={};matrix={};mma={combinations};\
             tensor_geometries={:?};{};args={};reserved={}",
            self.backend_revision,
            self.architecture,
            self.operating_system,
            self.unified_memory,
            self.language.label(),
            self.max_threads_per_threadgroup,
            self.max_total_threads_per_threadgroup,
            self.max_buffer_bytes,
            self.buffer_alignment,
            dtypes(&self.scalar_collective_dtypes),
            self.bfloat_arithmetic,
            dtypes(&self.matrix_dtypes),
            self.tensor_geometries,
            self.properties.identity(),
            self.argument_table_entries,
            self.reserved_argument_entries,
        )
    }
}
