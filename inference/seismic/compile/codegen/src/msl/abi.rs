//! Metal dialect, feature floors and launch limits.

use super::*;

/// Apple Silicon UMA page alignment requirement (16 KiB) for zero-copy `MTLBuffer`s.
pub const METAL_UMA_PAGE_ALIGN_BYTES: usize = 16_384;

/// Apple Silicon maximum threadgroup memory per threadgroup (32 KiB).
pub const METAL_MAX_THREADGROUP_MEMORY_BYTES: u32 = 32_768;

/// Apple Silicon maximum `[[buffer(N)]]` argument table slots (`0..=30`).
pub const METAL_MAX_BUFFER_SLOTS: usize = 31;

/// Apple Silicon `setBytes` inline argument limit (4 KiB = 512 × 8-byte words).
pub const METAL_MAX_WORD_BYTES: usize = 4_096;

/// Round `bytes` up to the nearest [`METAL_UMA_PAGE_ALIGN_BYTES`] (16,384-byte) boundary.
#[must_use]
pub const fn align_up_uma_page(bytes: usize) -> usize {
    let rem = bytes % METAL_UMA_PAGE_ALIGN_BYTES;
    if rem == 0 {
        bytes
    } else {
        bytes + (METAL_UMA_PAGE_ALIGN_BYTES - rem)
    }
}

/// Return `true` iff `addr_or_size` is aligned to [`METAL_UMA_PAGE_ALIGN_BYTES`] (16,384 bytes).
#[must_use]
pub const fn is_uma_page_aligned(addr_or_size: usize) -> bool {
    addr_or_size % METAL_UMA_PAGE_ALIGN_BYTES == 0
}

/// Validate that a zero-copy UMA `MTLBuffer` base address and byte length are both
/// aligned to [`METAL_UMA_PAGE_ALIGN_BYTES`] (16,384 bytes).
pub fn check_uma_page_aligned(addr: usize, bytes: usize) -> Result<(), String> {
    if !is_uma_page_aligned(addr) {
        return Err(format!(
            "Metal zero-copy UMA buffer address 0x{addr:x} is not {METAL_UMA_PAGE_ALIGN_BYTES}-byte page aligned"
        ));
    }
    if bytes == 0 || !is_uma_page_aligned(bytes) {
        return Err(format!(
            "Metal zero-copy UMA buffer length {bytes} is not a non-zero multiple of {METAL_UMA_PAGE_ALIGN_BYTES} bytes"
        ));
    }
    Ok(())
}

/// Target Metal Shading Language version (`Metal3_1 < Metal3_2 < Metal4_0`).
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum MslVersion {
    /// Metal 3.1 (macOS 14 / Apple7–9 baseline: 32-wide simdgroup, `simdgroup_matrix` 8×8, BF16).
    Metal3_1,
    /// Metal 3.2 (`coherent(system)` / `#pragma METAL internals : enable`, `simdgroup_matrix<float, 8, 8>`).
    Metal3_2,
    /// Metal 4.0 (Apple10 NAX `mpp::tensor_ops::matmul2d`).
    Metal4_0,
}

/// Declarative Metal feature requirements for monotonic header/version derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MslFeature {
    SimdgroupMatrix8x8,
    BFloat16,
    MetalInternalsCoherent,
    NaxMatmul2d,
}

impl MslFeature {
    pub const fn min_version(self) -> MslVersion {
        match self {
            Self::SimdgroupMatrix8x8 | Self::BFloat16 => MslVersion::Metal3_1,
            Self::MetalInternalsCoherent => MslVersion::Metal3_2,
            Self::NaxMatmul2d => MslVersion::Metal4_0,
        }
    }
}

impl MslVersion {
    pub const fn std_flag(self) -> &'static str {
        match self {
            Self::Metal3_1 => "-std=metal3.1",
            Self::Metal3_2 => "-std=metal3.2",
            Self::Metal4_0 => "-std=metal4.0",
        }
    }

    pub const fn version_str(self) -> &'static str {
        match self {
            Self::Metal3_1 => "metal3.1",
            Self::Metal3_2 => "metal3.2",
            Self::Metal4_0 => "metal4.0",
        }
    }

    /// Construct an [`MslVersion`] directly from a single-owner [`DeviceSpec`],
    /// deriving the target MSL dialect from `spec.dialect_floor`.
    ///
    /// Fails closed if `spec.dialect_floor` is not [`DialectVersionFloor::MetalMsl`]
    /// or if the MSL version is below `metal3.1`.
    pub fn from_device_spec(spec: &DeviceSpec) -> Result<Self, String> {
        let DialectVersionFloor::MetalMsl {
            gpu_family,
            msl_major,
            msl_minor,
        } = spec.dialect_floor()
        else {
            return Err(format!(
                "MslVersion::from_device_spec requires DialectVersionFloor::MetalMsl, got {:?}",
                spec.dialect_floor()
            ));
        };
        if (msl_major, msl_minor) < (3, 1) {
            return Err(format!(
                "unsupported Metal Shading Language version {msl_major}.{msl_minor}; minimum supported floor is metal3.1"
            ));
        }
        if msl_major >= 4 && gpu_family >= 10 {
            Ok(Self::Metal4_0)
        } else if (msl_major, msl_minor) >= (3, 2) {
            Ok(Self::Metal3_2)
        } else {
            Ok(Self::Metal3_1)
        }
    }
}
