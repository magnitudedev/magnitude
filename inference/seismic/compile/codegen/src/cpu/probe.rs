//! Live host CPU SIMD capability probe (`CpuDeviceInfo`).

use super::{CpuIsa, CpuThreadPool};

/// Live host CPU SIMD capability probe (zero hardcoded SKU-name tables).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuDeviceInfo {
    pub arch: &'static str,
    /// Runtime-probed [`CpuIsa`] supported by this host CPU for [`super::CpuSimdEmitter`],
    /// or `None` when the host lacks the required SIMD ISA features.
    pub isa: Option<CpuIsa>,
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub has_avx512vnni: bool,
    pub has_avx512f: bool,
    pub has_avx2: bool,
    pub has_neon: bool,
    pub has_neon_dotprod: bool,
    pub has_neon_i8mm: bool,
}

impl CpuDeviceInfo {
    /// Select the highest supported [`CpuIsa`] from probed x86-64 feature flags.
    pub const fn select_x86_isa(
        has_avx512vnni: bool,
        has_avx512f: bool,
        _has_avx2: bool,
    ) -> Option<CpuIsa> {
        if has_avx512vnni && has_avx512f {
            Some(CpuIsa::X86Avx512Vnni)
        } else {
            None
        }
    }

    /// Select the highest supported [`CpuIsa`] from probed AArch64 feature flags.
    pub const fn select_aarch64_isa(
        has_neon: bool,
        has_neon_dotprod: bool,
        _has_neon_i8mm: bool,
    ) -> Option<CpuIsa> {
        if has_neon && has_neon_dotprod {
            Some(CpuIsa::ArmNeonSdot)
        } else {
            None
        }
    }

    /// Probe the current host CPU's architecture, runtime SIMD ISA features, and core count.
    pub fn probe() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);
        let physical_cores = CpuThreadPool::detected_physical_cores();

        #[cfg(target_arch = "x86_64")]
        let (has_avx512vnni, has_avx512f, has_avx2, has_neon, has_neon_dotprod, has_neon_i8mm, isa) = {
            let avx512vnni = std::arch::is_x86_feature_detected!("avx512vnni");
            let avx512f = std::arch::is_x86_feature_detected!("avx512f");
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            let isa = Self::select_x86_isa(avx512vnni, avx512f, avx2);
            (avx512vnni, avx512f, avx2, false, false, false, isa)
        };

        #[cfg(target_arch = "aarch64")]
        let (has_avx512vnni, has_avx512f, has_avx2, has_neon, has_neon_dotprod, has_neon_i8mm, isa) = {
            let neon = std::arch::is_aarch64_feature_detected!("neon");
            let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
            let i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
            let isa = Self::select_aarch64_isa(neon, dotprod, i8mm);
            (false, false, false, neon, dotprod, i8mm, isa)
        };

        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (has_avx512vnni, has_avx512f, has_avx2, has_neon, has_neon_dotprod, has_neon_i8mm, isa) =
            (false, false, false, false, false, false, None);

        Self {
            arch: std::env::consts::ARCH,
            isa,
            logical_cores,
            physical_cores,
            has_avx512vnni,
            has_avx512f,
            has_avx2,
            has_neon,
            has_neon_dotprod,
            has_neon_i8mm,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isa_selection_reflects_probed_features_without_hardcoding() {
        assert_eq!(
            CpuDeviceInfo::select_x86_isa(true, true, true),
            Some(CpuIsa::X86Avx512Vnni)
        );
        // AVX-512F without VNNI or AVX2-only must not claim AVX-512 VNNI.
        assert_eq!(CpuDeviceInfo::select_x86_isa(false, true, true), None);
        assert_eq!(CpuDeviceInfo::select_x86_isa(false, false, true), None);
        assert_eq!(CpuDeviceInfo::select_x86_isa(false, false, false), None);

        assert_eq!(
            CpuDeviceInfo::select_aarch64_isa(true, true, false),
            Some(CpuIsa::ArmNeonSdot)
        );
        assert_eq!(
            CpuDeviceInfo::select_aarch64_isa(true, true, true),
            Some(CpuIsa::ArmNeonSdot)
        );
        // NEON without dotprod must not claim ArmNeonSdot.
        assert_eq!(CpuDeviceInfo::select_aarch64_isa(true, false, false), None);
        assert_eq!(CpuDeviceInfo::select_aarch64_isa(false, false, false), None);
    }

    #[test]
    fn live_probe_is_self_consistent() {
        let info = CpuDeviceInfo::probe();
        assert!(
            info.physical_cores >= 1 && info.physical_cores <= info.logical_cores,
            "physical_cores ({}) must be in 1..={}",
            info.physical_cores,
            info.logical_cores
        );
        assert!(info.logical_cores >= 1);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            info.isa,
            CpuDeviceInfo::select_x86_isa(info.has_avx512vnni, info.has_avx512f, info.has_avx2)
        );
        #[cfg(target_arch = "aarch64")]
        assert_eq!(
            info.isa,
            CpuDeviceInfo::select_aarch64_isa(
                info.has_neon,
                info.has_neon_dotprod,
                info.has_neon_i8mm,
            )
        );
    }
}
