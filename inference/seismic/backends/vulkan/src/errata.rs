//! Vulkan driver errata registry: single-owner table of known driver bugs,
//! their exact matching predicates, and the private workarounds they activate.
//!
//! Unknown driver versions are always treated as affected (`unknown != fixed`).

use ash::vk;

/// PCI vendor ID for AMD.
const AMD_VENDOR_ID: u32 = 0x1002;

/// Driver and device facts inspected by Vulkan errata rules.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DriverInfo {
    pub(crate) driver_id: vk::DriverId,
    pub(crate) driver_version: u32,
    pub(crate) vendor_id: u32,
    pub(crate) mixed_dot: bool,
}

/// Strictly private Vulkan backend workarounds activated by [`DriverErratum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VulkanWorkaround {
    /// Merge early returns in modules declaring `MaximallyReconvergesKHR`
    /// (`DeadBranchElim` + `MergeReturn`) to avoid AMDVLK-LLPC pipeline crashes.
    MergeMaximalReconvergenceReturns,
    /// Exhaustively inline helper function calls in shipped SPIR-V to avoid
    /// Mesa RADV `nir_inline_functions` exponential compile-time / memory blowup.
    InlineCalls,
    /// Prefer the universal (graphics + compute) queue family over async-compute
    /// rings to avoid AMDGPU MES timeouts and GPUVM faults under Mesa RADV.
    PreferUniversalComputeQueue,
    /// Suppress the cooperative-matrix shader path (`SEISMIC_HAS_MATRIX`) on
    /// AMD RDNA2 GPUs where the driver advertises `VK_KHR_cooperative_matrix`
    /// without native WMMA hardware.
    DisableCooperativeMatrixPath,
}

/// One Vulkan driver erratum entry.
struct DriverErratum {
    id: &'static str,
    matches: fn(&DriverInfo) -> bool,
    workaround: VulkanWorkaround,
    remove_when: &'static str,
}

/// Decode a standard Vulkan packed `driverVersion` (`major.minor.patch`).
/// Returns `None` when the driver reports `0` (unknown version).
fn vk_version(raw: u32) -> Option<(u32, u32, u32)> {
    (raw != 0).then(|| {
        (
            vk::api_version_major(raw),
            vk::api_version_minor(raw),
            vk::api_version_patch(raw),
        )
    })
}

/// Returns `true` when `version` is `None` (`unknown != fixed`), when no
/// upstream fix version is known (`fixed_at == None`), or when `version < fix`.
fn version_affected<V: Ord>(version: Option<V>, fixed_at: Option<V>) -> bool {
    match (version, fixed_at) {
        (None, _) => true,
        (Some(_), None) => true,
        (Some(v), Some(fix)) => v < fix,
    }
}

const ERRATA: &[DriverErratum] = &[
    DriverErratum {
        id: "vulkan.amdvlk.llpc_return_merge",
        matches: |info| {
            info.driver_id == vk::DriverId::AMD_PROPRIETARY
                && version_affected(vk_version(info.driver_version), None)
        },
        workaround: VulkanWorkaround::MergeMaximalReconvergenceReturns,
        remove_when: "AMD proprietary Windows Vulkan driver (LLPC) compiles spirv-val-valid modules with early returns and MaximallyReconvergesKHR without crashing vkCreateComputePipelines",
    },
    DriverErratum {
        id: "vulkan.radv.inline_calls",
        matches: |info| {
            info.driver_id == vk::DriverId::MESA_RADV
                && version_affected(vk_version(info.driver_version), None)
        },
        workaround: VulkanWorkaround::InlineCalls,
        remove_when: "Mesa RADV nir_inline_functions / nir_opt_copy_prop_vars compiles deeply nested SPIR-V call graphs in bounded time and memory",
    },
    DriverErratum {
        id: "vulkan.radv.prefer_universal_compute_queue",
        matches: |info| {
            info.driver_id == vk::DriverId::MESA_RADV
                && version_affected(vk_version(info.driver_version), None)
        },
        workaround: VulkanWorkaround::PreferUniversalComputeQueue,
        remove_when: "AMDGPU MES async-compute rings execute RDNA3 compute workloads without timeouts or GPUVM faults under Mesa RADV",
    },
    DriverErratum {
        id: "vulkan.amd.rdna2_emulated_coopmat",
        matches: |info| {
            info.vendor_id == AMD_VENDOR_ID
                && !info.mixed_dot
                && version_affected(vk_version(info.driver_version), None)
        },
        workaround: VulkanWorkaround::DisableCooperativeMatrixPath,
        remove_when: "AMD Vulkan drivers stop advertising VK_KHR_cooperative_matrix on RDNA2 GPUs lacking native WMMA hardware",
    },
];

/// Active Vulkan driver workarounds detected for one physical device.
#[derive(Clone, Debug, Default)]
pub(crate) struct VulkanWorkarounds {
    matched: Vec<&'static DriverErratum>,
}

impl std::fmt::Debug for DriverErratum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DriverErratum")
            .field("id", &self.id)
            .field("workaround", &self.workaround)
            .field("remove_when", &self.remove_when)
            .finish()
    }
}

impl VulkanWorkarounds {
    fn has(&self, workaround: VulkanWorkaround) -> bool {
        self.matched.iter().any(|entry| entry.workaround == workaround)
    }

    pub(crate) fn merge_maximal_reconvergence_returns(&self) -> bool {
        self.has(VulkanWorkaround::MergeMaximalReconvergenceReturns)
    }

    pub(crate) fn inline_calls(&self) -> bool {
        self.has(VulkanWorkaround::InlineCalls)
    }

    pub(crate) fn prefer_universal_compute_queue(&self) -> bool {
        self.has(VulkanWorkaround::PreferUniversalComputeQueue)
    }

    pub(crate) fn disable_cooperative_matrix_path(&self) -> bool {
        self.has(VulkanWorkaround::DisableCooperativeMatrixPath)
    }

    /// Diagnostic IDs of every matched erratum, in table order.
    pub(crate) fn ids(&self) -> Vec<&'static str> {
        self.matched.iter().map(|entry| entry.id).collect()
    }
}

/// Evaluate the Vulkan errata table against `info`.
pub(crate) fn detect(info: &DriverInfo) -> VulkanWorkarounds {
    let matched = ERRATA
        .iter()
        .filter(|entry| (entry.matches)(info))
        .collect();
    VulkanWorkarounds { matched }
}

/// Log any active Vulkan driver errata workarounds at device open.
pub(crate) fn log_matched(device_name: &str, workarounds: &VulkanWorkarounds) {
    if workarounds.matched.is_empty() {
        return;
    }
    let ids = workarounds.ids();
    tracing::info!(
        device = device_name,
        errata = ?ids,
        "active Vulkan driver errata workarounds"
    );
    for entry in &workarounds.matched {
        tracing::debug!(
            device = device_name,
            erratum = entry.id,
            remove_when = entry.remove_when,
            "matched Vulkan driver erratum"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(driver_id: vk::DriverId, driver_version: u32, vendor_id: u32, mixed_dot: bool) -> DriverInfo {
        DriverInfo {
            driver_id,
            driver_version,
            vendor_id,
            mixed_dot,
        }
    }

    #[test]
    fn amdvlk_llpc_return_merge_positive_negative_and_unknown_version() {
        // Positive: Windows AMDVLK proprietary driver with known version.
        let positive = detect(&info(
            vk::DriverId::AMD_PROPRIETARY,
            vk::make_api_version(0, 2, 0, 317),
            AMD_VENDOR_ID,
            true,
        ));
        assert!(positive.merge_maximal_reconvergence_returns());
        assert!(positive.ids().contains(&"vulkan.amdvlk.llpc_return_merge"));

        // Adjacent negative: AMD open-source and NVIDIA proprietary drivers do not match.
        let amd_oss = detect(&info(
            vk::DriverId::AMD_OPEN_SOURCE,
            vk::make_api_version(0, 2, 0, 317),
            AMD_VENDOR_ID,
            true,
        ));
        assert!(!amd_oss.merge_maximal_reconvergence_returns());
        assert!(!amd_oss.ids().contains(&"vulkan.amdvlk.llpc_return_merge"));

        let nvidia = detect(&info(
            vk::DriverId::NVIDIA_PROPRIETARY,
            vk::make_api_version(0, 560, 35, 3),
            0x10de,
            true,
        ));
        assert!(!nvidia.merge_maximal_reconvergence_returns());

        // Unknown version (0) => treated as affected (unknown != fixed).
        let unknown = detect(&info(vk::DriverId::AMD_PROPRIETARY, 0, AMD_VENDOR_ID, true));
        assert!(unknown.merge_maximal_reconvergence_returns());
        assert!(unknown.ids().contains(&"vulkan.amdvlk.llpc_return_merge"));
    }

    #[test]
    fn radv_inline_calls_positive_negative_and_unknown_version() {
        // Positive: Mesa RADV with known version.
        let positive = detect(&info(
            vk::DriverId::MESA_RADV,
            vk::make_api_version(0, 23, 2, 1),
            AMD_VENDOR_ID,
            true,
        ));
        assert!(positive.inline_calls());
        assert!(positive.ids().contains(&"vulkan.radv.inline_calls"));

        // Adjacent negative: AMD proprietary and NVIDIA proprietary do not inline calls.
        let amd_prop = detect(&info(
            vk::DriverId::AMD_PROPRIETARY,
            vk::make_api_version(0, 2, 0, 317),
            AMD_VENDOR_ID,
            true,
        ));
        assert!(!amd_prop.inline_calls());
        assert!(!amd_prop.ids().contains(&"vulkan.radv.inline_calls"));

        let nvidia = detect(&info(
            vk::DriverId::NVIDIA_PROPRIETARY,
            vk::make_api_version(0, 560, 35, 3),
            0x10de,
            true,
        ));
        assert!(!nvidia.inline_calls());

        // Unknown version (0) => treated as affected (unknown != fixed).
        let unknown = detect(&info(vk::DriverId::MESA_RADV, 0, AMD_VENDOR_ID, true));
        assert!(unknown.inline_calls());
        assert!(unknown.ids().contains(&"vulkan.radv.inline_calls"));
    }

    #[test]
    fn radv_prefer_universal_compute_queue_positive_negative_and_unknown_version() {
        // Positive: Mesa RADV with known version.
        let positive = detect(&info(
            vk::DriverId::MESA_RADV,
            vk::make_api_version(0, 24, 1, 0),
            AMD_VENDOR_ID,
            true,
        ));
        assert!(positive.prefer_universal_compute_queue());
        assert!(positive.ids().contains(&"vulkan.radv.prefer_universal_compute_queue"));

        // Adjacent negative: AMD proprietary / NVIDIA proprietary keep compute-only preference.
        let amd_prop = detect(&info(
            vk::DriverId::AMD_PROPRIETARY,
            vk::make_api_version(0, 2, 0, 317),
            AMD_VENDOR_ID,
            true,
        ));
        assert!(!amd_prop.prefer_universal_compute_queue());

        let nvidia = detect(&info(
            vk::DriverId::NVIDIA_PROPRIETARY,
            vk::make_api_version(0, 560, 35, 3),
            0x10de,
            true,
        ));
        assert!(!nvidia.prefer_universal_compute_queue());

        // Unknown version (0) => treated as affected (unknown != fixed).
        let unknown = detect(&info(vk::DriverId::MESA_RADV, 0, AMD_VENDOR_ID, true));
        assert!(unknown.prefer_universal_compute_queue());
        assert!(unknown.ids().contains(&"vulkan.radv.prefer_universal_compute_queue"));
    }

    #[test]
    fn amd_rdna2_emulated_coopmat_positive_negative_and_unknown_version() {
        // Positive: AMD RDNA2 (no accelerated mixed-signedness packed dot).
        let positive = detect(&info(
            vk::DriverId::AMD_PROPRIETARY,
            vk::make_api_version(0, 2, 0, 317),
            AMD_VENDOR_ID,
            false,
        ));
        assert!(positive.disable_cooperative_matrix_path());
        assert!(positive.ids().contains(&"vulkan.amd.rdna2_emulated_coopmat"));

        // Adjacent negative: AMD RDNA3+ (mixed_dot == true) and non-AMD GPUs.
        let rdna3 = detect(&info(
            vk::DriverId::AMD_PROPRIETARY,
            vk::make_api_version(0, 2, 0, 317),
            AMD_VENDOR_ID,
            true,
        ));
        assert!(!rdna3.disable_cooperative_matrix_path());
        assert!(!rdna3.ids().contains(&"vulkan.amd.rdna2_emulated_coopmat"));

        let nvidia = detect(&info(
            vk::DriverId::NVIDIA_PROPRIETARY,
            vk::make_api_version(0, 560, 35, 3),
            0x10de,
            false,
        ));
        assert!(!nvidia.disable_cooperative_matrix_path());

        // Unknown version (0) => treated as affected (unknown != fixed).
        let unknown = detect(&info(vk::DriverId::AMD_PROPRIETARY, 0, AMD_VENDOR_ID, false));
        assert!(unknown.disable_cooperative_matrix_path());
        assert!(unknown.ids().contains(&"vulkan.amd.rdna2_emulated_coopmat"));
    }

    #[test]
    fn version_affected_enforces_unknown_not_fixed_and_upper_bound() {
        assert!(version_affected::<(u32, u32, u32)>(None, Some((25, 0, 0))));
        assert!(version_affected(Some((24, 3, 9)), Some((25, 0, 0))));
        assert!(!version_affected(Some((25, 0, 0)), Some((25, 0, 0))));
        assert!(!version_affected(Some((25, 1, 0)), Some((25, 0, 0))));
    }
}
