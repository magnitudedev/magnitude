//! Single-owner discrete GPU host-aperture reserve and room policy.
//!
//! Discrete GPUs map `Contract::Shared` / `BankTier::Host` storage through a
//! driver-capped non-local host aperture:
//! - Windows WDDM (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`, typically 50% of
//!   system RAM, reported statically by `DXGI_ADAPTER_DESC1::SharedSystemMemory`
//!   and dynamically by `IDXGIAdapter3::QueryVideoMemoryInfo` or Vulkan
//!   `VK_EXT_memory_budget`).
//! - Non-WDDM discrete Vulkan (e.g. Linux AMDGPU/RADV GTT heap bounded by
//!   `ttm.pages_limit`, or NVIDIA Vulkan non-device-local heap).
//!
//! Static assessment, device-free live preview, opened-device planning, and
//! runtime `Device::host_tier_headroom()` all call the functions here so the
//! reserve and usable ceiling never diverge across layers.

const MIB: u64 = 1 << 20;

/// Minimum non-device-local headroom reserved on Vulkan for driver command
/// buffers, indirect buffers, and descriptor pools during `vkQueueSubmit2`.
const VULKAN_COMMAND_SUBMIT_HEADROOM_MIN: u64 = 16 * MIB;

/// Minimum submission and driver headroom reserved on a `DEVICE_LOCAL` heap of
/// a multi-heap unified APU (`host_tier_heap.is_none()` and `device_heaps.len() > 1`).
const UNIFIED_MULTI_HEAP_DL_RESERVE_MIN: u64 = 64 * MIB;
/// Upper cap on submission and driver headroom reserved on a `DEVICE_LOCAL`
/// heap of a multi-heap unified APU.
const UNIFIED_MULTI_HEAP_DL_RESERVE_MAX: u64 = 512 * MIB;

/// Submission, staging, control-word, and WDDM VidMm non-local headroom
/// reserved below a Windows WDDM non-local (Shared GPU Memory) budget:
///
/// `(budget / 16).clamp(256 MiB, 1024 MiB).min(budget)`
///
/// Continuous and strictly monotone in `budget` (both the reserve and
/// `budget - reserve` are non-decreasing):
/// - 8 GiB shared (16 GiB RAM) -> 512 MiB reserve -> 7.5 GiB usable
/// - 16 GiB shared (32 GiB RAM) -> 1024 MiB reserve -> 15 GiB usable
/// - 32 GiB shared (64 GiB RAM) -> 1024 MiB reserve -> 31 GiB usable
pub const fn wddm_non_local_reserve(budget: u64) -> u64 {
    let raw = budget / 16;
    let clamped = if raw < 256 * MIB {
        256 * MIB
    } else if raw > 1024 * MIB {
        1024 * MIB
    } else {
        raw
    };
    if clamped < budget { clamped } else { budget }
}

/// Live `(available, excess)` headroom on a Windows WDDM non-local shared GPU
/// memory segment (`DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`), keeping
/// [`wddm_non_local_reserve`] free and guarding against lagging
/// `CurrentUsage` via `tracked_registered`.
///
/// Returns `None` when `budget == 0` (no non-local cap reported).
pub const fn wddm_non_local_room(
    budget: u64,
    current_usage: u64,
    tracked_registered: u64,
) -> Option<(u64, u64)> {
    if budget == 0 {
        return None;
    }
    let reserve = wddm_non_local_reserve(budget);
    let effective_usage = if current_usage > tracked_registered {
        current_usage
    } else {
        tracked_registered
    };
    let limit = budget.saturating_sub(reserve);
    Some((
        limit.saturating_sub(effective_usage),
        effective_usage.saturating_sub(limit),
    ))
}

/// Live available headroom on a Windows WDDM non-local shared GPU memory
/// segment ([`wddm_non_local_room`]).
pub const fn wddm_non_local_headroom(
    budget: u64,
    current_usage: u64,
    tracked_registered: u64,
) -> Option<u64> {
    match wddm_non_local_room(budget, current_usage, tracked_registered) {
        Some((available, _)) => Some(available),
        None => None,
    }
}

/// Non-device-local headroom reserved on Vulkan for unallocated future
/// submission objects: double-buffered staging, one upload slab, and bounded
/// command-buffer / descriptor-pool margin.
pub const fn vulkan_non_device_local_submit_reserve(
    device_local_bytes: u64,
    least_object: u64,
) -> u64 {
    let target = if device_local_bytes > 0 {
        device_local_bytes / 1024
    } else {
        16 * MIB
    };
    let clamped = if target < MIB {
        MIB
    } else if target > 64 * MIB {
        64 * MIB
    } else {
        target
    };
    let staging_unit = clamped - (clamped % 256);
    let staging_bound = staging_unit.saturating_mul(2);
    let upload_bound = if least_object > staging_unit {
        least_object
    } else {
        staging_unit
    };
    let command_bound = if staging_unit > VULKAN_COMMAND_SUBMIT_HEADROOM_MIN {
        staging_unit
    } else {
        VULKAN_COMMAND_SUBMIT_HEADROOM_MIN
    };
    staging_bound
        .saturating_add(upload_bound)
        .saturating_add(command_bound)
}

/// Single-owner submission and driver headroom reserved on a `DEVICE_LOCAL`
/// heap of a multi-heap unified APU (`host_tier_heap.is_none()` and
/// `device_heaps.len() > 1`, e.g. Linux RADV Vega 11 exposing a 9.10 GiB
/// `DEVICE_LOCAL` heap paired with a 4.55 GiB non-device-local heap, or
/// multi-heap Windows AMD APUs).
///
/// Prevents storage pools and granule blocks from packing the `DEVICE_LOCAL`
/// heap to ~99.9% and starving `amdgpu_cs_ioctl` / TTM BO validation
/// (`VK_ERROR_DEVICE_LOST`, Issue #615), while spilling remaining allocations
/// cleanly onto the sibling unified heap in `device_heaps`.
///
/// Formula:
/// `max(heap_budget / 32, vulkan_non_device_local_submit_reserve(device_local_bytes, least_object))`
/// clamped to `[64 MiB, 512 MiB]` and bounded by `heap_budget / 4` so small
/// BIOS carve-out heaps (e.g. 256 MiB) keep at least 75% usable.
/// Both the reserve and `heap_budget - reserve` are continuous and monotone
/// non-decreasing in `heap_budget`.
pub const fn unified_multi_heap_device_local_reserve(
    heap_budget: u64,
    device_local_bytes: u64,
    least_object: u64,
) -> u64 {
    let vk_submit = vulkan_non_device_local_submit_reserve(device_local_bytes, least_object);
    let proportional = heap_budget / 32;
    let raw = if proportional > vk_submit {
        proportional
    } else {
        vk_submit
    };
    let clamped = if raw < UNIFIED_MULTI_HEAP_DL_RESERVE_MIN {
        UNIFIED_MULTI_HEAP_DL_RESERVE_MIN
    } else if raw > UNIFIED_MULTI_HEAP_DL_RESERVE_MAX {
        UNIFIED_MULTI_HEAP_DL_RESERVE_MAX
    } else {
        raw
    };
    let quarter = heap_budget / 4;
    if clamped < quarter { clamped } else { quarter }
}

/// Canonical reserve withheld below a discrete GPU's host-RAM aperture
/// (`GrantKind::DiscreteHostAperture`):
/// - Windows WDDM (CUDA or Vulkan): `max(wddm_non_local_reserve(budget), vulkan_submit_reserve)`
///   (equals `wddm_non_local_reserve(budget)` on every real GPU).
/// - Non-WDDM discrete Vulkan (Linux RADV GTT / NVIDIA):
///   `vulkan_non_device_local_submit_reserve`.
/// - Always bounded by `budget`.
pub const fn discrete_host_aperture_reserve(
    is_wddm: bool,
    budget: u64,
    device_local_bytes: u64,
    vulkan_least_object: Option<u64>,
) -> u64 {
    let vk_reserve = match vulkan_least_object {
        Some(least_object) => vulkan_non_device_local_submit_reserve(device_local_bytes, least_object),
        None => 0,
    };
    let base = if is_wddm {
        let wddm = wddm_non_local_reserve(budget);
        if wddm > vk_reserve { wddm } else { vk_reserve }
    } else {
        vk_reserve
    };
    if base < budget { base } else { budget }
}

/// Usable ceiling of a discrete GPU's host-RAM aperture given a raw `budget`
/// (static grant size or live remaining budget):
/// `budget - discrete_host_aperture_reserve(...)`.
pub const fn discrete_host_aperture_usable(
    is_wddm: bool,
    budget: u64,
    device_local_bytes: u64,
    vulkan_least_object: Option<u64>,
) -> u64 {
    budget.saturating_sub(discrete_host_aperture_reserve(
        is_wddm,
        budget,
        device_local_bytes,
        vulkan_least_object,
    ))
}

/// Multiplier applied to aggregate non-local WDDM aperture consumption per
/// pinned host byte when `shared_host_ranks` concurrent ranks share one
/// process:
/// - Windows WDDM (`is_wddm == true`, `shared_host_ranks > 1`): pinned host
///   allocations under multi-adapter UVA (CUDA/Vulkan) are charged against
///   every active WDDM adapter's non-local segment (`P`-way accounting), so
///   each pinned byte consumes `P` bytes of aggregate WDDM non-local budget
///   (#714).
/// - Single-rank or non-WDDM (Linux Vulkan GTT): `1`.
pub const fn wddm_shared_aperture_multiplier(is_wddm: bool, shared_host_ranks: usize) -> u64 {
    if is_wddm && shared_host_ranks > 1 {
        shared_host_ranks as u64
    } else {
        1
    }
}

/// Per-rank usable share of a discrete host-RAM aperture across
/// `shared_host_ranks` concurrent ranks in one process:
/// - `shared_host_ranks <= 1`: full `usable`.
/// - Non-WDDM (Linux Vulkan GTT): `usable / P` so aggregate pinned host
///   storage across `P` ranks stays within `usable`.
/// - Windows WDDM (`is_wddm == true`, `P >= 2`): `usable / (P * P)` so
///   aggregate pinned host storage across `P` ranks stays within `usable / P`,
///   and `P`-way WDDM non-local accounting across all `P` adapters stays within
///   `usable` (leaving remaining free `HostRam` for pageable `HostOverflow`,
///   which consumes zero WDDM non-local aperture, #714).
pub const fn shared_discrete_host_aperture_share(
    is_wddm: bool,
    usable: u64,
    shared_host_ranks: usize,
) -> u64 {
    if shared_host_ranks <= 1 {
        return usable;
    }
    let p = shared_host_ranks as u64;
    let denom = p.saturating_mul(wddm_shared_aperture_multiplier(is_wddm, shared_host_ranks));
    usable / denom
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn wddm_non_local_reserve_is_monotone_continuous_and_matches_known_sizes() {
        // 8 GiB shared (16 GiB RAM) -> 512 MiB reserve -> 7.5 GiB usable
        assert_eq!(wddm_non_local_reserve(8 * GIB), 512 * MIB);
        assert_eq!(discrete_host_aperture_usable(true, 8 * GIB, 8 * GIB, None), 7 * GIB + 512 * MIB);
        // 16 GiB shared (32 GiB RAM) -> 1 GiB reserve -> 15 GiB usable
        assert_eq!(wddm_non_local_reserve(16 * GIB), 1024 * MIB);
        assert_eq!(discrete_host_aperture_usable(true, 16 * GIB, 16 * GIB, None), 15 * GIB);
        // 32 GiB shared (64 GiB RAM) -> 1 GiB reserve -> 31 GiB usable
        assert_eq!(wddm_non_local_reserve(32 * GIB), 1024 * MIB);
        assert_eq!(discrete_host_aperture_usable(true, 32 * GIB, 16 * GIB, None), 31 * GIB);
        // 4 GiB shared (8 GiB RAM) -> 256 MiB floor -> 3.75 GiB usable
        assert_eq!(wddm_non_local_reserve(4 * GIB), 256 * MIB);
        // Tiny budget clamps to budget (no underflow)
        assert_eq!(wddm_non_local_reserve(128 * MIB), 128 * MIB);

        let samples = [
            0,
            128 * MIB,
            256 * MIB - 1,
            256 * MIB,
            256 * MIB + 1,
            4 * GIB - 1,
            4 * GIB,
            4 * GIB + 1,
            8 * GIB,
            16 * GIB - 1,
            16 * GIB,
            16 * GIB + 1,
            32 * GIB,
        ];
        for pair in samples.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            let r_lo = wddm_non_local_reserve(lo);
            let r_hi = wddm_non_local_reserve(hi);
            assert!(r_lo <= r_hi, "reserve monotone across {lo} -> {hi}");
            assert!(lo - r_lo <= hi - r_hi, "usable monotone across {lo} -> {hi}");
        }
    }

    #[test]
    fn wddm_cuda_and_vulkan_agree_on_host_aperture_usable_and_linux_vulkan_uses_submit_reserve() {
        // WDDM 8 GiB VRAM + 8 GiB shared: CUDA and Vulkan agree identically on 7.5 GiB usable.
        let cuda_usable = discrete_host_aperture_usable(true, 8 * GIB, 8 * GIB, None);
        let vk_usable = discrete_host_aperture_usable(true, 8 * GIB, 8 * GIB, Some(4 * MIB));
        assert_eq!(cuda_usable, 7 * GIB + 512 * MIB);
        assert_eq!(vk_usable, cuda_usable);

        // Linux Vulkan discrete (non-WDDM) with 24 GiB VRAM and 16 GiB GTT heap:
        // submit reserve = 2*24 + 24 + 24 = 96 MiB -> 16 GiB - 96 MiB.
        let linux_vk_reserve = discrete_host_aperture_reserve(false, 16 * GIB, 24 * GIB, Some(10 * MIB));
        assert_eq!(linux_vk_reserve, 96 * MIB);
        assert_eq!(
            discrete_host_aperture_usable(false, 16 * GIB, 24 * GIB, Some(10 * MIB)),
            16 * GIB - 96 * MIB
        );
    }

    #[test]
    fn unified_multi_heap_device_local_reserve_scales_monotonically_across_apu_geometries() {
        // Vega 11 RADV (9.10 GiB = 9,318 MiB DEVICE_LOCAL + 4.55 GiB GTT, ~3.4 MiB least_object):
        // 9318 MiB / 32 = 291 MiB reserve (~3.1% of heap[1]) so amdgpu_cs_ioctl never starves.
        let vega11_budget = 9_541_304_320; // ~9,099.3 MiB
        let vega11_reserve = unified_multi_heap_device_local_reserve(
            vega11_budget,
            vega11_budget,
            3_500_000,
        );
        assert_eq!(vega11_reserve, vega11_budget / 32);
        assert!(vega11_reserve > 280 * MIB && vega11_reserve < 300 * MIB);

        // Radeon 780M 4 GiB carve-out -> 128 MiB reserve.
        assert_eq!(
            unified_multi_heap_device_local_reserve(4 * GIB, 4 * GIB, 12 * MIB),
            128 * MIB
        );

        // Ryzen 5 7530U 256 MiB BIOS carve-out -> capped at quarter (64 MiB), keeping 192 MiB usable.
        assert_eq!(
            unified_multi_heap_device_local_reserve(256 * MIB, 256 * MIB, 4 * MIB),
            64 * MIB
        );

        // Strix Halo Windows 11 70.71 GiB VGM -> capped at 512 MiB.
        assert_eq!(
            unified_multi_heap_device_local_reserve(70 * GIB, 74 * GIB, 32 * MIB),
            512 * MIB
        );

        // Zero budget -> 0 reserve (no underflow).
        assert_eq!(unified_multi_heap_device_local_reserve(0, 9 * GIB, 4 * MIB), 0);

        // Monotonicity of both reserve and usable ceiling across all budget sizes.
        let samples = [
            0,
            64 * MIB,
            128 * MIB,
            256 * MIB,
            512 * MIB,
            GIB,
            2 * GIB,
            4 * GIB,
            9 * GIB,
            16 * GIB,
            32 * GIB,
            70 * GIB,
        ];
        for pair in samples.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            let r_lo = unified_multi_heap_device_local_reserve(lo, 9 * GIB, 4 * MIB);
            let r_hi = unified_multi_heap_device_local_reserve(hi, 9 * GIB, 4 * MIB);
            assert!(r_lo <= r_hi, "reserve monotone across {lo} -> {hi}");
            assert!(lo - r_lo <= hi - r_hi, "usable monotone across {lo} -> {hi}");
        }
    }

    #[test]
    fn shared_discrete_host_aperture_share_accounts_for_wddm_multi_rank_replication() {
        let usable = discrete_host_aperture_usable(true, 32 * GIB, 12 * GIB, None);
        assert_eq!(usable, 31 * GIB);

        // Single rank (P = 1) is unchanged on both WDDM and non-WDDM.
        assert_eq!(wddm_shared_aperture_multiplier(true, 1), 1);
        assert_eq!(wddm_shared_aperture_multiplier(false, 1), 1);
        assert_eq!(shared_discrete_host_aperture_share(true, usable, 1), usable);
        assert_eq!(shared_discrete_host_aperture_share(false, usable, 1), usable);

        // Non-WDDM (Linux Vulkan GTT) splits 1/P across P = 2 ranks.
        assert_eq!(wddm_shared_aperture_multiplier(false, 2), 1);
        assert_eq!(
            shared_discrete_host_aperture_share(false, usable, 2),
            usable / 2
        );

        // Windows WDDM (2x RTX 3060 on 64 GiB RAM, #714) splits 1/(P*P) so
        // total pinned across 2 ranks (2 * share <= usable / 2) times 2-way
        // WDDM adapter accounting stays within `usable` (31 GiB).
        assert_eq!(wddm_shared_aperture_multiplier(true, 2), 2);
        let per_rank = shared_discrete_host_aperture_share(true, usable, 2);
        assert_eq!(per_rank, usable / 4);
        assert!(per_rank * 2 * 2 <= usable);

        // P = 4 WDDM ranks stay within `usable` under 4-way accounting.
        assert_eq!(wddm_shared_aperture_multiplier(true, 4), 4);
        let per_rank_4 = shared_discrete_host_aperture_share(true, usable, 4);
        assert_eq!(per_rank_4, usable / 16);
        assert!(per_rank_4 * 4 * 4 <= usable);
    }
}
