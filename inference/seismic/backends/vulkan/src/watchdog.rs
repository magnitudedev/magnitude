//! Per-device OS/driver GPU watchdog budget for Vulkan queue submission
//! slicing.
//!
//! Vulkan drivers reset a device whose single queue submission runs past an OS
//! or kernel watchdog (Windows WDDM TDR 2.0 s; Linux `amdgpu` `lockup_timeout`;
//! Linux Intel `xe` `job_timeout_ms` default 5.0 s; Linux Intel `i915`
//! `preempt_timeout_ms` default 0.64 s and `heartbeat_interval_ms` default
//! 2.5 s). Both `xe` and `i915` enforce engine resets even on headless systems
//! without a connected display (Issues #693, #724).

use crate::device_info::DeviceInfo;
use ash::vk;
use seismic_topology::PciLocation;
use std::sync::OnceLock;

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
const INTEL_VENDOR: u32 = 0x8086;
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
const AMD_VENDOR: u32 = 0x1002;

/// Queue-submission slicing budget derived from the OS/driver GPU watchdog
/// timeout (`None` when the host/driver has no watchdog, e.g. headless compute
/// GPUs with `amdgpu.lockup_timeout=0`, so whole graphs submit without
/// artificial slicing).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WatchdogBudget {
    /// Target device time per queue submission (`None` = unbounded).
    pub submission_seconds: Option<f64>,
    /// Upper bound before a recorded division is re-divided (`None` = unbounded).
    pub division_limit_seconds: Option<f64>,
}

impl WatchdogBudget {
    /// Headless / watchdog-disabled budget: never splits measured launches
    /// artificially and never re-divides recorded graphs on time alone.
    pub const fn unbounded() -> Self {
        Self {
            submission_seconds: None,
            division_limit_seconds: None,
        }
    }

    /// Derive submission target (`timeout / 20`, 5% safety margin) and
    /// re-division limit (`timeout / 5`, 20% safety margin) from a finite
    /// OS/driver watchdog timeout in seconds (e.g. 2.0 s WDDM TDR -> 0.1 s / 0.4 s;
    /// 10.0 s Linux amdgpu -> 0.5 s / 2.0 s; 5.0 s Linux xe -> 0.25 s / 1.0 s;
    /// 0.64 s Linux i915 -> 0.032 s / 0.128 s). Returns [`Self::unbounded`]
    /// when `timeout_s <= 0.0` or non-finite.
    pub fn from_watchdog_seconds(timeout_s: f64) -> Self {
        if !timeout_s.is_finite() || timeout_s <= 0.0 {
            return Self::unbounded();
        }
        Self {
            submission_seconds: Some(timeout_s / 20.0),
            division_limit_seconds: Some(timeout_s / 5.0),
        }
    }

    /// Process-wide detected OS/driver watchdog budget (queried once) for call
    /// sites without device context; per-device callers prefer
    /// [`Self::for_device`] so Linux Intel `xe`/`i915`, AMD `amdgpu`, and
    /// headless NVIDIA GPUs on multi-GPU hosts each observe their own driver's
    /// watchdog rather than sharing a single global limit.
    pub fn current() -> Self {
        static BUDGET: OnceLock<WatchdogBudget> = OnceLock::new();
        *BUDGET.get_or_init(Self::detect)
    }

    /// Detect the OS/driver watchdog budget for a specific Vulkan physical
    /// device (`device.info()`).
    pub fn for_device(info: &DeviceInfo) -> Self {
        #[cfg(target_os = "linux")]
        {
            Self::detect_linux_for_device(info)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = info;
            Self::current()
        }
    }

    /// Derive a watchdog budget from Linux
    /// `/sys/module/amdgpu/parameters/lockup_timeout`.
    ///
    /// Explicitly disabled (`0` or `0,0,...`) yields [`Self::unbounded`];
    /// empty or unparseable sysfs values retain a conservative finite watchdog
    /// budget because Linux `amdgpu_device.c` keeps finite scheduler timeout
    /// defaults when `lockup_timeout` is empty/unspecified.
    pub fn from_amdgpu_lockup_timeout(raw: &str) -> Self {
        match parse_amdgpu_lockup_timeout(raw) {
            AmdgpuLockupTimeout::FiniteSeconds(timeout_s) => Self::from_watchdog_seconds(timeout_s),
            AmdgpuLockupTimeout::Disabled => Self::unbounded(),
            AmdgpuLockupTimeout::Unspecified => Self::from_watchdog_seconds(2.0),
        }
    }

    /// Derive a watchdog budget from Linux Intel `xe` / `i915` engine sysfs
    /// timeouts (in milliseconds). Both `xe` (`job_timeout_ms`, default 5000 ms)
    /// and `i915` (`preempt_timeout_ms`, default 640 ms; `heartbeat_interval_ms`,
    /// default 2500 ms) enforce engine resets even on headless systems without a
    /// connected display (Issues #693/#724).
    pub fn from_intel_drm_timeouts(
        xe_job_timeout_ms: &[&str],
        i915_engine_timeouts_ms: &[&str],
        fallback_seconds: f64,
    ) -> Self {
        match parse_intel_drm_timeouts(xe_job_timeout_ms, i915_engine_timeouts_ms) {
            IntelWatchdogTimeout::FiniteSeconds(timeout_s) => Self::from_watchdog_seconds(timeout_s),
            IntelWatchdogTimeout::Disabled => Self::unbounded(),
            IntelWatchdogTimeout::Unspecified => Self::from_watchdog_seconds(fallback_seconds),
        }
    }

    #[cfg(target_os = "linux")]
    fn detect_linux_for_device(info: &DeviceInfo) -> Self {
        // WSL2 `/dev/dxg` Vulkan devices expose a Windows host adapter LUID
        // and execute under Windows WDDM VidSch (default 2.0 s TDR) even
        // though Linux has no `/sys/class/drm/*/status` display connector.
        if info.device_type != crate::DeviceType::Cpu && info.luid.is_some() {
            return Self::from_watchdog_seconds(2.0);
        }
        if is_intel_device(info.driver_id, info.vendor_id) {
            let (xe_raw, i915_raw) = linux_read_intel_drm_timeouts(info.pci);
            let xe_refs: Vec<&str> = xe_raw.iter().map(String::as_str).collect();
            let i915_refs: Vec<&str> = i915_raw.iter().map(String::as_str).collect();
            // Conservative kernel defaults when sysfs engine files are
            // unreadable (e.g. restricted container): i915 defaults to
            // CONFIG_DRM_I915_PREEMPT_TIMEOUT = 640 ms, xe defaults to
            // job_timeout_ms = 5000 ms.
            let fallback_seconds = if std::path::Path::new("/sys/module/i915").exists() {
                0.64
            } else if std::path::Path::new("/sys/module/xe").exists() {
                5.0
            } else {
                2.0
            };
            return Self::from_intel_drm_timeouts(&xe_refs, &i915_refs, fallback_seconds);
        }
        if is_amd_device(info.driver_id, info.vendor_id) {
            if let Ok(raw) = std::fs::read_to_string("/sys/module/amdgpu/parameters/lockup_timeout")
            {
                return Self::from_amdgpu_lockup_timeout(&raw);
            }
        }
        if !linux_has_connected_drm_display() {
            return Self::unbounded();
        }
        Self::from_watchdog_seconds(2.0)
    }

    fn detect() -> Self {
        #[cfg(target_os = "linux")]
        {
            if let Ok(raw) = std::fs::read_to_string("/sys/module/amdgpu/parameters/lockup_timeout")
            {
                return Self::from_amdgpu_lockup_timeout(&raw);
            }
            if !linux_has_connected_drm_display() {
                return Self::unbounded();
            }
            Self::from_watchdog_seconds(2.0)
        }
        #[cfg(target_os = "windows")]
        {
            // Windows WDDM TDR default is 2.0 s unless overridden in registry.
            Self::from_watchdog_seconds(2.0)
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            Self::from_watchdog_seconds(2.0)
        }
    }
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn is_intel_device(driver_id: i32, vendor_id: u32) -> bool {
    driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA.as_raw()
        || driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS.as_raw()
        || vendor_id == INTEL_VENDOR
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn is_amd_device(driver_id: i32, vendor_id: u32) -> bool {
    driver_id == vk::DriverId::MESA_RADV.as_raw()
        || driver_id == vk::DriverId::AMD_OPEN_SOURCE.as_raw()
        || driver_id == vk::DriverId::AMD_PROPRIETARY.as_raw()
        || vendor_id == AMD_VENDOR
}

/// Parsed state of Linux `/sys/module/amdgpu/parameters/lockup_timeout`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AmdgpuLockupTimeout {
    /// Minimum explicit positive ring timeout, in seconds.
    FiniteSeconds(f64),
    /// Explicitly disabled (`0` or `0,0,...` across all specified rings).
    Disabled,
    /// Empty or unparseable sysfs value (kernel retains finite defaults).
    Unspecified,
}

/// Parse Linux `/sys/module/amdgpu/parameters/lockup_timeout` (milliseconds,
/// optionally comma-separated across `non-compute,gfx,compute,sdma` rings).
/// Distinguishes explicitly disabled (`0`) from empty/unparseable input so
/// empty sysfs defaults never resolve to unbounded.
pub fn parse_amdgpu_lockup_timeout(raw: &str) -> AmdgpuLockupTimeout {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return AmdgpuLockupTimeout::Unspecified;
    }
    let mut min_ms: Option<u64> = None;
    let mut saw_zero = false;
    let mut saw_invalid = false;
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            saw_invalid = true;
            continue;
        }
        match token.parse::<u64>() {
            Ok(0) => saw_zero = true,
            Ok(ms) => min_ms = Some(min_ms.map_or(ms, |cur| cur.min(ms))),
            Err(_) => saw_invalid = true,
        }
    }
    if let Some(ms) = min_ms {
        AmdgpuLockupTimeout::FiniteSeconds(ms as f64 / 1000.0)
    } else if saw_zero && !saw_invalid {
        AmdgpuLockupTimeout::Disabled
    } else {
        AmdgpuLockupTimeout::Unspecified
    }
}

/// Parsed state of Linux Intel `xe` / `i915` DRM engine watchdog sysfs entries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IntelWatchdogTimeout {
    /// Minimum explicit positive engine timeout, in seconds.
    FiniteSeconds(f64),
    /// Explicitly disabled (`0` across all readable engine timeout files).
    Disabled,
    /// No readable or parseable timeout files.
    Unspecified,
}

/// Parse Linux Intel `xe` (`job_timeout_ms`) and `i915`
/// (`preempt_timeout_ms` / `heartbeat_interval_ms`) sysfs timeout values (all
/// in milliseconds). Returns the minimum positive timeout across all readable
/// engines, `Disabled` only when every readable value is explicitly `0`, and
/// `Unspecified` when nothing parseable was read.
pub fn parse_intel_drm_timeouts(
    xe_job_timeout_ms: &[&str],
    i915_engine_timeouts_ms: &[&str],
) -> IntelWatchdogTimeout {
    let mut min_ms: Option<u64> = None;
    let mut saw_zero = false;
    let mut saw_invalid = false;
    for raw in xe_job_timeout_ms.iter().chain(i915_engine_timeouts_ms.iter()) {
        let token = raw.trim();
        if token.is_empty() {
            saw_invalid = true;
            continue;
        }
        match token.parse::<u64>() {
            Ok(0) => saw_zero = true,
            Ok(ms) => min_ms = Some(min_ms.map_or(ms, |cur| cur.min(ms))),
            Err(_) => saw_invalid = true,
        }
    }
    if let Some(ms) = min_ms {
        IntelWatchdogTimeout::FiniteSeconds(ms as f64 / 1000.0)
    } else if saw_zero && !saw_invalid {
        IntelWatchdogTimeout::Disabled
    } else {
        IntelWatchdogTimeout::Unspecified
    }
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn uevent_matches_pci(uevent: &str, pci: PciLocation) -> bool {
    let prefix = format!("{:04x}:{:02x}:{:02x}.", pci.domain, pci.bus, pci.device);
    uevent.lines().any(|line| {
        line.strip_prefix("PCI_SLOT_NAME=")
            .is_some_and(|slot| slot.trim().to_ascii_lowercase().starts_with(&prefix))
    })
}

#[cfg(target_os = "linux")]
fn linux_card_matches_pci(card_path: &std::path::Path, pci: PciLocation) -> bool {
    std::fs::read_to_string(card_path.join("device/uevent"))
        .is_ok_and(|uevent| uevent_matches_pci(&uevent, pci))
}

#[cfg(target_os = "linux")]
fn linux_read_intel_drm_timeouts(pci: Option<PciLocation>) -> (Vec<String>, Vec<String>) {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return (Vec::new(), Vec::new());
    };
    let all_cards: Vec<std::path::PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.starts_with("card")
                        && !name.contains('-')
                        && name[4..].chars().all(|c| c.is_ascii_digit())
                })
        })
        .collect();
    let matched: Vec<std::path::PathBuf> = match pci {
        Some(loc) => {
            let exact: Vec<_> = all_cards
                .iter()
                .filter(|path| linux_card_matches_pci(path, loc))
                .cloned()
                .collect();
            if exact.is_empty() {
                all_cards
            } else {
                exact
            }
        }
        None => all_cards,
    };
    let mut xe_timeouts = Vec::new();
    let mut i915_timeouts = Vec::new();
    for card in &matched {
        // Intel `xe` KMD: /sys/class/drm/cardN/device/tile*/gt*/engines/*/job_timeout_ms
        if let Ok(dev_entries) = std::fs::read_dir(card.join("device")) {
            for tile in dev_entries.flatten() {
                if !tile
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with("tile"))
                {
                    continue;
                }
                let Ok(gt_entries) = std::fs::read_dir(tile.path()) else {
                    continue;
                };
                for gt in gt_entries.flatten() {
                    if !gt
                        .file_name()
                        .to_str()
                        .is_some_and(|name| name.starts_with("gt"))
                    {
                        continue;
                    }
                    let Ok(engines) = std::fs::read_dir(gt.path().join("engines")) else {
                        continue;
                    };
                    for engine in engines.flatten() {
                        if let Ok(raw) =
                            std::fs::read_to_string(engine.path().join("job_timeout_ms"))
                        {
                            xe_timeouts.push(raw);
                        }
                    }
                }
            }
        }
        // Intel `i915` KMD: /sys/class/drm/cardN/engine/*/{preempt_timeout_ms,heartbeat_interval_ms}
        if let Ok(engines) = std::fs::read_dir(card.join("engine")) {
            for engine in engines.flatten() {
                let engine_name = engine.file_name();
                let is_compute_or_render = engine_name
                    .to_str()
                    .is_some_and(|name| name.starts_with("rcs") || name.starts_with("ccs"));
                if !is_compute_or_render {
                    continue;
                }
                for file in ["preempt_timeout_ms", "heartbeat_interval_ms"] {
                    if let Ok(raw) = std::fs::read_to_string(engine.path().join(file)) {
                        i915_timeouts.push(raw);
                    }
                }
            }
        }
    }
    (xe_timeouts, i915_timeouts)
}

#[cfg(target_os = "linux")]
fn linux_has_connected_drm_display() -> bool {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else {
        return false;
    };
    for entry in entries.flatten() {
        let status = entry.path().join("status");
        if let Ok(text) = std::fs::read_to_string(status) {
            if text.trim() == "connected" {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_budget_scales_with_driver_timeout_and_parses_amdgpu_and_intel_drm() {
        let tdr = WatchdogBudget::from_watchdog_seconds(2.0);
        assert_eq!(tdr.submission_seconds, Some(0.1));
        assert_eq!(tdr.division_limit_seconds, Some(0.4));

        let amdgpu = WatchdogBudget::from_watchdog_seconds(10.0);
        assert_eq!(amdgpu.submission_seconds, Some(0.5));
        assert_eq!(amdgpu.division_limit_seconds, Some(2.0));

        let unbounded = WatchdogBudget::unbounded();
        assert_eq!(unbounded.submission_seconds, None);
        assert_eq!(unbounded.division_limit_seconds, None);
        assert_eq!(WatchdogBudget::from_watchdog_seconds(0.0), unbounded);

        // AMD `amdgpu` lockup_timeout parsing:
        assert_eq!(
            parse_amdgpu_lockup_timeout("10000\n"),
            AmdgpuLockupTimeout::FiniteSeconds(10.0)
        );
        assert_eq!(
            parse_amdgpu_lockup_timeout("0\n"),
            AmdgpuLockupTimeout::Disabled
        );
        assert_eq!(
            parse_amdgpu_lockup_timeout("10000,10000,10000,5000"),
            AmdgpuLockupTimeout::FiniteSeconds(5.0)
        );
        assert_eq!(
            parse_amdgpu_lockup_timeout("0,0,0,0"),
            AmdgpuLockupTimeout::Disabled
        );
        assert_eq!(
            parse_amdgpu_lockup_timeout(""),
            AmdgpuLockupTimeout::Unspecified
        );
        assert_eq!(
            parse_amdgpu_lockup_timeout("0,bogus"),
            AmdgpuLockupTimeout::Unspecified
        );
        assert_eq!(WatchdogBudget::from_amdgpu_lockup_timeout(""), tdr);
        assert_eq!(WatchdogBudget::from_amdgpu_lockup_timeout("0\n"), unbounded);

        // Intel `xe` (`job_timeout_ms`, #693) and `i915` (`preempt_timeout_ms` /
        // `heartbeat_interval_ms`, #724) parsing:
        assert_eq!(
            parse_intel_drm_timeouts(&["5000\n"], &[]),
            IntelWatchdogTimeout::FiniteSeconds(5.0)
        );
        let xe = WatchdogBudget::from_intel_drm_timeouts(&["5000\n"], &[], 5.0);
        assert_eq!(xe.submission_seconds, Some(0.25));
        assert_eq!(xe.division_limit_seconds, Some(1.0));

        assert_eq!(
            parse_intel_drm_timeouts(&[], &["640\n", "2500\n"]),
            IntelWatchdogTimeout::FiniteSeconds(0.64)
        );
        let i915 = WatchdogBudget::from_intel_drm_timeouts(&[], &["640\n", "2500\n"], 0.64);
        assert_eq!(i915.submission_seconds, Some(0.032));
        assert_eq!(i915.division_limit_seconds, Some(0.128));

        // Disabling preempt_timeout_ms (0) while keeping heartbeat_interval_ms
        // still preserves the finite heartbeat watchdog.
        assert_eq!(
            parse_intel_drm_timeouts(&[], &["0\n", "2500\n"]),
            IntelWatchdogTimeout::FiniteSeconds(2.5)
        );
        // Only explicit 0 across all readable engines disables the watchdog.
        assert_eq!(
            parse_intel_drm_timeouts(&["0\n"], &[]),
            IntelWatchdogTimeout::Disabled
        );
        assert_eq!(
            WatchdogBudget::from_intel_drm_timeouts(&["0\n"], &[], 5.0),
            unbounded
        );
        // Unreadable/empty sysfs falls back to conservative finite budget
        // instead of unbounded.
        assert_eq!(
            parse_intel_drm_timeouts(&[], &[]),
            IntelWatchdogTimeout::Unspecified
        );
        assert_eq!(
            WatchdogBudget::from_intel_drm_timeouts(&[], &[], 0.64),
            WatchdogBudget::from_watchdog_seconds(0.64)
        );

        // PCI uevent matching scopes sysfs reads to the specific Intel DRM card
        // on multi-GPU systems.
        let mtl_uevent = "DRIVER=i915\nPCI_CLASS=30000\nPCI_SLOT_NAME=0000:00:02.0\n";
        assert!(uevent_matches_pci(
            mtl_uevent,
            PciLocation {
                domain: 0,
                bus: 0,
                device: 2,
            }
        ));
        assert!(!uevent_matches_pci(
            mtl_uevent,
            PciLocation {
                domain: 0,
                bus: 3,
                device: 0,
            }
        ));

        // Vendor/driver classification isolates Intel, AMD, and NVIDIA budgets
        // on multi-GPU hosts.
        assert!(is_intel_device(
            vk::DriverId::INTEL_OPEN_SOURCE_MESA.as_raw(),
            0
        ));
        assert!(is_intel_device(0, INTEL_VENDOR));
        assert!(!is_intel_device(
            vk::DriverId::NVIDIA_PROPRIETARY.as_raw(),
            0x10de
        ));
        assert!(is_amd_device(vk::DriverId::MESA_RADV.as_raw(), 0));
        assert!(is_amd_device(0, AMD_VENDOR));
        assert!(!is_amd_device(
            vk::DriverId::INTEL_OPEN_SOURCE_MESA.as_raw(),
            INTEL_VENDOR
        ));
    }
}
