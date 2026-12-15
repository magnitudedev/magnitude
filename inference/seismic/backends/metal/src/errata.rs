//! Metal / macOS driver errata registry: single-owner table of known OS and
//! Metal runtime bugs, their exact matching predicates, and the private
//! workarounds they activate.
//!
//! Unknown OS versions are always treated as affected (`unknown != fixed`).

/// OS and device facts inspected by Metal errata rules.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DriverInfo<'a> {
    /// Operating-system version string from `NSProcessInfo::operatingSystemVersionString`.
    pub(crate) operating_system: &'a str,
    /// Whether the Metal device supports `MTLResidencySet`.
    pub(crate) supports_residency_sets: bool,
}

/// Strictly private Metal backend workarounds activated by [`DriverErratum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalWorkaround {
    /// Periodically renew `MTLResidencySet::requestResidency()` so macOS does
    /// not let explicit wiring lapse (~1 s) under WindowServer memory pressure.
    RenewResidencySet,
}

/// One Metal / macOS erratum entry.
struct DriverErratum {
    id: &'static str,
    matches: fn(&DriverInfo<'_>) -> bool,
    workaround: MetalWorkaround,
    remove_when: &'static str,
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

/// Parse a macOS semantic version `(major, minor, patch)` from
/// `NSProcessInfo::operatingSystemVersionString` (e.g.
/// `"Version 15.8.2 (Build 24G304)"` or `"Version 26.0 (Build 25A123)"`).
/// Returns `None` if the version cannot be parsed (unknown).
fn parse_macos_version(os: &str) -> Option<(u32, u32, u32)> {
    let token = os
        .split_whitespace()
        .find(|part| part.chars().next().is_some_and(|c| c.is_ascii_digit()))?;
    let mut parts = token.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().map_or(Some(0), |s| s.parse::<u32>().ok())?;
    let patch = parts.next().map_or(Some(0), |s| s.parse::<u32>().ok())?;
    Some((major, minor, patch))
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

const ERRATA: &[DriverErratum] = &[DriverErratum {
    id: "metal.macos.residency_set_renew",
    matches: |info| {
        info.supports_residency_sets
            && version_affected(parse_macos_version(info.operating_system), None)
    },
    workaround: MetalWorkaround::RenewResidencySet,
    remove_when: "macOS retains MTLResidencySet explicit wiring across idle gaps without a ~1 s lapse under WindowServer memory contention",
}];

/// Active Metal driver workarounds detected for one device.
#[derive(Clone, Debug, Default)]
pub(crate) struct MetalWorkarounds {
    matched: Vec<&'static DriverErratum>,
}

impl MetalWorkarounds {
    fn has(&self, workaround: MetalWorkaround) -> bool {
        self.matched.iter().any(|entry| entry.workaround == workaround)
    }

    pub(crate) fn renew_residency_set(&self) -> bool {
        self.has(MetalWorkaround::RenewResidencySet)
    }

    /// Diagnostic IDs of every matched erratum, in table order.
    pub(crate) fn ids(&self) -> Vec<&'static str> {
        self.matched.iter().map(|entry| entry.id).collect()
    }
}

/// Evaluate the Metal errata table against `info`.
pub(crate) fn detect(info: &DriverInfo<'_>) -> MetalWorkarounds {
    let matched = ERRATA
        .iter()
        .filter(|entry| (entry.matches)(info))
        .collect();
    MetalWorkarounds { matched }
}

/// Log any active Metal driver errata workarounds at device open.
pub(crate) fn log_matched(device_name: &str, workarounds: &MetalWorkarounds) {
    if workarounds.matched.is_empty() {
        return;
    }
    let ids = workarounds.ids();
    tracing::info!(
        device = device_name,
        errata = ?ids,
        "active Metal driver errata workarounds"
    );
    for entry in &workarounds.matched {
        tracing::debug!(
            device = device_name,
            erratum = entry.id,
            remove_when = entry.remove_when,
            "matched Metal driver erratum"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn macos_residency_set_renew_positive_negative_and_unknown_version() {
        // Positive: Apple Silicon on macOS 15+ / 27 with residency sets supported.
        let positive = detect(&DriverInfo {
            operating_system: "Version 27.0 (Build 26A100)",
            supports_residency_sets: true,
        });
        assert!(positive.renew_residency_set());
        assert_eq!(positive.ids(), vec!["metal.macos.residency_set_renew"]);

        // Adjacent negative: device without MTLResidencySet support (e.g. Intel Mac).
        let negative = detect(&DriverInfo {
            operating_system: "Version 15.8.2 (Build 24G304)",
            supports_residency_sets: false,
        });
        assert!(!negative.renew_residency_set());
        assert!(negative.ids().is_empty());

        // Unknown / unparseable OS version => treated as affected (unknown != fixed).
        let unknown = detect(&DriverInfo {
            operating_system: "",
            supports_residency_sets: true,
        });
        assert!(unknown.renew_residency_set());
        assert_eq!(unknown.ids(), vec!["metal.macos.residency_set_renew"]);
    }

    #[test]
    fn parse_macos_version_and_unknown_not_fixed_bounds() {
        assert_eq!(
            parse_macos_version("Version 15.8.2 (Build 24G304)"),
            Some((15, 8, 2))
        );
        assert_eq!(
            parse_macos_version("Version 26.0 (Build 25A123)"),
            Some((26, 0, 0))
        );
        assert_eq!(parse_macos_version("unknown"), None);

        assert!(version_affected::<(u32, u32, u32)>(None, Some((28, 0, 0))));
        assert!(version_affected(Some((27, 0, 0)), Some((28, 0, 0))));
        assert!(!version_affected(Some((28, 0, 0)), Some((28, 0, 0))));
    }
}
