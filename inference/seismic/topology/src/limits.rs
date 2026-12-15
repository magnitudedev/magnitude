//! User-configured memory limits over physical stores ([`MemoryLimits`],
//! [`StoreMemoryLimit`]).
//!
//! Limits are an overlay applied at sampling, fit, planning, and runtime
//! enforcement — never by mutating physical capacities in [`DeviceTopology`].
//! Keeping [`DeviceTopology`] physical preserves [`crate::Revision`] and kernel
//! measurement keys (`SettledMeasurementKey`) whenever limits change.

use crate::model::{
    DeviceMemory, DeviceTopology, PhysicalDeviceId, PhysicalIdentity, StoreId, StoreKind,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Configured bounds on a single memory store (host RAM or one GPU's VRAM).
///
/// NOTE: Do NOT add `skip_serializing_if` here — `MemoryLimits` travels inside
/// `ExecutionManifest` over `postcard` (a non-self-describing binary format),
/// where skipping fields corrupts wire decoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StoreMemoryLimit {
    /// Hard ceiling on bytes Magnitude itself may hold in this store.
    /// Never overrides tighter OS/cgroup/driver ceilings.
    #[serde(default)]
    pub max_bytes: Option<u64>,
    /// Minimum bytes kept free in this store for OS / other workloads.
    #[serde(default)]
    pub reserve_bytes: Option<u64>,
}

impl StoreMemoryLimit {
    /// True iff neither `max_bytes` nor `reserve_bytes` is configured.
    pub const fn is_empty(&self) -> bool {
        self.max_bytes.is_none() && self.reserve_bytes.is_none()
    }
}

/// User-configured RAM and VRAM limits across the machine's stores.
///
/// NOTE: Do NOT add `skip_serializing_if` here — serialized over `postcard` IPC.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemoryLimits {
    /// System RAM (and the single Unified Memory pool on Mac / APU / DGX Spark).
    #[serde(default)]
    pub host: StoreMemoryLimit,
    /// Default limit for discrete GPUs (`DeviceMemory::Own`) unless overridden in `devices`.
    #[serde(default)]
    pub vram: StoreMemoryLimit,
    /// Per-physical-GPU overrides keyed by backend-independent `PhysicalIdentity`
    /// (`uuid:...` / `registry:...`). Replaces `vram` for that GPU (never stacks).
    #[serde(default, with = "devices_map")]
    pub devices: BTreeMap<PhysicalIdentity, StoreMemoryLimit>,
}

impl MemoryLimits {
    /// True iff all configured limits are automatic (unset).
    pub fn is_default(&self) -> bool {
        self.host.is_empty()
            && self.vram.is_empty()
            && self.devices.values().all(|limit| limit.is_empty())
    }

    /// Return a normalized copy with empty `devices` entries pruned.
    pub fn normalized(&self) -> Self {
        Self {
            host: self.host,
            vram: self.vram,
            devices: self
                .devices
                .iter()
                .filter(|(_, limit)| !limit.is_empty())
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
        }
    }

    /// Resolve the effective [`StoreMemoryLimit`] for physical device `physical_id`.
    ///
    /// - `DeviceMemory::Own`: `devices[identity]` if present (replaces `vram`,
    ///   never stacks), else `self.vram`.
    /// - `DeviceMemory::Host` (unified Mac / APU / integrated GPU): `self.host`.
    /// - `DeviceMemory::Undecided` or unknown device: empty.
    pub fn for_physical(
        &self,
        topology: &DeviceTopology,
        physical_id: PhysicalDeviceId,
    ) -> StoreMemoryLimit {
        let Some(physical) = topology.physical_device(physical_id) else {
            return StoreMemoryLimit::default();
        };
        match physical.memory() {
            DeviceMemory::Own => self
                .devices
                .get(physical.identity())
                .copied()
                .filter(|limit| !limit.is_empty())
                .unwrap_or(self.vram),
            DeviceMemory::Host => self.host,
            DeviceMemory::Undecided => StoreMemoryLimit::default(),
        }
    }

    /// Resolve the effective [`StoreMemoryLimit`] for `store_id` in `topology`:
    ///
    /// - `StoreKind::HostRam` -> `self.host` (ignores `vram` and `devices`).
    /// - `StoreKind::DeviceMemory(phys)` where `physical.memory() == DeviceMemory::Own`
    ///   -> `devices.get(phys).unwrap_or(self.vram)` (replaces, never stacks).
    /// - `StoreKind::DeviceMemory(phys)` where `physical.memory() == DeviceMemory::Host`
    ///   (APU BIOS carve-out) -> `self.host` unified cap (not `self.vram`).
    /// - `StoreKind::Volume(_)` -> empty (volumes have no memory limits).
    pub fn for_store(&self, topology: &DeviceTopology, store_id: StoreId) -> StoreMemoryLimit {
        let Some(store) = topology.store(store_id) else {
            return StoreMemoryLimit::default();
        };
        match store.kind() {
            StoreKind::HostRam => self.host,
            StoreKind::DeviceMemory(physical_id) => self.for_physical(topology, *physical_id),
            StoreKind::Volume(_) => StoreMemoryLimit::default(),
        }
    }
}

/// Environment variable overriding host RAM / unified memory hard ceiling (`host.max_bytes`).
pub const ENV_RAM_MAX: &str = "MAGNITUDE_RAM_MAX";
/// Environment variable overriding host RAM / unified memory reserve (`host.reserve_bytes`).
pub const ENV_RAM_RESERVE: &str = "MAGNITUDE_RAM_RESERVE";
/// Environment variable overriding default discrete GPU VRAM hard ceiling (`vram.max_bytes`).
pub const ENV_VRAM_MAX: &str = "MAGNITUDE_VRAM_MAX";
/// Environment variable overriding default discrete GPU VRAM reserve (`vram.reserve_bytes`).
pub const ENV_VRAM_RESERVE: &str = "MAGNITUDE_VRAM_RESERVE";

/// Parse a human-readable memory size string (e.g. `44G`, `16GiB`, `512M`,
/// `1.5GB`, or a raw integer byte count `47244640256`) into a byte count.
///
/// Uses binary (1024-based) units to match OS and engine MiB/GiB accounting.
pub fn parse_memory_size_bytes(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty memory size".to_owned());
    }
    let split = trimmed
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(trimmed.len());
    let number = &trimmed[..split];
    let suffix = trimmed[split..].trim().to_ascii_lowercase();
    if number.is_empty() {
        return Err(format!("invalid memory size '{raw}': missing numeric value"));
    }
    let multiplier: u128 = match suffix.as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1u128 << 10,
        "m" | "mb" | "mib" => 1u128 << 20,
        "g" | "gb" | "gib" => 1u128 << 30,
        "t" | "tb" | "tib" => 1u128 << 40,
        _ => {
            return Err(format!(
                "invalid memory size '{raw}': unsupported unit '{suffix}' (expected B, K/KiB, M/MiB, G/GiB, or T/TiB)"
            ));
        }
    };
    let bytes_u128 = if let Some((whole_str, frac_str)) = number.split_once('.') {
        if whole_str.is_empty() || frac_str.is_empty() || frac_str.contains('.') {
            return Err(format!("invalid memory size '{raw}': malformed decimal number"));
        }
        let whole: u128 = whole_str
            .parse()
            .map_err(|_| format!("invalid memory size '{raw}': invalid integer part"))?;
        let whole_bytes = whole
            .checked_mul(multiplier)
            .ok_or_else(|| format!("invalid memory size '{raw}': byte count overflows u64"))?;
        // Use up to 18 fractional digits so 10^digits * multiplier fits in u128 without overflow.
        let frac_trimmed = &frac_str[..frac_str.len().min(18)];
        let frac: u128 = frac_trimmed
            .parse()
            .map_err(|_| format!("invalid memory size '{raw}': invalid fractional part"))?;
        let scale = 10u128.pow(frac_trimmed.len() as u32);
        let frac_bytes = frac
            .checked_mul(multiplier)
            .and_then(|n| n.checked_add(scale / 2))
            .map(|n| n / scale)
            .ok_or_else(|| format!("invalid memory size '{raw}': byte count overflows u64"))?;
        whole_bytes
            .checked_add(frac_bytes)
            .ok_or_else(|| format!("invalid memory size '{raw}': byte count overflows u64"))?
    } else {
        let whole: u128 = number
            .parse()
            .map_err(|_| format!("invalid memory size '{raw}': invalid byte count"))?;
        whole
            .checked_mul(multiplier)
            .ok_or_else(|| format!("invalid memory size '{raw}': byte count overflows u64"))?
    };
    u64::try_from(bytes_u128)
        .map_err(|_| format!("invalid memory size '{raw}': byte count overflows u64"))
}

impl MemoryLimits {
    /// Layer `MAGNITUDE_{RAM,VRAM}_{MAX,RESERVE}` environment overrides onto
    /// `self`, returning the updated normalized limits alongside any explicit
    /// warnings for unparseable environment values (never silently ignoring
    /// malformed input).
    pub fn apply_env_overrides(&self, lookup: impl Fn(&str) -> Option<String>) -> (Self, Vec<String>) {
        let mut warnings = Vec::new();
        let mut read_env = |name: &str| -> Option<u64> {
            let raw = lookup(name)?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            match parse_memory_size_bytes(trimmed) {
                Ok(bytes) => Some(bytes),
                Err(_) => {
                    warnings.push(format!(
                        "Ignoring invalid {name}=\"{trimmed}\": expected a byte count or size such as 44G, 16GiB, or 512M"
                    ));
                    None
                }
            }
        };
        let mut next = self.clone();
        if let Some(bytes) = read_env(ENV_RAM_MAX) {
            next.host.max_bytes = Some(bytes);
        }
        if let Some(bytes) = read_env(ENV_RAM_RESERVE) {
            next.host.reserve_bytes = (bytes > 0).then_some(bytes);
        }
        if let Some(bytes) = read_env(ENV_VRAM_MAX) {
            next.vram.max_bytes = Some(bytes);
        }
        if let Some(bytes) = read_env(ENV_VRAM_RESERVE) {
            next.vram.reserve_bytes = (bytes > 0).then_some(bytes);
        }
        (next.normalized(), warnings)
    }
}

/// Parse a string-encoded GPU [`PhysicalIdentity`] (`uuid:<32-hex>` or
/// `registry:<hex>`), matching [`PhysicalIdentity`]'s `Display` format.
pub fn parse_gpu_physical_identity(raw: &str) -> Result<PhysicalIdentity, String> {
    if let Some(hex) = raw.strip_prefix("uuid:") {
        if !hex.is_ascii() || hex.len() != 32 {
            return Err(format!(
                "invalid GPU physical identity '{raw}': expected 32 ASCII hex digits after 'uuid:'"
            ));
        }
        let mut bytes = [0u8; 16];
        for (i, slot) in bytes.iter_mut().enumerate() {
            let pair = &hex[i * 2..i * 2 + 2];
            *slot = u8::from_str_radix(pair, 16).map_err(|_| {
                format!("invalid GPU physical identity '{raw}': non-hex character in UUID")
            })?;
        }
        return Ok(PhysicalIdentity::Uuid(bytes));
    }
    if let Some(hex) = raw.strip_prefix("registry:") {
        if hex.is_empty() || hex.len() > 16 {
            return Err(format!(
                "invalid GPU physical identity '{raw}': expected 1..=16 hex digits after 'registry:'"
            ));
        }
        let id = u64::from_str_radix(hex, 16).map_err(|_| {
            format!("invalid GPU physical identity '{raw}': non-hex character in registry ID")
        })?;
        return Ok(PhysicalIdentity::Registry(id));
    }
    Err(format!(
        "invalid GPU physical identity '{raw}': expected 'uuid:<32-hex>' or 'registry:<hex>'"
    ))
}

mod devices_map {
    use super::{parse_gpu_physical_identity, PhysicalIdentity, StoreMemoryLimit};
    use serde::de::{self, MapAccess, Visitor};
    use serde::ser::SerializeMap;
    use serde::{Deserializer, Serializer};
    use std::collections::BTreeMap;
    use std::fmt;

    pub fn serialize<S>(
        map: &BTreeMap<PhysicalIdentity, StoreMemoryLimit>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut ser = serializer.serialize_map(Some(map.len()))?;
        for (key, value) in map {
            ser.serialize_entry(&key.to_string(), value)?;
        }
        ser.end()
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<BTreeMap<PhysicalIdentity, StoreMemoryLimit>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct DevicesVisitor;

        impl<'de> Visitor<'de> for DevicesVisitor {
            type Value = BTreeMap<PhysicalIdentity, StoreMemoryLimit>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a map of GPU physical identities to memory limits")
            }

            fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut map = BTreeMap::new();
                while let Some((key, value)) = access.next_entry::<String, StoreMemoryLimit>()? {
                    let parsed = parse_gpu_physical_identity(&key).map_err(de::Error::custom)?;
                    map.insert(parsed, value);
                }
                Ok(map)
            }
        }

        deserializer.deserialize_map(DevicesVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::recorded;

    #[test]
    fn gpu_physical_identity_round_trips() {
        let uuid = PhysicalIdentity::Uuid([
            0x8f, 0x1c, 0x3a, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa,
            0xbb, 0xcc,
        ]);
        let uuid_str = uuid.to_string();
        assert_eq!(parse_gpu_physical_identity(&uuid_str), Ok(uuid.clone()));

        let reg = PhysicalIdentity::Registry(0x0000_0001_0000_04a2);
        let reg_str = reg.to_string();
        assert_eq!(parse_gpu_physical_identity(&reg_str), Ok(reg.clone()));

        assert!(parse_gpu_physical_identity("host").is_err());
        assert!(parse_gpu_physical_identity("uuid:zzzz").is_err());
        assert!(parse_gpu_physical_identity("registry:").is_err());

        let mut limits = MemoryLimits {
            host: StoreMemoryLimit {
                max_bytes: Some(44 << 30),
                reserve_bytes: None,
            },
            vram: StoreMemoryLimit {
                max_bytes: Some(16 << 30),
                reserve_bytes: Some(2 << 30),
            },
            devices: BTreeMap::new(),
        };
        limits.devices.insert(
            uuid.clone(),
            StoreMemoryLimit {
                max_bytes: Some(12 << 30),
                reserve_bytes: None,
            },
        );
        let json = serde_json::to_string(&limits).expect("serialize");
        let parsed: MemoryLimits = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, limits);

        // `is_default` and `normalized` prune empty per-device entries.
        let mut empty_override = MemoryLimits::default();
        empty_override
            .devices
            .insert(uuid, StoreMemoryLimit::default());
        assert!(empty_override.is_default());
        assert!(empty_override.normalized().devices.is_empty());
    }

    #[test]
    fn for_store_resolves_host_discrete_override_and_apu_carveout() {
        let rtx = recorded::rtx3090();
        let gpu_store = rtx
            .stores()
            .iter()
            .find(|s| matches!(s.kind(), StoreKind::DeviceMemory(_)))
            .expect("discrete GPU store");
        let gpu_phys = match gpu_store.kind() {
            StoreKind::DeviceMemory(id) => rtx.physical_device(*id).unwrap().identity().clone(),
            _ => unreachable!(),
        };

        let host_lim = StoreMemoryLimit {
            max_bytes: Some(32 << 30),
            reserve_bytes: Some(4 << 30),
        };
        let vram_lim = StoreMemoryLimit {
            max_bytes: Some(16 << 30),
            reserve_bytes: Some(2 << 30),
        };
        let dev_lim = StoreMemoryLimit {
            max_bytes: Some(12 << 30),
            reserve_bytes: None,
        };

        // Without per-device override: falls back to `vram`.
        let limits = MemoryLimits {
            host: host_lim,
            vram: vram_lim,
            devices: BTreeMap::new(),
        };
        assert_eq!(limits.for_store(&rtx, rtx.host_ram().id()), host_lim);
        assert_eq!(limits.for_store(&rtx, gpu_store.id()), vram_lim);

        // With per-device override: replaces `vram` (never stacks `vram.reserve_bytes`).
        let mut with_override = limits.clone();
        with_override.devices.insert(gpu_phys, dev_lim);
        assert_eq!(with_override.for_store(&rtx, gpu_store.id()), dev_lim);
        assert_eq!(with_override.for_store(&rtx, rtx.host_ram().id()), host_lim);

        // APU BIOS carve-out (`DeviceMemory::Host`) is governed by `host`, not `vram`.
        let strix = recorded::strix_halo_windows();
        let apu_store = strix
            .stores()
            .iter()
            .find(|s| matches!(s.kind(), StoreKind::DeviceMemory(_)))
            .expect("APU dedicated store");
        assert_eq!(limits.for_store(&strix, apu_store.id()), host_lim);
    }

    #[test]
    fn parse_memory_size_bytes_handles_binary_units_decimals_and_rejections() {
        assert_eq!(parse_memory_size_bytes("0"), Ok(0));
        assert_eq!(parse_memory_size_bytes("47244640256"), Ok(44 << 30));
        assert_eq!(parse_memory_size_bytes("512M"), Ok(512 << 20));
        assert_eq!(parse_memory_size_bytes("512 MiB"), Ok(512 << 20));
        assert_eq!(parse_memory_size_bytes("44g"), Ok(44 << 30));
        assert_eq!(parse_memory_size_bytes("16GB"), Ok(16 << 30));
        assert_eq!(parse_memory_size_bytes("1.5GiB"), Ok(1536 << 20));
        assert_eq!(parse_memory_size_bytes("2T"), Ok(2u64 << 40));
        assert_eq!(parse_memory_size_bytes("1024b"), Ok(1024));
        assert_eq!(parse_memory_size_bytes("4k"), Ok(4096));

        assert!(parse_memory_size_bytes("").is_err());
        assert!(parse_memory_size_bytes("   ").is_err());
        assert!(parse_memory_size_bytes("-8G").is_err());
        assert!(parse_memory_size_bytes("16XB").is_err());
        assert!(parse_memory_size_bytes("1.2.3G").is_err());
        assert!(parse_memory_size_bytes(".5G").is_err());
        assert!(parse_memory_size_bytes("5.G").is_err());
        assert!(parse_memory_size_bytes("99999999999999999999T").is_err());
    }

    #[test]
    fn apply_env_overrides_layers_valid_values_and_reports_invalid_warnings() {
        let gpu_id = PhysicalIdentity::Uuid([0x42; 16]);
        let mut base = MemoryLimits {
            host: StoreMemoryLimit {
                max_bytes: Some(48 << 30),
                reserve_bytes: Some(4 << 30),
            },
            vram: StoreMemoryLimit {
                max_bytes: Some(20 << 30),
                reserve_bytes: None,
            },
            devices: BTreeMap::new(),
        };
        base.devices.insert(
            gpu_id.clone(),
            StoreMemoryLimit {
                max_bytes: Some(12 << 30),
                reserve_bytes: None,
            },
        );

        let (merged, warnings) = base.apply_env_overrides(|name| match name {
            ENV_RAM_MAX => Some("32G".to_owned()),
            ENV_RAM_RESERVE => Some("0".to_owned()),
            ENV_VRAM_MAX => Some("not-a-size".to_owned()),
            ENV_VRAM_RESERVE => Some("2GiB".to_owned()),
            _ => None,
        });

        assert_eq!(merged.host.max_bytes, Some(32 << 30));
        assert_eq!(merged.host.reserve_bytes, None);
        // Invalid MAGNITUDE_VRAM_MAX leaves base untouched and surfaces an explicit warning.
        assert_eq!(merged.vram.max_bytes, Some(20 << 30));
        assert_eq!(merged.vram.reserve_bytes, Some(2 << 30));
        assert_eq!(merged.devices.get(&gpu_id).and_then(|d| d.max_bytes), Some(12 << 30));
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains(ENV_VRAM_MAX));
    }

    #[test]
    fn parse_gpu_physical_identity_rejects_non_ascii_32_byte_utf8_without_panicking() {
        // 16 two-byte UTF-8 chars == 32 bytes, not 32 ASCII hex digits.
        let non_ascii_32_bytes = format!("uuid:{}", "é".repeat(16));
        assert_eq!(non_ascii_32_bytes.len() - "uuid:".len(), 32);
        let err = parse_gpu_physical_identity(&non_ascii_32_bytes)
            .expect_err("non-ASCII 32-byte UTF-8 UUID must return Err instead of panicking");
        assert!(err.contains("32 ASCII hex digits"));
    }
}
