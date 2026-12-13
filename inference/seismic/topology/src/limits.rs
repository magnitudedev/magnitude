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

/// Parse a string-encoded GPU [`PhysicalIdentity`] (`uuid:<32-hex>` or
/// `registry:<hex>`), matching [`PhysicalIdentity`]'s `Display` format.
pub fn parse_gpu_physical_identity(raw: &str) -> Result<PhysicalIdentity, String> {
    if let Some(hex) = raw.strip_prefix("uuid:") {
        if hex.len() != 32 {
            return Err(format!(
                "invalid GPU physical identity '{raw}': expected 32 hex digits after 'uuid:'"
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
            uuid,
            StoreMemoryLimit {
                max_bytes: Some(12 << 30),
                reserve_bytes: None,
            },
        );
        let json = serde_json::to_string(&limits).expect("serialize");
        let parsed: MemoryLimits = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, limits);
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
}
