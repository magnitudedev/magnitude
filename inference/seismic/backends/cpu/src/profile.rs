//! Permitted CPU workers, instruction tier and host allocation limits.

pub const SCRATCH_ALIGNMENT: u64 = 4096;

/// The host address-size limit on one allocation, aligned to the scratch
/// granule. This is the allocation limit, not RAM capacity.
pub const MAX_ALLOCATION_BYTES: u64 = (isize::MAX as u64) & !(SCRATCH_ALIGNMENT - 1);

/// Fixed-width SIMD register classes used for host buffer alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdTier {
    Bits128,
    Bits256,
    Bits512,
}

impl SimdTier {
    pub const fn bits(self) -> u16 {
        match self {
            Self::Bits128 => 128,
            Self::Bits256 => 256,
            Self::Bits512 => 512,
        }
    }

    pub const fn f32_lanes(self) -> u16 {
        self.bits() / 32
    }
}

use seismic_native_cpu::{Tier, isa::HostTier};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Host {
    pub(crate) tier: HostTier,
    pub(crate) properties: seismic_lang::device::cpu::Properties,
}

impl Host {
    pub(crate) fn worker_limit(cores: std::num::NonZeroUsize) -> usize {
        cores.get().min(seismic_lang::cpu::CPU_MAX_UNITS as usize)
    }

    pub(crate) fn detect(cores: std::num::NonZeroUsize) -> Result<Self, String> {
        Self::for_tier(cores, HostTier::detect())
    }

    fn for_tier(cores: std::num::NonZeroUsize, detected: Option<HostTier>) -> Result<Self, String> {
        let tier = detected.ok_or_else(missing_tier)?;
        let participants = Self::worker_limit(cores);
        let properties = seismic_lang::device::cpu::describe(
            &Pool { participants }, &Default::default(),
        ).expect("a nonempty CPU pool supplies every required property");
        Ok(Self { tier, properties })
    }

    pub(crate) fn workers(&self) -> usize {
        self.properties.units.get() as usize
    }

    pub(crate) fn tuning_identity(&self, siblings: &[u32]) -> String {
        let mut key = format!(
            "cpu;{};workers {};tier {};library {}",
            std::env::consts::ARCH, self.workers(), self.tier.tier().name(), seismic_native_cpu::VERSION
        );
        if !siblings.is_empty() {
            key.push_str(&format!(";smt {siblings:?}"));
        }
        key
    }
}

fn missing_tier() -> String {
    let minimum = Tier::all()[0];
    format!(
        "CPU execution requires {} ({}) or higher; expose these CPU features to the virtual machine",
        minimum.name(), minimum.features()
    )
}

/// The sources of a CPU device's properties: its worker pool.
struct Pool {
    participants: usize,
}

impl seismic_lang::device::cpu::Queries for Pool {
    fn worker_cores(&self) -> Option<u64> {
        Some(self.participants as u64)
    }

    fn bf16_tiles(&self) -> Option<bool> {
        Some(seismic_lang::cpu::host_bf16_tiles())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroUsize;

    #[test]
    fn cpu_discovery_enforces_the_native_instruction_set_floor() {
        let reason = Host::for_tier(NonZeroUsize::MIN, None).unwrap_err();
        assert!(reason.contains(Tier::all()[0].features()));
    }

    #[test]
    fn cpu_tuning_tracks_worker_permissions_at_fixed_tier() {
        let Some(tier) = HostTier::detect() else { return };
        let host = |count| Host::for_tier(NonZeroUsize::new(count).unwrap(), Some(tier)).unwrap();
        assert_eq!(host(usize::MAX).workers(), seismic_lang::cpu::CPU_MAX_UNITS as usize);
        let ten = host(10);
        assert_eq!(ten.workers(), 10);
        assert_eq!(ten.tuning_identity(&[]), host(10).tuning_identity(&[]));
        assert_ne!(ten.tuning_identity(&[]), host(8).tuning_identity(&[]));
        assert_ne!(ten.tuning_identity(&[0]), ten.tuning_identity(&[1]));
        assert_ne!(ten.tuning_identity(&[0]), ten.tuning_identity(&[]));
    }
}
