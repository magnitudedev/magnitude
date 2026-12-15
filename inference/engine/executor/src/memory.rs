//! Engine-level memory: thin ML policy and device facade ([`ledger`],
//! [`policy`], [`shortage`], [`scratch`]) over the single process-wide
//! [`seismic::memory::ledger`] authority (`headroom`, `supply`, `Ledgers`),
//! state sizing from the page rule ([`magnitude_state::state_bytes`]), and the
//! demand vocabulary ([`ClaimDemand`]).

pub use policy::{next_serving_request_id, WARMUP_REQUEST_ID};
/// Store capacity and reserve policy for model sizing.
pub mod headroom {
    pub use seismic::memory::ledger::{
        discrete_host_aperture, discrete_host_aperture_access_path, discrete_host_aperture_static,
        unwired_uma_os_reserve, DiscreteCacheReservePolicy, ProjectionMode, StoreHeadroomInput,
        StoreReservePolicy,
    };
}
/// Inputs to the store ledger and its reserve calculation.
pub mod supply {
    pub use seismic::memory::ledger::{
        discrete_cuda_elastic_headroom, discrete_device_cache_reserve, discrete_device_safe_occupancy,
        unified_gpu_bank_reserve, wddm_local_cache_reserve, DiscreteCacheReservePolicy, Reading,
    };
}
pub mod ledger;
pub(crate) mod policy;
pub mod scratch;
pub mod shortage;

/// The contracts a claim's bytes are placed under: a claim's words are its
/// `Shared` bytes.
pub const CLAIMED: [seismic::Contract; 3] =
    [seismic::Contract::DeviceOnly, seismic::Contract::Upload, seismic::Contract::Shared];

/// What one claim demands of its device's storage: bytes of device, upload
/// and host storage, the part of its device bytes the backend stages
/// through host RAM, and device and host bytes a reservation commits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClaimDemand {
    /// Device bytes allocated as the backend allocates, which the free space
    /// of the blocks the device holds serves first.
    pub device: u64,
    /// Upload storage bytes: what the host only writes (a reservation's
    /// record table).
    pub upload: u64,
    /// Host storage bytes allocated as the backend allocates: shared
    /// tensors (`Tensor::shared`), which the host reads and writes in place
    /// and the free space of the host blocks the device holds serves first.
    pub shared: u64,
    pub staged: u64,
    /// Host storage bytes of a host tier's granule pool ([`Self::pooled`]).
    pub host: u64,
}

impl ClaimDemand {
    /// The storage the claim covers: its device, upload, shared and host
    /// bytes.
    pub fn bytes(self) -> u64 {
        self.device
            .saturating_add(self.upload)
            .saturating_add(self.shared)
            .saturating_add(self.host)
    }

    /// Exact sum for planning, where overflow must refuse the plan.
    pub fn checked_bytes(self) -> Option<u64> {
        self.device
            .checked_add(self.upload)?
            .checked_add(self.shared)?
            .checked_add(self.host)
    }

    /// Exact composition of independently owned storage demands.
    pub fn checked_plus(self, other: Self) -> Option<Self> {
        Some(Self {
            device: self.device.checked_add(other.device)?,
            upload: self.upload.checked_add(other.upload)?,
            shared: self.shared.checked_add(other.shared)?,
            staged: self.staged.checked_add(other.staged)?,
            host: self.host.checked_add(other.host)?,
        })
    }

    /// Exact subtraction of a constituent storage demand.
    pub fn checked_minus(self, other: Self) -> Option<Self> {
        Some(Self {
            device: self.device.checked_sub(other.device)?,
            upload: self.upload.checked_sub(other.upload)?,
            shared: self.shared.checked_sub(other.shared)?,
            staged: self.staged.checked_sub(other.staged)?,
            host: self.host.checked_sub(other.host)?,
        })
    }

    /// Exact composition of every one of `demands` ([`Self::checked_plus`]).
    pub fn checked_sum(demands: impl IntoIterator<Item = Self>) -> Option<Self> {
        demands.into_iter().try_fold(Self::default(), Self::checked_plus)
    }

    /// A tier's granule pool of `bytes`: blocks of its store's plain
    /// allocator, the device's for the bank and host RAM for a host tier.
    pub fn pooled(tier: crate::planning::BankTier, bytes: u64) -> Self {
        match tier {
            crate::planning::BankTier::Bank => Self { device: bytes, ..Self::default() },
            crate::planning::BankTier::Host => Self { host: bytes, ..Self::default() },
        }
    }

    /// Physical placement totals.
    pub fn storage_bytes(self, kind: seismic::Contract) -> Option<u64> {
        match kind {
            seismic::Contract::DeviceOnly => Some(self.device),
            seismic::Contract::Upload => Some(self.upload),
            seismic::Contract::Shared => self.shared.checked_add(self.host),
            // A claim's words are its `shared` bytes: they lie where
            // fixed `Shared` buffers do, by the same admission.
            seismic::Contract::Words => Some(0),
        }
    }

    /// This demand and `other` together.
    pub fn plus(self, other: Self) -> Self {
        Self {
            device: self.device.saturating_add(other.device),
            upload: self.upload.saturating_add(other.upload),
            shared: self.shared.saturating_add(other.shared),
            staged: self.staged.saturating_add(other.staged),
            host: self.host.saturating_add(other.host),
        }
    }
}
