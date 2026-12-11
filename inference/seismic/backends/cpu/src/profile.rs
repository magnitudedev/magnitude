//! Host CPU allocation and alignment limits.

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
