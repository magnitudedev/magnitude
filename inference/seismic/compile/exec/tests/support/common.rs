//! Guards and reference comparisons shared by the hardware experiments.
pub use floor::{
    build_execution_report, parse_ptxas_stats, CompileTiming, HardwareFloorSpec, PtxasStats,
    TrafficTotals,
};
pub use seismic::floor;
pub use seismic_exec::{verify_f32_parity, ExecError};

mod sealed {
    pub trait Sealed {}
}

/// Sealed plain-old-data marker trait for host/device typed buffer transfers.
///
/// # Safety
/// Implemented exclusively for primitive numeric types that contain no padding
/// bytes and for which every bit pattern is a valid value.
pub unsafe trait ExecPod: Copy + Default + sealed::Sealed + 'static {}

macro_rules! impl_exec_pod {
    ($($t:ty),* $(,)?) => {
        $(
            impl sealed::Sealed for $t {}
            unsafe impl ExecPod for $t {}
        )*
    };
}

impl_exec_pod!(u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64);

/// Distinct bit-exact sentinel value used to guard leading/trailing output bands
/// against out-of-bounds kernel stores.
pub const F32_SENTINEL_BITS: u32 = 0xDEADBEEF;

/// Host-side guarded `f32` buffer layout with `guard_elems` leading and trailing
/// sentinel elements surrounding the payload region.
#[derive(Clone, Debug)]
pub struct GuardedF32Buffer {
    pub guard_elems: usize,
    pub payload_elems: usize,
    pub data: Vec<f32>,
}

impl GuardedF32Buffer {
    pub fn new(payload_elems: usize, guard_elems: usize) -> Self {
        let sentinel = f32::from_bits(F32_SENTINEL_BITS);
        let mut data = vec![sentinel; guard_elems + payload_elems + guard_elems];
        for v in &mut data[guard_elems..guard_elems + payload_elems] {
            *v = 0.0;
        }
        Self {
            guard_elems,
            payload_elems,
            data,
        }
    }

    pub fn payload_byte_offset(&self) -> u64 {
        (self.guard_elems * std::mem::size_of::<f32>()) as u64
    }

    pub fn total_elems(&self) -> usize {
        self.data.len()
    }

    /// Verify every leading and trailing sentinel element still holds exact
    /// [`F32_SENTINEL_BITS`], and return the payload slice.
    pub fn verify_and_payload<'a>(&self, downloaded: &'a [f32]) -> Result<&'a [f32], ExecError> {
        if downloaded.len() != self.data.len() {
            return Err(ExecError::SentinelCorrupted(format!(
                "downloaded length {} != guarded length {}",
                downloaded.len(),
                self.data.len()
            )));
        }
        for (i, &val) in downloaded.iter().enumerate().take(self.guard_elems) {
            let bits = val.to_bits();
            if bits != F32_SENTINEL_BITS {
                return Err(ExecError::SentinelCorrupted(format!(
                    "leading guard[{i}] overwritten: expected 0x{F32_SENTINEL_BITS:08X}, got 0x{bits:08X}"
                )));
            }
        }
        let tail_start = self.guard_elems + self.payload_elems;
        for (offset, &val) in downloaded[tail_start..].iter().enumerate() {
            let bits = val.to_bits();
            if bits != F32_SENTINEL_BITS {
                return Err(ExecError::SentinelCorrupted(format!(
                    "trailing guard[{offset}] overwritten: expected 0x{F32_SENTINEL_BITS:08X}, got 0x{bits:08X}"
                )));
            }
        }
        Ok(&downloaded[self.guard_elems..tail_start])
    }
}
