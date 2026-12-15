//! A machine-line workload bound to the opened CPU executor.
use seismic_native_cpu::peak::Peak;
pub use seismic_native_cpu::peak::{Operand as PeakOperand, CHAINS as PEAK_CHAINS};

pub struct CpuProbe {
    workers: usize,
    lanes: u64,
    peak: Peak,
}

impl crate::Executor {
    pub fn peak(
        &self,
        operand: PeakOperand,
        lanes: u64,
        steps: u64,
        chains: u32,
    ) -> Result<CpuProbe, String> {
        if lanes == 0 {
            return Err("empty CPU peak".into());
        }
        Ok(CpuProbe {
            workers: self.workers(),
            lanes,
            peak: Peak::new(self.pool.host.tier, operand, steps, chains)?,
        })
    }
}

impl crate::NativeSteps for CpuProbe {
    fn count(&self) -> usize {
        1
    }
    fn step(&self, _: usize) -> crate::NativeStep {
        crate::NativeStep {
            items: self.lanes,
            shared_bytes: 0,
            workers: self.workers,
        }
    }
    fn run(&self, _: usize, _: u64, _: &mut [u8]) {
        self.peak.run();
    }
}
