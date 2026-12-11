//! Thin live-silicon CPU SIMD execution runner (`CpuDirectRunner`) for the
//! 4-layer Seismic compiler (`lower_scheduled_kernel` -> `CpuSimdEmitter` ->
//! native C11 + SIMD -> `dlopen`).
//!
//! Uses a single-owner persistent [`CpuThreadPool`] with zero heap allocation
//! per kernel dispatch and strictly separates C11 emit/compile/`dlopen` timing
//! (`CompileTiming`) from steady-state execution timing.

use std::time::Instant;

use seismic_codegen::cpu::{CompiledCpuKernel, CpuSimdEmitter, CpuThreadPool};
pub use seismic_codegen::cpu::CpuDeviceInfo;
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_schedule::ScheduledKernel;

use crate::{CompileTiming, ExecError};

/// Direct native CPU execution runner owning a persistent zero-allocation
/// [`CpuThreadPool`].
pub struct CpuDirectRunner {
    info: CpuDeviceInfo,
    pool: CpuThreadPool,
}

impl CpuDirectRunner {
    /// Create a runner sized to the host's physical cores (or `SEISMIC_CPU_THREADS`
    /// when set), pinning workers 1:1 to distinct physical cores on Linux.
    pub fn new() -> Self {
        let info = CpuDeviceInfo::probe();
        let pool = CpuThreadPool::with_default_threads();
        Self { info, pool }
    }

    /// Create a runner with an explicit worker count (`>= 1`).
    pub fn with_threads(num_workers: usize) -> Self {
        let info = CpuDeviceInfo::probe();
        let pool = CpuThreadPool::new(num_workers.max(1));
        Self { info, pool }
    }

    pub fn device_info(&self) -> &CpuDeviceInfo {
        &self.info
    }

    pub fn num_workers(&self) -> usize {
        self.pool.num_workers()
    }

    pub fn pool(&self) -> &CpuThreadPool {
        &self.pool
    }

    /// Lower a [`ScheduledKernel`] through the single-owner 4-layer
    /// `lower_scheduled_kernel` -> [`CpuSimdEmitter`] -> native C11 + SIMD
    /// `dlopen` pipeline.
    pub fn compile_scheduled_kernel(
        &self,
        kernel_name: &str,
        kernel: &ScheduledKernel,
        ctx: &LoweringContext,
    ) -> Result<(CompiledCpuKernel, CompileTiming), ExecError> {
        let isa = self.info.isa.ok_or_else(|| {
            ExecError::Compile(format!(
                "host CPU '{}' lacks a supported SIMD ISA for CpuSimdEmitter \
                 (avx512vnni={}, avx512f={}, avx2={}, neon={}, dotprod={}, i8mm={})",
                self.info.arch,
                self.info.has_avx512vnni,
                self.info.has_avx512f,
                self.info.has_avx2,
                self.info.has_neon,
                self.info.has_neon_dotprod,
                self.info.has_neon_i8mm,
            ))
        })?;
        let emitter = CpuSimdEmitter::new(isa, kernel_name);
        let t_emit = Instant::now();
        lower_scheduled_kernel(&emitter, kernel, ctx).map_err(ExecError::Compile)?;
        let emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

        let t_compile = Instant::now();
        let compiled = emitter.compile_native().map_err(ExecError::Compile)?;
        let compile_ns = t_compile.elapsed().as_secs_f64() * 1e9;

        Ok((
            compiled,
            CompileTiming {
                ptx_emit_ns: emit_ns,
                ptxas_ns: compile_ns,
                module_load_ns: 0.0,
            },
        ))
    }

    /// Execute a 3D CTA grid across all workers in the persistent pool once.
    ///
    /// # Safety
    /// All buffer pointers in `bufs` and parameter words in `words` must be valid
    /// for the kernel's reads and writes.
    pub unsafe fn launch_grid_parallel(
        &self,
        kernel: &CompiledCpuKernel,
        bufs: &[u64],
        words: &[u64],
        grid: [u32; 3],
        block_x: u32,
    ) {
        if grid.contains(&0) {
            return;
        }
        unsafe {
            kernel.call_grid_parallel(&self.pool, bufs, words, grid, block_x);
        }
    }

    /// Run `warmup` unmeasured iterations followed by `iters` timed iterations
    /// on the persistent thread pool, returning the median wall time in
    /// nanoseconds.
    ///
    /// # Safety
    /// Same pointer/word validity requirements as [`Self::launch_grid_parallel`].
    pub unsafe fn launch_grid_parallel_timed(
        &self,
        kernel: &CompiledCpuKernel,
        bufs: &[u64],
        words: &[u64],
        grid: [u32; 3],
        block_x: u32,
        warmup: u32,
        iters: u32,
    ) -> Result<f64, ExecError> {
        if iters == 0 {
            return Err(ExecError::InvalidConfig(
                "iters must be >= 1 for timed launch".to_string(),
            ));
        }
        if grid.contains(&0) {
            return Ok(0.0);
        }
        for _ in 0..warmup {
            unsafe {
                kernel.call_grid_parallel(&self.pool, bufs, words, grid, block_x);
            }
        }
        let mut samples = Vec::with_capacity(iters as usize);
        for _ in 0..iters {
            let t0 = Instant::now();
            unsafe {
                kernel.call_grid_parallel(&self.pool, bufs, words, grid, block_x);
            }
            samples.push(t0.elapsed().as_secs_f64() * 1e9);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        Ok(samples[samples.len() / 2])
    }

    /// Run `warmup` + `iters` single-threaded grid iterations, returning median
    /// wall time in nanoseconds.
    ///
    /// # Safety
    /// Same pointer/word validity requirements as [`Self::launch_grid_parallel`].
    pub unsafe fn launch_grid_single_thread_timed(
        &self,
        kernel: &CompiledCpuKernel,
        bufs: &[u64],
        words: &[u64],
        grid: [u32; 3],
        block_x: u32,
        warmup: u32,
        iters: u32,
    ) -> Result<f64, ExecError> {
        if iters == 0 {
            return Err(ExecError::InvalidConfig(
                "iters must be >= 1 for timed launch".to_string(),
            ));
        }
        if grid.contains(&0) {
            return Ok(0.0);
        }
        for _ in 0..warmup {
            unsafe {
                kernel.call_grid(bufs, words, grid, block_x);
            }
        }
        let mut samples = Vec::with_capacity(iters as usize);
        for _ in 0..iters {
            let t0 = Instant::now();
            unsafe {
                kernel.call_grid(bufs, words, grid, block_x);
            }
            samples.push(t0.elapsed().as_secs_f64() * 1e9);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        Ok(samples[samples.len() / 2])
    }
}

impl Default for CpuDirectRunner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_size_grid_dispatch_is_noop() {
        let runner = CpuDirectRunner::with_threads(2);
        let Some(isa) = runner.device_info().isa else {
            return;
        };
        let emitter = CpuSimdEmitter::new(isa, "rt9_zero_grid_noop");
        let out_base = seismic_codegen::SimtBuilder::load_buf_base(&emitter, 0);
        let zero = seismic_codegen::SimtBuilder::const_u32(&emitter, 0);
        let magic = seismic_codegen::SimtBuilder::const_u32(&emitter, 0xCAFE_BABE);
        seismic_codegen::SimtBuilder::st_global_u32(&emitter, out_base, zero, magic);
        let compiled = emitter.compile_native().expect("compile zero-grid witness");

        let mut sentinel = [0x1111_2222u32; 4];
        let bufs = [sentinel.as_mut_ptr() as u64];
        for zero_grid in [[0, 1, 1], [4, 0, 1], [4, 2, 0]] {
            // SAFETY: `sentinel` is valid; zero-size grid must not write to it.
            unsafe {
                runner.launch_grid_parallel(&compiled, &bufs, &[], zero_grid, 4);
                let ns_par = runner
                    .launch_grid_parallel_timed(&compiled, &bufs, &[], zero_grid, 4, 1, 1)
                    .expect("parallel timed zero-grid must succeed");
                assert_eq!(ns_par, 0.0);
                let ns_st = runner
                    .launch_grid_single_thread_timed(&compiled, &bufs, &[], zero_grid, 4, 1, 1)
                    .expect("single-thread timed zero-grid must succeed");
                assert_eq!(ns_st, 0.0);
            }
        }
        assert_eq!(sentinel, [0x1111_2222u32; 4]);
    }
}
