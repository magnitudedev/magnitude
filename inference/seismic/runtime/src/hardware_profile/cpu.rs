//! Measurements on the opened CPU worker pool.
use super::*;
use crate::memory::{Backed, Store, Wiring};
use seismic_memory::{HostBlock, PageSize};
use std::hint::black_box;
use std::sync::atomic::{AtomicU32, Ordering};

/// One shared prefix must exceed all participating L1s and fit all L2s.
/// Missing any class's report leaves that level unqualified.
#[cfg(any(target_os = "macos", target_os = "linux", test))]
fn common_caches(
    levels: impl Iterator<Item = (Option<u64>, Option<u64>)>,
) -> (Option<u64>, Option<u64>) {
    levels
        .reduce(|(l1, l2), (a, b)| {
            (
                l1.zip(a).map(|(x, y)| x.max(y)),
                l2.zip(b).map(|(x, y)| x.min(y)),
            )
        })
        .unwrap_or_default()
}

/// Query private CPU cache capacities. The topology owns last-level cache
/// aggregation across all instances and its provenance.
/// - macOS: `sysctlbyname` (`hw.perflevel<N>.l1dcachesize` / `hw.l1dcachesize`,
///   `hw.perflevel<N>.l2cachesize` / `hw.l2cachesize`).
/// - Linux: `/sys/devices/system/cpu/cpu*/cache/index*/{level,type,size}`.
///
/// Strictly separates L2 from L3/LLC so LLC is never mislabeled as L2.
pub(super) fn query_cpu_cache_sizes() -> (Option<u64>, Option<u64>) {
    #[cfg(target_os = "macos")]
    {
        fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
            let mut val: u64 = 0;
            let mut len = std::mem::size_of::<u64>();
            // SAFETY: `val` and `len` are valid stack locals for `sysctlbyname`.
            let rc = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    (&mut val as *mut u64).cast::<libc::c_void>(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && val > 0 {
                Some(val)
            } else {
                None
            }
        }
        match sysctl_u64(c"hw.nperflevels") {
            Some(count) => common_caches((0..count).map(|level| {
                let read = |field| {
                    let name =
                        std::ffi::CString::new(format!("hw.perflevel{level}.{field}")).ok()?;
                    sysctl_u64(&name)
                };
                (read("l1dcachesize"), read("l2cachesize"))
            })),
            None => (
                sysctl_u64(c"hw.l1dcachesize"),
                sysctl_u64(c"hw.l2cachesize"),
            ),
        }
    }
    #[cfg(target_os = "linux")]
    {
        fn parse_sysfs_size(raw: &str) -> Option<u64> {
            let s = raw.trim();
            if let Some(num) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
                num.parse::<u64>().ok().and_then(|v| v.checked_mul(1024))
            } else if let Some(num) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
                num.parse::<u64>()
                    .ok()
                    .and_then(|v| v.checked_mul(1024 * 1024))
            } else if let Some(num) = s.strip_suffix('G').or_else(|| s.strip_suffix('g')) {
                num.parse::<u64>()
                    .ok()
                    .and_then(|v| v.checked_mul(1024 * 1024 * 1024))
            } else {
                s.parse::<u64>().ok()
            }
        }
        fn capacities(cpu: usize) -> Option<(u64, u64)> {
            let mut l1 = None;
            let mut l2 = None;
            let base = format!("/sys/devices/system/cpu/cpu{cpu}/cache");
            for entry in std::fs::read_dir(base).ok()? {
                let path = entry.ok()?.path();
                if !path.file_name()?.to_str()?.starts_with("index") {
                    continue;
                }
                let read = |name| std::fs::read_to_string(path.join(name)).ok();
                let slot = match (read("level")?.trim(), read("type")?.trim()) {
                    ("1", "Data" | "Unified") => &mut l1,
                    ("2", "Data" | "Unified") => &mut l2,
                    _ => continue,
                };
                let size = parse_sysfs_size(&read("size")?)?;
                if size == 0 || slot.replace(size).is_some() {
                    return None;
                }
            }
            Some((l1?, l2?))
        }
        // Require a common resident regime over the allowed CPUs. CPU 0
        // may lie outside the process cpuset or belong to another class.
        let Ok(cpus) = seismic_threads::affinity::allowed_cpus() else {
            return (None, None);
        };
        common_caches(cpus.into_iter().map(|core| match capacities(core) {
            Some((l1, l2)) => (Some(l1), Some(l2)),
            None => (None, None),
        }))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        (None, None)
    }
}

/// One item per physical participant gives every worker its own ordinal.
/// `reps` repeats the step inside one pool lock and one timestamp bracket so
/// coarse monotonic clocks never tie at `0.0`.
struct CpuWork<F> {
    reps: usize,
    workers: usize,
    work: F,
}

impl<F: Fn(usize) + Sync> seismic_cpu::NativeSteps for CpuWork<F> {
    fn count(&self) -> usize {
        self.reps
    }

    fn step(&self, _index: usize) -> seismic_cpu::NativeStep {
        seismic_cpu::NativeStep {
            items: self.workers as u64,
            shared_bytes: 0,
            workers: self.workers,
        }
    }

    fn run(&self, _index: usize, item: u64, _shared: &mut [u8]) {
        (self.work)(item as usize);
    }
}

pub(super) fn cpu_seconds(
    executor: &seismic_cpu::Executor,
    steps: &dyn seismic_cpu::NativeSteps,
) -> Result<f64, ExecutionError> {
    let (result, (start, end)) = executor.run_native(steps, crate::native::trace::host_seconds);
    result?;
    Ok(end - start)
}

pub(super) fn time_cpu_workers(
    executor: &seismic_cpu::Executor,
    work: impl Fn(usize) + Sync,
) -> Result<f64, ExecutionError> {
    cpu_seconds(
        executor,
        &CpuWork {
            reps: 1,
            workers: executor.workers(),
            work,
        },
    )
}

/// Time `reps` separate `executor.run_native(&CpuWork { reps: 1, .. })`
/// submissions inside one outer monotonic-clock bracket so every submission
/// pays full pool lock, worker wake, and join overhead rather than amortizing
/// them across `NativeSteps::count()`.
fn cpu_launch_seconds(
    executor: &seismic_cpu::Executor,
    workers: usize,
    reps: u32,
) -> Result<f64, ExecutionError> {
    let single = CpuWork {
        reps: 1,
        workers,
        work: |item| {
            black_box(item);
        },
    };
    let start = crate::native::trace::host_seconds();
    for _ in 0..reps {
        let (result, _) = executor.run_native(&single, || 0.0);
        result?;
    }
    let end = crate::native::trace::host_seconds();
    Ok(end - start)
}

/// Adaptive batching for `Launch` and `SparseChase`: doubles `reps` inside one
/// timed bracket until elapsed crosses `50 us` (or `reps == 65536`) so coarse
/// monotonic clocks (e.g. 24 MHz `cntvct_el0`) never fail with `0.0`.
fn resolve_cpu_batch(
    mut measure: impl FnMut(u32) -> Result<f64, ExecutionError>,
) -> Result<u32, ExecutionError> {
    const TARGET_SECONDS: f64 = 50e-6;
    const MAX_REPS: u32 = 65_536;
    let mut reps = 1u32;
    loop {
        let elapsed = measure(reps)?;
        if !elapsed.is_finite() || elapsed < 0.0 {
            return Err(ExecutionError::SubmissionFailed(format!(
                "invalid CPU batch duration {elapsed}"
            )));
        }
        if elapsed >= TARGET_SECONDS || (elapsed > 0.0 && reps == MAX_REPS) {
            return Ok(reps);
        }
        reps = reps
            .checked_mul(2)
            .filter(|&n| n <= MAX_REPS)
            .ok_or_else(|| {
                ExecutionError::SubmissionFailed("CPU batch below clock resolution".into())
            })?;
    }
}

/// The launch service pays for submission and the pool join. Measure the
/// critical worker body separately. One item per active worker is assigned
/// by ordinal. The timestamp and result publication never share a lock.
pub(super) fn body_seconds(
    executor: &seismic_cpu::Executor,
    work: impl Fn(usize) + Sync,
) -> Result<f64, ExecutionError> {
    checked_body_seconds(executor, |item| item, |item| work(*item), |_| true)
}

/// Keep preparation and verification outside the timed worker interval.
///
/// **Idempotency requirement:** `work(&mut state)` may run `passes > 1` times
/// on the same `state` when the clock ties at `0 ns`; callers MUST overwrite
/// output state rather than accumulate across invocations.
pub(super) fn checked_body_seconds<T>(
    executor: &seismic_cpu::Executor,
    prepare: impl Fn(usize) -> T + Sync,
    work: impl Fn(&mut T) + Sync,
    verify: impl Fn(&T) -> bool + Sync,
) -> Result<f64, ExecutionError> {
    use std::sync::atomic::{AtomicBool, AtomicU64};
    let failed = AtomicBool::new(false);
    let cohort = std::sync::Barrier::new(executor.workers());
    let longest = AtomicU64::new(0);
    let mut passes = 1u32;
    loop {
        time_cpu_workers(executor, |item| {
            let mut state = prepare(item);
            cohort.wait();
            let start = std::time::Instant::now();
            for _ in 0..passes {
                work(&mut state);
            }
            let nanos = start.elapsed().as_nanos() as u64;
            longest.fetch_max(nanos, Ordering::Relaxed);
            cohort.wait();
            if !verify(&state) {
                failed.store(true, Ordering::Relaxed);
            }
        })?;
        if failed.load(Ordering::Relaxed) {
            return Err(ExecutionError::SubmissionFailed(
                "CPU service output mismatch".into(),
            ));
        }
        let nanos = longest.load(Ordering::Relaxed);
        if nanos > 0 {
            return Ok(nanos as f64 / f64::from(passes) / 1e9);
        }
        passes = passes.checked_mul(2).ok_or_else(|| {
            ExecutionError::SubmissionFailed("CPU body below clock resolution".into())
        })?;
    }
}

const MIN_WARMUP_CALLS: usize = 16;
const MAX_WARMUP_CALLS: usize = 4096;
const MIN_WARMUP_DURATION: std::time::Duration = std::time::Duration::from_millis(20);

/// Spin up worker threads, wake cores, and ramp turbo before collecting five
/// measured windows: runs at least 16 priming calls and continues until 20 ms
/// have elapsed (capped at 4096 priming calls so fast multi-core CPUs do not
/// exit warmup after <1 ms).
pub(super) fn observations(
    mut run: impl FnMut() -> Result<f64, ExecutionError>,
) -> Result<[f64; 5], ExecutionError> {
    let warmup_start = std::time::Instant::now();
    let mut warmups = 0usize;
    while warmups < MIN_WARMUP_CALLS
        || (warmup_start.elapsed() < MIN_WARMUP_DURATION && warmups < MAX_WARMUP_CALLS)
    {
        run()?;
        warmups += 1;
    }

    let mut samples = [0.; 5];
    for seconds in &mut samples {
        *seconds = run()?;
        if !seconds.is_finite() || *seconds <= 0. {
            return Err(ExecutionError::SubmissionFailed(
                "unresolved CPU service duration".into(),
            ));
        }
    }
    Ok(samples)
}

#[cfg(test)]
fn elapsed_ns(run: impl FnMut() -> Result<f64, ExecutionError>) -> Result<f64, ExecutionError> {
    Ok(median_f64(&mut observations(run)?) * 1e9)
}

const PRODUCTS: u64 = 1 << 17;

/// Keep the full envelope of the fastest observed chain configuration.
/// A trial's extent and worker cohort are part of its measurement identity.
pub(super) fn vector_response(trials: &[VectorTrial]) -> Result<SampledRate, String> {
    let Some(VectorTrial::Cpu { workers, .. }) = trials.first() else {
        return Err("missing CPU vector observations".into());
    };
    if *workers == 0 || trials.len() != seismic_cpu::PEAK_CHAINS.len() {
        return Err("incomplete CPU vector census".into());
    }
    let mut best: Option<SampledRate> = None;
    for (trial, &expected) in trials.iter().zip(seismic_cpu::PEAK_CHAINS) {
        let VectorTrial::Cpu {
            workers: count,
            chains,
            products,
            seconds,
        } = trial
        else {
            return Err("inconsistent CPU vector protocol".into());
        };
        if count != workers || u64::from(*chains) != expected || *products != PRODUCTS {
            return Err("CPU vector geometry mismatch".into());
        }
        let rate = protocol::body(2. * *products as f64 * f64::from(*workers), *seconds)?;
        if best.is_none_or(|previous| rate.nominal() > previous.nominal()) {
            best = Some(rate);
        }
    }
    best.ok_or_else(|| "empty CPU vector census".into())
}

/// Stay strictly beyond every L1 and within each L2. Reuse the same
/// read-only addresses across workers so a shared L2 also fits the set.
fn resident_bytes(l1: u64, l2: u64) -> Option<u64> {
    let bytes = l1.checked_add(l2.checked_sub(l1)? / 2)? & !15;
    (l1 > 0 && l1 < bytes && bytes < l2).then_some(bytes)
}

/// Each point is an exact halving down to one segment per worker. Size
/// against OS supply as well as the ledger, which may be an unbounded tally.
/// The host block commits its pages before timing and releases them together.
fn workspace(
    store: &dyn Store,
    available: u64,
    minimum: u64,
    mut bytes: u64,
) -> Result<(Backed<HostBlock>, u64), ExecutionError> {
    let page =
        seismic_memory::host_page().map_err(|e| ExecutionError::AllocationFailed(e.to_string()))?;
    let entry = store.own();
    loop {
        let rounded = bytes.next_multiple_of(page);
        let room = available.min(store.room());
        let allocation = if rounded <= room {
            Backed::take(&entry, rounded, Wiring::Pageable, |_| {
                HostBlock::allocate(rounded, PageSize::Host)
                    .map_err(|e| ExecutionError::AllocationFailed(e.to_string()))
            })
        } else {
            Err(ExecutionError::AllocationCapacity {
                required: rounded.into(),
                available: room,
            })
        };
        match allocation {
            Ok(block) => return Ok((block, bytes)),
            Err(error) if bytes < 4 * minimum || rounded == page => return Err(error),
            Err(_) => bytes /= 2,
        }
    }
}

fn stream_words(block: &mut Backed<HostBlock>, bytes: u64) -> &mut [u32] {
    assert!(bytes <= block.bytes() as u64);
    // SAFETY: the uniquely borrowed host pages are aligned, initialized
    // storage. The slice borrows the block and cannot outlive its charge.
    unsafe {
        std::slice::from_raw_parts_mut(block.base().as_ptr().cast::<u32>(), (bytes / 4) as usize)
    }
}

/// Parallel NUMA first-touch across the worker pool: each worker faults and
/// initializes its own disjoint `[start..start + width]` slice before any
/// serial pass touches the allocation, placing pages on local NUMA nodes.
fn parallel_first_touch_stream_words(
    executor: &seismic_cpu::Executor,
    buf: &mut [u32],
    seed: u32,
) -> Result<(), ExecutionError> {
    let workers = executor.workers();
    let width = buf.len() / workers;
    let base_addr = buf.as_mut_ptr() as usize;
    time_cpu_workers(executor, |worker| {
        let start = worker * width;
        // SAFETY: `workers` distinct ordinals `0..workers` write strictly
        // disjoint `[start .. start + width]` sub-slices inside `buf`, and
        // `time_cpu_workers` joins all workers before returning.
        let slice = unsafe {
            std::slice::from_raw_parts_mut((base_addr as *mut u32).add(start), width)
        };
        for (i, slot) in slice.iter_mut().enumerate() {
            *slot = stream_word(seed, (start + i) as u32);
        }
    })?;
    // Initialize any trailing elements if `buf.len()` was not divisible by `workers`.
    let tail_start = width * workers;
    for (i, slot) in buf[tail_start..].iter_mut().enumerate() {
        *slot = stream_word(seed, (tail_start + i) as u32);
    }
    Ok(())
}

#[cfg(test)]
fn sparse_cycle(buf: &mut [u32], stride: usize) -> usize {
    let nodes = buf.len() / stride;
    for i in 0..nodes {
        buf[i * stride] = (i * stride) as u32;
    }
    cycle_swaps(nodes, 0x5EED_CAFE_BABE_1234, |i, j| {
        buf.swap(i * stride, j * stride);
    });
    nodes
}

/// Production CPU working-set read kernel (`u32` wrapping sum), exported so
/// independent hold-out harnesses measure the exact same compiled SIMD loop as
/// `probe_cpu`.
pub fn sum_stream_words(words: &[u32]) -> u32 {
    words.iter().copied().fold(0, u32::wrapping_add)
}

fn sum(words: &[u32]) -> u32 {
    sum_stream_words(words)
}

/// Equal, disjoint 16-byte segments per item at every geometric sample.
/// For opaque caches the allocation is a probe budget, never a capacity
/// estimate. A reported LLC gets at least two footprints where possible.
fn read_domain(workers: u32, cache: CacheSize) -> (u64, u64) {
    const OPAQUE_BUDGET: u64 = 256 * 1024 * 1024;
    let minimum = 16 * u64::from(workers);
    let segments = if cache.is_last_level && cache.bytes != 0 {
        cache
            .bytes
            .saturating_mul(2)
            .div_ceil(minimum)
            .max(2)
            .checked_next_power_of_two()
            .filter(|&n| n <= (1u64 << 32) / minimum)
    } else {
        None
    };
    let levels = segments.unwrap_or_else(|| 1u64 << (OPAQUE_BUDGET / minimum).max(2).ilog2());
    (minimum, minimum * levels)
}

/// Borrowed grids issue directly on the caller. Time batches of the
/// same empty compiled CTA rather than billing a pool submission and
/// join to every launch. Keep all five elapsed samples and batch size.
fn caller_launch(spec: &DeviceSpec) -> Result<(f64, [f64; 5]), ExecutionError> {
    use seismic_codegen::cpu::CpuSimdEmitter;
    let emitter = CpuSimdEmitter::from_device_spec(spec, "cpu_caller_launch")
        .map_err(ExecutionError::SubmissionFailed)?;
    emit_launch_overhead(&emitter).map_err(ExecutionError::SubmissionFailed)?;
    let image = emitter
        .compile_native_cached()
        .map_err(ExecutionError::SubmissionFailed)?;
    const BASE_GRIDS: u32 = 4096;
    let run_grids = |mult: u32| -> Result<f64, ExecutionError> {
        let total = BASE_GRIDS.saturating_mul(mult);
        let start = std::time::Instant::now();
        for _ in 0..total {
            seismic_cpu::on_caller_thread(|| {
                // SAFETY: the compiled no-op takes no parameters or buffers,
                // and this range is exactly its single, one-thread CTA.
                unsafe {
                    crate::native::cpu::run_compiled_cpu_cta_item(
                        &image,
                        &[],
                        &[],
                        [1; 3],
                        1,
                        0..1,
                    );
                }
            });
        }
        Ok(start.elapsed().as_secs_f64())
    };
    let mult = resolve_cpu_batch(run_grids)?;
    let total = u64::from(BASE_GRIDS) * u64::from(mult);
    let seconds = observations(|| run_grids(mult))?;
    Ok((total as f64, seconds))
}

/// Active SIMD FMA warmup across the exact worker cohort that will be timed
/// (`caller_only` warms the caller thread; pool mode warms all `executor.workers()`
/// threads together). Brings idle cores out of deep C-states and stabilizes
/// P-state / AVX turbo frequency licenses before timed windows start.
fn warmup_cpu_workers(
    executor: &seismic_cpu::Executor,
    spec: &DeviceSpec,
    caller_only: bool,
    duration: std::time::Duration,
) -> Result<(), ExecutionError> {
    use seismic_codegen::cpu::CpuSimdEmitter;
    let lanes = spec
        .cpu_simd_lanes()
        .ok_or_else(|| ExecutionError::SubmissionFailed("CPU warmup requires CpuIsa".into()))?;
    let chains = seismic_cpu::PEAK_CHAINS[0];
    let chains_u32 = chains as u32;
    let denom = u64::from(lanes) * chains;
    if !PRODUCTS.is_multiple_of(denom) {
        return Err(ExecutionError::SubmissionFailed(format!(
            "PRODUCTS={PRODUCTS} not divisible by lanes={lanes} * chains={chains}"
        )));
    }
    let iters = PRODUCTS / denom;
    let emitter = CpuSimdEmitter::from_device_spec(spec, format!("cpu_vec_fma_{chains_u32}"))
        .map_err(ExecutionError::SubmissionFailed)?;
    emit_vec_fma(&emitter, lanes, lanes, chains_u32).map_err(ExecutionError::SubmissionFailed)?;
    let compiled = emitter
        .compile_native_cached()
        .map_err(ExecutionError::SubmissionFailed)?;
    let words = [
        iters,
        u64::from(PROBE_FMA_SEED_A.to_bits()),
        u64::from(PROBE_FMA_SEED_C.to_bits()),
        u64::from(PROBE_FMA_SEED_X0.to_bits()),
    ];
    let start = std::time::Instant::now();
    if caller_only {
        let mut output = vec![0u32; lanes as usize];
        while start.elapsed() < duration {
            let bufs = [output.as_mut_ptr() as u64];
            seismic_cpu::on_caller_thread(|| {
                // SAFETY: `output` has `lanes` u32 elements, matching `emit_vec_fma`
                // with `ctaid_x = 0` and `tid_x in 0..lanes`.
                unsafe { compiled.call(&bufs, &words, [0; 3], lanes) };
            });
            black_box(&output);
        }
    } else {
        while start.elapsed() < duration {
            time_cpu_workers(executor, |_| {
                let mut output = vec![0u32; lanes as usize];
                let bufs = [output.as_mut_ptr() as u64];
                for _ in 0..4 {
                    // SAFETY: `output` has `lanes` u32 elements, matching `emit_vec_fma`
                    // with `ctaid_x = 0` and `tid_x in 0..lanes`.
                    unsafe { compiled.call(&bufs, &words, [0; 3], lanes) };
                }
                black_box(&output);
            })?;
        }
    }
    Ok(())
}

/// Non-converging sign-oscillating CPU FP32 FMA probe compiled via
/// `CpuSimdEmitter` (`emit_vec_fma`), verified bit-exact per lane against
/// `fma_reference` outside the timed worker body.
fn measure_cpu_vector_fma(
    executor: &seismic_cpu::Executor,
    spec: &DeviceSpec,
    worker_count: u32,
) -> Result<Vec<VectorTrial>, ExecutionError> {
    use seismic_codegen::cpu::CpuSimdEmitter;
    // Stabilize SIMD / AVX turbo P-state frequency across the full worker
    // cohort immediately before timing FMA (after memory-bound stream sweeps).
    warmup_cpu_workers(executor, spec, false, std::time::Duration::from_millis(100))?;
    let lanes = spec
        .cpu_simd_lanes()
        .ok_or_else(|| ExecutionError::SubmissionFailed("CPU FMA probe requires CpuIsa".into()))?;
    let mut vector_samples = Vec::with_capacity(seismic_cpu::PEAK_CHAINS.len());
    for &chains in seismic_cpu::PEAK_CHAINS {
        let chains_u32 = chains as u32;
        let denom = u64::from(lanes) * chains;
        if !PRODUCTS.is_multiple_of(denom) {
            return Err(ExecutionError::SubmissionFailed(format!(
                "PRODUCTS={PRODUCTS} not divisible by lanes={lanes} * chains={chains}"
            )));
        }
        let iters = PRODUCTS / denom;
        let emitter = CpuSimdEmitter::from_device_spec(spec, format!("cpu_vec_fma_{chains_u32}"))
            .map_err(ExecutionError::SubmissionFailed)?;
        emit_vec_fma(&emitter, lanes, lanes, chains_u32)
            .map_err(ExecutionError::SubmissionFailed)?;
        let compiled = emitter
            .compile_native_cached()
            .map_err(ExecutionError::SubmissionFailed)?;
        let expected: Vec<u32> = (0..lanes)
            .map(|lane| fma_reference(lane, iters, chains_u32))
            .collect();
        let poisoned: Vec<u32> = expected.iter().map(|&w| !w).collect();
        let words = [
            iters,
            u64::from(PROBE_FMA_SEED_A.to_bits()),
            u64::from(PROBE_FMA_SEED_C.to_bits()),
            u64::from(PROBE_FMA_SEED_X0.to_bits()),
        ];
        let seconds = observations(|| {
            checked_body_seconds(
                executor,
                |_| poisoned.clone(),
                |output| {
                    let bufs = [output.as_mut_ptr() as u64];
                    // SAFETY: `output` has `lanes` u32 elements, matching `emit_vec_fma`
                    // with `ctaid_x = 0` and `tid_x in 0..lanes`. Idempotent overwrite.
                    unsafe { compiled.call(&bufs, &words, [0; 3], lanes) };
                },
                |output| output == &expected,
            )
        })?;
        vector_samples.push(VectorTrial::Cpu {
            workers: worker_count,
            chains: chains_u32,
            products: PRODUCTS,
            seconds,
        });
    }
    Ok(vector_samples)
}

pub(super) fn probe_cpu(
    executor: &seismic_cpu::Executor,
    spec: &DeviceSpec,
    caller_only: bool,
    cache: CacheSize,
    store: &dyn Store,
) -> Result<HardwareProfile, ExecutionError> {
    let workers = executor.workers();
    let (l1, l2) = query_cpu_cache_sizes();
    let l1d_bytes = l1.unwrap_or(0);
    let resident = l1.zip(l2).and_then(|(a, b)| resident_bytes(a, b));
    use seismic_operand::PhysicalService;
    let mut traversal_trials = Vec::new();
    // Wake the exact worker cohort out of idle C-states and stabilize P-state
    // clocks before timing the first cohort (`launch`).
    warmup_cpu_workers(
        executor,
        spec,
        caller_only,
        std::time::Duration::from_millis(100),
    )?;
    let (work, launch) = if caller_only {
        caller_launch(spec)?
    } else {
        let reps = resolve_cpu_batch(|reps| cpu_launch_seconds(executor, workers, reps))?;
        let seconds = observations(|| cpu_launch_seconds(executor, workers, reps))?;
        (f64::from(reps), seconds)
    };
    let launch_overhead_us = median_f64(&mut launch.clone()) * 1e6 / work;
    traversal_trials.push(TraversalTrial::WorkerPool {
        service: PhysicalService::Launch,
        work,
        seconds: launch,
    });

    let worker_count =
        u32::try_from(workers).map_err(|e| ExecutionError::SubmissionFailed(e.to_string()))?;
    let (minimum, desired) = read_domain(worker_count, cache);
    let sample = seismic_discovery::host_sample();
    let available = sample
        .supply
        .total()
        .saturating_sub(sample.supply.cold_reclaimable)
        .saturating_sub(sample.reclaim_band);
    let (mut block, stream_bytes) = workspace(store, available, minimum, desired)?;
    let buf = stream_words(&mut block, stream_bytes);
    // Parallel NUMA first-touch across workers so each worker's pages reside on
    // its local NUMA node before any serial pass accesses the buffer.
    parallel_first_touch_stream_words(executor, buf, STREAM_SEED)?;
    // Re-warm worker cohort clocks after OS page-faulting before L2 / stream sweeps.
    warmup_cpu_workers(executor, spec, false, std::time::Duration::from_millis(50))?;

    let l2_bw_gb_s = if let Some(bytes) = resident.filter(|&n| n <= stream_bytes) {
        let data = &buf[..(bytes / 4) as usize];
        const PASSES: usize = 8;
        let expected_l2 = stream_prefix_checksum(bytes / 4).wrapping_mul(PASSES as u32);
        let seconds = observations(|| {
            checked_body_seconds(
                executor,
                |_| !expected_l2,
                |checksum| {
                    let mut acc = 0u32;
                    for _ in 0..PASSES {
                        acc = acc.wrapping_add(sum(black_box(data)));
                    }
                    *checksum = acc;
                },
                |&checksum| checksum == expected_l2,
            )
        })?;
        let work = bytes as f64 * workers as f64 * PASSES as f64;
        traversal_trials.push(TraversalTrial::WorkerPool {
            service: PhysicalService::L2Read,
            work,
            seconds,
        });
        Some(
            protocol::body(work, seconds)
                .map_err(ExecutionError::SubmissionFailed)?
                .nominal(),
        )
    } else {
        None
    };

    let sinks: Vec<_> = (0..workers).map(|_| AtomicU32::new(0)).collect();
    let mut working_set_reads = Vec::new();
    let stream = stream::measure_observed(
        stream_bytes,
        cache,
        minimum,
        minimum,
        |bytes| {
            let width = (bytes / 4) as usize / workers;
            // Verify each worker independently. An unchanged sink from a
            // previous visit to the same footprint must fail this sample.
            let expected = |worker: usize| {
                let start = width * worker;
                stream_prefix_checksum((start + width) as u64)
                    .wrapping_sub(stream_prefix_checksum(start as u64))
            };
            for (worker, sink) in sinks.iter().enumerate() {
                sink.store(!expected(worker), Ordering::Relaxed);
            }
            let seconds = body_seconds(executor, |worker| {
                let start = width * worker;
                sinks[worker].store(
                    sum(black_box(&buf[start..start + width])),
                    Ordering::Relaxed,
                );
            })?;
            for (worker, sink) in sinks.iter().enumerate() {
                let checksum = sink.load(Ordering::Relaxed);
                let expected = expected(worker);
                if checksum != expected {
                    return Err(ExecutionError::SubmissionFailed(format!(
                        "{bytes}-byte CPU read worker {worker} checksum {checksum:#x}, expected {expected:#x}"
                    )));
                }
            }
            Ok(seconds)
        },
        Some(&mut |bytes, rates| {
            working_set_reads.push(
                seismic_operand::ReadObservation::cpu(bytes, worker_count, rates)
                    .map_err(ExecutionError::SubmissionFailed)?,
            );
            Ok(())
        }),
    )?;
    // `measure_observed` invokes `observe` immediately after each knot sample
    // (preserving cohort locality); sort strictly descending for `OperationalReads`.
    working_set_reads.sort_by(|a, b| b.key().bytes().cmp(&a.key().bytes()));

    // Non-converging sign-oscillating FP32 FMA probe with bit-exact lane hash oracle.
    let vector_samples = measure_cpu_vector_fma(executor, spec, worker_count)?;
    let vec_fp32_tflops = vector_response(&vector_samples)
        .map_err(ExecutionError::SubmissionFailed)?
        .nominal()
        / 1e3;

    Ok(HardwareProfile {
        stream,
        working_set_reads,
        traversal_trials,
        launch_trials: Vec::new(),
        vector_samples,
        l2_bw_gb_s,
        vec_fp32_tflops,
        matrix: MatrixMeasurements::default(),
        launch_overhead_us,
        l1d_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_resident_probe_covers_all_core_classes() {
        let p = (Some(128), Some(16384));
        let e = (Some(64), Some(4096));
        let unknown = (Some(96), None);
        assert_eq!(common_caches([p, e].into_iter()), (p.0, e.1));
        assert_eq!(common_caches([e, unknown, p].into_iter()), (p.0, None));
        assert_eq!(common_caches(std::iter::empty()), (None, None));
    }

    #[test]
    fn cpu_probe_charges_whole_pages_and_falls_back_to_two_points() {
        use crate::memory::Tally;
        let page = seismic_memory::host_page().unwrap();
        let store = Tally::limited(seismic_topology::StoreIdentity::HostRam, page);
        let (block, bytes) = workspace(&store, u64::MAX, page / 2, page * 4).unwrap();
        assert_eq!((store.held(), bytes), (page, page));
        drop(block);
        assert_eq!(store.held(), 0);
        assert!(workspace(&store, page - 1, 16, page).is_err());
        assert!(workspace(&store, u64::MAX, page, page * 2).is_err());
        assert_eq!(store.held(), 0);
    }

    #[test]
    fn cpu_chase_reuses_the_stream_pages_for_the_same_cycle() {
        let mut words = [0u32; 257];
        let nodes = sparse_cycle(&mut words, 4);
        let expected = build_single_cycle_permutation(nodes, 0x5EED_CAFE_BABE_1234);
        for (i, next) in expected.into_iter().enumerate() {
            assert_eq!(words[i * 4] as usize, next * 4);
        }
    }

    #[test]
    fn cpu_read_curve_uses_whole_worker_packets_at_every_size() {
        for cache in [
            CacheSize::UNREPORTED,
            CacheSize {
                bytes: 48 << 20,
                is_last_level: false,
            },
            CacheSize {
                bytes: 96 << 20,
                is_last_level: true,
            },
        ] {
            for workers in [1, 7, 12, 32] {
                let (minimum, bytes) = read_domain(workers, cache);
                assert_eq!(minimum, 16 * u64::from(workers));
                assert!(bytes >= 2 * minimum);
                assert!(bytes.is_multiple_of(minimum));
                assert!((bytes / minimum).is_power_of_two());
                if cache.is_last_level {
                    assert!(bytes >= 2 * cache.bytes);
                } else {
                    assert!(bytes <= 256 << 20 && bytes > 128 << 20);
                }
            }
        }
    }

    #[test]
    fn cpu_resident_probe_needs_distinct_cache_levels() {
        assert_eq!(resident_bytes(0, 512), None);
        assert_eq!(resident_bytes(512, 256), None);
        assert_eq!(resident_bytes(256, 256), None);
        assert_eq!(resident_bytes(256, 264), None);
        assert_eq!(resident_bytes(128, 512), Some(320));
    }

    #[test]
    fn cpu_timing_uses_spinup_warmup_and_adaptive_batching() {
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(elapsed_ns(|| Ok(bad)).is_err());
        }
        // Fast synthetic calls run past 64 calls up to MAX_WARMUP_CALLS (or
        // MIN_WARMUP_DURATION) before collecting 5 timed samples.
        let mut calls = 0usize;
        let mut timed_idx = 0usize;
        let timed = [1., 3., 4., 2., 6.];
        let mut warm_calls = 0usize;
        let ns = elapsed_ns(|| {
            calls += 1;
            if calls <= MAX_WARMUP_CALLS {
                warm_calls += 1;
                Ok(5.)
            } else {
                let v = timed[timed_idx];
                timed_idx += 1;
                Ok(v)
            }
        })
        .unwrap();
        assert_eq!(warm_calls, MAX_WARMUP_CALLS);
        assert_eq!(calls, MAX_WARMUP_CALLS + 5);
        assert_eq!(ns, 3e9);

        // A ~2 ms closure honors MIN_WARMUP_DURATION (>= 20 ms) without
        // hitting MAX_WARMUP_CALLS.
        let mut slow_calls = 0usize;
        let start = std::time::Instant::now();
        let _ = observations(|| {
            slow_calls += 1;
            std::thread::sleep(std::time::Duration::from_millis(2));
            Ok(2e-3)
        })
        .unwrap();
        assert!(start.elapsed() >= MIN_WARMUP_DURATION);
        assert!(slow_calls >= MIN_WARMUP_CALLS + 5 && slow_calls < MAX_WARMUP_CALLS);

        // Adaptive batching doubles through exact 0.0 ties until crossing 50 us.
        let reps = resolve_cpu_batch(|n| Ok(if n < 8 { 0.0 } else { f64::from(n) * 10e-6 })).unwrap();
        assert_eq!(reps, 8);
        assert!(resolve_cpu_batch(|_| Ok(0.0)).is_err());
    }
}
