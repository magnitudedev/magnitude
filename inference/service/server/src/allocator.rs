//! The service process's heap policy. Assessment, inspection and load previews parse
//! whole GGUF headers and tokenizers on many blocking threads: hundreds of megabytes that live
//! briefly. On glibc, threads get their own arenas (up to eight per core) and retain free pages,
//! so the service caps arenas, keeps large blocks on mappings of their own, and trims free pages.
//! On macOS, libmalloc retains freed pages in magazine/nanomalloc zones until pressured, so the
//! service calls `malloc_zone_pressure_relief(NULL, 0)` after releasing assessment caches and
//! periodically in the background.

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod platform {
    /// Four arenas match the service's capped max active background CPU threads (4), preventing
    /// glibc's default `8 * cores` arena fragmentation while avoiding severe 2-arena futex
    /// contention during concurrent assessment.
    const ARENAS: libc::c_int = 4;
    /// 2 MiB threshold keeps genuinely large GGUF header and graph buffers on direct
    /// `mmap`/`munmap` (returning pages immediately on free so peak RSS stays bounded) while
    /// letting sub-2 MiB allocations reuse the 4 arenas without constant `mmap` TLB shootdowns.
    const MMAP_THRESHOLD_BYTES: libc::c_int = 2 * 1024 * 1024;

    pub fn configure() {
        // SAFETY: mallopt only changes allocator parameters; it is called before the runtime
        // starts any thread.
        unsafe {
            libc::mallopt(libc::M_ARENA_MAX, ARENAS);
            libc::mallopt(libc::M_MMAP_THRESHOLD, MMAP_THRESHOLD_BYTES);
        }
    }

    pub fn release_now() {
        // SAFETY: malloc_trim only returns free pages to the system.
        unsafe {
            libc::malloc_trim(0);
        }
    }
}

#[cfg(target_os = "macos")]
mod platform {
    unsafe extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
    }

    pub fn configure() {}

    pub fn release_now() {
        // SAFETY: passing NULL for zone relieves pressure across all malloc zones, and goal=0
        // asks libmalloc to release as many unused pages as possible back to the OS.
        unsafe {
            let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
}

#[cfg(not(any(all(target_os = "linux", target_env = "gnu"), target_os = "macos")))]
mod platform {
    pub fn configure() {}

    pub fn release_now() {}
}

pub use platform::{configure, release_now};

/// Return freed arena pages to the OS at most once every 3 seconds during active assessment waves.
///
/// Calling `malloc_trim(0)` after every single preparation causes heavy glibc arena lock and
/// `madvise` contention (45–59% kernel sys time), whereas waiting 30s lets gigabytes of freed
/// transient planning buffers pile up inside arenas. Throttling to 3s keeps peak RSS tight with
/// negligible sys overhead.
pub fn release_throttled() {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    const MIN_INTERVAL_MS: u64 = 3_000;
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    static LAST_TRIM_MS: AtomicU64 = AtomicU64::new(0);

    let origin = *ORIGIN.get_or_init(Instant::now);
    let now_ms = u64::try_from(origin.elapsed().as_millis()).unwrap_or(u64::MAX);
    let last = LAST_TRIM_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < MIN_INTERVAL_MS {
        return;
    }
    if LAST_TRIM_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        release_now();
    }
}

#[cfg(any(all(target_os = "linux", target_env = "gnu"), target_os = "macos"))]
pub async fn release_free_memory() {
    use std::time::Duration;
    const RELEASE_INTERVAL: Duration = Duration::from_secs(30);

    let mut interval = tokio::time::interval(RELEASE_INTERVAL);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        interval.tick().await;
        magnitude_service_utils::blocking::run(release_now).await;
    }
}

#[cfg(not(any(all(target_os = "linux", target_env = "gnu"), target_os = "macos")))]
pub async fn release_free_memory() {}
