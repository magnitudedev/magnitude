//! The threads a waiting device's critical path runs on: the read engine's
//! workers, the copy link's issuer and watcher, and the executor's request
//! service, parks' keeper and landing workers. A parked step waits on each
//! of them in turn, so each must wake when its wait ends and run at once:
//!
//! - Linux: a timed wait ends late by the thread's timer slack, 50 µs by
//!   default, longer than a request service's whole rest; the slack is set
//!   to its least, 1 ns, when the kernel supports `PR_SET_TIMERSLACK`
//!   (sandbox kernels such as gVisor and restricted seccomp profiles that
//!   refuse it keep the default slack, logged once).
//! - macOS: a thread of default quality of service may run on an
//!   efficiency core and its timers carry leeway; the thread takes the
//!   user-interactive class, which runs on performance cores with the
//!   least leeway (the CPU backend's pool workers take it for the same
//!   reason).
//! - Windows: the default system clock tick is 15.625 ms (64 Hz), so any
//!   sub-millisecond `Condvar::wait_timeout` or sleep quantizes to ~15.6 ms;
//!   `timeBeginPeriod(1)` requests 1 ms resolution once per process (process-
//!   scoped on Windows 10 2004+ / Windows 11, best-effort).
//!
//! Neither costs the thread any time it does not run.

/// Whether a Linux best-effort kernel tuning call's `error` means the kernel
/// or sandbox does not support or permit the hint (`EINVAL` on sandbox kernels
/// such as gVisor, or `EPERM`/`EACCES`/`ENOSYS`/`EOPNOTSUPP` under seccomp or
/// LSM policies).
#[cfg(target_os = "linux")]
pub(crate) fn kernel_tuning_refused(error: &std::io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(libc::EINVAL | libc::EPERM | libc::EACCES | libc::ENOSYS | libc::EOPNOTSUPP)
    )
}

#[cfg(target_os = "linux")]
fn apply_timer_slack(
    set: impl FnOnce() -> std::io::Result<()>,
    on_refused: impl FnOnce(&std::io::Error),
) {
    if let Err(error) = set() {
        if kernel_tuning_refused(&error) {
            on_refused(&error);
        } else {
            panic!("invariant violated: a thread's timer slack: {error}");
        }
    }
}

/// Make the calling thread one a waiting device's critical path runs on
/// (module documentation). On Linux, `PR_SET_TIMERSLACK` is best-effort:
/// sandbox kernels (such as gVisor, returning `EINVAL`) and seccomp/LSM
/// policies refusing it (`EPERM`, `EACCES`, `ENOSYS`, `EOPNOTSUPP`) keep
/// the default slack and log once (#484). Any other error is an invariant
/// violation.
pub fn waited_on() {
    #[cfg(target_os = "linux")]
    {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        apply_timer_slack(
            || {
                // SAFETY: PR_SET_TIMERSLACK takes the slack in nanoseconds and
                // changes only the calling thread's.
                let status = unsafe {
                    libc::prctl(
                        libc::PR_SET_TIMERSLACK,
                        1 as libc::c_ulong,
                        0 as libc::c_ulong,
                        0 as libc::c_ulong,
                        0 as libc::c_ulong,
                    )
                };
                if status == 0 {
                    Ok(())
                } else {
                    Err(std::io::Error::last_os_error())
                }
            },
            |error| {
                LOGGED.call_once(|| {
                    tracing::warn!(
                        error = %error,
                        "PR_SET_TIMERSLACK unavailable; keeping default thread timer slack"
                    );
                });
            },
        );
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: sets the calling thread's own class; no pointers.
        let status = unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0) };
        assert_eq!(status, 0, "a thread's quality of service: {}", std::io::Error::from_raw_os_error(status));
    }
    #[cfg(target_os = "windows")]
    {
        static TIMER_PERIOD: std::sync::Once = std::sync::Once::new();
        TIMER_PERIOD.call_once(|| {
            // SAFETY: `timeBeginPeriod(1)` takes a plain integer millisecond
            // period and requests 1 ms timer resolution for this process
            // (process-scoped on Windows 10 2004+ / Windows 11, cleaned up by
            // the OS on process exit).
            let status = unsafe { windows_sys::Win32::Media::timeBeginPeriod(1) };
            if status != windows_sys::Win32::Media::TIMERR_NOERROR {
                tracing::warn!(
                    status,
                    "timeBeginPeriod(1) unavailable; keeping default Windows timer resolution"
                );
            }
        });
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Once;

    #[test]
    fn waited_on_succeeds_on_host() {
        waited_on();
    }

    #[test]
    fn refused_timer_slack_is_non_fatal_and_logs_once() {
        let logged = Once::new();
        let log_count = AtomicUsize::new(0);
        for code in [
            libc::EINVAL,
            libc::EPERM,
            libc::EACCES,
            libc::ENOSYS,
            libc::EOPNOTSUPP,
        ] {
            apply_timer_slack(
                || Err(std::io::Error::from_raw_os_error(code)),
                |_error| {
                    logged.call_once(|| {
                        log_count.fetch_add(1, Ordering::Relaxed);
                    });
                },
            );
        }
        assert_eq!(log_count.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[should_panic(expected = "invariant violated: a thread's timer slack")]
    fn unexpected_timer_slack_error_panics() {
        apply_timer_slack(|| Err(std::io::Error::from_raw_os_error(libc::EIO)), |_| {});
    }
}
