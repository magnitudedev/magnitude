//! OS scheduling priority policy for the inference service and its worker processes.
//!
//! `magnitude-inference serve` performs background work (catalog assessment, Hugging Face
//! repository checks, inventory scans) alongside interactive desktop applications and serving
//! workers. It lowers its own scheduling priority at startup (explicitly overriding any
//! inherited elevated priority such as `nice -8` from desktop schedulers like `ananicy-cpp`)
//! while guaranteeing that spawned `Duty::Serving` `inference-worker` subprocesses run at
//! normal foreground priority — even when running as an unprivileged user on Linux where
//! `setpriority` cannot lower a child's `nice` value back down once raised.

use crate::machine_budget::Duty;

/// Configure low background OS scheduling priority for the `magnitude-inference serve` process.
///
/// Must be called on the OS main thread before the service runtime or auxiliary thread pools
/// start, so every thread created by `serve` inherits the background priority while the
/// dedicated normal-priority worker spawner (on Linux) is captured beforehand.
pub fn configure_service() {
    platform::configure_service();
}

/// Apply the service's background priority to the current thread (used after entering the
/// service's main thread on platforms whose QoS class is per-thread).
pub fn apply_current_thread_background() {
    platform::apply_current_thread_background();
}

/// Configure OS scheduling priority inside a spawned `inference-worker` process for `duty`.
pub fn configure_worker(duty: Duty) {
    platform::configure_worker(duty);
}

/// Execute a child-process spawn closure `spawn` at the OS scheduling priority matching `duty`.
///
/// On Linux, `Duty::Serving` spawns run on a dedicated idle thread captured at normal
/// (`nice 0`, `SCHED_OTHER`) priority before `serve` lowers its own priority, so serving
/// workers inherit normal priority even without `CAP_SYS_NICE`.
pub fn spawn_with_duty<R: Send + 'static>(
    duty: Duty,
    spawn: impl FnOnce() -> R + Send + 'static,
) -> R {
    platform::spawn_with_duty(duty, spawn)
}

#[cfg(target_os = "linux")]
mod platform {
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use crate::machine_budget::Duty;

    /// Linux background `nice` value (`+10`): yields cleanly to interactive desktop apps and
    /// normal-priority (`nice 0`) serving workers without starving progress.
    pub(super) const BACKGROUND_NICE: libc::c_int = 10;

    type SpawnJob = Box<dyn FnOnce() + Send + 'static>;

    struct SpawnerQueue {
        jobs: Mutex<Vec<SpawnJob>>,
        wake: Condvar,
    }

    static NORMAL_SPAWNER: OnceLock<Arc<SpawnerQueue>> = OnceLock::new();

    fn current_nice() -> Option<libc::c_int> {
        // SAFETY: `__errno_location` and `getpriority` operate on thread-local errno and the
        // calling thread's scheduling priority.
        unsafe {
            *libc::__errno_location() = 0;
            let value = libc::getpriority(libc::PRIO_PROCESS, 0);
            if value == -1 && *libc::__errno_location() != 0 {
                None
            } else {
                Some(value)
            }
        }
    }

    fn set_thread_nice(nice: libc::c_int) {
        // SAFETY: `setpriority(PRIO_PROCESS, 0, nice)` adjusts only the calling Linux thread's
        // nice value; errors (e.g. insufficient privilege to decrease nice) are non-fatal.
        unsafe {
            let _ = libc::setpriority(libc::PRIO_PROCESS, 0, nice);
        }
    }

    fn set_thread_policy(policy: libc::c_int) {
        let param = libc::sched_param { sched_priority: 0 };
        // SAFETY: `sched_setscheduler(0, policy, &param)` adjusts only the calling Linux thread.
        unsafe {
            let _ = libc::sched_setscheduler(0, policy, &param);
        }
    }

    fn clamp_inherited_negative_nice() {
        if current_nice().is_some_and(|nice| nice < 0) {
            set_thread_nice(0);
        }
    }

    fn lower_current_thread() {
        set_thread_nice(BACKGROUND_NICE);
        set_thread_policy(libc::SCHED_BATCH);
    }

    fn ensure_normal_spawner() {
        let _ = NORMAL_SPAWNER.get_or_init(|| {
            let queue = Arc::new(SpawnerQueue {
                jobs: Mutex::new(Vec::new()),
                wake: Condvar::new(),
            });
            let started = Arc::new((Mutex::new(false), Condvar::new()));
            let worker_queue = Arc::clone(&queue);
            let worker_started = Arc::clone(&started);
            // Spawn while the OS main thread is still at normal (`nice 0`, `SCHED_OTHER`)
            // priority and wait until the thread has entered its loop before lowering main.
            let _ = seismic::threads::spawn("icn-worker-spawner", move || {
                {
                    let (lock, ready) = &*worker_started;
                    let mut flag = lock.lock().expect("spawner startup lock poisoned");
                    *flag = true;
                    ready.notify_all();
                }
                loop {
                    let job = {
                        let mut jobs = worker_queue
                            .jobs
                            .lock()
                            .expect("worker spawner queue lock poisoned");
                        while jobs.is_empty() {
                            jobs = worker_queue
                                .wake
                                .wait(jobs)
                                .expect("worker spawner queue lock poisoned");
                        }
                        jobs.remove(0)
                    };
                    job();
                }
            });
            let (lock, ready) = &*started;
            let mut flag = lock.lock().expect("spawner startup lock poisoned");
            while !*flag {
                flag = ready.wait(flag).expect("spawner startup lock poisoned");
            }
            queue
        });
    }

    pub fn configure_service() {
        clamp_inherited_negative_nice();
        set_thread_policy(libc::SCHED_OTHER);
        ensure_normal_spawner();
        lower_current_thread();
    }

    pub fn apply_current_thread_background() {
        lower_current_thread();
    }

    pub fn configure_worker(duty: Duty) {
        match duty {
            Duty::Serving => {
                set_thread_policy(libc::SCHED_OTHER);
                clamp_inherited_negative_nice();
            }
            Duty::Background => {
                lower_current_thread();
            }
        }
    }

    pub fn spawn_with_duty<R: Send + 'static>(
        duty: Duty,
        spawn: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        let Some(queue) = (duty == Duty::Serving).then(|| NORMAL_SPAWNER.get()).flatten() else {
            return spawn();
        };
        type SpawnOutcome<R> = Option<Result<R, seismic::threads::Panic>>;
        let submitter = seismic::threads::Submitter::here();
        let slot: Arc<(Mutex<SpawnOutcome<R>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        let slot_tx = Arc::clone(&slot);
        {
            let mut jobs = queue
                .jobs
                .lock()
                .expect("worker spawner queue lock poisoned");
            jobs.push(Box::new(move || {
                let outcome = submitter.run(spawn);
                let (lock, done) = &*slot_tx;
                let mut guard = lock.lock().expect("worker spawner reply lock poisoned");
                *guard = Some(outcome);
                done.notify_one();
            }));
            queue.wake.notify_one();
        }
        let (lock, done) = &*slot;
        let mut guard = lock.lock().expect("worker spawner reply lock poisoned");
        let outcome = loop {
            if let Some(outcome) = guard.take() {
                break outcome;
            }
            guard = done.wait(guard).expect("worker spawner reply lock poisoned");
        };
        match outcome {
            Ok(value) => value,
            Err(panic) => panic.resume(),
        }
    }

    #[cfg(test)]
    pub(super) fn current_thread_nice_and_policy() -> (Option<libc::c_int>, libc::c_int) {
        // SAFETY: `sched_getscheduler(0)` queries the calling thread's scheduling policy.
        let policy = unsafe { libc::sched_getscheduler(0) };
        (current_nice(), policy)
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use crate::machine_budget::Duty;

    // `QOS_CLASS_UTILITY` from `<sys/qos.h>`: schedules background assessment on efficiency
    // cores without impacting interactive apps or spawned `inference-worker` subprocesses.
    const QOS_CLASS_UTILITY: libc::c_uint = 0x11;

    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: libc::c_uint, relative_priority: libc::c_int) -> libc::c_int;
    }

    fn set_utility_qos() {
        // SAFETY: adjusts only the calling thread's QoS class.
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        }
    }

    pub fn configure_service() {
        // Clamp any inherited negative nice up to 0 without raising nice above 0 (so spawned
        // serving workers keep normal nice=0 on macOS).
        // SAFETY: `getpriority`/`setpriority` operate on the current process's nice value.
        unsafe {
            *libc::__error() = 0;
            let nice = libc::getpriority(libc::PRIO_PROCESS, 0);
            if *libc::__error() == 0 && nice < 0 {
                let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 0);
            }
        }
        set_utility_qos();
    }

    pub fn apply_current_thread_background() {
        set_utility_qos();
    }

    pub fn configure_worker(duty: Duty) {
        if duty == Duty::Background {
            set_utility_qos();
        }
    }

    pub fn spawn_with_duty<R: Send + 'static>(
        _duty: Duty,
        spawn: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        spawn()
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use windows_sys::Win32::System::Threading::{
        BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, NORMAL_PRIORITY_CLASS, SetPriorityClass,
    };

    use crate::machine_budget::Duty;

    fn set_priority_class(class: u32) {
        // SAFETY: `GetCurrentProcess()` returns a borrowed pseudo-handle valid for the calling
        // process; `SetPriorityClass` adjusts only this process's priority class.
        unsafe {
            let _ = SetPriorityClass(GetCurrentProcess(), class);
        }
    }

    pub fn configure_service() {
        set_priority_class(BELOW_NORMAL_PRIORITY_CLASS);
    }

    pub fn apply_current_thread_background() {}

    pub fn configure_worker(duty: Duty) {
        match duty {
            Duty::Serving => set_priority_class(NORMAL_PRIORITY_CLASS),
            Duty::Background => set_priority_class(BELOW_NORMAL_PRIORITY_CLASS),
        }
    }

    pub fn spawn_with_duty<R: Send + 'static>(
        _duty: Duty,
        spawn: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        spawn()
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
mod platform {
    use crate::machine_budget::Duty;

    pub fn configure_service() {}
    pub fn apply_current_thread_background() {}
    pub fn configure_worker(_duty: Duty) {}
    pub fn spawn_with_duty<R: Send + 'static>(
        _duty: Duty,
        spawn: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        spawn()
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    /// Runs `configure_service` in an isolated thread-equivalent check via a child test process
    /// so mutating process/thread scheduling priority never leaks onto other unit tests.
    #[test]
    fn linux_service_lowers_priority_while_serving_spawn_keeps_normal_priority() {
        const CHILD_ENV: &str = "MAGNITUDE_PRIORITY_TEST_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            configure_service();
            let (service_nice, service_policy) = platform::current_thread_nice_and_policy();
            assert_eq!(
                service_nice,
                Some(platform::BACKGROUND_NICE),
                "service thread must run at nice {}",
                platform::BACKGROUND_NICE
            );
            assert_eq!(
                service_policy,
                libc::SCHED_BATCH,
                "service thread must run under SCHED_BATCH"
            );

            // Spawn a serving child via `spawn_with_duty(Duty::Serving, ...)`: it must inherit
            // normal nice=0 and SCHED_OTHER even as an unprivileged user.
            let serving = spawn_with_duty(Duty::Serving, || {
                std::process::Command::new("sh")
                    .args(["-c", "ps -o ni=,cls= -p $$"])
                    .output()
                    .expect("spawn serving child")
            });
            let serving_text = String::from_utf8_lossy(&serving.stdout);
            let mut serving_parts = serving_text.split_whitespace();
            let serving_ni: i32 = serving_parts
                .next()
                .expect("serving nice")
                .parse()
                .expect("serving nice int");
            let serving_cls = serving_parts.next().expect("serving cls");
            assert_eq!(serving_ni, 0, "serving worker must inherit nice 0, got {serving_text:?}");
            assert_eq!(serving_cls, "TS", "serving worker must inherit SCHED_OTHER (TS), got {serving_text:?}");

            // Spawn a background child via `spawn_with_duty(Duty::Background, ...)`: it inherits
            // background nice=+10 and SCHED_BATCH.
            let background = spawn_with_duty(Duty::Background, || {
                std::process::Command::new("sh")
                    .args(["-c", "ps -o ni=,cls= -p $$"])
                    .output()
                    .expect("spawn background child")
            });
            let background_text = String::from_utf8_lossy(&background.stdout);
            let mut bg_parts = background_text.split_whitespace();
            let bg_ni: i32 = bg_parts
                .next()
                .expect("background nice")
                .parse()
                .expect("background nice int");
            let bg_cls = bg_parts.next().expect("background cls");
            assert_eq!(bg_ni, platform::BACKGROUND_NICE, "background child must inherit nice 10, got {background_text:?}");
            assert_eq!(bg_cls, "B", "background child must inherit SCHED_BATCH (B), got {background_text:?}");
            return;
        }

        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "priority::tests::linux_service_lowers_priority_while_serving_spawn_keeps_normal_priority",
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .output()
            .expect("spawn priority test child");
        assert!(
            output.status.success(),
            "priority test child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
