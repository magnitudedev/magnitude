//! Contained service child processes. Every child runs the service executable with a role
//! subcommand, cannot outlive its owning service, and on Windows is owned by a job object.

use std::path::PathBuf;
use std::process::Command;

use anyhow::Context;

use crate::machine_budget::{Duty, ThreadShare};
use crate::priority;

/// The private subcommands the service executable runs as a contained child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerRole {
    Inference,
}

impl WorkerRole {
    pub fn subcommand(self) -> &'static str {
        match self {
            Self::Inference => "inference-worker",
        }
    }
}

/// Spawns role children of one service executable.
#[derive(Clone, Debug)]
pub struct WorkerLauncher {
    executable: PathBuf,
}

#[cfg(unix)]
pub type ContainedChild = tokio::process::Child;

#[cfg(windows)]
pub struct ContainedChild {
    // Drop containment before the asynchronous pipe adapters: killing the job closes child
    // pipe ends and releases any pending Tokio blocking I/O, including canceled pool tasks.
    owner: magnitude_service_utils::windows_process::OwnedWindowsChild,
    pub stdin: Option<tokio::process::ChildStdin>,
    pub stdout: Option<tokio::process::ChildStdout>,
    pub stderr: Option<tokio::process::ChildStderr>,
}

/// The process of a [`BlockingChild`]: killing it and waiting for it proves its retirement.
pub type BlockingProcess = magnitude_service_utils::worker_ipc::WorkerChildProcess;

pub type BlockingStdin = std::fs::File;
pub type BlockingIpcRead = std::fs::File;
pub type BlockingStderr = std::fs::File;

/// A contained worker child whose binary IPC stream is a dedicated inherited pipe separate from
/// stdout, and whose stdout is redirected into `stderr` diagnostics.
pub struct BlockingChild {
    pub process: BlockingProcess,
    pub stdin: BlockingStdin,
    pub ipc_read: BlockingIpcRead,
    pub stderr: BlockingStderr,
}

#[cfg(windows)]
impl ContainedChild {
    fn from_owner(
        mut owner: magnitude_service_utils::windows_process::OwnedWindowsChild,
    ) -> anyhow::Result<Self> {
        use std::os::windows::io::OwnedHandle;
        let stdin = tokio::process::ChildStdin::from_std(std::process::ChildStdin::from(
            OwnedHandle::from(
                owner
                    .stdin
                    .take()
                    .context("contained child stdin missing")?,
            ),
        ))?;
        let stdout = tokio::process::ChildStdout::from_std(std::process::ChildStdout::from(
            OwnedHandle::from(
                owner
                    .stdout
                    .take()
                    .context("contained child stdout missing")?,
            ),
        ))?;
        let stderr = tokio::process::ChildStderr::from_std(std::process::ChildStderr::from(
            OwnedHandle::from(
                owner
                    .stderr
                    .take()
                    .context("contained child stderr missing")?,
            ),
        ))?;
        Ok(Self {
            owner,
            stdin: Some(stdin),
            stdout: Some(stdout),
            stderr: Some(stderr),
        })
    }

    pub fn start_kill(&mut self) -> std::io::Result<()> {
        self.owner.start_kill()
    }

    pub async fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        loop {
            if let Some(status) = self.owner.try_retirement()? {
                return Ok(status);
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }
}

impl WorkerLauncher {
    /// Children of the running service executable.
    pub fn current() -> anyhow::Result<Self> {
        Ok(Self {
            executable: std::env::current_exe()
                .context("failed to locate the service executable")?,
        })
    }

    /// The role command, run on `threads` (the child's share of the machine, its
    /// `--threads`) for `duty`, with parent-lifetime protection and child telemetry disabled;
    /// the caller appends the role's own arguments.
    pub fn command(&self, role: WorkerRole, duty: Duty, threads: ThreadShare) -> anyhow::Result<Command> {
        let mut command = Command::new(&self.executable);
        configure_parent_lifetime(&mut command, duty)?;
        let duty_arg = match duty {
            Duty::Serving => "serving",
            Duty::Background => "background",
        };
        command
            .arg(role.subcommand())
            .arg("--threads")
            .arg(threads.get().to_string())
            .arg("--duty")
            .arg(duty_arg)
            .env("MAGNITUDE_OTEL", "0")
            // The engine's own reports stay on the stream the service keeps.
            .env("RUST_LOG", "error,magnitude_engine=info,magnitude_executor=info,magnitude_generation=info,magnitude_scheduler=info,seismic_vulkan=warn")
            .env_remove("MAGNITUDE_OTEL_ENDPOINT")
            .env_remove("OTEL_EXPORTER_OTLP_ENDPOINT")
            .env_remove("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
            .env_remove("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT")
            .env_remove("RAYON_NUM_THREADS");
        Ok(command)
    }

    /// Spawn `command` (from [`Self::command`]) contained, with piped standard streams.
    pub fn spawn(&self, command: Command) -> anyhow::Result<ContainedChild> {
        #[cfg(unix)]
        {
            use std::process::Stdio;
            tokio::process::Command::from(command)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .context("failed to spawn the contained child")
        }
        #[cfg(windows)]
        {
            ContainedChild::from_owner(self.spawn_owned(command)?)
        }
    }

    /// Spawn `command` (from [`Self::command`]) contained, with a dedicated inherited IPC write
    /// pipe (blocking handles) and stdout redirected to the diagnostic `stderr` pipe.
    pub fn spawn_blocking_io(&self, command: Command) -> anyhow::Result<BlockingChild> {
        self.spawn_blocking_io_with_duty(Duty::Serving, command)
    }

    /// Spawn `command` contained at the OS scheduling priority matching `duty` (normal priority
    /// for [`Duty::Serving`], reduced priority for [`Duty::Background`]).
    pub fn spawn_blocking_io_with_duty(
        &self,
        duty: Duty,
        command: Command,
    ) -> anyhow::Result<BlockingChild> {
        use magnitude_service_utils::worker_ipc::{
            SpawnedWorkerChild, WorkerDiagnostics, spawn_worker_child,
        };
        let SpawnedWorkerChild {
            process,
            stdin,
            ipc_read,
            stderr,
        } = priority::spawn_with_duty(duty, move || {
            spawn_worker_child(command, WorkerDiagnostics::Piped)
        })
        .context("failed to spawn the contained child")?;
        let stderr = stderr.context("contained child stderr missing")?;
        Ok(BlockingChild {
            process,
            stdin,
            ipc_read,
            stderr,
        })
    }

    #[cfg(windows)]
    pub fn spawn_owned(
        &self,
        command: Command,
    ) -> anyhow::Result<magnitude_service_utils::windows_process::OwnedWindowsChild> {
        use magnitude_service_utils::windows_process::{OwnedWindowsChild, merge_environment};
        // This composition constructs only executable, arguments and inherited-environment edits;
        // it never sets opaque std::Command flags or a shell command line.
        let environment = merge_environment(
            std::env::vars_os().collect(),
            command
                .get_envs()
                .map(|(key, value)| (key.to_owned(), value.map(ToOwned::to_owned))),
        )?;
        let arguments = command
            .get_args()
            .map(ToOwned::to_owned)
            .collect::<Vec<_>>();
        OwnedWindowsChild::spawn(
            std::path::Path::new(command.get_program()),
            &arguments,
            &environment,
        )
        .context("failed to acquire the contained child")
    }
}

#[cfg(unix)]
fn core_limit_refused(error: &std::io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(libc::EPERM | libc::EACCES | libc::ENOSYS | libc::EINVAL | libc::EOPNOTSUPP)
    )
}

#[cfg(unix)]
fn configure_parent_lifetime(command: &mut Command, duty: Duty) -> anyhow::Result<()> {
    use std::os::unix::process::CommandExt as _;
    let parent = std::process::id() as libc::pid_t;
    command.env("MAGNITUDE_ICN_PARENT_PID", parent.to_string());
    // SAFETY: only async-signal-safe libc calls execute between fork and exec.
    unsafe {
        command.pre_exec(move || {
            let limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            if libc::setrlimit(libc::RLIMIT_CORE, &limit) != 0 {
                let error = std::io::Error::last_os_error();
                if !core_limit_refused(&error) {
                    return Err(error);
                }
            }
            if matches!(duty, Duty::Serving) {
                // Serving GPU/Metal workers retire cooperatively via IPC `Shutdown` so active GPU
                // command buffers finish before exit. Process-group `SIGTERM`/`SIGINT` (e.g. ACN
                // stopping the ICN group on Quit) must reach the parent service, not kill the
                // worker directly mid-Metal-execution. `SIG_IGN` is preserved across `exec`, while
                // `SIGKILL` and parent-death EOF remain active as last-resort containment.
                libc::signal(libc::SIGTERM, libc::SIG_IGN);
                libc::signal(libc::SIGINT, libc::SIG_IGN);
            }
            // Linux PDEATHSIG follows the spawning thread, which may be a temporary
            // blocking-pool thread. The worker's process-parent watchdog owns lifetime.
            if libc::getppid() != parent {
                return Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
            }
            Ok(())
        });
    }
    Ok(())
}

#[cfg(windows)]
fn configure_parent_lifetime(command: &mut Command, _duty: Duty) -> anyhow::Result<()> {
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: GetCurrentProcess returns a borrowed pseudo-handle; it is never closed.
    let creation = unsafe { windows_process_creation(GetCurrentProcess()) }?;
    command.env("MAGNITUDE_ICN_PARENT_PID", std::process::id().to_string());
    command.env("MAGNITUDE_ICN_PARENT_CREATION", creation.to_string());
    Ok(())
}

#[cfg(windows)]
unsafe fn windows_process_creation(
    handle: windows_sys::Win32::Foundation::HANDLE,
) -> std::io::Result<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetProcessTimes;
    let mut created = FILETIME::default();
    let mut exited = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // SAFETY: the caller retains a query-capable process handle for this invocation.
    if unsafe { GetProcessTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
}

/// Both worker roles install protection before telemetry or native backend initialization.
#[cfg(unix)]
pub fn install_parent_watchdog() -> anyhow::Result<()> {
    let parent: libc::pid_t = std::env::var("MAGNITUDE_ICN_PARENT_PID")
        .context("native worker has no owning ICN identity")?
        .parse()
        .context("invalid owning ICN identity")?;
    anyhow::ensure!(parent > 1, "invalid owning ICN identity");
    // Preserve the spawning parent's identity across exec; never accept an already-reparented PID.
    anyhow::ensure!(
        unsafe { libc::getppid() } == parent,
        "owning ICN exited during worker startup"
    );
    seismic::threads::spawn("icn-worker-parent-watchdog", move || {
        loop {
            if unsafe { libc::getppid() } != parent {
                unsafe { libc::_exit(91) };
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    })
    .context("cannot start native worker parent watchdog")?;
    Ok(())
}

#[cfg(windows)]
pub fn install_parent_watchdog() -> anyhow::Result<()> {
    use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle};
    use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, INFINITE, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_SYNCHRONIZE, TerminateProcess, WaitForSingleObject,
    };
    let parent: u32 = std::env::var("MAGNITUDE_ICN_PARENT_PID")
        .context("native worker has no owning ICN identity")?
        .parse()
        .context("invalid owning ICN identity")?;
    let creation: u64 = std::env::var("MAGNITUDE_ICN_PARENT_CREATION")
        .context("native worker has no owning ICN creation identity")?
        .parse()
        .context("invalid owning ICN creation identity")?;
    anyhow::ensure!(parent > 0 && creation > 0, "invalid owning ICN identity");
    // SAFETY: acquire only query/synchronization rights, with inheritance disabled.
    let raw = unsafe {
        OpenProcess(
            PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
            0,
            parent,
        )
    };
    if raw.is_null() {
        return Err(std::io::Error::last_os_error()).context("cannot observe owning ICN");
    }
    // SAFETY: this successful OpenProcess handle is uniquely owned and CloseHandle-compatible.
    let owner = unsafe { OwnedHandle::from_raw_handle(raw) };
    anyhow::ensure!(
        unsafe { windows_process_creation(owner.as_raw_handle()) }? == creation,
        "owning ICN identity changed during worker startup"
    );
    // SAFETY: owner retains the synchronization handle; zero timeout does not block startup.
    let initial = unsafe { WaitForSingleObject(owner.as_raw_handle(), 0) };
    anyhow::ensure!(
        initial == WAIT_TIMEOUT,
        "owning ICN is not alive during worker startup"
    );
    seismic::threads::spawn("icn-worker-parent-watchdog", move || {
        // SAFETY: the native thread owns the handle for its entire blocking wait.
        let result = unsafe { WaitForSingleObject(owner.as_raw_handle(), INFINITE) };
        if result != WAIT_OBJECT_0 {
            eprintln!("ICN parent observation failed");
        }
        // Both parent loss and observation failure terminate immediately without running
        // CRT/DLL teardown (matching Unix `libc::_exit(91)`), so GPU/driver destructors
        // cannot hang an orphaned worker.
        // SAFETY: GetCurrentProcess returns a pseudo-handle valid for self-termination.
        unsafe {
            TerminateProcess(GetCurrentProcess(), 91);
        }
        std::process::abort();
    })
    .context("cannot start native worker parent watchdog")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use std::fs;

    use super::{WorkerLauncher, WorkerRole};
    use crate::machine_budget::{Duty, MachineBudget};

    #[cfg(target_os = "linux")]
    #[test]
    fn worker_survives_the_spawning_thread() {
        let mut child = std::thread::spawn(|| {
            let mut command = std::process::Command::new("/bin/sh");
            super::configure_parent_lifetime(&mut command, Duty::Background).unwrap();
            command.args(["-c", "sleep 0.2"]).spawn().unwrap()
        })
        .join()
        .unwrap();
        assert!(child.wait().unwrap().success());
    }

    #[cfg(unix)]
    #[test]
    fn serving_worker_ignores_sigterm_while_background_worker_exits() {
        use std::os::unix::process::ExitStatusExt as _;
        use std::time::{Duration, Instant};

        let mut serving_cmd = std::process::Command::new("/bin/sh");
        super::configure_parent_lifetime(&mut serving_cmd, Duty::Serving).unwrap();
        let mut serving = serving_cmd.args(["-c", "sleep 0.4"]).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        // SAFETY: sending SIGTERM to our own live child pid.
        unsafe {
            libc::kill(serving.id() as libc::pid_t, libc::SIGTERM);
        }
        let serving_status = serving.wait().unwrap();
        assert!(
            serving_status.success(),
            "Duty::Serving child must ignore process-group SIGTERM, got {serving_status:?}"
        );

        let mut bg_cmd = std::process::Command::new("/bin/sh");
        super::configure_parent_lifetime(&mut bg_cmd, Duty::Background).unwrap();
        let mut bg = bg_cmd.args(["-c", "sleep 5"]).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let started = Instant::now();
        // SAFETY: sending SIGTERM to our own live child pid.
        unsafe {
            libc::kill(bg.id() as libc::pid_t, libc::SIGTERM);
        }
        let bg_status = bg.wait().unwrap();
        assert_eq!(
            bg_status.signal(),
            Some(libc::SIGTERM),
            "Duty::Background child must still terminate on SIGTERM, got {bg_status:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    // Re-enter the test executable to exercise the real watchdog across process death.
    #[cfg(target_os = "linux")]
    #[test]
    fn parent_lifetime_fixture() {
        let Ok(directory) = std::env::var("ICN_PARENT_LIFETIME_FIXTURE") else {
            return;
        };
        let directory = std::path::PathBuf::from(directory);
        if std::env::var_os("ICN_PARENT_LIFETIME_WORKER").is_some() {
            super::install_parent_watchdog().unwrap();
            fs::write(directory.join("ready"), b"ready").unwrap();
        } else {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            super::configure_parent_lifetime(&mut command, Duty::Background).unwrap();
            let mut child = command
                .args(["--exact", "worker_process::tests::parent_lifetime_fixture"])
                .env("ICN_PARENT_LIFETIME_WORKER", "1")
                .spawn()
                .unwrap();
            fs::write(directory.join("pid.tmp"), child.id().to_string()).unwrap();
            fs::rename(directory.join("pid.tmp"), directory.join("pid")).unwrap();
            panic!("worker exited before its parent: {}", child.wait().unwrap());
        }
        loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn worker_exits_when_its_parent_process_dies() {
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};

        struct Fixture(std::process::Child, Option<libc::pid_t>);
        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
                if let Some(pid) = self.1 {
                    // This private fixture worker cannot outlive a failed assertion.
                    unsafe { libc::kill(pid, libc::SIGKILL) };
                }
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let parent = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "worker_process::tests::parent_lifetime_fixture"])
            .env("ICN_PARENT_LIFETIME_FIXTURE", directory.path())
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let mut fixture = Fixture(parent, None);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !directory.path().join("ready").exists() || fixture.1.is_none() {
            if let Ok(pid) = fs::read_to_string(directory.path().join("pid")) {
                fixture.1 = Some(pid.parse().unwrap());
            }
            assert!(
                fixture.0.try_wait().unwrap().is_none(),
                "fixture parent exited"
            );
            assert!(Instant::now() < deadline, "worker readiness timed out");
            std::thread::sleep(Duration::from_millis(10));
        }
        fixture.0.kill().unwrap();
        fixture.0.wait().unwrap();
        let pid = fixture.1.unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match fs::read_to_string(format!("/proc/{pid}/stat")) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
                Ok(stat) if stat.rsplit_once(") ").unwrap().1.starts_with('Z') => break,
                Err(error) => panic!("cannot observe fixture worker: {error}"),
                Ok(_) => {}
            }
            assert!(
                Instant::now() < deadline,
                "worker survived parent process loss"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        fixture.1 = None;
    }

    #[test]
    fn every_worker_role_uses_the_same_command_boundary() {
        let launcher = WorkerLauncher::current().expect("service executable");
        let threads = MachineBudget::host().share(Duty::Background);
        for (role, expected_subcommand) in [(WorkerRole::Inference, "inference-worker")] {
            let command = launcher.command(role, Duty::Background, threads).expect("worker command");
            assert_eq!(
                command
                    .get_args()
                    .map(|argument| argument.to_string_lossy().into_owned())
                    .collect::<Vec<_>>(),
                vec![
                    expected_subcommand.to_owned(),
                    "--threads".to_owned(),
                    threads.get().to_string(),
                    "--duty".to_owned(),
                    "background".to_owned(),
                ]
            );
            let parent = command
                .get_envs()
                .find(|(key, _)| *key == "MAGNITUDE_ICN_PARENT_PID")
                .and_then(|(_, value)| value)
                .expect("worker retains spawning parent identity");
            assert_eq!(parent, std::process::id().to_string().as_str());
            #[cfg(windows)]
            {
                let creation = command
                    .get_envs()
                    .find(|(key, _)| *key == "MAGNITUDE_ICN_PARENT_CREATION")
                    .and_then(|(_, value)| value)
                    .expect("worker retains parent creation identity");
                assert!(creation.to_str().unwrap().parse::<u64>().unwrap() > 0);
            }
        }
    }
    #[cfg(unix)]
    #[test]
    fn core_limit_refused_matches_sandbox_denials_only() {
        for code in [
            libc::EPERM,
            libc::EACCES,
            libc::ENOSYS,
            libc::EINVAL,
            libc::EOPNOTSUPP,
        ] {
            assert!(super::core_limit_refused(&std::io::Error::from_raw_os_error(code)));
        }
        assert!(!super::core_limit_refused(&std::io::Error::from_raw_os_error(libc::EFAULT)));
        assert!(!super::core_limit_refused(&std::io::Error::from_raw_os_error(libc::EIO)));
    }

    const SERVER_HOOK_FIXTURE_ENV: &str = "MAGNITUDE_TEST_SERVER_WORKER_HOOK_FIXTURE";

    #[test]
    fn server_worker_hook_fixture() {
        use magnitude_engine::worker::protocol::{EngineBuild, HostMessage, WorkerMessage};
        use magnitude_engine::worker::transport::{
            MessageReceiver as _, MessageSender as _, Transport as _, inherited_worker_transport,
        };
        use std::io::Write as _;

        if std::env::var(SERVER_HOOK_FIXTURE_ENV).as_deref() != Ok("1") {
            return;
        }
        // Pollute stdout with exact issue #565 `b"Hook"` (0x6b6f6f48) bytes before opening IPC.
        let _ = std::io::stdout().write_all(b"Hook DLL loaded into inference-worker\n");
        println!("Hook println before IPC");
        let _ = std::io::stdout().flush();

        let (mut receiver, mut sender) = inherited_worker_transport()
            .expect("contained server worker must receive dedicated IPC pipe")
            .split();

        let hello = receiver.receive().expect("receive host Hello");
        assert!(matches!(hello, Some(HostMessage::Hello { .. })));

        let _ = std::io::stdout().write_all(b"Hook mid-IPC stdout noise\n");
        let _ = std::io::stdout().flush();
        eprintln!("inference-worker stderr line");

        sender
            .send(WorkerMessage::Hello {
                build: EngineBuild::current(),
            })
            .expect("send worker Hello");
        sender
            .send(WorkerMessage::Prepared)
            .expect("send worker Prepared");
        magnitude_service_utils::process::end(0);
    }

    #[test]
    fn spawn_blocking_io_isolates_hook_stdout_into_stderr_diagnostics() {
        use super::BlockingChild;
        use magnitude_engine::worker::protocol::{EngineBuild, HostMessage, WorkerMessage};
        use magnitude_engine::worker::transport::{
            FramedTransport, MessageReceiver as _, MessageSender as _, Transport as _,
        };
        use std::io::{BufReader, Read as _};

        let launcher = WorkerLauncher::current().expect("current test executable");
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "worker_process::tests::server_worker_hook_fixture",
                "--nocapture",
            ])
            .env(SERVER_HOOK_FIXTURE_ENV, "1");

        #[cfg_attr(windows, allow(unused_mut))]
        let BlockingChild {
            mut process,
            stdin,
            ipc_read,
            mut stderr,
        } = launcher.spawn_blocking_io(command).expect("spawn worker");

        let diag_reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            stderr.read_to_end(&mut buf).unwrap();
            String::from_utf8_lossy(&buf).into_owned()
        });

        let (mut receiver, mut sender) =
            FramedTransport::<_, _, WorkerMessage, HostMessage>::new(BufReader::new(ipc_read), stdin)
                .split();

        sender
            .send(HostMessage::Hello {
                build: EngineBuild::current(),
            })
            .expect("send host Hello");
        assert!(matches!(
            receiver.receive().expect("decode worker Hello without FrameTooLarge"),
            Some(WorkerMessage::Hello { build }) if build == EngineBuild::current()
        ));
        assert!(matches!(
            receiver.receive().expect("decode worker Prepared without FrameTooLarge"),
            Some(WorkerMessage::Prepared)
        ));
        assert!(
            receiver.receive().expect("clean EOF after worker exit").is_none(),
            "expected immediate clean EOF after worker exit"
        );

        let status = process.wait().expect("wait for worker");
        assert!(status.success(), "worker exited with {status}");

        let diagnostics = diag_reader.join().unwrap();
        assert!(
            diagnostics.contains("Hook DLL loaded into inference-worker"),
            "stdout Hook bytes must land in worker diagnostics: {diagnostics:?}"
        );
        assert!(
            diagnostics.contains("Hook mid-IPC stdout noise"),
            "mid-IPC stdout Hook bytes must land in worker diagnostics: {diagnostics:?}"
        );
        assert!(
            diagnostics.contains("inference-worker stderr line"),
            "stderr must land in worker diagnostics: {diagnostics:?}"
        );
    }
}

#[cfg(all(test, windows))]
mod windows_pipe_tests {
    use super::ContainedChild;
    use magnitude_service_utils::windows_process::{OwnedWindowsChild, merge_environment};
    use std::io::{BufRead, Write};
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject,
    };

    #[test]
    fn pipe_child() {
        if std::env::var("MAGNITUDE_TEST_CONTAINED_PIPE_CHILD").as_deref() != Ok("1") {
            return;
        }
        println!("MAGNITUDE_PIPE_READY");
        std::io::stdout().flush().unwrap();
        let mut line = String::new();
        std::io::stdin().lock().read_line(&mut line).unwrap();
        println!("MAGNITUDE_PIPE_ECHO:{}", line.trim_end());
        std::io::stdout().flush().unwrap();
        std::thread::sleep(Duration::from_secs(60));
    }

    #[test]
    fn contained_pipes_exchange_and_owner_drop_releases_pending_read() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let environment = merge_environment(
                std::env::vars_os().collect(),
                [(
                    "MAGNITUDE_TEST_CONTAINED_PIPE_CHILD".into(),
                    Some("1".into()),
                )],
            )
            .unwrap();
            let owner = OwnedWindowsChild::spawn(
                &std::env::current_exe().unwrap(),
                &[
                    "--exact".into(),
                    "worker_process::windows_pipe_tests::pipe_child".into(),
                    "--nocapture".into(),
                ],
                &environment,
            )
            .unwrap();
            // SAFETY: this PID names the child still retained by owner. The returned independent
            // synchronization handle remains open across owner disposal to observe that same process.
            let raw = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, owner.id()) };
            assert!(!raw.is_null());
            let observed = unsafe { OwnedHandle::from_raw_handle(raw) };
            let mut child = ContainedChild::from_owner(owner).unwrap();
            let mut lines = tokio::io::BufReader::new(child.stdout.take().unwrap()).lines();
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let line = lines
                        .next_line()
                        .await
                        .unwrap()
                        .expect("worker exited before pipe readiness");
                    if line == "MAGNITUDE_PIPE_READY" {
                        break;
                    }
                }
                let stdin = child.stdin.as_mut().unwrap();
                stdin
                    .write_all("模型 pipe test\n".as_bytes())
                    .await
                    .unwrap();
                stdin.flush().await.unwrap();
                assert_eq!(
                    lines.next_line().await.unwrap().as_deref(),
                    Some("MAGNITUDE_PIPE_ECHO:模型 pipe test")
                );
            })
            .await
            .unwrap();
            let pending = tokio::spawn(async move { lines.next_line().await });
            tokio::task::yield_now().await;
            drop(child);
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(5), pending)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap(),
                None
            );
            // SAFETY: retained synchronization handle, bounded wait; never a fresh PID lookup.
            assert_eq!(
                unsafe { WaitForSingleObject(observed.as_raw_handle(), 5_000) },
                WAIT_OBJECT_0
            );
        });
    }
}
