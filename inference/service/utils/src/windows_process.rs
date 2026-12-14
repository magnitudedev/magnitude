//! Native Windows child acquisition with containment established by CreateProcess itself.
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io;
use std::mem::{size_of, zeroed};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::ExitStatusExt;
use std::path::Path;
use std::process::ExitStatus;
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Globalization::CompareStringOrdinal;
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::System::JobObjects::*;
use windows_sys::Win32::System::Pipes::CreatePipe;
use windows_sys::Win32::System::Threading::*;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn wide(value: &OsStr) -> io::Result<Vec<u16>> {
    let value: Vec<_> = value.encode_wide().collect();
    if value.contains(&0) {
        return Err(invalid("Windows command contains NUL"));
    }
    Ok(value)
}

fn argument(output: &mut Vec<u16>, value: &[u16]) {
    output.push(b'"' as u16);
    let mut slashes = 0;
    for &unit in value {
        if unit == b'\\' as u16 {
            slashes += 1;
            continue;
        }
        output.extend(std::iter::repeat_n(
            b'\\' as u16,
            if unit == b'"' as u16 {
                slashes * 2 + 1
            } else {
                slashes
            },
        ));
        output.push(unit);
        slashes = 0;
    }
    output.extend(std::iter::repeat_n(b'\\' as u16, slashes * 2));
    output.push(b'"' as u16);
}

fn compare_names(a: &[u16], b: &[u16]) -> io::Result<std::cmp::Ordering> {
    let a_len = i32::try_from(a.len()).map_err(|_| invalid("Environment name is too long"))?;
    let b_len = i32::try_from(b.len()).map_err(|_| invalid("Environment name is too long"))?;
    // SAFETY: each pointer addresses the declared UTF-16 slice length.
    match unsafe { CompareStringOrdinal(a.as_ptr(), a_len, b.as_ptr(), b_len, 1) } {
        1 => Ok(std::cmp::Ordering::Less),
        2 => Ok(std::cmp::Ordering::Equal),
        3 => Ok(std::cmp::Ordering::Greater),
        _ => Err(io::Error::last_os_error()),
    }
}

fn environment_name(name: &OsStr) -> io::Result<Vec<u16>> {
    let encoded = wide(name)?;
    // CreateProcess environment blocks preserve per-drive current directories as =C:=path.
    let drive_directory = encoded.len() == 3
        && encoded[0] == b'=' as u16
        && ((b'A' as u16..=b'Z' as u16).contains(&encoded[1])
            || (b'a' as u16..=b'z' as u16).contains(&encoded[1]))
        && encoded[2] == b':' as u16;
    if !drive_directory && (encoded.is_empty() || encoded.contains(&(b'=' as u16))) {
        return Err(invalid("Invalid Windows environment name"));
    }
    Ok(encoded)
}

fn find_environment_name<T>(
    entries: &[(Vec<u16>, T)],
    name: &[u16],
) -> io::Result<Result<usize, usize>> {
    let mut low = 0;
    let mut high = entries.len();
    while low < high {
        let mid = low + (high - low) / 2;
        match compare_names(&entries[mid].0, name)? {
            std::cmp::Ordering::Less => low = mid + 1,
            std::cmp::Ordering::Greater => high = mid,
            std::cmp::Ordering::Equal => return Ok(Ok(mid)),
        }
    }
    Ok(Err(low))
}

fn upsert_environment_entry<T>(
    entries: &mut Vec<(Vec<u16>, T)>,
    name: Vec<u16>,
    value: T,
) -> io::Result<()> {
    // Keep native comparison failures in the error channel instead of inventing an ordering;
    // collapse case-variant duplicate names stably (last entry wins under CompareStringOrdinal),
    // matching std::process::Command and native Windows job spawning.
    match find_environment_name(entries, &name)? {
        Ok(index) => entries[index] = (name, value),
        Err(index) => entries.insert(index, (name, value)),
    }
    Ok(())
}

/// Apply explicit edits to a complete environment using the same native name identity as spawning.
///
/// Inherited Windows environments (e.g. from Bun, Node, OpenSSH, or Git Bash) may contain
/// case-variant duplicate names such as `Path` and `PATH`; these are collapsed with
/// last-entry-wins semantics under `CompareStringOrdinal` before applying `edits`.
pub fn merge_environment(
    environment: Vec<(OsString, OsString)>,
    edits: impl IntoIterator<Item = (OsString, Option<OsString>)>,
) -> io::Result<Vec<(OsString, OsString)>> {
    let mut entries = Vec::with_capacity(environment.len());
    for (key, value) in environment {
        let encoded_key = environment_name(&key)?;
        wide(&value)?;
        upsert_environment_entry(&mut entries, encoded_key, (key, value))?;
    }
    for (key, value) in edits {
        let encoded_key = environment_name(&key)?;
        match value {
            Some(value) => {
                wide(&value)?;
                upsert_environment_entry(&mut entries, encoded_key, (key, value))?;
            }
            None => {
                if let Ok(index) = find_environment_name(&entries, &encoded_key)? {
                    entries.remove(index);
                }
            }
        }
    }
    Ok(entries.into_iter().map(|(_, entry)| entry).collect())
}

fn environment_block(environment: &[(OsString, OsString)]) -> io::Result<Vec<u16>> {
    let mut entries = Vec::with_capacity(environment.len());
    for (key, value) in environment {
        let encoded_key = environment_name(key)?;
        let encoded_value = wide(value)?;
        upsert_environment_entry(&mut entries, encoded_key, encoded_value)?;
    }
    let mut block = Vec::new();
    for (key, value) in entries {
        block.extend(key);
        block.push(b'=' as u16);
        block.extend(value);
        block.push(0);
    }
    if block.is_empty() {
        block.push(0);
    }
    block.push(0);
    Ok(block)
}

struct Attributes {
    storage: Vec<usize>,
}
impl Attributes {
    fn new() -> io::Result<Self> {
        let mut bytes = 0;
        // SAFETY: the first call obtains the required size; storage is pointer-aligned and retained.
        unsafe {
            InitializeProcThreadAttributeList(null_mut(), 2, 0, &mut bytes);
        }
        if bytes == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut storage = vec![0usize; bytes.div_ceil(size_of::<usize>())];
        if unsafe {
            InitializeProcThreadAttributeList(storage.as_mut_ptr().cast(), 2, 0, &mut bytes)
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { storage })
    }
    fn pointer(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.storage.as_mut_ptr().cast()
    }
}
impl Drop for Attributes {
    fn drop(&mut self) {
        // SAFETY: construction initialized this retained attribute list exactly once.
        unsafe {
            DeleteProcThreadAttributeList(self.pointer());
        }
    }
}

fn pipe(parent_reads: bool) -> io::Result<(File, OwnedHandle)> {
    // SAFETY: returned handles are transferred immediately to RAII and are valid pipe endpoints.
    unsafe {
        let security = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: null_mut(),
            bInheritHandle: 0,
        };
        let (mut read, mut write) = (null_mut(), null_mut());
        if CreatePipe(&mut read, &mut write, &security, 0) == 0 {
            return Err(io::Error::last_os_error());
        }
        let (read, write) = (
            OwnedHandle::from_raw_handle(read),
            OwnedHandle::from_raw_handle(write),
        );
        let (parent, child) = if parent_reads {
            (read, write)
        } else {
            (write, read)
        };
        if SetHandleInformation(
            child.as_raw_handle(),
            HANDLE_FLAG_INHERIT,
            HANDLE_FLAG_INHERIT,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok((File::from(parent), child))
    }
}

fn duplicate_inheritable(source: HANDLE) -> io::Result<OwnedHandle> {
    let mut duplicated: HANDLE = null_mut();
    // SAFETY: GetCurrentProcess returns a borrowed pseudo-handle; DuplicateHandle validates
    // `source` and creates an independent inheritable handle owned by this process.
    let ok = unsafe {
        let current = GetCurrentProcess();
        DuplicateHandle(
            current,
            source,
            current,
            &mut duplicated,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: DuplicateHandle succeeded and produced a uniquely owned handle.
    Ok(unsafe { OwnedHandle::from_raw_handle(duplicated) })
}

fn create_kill_on_close_job() -> io::Result<OwnedHandle> {
    // SAFETY: CreateJobObjectW creates an unnamed private job; SetInformationJobObject configures
    // KILL_ON_JOB_CLOSE on that job handle using the exact struct size.
    unsafe {
        let raw_job = CreateJobObjectW(null(), null());
        if raw_job.is_null() {
            return Err(io::Error::last_os_error());
        }
        let job = OwnedHandle::from_raw_handle(raw_job);
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            raw_job,
            JobObjectExtendedLimitInformation,
            (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(job)
    }
}

fn build_command_line(executable: &Path, arguments: &[OsString]) -> io::Result<(Vec<u16>, Vec<u16>)> {
    if !executable.is_absolute() {
        return Err(invalid("Windows child executable must be absolute"));
    }
    let mut application = wide(executable.as_os_str())?;
    let mut command = Vec::new();
    argument(&mut command, &application);
    application.push(0);
    for value in arguments {
        command.push(b' ' as u16);
        argument(&mut command, &wide(value)?);
    }
    command.push(0);
    if command.len() > 32767 {
        return Err(invalid("Windows command line exceeds its native limit"));
    }
    Ok((application, command))
}

struct ProcessLaunchHandles {
    h_std_input: HANDLE,
    h_std_output: HANDLE,
    h_std_error: HANDLE,
    inherited: Vec<HANDLE>,
    creation_flags: u32,
}

/// SAFETY: every handle in `handles.inherited` (and `h_std_*` if non-null) must remain alive
/// until this function returns.
unsafe fn launch_contained_process(
    application: &[u16],
    command: &mut [u16],
    environment: &[u16],
    current_dir: Option<&[u16]>,
    handles: &ProcessLaunchHandles,
) -> io::Result<(OwnedHandle, OwnedHandle, u32)> {
    let job = create_kill_on_close_job()?;
    let jobs = [job.as_raw_handle()];
    let mut attributes = Attributes::new()?;
    // SAFETY: `handles.inherited`, `jobs`, and `attributes` remain live across CreateProcessW.
    unsafe {
        for (kind, value, bytes) in [
            (
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                handles.inherited.as_ptr().cast(),
                std::mem::size_of_val(handles.inherited.as_slice()),
            ),
            (
                PROC_THREAD_ATTRIBUTE_JOB_LIST,
                jobs.as_ptr().cast(),
                size_of_val(&jobs),
            ),
        ] {
            if UpdateProcThreadAttribute(
                attributes.pointer(),
                0,
                kind as usize,
                value,
                bytes,
                null_mut(),
                null(),
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        let mut startup: STARTUPINFOEXW = zeroed();
        startup.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = handles.h_std_input;
        startup.StartupInfo.hStdOutput = handles.h_std_output;
        startup.StartupInfo.hStdError = handles.h_std_error;
        startup.lpAttributeList = attributes.pointer();
        let mut information: PROCESS_INFORMATION = zeroed();
        let current_dir_ptr = current_dir.map_or(null(), |dir| dir.as_ptr());
        if CreateProcessW(
            application.as_ptr(),
            command.as_mut_ptr(),
            null(),
            null(),
            1,
            handles.creation_flags,
            environment.as_ptr().cast(),
            current_dir_ptr,
            &startup.StartupInfo,
            &mut information,
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        let process = OwnedHandle::from_raw_handle(information.hProcess);
        let _thread = OwnedHandle::from_raw_handle(information.hThread);
        Ok((process, job, information.dwProcessId))
    }
}

/// How a spawned worker's diagnostic stream (`stderr` plus redirected `stdout`) is wired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChildDiagnostics {
    /// Capture worker `stderr` (and redirected `stdout`) in a pipe returned to the parent.
    Piped,
    /// Forward worker `stderr` (and redirected `stdout`) to this process's `stderr`.
    Inherited,
}

/// A contained Windows worker process with a dedicated inherited IPC write pipe separate from
/// `STD_OUTPUT_HANDLE`, and with `STD_OUTPUT_HANDLE` redirected to `stderr` diagnostics.
pub struct SpawnedWindowsIpc {
    pub process: OwnedWindowsChild,
    pub stdin: File,
    pub ipc_read: File,
    pub stderr: Option<File>,
}

/// The process and job remain retained after a retirement timeout; the caller must not replace it.
pub struct OwnedWindowsChild {
    process: OwnedHandle,
    job: OwnedHandle,
    pid: u32,
    pub stdin: Option<File>,
    pub stdout: Option<File>,
    pub stderr: Option<File>,
}

impl OwnedWindowsChild {
    /// `environment` is the complete child environment, not a set of edits to ambient state.
    pub fn spawn(
        executable: &Path,
        arguments: &[OsString],
        environment: &[(OsString, OsString)],
    ) -> io::Result<Self> {
        let (application, mut command) = build_command_line(executable, arguments)?;
        let environment = environment_block(environment)?;
        let (stdin, child_in) = pipe(false)?;
        let (stdout, child_out) = pipe(true)?;
        let (stderr, child_err) = pipe(true)?;
        let handles = ProcessLaunchHandles {
            h_std_input: child_in.as_raw_handle(),
            h_std_output: child_out.as_raw_handle(),
            h_std_error: child_err.as_raw_handle(),
            inherited: vec![
                child_in.as_raw_handle(),
                child_out.as_raw_handle(),
                child_err.as_raw_handle(),
            ],
            creation_flags: EXTENDED_STARTUPINFO_PRESENT
                | CREATE_UNICODE_ENVIRONMENT
                | CREATE_NO_WINDOW,
        };
        // SAFETY: `child_in`, `child_out`, and `child_err` stay alive across `launch_contained_process`.
        let (process, job, pid) = unsafe {
            launch_contained_process(&application, &mut command, &environment, None, &handles)
        }?;
        Ok(Self {
            process,
            job,
            pid,
            stdin: Some(stdin),
            stdout: Some(stdout),
            stderr: Some(stderr),
        })
    }

    /// Spawn a contained Windows worker with a dedicated inherited IPC write pipe whose numeric
    /// handle is passed in `ipc_write_env`, while redirecting `STD_OUTPUT_HANDLE` to the
    /// diagnostic `stderr` stream so foreign stdout output (e.g. from injected DLLs or Vulkan
    /// layers) never corrupts binary IPC framing.
    pub fn spawn_ipc(
        executable: &Path,
        arguments: &[OsString],
        environment: &[(OsString, OsString)],
        current_dir: Option<&Path>,
        ipc_write_env: &str,
        diagnostics: ChildDiagnostics,
    ) -> io::Result<SpawnedWindowsIpc> {
        let (application, mut command) = build_command_line(executable, arguments)?;
        let current_dir = match current_dir {
            Some(dir) => {
                let mut encoded = wide(dir.as_os_str())?;
                encoded.push(0);
                Some(encoded)
            }
            None => None,
        };
        let (stdin, child_in) = pipe(false)?;
        let (ipc_read, child_ipc_write) = pipe(true)?;
        let environment = merge_environment(
            environment.to_vec(),
            [(
                OsString::from(ipc_write_env),
                Some(OsString::from(
                    (child_ipc_write.as_raw_handle() as usize).to_string(),
                )),
            )],
        )?;
        let environment = environment_block(&environment)?;

        let mut inherited = vec![child_in.as_raw_handle(), child_ipc_write.as_raw_handle()];
        let mut owned_child_handles: Vec<OwnedHandle> = Vec::new();
        let mut h_std_output: HANDLE = null_mut();
        let mut h_std_error: HANDLE = null_mut();
        let (stderr, creation_flags) = match diagnostics {
            ChildDiagnostics::Piped => {
                let (stderr_read, child_err) = pipe(true)?;
                let child_out = duplicate_inheritable(child_err.as_raw_handle())?;
                h_std_output = child_out.as_raw_handle();
                h_std_error = child_err.as_raw_handle();
                inherited.push(h_std_output);
                inherited.push(h_std_error);
                owned_child_handles.push(child_out);
                owned_child_handles.push(child_err);
                (
                    Some(stderr_read),
                    EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW,
                )
            }
            ChildDiagnostics::Inherited => {
                let raw_stderr = std::io::stderr().as_raw_handle();
                if !raw_stderr.is_null() && raw_stderr != INVALID_HANDLE_VALUE {
                    match duplicate_inheritable(raw_stderr) {
                        Ok(child_err) => {
                            let child_out = duplicate_inheritable(raw_stderr)?;
                            h_std_output = child_out.as_raw_handle();
                            h_std_error = child_err.as_raw_handle();
                            inherited.push(h_std_output);
                            inherited.push(h_std_error);
                            owned_child_handles.push(child_out);
                            owned_child_handles.push(child_err);
                        }
                        Err(error) if error.raw_os_error() == Some(ERROR_INVALID_HANDLE as i32) => {
                            // Detached parent without an open stderr handle.
                        }
                        Err(error) => return Err(error),
                    }
                }
                (
                    None,
                    EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                )
            }
        };

        let handles = ProcessLaunchHandles {
            h_std_input: child_in.as_raw_handle(),
            h_std_output,
            h_std_error,
            inherited,
            creation_flags,
        };
        // SAFETY: `child_in`, `child_ipc_write`, and `owned_child_handles` stay alive across
        // `launch_contained_process`, and are dropped immediately afterward so the parent retains
        // no copy of the child's write handles.
        let (process, job, pid) = unsafe {
            launch_contained_process(
                &application,
                &mut command,
                &environment,
                current_dir.as_deref(),
                &handles,
            )
        }?;
        drop(owned_child_handles);
        drop(child_ipc_write);
        drop(child_in);

        Ok(SpawnedWindowsIpc {
            process: Self {
                process,
                job,
                pid,
                stdin: None,
                stdout: None,
                stderr: None,
            },
            stdin,
            ipc_read,
            stderr,
        })
    }

    pub fn id(&self) -> u32 {
        self.pid
    }

    /// Wait without killing until the root process and every descendant in its job have exited.
    pub fn wait(&self) -> io::Result<ExitStatus> {
        // SAFETY: the retained process handle has synchronization access.
        unsafe {
            if WaitForSingleObject(self.process.as_raw_handle(), INFINITE) != WAIT_OBJECT_0 {
                return Err(io::Error::last_os_error());
            }
        }
        loop {
            if let Some(status) = self.try_retirement()? {
                return Ok(status);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    pub fn try_wait(&self) -> io::Result<Option<ExitStatus>> {
        // SAFETY: the retained process handle has synchronization and query access.
        unsafe {
            match WaitForSingleObject(self.process.as_raw_handle(), 0) {
                WAIT_TIMEOUT => Ok(None),
                WAIT_OBJECT_0 => {
                    let mut code = 0;
                    if GetExitCodeProcess(self.process.as_raw_handle(), &mut code) == 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(Some(ExitStatus::from_raw(code)))
                }
                _ => Err(io::Error::last_os_error()),
            }
        }
    }

    /// Root exit alone does not prove that a worker's descendants released their resources.
    pub fn try_retirement(&self) -> io::Result<Option<ExitStatus>> {
        let mut accounting: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION = unsafe { zeroed() };
        // SAFETY: this object retains the queried job and the output buffer has the exact API size.
        if unsafe {
            QueryInformationJobObject(
                self.job.as_raw_handle(),
                JobObjectBasicAccountingInformation,
                (&mut accounting as *mut JOBOBJECT_BASIC_ACCOUNTING_INFORMATION).cast(),
                size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>() as u32,
                null_mut(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        if accounting.ActiveProcesses == 0 {
            self.try_wait()
        } else {
            Ok(None)
        }
    }

    pub fn start_kill(&self) -> io::Result<()> {
        // SAFETY: this object retains the private job throughout termination.
        if unsafe { TerminateJobObject(self.job.as_raw_handle(), 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Kill the job and return once every process of it is gone, however long that takes, as a
    /// Unix child is waited for: an error is a kill or an observation the system refused.
    pub fn retire(&self) -> io::Result<ExitStatus> {
        self.start_kill()?;
        loop {
            if let Some(status) = self.try_retirement()? {
                return Ok(status);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};

    #[test]
    fn command_arguments_preserve_quotes_empty_values_and_trailing_slashes() {
        for (input, expected) in [
            ("", "\"\""),
            ("a b", "\"a b\""),
            ("a\"b", "\"a\\\"b\""),
            ("C:\\models\\", "\"C:\\models\\\\\""),
        ] {
            let mut output = Vec::new();
            argument(&mut output, &wide(OsStr::new(input)).unwrap());
            assert_eq!(String::from_utf16(&output).unwrap(), expected);
        }
        assert!(wide(OsStr::new("bad\0value")).is_err());
    }

    #[test]
    fn environment_uses_native_order_and_rejects_malformed_entries() {
        assert_eq!(environment_block(&[]).unwrap(), vec![0, 0]);
        let environment = [("z".into(), "模型".into()), ("A".into(), "".into())];
        assert_eq!(
            String::from_utf16(&environment_block(&environment).unwrap()).unwrap(),
            "A=\0z=模型\0\0"
        );
        for environment in [
            vec![("".into(), "x".into())],
            vec![("=".into(), "x".into())],
            vec![("=1:".into(), "x".into())],
            vec![("bad=name".into(), "x".into())],
            vec![("A".into(), "bad\0value".into())],
            vec![
                ("Path".into(), "bad\0value".into()),
                ("PATH".into(), "ok".into()),
            ],
        ] {
            assert!(environment_block(&environment).is_err());
        }
    }

    #[test]
    fn environment_collapses_case_duplicate_names_with_last_entry_wins() {
        let duplicates = [
            ("Path".into(), "C:\\Windows".into()),
            ("HTTP_PROXY".into(), "http://127.0.0.1:7890".into()),
            ("PATH".into(), "C:\\runtime;C:\\Windows".into()),
            ("http_proxy".into(), "http://127.0.0.1:7891".into()),
            ("=C:".into(), "C:\\old".into()),
            ("=c:".into(), "C:\\new".into()),
            ("Keep".into(), "value".into()),
        ];
        assert_eq!(
            String::from_utf16(&environment_block(&duplicates).unwrap()).unwrap(),
            "=c:=C:\\new\0http_proxy=http://127.0.0.1:7891\0Keep=value\0PATH=C:\\runtime;C:\\Windows\0\0"
        );
    }

    #[test]
    fn merge_environment_collapses_inherited_duplicates_and_applies_edits() {
        let merged = merge_environment(
            vec![
                ("Path".into(), "C:\\Windows".into()),
                ("PATH".into(), "C:\\runtime;C:\\Windows".into()),
                ("REMOVE".into(), "first".into()),
                ("remove".into(), "second".into()),
                ("Keep".into(), "old".into()),
            ],
            [
                ("remove".into(), None),
                ("KEEP".into(), Some("new".into())),
                ("ADDED".into(), Some("1".into())),
                ("added".into(), Some("2".into())),
            ],
        )
        .unwrap();
        assert_eq!(
            merged,
            vec![
                (OsString::from("added"), OsString::from("2")),
                (OsString::from("KEEP"), OsString::from("new")),
                (
                    OsString::from("PATH"),
                    OsString::from("C:\\runtime;C:\\Windows"),
                ),
            ]
        );
        assert_eq!(
            String::from_utf16(&environment_block(&merged).unwrap()).unwrap(),
            "added=2\0KEEP=new\0PATH=C:\\runtime;C:\\Windows\0\0"
        );
    }

    #[test]
    fn environment_preserves_and_edits_drive_directories() {
        let environment = vec![
            ("PATH".into(), "tools".into()),
            ("=C:".into(), "C:\\work".into()),
        ];
        assert_eq!(
            String::from_utf16(&environment_block(&environment).unwrap()).unwrap(),
            "=C:=C:\\work\0PATH=tools\0\0"
        );
        let merged =
            merge_environment(environment, [("=c:".into(), Some("C:\\next".into()))]).unwrap();
        assert_eq!(
            String::from_utf16(&environment_block(&merged).unwrap()).unwrap(),
            "=c:=C:\\next\0PATH=tools\0\0"
        );
    }

    #[test]
    fn environment_edits_replace_and_remove_using_windows_name_identity() {
        let merged = merge_environment(
            vec![
                ("Path".into(), "old".into()),
                ("REMOVE".into(), "value".into()),
            ],
            [
                ("PATH".into(), Some("new".into())),
                ("remove".into(), None),
                ("EMPTY".into(), Some("".into())),
            ],
        )
        .unwrap();
        assert_eq!(
            String::from_utf16(&environment_block(&merged).unwrap()).unwrap(),
            "EMPTY=\0PATH=new\0\0"
        );
    }

    #[test]
    // This fixture intentionally exits before its descendant; the test's retained job owns cleanup.
    #[allow(clippy::zombie_processes)]
    fn fixture_child() {
        match std::env::var("ICN_WINDOWS_JOB_FIXTURE").as_deref() {
            Ok("leaf") => std::thread::sleep(Duration::from_secs(60)),
            Ok("root") => {
                assert_eq!(
                    std::env::args().next_back().as_deref(),
                    Some("模型 \"quoted\" \\")
                );
                let mut input = String::new();
                std::io::stdin().read_line(&mut input).unwrap();
                assert_eq!(input, "request\n");
                let leaf = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "windows_process::tests::fixture_child",
                        "--nocapture",
                    ])
                    .env("ICN_WINDOWS_JOB_FIXTURE", "leaf")
                    .spawn()
                    .unwrap();
                println!("LEAF {}", leaf.id());
                // Root exit intentionally leaves a descendant in the inherited job.
                std::io::stdout().flush().unwrap();
            }
            _ => {}
        }
    }

    #[test]
    fn root_exit_does_not_bypass_retirement_of_its_descendant() {
        verify_descendant_cleanup(false);
    }

    #[test]
    fn dropping_the_owner_closes_its_kill_on_close_job() {
        verify_descendant_cleanup(true);
    }

    fn verify_descendant_cleanup(drop_owner: bool) {
        let environment = std::env::vars_os()
            .filter(|(key, _)| key != "ICN_WINDOWS_JOB_FIXTURE")
            .chain([(
                OsString::from("ICN_WINDOWS_JOB_FIXTURE"),
                OsString::from("root"),
            )])
            .collect::<Vec<_>>();
        // libtest's --skip accepts an arbitrary filter; it also exercises native argument quoting.
        let arguments = [
            "--exact",
            "windows_process::tests::fixture_child",
            "--nocapture",
            "--skip",
            "模型 \"quoted\" \\",
        ]
        .map(OsString::from);
        let mut child =
            OwnedWindowsChild::spawn(&std::env::current_exe().unwrap(), &arguments, &environment)
                .unwrap();
        child.stdin.take().unwrap().write_all(b"request\n").unwrap();
        let stdout = child.stdout.take().unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let line = line.unwrap();
                if let Some((_, pid)) = line.split_once("LEAF ") {
                    sender.send(pid.trim().parse::<u32>().unwrap()).unwrap();
                }
                // Keep draining the inherited pipe until retirement. Closing it here can
                // kill the leaf when libtest writes its own startup output.
            }
        });
        let pid = receiver.recv_timeout(Duration::from_secs(10)).unwrap();
        // SAFETY: observation retains this live descendant before the root/job is retired.
        let observed = unsafe {
            let handle = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
            assert!(!handle.is_null());
            OwnedHandle::from_raw_handle(handle)
        };
        let started = Instant::now();
        while child.try_wait().unwrap().is_none() {
            assert!(started.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            unsafe { WaitForSingleObject(observed.as_raw_handle(), 0) },
            WAIT_TIMEOUT
        );
        assert!(child.try_retirement().unwrap().is_none());
        if drop_owner {
            drop(child);
        } else {
            child.retire().unwrap();
        }
        assert_eq!(
            unsafe { WaitForSingleObject(observed.as_raw_handle(), 2000) },
            WAIT_OBJECT_0
        );
        reader.join().unwrap();
    }
}
