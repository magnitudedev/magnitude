//! Storage for compiled program artifacts.
//!
//! Seismic compiles rendered programs with a backend toolchain at run time.
//! A device keeps what it compiles in its [`ProgramStore`]; the device's
//! program former alone reads and writes its programs: each compile's
//! artifact under its content address, and for each entry a pointer naming
//! the artifact that holds it. Each toolchain keeps its artifacts in its own
//! namespace; the store knows no backends.
//!
//! Every device forms its programs through a [`ProgramStore`]: the store's
//! bytes ([`ArtifactStore`]) and, for every device opened with it, what is
//! being formed now. A program a device of the process is forming is waited
//! for by any other that asks for it, and then loaded, never formed twice.
//! A compile's artifact is made and stored off the path that formed it, on
//! the store's one thread, in turn with every other.
//!
//! Every process has one store, the user's ([`ProgramStore::user`]): a
//! [`DirectoryStore`] in the user's cache directory, which every process of
//! the user shares, so no process forms a program another formed (in memory
//! where the user has no cache directory). It holds
//! the programs, and the probe answers devices are opened with, which
//! eviction keeps. A device opened without naming a store forms through it;
//! a test that observes its own compiles names one of its own
//! ([`DeviceOptions::artifacts`]), in memory ([`MemoryStore`]) or in a
//! directory of its own. That store holds the device's programs only: the
//! probe answers a device opens with are the machine's, read from and kept
//! in the user's store whatever store its programs form through, so a
//! device's properties never depend on the store its opener names.

mod directory;

pub use directory::{DirectoryStore, Writing, DEFAULT_CAPACITY};
pub use seismic_io::{Eviction, Examining, Layout};

pub use seismic_native_target::{ArtifactKey, ArtifactStore, HeldFile, MemoryStore};
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Arc;

/// The store every device forms its programs through: `bytes`, where
/// artifacts and entry pointers are kept, and the formations its devices
/// have under way, so one program is formed once however many devices and
/// threads ask for it at once.
pub struct ProgramStore {
    bytes: Arc<dyn ArtifactStore>,
    /// The entry pointers formers are forming or storing now.
    state: std::sync::Mutex<Flight>,
    changed: std::sync::Condvar,
    /// Its stores under way, whichever former began them
    /// ([`ProgramStore::settle`]).
    stores: Stores,
    /// The bounded pool of threads its stores run on, off every path that
    /// formed a program ([`Claim::store`]); started by the first store, and
    /// none where no thread would start, each store then running on the
    /// former that compiled it. They end with the store.
    worker: std::sync::OnceLock<Option<std::sync::mpsc::Sender<Store>>>,
    /// Active persistence concurrency limiter so room-bounded preparation
    /// waves can cap concurrent background archive serializations.
    persistence: Arc<PersistenceConcurrency>,
}

/// Dynamic concurrency cap for background [`ProgramStore`] persistence workers.
#[derive(Default)]
struct PersistenceConcurrency {
    state: std::sync::Mutex<PersistenceState>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct PersistenceState {
    active: usize,
    /// Active RAII narrow limits (effective cap = minimum, or unbounded when empty).
    limits: Vec<usize>,
}

impl PersistenceState {
    fn limit(&self) -> usize {
        self.limits.iter().copied().min().unwrap_or(usize::MAX)
    }
}

/// RAII guard narrowing a [`ProgramStore`]'s background persistence concurrency
/// for the lifetime of the guard (matching `Workers::narrowed`).
pub struct PersistenceNarrow {
    concurrency: Arc<PersistenceConcurrency>,
    limit: usize,
}

impl Drop for PersistenceNarrow {
    fn drop(&mut self) {
        let mut state = self
            .concurrency
            .state
            .lock()
            .expect("persistence concurrency lock is never poisoned");
        if let Some(pos) = state.limits.iter().position(|&v| v == self.limit) {
            state.limits.swap_remove(pos);
        }
        self.concurrency.changed.notify_all();
    }
}

struct PersistenceSlot<'a> {
    concurrency: &'a PersistenceConcurrency,
}

impl Drop for PersistenceSlot<'_> {
    fn drop(&mut self) {
        let mut state = self
            .concurrency
            .state
            .lock()
            .expect("persistence concurrency lock is never poisoned");
        state.active = state.active.saturating_sub(1);
        self.concurrency.changed.notify_all();
    }
}

impl PersistenceConcurrency {
    fn acquire(&self) -> PersistenceSlot<'_> {
        let mut state = self
            .changed
            .wait_while(
                self.state
                    .lock()
                    .expect("persistence concurrency lock is never poisoned"),
                |s| s.active >= s.limit(),
            )
            .expect("persistence concurrency lock is never poisoned");
        state.active += 1;
        PersistenceSlot { concurrency: self }
    }
}

/// One store a [`ProgramStore`]'s thread runs.
type Store = Box<dyn FnOnce() + Send>;

/// What a [`ProgramStore`] has in flight, by entry pointer key: a content
/// address that covers its toolchain's namespace, so keys of different
/// toolchains never meet.
#[derive(Default)]
struct Flight {
    /// Entries a former is forming: another former that misses one waits
    /// for it ([`ProgramStore::claim`]).
    forming: std::collections::HashSet<ArtifactKey>,
    /// Entries formed whose artifact is being made and stored, off the
    /// path that formed them ([`Claim::store`]): another former waits for
    /// it and loads it ([`Claim::settled`]).
    storing: std::collections::HashSet<ArtifactKey>,
    /// How many stores of each entry have ended in this process
    /// ([`ProgramStore::stored`]).
    stored: std::collections::HashMap<ArtifactKey, u64>,
}

/// A count of stores under way, which can be waited out: a store's
/// ([`ProgramStore::settle`]) and each former's own.
#[derive(Default)]
pub(crate) struct Stores {
    counted: std::sync::Mutex<Counted>,
    ended: std::sync::Condvar,
}

/// What a [`Stores`] counts.
#[derive(Default)]
struct Counted {
    under_way: usize,
    /// Why the first store counted here that panicked did: what it held is
    /// not stored, so no wait for it succeeds.
    panicked: Option<String>,
}

impl Stores {
    fn counted(&self) -> std::sync::MutexGuard<'_, Counted> {
        self.counted.lock().expect("no store panics counting")
    }

    fn begin(&self) {
        self.counted().under_way += 1;
    }

    /// A store ended, having panicked for `panicked` if it did.
    fn end(&self, panicked: Option<&str>) {
        let mut counted = self.counted();
        counted.under_way -= 1;
        if counted.panicked.is_none() {
            counted.panicked = panicked.map(str::to_owned);
        }
        if counted.under_way == 0 {
            self.ended.notify_all();
        }
    }

    /// Wait until no store counted here is under way. A store that panicked
    /// is that panic again here: what it held is not stored.
    pub(crate) fn settle(&self) {
        let counted = self.ended.wait_while(self.counted(), |counted| counted.under_way > 0).expect("no store panics counting");
        let panicked = counted.panicked.clone();
        drop(counted);
        if let Some(panicked) = panicked {
            panic!("a program store's store panicked, so what it held is not stored: {panicked}");
        }
    }
}

impl ProgramStore {
    /// A store keeping its bytes in `bytes`.
    pub fn new(bytes: Arc<dyn ArtifactStore>) -> Self {
        Self {
            bytes,
            state: Default::default(),
            changed: std::sync::Condvar::new(),
            stores: Stores::default(),
            worker: std::sync::OnceLock::new(),
            persistence: Arc::new(PersistenceConcurrency::default()),
        }
    }

    /// Narrow concurrent background artifact persistence to at most
    /// `max_concurrent.max(1)` active workers until the returned guard drops.
    pub fn narrow_persistence(&self, max_concurrent: usize) -> PersistenceNarrow {
        let limit = max_concurrent.max(1);
        let mut state = self
            .persistence
            .state
            .lock()
            .expect("persistence concurrency lock is never poisoned");
        state.limits.push(limit);
        drop(state);
        PersistenceNarrow {
            concurrency: Arc::clone(&self.persistence),
            limit,
        }
    }

    /// The user's store, the one store of the process, opened once: a
    /// directory store of [`DEFAULT_CAPACITY`] under `seismic/programs` in
    /// the user's cache directory ([`cache_directory`]), which every
    /// process of the user shares. A device opened without naming a store
    /// forms through it. Where the user has no cache directory, or it
    /// refuses the store, the same one store keeps its bytes in memory
    /// ([`user_store`]).
    pub fn user() -> Arc<Self> {
        USER.0.clone()
    }

    /// How many stores of the entry pointer `key` have ended in this
    /// process: a miss read of it holds while the count is unchanged.
    pub(crate) fn stored(&self, key: &ArtifactKey) -> u64 {
        self.flight().stored.get(key).copied().unwrap_or(0)
    }

    fn flight(&self) -> std::sync::MutexGuard<'_, Flight> {
        self.state.lock().expect("no former panics holding the store's flight")
    }

    fn wait_while(&self, mut until: impl FnMut(&Flight) -> bool) -> std::sync::MutexGuard<'_, Flight> {
        self.changed
            .wait_while(self.flight(), |flight| until(flight))
            .expect("no former panics holding the store's flight")
    }

    /// Whether a former is forming or storing the entry pointer `key` now:
    /// forming it here would wait for it and load it, compiling nothing.
    #[cfg(test)]
    pub(crate) fn in_flight(&self, key: &ArtifactKey) -> bool {
        let flight = self.flight();
        flight.forming.contains(key) || flight.storing.contains(key)
    }

    /// Claim the forming of the entry pointers `keys`: once no other former
    /// is forming any of them, all of them at once, so no claim waits while
    /// holding another. What returns is the claim, released when dropped;
    /// whether a waited-for key is now held is the caller's to read again,
    /// once what is still being stored of it is ([`Claim::settled`]).
    pub(crate) fn claim(self: &Arc<Self>, keys: &[ArtifactKey]) -> Claim {
        let mut flight = self.wait_while(|flight| keys.iter().any(|key| flight.forming.contains(key)));
        flight.forming.extend(keys.iter().cloned());
        Claim { store: self.clone(), keys: keys.to_vec() }
    }

    /// Wait until every store under way has ended: every program the
    /// store's devices compiled is then kept, for a later process to load.
    /// A device's former waits for its own stores when it drops; a process
    /// that ends without dropping its devices settles first, or leaves its
    /// last programs for a later process to compile again. A store that
    /// panicked panics here again, as at every wait for it.
    pub fn settle(&self) {
        self.stores.settle();
    }

    /// Run `store` on the store's worker pool, off the path that formed the
    /// program. Up to 4 workers serialize and persist artifacts in parallel
    /// so heavy archive serialization (e.g. Metal `MTLBinaryArchive`) does
    /// not queue on a single thread during cold compilation.
    fn run(&self, store: Store) {
        const MAX_STORE_WORKERS: usize = 4;
        let worker = self.worker.get_or_init(|| {
            let count = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, MAX_STORE_WORKERS);
            let (sender, receiver) = std::sync::mpsc::channel::<Store>();
            let receiver = Arc::new(std::sync::Mutex::new(receiver));
            let mut started = 0usize;
            for _ in 0..count {
                let receiver = Arc::clone(&receiver);
                let persistence = Arc::clone(&self.persistence);
                match seismic_threads::spawn("seismic-store", move || loop {
                    let next = receiver
                        .lock()
                        .expect("program store queue lock is never poisoned")
                        .recv();
                    match next {
                        Ok(store) => {
                            let _slot = persistence.acquire();
                            store();
                        }
                        Err(_) => break,
                    }
                }) {
                    Ok(_) => started += 1,
                    Err(error) => {
                        if started == 0 {
                            tracing::warn!("the program store's threads do not start ({error}): each store runs on the former that compiled it");
                        }
                        break;
                    }
                }
            }
            (started > 0).then_some(sender)
        });
        match worker {
            Some(worker) => worker.send(store).expect("the program store's threads live as long as the store: no store unwinds them"),
            None => store(),
        }
    }
}

/// The user's store ([`ProgramStore::user`]), and the directory store in
/// the user's cache directory that keeps its bytes, none where they are
/// held in memory.
static USER: std::sync::LazyLock<(Arc<ProgramStore>, Option<Arc<DirectoryStore>>)> =
    std::sync::LazyLock::new(|| user_store(cache_directory(&Process)));

/// The directory store that keeps the user's store on disk, none where it
/// is kept in memory.
pub(crate) fn user_on_disk() -> Option<&'static DirectoryStore> {
    USER.1.as_deref()
}

/// The user's store kept under `seismic/programs` in `cache`, with that
/// directory store; where there is no `cache`, or the directory does not
/// open (refused, read-only, a full disk), kept in memory, with none. In
/// memory, every claim, wait and count works as on disk and each program
/// forms once in the process, and every process forms its programs again.
fn user_store(cache: Option<PathBuf>) -> (Arc<ProgramStore>, Option<Arc<DirectoryStore>>) {
    let directory = cache.and_then(|cache| {
        let root = cache.join("seismic").join("programs");
        DirectoryStore::open(root.clone(), DEFAULT_CAPACITY, directory::programs)
            .inspect_err(|error| {
                tracing::error!(
                    "the user's program store {} does not open: {error}: the programs this process forms are kept in its memory alone, so every process compiles them again until the store opens",
                    root.display()
                )
            })
            .ok()
            .map(Arc::new)
    });
    match directory {
        Some(directory) => (Arc::new(ProgramStore::new(directory.clone())), Some(directory)),
        None => (Arc::new(ProgramStore::new(Arc::new(MemoryStore::default()))), None),
    }
}

/// The user's cache directory, from its sources in order, each answering
/// with an absolute path or not at all (an unset, empty or relative
/// variable is no answer, as the XDG base directory specification has it):
/// - macOS: `XDG_CACHE_HOME`, `$HOME/Library/Caches`, then the account's
///   home's `Library/Caches` ([`Environment::account_home`]).
/// - Linux and every other Unix: `XDG_CACHE_HOME`, `$HOME/.cache`, then
///   the account's home's `.cache`.
/// - Windows, which sets no `HOME`: the profile's local application data
///   ([`Environment::local_app_data`]), then `LOCALAPPDATA`.
///
/// None where no source answers: the store is then kept in memory
/// ([`user_store`]).
fn cache_directory(environment: &impl Environment) -> Option<PathBuf> {
    let var = |name: &str| environment.var(name).map(PathBuf::from).filter(|path| path.is_absolute());
    #[cfg(unix)]
    {
        let caches = if cfg!(target_os = "macos") { "Library/Caches" } else { ".cache" };
        var("XDG_CACHE_HOME")
            .or_else(|| var("HOME").map(|home| home.join(caches)))
            .or_else(|| environment.account_home().filter(|home| home.is_absolute()).map(|home| home.join(caches)))
    }
    #[cfg(windows)]
    {
        environment.local_app_data().filter(|path| path.is_absolute()).or_else(|| var("LOCALAPPDATA"))
    }
}

/// What the user's cache directory is read from ([`cache_directory`]).
trait Environment {
    /// The environment variable `name`.
    fn var(&self, name: &str) -> Option<OsString>;
    /// The home directory of the account this process runs as:
    /// `getpwuid_r(getuid())`'s `pw_dir`, read apart from the environment.
    #[cfg(unix)]
    fn account_home(&self) -> Option<PathBuf>;
    /// `SHGetKnownFolderPath(FOLDERID_LocalAppData)`: the local application
    /// data of the profile of this process's token, read apart from the
    /// environment.
    #[cfg(windows)]
    fn local_app_data(&self) -> Option<PathBuf>;
}

/// This process's environment and account.
struct Process;

impl Environment for Process {
    fn var(&self, name: &str) -> Option<OsString> {
        std::env::var_os(name)
    }

    /// None where the account has no entry (`ENOENT`, `ESRCH`, `EBADF`,
    /// `EPERM`, POSIX's "not found") or the account database is refused
    /// (`EACCES`).
    ///
    /// # Panics
    /// Where the account database fails in any other way.
    #[cfg(unix)]
    fn account_home(&self) -> Option<PathBuf> {
        use std::os::unix::ffi::OsStrExt;
        let mut buffer = vec![0 as libc::c_char; 1024];
        loop {
            // SAFETY: `getpwuid_r` fills `entry`, whose strings point into
            // `buffer`, read before either is dropped.
            let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
            let mut found: *mut libc::passwd = std::ptr::null_mut();
            let status = unsafe { libc::getpwuid_r(libc::getuid(), &mut entry, buffer.as_mut_ptr(), buffer.len(), &mut found) };
            match status {
                0 if found.is_null() || entry.pw_dir.is_null() => return None,
                0 => {
                    let home = unsafe { std::ffi::CStr::from_ptr(entry.pw_dir) };
                    return Some(PathBuf::from(std::ffi::OsStr::from_bytes(home.to_bytes())));
                }
                libc::ERANGE => buffer.resize(buffer.len() * 2, 0),
                libc::EINTR => {}
                libc::ENOENT | libc::ESRCH | libc::EBADF | libc::EPERM | libc::EACCES => return None,
                code => panic!("invariant violated: getpwuid_r: {}", std::io::Error::from_raw_os_error(code)),
            }
        }
    }

    /// None where the call fails: its failures are the folder having no
    /// path for this token (one whose profile is not loaded).
    #[cfg(windows)]
    fn local_app_data(&self) -> Option<PathBuf> {
        use std::os::windows::ffi::OsStringExt;
        use windows_sys::Win32::System::Com::CoTaskMemFree;
        use windows_sys::Win32::UI::Shell::{FOLDERID_LocalAppData, SHGetKnownFolderPath, KF_FLAG_DEFAULT};
        let mut path: windows_sys::core::PWSTR = std::ptr::null_mut();
        // SAFETY: the path the call allocates, NUL-terminated where it
        // succeeds, is read and then freed whatever it returned.
        let result = unsafe { SHGetKnownFolderPath(&FOLDERID_LocalAppData, KF_FLAG_DEFAULT as u32, std::ptr::null_mut(), &mut path) };
        let found = (result >= 0).then(|| {
            let length = (0usize..).take_while(|&at| unsafe { *path.add(at) } != 0).count();
            PathBuf::from(OsString::from_wide(unsafe { std::slice::from_raw_parts(path, length) }))
        });
        unsafe { CoTaskMemFree(path.cast_const().cast()) };
        found
    }
}

/// A former's claim on the formations it forms ([`ProgramStore::claim`]).
pub(crate) struct Claim {
    store: Arc<ProgramStore>,
    keys: Vec<ArtifactKey>,
}

impl Claim {
    /// Wait until no other former is storing a claimed key: what it stores
    /// is then read like anything else the store keeps.
    pub(crate) fn settled(&self) {
        let keys = &self.keys;
        drop(self.store.wait_while(|flight| keys.iter().any(|key| flight.storing.contains(key))));
    }

    /// Release the claim, and store what `keys` of it were formed of by
    /// running `store` on the store's thread, off the path that formed
    /// them, counted in `former`'s stores and the store's: until it has
    /// run, another former that misses one of `keys` waits for it and then
    /// loads it.
    pub(crate) fn store(self, keys: &[ArtifactKey], former: &Arc<Stores>, store: impl FnOnce() + Send + 'static) {
        let storing = self.keys.iter().filter(|key| keys.contains(key)).cloned().collect::<Vec<_>>();
        let program_store = self.store.clone();
        program_store.flight().storing.extend(storing.iter().cloned());
        program_store.stores.begin();
        former.begin();
        // The claim's drop releases its forming keys; those stored stay
        // in flight until the store ends.
        drop(self);
        let mut stored = Stored { store: program_store.clone(), keys: storing, former: former.clone(), panicked: None };
        // A store's panic ends as one on the former that compiled it would.
        let former_thread = seismic_threads::Submitter::here();
        program_store.run(Box::new(move || {
            // A store's panic it unwinds from ends the store, not the
            // thread: it is carried to every wait for it ([`Stores::settle`]).
            if let Err(panic) = former_thread.run(store) {
                stored.panicked = Some(panic.message().to_owned());
            }
        }));
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut flight = self.store.flight();
        for key in &self.keys {
            flight.forming.remove(key);
        }
        drop(flight);
        self.store.changed.notify_all();
    }
}

/// A store under way ([`Claim::store`]): when it ends, however it ends, its
/// keys leave the flight, counted as stored, and its counts end, with its
/// panic where it panicked.
struct Stored {
    store: Arc<ProgramStore>,
    keys: Vec<ArtifactKey>,
    former: Arc<Stores>,
    panicked: Option<String>,
}

impl Drop for Stored {
    fn drop(&mut self) {
        let mut flight = self.store.flight();
        for key in self.keys.drain(..) {
            flight.storing.remove(&key);
            let revision = flight.stored.entry(key).or_default();
            *revision = revision.checked_add(1).expect("stored artifact revision exhausted");
        }
        drop(flight);
        self.store.changed.notify_all();
        self.former.end(self.panicked.as_deref());
        self.store.stores.end(self.panicked.as_deref());
    }
}

impl std::fmt::Debug for ProgramStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProgramStore").finish_non_exhaustive()
    }
}

/// Its bytes: what the device's program formers keep their artifacts and
/// entry pointers in, and what probe code reads and keeps its answers in.
impl ArtifactStore for ProgramStore {
    fn get(&self, namespace: &str, key: &ArtifactKey) -> Option<Vec<u8>> {
        self.bytes.get(namespace, key)
    }

    fn contains(&self, namespace: &str, key: &ArtifactKey) -> bool {
        self.bytes.contains(namespace, key)
    }

    fn held(&self, namespace: &str, key: &ArtifactKey) -> Option<(Vec<u8>, HeldFile)> {
        self.bytes.held(namespace, key)
    }

    fn put(&self, namespace: &str, key: &ArtifactKey, bytes: &[u8]) {
        self.bytes.put(namespace, key, bytes);
    }
}

/// How a device is opened.
#[derive(Clone, Default)]
pub struct DeviceOptions {
    /// The store the device forms its programs through (its probe answers
    /// are always the user store's); none names the user's, the one store of the process
    /// ([`ProgramStore::user`]), and shares an open device whatever store
    /// it was opened with. A test that observes its own compiles names one
    /// of its own.
    pub artifacts: Option<Arc<ProgramStore>>,
    /// What its recorded graphs hold, as records hold it. Without one its
    /// backend measures it on opening, once a process.
    pub graph_cost: Option<seismic_native_target::graph_cost::GraphCost>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An environment of the variables `vars` and the account's own
    /// directory `account` (its home on Unix, its local application data
    /// on Windows).
    struct Given {
        vars: Vec<(&'static str, &'static str)>,
        account: Option<&'static str>,
    }

    impl Environment for Given {
        fn var(&self, name: &str) -> Option<OsString> {
            self.vars.iter().find(|(var, _)| *var == name).map(|(_, value)| OsString::from(value))
        }

        #[cfg(unix)]
        fn account_home(&self) -> Option<PathBuf> {
            self.account.map(PathBuf::from)
        }

        #[cfg(windows)]
        fn local_app_data(&self) -> Option<PathBuf> {
            self.account.map(PathBuf::from)
        }
    }

    fn cache(vars: &[(&'static str, &'static str)], account: Option<&'static str>) -> Option<PathBuf> {
        cache_directory(&Given { vars: vars.to_vec(), account })
    }

    /// Unix: `XDG_CACHE_HOME`, then `$HOME`'s caches, then the account's
    /// home's; an empty or relative variable is no answer.
    #[test]
    #[cfg(unix)]
    fn the_unix_cache_is_xdg_then_home_then_the_account() {
        let caches = if cfg!(target_os = "macos") { "Library/Caches" } else { ".cache" };
        let home = [("HOME", "/home/a")];
        assert_eq!(cache(&[("XDG_CACHE_HOME", "/xdg"), home[0]], Some("/account")), Some(PathBuf::from("/xdg")));
        assert_eq!(cache(&[("XDG_CACHE_HOME", "relative"), home[0]], None), Some(PathBuf::from("/home/a").join(caches)));
        assert_eq!(cache(&[("XDG_CACHE_HOME", ""), ("HOME", "")], Some("/account")), Some(PathBuf::from("/account").join(caches)));
        assert_eq!(cache(&[], None), None);
    }

    /// Windows: the profile's local application data, then `LOCALAPPDATA`.
    #[test]
    #[cfg(windows)]
    fn the_windows_cache_is_the_profile_then_localappdata() {
        let local = [("LOCALAPPDATA", r"D:\env\Local")];
        assert_eq!(cache(&local, Some(r"C:\Users\a\AppData\Local")), Some(PathBuf::from(r"C:\Users\a\AppData\Local")));
        assert_eq!(cache(&local, None), Some(PathBuf::from(r"D:\env\Local")));
        assert_eq!(cache(&[("XDG_CACHE_HOME", r"C:\xdg"), ("HOME", r"C:\home")], None), None);
    }

    /// With no cache directory anywhere, the user's store is kept in
    /// memory.
    #[test]
    fn without_a_cache_directory_the_store_is_in_memory() {
        let (store, on_disk) = user_store(None);
        assert!(on_disk.is_none());
        let key = ArtifactKey::of(&[b"programs".as_slice()]);
        store.put("ns", &key, b"bytes");
        assert_eq!(store.get("ns", &key).as_deref(), Some(&b"bytes"[..]));
    }
}
