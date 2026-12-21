//! Where the engine serves its routes, the one owner of its listener: a TCP
//! address (`--host`, `--port`), or a Unix domain socket at a path
//! (`--unix-socket`) with no TCP listener at all. On a phone any app may bind
//! a loopback port and pose as the engine, so an app serves it through a
//! socket in its own private files: the socket file is its user's alone
//! (mode 0600), replaces only a stale socket of the same user, and is
//! removed when the process stops.
//!
//! Unix domain sockets are served on Unix systems alone; elsewhere
//! [`Endpoint::unix`] refuses the flag.

use axum::Router;
use std::path::PathBuf;

/// Where to serve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Endpoint {
    Tcp { host: String, port: u16 },
    #[cfg(unix)]
    Unix(PathBuf),
}

impl Endpoint {
    /// The endpoint of a Unix domain socket at `path`.
    #[cfg(unix)]
    pub(crate) fn unix(path: PathBuf) -> Result<Self, String> {
        Ok(Self::Unix(path))
    }

    #[cfg(not(unix))]
    pub(crate) fn unix(_path: PathBuf) -> Result<Self, String> {
        Err("--unix-socket: Unix domain sockets are served on Unix systems alone; use --host and --port".to_owned())
    }

    /// Listen at the endpoint. Within a Tokio runtime.
    pub(crate) async fn bind(&self) -> Result<Listener, String> {
        match self {
            Self::Tcp { host, port } => tokio::net::TcpListener::bind((host.as_str(), *port))
                .await
                .map(Listener::Tcp)
                .map_err(|error| format!("binding {host}:{port}: {error}")),
            #[cfg(unix)]
            Self::Unix(path) => unix::bind(path).map(|(listener, file)| Listener::Unix(listener, file)),
        }
    }
}

/// A bound endpoint.
pub(crate) enum Listener {
    Tcp(tokio::net::TcpListener),
    #[cfg(unix)]
    Unix(tokio::net::UnixListener, unix::SocketFile),
}

impl Listener {
    /// Where a client reaches the routes: `http://ADDRESS` or `unix:PATH`.
    pub(crate) fn reached_at(&self) -> Result<String, String> {
        match self {
            Self::Tcp(listener) => listener
                .local_addr()
                .map(|address| format!("http://{address}"))
                .map_err(|error| format!("reading bound listener address: {error}")),
            #[cfg(unix)]
            Self::Unix(_, file) => Ok(format!("unix:{}", file.path().display())),
        }
    }

    /// Serve `app` until the process ends. A socket's file goes with it: a
    /// termination signal (SIGTERM, SIGINT) ends the process, as it would
    /// unhandled, once its socket file is removed.
    pub(crate) async fn serve(self, app: Router) -> Result<(), String> {
        match self {
            Self::Tcp(listener) => axum::serve(listener, app).await.map_err(|error| error.to_string()),
            #[cfg(unix)]
            Self::Unix(listener, file) => {
                let terminated = std::pin::pin!(unix::terminated()?);
                let served = std::pin::pin!(std::future::IntoFuture::into_future(axum::serve(listener, app)));
                match futures_util::future::select(served, terminated).await {
                    futures_util::future::Either::Left((served, _)) => served.map_err(|error| error.to_string()),
                    futures_util::future::Either::Right(((), _)) => {
                        drop(file);
                        std::process::exit(0)
                    }
                }
            }
        }
    }
}

#[cfg(unix)]
mod unix {
    use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _, PermissionsExt as _};
    use std::path::{Path, PathBuf};

    /// The socket's file, removed when it drops.
    pub(crate) struct SocketFile(PathBuf);

    impl SocketFile {
        pub(crate) fn path(&self) -> &Path {
            &self.0
        }

        /// The file moved to `to`, replacing what is there; removed where
        /// it does not move.
        fn moved_to(mut self, to: &Path) -> std::io::Result<Self> {
            std::fs::rename(&self.0, to)?;
            self.0 = to.to_owned();
            Ok(self)
        }
    }

    impl Drop for SocketFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A listener at `path`, whose file only this user may connect through
    /// (mode 0600). It is bound under a name of its own beside `path` and
    /// made the user's alone before it takes `path`, so no other user
    /// connects meanwhile; it takes `path` from a stale socket of this
    /// user's, and from nothing else.
    pub(super) fn bind(path: &Path) -> Result<(tokio::net::UnixListener, SocketFile), String> {
        let shown = path.display();
        match std::fs::symlink_metadata(path) {
            // SAFETY: no arguments; reads the process's effective user.
            Ok(found) if found.file_type().is_socket() && found.uid() == unsafe { libc::geteuid() } => {}
            Ok(_) => return Err(format!("--unix-socket {shown}: refusing to replace what is not a socket of this user")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(format!("--unix-socket {shown}: {error}")),
        }
        let name = path
            .file_name()
            .ok_or_else(|| format!("--unix-socket {shown}: names no file"))?
            .to_string_lossy();
        let staged = path.with_file_name(format!(".{name}.{}", std::process::id()));
        let listener = std::os::unix::net::UnixListener::bind(&staged)
            .map_err(|error| format!("--unix-socket {}: binding: {error}", staged.display()))?;
        // Its file is this process's from here, removed wherever it fails.
        let staged = SocketFile(staged);
        std::fs::set_permissions(staged.path(), std::fs::Permissions::from_mode(0o600))
            .map_err(|error| format!("--unix-socket {}: {error}", staged.path().display()))?;
        let file = staged.moved_to(path).map_err(|error| format!("--unix-socket {shown}: {error}"))?;
        listener.set_nonblocking(true).map_err(|error| format!("--unix-socket {shown}: {error}"))?;
        let listener = tokio::net::UnixListener::from_std(listener).map_err(|error| format!("--unix-socket {shown}: {error}"))?;
        Ok((listener, file))
    }

    /// The first termination signal (SIGTERM, SIGINT) the process takes
    /// from now on.
    pub(super) fn terminated() -> Result<impl std::future::Future<Output = ()>, String> {
        use tokio::signal::unix::{SignalKind, signal};
        let mut terminate = signal(SignalKind::terminate()).map_err(|error| format!("handling SIGTERM: {error}"))?;
        let mut interrupt = signal(SignalKind::interrupt()).map_err(|error| format!("handling SIGINT: {error}"))?;
        Ok(async move {
            let terminate = std::pin::pin!(terminate.recv());
            let interrupt = std::pin::pin!(interrupt.recv());
            futures_util::future::select(terminate, interrupt).await;
        })
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use axum::routing::get;
    use std::io::{Read as _, Write as _};
    use std::os::unix::fs::{FileTypeExt as _, PermissionsExt as _};

    fn scratch(name: &str) -> PathBuf {
        let directory = std::env::temp_dir().join(format!("magnitude-engine-endpoint-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    /// A request over the socket answers; the socket file is the user's
    /// alone, replaces a stale socket of the user's, and goes when the
    /// listener does; the process opens no TCP listener for it.
    #[test]
    fn a_unix_socket_serves_the_routes_and_no_tcp_port() {
        let directory = scratch("serves");
        let path = directory.join("engine.sock");
        // A stale socket of this user's: bound, its listener gone.
        drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
        let listener = runtime.block_on(Endpoint::unix(path.clone()).unwrap().bind()).unwrap();
        let metadata = std::fs::symlink_metadata(&path).unwrap();
        assert!(metadata.file_type().is_socket());
        assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
        assert_eq!(listener.reached_at().unwrap(), format!("unix:{}", path.display()));
        let app = Router::new().route("/health", get(|| async { "ok" }));
        let Listener::Unix(unix, file) = listener else { unreachable!("a Unix endpoint binds a Unix listener") };
        let server = runtime.spawn(async move { axum::serve(unix, app).await });
        let mut stream = std::os::unix::net::UnixStream::connect(&path).unwrap();
        stream.write_all(b"GET /health HTTP/1.1\r\nHost: engine\r\nConnection: close\r\n\r\n").unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(response.ends_with("ok"), "{response}");
        #[cfg(linux_kernel)]
        assert_eq!(listening_tcp_sockets(), 0, "serving a Unix socket opens no TCP listener");
        server.abort();
        drop(file);
        assert!(!path.exists(), "the socket file goes with its listener");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// What is not a socket, or not this user's, is never replaced.
    #[test]
    fn a_unix_socket_replaces_nothing_but_a_stale_socket() {
        let directory = scratch("refuses");
        let path = directory.join("engine.sock");
        std::fs::write(&path, b"not a socket").unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let refused = runtime.block_on(Endpoint::unix(path.clone()).unwrap().bind()).err().unwrap();
        assert!(refused.contains("refusing to replace"), "{refused}");
        assert_eq!(std::fs::read(&path).unwrap(), b"not a socket");
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1, "no stage is left");
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// The TCP sockets this process listens on (`/proc/net/tcp{,6}` entries
    /// in state LISTEN whose inode is one of its descriptors').
    #[cfg(linux_kernel)]
    fn listening_tcp_sockets() -> usize {
        let descriptors: std::collections::BTreeSet<String> = std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(|entry| std::fs::read_link(entry.ok()?.path()).ok())
            .filter_map(|target| {
                let target = target.to_string_lossy().into_owned();
                Some(target.strip_prefix("socket:[")?.strip_suffix(']')?.to_owned())
            })
            .collect();
        ["/proc/net/tcp", "/proc/net/tcp6"]
            .iter()
            .filter_map(|table| std::fs::read_to_string(table).ok())
            .flat_map(|table| table.lines().skip(1).map(str::to_owned).collect::<Vec<_>>())
            .filter(|line| {
                let fields: Vec<&str> = line.split_whitespace().collect();
                fields.get(3) == Some(&"0A") && fields.get(9).is_some_and(|inode| descriptors.contains(*inode))
            })
            .count()
    }
}
