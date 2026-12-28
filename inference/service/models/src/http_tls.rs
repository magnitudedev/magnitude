//! Extra CA certificate loading for enterprise TLS-intercepting proxies.
//!
//! `reqwest` with `rustls` already uses `rustls-platform-verifier` by default, which trusts the
//! Windows Root Store (CryptoAPI), macOS Keychain (`SecTrust`), and Linux system certs (including
//! `SSL_CERT_FILE`/`SSL_CERT_DIR` via `rustls-native-certs`). On Windows and macOS, however,
//! `rustls-platform-verifier` does not inspect `SSL_CERT_FILE` or `NODE_EXTRA_CA_CERTS`. Loading
//! those PEM bundles and passing them to `add_root_certificate` triggers
//! `Verifier::new_with_extra_roots`, which verifies against the OS root store first and falls back
//! to these extra roots additively.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const EXTRA_CA_ENV_VARS: [&str; 2] = ["SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS"];

fn load_pem_bundle(path: &Path) -> Vec<reqwest::Certificate> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "could not read extra CA certificate file; continuing with system trust store",
            );
            return Vec::new();
        }
    };
    match reqwest::Certificate::from_pem_bundle(&bytes) {
        Ok(certs) => certs,
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "could not parse extra CA certificate PEM bundle; continuing with system trust store",
            );
            Vec::new()
        }
    }
}

pub(crate) fn extra_ca_certificates_from_paths(
    paths: impl IntoIterator<Item = PathBuf>,
) -> Vec<reqwest::Certificate> {
    let mut seen = BTreeSet::new();
    let mut certs = Vec::new();
    for path in paths {
        if path.as_os_str().is_empty() || !seen.insert(path.clone()) {
            continue;
        }
        certs.extend(load_pem_bundle(&path));
    }
    certs
}

/// Loads additive root CA certificates configured via `SSL_CERT_FILE` or `NODE_EXTRA_CA_CERTS`.
pub fn extra_ca_certificates_from_env() -> Vec<reqwest::Certificate> {
    let paths = EXTRA_CA_ENV_VARS.into_iter().filter_map(|key| {
        let value = std::env::var_os(key)?;
        if value.is_empty() {
            None
        } else {
            Some(PathBuf::from(value))
        }
    });
    extra_ca_certificates_from_paths(paths)
}

/// Applies any `SSL_CERT_FILE` / `NODE_EXTRA_CA_CERTS` certificates additively to an async
/// `reqwest::ClientBuilder`.
pub fn with_extra_ca_certificates(mut builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    for cert in extra_ca_certificates_from_env() {
        builder = builder.add_root_certificate(cert);
    }
    builder
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_CA_PEM: &str = "\
-----BEGIN CERTIFICATE-----
MIIBJjCBzgIJAOHxbWTgBhhWMAoGCCqGSM49BAMCMBwxGjAYBgNVBAMMEU1hZ25p
dHVkZSBUZXN0IENBMB4XDTI2MTIxMDAzMDAwMloXDTM2MTIwNzAzMDAwMlowHDEa
MBgGA1UEAwwRTWFnbml0dWRlIFRlc3QgQ0EwWTATBgcqhkjOPQIBBggqhkjOPQMB
BwNCAARXRY1e0KFpo1spplfud/nyD7eqJju+FzlU8hWBI4TQ7IzY74DOJTFx3s5x
wjfx0xVdOr/p7lU8dPeuQGqBNFCyMAoGCCqGSM49BAMCA0cAMEQCIC7oVrqsngiC
HD9Ov36oWK4F2GMnf1qHOBYDXgtEt2pfAiB5CGhnOTQpYwEgaQl3x1Gml8zQfNfR
OveNEX4V31m11A==
-----END CERTIFICATE-----
";

    #[test]
    fn loads_pem_bundles_deduplicates_paths_and_ignores_invalid_entries() {
        let dir = tempfile::tempdir().expect("tempdir");
        let single_path = dir.path().join("single.pem");
        let bundle_path = dir.path().join("bundle.pem");
        let invalid_path = dir.path().join("invalid.pem");
        let missing_path = dir.path().join("missing.pem");

        std::fs::write(&single_path, TEST_CA_PEM).expect("write single");
        std::fs::write(&bundle_path, format!("{TEST_CA_PEM}\n{TEST_CA_PEM}")).expect("write bundle");
        std::fs::write(&invalid_path, b"not a pem certificate").expect("write invalid");

        let single = extra_ca_certificates_from_paths([single_path.clone(), single_path.clone()]);
        assert_eq!(single.len(), 1, "duplicate paths should be loaded once");

        let combined = extra_ca_certificates_from_paths([
            PathBuf::new(),
            single_path,
            bundle_path,
            invalid_path,
            missing_path,
        ]);
        assert_eq!(combined.len(), 3, "valid PEM certs should load while invalid/missing files are skipped");

        let mut builder = reqwest::Client::builder();
        for cert in combined {
            builder = builder.add_root_certificate(cert);
        }
        builder.build().expect("reqwest client with extra root certificates");
    }
}
