//! The operating-system families the engine's code is written against, as
//! `cfg` names: the one place a family's members are listed. A crate whose
//! code calls the OS by family declares them from its build script
//! (`fn main() { seismic_os::declare() }`, with this crate a build
//! dependency) and writes `#[cfg(linux_kernel)]` where it would otherwise
//! list the family's members at each use.
//!
//! - `linux_kernel`: the Linux kernel, which Linux distributions and Android
//!   share. Its interfaces (`/proc`, `/sys`, `sched_setaffinity`,
//!   `madvise`, `posix_fadvise`, `O_DIRECT`, `memfd_create`, `prctl`) are
//!   the same on both. What Android's application sandbox refuses
//!   (`io_uring`, NUMA memory policy: its seccomp filter ends the process
//!   at the call) and what belongs to the systems Linux distributions run
//!   (glibc, desktop GPU drivers, NUMA servers) stay `target_os = "linux"`.
//!
//! Cargo reads no build script's `cfg` in a manifest: a
//! `[target.'cfg(..)'.dependencies]` table names its targets itself.

/// The target operating systems that run the Linux kernel.
const LINUX_KERNEL: [&str; 2] = ["linux", "android"];

/// Declare every family to the compiler, and set those the target is in.
/// Run from a build script, where Cargo states the target's operating system
/// (`CARGO_CFG_TARGET_OS`).
///
/// # Panics
/// Outside a build script, where Cargo states no target.
pub fn declare() {
    println!("cargo::rustc-check-cfg=cfg(linux_kernel)");
    let target = std::env::var("CARGO_CFG_TARGET_OS")
        .expect("invariant violated: a build script runs with CARGO_CFG_TARGET_OS set");
    if linux_kernel(&target) {
        println!("cargo::rustc-cfg=linux_kernel");
    }
}

/// Whether `target_os` runs the Linux kernel.
fn linux_kernel(target_os: &str) -> bool {
    LINUX_KERNEL.contains(&target_os)
}

#[cfg(test)]
mod tests {
    #[test]
    fn linux_and_android_run_the_linux_kernel_and_no_other_system_does() {
        for system in ["linux", "android"] {
            assert!(super::linux_kernel(system), "{system}");
        }
        for system in ["macos", "ios", "windows", "freebsd", "fuchsia", "none"] {
            assert!(!super::linux_kernel(system), "{system}");
        }
    }
}
