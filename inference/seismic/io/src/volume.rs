//! Filesystem space for a path's volume: its total size and the bytes this
//! process may still write on it, and the largest file it can hold.

use std::path::Path;

/// The total size and writer-available bytes of the filesystem holding a path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeSpace {
    pub size: u64,
    pub available: u64,
}

/// The total size and space this process can still write on the filesystem
/// holding `path`.
pub fn volume_space(path: &Path) -> std::io::Result<VolumeSpace> {
    platform::space(path)
}

/// The largest file, in bytes, the filesystem holding `path` can store, where
/// it is smaller than any file a model holds: 4 GiB less one byte on FAT
/// (FAT12, FAT16 and FAT32), whose directory entries keep a file's size in 32
/// bits. None for every other filesystem.
pub fn largest_file(path: &Path) -> std::io::Result<Option<u64>> {
    const FAT: u64 = u32::MAX as u64;
    Ok(platform::fat(path)?.then_some(FAT))
}

#[cfg(target_os = "macos")]
mod platform {
    use super::VolumeSpace;
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    pub(super) fn space(path: &Path) -> std::io::Result<VolumeSpace> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        // Use 64-bit `statfs` rather than `statvfs` (whose 32-bit `f_blocks`
        // truncates volumes above 16 TiB at 4 KiB block size).
        let mut status = unsafe { std::mem::zeroed::<libc::statfs>() };
        if unsafe { libc::statfs(c_path.as_ptr(), &mut status) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let block = u64::from(status.f_bsize);
        Ok(VolumeSpace {
            size: status.f_blocks.saturating_mul(block),
            available: status.f_bavail.saturating_mul(block),
        })
    }

    /// Whether `path` is on a FAT filesystem: `msdos`, as macOS names FAT12,
    /// FAT16 and FAT32 alike (exFAT is `exfat`).
    pub(super) fn fat(path: &Path) -> std::io::Result<bool> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let mut status = unsafe { std::mem::zeroed::<libc::statfs>() };
        if unsafe { libc::statfs(c_path.as_ptr(), &mut status) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let name = unsafe { std::ffi::CStr::from_ptr(status.f_fstypename.as_ptr()) };
        Ok(name.to_bytes() == b"msdos")
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod platform {
    use super::VolumeSpace;
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    pub(super) fn space(path: &Path) -> std::io::Result<VolumeSpace> {
        let path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let mut status = unsafe { std::mem::zeroed::<libc::statvfs>() };
        if unsafe { libc::statvfs(path.as_ptr(), &mut status) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let fragment = if status.f_frsize != 0 {
            status.f_frsize as u64
        } else {
            status.f_bsize as u64
        };
        Ok(VolumeSpace {
            size: (status.f_blocks as u64).saturating_mul(fragment),
            available: (status.f_bavail as u64).saturating_mul(fragment),
        })
    }

    /// Whether `path` is on a FAT filesystem: `MSDOS_SUPER_MAGIC`, which
    /// Linux's `msdos` and `vfat` drivers report alike (exFAT has its own).
    #[cfg(target_os = "linux")]
    pub(super) fn fat(path: &Path) -> std::io::Result<bool> {
        let path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let mut status = unsafe { std::mem::zeroed::<libc::statfs>() };
        if unsafe { libc::statfs(path.as_ptr(), &mut status) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(status.f_type as i64 == libc::MSDOS_SUPER_MAGIC as i64)
    }

    #[cfg(not(target_os = "linux"))]
    pub(super) fn fat(_: &Path) -> std::io::Result<bool> {
        Ok(false)
    }
}

#[cfg(windows)]
mod platform {
    use super::VolumeSpace;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use windows_sys::Win32::Storage::FileSystem::{GetDiskFreeSpaceExW, GetVolumeInformationW, GetVolumePathNameW};

    pub(super) fn space(path: &Path) -> std::io::Result<VolumeSpace> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let (mut available, mut size) = (0u64, 0u64);
        if unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut available,
                &mut size,
                std::ptr::null_mut(),
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok(VolumeSpace { size, available })
    }

    /// Whether `path` is on a FAT filesystem: one Windows names `FAT` (FAT12
    /// and FAT16) or `FAT32` (exFAT is `exFAT`).
    pub(super) fn fat(path: &Path) -> std::io::Result<bool> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut root = vec![0u16; wide.len().max(261)];
        if unsafe { GetVolumePathNameW(wide.as_ptr(), root.as_mut_ptr(), root.len() as u32) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let mut name = [0u16; 64];
        if unsafe {
            GetVolumeInformationW(
                root.as_ptr(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                name.as_mut_ptr(),
                name.len() as u32,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error());
        }
        let end = name.iter().position(|&unit| unit == 0).unwrap_or(name.len());
        let name = String::from_utf16_lossy(&name[..end]);
        Ok(name.eq_ignore_ascii_case("FAT") || name.eq_ignore_ascii_case("FAT32"))
    }
}

#[cfg(not(any(unix, windows)))]
mod platform {
    use super::VolumeSpace;
    use std::path::Path;

    pub(super) fn space(_path: &Path) -> std::io::Result<VolumeSpace> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    pub(super) fn fat(_path: &Path) -> std::io::Result<bool> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The temporary directory's volume holds files of any size, unless it is
    /// FAT. A CI job that runs the tests on a volume it made names what it
    /// expects in `MAGNITUDE_EXPECT_LARGEST_FILE`: a size, or `none`.
    #[test]
    fn largest_file_is_limited_on_fat_alone() {
        let largest = largest_file(&std::env::temp_dir()).unwrap();
        assert!(largest.is_none_or(|largest| largest == u64::from(u32::MAX)));
        if let Ok(expected) = std::env::var("MAGNITUDE_EXPECT_LARGEST_FILE") {
            let expected = (expected != "none").then(|| expected.parse::<u64>().expect("a size or none"));
            assert_eq!(largest, expected);
        }
    }

    #[test]
    fn volume_space_reports_available_within_size() {
        let space = volume_space(&std::env::temp_dir()).unwrap();
        assert!(space.size > 0);
        assert!(space.size >= space.available);
    }
}
