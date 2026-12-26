//! The Vulkan loader and instance.

use ash::vk;
use seismic_native_target::library::LoadedLibrary;
use std::fmt;
use std::sync::{Arc, Mutex, Weak};

#[cfg(windows)]
const VULKAN_LOADER_LIBRARY: &str = "vulkan-1.dll";

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "android",
        target_os = "fuchsia"
    ))
))]
const VULKAN_LOADER_LIBRARY: &str = "libvulkan.so.1";

#[cfg(any(target_os = "android", target_os = "fuchsia"))]
const VULKAN_LOADER_LIBRARY: &str = "libvulkan.so";

#[cfg(any(target_os = "macos", target_os = "ios"))]
const VULKAN_LOADER_LIBRARY: &str = "libvulkan.dylib";

/// Why the Vulkan loader or instance is unusable on this host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoaderError {
    /// `libvulkan.so.1` / `vulkan-1.dll` could not be loaded.
    Missing(String),
    /// The loader supports only Vulkan 1.0.
    Version(u32),
    Call {
        call: &'static str,
        result: vk::Result,
    },
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(reason) => write!(f, "the Vulkan loader is unavailable: {reason}"),
            Self::Version(version) => write!(
                f,
                "the Vulkan loader supports only {}.{}; 1.3 is required",
                vk::api_version_major(*version),
                vk::api_version_minor(*version)
            ),
            Self::Call { call, result } => write!(f, "{call} failed: {result}"),
        }
    }
}

impl std::error::Error for LoaderError {}

/// The process's Vulkan 1.3 instance while anything holds it: discovery's
/// device handles and every logical device created from it. Its last
/// holder's drop destroys it; a logical device holds it, so it outlives
/// every device created from it, and nothing can use it once destroyed.
pub struct Instance {
    entry: ash::Entry,
    instance: ash::Instance,
    // Kept alive for the lifetime of `entry` and `instance`: `Drop::drop`
    // destroys `instance` first, then Rust drops fields in declaration order so
    // the Vulkan loader library unloads last.
    _library: LoadedLibrary,
}

static CURRENT: Mutex<Weak<Instance>> = Mutex::new(Weak::new());

/// The process's instance, created when none is held, or why the loader is
/// unusable.
pub(crate) fn instance() -> Result<Arc<Instance>, LoaderError> {
    let mut current = CURRENT.lock().expect("the instance lock is never poisoned");
    if let Some(instance) = current.upgrade() {
        return Ok(instance);
    }
    let instance = Arc::new(Instance::create()?);
    *current = Arc::downgrade(&instance);
    Ok(instance)
}

/// Detach `stale` from the process's cached instance slot when it is still
/// current (e.g. after `VK_ERROR_DEVICE_LOST`: on Windows `amdvlk64.dll`,
/// pre-TDR `VkInstance`s stay poisoned even after the WDDM driver resets, so
/// the next discovery or device open must create a fresh `VkInstance`).
pub(crate) fn invalidate(stale: &Arc<Instance>) {
    let mut current = CURRENT.lock().expect("the instance lock is never poisoned");
    if current
        .upgrade()
        .is_some_and(|held| Arc::ptr_eq(&held, stale))
    {
        *current = Weak::new();
    }
}

/// Create a brand-new Vulkan instance and install it as the process's current
/// instance, replacing any cached pre-TDR instance. Existing holders of an
/// older `Arc<Instance>` keep it alive safely until dropped.
pub(crate) fn fresh() -> Result<Arc<Instance>, LoaderError> {
    let instance = Arc::new(Instance::create()?);
    let mut current = CURRENT.lock().expect("the instance lock is never poisoned");
    *current = Arc::downgrade(&instance);
    Ok(instance)
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: every object created from the instance holds it, so none
        // is left.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Maximum attempts for a two-step Vulkan enumeration query that returns
/// `VK_INCOMPLETE` when the reported count grows between the size query and
/// the fill call (preventing an infinite loop when a buggy driver or layer
/// returns `VK_INCOMPLETE` unconditionally, unlike `ash`'s unbounded
/// `read_into_*_vector`).
const MAX_ENUMERATION_ATTEMPTS: usize = 8;

/// Run a two-step Vulkan enumeration query (`query(count, null)` then
/// `query(count, ptr)`) with a bounded retry limit on `VK_INCOMPLETE`.
///
/// Elements are initialized with `T::default()` so Vulkan output structs
/// carrying `sType`/`pNext` headers are valid on entry, and truncation to the
/// driver-reported count never exposes uninitialized memory.
pub(crate) fn enumerate_bounded<N, T>(
    call: &'static str,
    mut query: impl FnMut(&mut N, *mut T) -> vk::Result,
) -> Result<Vec<T>, vk::Result>
where
    N: Copy + Default + TryInto<usize>,
    <N as TryInto<usize>>::Error: fmt::Debug,
    T: Default + Clone,
{
    for attempt in 1..=MAX_ENUMERATION_ATTEMPTS {
        let mut count = N::default();
        let size_result = query(&mut count, std::ptr::null_mut());
        if size_result != vk::Result::SUCCESS {
            return Err(size_result);
        }
        let capacity = count
            .try_into()
            .expect("Vulkan enumeration count fits in usize");
        if capacity == 0 {
            return Ok(Vec::new());
        }
        let mut data = vec![T::default(); capacity];
        let result = query(&mut count, data.as_mut_ptr());
        if result == vk::Result::SUCCESS {
            let written = count
                .try_into()
                .expect("Vulkan enumeration count fits in usize");
            data.truncate(written);
            return Ok(data);
        }
        if result != vk::Result::INCOMPLETE {
            return Err(result);
        }
        tracing::debug!(
            call,
            attempt,
            max_attempts = MAX_ENUMERATION_ATTEMPTS,
            capacity,
            "Vulkan enumeration returned VK_INCOMPLETE; retrying"
        );
    }
    tracing::warn!(
        call,
        attempts = MAX_ENUMERATION_ATTEMPTS,
        "Vulkan enumeration persistently returned VK_INCOMPLETE; aborting retry loop"
    );
    Err(vk::Result::INCOMPLETE)
}

impl Instance {
    fn create() -> Result<Self, LoaderError> {
        tracing::debug!("loading Vulkan loader library");
        // SAFETY: loading the OS-installed Vulkan loader (`%SystemRoot%\System32\vulkan-1.dll`
        // with `LOAD_LIBRARY_SEARCH_SYSTEM32` on Windows, preventing interception by
        // third-party `vulkan-1.dll` copies in `PATH`, CWD, AppDir, or pre-loaded
        // modules from other applications — #862).
        let library = unsafe { LoadedLibrary::open_system(VULKAN_LOADER_LIBRARY) }
            .map_err(|error| LoaderError::Missing(error.to_string()))?;
        let static_fn = ash::StaticFn::load_checked(|name| {
            // SAFETY: `vkGetInstanceProcAddr` is a standard C entry point exported
            // by the Vulkan loader library.
            unsafe {
                library
                    .get::<*const std::ffi::c_void>(name.to_bytes_with_nul())
                    .map(|symbol| *symbol)
                    .unwrap_or(std::ptr::null())
            }
        })
        .map_err(|error| LoaderError::Missing(format!("{}: {error}", library.path().display())))?;
        // SAFETY: `static_fn` points into `library`, which is retained in
        // `Self::_library` for the entire lifetime of `entry` and `instance`.
        let entry = unsafe { ash::Entry::from_static_fn(static_fn) };
        tracing::info!(
            path = %library.path().display(),
            "loaded Vulkan loader library"
        );
        let version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|result| LoaderError::Call {
                call: "vkEnumerateInstanceVersion",
                result,
            })?
            .unwrap_or(vk::API_VERSION_1_0);
        if vk::api_version_major(version) == 1 && vk::api_version_minor(version) == 0 {
            return Err(LoaderError::Version(version));
        }
        tracing::debug!(
            loader_version = format_args!(
                "{}.{}.{}",
                vk::api_version_major(version),
                vk::api_version_minor(version),
                vk::api_version_patch(version)
            ),
            "creating Vulkan 1.3 instance"
        );
        let application = vk::ApplicationInfo::default()
            .application_name(c"seismic")
            .engine_name(c"seismic")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&application);
        let instance =
            unsafe { entry.create_instance(&info, None) }.map_err(|result| LoaderError::Call {
                call: "vkCreateInstance",
                result,
            })?;
        tracing::debug!("Vulkan instance created");
        Ok(Self {
            entry,
            instance,
            _library: library,
        })
    }

    pub(crate) fn entry(&self) -> &ash::Entry {
        &self.entry
    }

    pub(crate) fn raw(&self) -> &ash::Instance {
        &self.instance
    }

    pub(crate) fn physical_devices(&self) -> Result<Vec<vk::PhysicalDevice>, LoaderError> {
        tracing::debug!("enumerating Vulkan physical devices");
        let devices = enumerate_bounded::<u32, vk::PhysicalDevice>(
            "vkEnumeratePhysicalDevices",
            |count, data| unsafe {
                (self.instance.fp_v1_0().enumerate_physical_devices)(
                    self.instance.handle(),
                    count,
                    data,
                )
            },
        )
        .map_err(|result| LoaderError::Call {
            call: "vkEnumeratePhysicalDevices",
            result,
        })?;
        tracing::debug!(count = devices.len(), "enumerated Vulkan physical devices");
        Ok(devices)
    }
}

#[cfg(test)]
mod tests {
    use super::{enumerate_bounded, MAX_ENUMERATION_ATTEMPTS};
    use ash::vk;

    #[test]
    fn enumerate_bounded_returns_items_on_immediate_success_and_zero_count() {
        let mut fill_calls = 0usize;
        let empty = enumerate_bounded::<u32, u32>("test_empty", |count, data| {
            if data.is_null() {
                *count = 0;
            } else {
                fill_calls += 1;
            }
            vk::Result::SUCCESS
        });
        assert_eq!(empty, Ok(Vec::new()));
        assert_eq!(fill_calls, 0, "zero-count query must not invoke fill call");

        let items = enumerate_bounded::<u32, u32>("test_items", |count, data| {
            if data.is_null() {
                *count = 3;
            } else {
                assert_eq!(*count, 3);
                // SAFETY: `enumerate_bounded` allocated `3` initialized `u32` slots.
                let out = unsafe { std::slice::from_raw_parts_mut(data, *count as usize) };
                out.copy_from_slice(&[10, 20, 30]);
            }
            vk::Result::SUCCESS
        });
        assert_eq!(items, Ok(vec![10, 20, 30]));
    }

    #[test]
    fn enumerate_bounded_retries_on_incomplete_then_succeeds() {
        let mut fill_attempts = 0usize;
        let items = enumerate_bounded::<u32, u32>("test_resize", |count, data| {
            if data.is_null() {
                *count = (fill_attempts + 2) as u32;
                return vk::Result::SUCCESS;
            }
            fill_attempts += 1;
            if fill_attempts < 3 {
                return vk::Result::INCOMPLETE;
            }
            // SAFETY: `enumerate_bounded` allocated `*count` initialized slots.
            let out = unsafe { std::slice::from_raw_parts_mut(data, *count as usize) };
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = (i as u32) + 1;
            }
            vk::Result::SUCCESS
        });
        assert_eq!(fill_attempts, 3);
        assert_eq!(items, Ok(vec![1, 2, 3, 4]));
    }

    #[test]
    fn enumerate_bounded_truncates_when_fewer_items_written() {
        let items = enumerate_bounded::<u32, u32>("test_truncate", |count, data| {
            if data.is_null() {
                *count = 5;
            } else {
                // SAFETY: `enumerate_bounded` allocated 5 slots; write 2 and report 2.
                let out = unsafe { std::slice::from_raw_parts_mut(data, 2) };
                out.copy_from_slice(&[7, 9]);
                *count = 2;
            }
            vk::Result::SUCCESS
        });
        assert_eq!(items, Ok(vec![7, 9]));
    }

    #[test]
    fn enumerate_bounded_terminates_on_persistent_incomplete() {
        let mut fill_attempts = 0usize;
        let result = enumerate_bounded::<u32, u32>("test_spin", |count, data| {
            if data.is_null() {
                *count = 1;
                vk::Result::SUCCESS
            } else {
                fill_attempts += 1;
                vk::Result::INCOMPLETE
            }
        });
        assert_eq!(result, Err(vk::Result::INCOMPLETE));
        assert_eq!(fill_attempts, MAX_ENUMERATION_ATTEMPTS);
    }

    #[test]
    fn enumerate_bounded_propagates_non_incomplete_errors_without_retrying() {
        let mut size_calls = 0usize;
        let size_err = enumerate_bounded::<u32, u32>("test_size_err", |_count, _data| {
            size_calls += 1;
            vk::Result::ERROR_OUT_OF_HOST_MEMORY
        });
        assert_eq!(size_err, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(size_calls, 1);

        let mut fill_calls = 0usize;
        let fill_err = enumerate_bounded::<u32, u32>("test_fill_err", |count, data| {
            if data.is_null() {
                *count = 2;
                vk::Result::SUCCESS
            } else {
                fill_calls += 1;
                vk::Result::ERROR_INITIALIZATION_FAILED
            }
        });
        assert_eq!(fill_err, Err(vk::Result::ERROR_INITIALIZATION_FAILED));
        assert_eq!(fill_calls, 1);
    }
}
