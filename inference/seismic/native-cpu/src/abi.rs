//! The CPU native ABI: types shared between the Seismic runtime and generated
//! CPU native kernel crates (`seismic-build`'s `EmitMode::CpuNative`).
//!
//! Keeping these pure ABI types in `seismic-native-cpu` allows compiled CPU
//! kernel crates (such as `magnitude-kernels-cpu`) to depend only on
//! `seismic-native-cpu` instead of the full `seismic` facade, `seismic-runtime`,
//! `seismic-topology`, or any GPU backend.

use crate::{Tier, WeightOperand};

/// One launch function: the invocation, the work item's group coordinate,
/// and the item's private `shared_bytes` buffer.
///
/// # Safety
/// The function's tier is present on the host: the runtime calls it only
/// when it was selected for a tier at or below the device's detected tier.
pub type CpuKernelFn = unsafe fn(&CpuInvocation<'_>, [u64; 3], &mut [u8]);

/// One compiled form of a launch: its tier and the dense element binding
/// (registry names, in [`CpuNativeKernels::elements`] order) it is
/// monomorphized for.
pub struct CpuVariant {
    pub tier: Tier,
    pub elements: &'static [&'static str],
    pub function: CpuKernelFn,
}

/// The compiled forms of one launch.
pub struct CpuLaunchVariants {
    pub kernel: &'static str,
    pub variants: &'static [CpuVariant],
}

/// Every launch of one CPU native implementation, in declaration order.
pub struct CpuNativeKernels {
    /// Digest of the authored asset, the CPU library files of its source
    /// root, and the Seismic CPU library version.
    pub digest: &'static str,
    /// The entry's dense element parameters, which variants are
    /// monomorphized over.
    pub elements: &'static [&'static str],
    pub launches: &'static [CpuLaunchVariants],
}

impl CpuNativeKernels {
    /// The function of launch `launch` for `tier` and the dense element
    /// binding `elements`.
    pub fn function(
        &self,
        launch: usize,
        tier: Tier,
        elements: &[&str],
    ) -> Option<CpuKernelFn> {
        self.launches
            .get(launch)?
            .variants
            .iter()
            .find(|variant| variant.tier == tier && variant.elements == elements)
            .map(|variant| variant.function)
    }
}

/// The ABI of one CPU native call, shared by all its work items. Buffers are
/// in ABI order (tensor parameters, tensor results, scratch). Words have the
/// same layout as the GPU argument words.
pub struct CpuInvocation<'a> {
    buffers: &'a [*mut u8],
    /// Registry storage name of each buffer (`registry::storage_of`); scratch
    /// is `"bytes"`.
    representations: &'a [&'static str],
    /// The components of each buffer's representation on the call's tier,
    /// with its operand recipe, for buffers of a weight representation.
    weights: &'a [Option<WeightOperand>],
    words: &'a [u64],
    /// Values of the declared tuning parameters, in declaration order.
    params: &'a [u64],
    scalar_results: *mut u64,
    groups: [u64; 3],
    threads: [u64; 3],
}

// Work items run concurrently and write disjoint regions through the raw
// pointers; the pointed-to storage outlives the synchronous launch.
unsafe impl Sync for CpuInvocation<'_> {}

impl<'a> CpuInvocation<'a> {
    /// Constructs one CPU native call ABI for a synchronous launch.
    ///
    /// # Safety
    /// - Every buffer pointer in `buffers` and `scalar_results` (when the entry
    ///   has scalar results) must point to valid storage outliving `'a`, with
    ///   `scalar_results` sized to every slot of the checked schema.
    /// - Concurrent work items using this invocation must only write to
    ///   disjoint regions through the raw pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        buffers: &'a [*mut u8],
        representations: &'a [&'static str],
        weights: &'a [Option<WeightOperand>],
        words: &'a [u64],
        params: &'a [u64],
        scalar_results: *mut u64,
        groups: [u64; 3],
        threads: [u64; 3],
    ) -> Self {
        Self {
            buffers,
            representations,
            weights,
            words,
            params,
            scalar_results,
            groups,
            threads,
        }
    }

    /// Base address of buffer `index` (already offset to the tensor view).
    pub fn buffer(&self, index: usize) -> *mut u8 {
        self.buffers[index]
    }
    pub fn representation(&self, index: usize) -> &'static str {
        self.representations[index]
    }
    /// The components of buffer `index`, a weight operand.
    pub fn weights(&self, index: usize) -> WeightOperand {
        self.weights[index].unwrap_or_else(|| {
            panic!(
                "buffer {index} (`{}`) is not bound to a weight representation",
                self.representations[index]
            )
        })
    }
    pub fn word(&self, index: usize) -> u64 {
        self.words[index]
    }
    /// Declared tuning parameter `index`.
    pub fn param(&self, index: usize) -> u64 {
        self.params[index]
    }
    /// Slot `index` of the scalar results. Only one work item may write a
    /// given slot.
    pub fn scalar_result(&self, index: usize) -> *mut u64 {
        // SAFETY: the runtime sizes the scalar storage to every slot of the
        // checked schema, and generated contexts index only those slots.
        unsafe { self.scalar_results.add(index) }
    }
    /// Groups of the current launch on each axis.
    pub fn groups(&self) -> [u64; 3] {
        self.groups
    }
    /// Declared participants of one group on each axis.
    pub fn threads(&self) -> [u64; 3] {
        self.threads
    }
}
