//! PTX kernel ABI signature, launch plan derivation, and argument binding.
//!
//! Single authority: [`PtxSignature`] and [`PtxParam`] are emitted directly by
//! `seismic_codegen::ptx::PtxEmitter::finish_module()`, so `cuLaunchKernel`
//! argument order is guaranteed to match the compiled PTX by construction with
//! zero PTX text parsing.

use std::any::Any;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

pub use seismic_codegen::ptx::{PtxModule, PtxParam, PtxSignature};
use seismic_loop_ir::{SymExpr, ValId};
use seismic_schedule::{BoundVariant, DispatchGrid, ScheduledKernel};

use crate::support::driver::CUtensorMap;
use crate::support::ExecError;

/// Shared memory / L1 carveout directive applied via `cuFuncSetAttribute`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarveoutPolicy {
    /// `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 0` (`MAX_L1`).
    /// Selected automatically when `kernel.budget().smem_bytes == 0`.
    MaxL1,
    /// Leave the driver default carveout (`CU_SHAREDMEM_CARVEOUT_DEFAULT = -1`).
    Default,
}

impl CarveoutPolicy {
    pub const fn from_smem_bytes(smem_bytes: u32) -> Self {
        if smem_bytes == 0 {
            Self::MaxL1
        } else {
            Self::Default
        }
    }

    /// Value passed to `cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, v)`.
    pub const fn cuda_carveout_value(self) -> i32 {
        match self {
            Self::MaxL1 => 0,
            Self::Default => -1,
        }
    }
}

/// Optional persisting L2 cache policy for hot activation / KV buffers.
///
/// Maps directly to `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` and
/// `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct L2PersistPolicy {
    /// Device pointer of the hot activation / KV buffer window.
    pub base_ptr: u64,
    /// Size of the hot window in bytes.
    pub num_bytes: usize,
    /// Fraction of accesses targeting the window that should persist (`0.0..=1.0`).
    pub hit_ratio: f32,
    /// Context-wide L2 set-aside bytes (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`).
    pub set_aside_bytes: usize,
}

impl L2PersistPolicy {
    pub fn new(base_ptr: u64, num_bytes: usize, hit_ratio: f32, set_aside_bytes: usize) -> Result<Self, ExecError> {
        if base_ptr == 0 {
            return Err(ExecError::InvalidConfig("L2PersistPolicy base_ptr must be non-zero".into()));
        }
        if num_bytes == 0 {
            return Err(ExecError::InvalidConfig("L2PersistPolicy num_bytes must be > 0".into()));
        }
        if !(0.0..=1.0).contains(&hit_ratio) || !hit_ratio.is_finite() {
            return Err(ExecError::InvalidConfig(format!(
                "L2PersistPolicy hit_ratio {hit_ratio} must be finite in 0.0..=1.0"
            )));
        }
        Ok(Self {
            base_ptr,
            num_bytes,
            hit_ratio,
            set_aside_bytes,
        })
    }
}

/// Concrete launch configuration derived from a [`ScheduledKernel`] and [`BoundVariant`].
#[derive(Clone, Debug, PartialEq)]
pub struct LaunchPlan {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_smem_bytes: u32,
    pub carveout: CarveoutPolicy,
    pub l2_persist: Option<L2PersistPolicy>,
}

impl LaunchPlan {
    /// Derive a concrete [`LaunchPlan`] from a [`ScheduledKernel`] and [`BoundVariant`].
    ///
    /// Automatically selects [`CarveoutPolicy::MaxL1`] when `kernel.budget().smem_bytes == 0`.
    pub fn from_scheduled_kernel(
        kernel: &ScheduledKernel,
        bound: &BoundVariant<'_>,
        scalar_params: &HashMap<ValId, i64>,
        l2_persist: Option<L2PersistPolicy>,
    ) -> Result<Self, ExecError> {
        let grid = match kernel.grid() {
            DispatchGrid::Direct(dims) => [
                resolve_grid_dim(&dims[0], bound, scalar_params)?,
                resolve_grid_dim(&dims[1], bound, scalar_params)?,
                resolve_grid_dim(&dims[2], bound, scalar_params)?,
            ],
            DispatchGrid::Indirect { command_tensor, .. } => {
                return Err(ExecError::InvalidConfig(format!(
                    "DispatchGrid::Indirect ({command_tensor:?}) requires indirect dispatch; direct launch unsupported"
                )));
            }
        };
        let block = kernel.block();
        if block[0] == 0 || block[1] == 0 || block[2] == 0 {
            return Err(ExecError::InvalidConfig(format!(
                "invalid zero block dimension: {block:?}"
            )));
        }
        let budget = kernel.budget();
        Ok(Self {
            grid,
            block,
            // PtxEmitter declares static `.shared` arrays inside the PTX body,
            // so dynamic shared memory passed to cuLaunchKernel is 0.
            dynamic_smem_bytes: 0,
            carveout: CarveoutPolicy::from_smem_bytes(budget.smem_bytes),
            l2_persist,
        })
    }

    /// Construct a direct [`LaunchPlan`] for explicit grid/block/smem dimensions.
    pub fn direct(
        grid: [u32; 3],
        block: [u32; 3],
        budget_smem_bytes: u32,
        l2_persist: Option<L2PersistPolicy>,
    ) -> Result<Self, ExecError> {
        if grid.contains(&0) || block.contains(&0) {
            return Err(ExecError::InvalidConfig(format!(
                "grid {grid:?} and block {block:?} dimensions must be non-zero"
            )));
        }
        Ok(Self {
            grid,
            block,
            dynamic_smem_bytes: 0,
            carveout: CarveoutPolicy::from_smem_bytes(budget_smem_bytes),
            l2_persist,
        })
    }
}

/// Evaluate a symbolic [`SymExpr`] against a [`BoundVariant`]'s live tensor extents
/// and scalar parameter values.
pub fn resolve_sym_expr(
    expr: &SymExpr,
    bound: &BoundVariant<'_>,
    scalar_params: &HashMap<ValId, i64>,
) -> Result<i64, ExecError> {
    match expr {
        SymExpr::Const(v) => Ok(*v),
        SymExpr::Param(vid) => scalar_params.get(vid).copied().ok_or_else(|| {
            ExecError::InvalidConfig(format!("missing scalar param {vid:?} for SymExpr"))
        }),
        SymExpr::Axis(aid) => Err(ExecError::InvalidConfig(format!(
            "cannot resolve loop axis {aid:?} in host launch grid expression"
        ))),
        SymExpr::Extent { tensor, axis } => {
            let view = bound
                .views()
                .iter()
                .find(|v| v.tensor == *tensor)
                .ok_or_else(|| {
                    ExecError::InvalidConfig(format!(
                        "missing BoundTensorView for {tensor:?} in SymExpr::Extent"
                    ))
                })?;
            let ext = *view.live_extents.get(*axis).ok_or_else(|| {
                ExecError::InvalidConfig(format!(
                    "axis {axis} out of range for {tensor:?} (extents {:?})",
                    view.live_extents
                ))
            })?;
            i64::try_from(ext).map_err(|_| {
                ExecError::InvalidConfig(format!("extent {ext} exceeds i64 for {tensor:?}"))
            })
        }
        SymExpr::Add(a, b) => Ok(resolve_sym_expr(a, bound, scalar_params)?
            + resolve_sym_expr(b, bound, scalar_params)?),
        SymExpr::Sub(a, b) => Ok(resolve_sym_expr(a, bound, scalar_params)?
            - resolve_sym_expr(b, bound, scalar_params)?),
        SymExpr::Mul(a, b) => Ok(resolve_sym_expr(a, bound, scalar_params)?
            * resolve_sym_expr(b, bound, scalar_params)?),
        SymExpr::FloorDiv(a, b) => {
            let lhs = resolve_sym_expr(a, bound, scalar_params)?;
            let rhs = resolve_sym_expr(b, bound, scalar_params)?;
            if rhs == 0 {
                return Err(ExecError::InvalidConfig("division by zero in SymExpr::FloorDiv".into()));
            }
            Ok(lhs.div_euclid(rhs))
        }
        SymExpr::CeilDiv(a, b) => {
            let lhs = resolve_sym_expr(a, bound, scalar_params)?;
            let rhs = resolve_sym_expr(b, bound, scalar_params)?;
            if rhs <= 0 {
                return Err(ExecError::InvalidConfig(format!(
                    "non-positive divisor {rhs} in SymExpr::CeilDiv"
                )));
            }
            if lhs <= 0 {
                Ok(0)
            } else {
                Ok((lhs + rhs - 1) / rhs)
            }
        }
        SymExpr::Max(a, b) => Ok(resolve_sym_expr(a, bound, scalar_params)?
            .max(resolve_sym_expr(b, bound, scalar_params)?)),
        SymExpr::Min(a, b) => Ok(resolve_sym_expr(a, bound, scalar_params)?
            .min(resolve_sym_expr(b, bound, scalar_params)?)),
    }
}

fn resolve_grid_dim(
    expr: &SymExpr,
    bound: &BoundVariant<'_>,
    scalar_params: &HashMap<ValId, i64>,
) -> Result<u32, ExecError> {
    let val = resolve_sym_expr(expr, bound, scalar_params)?;
    if val <= 0 {
        return Err(ExecError::InvalidConfig(format!(
            "resolved grid dimension {val} must be positive"
        )));
    }
    u32::try_from(val).map_err(|_| {
        ExecError::InvalidConfig(format!("resolved grid dimension {val} exceeds u32"))
    })
}

/// Opaque type-erased retention handle keeping a GPU allocation or compiled
/// module alive until every launch, captured CUDA Graph, or recorded Vulkan
/// command buffer that references it has retired.
pub type RetainedAllocation = Arc<dyn Any + Send + Sync>;

/// A live GPU buffer whose device address can be safely bound into [`BindArgs`]
/// while retaining ownership of its backing allocation.
pub trait GpuBuffer {
    fn device_address(&self) -> u64;
    fn logical_bytes(&self) -> usize;
    fn retain_allocation(&self) -> RetainedAllocation;
}

impl<T: GpuBuffer> GpuBuffer for Arc<T> {
    fn device_address(&self) -> u64 {
        (**self).device_address()
    }

    fn logical_bytes(&self) -> usize {
        (**self).logical_bytes()
    }

    fn retain_allocation(&self) -> RetainedAllocation {
        (**self).retain_allocation()
    }
}

/// An encoded CUDA TMA tensor map paired with a retention handle for the
/// backing GPU allocation referenced by its `global_address`.
#[derive(Clone, Debug)]
pub struct BoundTensorMap {
    desc: CUtensorMap,
    retention: RetainedAllocation,
}

impl BoundTensorMap {
    pub(crate) fn new(desc: CUtensorMap, retention: RetainedAllocation) -> Self {
        Self { desc, retention }
    }

    pub fn raw(&self) -> &CUtensorMap {
        &self.desc
    }
}

#[derive(Clone, Debug)]
struct BoundBuffer {
    ptr: u64,
    retention: Option<RetainedAllocation>,
}

/// Map of buffer ordinals and scalar parameters to bind to a PTX kernel launch
/// or Vulkan push-constant block.
///
/// Safe buffer binding methods ([`Self::with_buffer`], [`Self::with_buffer_offset`],
/// [`Self::with_tma_desc`]) retain ownership of each backing GPU allocation so
/// captured CUDA Graphs, recorded Vulkan dispatches, and in-flight async launches
/// cannot suffer GPU use-after-free when callers drop their buffer handles.
#[derive(Clone, Debug, Default)]
pub struct BindArgs {
    buffers: HashMap<usize, BoundBuffer>,
    tma_descs: HashMap<usize, BoundTensorMap>,
    pub u32_params: HashMap<usize, u32>,
    pub u64_params: HashMap<usize, u64>,
    pub f32_params: HashMap<usize, f32>,
}

impl BindArgs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind a live GPU buffer at byte offset 0, retaining its backing allocation.
    pub fn with_buffer(self, ordinal: usize, buf: &impl GpuBuffer) -> Self {
        self.with_buffer_offset(ordinal, buf, 0)
    }

    /// Bind a live GPU buffer at `byte_offset`, retaining its backing allocation.
    ///
    /// Panics if `byte_offset` exceeds `buf.logical_bytes()` or overflows `u64`.
    pub fn with_buffer_offset(
        mut self,
        ordinal: usize,
        buf: &impl GpuBuffer,
        byte_offset: u64,
    ) -> Self {
        let logical = buf.logical_bytes() as u64;
        assert!(
            byte_offset <= logical,
            "buffer ordinal {ordinal} byte_offset {byte_offset} exceeds logical buffer length {logical}"
        );
        let ptr = buf
            .device_address()
            .checked_add(byte_offset)
            .expect("GPU buffer address + byte_offset overflow");
        self.buffers.insert(
            ordinal,
            BoundBuffer {
                ptr,
                retention: Some(buf.retain_allocation()),
            },
        );
        self
    }

    /// Bind a raw device address without retaining any backing allocation.
    ///
    /// # Safety
    /// If these arguments are passed to a live GPU launch, captured CUDA Graph,
    /// or recorded Vulkan dispatch, the caller must guarantee that the memory
    /// backing `device_ptr` remains valid until every GPU execution using these
    /// arguments has completed.
    pub unsafe fn with_raw_buffer(mut self, ordinal: usize, device_ptr: u64) -> Self {
        self.buffers.insert(
            ordinal,
            BoundBuffer {
                ptr: device_ptr,
                retention: None,
            },
        );
        self
    }

    pub fn with_tma_desc(mut self, ordinal: usize, desc: BoundTensorMap) -> Self {
        self.tma_descs.insert(ordinal, desc);
        self
    }

    pub fn with_u32(mut self, word_idx: usize, value: u32) -> Self {
        self.u32_params.insert(word_idx, value);
        self
    }

    pub fn with_u64(mut self, word_idx: usize, value: u64) -> Self {
        self.u64_params.insert(word_idx, value);
        self
    }

    pub fn with_f32(mut self, word_idx: usize, value: f32) -> Self {
        self.f32_params.insert(word_idx, value);
        self
    }

    pub(crate) fn buffer_ptr(&self, ordinal: usize) -> Option<u64> {
        self.buffers.get(&ordinal).map(|b| b.ptr)
    }

    pub(crate) fn retained_allocations(&self) -> Vec<RetainedAllocation> {
        let mut out: Vec<RetainedAllocation> =
            Vec::with_capacity(self.buffers.len() + self.tma_descs.len());
        for bound in self.buffers.values() {
            if let Some(ref alloc) = bound.retention {
                if !out.iter().any(|existing| Arc::ptr_eq(existing, alloc)) {
                    out.push(Arc::clone(alloc));
                }
            }
        }
        for tma in self.tma_descs.values() {
            if !out
                .iter()
                .any(|existing| Arc::ptr_eq(existing, &tma.retention))
            {
                out.push(Arc::clone(&tma.retention));
            }
        }
        out
    }

    /// Resolve arguments in the exact order required by `sig`, failing closed if
    /// any parameter declared by the PTX entrypoint is missing.
    pub fn resolve(&self, sig: &PtxSignature) -> Result<ResolvedKernelArgs, ExecError> {
        let mut storage = Vec::with_capacity(sig.params.len());
        for &param in &sig.params {
            match param {
                PtxParam::Buf(ord) => {
                    let ptr = self.buffer_ptr(ord).ok_or_else(|| {
                        ExecError::Abi(format!(
                            "kernel `{}` requires buffer ordinal `buf_{ord}` which was not bound",
                            sig.entry_name
                        ))
                    })?;
                    storage.push(KernelArgStorage::U64(ptr));
                }
                PtxParam::U32(idx) => {
                    let value = self.u32_params.get(&idx).ok_or_else(|| {
                        ExecError::Abi(format!("kernel `{}` requires u32 arg_{idx}", sig.entry_name))
                    })?;
                    storage.push(KernelArgStorage::U32(*value));
                }
                PtxParam::U64(idx) => {
                    let value = self.u64_params.get(&idx).ok_or_else(|| {
                        ExecError::Abi(format!("kernel `{}` requires u64 arg_{idx}", sig.entry_name))
                    })?;
                    storage.push(KernelArgStorage::U64(*value));
                }
                PtxParam::TensorMap(ord) => {
                    let desc = self.tma_descs.get(&ord).ok_or_else(|| {
                        ExecError::Abi(format!(
                            "kernel `{}` requires TMA descriptor `tma_desc_{ord}` which was not bound",
                            sig.entry_name
                        ))
                    })?;
                    storage.push(KernelArgStorage::TensorMap(Box::new(*desc.raw())));
                }
                PtxParam::RuntimeWords { bytes } => {
                    if bytes < 8 || bytes % 8 != 0 {
                        return Err(ExecError::Abi(format!(
                            "kernel `{}` has invalid RuntimeWords size {bytes}B (must be a positive multiple of 8)",
                            sig.entry_name
                        )));
                    }
                    let word_count = bytes / 8;
                    let mut words = vec![0u64; word_count];
                    for (&idx, &v) in &self.u32_params {
                        if idx >= word_count {
                            return Err(ExecError::Abi(format!(
                                "kernel `{}` u32 word_idx {idx} out of bounds for RuntimeWords word_count={word_count}",
                                sig.entry_name
                            )));
                        }
                        words[idx] = u64::from(v);
                    }
                    for (&idx, &v) in &self.u64_params {
                        if idx >= word_count {
                            return Err(ExecError::Abi(format!(
                                "kernel `{}` u64 word_idx {idx} out of bounds for RuntimeWords word_count={word_count}",
                                sig.entry_name
                            )));
                        }
                        words[idx] = v;
                    }
                    for (&idx, &v) in &self.f32_params {
                        if idx >= word_count {
                            return Err(ExecError::Abi(format!(
                                "kernel `{}` f32 word_idx {idx} out of bounds for RuntimeWords word_count={word_count}",
                                sig.entry_name
                            )));
                        }
                        words[idx] = u64::from(v.to_bits());
                    }
                    storage.push(KernelArgStorage::RuntimeWords(words));
                }
                PtxParam::RuntimeScalarResults => {
                    storage.push(KernelArgStorage::U64(0));
                }
            }
        }
        Ok(ResolvedKernelArgs { storage })
    }
}

/// Stable backing storage for `cuLaunchKernel`'s `kernelParams: *mut *mut c_void`.
#[derive(Clone, Debug, PartialEq)]
pub enum KernelArgStorage {
    U32(u32),
    U64(u64),
    TensorMap(Box<CUtensorMap>),
    RuntimeWords(Vec<u64>),
}

/// Ordered kernel argument storage ready to build `kernelParams` pointers.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedKernelArgs {
    storage: Vec<KernelArgStorage>,
}

impl ResolvedKernelArgs {
    pub fn len(&self) -> usize {
        self.storage.len()
    }

    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }

    pub fn values(&self) -> &[KernelArgStorage] {
        &self.storage
    }

    /// Build the raw `kernelParams` pointer array pointing into `self.storage`.
    /// The returned pointers remain valid as long as `self` is not mutated or dropped.
    pub fn as_param_ptrs(&mut self) -> Vec<*mut c_void> {
        self.storage
            .iter_mut()
            .map(|slot| match slot {
                KernelArgStorage::U32(v) => (v as *mut u32).cast::<c_void>(),
                KernelArgStorage::U64(v) => (v as *mut u64).cast::<c_void>(),
                KernelArgStorage::TensorMap(v) => (v.as_mut() as *mut CUtensorMap).cast::<c_void>(),
                KernelArgStorage::RuntimeWords(words) => words.as_mut_ptr().cast::<c_void>(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use super::*;

    struct DropFlag(Arc<AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    struct DummyGpuBuffer {
        addr: u64,
        bytes: usize,
        owner: Arc<DropFlag>,
    }

    impl GpuBuffer for DummyGpuBuffer {
        fn device_address(&self) -> u64 {
            self.addr
        }

        fn logical_bytes(&self) -> usize {
            self.bytes
        }

        fn retain_allocation(&self) -> RetainedAllocation {
            Arc::clone(&self.owner) as RetainedAllocation
        }
    }

    #[test]
    fn bind_args_retains_and_deduplicates_gpu_buffer_allocations() {
        let dropped = Arc::new(AtomicBool::new(false));
        let buf = DummyGpuBuffer {
            addr: 0x1000,
            bytes: 64,
            owner: Arc::new(DropFlag(Arc::clone(&dropped))),
        };

        let args = BindArgs::new()
            .with_buffer(0, &buf)
            .with_buffer_offset(1, &buf, 16);
        assert_eq!(args.buffer_ptr(0), Some(0x1000));
        assert_eq!(args.buffer_ptr(1), Some(0x1010));
        assert_eq!(args.retained_allocations().len(), 1);

        drop(buf);
        assert!(
            !dropped.load(Ordering::SeqCst),
            "backing allocation must remain alive while BindArgs retains it"
        );
        drop(args);
        assert!(
            dropped.load(Ordering::SeqCst),
            "backing allocation must drop once BindArgs releases it"
        );
    }

    #[test]
    #[should_panic(expected = "exceeds logical buffer length")]
    fn bind_args_rejects_out_of_range_buffer_offset() {
        let dropped = Arc::new(AtomicBool::new(false));
        let buf = DummyGpuBuffer {
            addr: 0x1000,
            bytes: 16,
            owner: Arc::new(DropFlag(dropped)),
        };
        let _ = BindArgs::new().with_buffer_offset(0, &buf, 20);
    }
}
