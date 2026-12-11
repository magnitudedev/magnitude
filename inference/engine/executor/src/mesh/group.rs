//! Unified `P >= 1` [`DeviceGroup`].
//!
//! - When `P == 1`, [`DeviceGroup`] holds its single [`Device`] inline with
//!   [`CollectiveGroup::Local`] (zero pinned buffers, zero waits, zero
//!   AllReduce graph nodes).
//! - When `P > 1`, [`DeviceGroup`] owns `P` opened [`Device`] handles in
//!   deterministic rank order `0..P-1` plus their [`CollectiveGroup`].

use seismic::{BackendName, Device, Tensor};
use seismic_collectives::{
    CollectiveError, CollectiveGroup, CudaCollectiveConfig, CudaHostStagedEndpoint,
    HostStagedConfig, HostStagedEndpoint, HostStagedParticipantInfo,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Backend-agnostic [`HostStagedEndpoint`] backed by a [`seismic::Device`] and
/// [`seismic::Tensor`] host transfers (`read_to_host` / `write_from_host`).
///
/// Supports Vulkan, Metal, CPU, and mixed-vendor (`CUDA + Vulkan`, `Metal + CPU`)
/// participants over the shared host staging ring.
pub struct DeviceHostStagedEndpoint {
    info: HostStagedParticipantInfo,
    device: Device,
    tensors: Arc<Mutex<BTreeMap<u64, Tensor>>>,
    next_handle: Arc<AtomicU64>,
}

impl DeviceHostStagedEndpoint {
    /// Construct a host-staged endpoint for `device` at logical rank `rank`.
    pub fn new(rank: usize, device: Device) -> Self {
        let exec = device.info();
        let backend = exec.backend();
        let device_id = match backend {
            BackendName::Cuda => match device.cuda_ordinal() {
                Some(ord) => format!("cuda:{ord}"),
                None => format!("cuda:{:?}", exec.id()),
            },
            BackendName::Hip => exec.selector().to_string(),
            BackendName::Vulkan => format!("vulkan:{:?}", exec.id()),
            BackendName::Metal => format!("metal:{:?}", exec.id()),
            BackendName::Cpu => format!("cpu:rank{rank}"),
        };
        Self {
            info: HostStagedParticipantInfo::for_backend(backend, device_id),
            device,
            tensors: Arc::new(Mutex::new(BTreeMap::new())),
            next_handle: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Underlying [`seismic::Device`] owned by this endpoint.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Register `tensor` for handle-based [`HostStagedEndpoint`] transfers and
    /// return its `u64` handle for [`CollectiveGroup::all_reduce_sum`].
    pub fn register_tensor(&self, tensor: Tensor) -> u64 {
        let mut map = self.tensors.lock().expect("endpoint tensor map poisoned");
        let addr = tensor.device_address();
        let handle = if addr != 0 && !map.contains_key(&addr) {
            addr
        } else {
            loop {
                let h = self.next_handle.fetch_add(1, Ordering::Relaxed);
                if h != 0 && !map.contains_key(&h) {
                    break h;
                }
            }
        };
        map.insert(handle, tensor);
        handle
    }

    /// Unregister a previously registered tensor handle.
    pub fn unregister_tensor(&self, handle: u64) -> Option<Tensor> {
        self.tensors
            .lock()
            .expect("endpoint tensor map poisoned")
            .remove(&handle)
    }

    /// Shared handle to the registered tensor map (allowing callers to
    /// register/unregister tensors after moving the endpoint into a
    /// [`CollectiveGroup`]).
    pub fn tensor_registry(&self) -> Arc<Mutex<BTreeMap<u64, Tensor>>> {
        Arc::clone(&self.tensors)
    }
}

impl HostStagedEndpoint for DeviceHostStagedEndpoint {
    fn info(&self) -> &HostStagedParticipantInfo {
        &self.info
    }

    fn gather_to_host(
        &mut self,
        _slot: usize,
        _sub: usize,
        _epoch: u32,
        device_buffer: u64,
        host_dst: &mut [u8],
    ) -> Result<(), CollectiveError> {
        if host_dst.is_empty() {
            return Ok(());
        }
        let tensor = {
            let map = self.tensors.lock().expect("endpoint tensor map poisoned");
            map.get(&device_buffer).cloned().ok_or_else(|| {
                CollectiveError::Backend(format!(
                    "endpoint {} has no registered tensor for handle {device_buffer:#x}",
                    self.info.device_id
                ))
            })?
        };
        let bytes = tensor.read_to_host().map_err(|e| {
            CollectiveError::Backend(format!(
                "endpoint {} gather read_to_host failed: {e}",
                self.info.device_id
            ))
        })?;
        if bytes.len() < host_dst.len() {
            return Err(CollectiveError::InvalidShape(format!(
                "endpoint {} tensor byte length {} < gather payload {}",
                self.info.device_id,
                bytes.len(),
                host_dst.len()
            )));
        }
        host_dst.copy_from_slice(&bytes[..host_dst.len()]);
        Ok(())
    }

    fn scatter_from_host(
        &mut self,
        _slot: usize,
        _sub: usize,
        _epoch: u32,
        host_src: &[u8],
        device_buffer: u64,
    ) -> Result<(), CollectiveError> {
        if host_src.is_empty() {
            return Ok(());
        }
        let mut tensor = {
            let map = self.tensors.lock().expect("endpoint tensor map poisoned");
            map.get(&device_buffer).cloned().ok_or_else(|| {
                CollectiveError::Backend(format!(
                    "endpoint {} has no registered tensor for handle {device_buffer:#x}",
                    self.info.device_id
                ))
            })?
        };
        let tensor_bytes = usize::try_from(tensor.byte_len()).map_err(|_| {
            CollectiveError::InvalidShape("tensor byte length exceeds usize".into())
        })?;
        if tensor_bytes < host_src.len() {
            return Err(CollectiveError::InvalidShape(format!(
                "endpoint {} tensor byte length {tensor_bytes} < scatter payload {}",
                self.info.device_id,
                host_src.len()
            )));
        }
        if tensor_bytes == host_src.len() {
            tensor.write_from_host(host_src).map_err(|e| {
                CollectiveError::Backend(format!(
                    "endpoint {} scatter write_from_host failed: {e}",
                    self.info.device_id
                ))
            })?;
        } else {
            let mut full = tensor.read_to_host().map_err(|e| {
                CollectiveError::Backend(format!(
                    "endpoint {} scatter read-modify-write failed: {e}",
                    self.info.device_id
                ))
            })?;
            full[..host_src.len()].copy_from_slice(host_src);
            tensor.write_from_host(&full).map_err(|e| {
                CollectiveError::Backend(format!(
                    "endpoint {} scatter write_from_host failed: {e}",
                    self.info.device_id
                ))
            })?;
        }
        Ok(())
    }

    fn drain_slot(&mut self, _slot: usize, _epoch: u32) -> Result<(), CollectiveError> {
        // `Tensor::read_to_host` and `Tensor::write_from_host` synchronize
        // device-local completion before returning.
        Ok(())
    }
}

/// Non-empty per-rank container with zero heap indirection for `P == 1`.
enum PerRank<T> {
    Single(T),
    Multi(Vec<T>),
}

impl<T> PerRank<T> {
    fn from_vec(mut items: Vec<T>) -> Result<Self, String> {
        match items.len() {
            0 => Err("DeviceGroup requires at least one device".into()),
            1 => Ok(Self::Single(items.pop().expect("len == 1"))),
            _ => Ok(Self::Multi(items)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Multi(items) => items.len(),
        }
    }

    fn as_slice(&self) -> &[T] {
        match self {
            Self::Single(item) => std::slice::from_ref(item),
            Self::Multi(items) => items.as_slice(),
        }
    }

    fn first(&self) -> &T {
        match self {
            Self::Single(item) => item,
            Self::Multi(items) => &items[0],
        }
    }
}

/// Unified `P >= 1` device group pairing opened [`Device`] handles with their
/// [`CollectiveGroup`].
pub struct DeviceGroup {
    devices: PerRank<Device>,
    collectives: CollectiveGroup,
}

impl DeviceGroup {
    /// Construct the zero-overhead `P == 1` device group with
    /// `CollectiveGroup::Local` (0 pinned buffers, 0 waits, 0 AllReduce nodes).
    pub fn single(device: Device) -> Self {
        Self {
            devices: PerRank::Single(device),
            collectives: CollectiveGroup::local(),
        }
    }

    /// Construct a `P >= 1` device group with an explicit [`CollectiveGroup`].
    ///
    /// When `devices.len() == 1`, delegates to [`Self::single`] so `P == 1`
    /// never allocates collective buffers.
    pub fn new(devices: Vec<Device>, collectives: CollectiveGroup) -> Result<Self, String> {
        if devices.is_empty() {
            return Err("DeviceGroup requires at least one device".into());
        }
        if devices.len() == 1 {
            if !collectives.is_local() {
                return Err("P == 1 DeviceGroup must use CollectiveGroup::Local".into());
            }
            return Ok(Self::single(devices.into_iter().next().expect("len == 1")));
        }
        if collectives.rank_count() != devices.len() {
            return Err(format!(
                "CollectiveGroup rank count ({}) disagrees with DeviceGroup device count ({})",
                collectives.rank_count(),
                devices.len()
            ));
        }
        let devices = PerRank::from_vec(devices)?;
        Ok(Self {
            devices,
            collectives,
        })
    }

    /// Construct a `P >= 1` CUDA device group using `ordinals` in deterministic
    /// rank order `0..P-1`.
    pub fn cuda(
        devices: Vec<Device>,
        config: CudaCollectiveConfig,
    ) -> Result<Self, CollectiveError> {
        if devices.len() <= 1 {
            let device = devices.into_iter().next().ok_or(
                CollectiveError::RankCountMismatch {
                    expected: 1,
                    actual: 0,
                },
            )?;
            return Ok(Self::single(device));
        }
        if config.ordinals.len() != devices.len() {
            return Err(CollectiveError::RankCountMismatch {
                expected: devices.len(),
                actual: config.ordinals.len(),
            });
        }
        let collectives = CollectiveGroup::cuda(config)?;
        Self::new(devices, collectives).map_err(|_| CollectiveError::GraphMismatch)
    }

    /// Single-owner constructor for any `P >= 1` device list across all backends:
    /// - `P == 1`: zero-overhead [`Self::single`] (`CollectiveGroup::Local`,
    ///   0 host threads).
    /// - All `BackendName::Cuda`: [`CollectiveGroup::cuda`] preserving all
    ///   CUDA `DirectP2p` / `DirectGraph` / pipelined-prefill fast paths.
    /// - Any Vulkan, Metal, CPU, or mixed-vendor (`CUDA + Vulkan`, etc.) group:
    ///   [`CollectiveGroup::host_staged_cross_backend`] using
    ///   [`CudaHostStagedEndpoint`] for CUDA ranks and
    ///   [`DeviceHostStagedEndpoint`] for non-CUDA ranks.
    pub fn from_devices(devices: Vec<Device>) -> Result<Self, CollectiveError> {
        if devices.is_empty() {
            return Err(CollectiveError::RankCountMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if devices.len() == 1 {
            return Ok(Self::single(devices.into_iter().next().expect("len == 1")));
        }
        if devices
            .iter()
            .all(|dev| dev.info().backend() == BackendName::Cuda)
        {
            let mut ordinals = Vec::with_capacity(devices.len());
            for (rank, dev) in devices.iter().enumerate() {
                let ordinal = dev.cuda_ordinal().ok_or_else(|| {
                    CollectiveError::InvalidParticipant(format!(
                        "CUDA rank {rank} is missing a CUDA device ordinal"
                    ))
                })?;
                ordinals.push(ordinal);
            }
            return Self::cuda(devices, CudaCollectiveConfig::new(ordinals));
        }

        let config = HostStagedConfig::new();
        let mut endpoints: Vec<Box<dyn HostStagedEndpoint>> = Vec::with_capacity(devices.len());
        for (rank, dev) in devices.iter().enumerate() {
            if let Some(ordinal) = dev.cuda_ordinal() {
                endpoints.push(Box::new(CudaHostStagedEndpoint::new(
                    ordinal,
                    config.ring_slots,
                )?));
            } else {
                endpoints.push(Box::new(DeviceHostStagedEndpoint::new(rank, dev.clone())));
            }
        }
        let collectives = CollectiveGroup::host_staged_cross_backend(config, endpoints)?;
        Self::new(devices, collectives).map_err(CollectiveError::Backend)
    }

    /// Number of participating ranks (`P >= 1`).
    pub fn rank_count(&self) -> usize {
        self.devices.len()
    }

    /// True iff `P == 1`.
    pub fn is_single(&self) -> bool {
        self.devices.len() == 1
    }

    /// Rank 0's [`Device`].
    pub fn primary(&self) -> &Device {
        self.devices.first()
    }

    /// All devices in rank order `0..P-1`.
    pub fn devices(&self) -> &[Device] {
        self.devices.as_slice()
    }

    /// Rank `rank`'s [`Device`], or `None` if out of range.
    pub fn device(&self, rank: usize) -> Option<&Device> {
        self.devices.as_slice().get(rank)
    }

    /// The group's [`CollectiveGroup`] (`Local` when `P == 1`).
    pub fn collectives(&self) -> &CollectiveGroup {
        &self.collectives
    }

    /// Mutable access to the group's [`CollectiveGroup`].
    pub fn collectives_mut(&mut self) -> &mut CollectiveGroup {
        &mut self.collectives
    }
}
