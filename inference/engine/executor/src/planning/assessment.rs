//! Model-derived memory charges for metadata-only assessment.
//!
//! The standard assessment workload is one conversation at the fit depth,
//! the served context limit, on a clean load. Its charge is composed of
//! exact header terms (resident weights, history at the fit depth, recurrent
//! banks, the prepared programs' owner) and upper bounds taken from the same
//! checked class enumeration and slot multipliers production preparation
//! uses (graph pools and bound constants, the startup qualification/import
//! peak). The load planner and the state layout remain the authorities for
//! physical representations and codec planes; the platform policy owns each
//! domain's stable capacity and reserve.

use super::resources::{SlotCharge, history_row_bytes, recurrent_bank_bytes};
use super::{
    ComponentSelection, ModelLoadPlan, PlannedMethod, ResourceLimits,
};
use crate::assessment::{DomainFit, MemoryBreakdown, stage_timer};
use crate::memory::ClaimDemand;
use crate::platform::{DomainRole, is_unified_host};
use crate::{AttestedPrograms, GraphError};
use crate::inventory::{KernelSpecialization, TargetKernelCache};
use crate::programs::graph::draft::DraftCensus;
use std::sync::Arc;
use std::collections::HashSet;
use magnitude_family_contracts::ModelDefinition;
use magnitude_state::{BankCapacity, KvCodec, ModelStateLayout};
use seismic::BackendName;
use seismic::{DeviceTopology, Executor, Status, StoreId};
use std::num::NonZeroU64;

/// Per-component weight demands and optional binding constants for disjoint
/// phase composition:
/// - Phase B1a (target import): `target` (minus `deferred_bank_bytes`) only.
/// - Phase B1b (`bind_head` startup): `target + head + head_binding_constants`.
/// - Phase B2-Decode (serving with drafter): `target + head + head_binding_constants`
///   (plus `head_upload_peak_bytes` at bank floor when `vision` is present and
///   `head` cannot park to host RAM).
/// - Phase B2-Vision (serving with vision): `target` (at bank floor, since
///   elastic `CacheKind::Bank` slots shrink to floor) `+ vision +
///   vision_binding_constants + component_upload_bytes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComponentDemands {
    /// Target weights at the current bank slots (including any linked host tier).
    pub target: ClaimDemand,
    /// Unique drafter head weights not shared with target.
    pub head: ClaimDemand,
    /// Unique vision encoder weights not shared with target.
    pub vision: ClaimDemand,
    /// Device bytes of `head` bound constants (`owner 4`), allocated only while
    /// the drafter head is bound.
    pub head_binding_constants: u64,
    /// Device bytes of `vision` bound constants (`owner 5`), allocated only while
    /// the vision encoder is bound.
    pub vision_binding_constants: u64,
    /// Whether the drafter head's weights are all `Holding::Whole` and thus
    /// reversibly parkable to host RAM on split discrete GPUs (avoiding
    /// `head_upload_peak_bytes` on restore after a vision encode).
    pub head_parkable: bool,
}

impl ComponentDemands {
    /// Component demands with all weights attributed to the target component.
    pub fn target_only(target: ClaimDemand) -> Self {
        Self {
            target,
            ..Self::default()
        }
    }

    /// Derive per-component weight demands, optional binding constants
    /// (`owner 4` = head, `owner 5` = vision), and drafter parkability from
    /// `load` and certified `binding_constant_allocations`.
    pub fn from_load_and_constants(
        load: &ModelLoadPlan,
        binding_constant_allocations: &[(usize, u64)],
    ) -> Result<Self, String> {
        let [target, head, vision] = load.weight_demands()?;
        let (head_binding_constants, vision_binding_constants) =
            Self::optional_constants_from_allocations(binding_constant_allocations)?;
        Ok(Self {
            target,
            head,
            vision,
            head_binding_constants,
            vision_binding_constants,
            head_parkable: Self::head_is_parkable(load),
        })
    }

    pub(crate) fn head_is_parkable(load: &ModelLoadPlan) -> bool {
        load.head()
            .is_some_and(|w| !w.is_empty() && w.iter().all(|p| p.streamed().is_none()))
    }

    pub(crate) fn optional_constants_from_allocations(
        binding_constant_allocations: &[(usize, u64)],
    ) -> Result<(u64, u64), String> {
        let mut head = 0u64;
        let mut vision = 0u64;
        for &(owner, bytes) in binding_constant_allocations {
            match owner {
                4 => {
                    head = head
                        .checked_add(bytes)
                        .ok_or_else(|| "head binding constant bytes overflow".to_owned())?;
                }
                5 => {
                    vision = vision
                        .checked_add(bytes)
                        .ok_or_else(|| "vision binding constant bytes overflow".to_owned())?;
                }
                _ => {}
            }
        }
        Ok((head, vision))
    }

    pub fn has_head(self, head_upload_peak_bytes: u64) -> bool {
        self.head != ClaimDemand::default()
            || self.head_binding_constants > 0
            || head_upload_peak_bytes > 0
    }

    pub fn has_vision(self, component_upload_bytes: u64) -> bool {
        self.vision != ClaimDemand::default()
            || self.vision_binding_constants > 0
            || component_upload_bytes > 0
    }

    /// Target weights at the bank floor (excluding elastic `deferred_bank_bytes`
    /// in device storage).
    pub fn target_floor(self, deferred_bank_bytes: u64) -> Result<ClaimDemand, String> {
        let device = self
            .target
            .device
            .checked_sub(deferred_bank_bytes)
            .ok_or_else(|| "deferred bank bytes exceed target device weight bytes".to_owned())?;
        Ok(ClaimDemand {
            device,
            ..self.target
        })
    }

    /// Sum of optional binding constants (`head + vision`), which are excluded
    /// from target-only prepared resources and added back per active phase.
    pub fn optional_binding_constants(self) -> Result<u64, String> {
        self.head_binding_constants
            .checked_add(self.vision_binding_constants)
            .ok_or_else(|| "optional binding constant bytes overflow".to_owned())
    }

    /// Peak simultaneously resident weight demand across Phase B2-Decode
    /// (`target + head`) and Phase B2-Vision (`target_floor + vision`).
    pub fn peak_weight_demand(
        self,
        deferred_bank_bytes: u64,
        component_upload_bytes: u64,
    ) -> Result<ClaimDemand, String> {
        let decode = self
            .target
            .checked_plus(self.head)
            .ok_or_else(|| "decode weight demand overflows".to_owned())?;
        if !self.has_vision(component_upload_bytes) {
            return Ok(decode);
        }
        let vision = self
            .target_floor(deferred_bank_bytes)?
            .checked_plus(self.vision)
            .ok_or_else(|| "vision weight demand overflows".to_owned())?;
        let decode_bytes = decode
            .checked_bytes()
            .ok_or_else(|| "decode weight demand overflows".to_owned())?;
        let vision_bytes = vision
            .checked_bytes()
            .ok_or_else(|| "vision weight demand overflows".to_owned())?;
        Ok(if vision_bytes > decode_bytes {
            vision
        } else {
            decode
        })
    }

    /// Device bytes committed before block-packing slack. The target's
    /// constants and startup state are shared across decode and vision.
    pub(crate) fn peak_committed_device_bytes(
        self,
        deferred_bank_bytes: u64,
        bindings: &[(usize, u64)],
        startup_state_bytes: u64,
    ) -> Result<u64, String> {
        let overflow = || "device commitment overflows".to_owned();
        let shared = bindings.iter()
            .filter(|&&(owner, _)| owner == 3)
            .try_fold(startup_state_bytes, |total, &(_, bytes)| total.checked_add(bytes))
            .ok_or_else(overflow)?;
        let decode = self.target.device
            .checked_add(self.head.device)
            .and_then(|bytes| bytes.checked_add(self.head_binding_constants))
            .ok_or_else(overflow)?;
        let vision = self.target_floor(deferred_bank_bytes)?.device
            .checked_add(self.vision.device)
            .and_then(|bytes| bytes.checked_add(self.vision_binding_constants))
            .ok_or_else(overflow)?;
        shared.checked_add(decode.max(vision)).ok_or_else(overflow)
    }
}

/// Exact resident and per-state terms of the standard workload, derived
/// without opening a device or reading tensor payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssessmentMemoryTerms {
    pub target_weights: u64,
    pub head_weights: u64,
    pub vision_weights: u64,
    pub history_per_token: u64,
    pub recurrent_per_bank: u64,
    /// Recurrent banks the workload's conversations hold: each one's
    /// accepted bank, every in-flight successor the planned lookahead keeps
    /// and the checkpoints the prefix cache retains of it, and the pristine
    /// seed.
    pub recurrent_banks: u64,
    pub fit_depth: u64,
    /// The workload's conversations (`ResourceLimits::conversations`), each
    /// at the fit depth.
    pub conversations: u64,
    /// Host-resident gathered tables (model-family plan §3.7): claims in the
    /// system-RAM domain, never device weights.
    pub host_table_bytes: u64,
    /// Complete physical weight demand of every selected component.
    pub weight_demand: ClaimDemand,
    /// Per-component weight demands for disjoint phase composition.
    pub components: ComponentDemands,
    /// Device bytes of a streamed expert bank's slots above its floor, which
    /// are claimed and opened only after `upload_window` is released and
    /// therefore never coexist with `target_upload_peak_bytes`.
    pub deferred_bank_bytes: u64,
}

/// Peak runtime storage claimed by a single max-class vision encode
/// (`VisionPool` activation workspace, upload region, output
/// buffers, and incremental recorded graph memory), allocated lazily on
/// `provision_vision` and disjoint from `component_upload_bytes` (lazy
/// vision weight import staging).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisionGraphRuntimeBounds {
    /// Device-only storage: `workspace_bytes + output_bytes + graph_demand.device`.
    pub device_bytes: u64,
    /// Host-written input bytes read directly by the program.
    pub upload_region_bytes: u64,
    /// Incremental recorded-graph upload-contract bytes (`graph_demand.upload`).
    pub recorded_upload_bytes: u64,
}

impl VisionGraphRuntimeBounds {
    /// Store-agnostic total bytes of one max-class vision encode across device
    /// and upload contracts (used on unified memory and in `compose_components`).
    pub fn total_bytes(self) -> Result<u64, String> {
        self.device_bytes
            .checked_add(self.upload_region_bytes)
            .and_then(|bytes| bytes.checked_add(self.recorded_upload_bytes))
            .ok_or_else(|| "vision runtime graph byte count overflows".to_owned())
    }

    /// Decompose one max-class vision encode into `(device_bytes, host_bytes)`
    /// for `(topology, executor)` using the same upload contract as
    /// `VisionPool::activation_demand` and `split_graph_upload_adjustment`.
    pub fn placed(
        self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<(u64, u64), String> {
        if self.device_bytes == 0
            && self.upload_region_bytes == 0
            && self.recorded_upload_bytes == 0
        {
            return Ok((0, 0));
        }
        let device = self.device_bytes;
        let upload = self.upload_region_bytes
            .checked_add(self.recorded_upload_bytes)
            .ok_or_else(|| "vision runtime upload byte count overflows".to_owned())?;
        let placed = StoreDemands::from_claim_demand(
            topology,
            executor,
            ClaimDemand {
                device,
                upload,
                ..Default::default()
            },
        )?;
        Ok((placed.device_bytes(), placed.host_store_bytes().unwrap_or(0)))
    }
}

/// Upper bounds for every nonresident charge of a clean load. The prepared
/// resources (`prepared_resource_bytes`) are all steady native holdings: the
/// prepared programs' owner, the graph pools with their output, upload
/// regions and bound constants, recorded graphs and the worker's device
/// bytes; `qualification_peak_bytes` is the Phase A qualification fixture
/// peak (disjoint from weights, graph pools, and state); `target_upload_peak_bytes`
/// is the target-only upload window held during target import; `component_upload_bytes`
/// is the import peak of an optional component a served request loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssessmentMemoryBounds {
    /// Every graph pool and bound constant
    /// (`AssessmentGraphResourceBounds::total_bytes`).
    pub graph_bytes: u64,
    /// Host-written bytes included in graph_bytes, placed under Upload.
    pub graph_upload_bytes: u64,
    /// Host-readable storage included in graph_bytes, placed under Shared.
    pub graph_shared_bytes: u64,
    /// What the startup graphs (`AssessmentGraphResourceBounds::recorded_graphs`)
    /// hold on the planned device, in its device and upload storage.
    pub recorded_graph_bytes: u64,
    /// The part of `recorded_graph_bytes` in its upload storage.
    pub recorded_graph_upload_bytes: u64,
    /// Phase A program qualification fixture peak (runs beside
    /// `AttestedPrograms::DEVICE_BYTES` and is dropped before weights, graph
    /// pools, or state are allocated).
    pub qualification_peak_bytes: u64,
    /// Target-only upload window held during target weight import (never
    /// includes `head` or lazy `vision` upload peaks).
    pub target_upload_peak_bytes: u64,
    /// Drafter head upload window held during startup `bind_head` (Phase B1b),
    /// after `target_upload_peak_bytes` is released and before serving grows
    /// KV history (`state_slab_bytes`).
    pub head_upload_peak_bytes: u64,
    /// Import upload peak of a lazy optional component (`vision`) loaded
    /// during serving when a request first needs it.
    pub component_upload_bytes: u64,
    /// Max-class runtime `VisionPool` storage (workspace + sync + upload +
    /// output + incremental recorded graph) claimed lazily on `provision_vision`
    /// in Phase B2-Vision, disjoint from `component_upload_bytes`.
    pub vision_runtime_graph: VisionGraphRuntimeBounds,
    /// Host memory retained by prepared state-copy handles.
    pub sealed_graph_host_bytes: SealedGraphHostBytes,
    /// Separate static binding storage, if owned outside the prepared programs.
    pub bound_graph_host_bytes: u64,
    /// Host heap of the drafter's graphs
    /// (`AssessmentGraphResourceBounds::drafter_graph_host_bytes`).
    pub drafter_graph_host_bytes: u64,
    pub host_process: HostProcessBytes,
    pub device_process: DeviceProcessBytes,
}

impl AssessmentMemoryBounds {
    /// Every steady native holding: the prepared programs' owner
    /// ([`AttestedPrograms::DEVICE_BYTES`]), the graph pools and bound
    /// constants, recorded graphs and the worker's device bytes.
    pub fn prepared_resource_bytes(&self) -> Result<u64, String> {
        [
            AttestedPrograms::DEVICE_BYTES,
            self.graph_bytes,
            self.recorded_graph_bytes,
            self.device_process.bytes()?,
        ]
        .into_iter()
        .try_fold(0u64, |total, bytes| total.checked_add(bytes))
        .ok_or_else(|| "assessment prepared resource bound overflow".to_owned())
    }

    /// Peak device memory held during Phase A (program preparation and
    /// qualification), before any model weights, graph pools, or state exist.
    pub fn qualification_phase_bytes(&self) -> Result<u64, String> {
        AttestedPrograms::DEVICE_BYTES
            .checked_add(self.qualification_peak_bytes)
            .and_then(|bytes| bytes.checked_add(self.device_process.context))
            .and_then(|bytes| bytes.checked_add(self.device_process.programs))
            .ok_or_else(|| "assessment qualification phase bound overflow".to_owned())
    }
}

/// Process reservations constrain admission. Even a backend fit describes
/// recorded workers only and cannot certify the footprint of a future PID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessReservationBasis {
    /// No additional process reservation against this store.
    AccountedElsewhere,
    /// Derived from loads on the named backend or driver family.
    BackendFit,
    /// At least one term is an operational allowance without a local fit.
    UnmeasuredPolicy,
}

/// Extra device process reservation. The allocator replay owns slack
/// independently of the driver policy for context and program objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceProcessBytes {
    pub basis: ProcessReservationBasis,
    pub context: u64,
    pub programs: u64,
    pub slack: u64,
}

/// Driver reservation coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceProcessCosts {
    context: u64,
    per_kernel: u64,
    basis: ProcessReservationBasis,
}

impl DeviceProcessCosts {
    /// Measured by the rig's memory procedure at `--backend cuda|vulkan`
    /// (`inference/evaluation/rig`, `host/memory.py`) on an A10G, an L40S
    /// and an A10 (CUDA), a Radeon PRO V710 (Vulkan, Linux RADV and Windows
    /// AMDVLK), and a GTX 1060 6 GB (Vulkan, Linux NVIDIA proprietary).
    ///
    /// CUDA: what the device lost beyond what the engine holds (`held`) is
    /// the process's context (within 20 MB), and the usable capacity
    /// already excludes it: measured on the device at discovery, and under
    /// WDDM the free figure read after the context exists, which also
    /// excludes WDDM's own share. It is not charged again. Kernel modules
    /// showed no device cost. Their stack is the driver's per-thread stack
    /// reservation, which every context makes when it is retained
    /// (`seismic_cuda`'s reserved stack), so the capacity excludes it too.
    ///
    /// Vulkan: the device's creation takes from the heap or budget that is
    /// the capacity, and the driver objects beyond the charge grow with the
    /// prepared kernels, varying by Vulkan driver implementation
    /// (`VkDriverId` encoded in `seismic::Identity::driver` as
    /// `"vulkan driver <id> version ..."`):
    /// - `VK_DRIVER_ID_NVIDIA_PROPRIETARY` (4): measured 6.5 MB context and
    ///   0.33 MB/kernel on Linux GTX 1060, and 13.7 MB context and
    ///   0.70 MB/kernel on Linux GTX 1650 (driver 615.71.09); budgeted at
    ///   16 MB + 1.0 MB/kernel.
    /// - `VK_DRIVER_ID_MESA_RADV` (3): measured 67 MB context and 3.5 MB/kernel
    ///   on Linux Radeon PRO V710.
    /// - `VK_DRIVER_ID_AMD_PROPRIETARY` (1) measured
    ///   74 MB context and 7.5 MB/kernel on Windows Radeon PRO V710.
    ///
    /// The block allocator holds free space beside the charge; it depends on
    /// the order of allocations, not on a count the plan fixes. Both CUDA and
    /// Vulkan size every block within the room the store's own account and
    /// live heap budget have left (`charge_block_for` + `Entry::remaining_claim_bytes`
    /// and `trim_for_room`), stepping down or holding only its allocation when
    /// tight, so a shared block's free space is taken only from room no charge
    /// needs and the next allocation that fits goes there. What no allocation
    /// can reuse is the tail of a block an allocation holds as its own
    /// (`takes_own_block`) or clamped shared-block granularity slack, which
    /// the weights' replay gives (`DeviceProcessBytes::derive_for_driver`), so
    /// both CUDA and Vulkan have zero flat block slack. Metal and the CPU are
    /// unified: their kernels and runtime are measured in the worker's host bytes.
    fn of(backend: BackendName, driver: Option<&str>) -> Self {
        match backend {
            BackendName::Metal | BackendName::Cpu | BackendName::Cuda => Self {
                context: 0,
                per_kernel: 0,
                basis: ProcessReservationBasis::AccountedElsewhere,
            },
            BackendName::Vulkan => {
                let (context, per_kernel, basis) = match vulkan_driver_id(driver) {
                    Some(VK_DRIVER_ID_NVIDIA_PROPRIETARY) =>
                        (VULKAN_NVIDIA_CONTEXT, VULKAN_NVIDIA_PER_KERNEL, ProcessReservationBasis::BackendFit),
                    Some(VK_DRIVER_ID_MESA_RADV) =>
                        (VULKAN_RADV_CONTEXT, VULKAN_RADV_PER_KERNEL, ProcessReservationBasis::BackendFit),
                    Some(VK_DRIVER_ID_AMD_PROPRIETARY) =>
                        (VULKAN_AMD_CONTEXT, VULKAN_AMD_PER_KERNEL, ProcessReservationBasis::BackendFit),
                    // Existing Vulkan admission allowance for other or unidentified
                    // drivers. No device measurement is implied for those workers.
                    _ => (VULKAN_AMD_CONTEXT, VULKAN_AMD_PER_KERNEL, ProcessReservationBasis::UnmeasuredPolicy),
                };
                Self { context, per_kernel, basis }
            }
        }
    }
}

/// Khronos `VkDriverId` values encoded by `seismic-vulkan` in
/// `seismic::Identity::driver` (`"vulkan driver <id> version ..."`).
const VK_DRIVER_ID_AMD_PROPRIETARY: i32 = 1;
const VK_DRIVER_ID_MESA_RADV: i32 = 3;
const VK_DRIVER_ID_NVIDIA_PROPRIETARY: i32 = 4;

fn vulkan_driver_id(driver: Option<&str>) -> Option<i32> {
    driver?
        .strip_prefix("vulkan driver ")?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

const VULKAN_AMD_CONTEXT: u64 = 74_000_000;
const VULKAN_AMD_PER_KERNEL: u64 = 7_500_000;
const VULKAN_RADV_CONTEXT: u64 = 67_000_000;
const VULKAN_RADV_PER_KERNEL: u64 = 3_500_000;
const VULKAN_NVIDIA_CONTEXT: u64 = 16_000_000;
const VULKAN_NVIDIA_PER_KERNEL: u64 = 1_000_000;

impl DeviceProcessBytes {
    /// The device bytes of a load on `executor` (with optional topology driver
    /// string) that prepares `kernels` native kernels (`HostProcessBytes::kernels`)
    /// and whose weights allocate `allocations` of the device's memory in order
    /// (`ModelLoadPlan::device_allocations`). The replay determines stranded space.
    pub fn derive_for_driver(
        executor: &Executor,
        driver: Option<&str>,
        kernels: u64,
        allocations: impl IntoIterator<Item = (usize, u64)>,
        spare_budget: Option<u64>,
    ) -> Result<Self, String> {
        let costs = DeviceProcessCosts::of(executor.backend(), driver);
        let stranded = replayed_stranded_bytes(executor, allocations, spare_budget)?;
        Ok(Self {
            basis: costs.basis,
            context: costs.context,
            programs: costs
                .per_kernel
                .checked_mul(kernels)
                .ok_or("prepared program device bytes overflow")?,
            slack: stranded,
        })
    }

    /// Use the driver reported by the selected executor.
    pub fn derive(
        executor: &Executor,
        kernels: u64,
        allocations: impl IntoIterator<Item = (usize, u64)>,
        spare_budget: Option<u64>,
    ) -> Result<Self, String> {
        Self::derive_for_driver(executor, Some(executor.driver()), kernels, allocations, spare_budget)
    }

    /// Re-evaluate block-packing `slack` for updated `allocations` and
    /// `spare_budget`, preserving this device's already-derived `context` and
    /// `programs` bytes.
    pub fn with_replayed_slack(
        self,
        executor: &Executor,
        allocations: impl IntoIterator<Item = (usize, u64)>,
        spare_budget: Option<u64>,
    ) -> Result<Self, String> {
        let stranded = replayed_stranded_bytes(executor, allocations, spare_budget)?;
        Ok(Self {
            slack: stranded,
            ..self
        })
    }

    pub fn bytes(&self) -> Result<u64, String> {
        self.context
            .checked_add(self.programs)
            .and_then(|bytes| bytes.checked_add(self.slack))
            .ok_or_else(|| "worker device bytes overflow".to_owned())
    }
}

/// Exact device backing bytes a ledger owner making `allocations` requires
/// under `executor`'s block allocator (`seismic::replay_device_blocks`), using
/// the same `with_owner_claims` + `with_spare_budget` halving rule as runtime
/// `charge_block_for` and [`DeviceProcessBytes::derive`].
///
/// `available_room` is the live device room *before* committing `allocations`
/// (with any coexisting other claims already deducted); post-commit spare is
/// derived once here as `available_room - sum(allocations)`.
///
/// Propagates arithmetic overflow as `Err(...)` (never silently returning an
/// unroundable logical size).
pub fn device_claim_bytes_for_allocations(
    executor: &Executor,
    allocations: impl IntoIterator<Item = u64>,
    available_room: Option<u64>,
) -> Result<u64, String> {
    let allocs: Vec<u64> = allocations.into_iter().filter(|&b| b > 0).collect();
    let mut logical = 0u64;
    for &b in &allocs {
        logical = logical
            .checked_add(b)
            .ok_or_else(|| "device claim logical bytes overflow".to_owned())?;
    }
    if logical == 0 {
        return Ok(0);
    }
    let spare_budget = available_room.map(|room| room.saturating_sub(logical));
    let stranded = replayed_stranded_bytes(
        executor,
        allocs.into_iter().map(|bytes| (0usize, bytes)),
        spare_budget,
    )?;
    logical
        .checked_add(stranded)
        .ok_or_else(|| "device claim backing bytes overflow".to_owned())
}

/// Price the device claim for `claim_bank_growth`, distinguishing already
/// physically-priced granule pool charges (`pooled_demand`) from incremental
/// unpooled logical device allocations:
/// - When `defer_bank_floor` is `true` (tiered), `floor_demand` excluded the
///   bank, so `bank_growth` owns the full bank's `unpooled_device_allocations`.
/// - When `defer_bank_floor` is `false` (non-tiered), `floor_demand` already
///   claimed `floor_bank`'s layout, floor, shared stage, and floor-sized slab
///   tables, so `bank_growth` owns only the incremental slab-table deltas
///   above `floor_bank` (empty when `slots == floor`, yielding `Ok(0)`).
pub fn bank_growth_device_claim_bytes(
    executor: &Executor,
    candidate_bank: &super::ExpertBankPlan,
    floor_bank: &super::ExpertBankPlan,
    growth_device_logical: u64,
    defer_bank_floor: bool,
    live_room: u64,
) -> Result<u64, String> {
    if growth_device_logical == 0 {
        return Ok(0);
    }
    let unpooled_allocs: Vec<u64> = if defer_bank_floor {
        candidate_bank.unpooled_device_allocations()?
    } else {
        let cand_tables = candidate_bank.slab_table_device_allocations()?;
        let floor_tables = floor_bank.slab_table_device_allocations()?;
        cand_tables
            .into_iter()
            .zip(floor_tables)
            .filter_map(|(cand, floor)| cand.checked_sub(floor).filter(|&delta| delta > 0))
            .collect()
    };
    let unpooled_logical = unpooled_allocs
        .iter()
        .try_fold(0u64, |acc, &bytes| acc.checked_add(bytes))
        .ok_or_else(|| "bank unpooled device bytes overflow".to_owned())?;
    let pooled_device = growth_device_logical
        .checked_sub(unpooled_logical)
        .ok_or_else(|| "bank growth device bytes underflow unpooled allocations".to_owned())?;
    let unpooled_backing = device_claim_bytes_for_allocations(
        executor,
        unpooled_allocs,
        Some(live_room.saturating_sub(pooled_device)),
    )?;
    pooled_device
        .checked_add(unpooled_backing)
        .ok_or_else(|| "bank growth backing bytes overflow".to_owned())
}

/// What `executor`'s blocks holding `(owner, bytes)` allocations, in order,
/// placed by its own per-entry block rule with per-owner claim bounds and
/// optional store `spare_budget`, leave stranded:
/// 0 where the device's memory is the host's. When both drafter (`1`/`4`) and
/// vision (`2`/`5`) owners are present, replays the mutually-exclusive Decode
/// (`0, 1, 3, 4`) and Vision (`0, 2, 3, 5`) phases separately and returns the
/// larger stranded slack.
fn replayed_stranded_bytes(
    executor: &Executor,
    allocations: impl IntoIterator<Item = (usize, u64)>,
    spare_budget: Option<u64>,
) -> Result<u64, String> {
    let allocations: Vec<(usize, u64)> = allocations.into_iter().collect();
    let has_head = allocations.iter().any(|&(owner, _)| owner == 1 || owner == 4);
    let has_vision = allocations.iter().any(|&(owner, _)| owner == 2 || owner == 5);
    if has_head && has_vision {
        let decode: Vec<(usize, u64)> = allocations
            .iter()
            .copied()
            .filter(|&(owner, _)| owner != 2 && owner != 5)
            .collect();
        let vision: Vec<(usize, u64)> = allocations
            .iter()
            .copied()
            .filter(|&(owner, _)| owner != 1 && owner != 4)
            .collect();
        let decode_stranded = seismic::replay_device_blocks(executor, &decode, spare_budget)?;
        let vision_stranded = seismic::replay_device_blocks(executor, &vision, spare_budget)?;
        return Ok(decode_stranded.max(vision_stranded));
    }
    seismic::replay_device_blocks(executor, &allocations, spare_budget)
}

/// Host admission allowance beyond the plan's holdings. The worker's
/// observed footprint remains the authority once its process exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostProcessBytes {
    pub basis: ProcessReservationBasis,
    pub runtime: u64,
    pub vocabulary: u64,
    pub programs: u64,
    pub vision: u64,
    /// The native kernels the load prepares (`kernel_inventory`), the count
    /// `programs` is priced on.
    pub kernels: u64,
}

/// Worker admission coefficients and their scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostProcessCosts {
    basis: ProcessReservationBasis,
    runtime: u64,
    per_token: u64,
    per_kernel: u64,
    vision: u64,
}

impl HostProcessCosts {
    /// The host bytes of `kernels` prepared native programs: a load's worker's and a measurement
    /// job's alike.
    fn programs(&self, kernels: u64) -> Result<u64, String> {
        self.per_kernel
            .checked_mul(kernels)
            .ok_or_else(|| "prepared program host bytes overflow".to_owned())
    }

    /// The CPU and Metal fits use recorded loads. The process
    /// footprint at load end less everything the plan holds then is the
    /// worker's own memory, and the costs are the least-overestimating ones
    /// under which no measured load exceeds its plan.
    ///
    /// Procedure (`inference/evaluation/rig`, `instruments/memory.py`):
    /// the rig's memory instrument at `--backend metal|cpu --model M` loads one
    /// model plain in a worker process (`magnitude-harness memory`) and sets its own memory at
    /// load end against its charge; `python -m magnitude_rig.host.memory
    /// --fit` over the runs' `host-costs.json` fits the costs to every load.
    ///
    /// Runtime, vocabulary and kernel costs: an M4 Pro (macOS 15.7.9),
    /// 2026-10-23, from the Q4 targets of MiniCPM5 1B and 2B, MiniCPM-V 4.7
    /// 1B, LFM2.5 2.6B, Qwen3.5 4B and Gemma 4 E2B QAT, once on Metal and
    /// twice on the CPU (identical CPU loads differ by up to 17 MB), each
    /// load's storage equal to its plan's term by term (a load's own memory
    /// holds none of it), and no prepared kernel holding its entry's
    /// lowered program or a copy of the module's sources. Each measured
    /// load's own memory is at most its charge, by 0 to 104 MB on Metal and
    /// 0 to 268 MB on the CPU, the costs the fit's rounded up to the
    /// kilobyte. Six models do not separate the three costs well: the fit
    /// puts the CPU's runtime cost at zero.
    ///
    /// Metal's vision cost is from an M4 Max (macOS 15.5): what Qwen3.5 2B's
    /// and Gemma 4 E2B's workers held after their first image beyond
    /// everything else their plans hold, the two within 2 %. The CPU's
    /// vision is not measured and takes Metal's.
    ///
    /// CUDA and Vulkan hold their workers' host bytes in host RAM beside
    /// a dedicated device, not measured there; they take Metal's.
    fn of(backend: BackendName, vision: bool) -> Self {
        let metal = Self {
            basis: ProcessReservationBasis::BackendFit,
            runtime: METAL_RUNTIME,
            per_token: METAL_PER_TOKEN,
            per_kernel: METAL_PER_KERNEL,
            vision: METAL_VISION,
        };
        match backend {
            BackendName::Metal => metal,
            BackendName::Vulkan | BackendName::Cuda => Self {
                basis: ProcessReservationBasis::UnmeasuredPolicy,
                ..metal
            },
            BackendName::Cpu => Self {
                basis: if vision {
                    ProcessReservationBasis::UnmeasuredPolicy
                } else {
                    ProcessReservationBasis::BackendFit
                },
                runtime: CPU_RUNTIME,
                per_token: CPU_PER_TOKEN,
                per_kernel: CPU_PER_KERNEL,
                ..metal
            },
        }
    }
}

/// What a measurement job's worker holds beyond what its points lay out, in its device's
/// storage: its device bytes for `kernels` programs (`DeviceProcessBytes`), and where that
/// storage is host RAM (`host`, a unified device), its runtime and programs' host bytes
/// (`HostProcessCosts`), which a load's worker is charged for the same.
pub fn measurement_process_bytes(
    executor: &Executor,
    kernels: u64,
    host: bool,
) -> Result<u64, String> {
    let device = DeviceProcessBytes::derive_for_driver(executor, Some(executor.driver()), kernels, [], None)?.bytes()?;
    if !host {
        return Ok(device);
    }
    let costs = HostProcessCosts::of(executor.backend(), false);
    costs
        .programs(kernels)?
        .checked_add(costs.runtime)
        .and_then(|bytes| bytes.checked_add(device))
        .ok_or_else(|| "measurement process bytes overflow".to_owned())
}

const METAL_RUNTIME: u64 = 80_992_000;
const METAL_PER_TOKEN: u64 = 612;
const METAL_PER_KERNEL: u64 = 5_443_000;
const METAL_VISION: u64 = 210_000_000;
const CPU_RUNTIME: u64 = 0;
const CPU_PER_TOKEN: u64 = 1_452;
const CPU_PER_KERNEL: u64 = 6_045_000;

impl HostProcessBytes {
    /// The runtime prepares the same typed catalog whose distinct inputs
    /// formation inventories. Price it once regardless of repeated use.
    pub(crate) fn from_graph_bounds(
        definition: &ModelDefinition,
        programs: &super::ProgramPlan,
        graph: &AssessmentGraphResourceBounds,
        backend: BackendName,
    ) -> Result<Self, String> {
        stage_timer::time_stage(|t, ns| t.host_process_ns += ns, || {
            let imports = crate::native::ImportKernels::specializations(programs);
            let count = graph.all_kernels(&imports).collect::<HashSet<_>>().len();
            Self::from_kernel_count(definition, programs, backend, count as u64)
        })
    }

    fn from_kernel_count(
        definition: &ModelDefinition,
        programs: &super::ProgramPlan,
        backend: BackendName,
        kernels: u64,
    ) -> Result<Self, String> {
        let costs = HostProcessCosts::of(backend, programs.vision().is_some());
        Ok(Self {
            basis: costs.basis,
            runtime: costs.runtime,
            vocabulary: costs
                .per_token
                .checked_mul(definition.decoder.vocabulary)
                .ok_or("vocabulary host bytes overflow")?,
            programs: costs.programs(kernels)?,
            vision: if programs.vision().is_some() {
                costs.vision
            } else {
                0
            },
            kernels,
        })
    }

    pub fn bytes(&self) -> Result<u64, String> {
        self.runtime
            .checked_add(self.vocabulary)
            .and_then(|bytes| bytes.checked_add(self.programs))
            .and_then(|bytes| bytes.checked_add(self.vision))
            .ok_or_else(|| "worker host bytes overflow".to_owned())
    }
}

/// Bounds on program storage retained on the host. The state-copy handle
/// array has a known size from its distinct prepared elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SealedGraphHostBytes {
    /// No load holds more: what a load is held to a domain's capacity by
    /// (`AssessmentMemoryCharge::assess_fit`).
    pub at_most: u64,
    /// No load holds fewer: what is held to the load's own planned holding
    /// reads this (`HostPeak::sealed_graphs`).
    pub at_least: u64,
}

/// Header-derived charges that are known before graph formation.
/// `qualification_peak_bytes` is the Phase A program qualification fixture
/// peak (disjoint from weights, graph pools, and state);
/// `target_upload_peak_bytes` is the target-only upload window held during
/// target import (Phase B1a); `head_upload_peak_bytes` is the drafter head's
/// upload window held during startup `bind_head` (Phase B1b, after target
/// upload is released and before serving grows KV history);
/// `component_upload_bytes` is the import upload a lazy serving component
/// (`vision`) claims beside its weights when a request first needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssessmentHeaderBounds {
    pub qualification_peak_bytes: u64,
    pub target_upload_peak_bytes: u64,
    pub head_upload_peak_bytes: u64,
    pub component_upload_bytes: u64,
}

/// The standard workload's charge in each memory role a load touches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssessmentMemoryCharge {
    /// Weights and slab-rounded state at the fit depth, all exact.
    pub exact_resident_bytes: u64,
    /// The workload's state at the fit depth, part of `exact_resident_bytes`.
    pub state_bytes: u64,
    /// The state a load allocates at startup.
    pub startup_state_bytes: u64,
    pub bounds: AssessmentMemoryBounds,
    /// What the device's allocation domain holds while the loaded model
    /// serves at the fit depth: the weights, every prepared resource and the
    /// workload's state. A first load's tuning holds no more than this.
    pub serving_bytes: u64,
    /// Everything the device's allocation domain holds at the Phase B
    /// (target load / serving) peak: `max(loading_phase_bytes, serving_phase_bytes)`.
    pub phase_b_allocation_bytes: u64,
    /// Everything the device's allocation domain holds at the clean-load peak:
    /// `max(qualification_phase_bytes, phase_b_allocation_bytes)`.
    pub allocation_bytes: u64,
    /// Host RAM a dedicated device's staged import holds at its peak.
    pub staging_bytes: u64,
    /// Host-resident tables: system RAM, which is the allocation domain of a
    /// unified-memory device and the staging domain of a dedicated one.
    pub host_table_bytes: u64,
    /// Complete physical weight demand (peak simultaneously resident across
    /// mutually-exclusive auxiliary phases), part of `allocation_bytes`: each
    /// allocation in the storage it lies in (`assess_fit`).
    pub weight_demand: ClaimDemand,
    /// Per-component weight demands and optional binding constants for disjoint
    /// phase accounting (`B1a`, `B1b`, `B2-Decode`, `B2-Vision`). `Some(...)`
    /// for all composed charges; `None` only for synthetic struct-literal
    /// fixtures in tests.
    pub components: Option<ComponentDemands>,
    /// Device bytes of a streamed expert bank's slots above its floor, which
    /// never coexist with `target_upload_peak_bytes` or `vision` serving.
    pub deferred_bank_bytes: u64,
    /// Per-owner device binding-constant allocation extents `(owner, bytes)`
    /// included in `bounds.device_process` alongside `ModelLoadPlan::device_allocations()`.
    pub binding_constant_allocations: Vec<(usize, u64)>,
    /// Extra flight, table and bank storage above the startup slot count.
    pub idle_class_demand: ClaimDemand,
    /// Maximum prompt places admitted together when opening a group.
    pub held_pass: super::PassLaunches,
    /// Largest single allocation among the program tensors, weights,
    /// upload staging, state tables, pool blocks and expert-bank storage.
    pub largest_single_allocation_bytes: u64,
}

/// Per-store memory demand decomposed from [`AssessmentMemoryCharge`] and the
/// executor's store contracts: the single owner read by assessment,
/// `StableRoom`, `PlanningRoom`, and `SettleRoom`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreDemands {
    /// Unified memory where host RAM is the allocation store (Metal, CPU).
    /// `device` is the device allocation peak (`allocation_bytes`, wired on
    /// Apple Silicon Metal) and `host` is unwired host-side heap/process bytes
    /// (`host_bytes`, bounded by physical host RAM supply rather than Metal's
    /// wired ceiling).
    Unified { device: u64, host: u64 },
    /// Split device VRAM and system RAM stores (discrete CUDA / Vulkan).
    Split { device: u64, host: u64 },
}

impl StoreDemands {
    /// Total bytes required in the allocation store (`device + host` on
    /// unified, `device` on split).
    pub fn allocation_bytes(self) -> u64 {
        match self {
            Self::Unified { device, host } => device.saturating_add(host),
            Self::Split { device, .. } => device,
        }
    }

    /// Bytes required in device/wired storage (`device` on both unified and
    /// split).
    pub fn device_bytes(self) -> u64 {
        match self {
            Self::Unified { device, .. } | Self::Split { device, .. } => device,
        }
    }

    /// Bytes required in host RAM when host RAM is a separate store (`Some(host)`
    /// on split, `None` on unified).
    pub fn host_store_bytes(self) -> Option<u64> {
        match self {
            Self::Unified { .. } => None,
            Self::Split { host, .. } => Some(host),
        }
    }

    /// Place a per-contract `ClaimDemand` into per-store demands through
    /// `executor`'s paths in `topology`.
    ///
    /// On unified topologies (`DomainRole::Allocation` for `host_ram`), every
    /// contract lies in the single store (`Unified { device, host: 0 }`).
    /// On split topologies, each contract whose path lands in `host_ram` goes
    /// to `host` (`Host`, `HostShared`, and non-ReBAR `Upload`), and all others
    /// go to `device`.
    pub(crate) fn from_claim_demand(
        topology: &DeviceTopology,
        executor: &Executor,
        demand: ClaimDemand,
    ) -> Result<Self, String> {
        let host_ram = topology.host_ram().id();
        if is_unified_host(topology, executor) {
            let device = demand
                .checked_bytes()
                .ok_or_else(|| "unified claim demand overflows".to_owned())?;
            return Ok(Self::Unified { device, host: 0 });
        }
        let mut device = 0u64;
        let mut host = 0u64;
        for kind in crate::memory::CLAIMED {
            let bytes = demand
                .storage_bytes(kind)
                .ok_or_else(|| "claim demand overflows".to_owned())?;
            if bytes == 0 {
                continue;
            }
            let in_host = executor
                .paths(kind)
                .first()
                .and_then(|path| topology.access_path(*path))
                .is_some_and(|path| path.store() == host_ram);
            let target = if in_host { &mut host } else { &mut device };
            *target = target
                .checked_add(bytes)
                .ok_or_else(|| "split claim demand overflows".to_owned())?;
        }
        Ok(Self::Split { device, host })
    }
}

/// A complete fit result: every domain the load touches, and whether the
/// workload fits all of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssessmentFit {
    pub verdict: AssessmentFitVerdict,
    pub domains: Vec<DomainFit>,
}

impl AssessmentFit {
    /// The bytes a plan's holdings settle within: its allocation domain's
    /// stable room (`StableRoom`).
    pub fn settle_bound(&self) -> Result<u64, String> {
        self.domains
            .iter()
            .find(|domain| domain.role == DomainRole::Allocation)
            .map(|domain| domain.capacity_bytes)
            .ok_or_else(|| "the fit reaches no allocation domain".to_owned())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssessmentFitVerdict {
    Fits,
    /// The domain with the largest deficit limits the load.
    DoesNotFit {
        limiting: StoreId,
        deficit_bytes: NonZeroU64,
    },
}

/// The decoder owns both compute and readout storage. Its compiled
/// generation owns the executable and all retained buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetGraphBounds {
    pub charge: SlotCharge,
    pub binding_constant_bytes: u64,
    pub binding_constant_allocations: Vec<u64>,
    pub pass: super::PassLaunches,
    pub(crate) census: crate::assessment::demand::TargetCensus,
    kernels: Arc<HashSet<KernelSpecialization>>,
}

/// A projector's vision family's checked bounds. No drafter changes the
/// vision program, so a drafted plan and its target's plan alone hold the
/// same family ([`UndraftedBounds`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionGraphBounds {
    /// Its pools at the startup slots.
    pub charge: SlotCharge,
    /// Max single-class `GraphCensus` recorded by one vision encode
    /// (`VisionPool` allocates one class family per encode).
    pub single_class_recorded: seismic::GraphCensus,
    /// The constants its binding allocates.
    pub binding_constant_bytes: u64,
    /// Individual device allocation extents summed by `binding_constant_bytes`.
    pub binding_constant_allocations: Vec<u64>,
    /// Deduplicated kernels referenced by the vision family.
    pub(crate) kernels: HashSet<KernelSpecialization>,
}

/// A projector is invariant when stripping the draft. Always plan the
/// decoder from the plain target itself, without draft taps or feature writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UndraftedBounds {
    pub vision: Option<VisionGraphBounds>,
}

/// Physical decoder storage, auxiliary program slots and separately bound
/// constants derived from the same typed plans used at preparation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssessmentGraphResourceBounds {
    pub target: TargetGraphBounds,
    pub head: Option<SlotCharge>,
    pub vision: Option<SlotCharge>,
    /// Max single-class `GraphCensus` recorded by one vision encode (default
    /// zero when `vision` is `None`).
    pub vision_single_class_recorded: seismic::GraphCensus,
    pub state: SlotCharge,
    pub binding_constant_bytes: u64,
    /// Owner-tagged device allocation extents of all bound constant families
    /// (`owner 3` = target, `owner 4` = drafter/head, `owner 5` = vision),
    /// priced alongside `ModelLoadPlan::device_allocations()` (`owners 0..=2`)
    /// through `DeviceProcessBytes::derive` at the same live spare budget.
    pub binding_constant_allocations: Vec<(usize, u64)>,
    pub total_bytes: u64,
    /// Captured graphs retained at startup.
    pub recorded_graphs: seismic::GraphCensus,
    /// Host memory for the prepared state-copy handles.
    pub state_handle_bytes: u64,
    /// Structural host storage for the planned drafter classes.
    pub drafter_graph_host_bytes: u64,
    /// Ordered calls and distinct specializations for the planned draft.
    pub(crate) draft_census: Option<DraftCensus>,
    /// Deduplicated kernels referenced by the vision family.
    pub(crate) vision_kernels: HashSet<KernelSpecialization>,
    /// Deduplicated kernels referenced by the state copy family.
    pub(crate) state_kernels: HashSet<KernelSpecialization>,
    /// Target recurrent bank capacity for which `state` and `state_handle_bytes`
    /// were certified (`None` when the model has no recurrent state).
    pub(crate) state_bank_capacity: Option<BankCapacity>,
}

impl AssessmentGraphResourceBounds {
    fn all_kernels<'a>(
        &'a self,
        imports: &'a HashSet<KernelSpecialization>,
    ) -> impl Iterator<Item = &'a KernelSpecialization> {
        imports.iter()
            .chain(self.target.kernels.iter())
            .chain(self.draft_census.iter().flat_map(|draft| &draft.kernels))
            .chain(&self.vision_kernels)
            .chain(&self.state_kernels)
    }

    pub(crate) fn specializations(&self, programs: &super::ProgramPlan) -> HashSet<KernelSpecialization> {
        let imports = crate::native::ImportKernels::specializations(programs);
        self.all_kernels(&imports).cloned().collect()
    }

    fn charges(&self) -> impl Iterator<Item = &SlotCharge> {
        [
            Some(&self.target.charge),
            self.head.as_ref(),
            self.vision.as_ref(),
            Some(&self.state),
        ].into_iter().flatten()
    }

    /// Largest slot, constant or workspace allocation in the production plan.
    pub fn largest_single_allocation(&self) -> u64 {
        let mut largest = 0u64;
        for charge in self.charges() {
            largest = largest.max(charge.largest_slot_allocation());
        }
        for &(_, bytes) in &self.binding_constant_allocations {
            largest = largest.max(bytes);
        }
        largest
    }

    /// Incremental storage when a prompt group grows past its startup slots.
    /// Decoder scratch and outputs are in the same slot as readout.
    pub fn idle_class_demand(
        &self,
        pass: super::PassLaunches,
        limits: super::ResourceLimits,
        load: &super::ModelLoadPlan,
        graph_cost: seismic::GraphCost,
    ) -> Result<ClaimDemand, String> {
        let places = pass.get();
        let fronts = load.chains_front();
        let floor = limits.class_slots(1, fronts);
        let grown = limits.class_slots(places, fronts);
        let (target, mut extra_graphs) =
            self.target.charge.growth_demand(floor.target, grown.target)?;
        let head = match &self.head {
            Some(head) => {
                let (bytes, graphs) = head.growth_demand(floor.head, grown.head)?;
                extra_graphs = extra_graphs.plus(graphs).ok_or("idle class graph census overflow")?;
                bytes
            }
            None => ClaimDemand::default(),
        };
        let graphs = super::resources::graph_demand(graph_cost, self.recorded_graphs, extra_graphs)?;
        let placed = match load.expert_bank() {
            Some(bank) => {
                let places = NonZeroU64::new(u64::try_from(places).map_err(|_| "pass places exceed u64")?)
                    .ok_or("pass places must be nonzero")?;
                bank.placed_demand(places)?
            }
            None => ClaimDemand::default(),
        };
        let stagings = ClaimDemand {
            device: load.streamed_table_staging_delta(places)?,
            ..Default::default()
        };
        target
            .checked_plus(head)
            .and_then(|demand| demand.checked_plus(graphs))
            .and_then(|demand| demand.checked_plus(placed))
            .and_then(|demand| demand.checked_plus(stagings))
            .ok_or_else(|| "idle class byte count overflows".to_owned())
    }

    /// Allocation-store bytes of [`Self::idle_class_demand`]: all contracts
    /// combined on unified memory, or `DeviceOnly` bytes on split VRAM / Host
    /// RAM devices (matching `DeviceLedgers::placed`).
    #[allow(clippy::too_many_arguments)]
    pub fn idle_class_bytes(
        &self,
        pass: super::PassLaunches,
        limits: super::ResourceLimits,
        load: &super::ModelLoadPlan,
        graph_cost: seismic::GraphCost,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<u64, String> {
        let demand = self.idle_class_demand(pass, limits, load, graph_cost)?;
        let unified_host = is_unified_host(topology, executor);
        if unified_host {
            demand
                .checked_bytes()
                .ok_or_else(|| "idle class byte count overflows".to_owned())
        } else {
            Ok(demand.device)
        }
    }

    pub fn derive(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        codec: KvCodec,
        limits: super::ResourceLimits,
        backend: BackendName,
    ) -> Result<Self, GraphError> {
        let plan = Self::program_plan(definition, load, method, codec)?;
        Self::derive_with_cache(definition, load, &plan, state, method, limits, backend, None)
            .map(|(bounds, _)| bounds)
    }

    /// Derive the typed families together, retaining the target binding set
    /// for placements whose prepared entries are identical.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_with_cache(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        limits: super::ResourceLimits,
        backend: BackendName,
        cache: Option<&Arc<TargetKernelCache>>,
    ) -> Result<(Self, Arc<TargetKernelCache>), GraphError> {
        let (bounds, _, cache) = Self::derive_with_undrafted_and_cache(
            definition, load, plan, state, method, limits, backend, cache,
        )?;
        Ok((bounds, cache))
    }

    #[allow(clippy::too_many_arguments)]
    fn target_at_pass_with_cache(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        limits: super::ResourceLimits,
        backend: BackendName,
        cache: Option<&Arc<TargetKernelCache>>,
    ) -> Result<(TargetGraphBounds, Arc<TargetKernelCache>), GraphError> {
        stage_timer::time_stage(|t, ns| t.target_ns += ns, || {
            let target = plan.target();
            crate::programs::decoder::builder::supports_target_plan(&definition.decoder, target)
                .map_err(|e| e.to_string())?;
            let charge = super::resources::target_charge(definition, load, target, state, limits)?;
            let allocations = crate::programs::decoder::DecoderProgram::binding_constants_allocations(&definition.decoder)?;
            let precision = crate::ResolvedNumericalProfile::standard().contract();
            let kernels = TargetKernelCache::for_plan(
                &definition.decoder, load, target, precision.clone(), cache,
            )?;
            let bounds = TargetGraphBounds {
                charge,
                binding_constant_bytes: allocation_total(&allocations)?,
                binding_constant_allocations: allocations,
                pass: load.pass(limits),
                census: crate::assessment::demand::TargetCensus::derive(definition, load, target, limits, backend, precision)?,
                kernels: Arc::clone(&kernels.kernels),
            };
            Ok((bounds, kernels))
        })
    }

    /// Re-derive context-dependent target and state bounds at a smaller served
    /// `definition.decoder.context_limit` without re-deriving kernel inventory
    /// or decode census (which are invariant to `context_limit`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn at_context(
        &self,
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        limits: super::ResourceLimits,
    ) -> Result<Self, GraphError> {
        Self::validate_program_plan(plan, method)?;
        let target_plan = plan.target();
        let charge = super::resources::target_charge(definition, load, target_plan, state, limits)?;
        let allocations =
            crate::programs::decoder::DecoderProgram::binding_constants_allocations(&definition.decoder)?;
        let target = TargetGraphBounds {
            charge,
            binding_constant_bytes: allocation_total(&allocations)?,
            binding_constant_allocations: allocations,
            pass: self.target.pass,
            census: self.target.census.clone(),
            kernels: Arc::clone(&self.target.kernels),
        };
        let others = self
            .binding_constant_bytes
            .checked_sub(self.target.binding_constant_bytes)
            .ok_or("checked graph constant charge underflow")?;
        let bank_capacity = state_bank_capacity(state);
        let (state_charge, state_handle_bytes, state_kernels) =
            if self.state_bank_capacity == bank_capacity {
                (
                    self.state.clone(),
                    self.state_handle_bytes,
                    self.state_kernels.clone(),
                )
            } else {
                Self::state_bounds(load, plan, state, limits)?
            };
        let other_allocs: Vec<(usize, u64)> = self
            .binding_constant_allocations
            .iter()
            .copied()
            .filter(|&(owner, _)| owner != 3)
            .collect();
        Self::compose(
            target,
            self.head.clone(),
            self.vision.clone(),
            self.vision_single_class_recorded,
            state_charge,
            others,
            other_allocs,
            state_handle_bytes,
            self.drafter_graph_host_bytes,
            self.draft_census.clone(),
            self.vision_kernels.clone(),
            state_kernels,
            bank_capacity,
        )
    }

    /// These bounds of a load that differs from theirs only in its pass
    /// (`ModelLoadPlan::pass`), reusing `cache` when provided.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn at_pass_with_cache(
        &self,
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        limits: super::ResourceLimits,
        backend: BackendName,
        cache: Option<&Arc<TargetKernelCache>>,
    ) -> Result<(Self, Arc<TargetKernelCache>), GraphError> {
        self.derive_reusing_non_target_with_cache(definition, load, plan, state, method, limits, backend, cache)
    }

    /// These bounds of a load that differs from theirs only in how its target
    /// routed experts are held (banked vs resident, window size, or pass):
    /// certifies only the target family (reusing `cache` when provided, and
    /// the state copy family only if the target's recurrent bank capacity
    /// changed), reusing `readout`, `head`, `vision`, and their
    /// kernels/constants from `self`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_reusing_non_target_with_cache(
        &self,
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        limits: super::ResourceLimits,
        backend: BackendName,
        cache: Option<&Arc<TargetKernelCache>>,
    ) -> Result<(Self, Arc<TargetKernelCache>), GraphError> {
        Self::validate_program_plan(plan, method)?;
        let (target, handle) =
            Self::target_at_pass_with_cache(definition, load, plan, state, limits, backend, cache)?;
        let others = self
            .binding_constant_bytes
            .checked_sub(self.target.binding_constant_bytes)
            .ok_or("checked graph constant charge underflow")?;
        let bank_capacity = state_bank_capacity(state);
        let (state_charge, state_handle_bytes, state_kernels) =
            if self.state_bank_capacity == bank_capacity {
                (
                    self.state.clone(),
                    self.state_handle_bytes,
                    self.state_kernels.clone(),
                )
            } else {
                Self::state_bounds(load, plan, state, limits)?
            };
        let other_allocs: Vec<(usize, u64)> = self
            .binding_constant_allocations
            .iter()
            .copied()
            .filter(|&(owner, _)| owner != 3)
            .collect();
        let bounds = Self::compose(
            target,
            self.head.clone(),
            self.vision.clone(),
            self.vision_single_class_recorded,
            state_charge,
            others,
            other_allocs,
            state_handle_bytes,
            self.drafter_graph_host_bytes,
            self.draft_census.clone(),
            self.vision_kernels.clone(),
            state_kernels,
            bank_capacity,
        )?;
        Ok((bounds, handle))
    }

    fn state_bounds(
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        limits: super::ResourceLimits,
    ) -> Result<(SlotCharge, u64, HashSet<KernelSpecialization>), GraphError> {
        use crate::programs::native_state::{state_copy_classes, state_copy_storage, state_copy_heap, state_copy_spec};
        stage_timer::time_stage(|t, ns| t.vision_state_ns += ns, || {
            let rows = magnitude_batching::row_classes(limits.max_launch_rows)
                .into_iter().map(|rows| rows as u64).collect::<Vec<_>>();
            let classes = state_copy_classes(state.target_state(), state.head_state(), &rows)?;
            let charge = SlotCharge::serial(
                state_copy_storage(&classes)?, seismic::LaunchGraphs::default(),
                limits.startup_slots(load.chains_front()).state,
            )?;
            let elements = plan.state().copies().iter().copied();
            let handle_bytes = state_copy_heap(elements.clone());
            let kernels = elements.map(|element| {
                KernelSpecialization::of::<magnitude_kernels::entries::copy_rows::Entry>(
                    &state_copy_spec(element), seismic::kernel::RowRegime::General,
                )
            }).collect();
            Ok((charge, handle_bytes, kernels))
        })
    }

    pub fn derive_with_undrafted(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        codec: KvCodec,
        limits: super::ResourceLimits,
        backend: BackendName,
    ) -> Result<(Self, UndraftedBounds), GraphError> {
        let plan = Self::program_plan(definition, load, method, codec)?;
        Self::derive_with_undrafted_and_cache(definition, load, &plan, state, method, limits, backend, None)
            .map(|(bounds, undrafted, _)| (bounds, undrafted))
    }

    /// [`Self::derive_with_undrafted`], optionally reusing an existing target kernel
    /// cache handle and returning the shared handle.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn derive_with_undrafted_and_cache(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        limits: super::ResourceLimits,
        backend: BackendName,
        cache: Option<&Arc<TargetKernelCache>>,
    ) -> Result<(Self, UndraftedBounds, Arc<TargetKernelCache>), GraphError> {
        Self::validate_program_plan(plan, method)?;
        let ((vision, state_bounds), (target, draft)) = crate::assessment::pool::join(
            || (
                Self::vision(definition, load, plan, limits, backend),
                Self::state_bounds(load, plan, state, limits),
            ),
            || crate::assessment::pool::join(
                || Self::target_at_pass_with_cache(definition, load, plan, state, limits, backend, cache),
                || Self::drafter_bounds(definition, load, plan, state, method, limits, backend, crate::ResolvedNumericalProfile::standard().contract()),
            ),
        );
        let (target, cache) = target?;
        let vision = vision?;
        let (state_charge, state_handles, state_kernels) = state_bounds?;
        let graph = Self::compose_non_target(
            target, vision.clone(), draft?, state_charge, state_handles, state_kernels, state_bank_capacity(state),
        )?;
        Ok((graph, UndraftedBounds { vision }, cache))
    }

    /// The bounds of `plan`'s vision family, of a projector's load.
    fn vision(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        limits: super::ResourceLimits,
        backend: BackendName,
    ) -> Result<Option<VisionGraphBounds>, GraphError> {
        match (plan.vision(), definition.vision.as_deref()) {
            (Some(vision_plan), Some(vision_definition)) => {
                stage_timer::time_stage(|t, ns| t.vision_state_ns += ns, || {
                    let patch_rows = crate::programs::native_vision::image_patch_classes(
                        limits.max_image_cells,
                        vision_definition,
                    )?;
                    let (vision_graph, kernels) =
                        crate::programs::native_vision::checked_vision_family_with_kernels(
                            backend,
                            load,
                            vision_definition,
                            vision_plan,
                            patch_rows,
                        )?;
                    Ok(Some(VisionGraphBounds {
                        charge: SlotCharge::serial(vision_graph.storage, vision_graph.graphs, limits.startup_slots(load.chains_front()).vision)?,
                        single_class_recorded: vision_graph.single_class_recorded,
                        binding_constant_bytes: vision_graph.binding_constant_bytes,
                        binding_constant_allocations: vision_graph.binding_constant_allocations,
                        kernels,
                    }))
                })
            }
            (None, None) => Ok(None),
            _ => Err("vision program and definition disagree".into()),
        }
    }

    /// Validate that a prebuilt [`super::ProgramPlan`] agrees with `method`.
    fn validate_program_plan(plan: &super::ProgramPlan, method: PlannedMethod) -> Result<(), GraphError> {
        if plan.drafts_with_head() != matches!(method, PlannedMethod::Mtp { .. })
            || plan.draft().is_some() != matches!(method, PlannedMethod::DFlash { .. })
        {
            return Err("assessment method and drafter program disagree".into());
        }
        Ok(())
    }

    /// The program plan the graphs are of, which must draft by `method`.
    pub(crate) fn program_plan(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        method: PlannedMethod,
        codec: KvCodec,
    ) -> Result<super::ProgramPlan, GraphError> {
        let plan = load
            .program_plan(definition, codec)
            .map_err(|error| error.to_string())?;
        Self::validate_program_plan(&plan, method)?;
        Ok(plan)
    }

    pub(crate) fn drafter_census_direct(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        limits: super::ResourceLimits,
        backend: BackendName,
        precision: seismic::PrecisionContract,
    ) -> Result<Option<DraftCensus>, GraphError> {
        Ok(Self::drafter_bounds(definition, load, plan, state, method, limits, backend, precision)?.census)
    }

    /// Certify the drafter graph family (`shared_head`, `draft`, or `head`)
    /// for `plan`, if any.
    fn drafter_bounds(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        method: PlannedMethod,
        limits: super::ResourceLimits,
        backend: BackendName,
        precision: seismic::PrecisionContract,
    ) -> Result<DrafterBounds, GraphError> {
        if plan.drafter().is_none() {
            return Ok(DrafterBounds::default());
        }
        stage_timer::time_stage(|t, ns| t.other_drafter_ns += ns, || {
            let (storage, graphs, census, constants) = crate::programs::native_drafter::drafter_resources(
                load, definition, plan, state, limits, method, precision, backend,
            )?;
            Ok(DrafterBounds {
                head: Some(SlotCharge::head(storage, graphs, limits.startup_slots(load.chains_front()).head)?),
                constant_bytes: allocation_total(&constants)?,
                constant_allocations: constants,
                host_bytes: census.host_bytes()?,
                census: Some(census),
            })
        })
    }

    /// Plan the plain decoder using its actual plain bindings and state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn without_drafter(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &super::ProgramPlan,
        state: &super::StateResourcePlan,
        limits: super::ResourceLimits,
        backend: BackendName,
        undrafted: UndraftedBounds,
    ) -> Result<(Self, Arc<TargetKernelCache>), GraphError> {
        Self::validate_program_plan(plan, PlannedMethod::Plain)?;
        let (target, cache) = Self::target_at_pass_with_cache(definition, load, plan, state, limits, backend, None)?;
        let (state_charge, handles, kernels) = Self::state_bounds(load, plan, state, limits)?;
        let bounds = Self::compose_non_target(target, undrafted.vision, DrafterBounds::default(),
            state_charge, handles, kernels, state_bank_capacity(state))?;
        Ok((bounds, cache))
    }

    fn compose_non_target(
        target: TargetGraphBounds,
        vision: Option<VisionGraphBounds>,
        drafter: DrafterBounds,
        state_charge: SlotCharge,
        state_handle_bytes: u64,
        state_kernels: HashSet<KernelSpecialization>,
        bank_capacity: Option<BankCapacity>,
    ) -> Result<Self, GraphError> {
        let (vision, vision_single_class_recorded, vision_constant_bytes, vision_allocs, vision_kernels) = match vision {
            Some(VisionGraphBounds {
                charge,
                single_class_recorded,
                binding_constant_bytes,
                binding_constant_allocations,
                kernels,
            }) => {
                (
                    Some(charge),
                    single_class_recorded,
                    binding_constant_bytes,
                    binding_constant_allocations,
                    kernels,
                )
            }
            None => (None, seismic::GraphCensus::default(), 0, Vec::new(), HashSet::new()),
        };
        let others = drafter
            .constant_bytes
            .checked_add(vision_constant_bytes)
            .ok_or("checked graph constant charge overflow")?;
        let mut other_allocs = Vec::with_capacity(drafter.constant_allocations.len() + vision_allocs.len());
        other_allocs.extend(drafter.constant_allocations.into_iter().map(|bytes| (4usize, bytes)));
        other_allocs.extend(vision_allocs.into_iter().map(|bytes| (5usize, bytes)));
        Self::compose(
            target,
            drafter.head,
            vision,
            vision_single_class_recorded,
            state_charge,
            others,
            other_allocs,
            state_handle_bytes,
            drafter.host_bytes,
            drafter.census,
            vision_kernels,
            state_kernels,
            bank_capacity,
        )
    }

    /// The bounds of the target family `target` beside the other families'
    /// charges and `others`, their bound constants: the one composition
    /// of the bounds ([`Self::without_drafter`], [`Self::derive_reusing_non_target_with_cache`]).
    #[allow(clippy::too_many_arguments)]
    fn compose(
        target: TargetGraphBounds,
        head: Option<SlotCharge>,
        vision: Option<SlotCharge>,
        vision_single_class_recorded: seismic::GraphCensus,
        state: SlotCharge,
        others: u64,
        other_allocations: Vec<(usize, u64)>,
        state_handle_bytes: u64,
        drafter_graph_host_bytes: u64,
        draft_census: Option<DraftCensus>,
        vision_kernels: HashSet<KernelSpecialization>,
        state_kernels: HashSet<KernelSpecialization>,
        state_bank_capacity: Option<BankCapacity>,
    ) -> Result<Self, GraphError> {
        let binding_constant_bytes = target
            .binding_constant_bytes
            .checked_add(others)
            .ok_or("checked graph constant charge overflow")?;
        let mut binding_constant_allocations =
            Vec::with_capacity(target.binding_constant_allocations.len() + other_allocations.len());
        binding_constant_allocations.extend(target.binding_constant_allocations.iter().copied().map(|b| (3usize, b)));
        binding_constant_allocations.extend(other_allocations);
        let charges = [
            Some(&target.charge),
            head.as_ref(),
            vision.as_ref(),
            Some(&state),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        let total_bytes = super::resources::graph_scratch_bytes(&charges)?
            .checked_add(binding_constant_bytes)
            .ok_or("checked graph resource bound overflow")?;
        let recorded_graphs = super::resources::startup_graphs(&charges)?;
        Ok(Self {
            target,
            head,
            vision,
            vision_single_class_recorded,
            state,
            binding_constant_bytes,
            binding_constant_allocations,
            total_bytes,
            recorded_graphs,
            state_handle_bytes,
            drafter_graph_host_bytes,
            draft_census,
            vision_kernels,
            state_kernels,
            state_bank_capacity,
        })
    }
}

#[derive(Default)]
struct DrafterBounds {
    head: Option<SlotCharge>,
    constant_bytes: u64,
    constant_allocations: Vec<u64>,
    host_bytes: u64,
    census: Option<DraftCensus>,
}

fn allocation_total(allocations: &[u64]) -> Result<u64, String> {
    allocations.iter().try_fold(0u64, |sum, bytes| sum.checked_add(*bytes).ok_or_else(|| "binding constants overflow".to_owned()))
}

fn state_bank_capacity(state: &super::StateResourcePlan) -> Option<BankCapacity> {
    (!state.target_state().recurrent_components.is_empty())
        .then_some(state.target_state().bank_capacity)
}

/// Device bytes of a streamed expert bank's slots above its floor.
/// When `!bank.whole()`, non-banked target weights are imported while
/// `upload_window` is held, then `upload_window` is released before the
/// expert bank claims and opens its slots past floor; therefore those slots
/// never coexist with `target_upload_peak_bytes`. When `bank.whole()`,
/// `import_whole` uses upload storage alongside the bank, so nothing is
/// deferred.
pub(crate) fn deferred_bank_bytes_of_bank(bank: &super::ExpertBankPlan) -> Result<u64, String> {
    if bank.whole() {
        return Ok(0);
    }
    let current = bank.resident_charge(bank.slots)?;
    let floor = bank.resident_charge(bank.floor())?;
    current
        .checked_sub(floor)
        .ok_or_else(|| "bank resident charge underflows floor".to_owned())
}

pub(crate) fn deferred_bank_bytes(load: &ModelLoadPlan) -> Result<u64, String> {
    match load.expert_bank() {
        Some(bank) => deferred_bank_bytes_of_bank(bank),
        None => Ok(0),
    }
}

impl AssessmentHeaderBounds {
    pub fn derive(
        load: &ModelLoadPlan,
        programs: &crate::ProgramPlan,
        executor: &Executor,
    ) -> Result<Self, String> {
        let qualification_peak_bytes =
            AttestedPrograms::qualification_demand_for_programs(load, programs, executor)?.device;
        let target_upload_peak_bytes = load.target_upload_peak_bytes();
        let head_upload_peak_bytes = load.head_upload_peak_bytes();
        let component_upload_bytes = load.vision_upload_peak_bytes();
        Ok(Self {
            qualification_peak_bytes,
            target_upload_peak_bytes,
            head_upload_peak_bytes,
            component_upload_bytes,
        })
    }

    /// Complete the memory bounds with the graph-pool upper bound, what the
    /// startup graphs hold on a device of `graph_cost`, and the worker's
    /// host and device bytes for the same backend and workload limits. The
    /// device bytes are steady holdings of the allocation domain, part of
    /// the prepared resource bound.
    pub fn with_graph_resource_bound(
        self,
        graph: &AssessmentGraphResourceBounds,
        graph_cost: seismic::GraphCost,
        host_process: HostProcessBytes,
        device_process: DeviceProcessBytes,
    ) -> Result<AssessmentMemoryBounds, String> {
        let recorded = graph_cost
            .reservation(graph.recorded_graphs)
            .ok_or("the startup graphs' memory overflows")?;
        let vision_runtime_graph = if let Some(vision) = graph.vision.as_ref() {
            let extra_graphs = super::resources::graph_demand(
                graph_cost,
                graph.recorded_graphs,
                graph.vision_single_class_recorded,
            )?;
            let device_bytes = vision.activation.device
                .checked_add(vision.output.device)
                .and_then(|bytes| bytes.checked_add(extra_graphs.device))
                .ok_or("vision runtime device graph bytes overflow")?;
            let upload_region_bytes = vision.activation.upload;
            VisionGraphRuntimeBounds {
                device_bytes,
                upload_region_bytes,
                recorded_upload_bytes: extra_graphs.upload,
            }
        } else {
            VisionGraphRuntimeBounds::default()
        };
        let startup = super::resources::startup_demand(graph.charges())?;
        Ok(AssessmentMemoryBounds {
            graph_bytes: graph.total_bytes,
            graph_upload_bytes: startup.upload,
            graph_shared_bytes: startup.shared,
            recorded_graph_bytes: recorded
                .device
                .checked_add(recorded.upload)
                .ok_or("the startup graphs' memory overflows")?,
            recorded_graph_upload_bytes: recorded.upload,
            qualification_peak_bytes: self.qualification_peak_bytes,
            target_upload_peak_bytes: self.target_upload_peak_bytes,
            head_upload_peak_bytes: self.head_upload_peak_bytes,
            component_upload_bytes: self.component_upload_bytes,
            vision_runtime_graph,
            // Decoder images are charged as prepared programs. Only state
            // copy handles and the drafter's retained graph remain separate.
            sealed_graph_host_bytes: SealedGraphHostBytes {
                at_most: graph.state_handle_bytes,
                at_least: graph.state_handle_bytes,
            },
            bound_graph_host_bytes: 0,
            drafter_graph_host_bytes: graph.drafter_graph_host_bytes,
            host_process,
            device_process,
        })
    }
}

/// The checkpoints the prefix cache retains of one conversation: its latest
/// prompt one row before its end, the deepest point a repeat of the prompt
/// resumes from; its latest whole path once the reply ends, which the next
/// turn extends; and the branch point where its last turn began, where the
/// next turn resumes when the template renders earlier replies anew. Each
/// pins a recurrent bank; their history rows are the conversation's own. The
/// workload's state is the most the stores hold with cached prefixes: the
/// scheduler releases the least recently used prefix beyond these whenever
/// their occupied state exceeds it.
pub const CONVERSATION_CHECKPOINTS: usize = 3;

/// The depth of each of the workload's conversations: the context the
/// definition is served at.
pub(crate) fn fit_depth(definition: &ModelDefinition) -> u64 {
    definition.decoder.context_limit
}

/// The state store's own capacity rule for the workload's conversations
/// (`ResourceLimits::conversations`): each one's accepted bank, the
/// successors it has in flight ([`ResourceLimits::target_successor_banks`])
/// and the checkpoints the prefix cache retains of it, and the permanently
/// pristine zero seed.
pub(super) fn conversation_banks(limits: ResourceLimits) -> Result<u64, String> {
    let conversations = limits.conversations.get();
    let each = |banks: usize| {
        banks
            .checked_mul(conversations)
            .ok_or_else(|| "assessment bank count overflows".to_owned())
    };
    let banks = BankCapacity {
        active: conversations,
        in_flight: each(limits.target_successor_banks())?,
        retained: each(CONVERSATION_CHECKPOINTS)?,
    }
    .storage_total()
    .map_err(|error| error.to_string())?;
    u64::try_from(banks).map_err(|_| "assessment bank count exceeds u64".into())
}

impl AssessmentMemoryTerms {
    /// The assessment workload is the load's conversations
    /// (`ResourceLimits::conversations`, one for a served load), each at the
    /// served context. Method state and optional
    /// components are included only when selected by the planned method; the
    /// conversation's in-flight banks follow the planned lookahead.
    pub fn derive(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        selection: ComponentSelection,
        codec: KvCodec,
        method: PlannedMethod,
        limits: ResourceLimits,
    ) -> Result<Self, String> {
        if selection.head != method.drafts() {
            return Err("assessment method and head selection disagree".into());
        }
        if selection.head != load.head().is_some() || selection.vision != load.vision().is_some() {
            return Err("assessment selection disagrees with the load plan".into());
        }
        let demands = load.weight_demands()?;
        let [target, head, vision] = demands;
        let bytes = |demand: ClaimDemand| demand.checked_bytes().ok_or("weight demand overflows");
        let weights = [bytes(target)?, bytes(head)?, bytes(vision)?];
        let drafter = if selection.head {
            crate::operators::draft::drafter_blocks(definition)
        } else {
            Vec::new()
        };
        let layout =
            ModelStateLayout::derive(&definition.decoder, &drafter, codec, method.draft_rows())?;
        let history_per_token = history_row_bytes(&layout.target_history)?
            .checked_add(history_row_bytes(&layout.head_history)?)
            .ok_or("history row bytes overflow")?;
        let recurrent_per_bank = recurrent_bank_bytes(&layout.target_recurrent)?;
        Ok(Self {
            target_weights: weights[0],
            head_weights: weights[1],
            vision_weights: weights[2],
            history_per_token,
            recurrent_per_bank,
            recurrent_banks: conversation_banks(limits)?,
            fit_depth: fit_depth(definition),
            conversations: limits.conversations.get() as u64,
            host_table_bytes: load.host_table_bytes()?,
            weight_demand: ClaimDemand::checked_sum(demands).ok_or("weight demand overflows")?,
            components: ComponentDemands {
                target,
                head,
                vision,
                head_binding_constants: 0,
                vision_binding_constants: 0,
                head_parkable: ComponentDemands::head_is_parkable(load),
            },
            deferred_bank_bytes: deferred_bank_bytes(load)?,
        })
    }

    pub fn history_at_fit_depth(self) -> Result<u64, String> {
        self.history_per_token
            .checked_mul(self.fit_depth)
            .and_then(|bytes| bytes.checked_mul(self.conversations))
            .ok_or_else(|| "assessment history bytes overflow".to_owned())
    }

    pub fn recurrent_at_fit_workload(self) -> Result<u64, String> {
        self.recurrent_per_bank
            .checked_mul(self.recurrent_banks)
            .ok_or_else(|| "assessment recurrent bytes overflow".to_owned())
    }

    /// Exact resident bytes of the workload. The state charge includes each
    /// store's address table and whole history and bank slabs from Seismic.
    pub fn exact_resident_bytes(self, state_slab_bytes: u64) -> Result<u64, String> {
        [
            self.target_weights,
            self.head_weights,
            self.vision_weights,
            state_slab_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |total, bytes| {
            total
                .checked_add(bytes)
                .ok_or_else(|| "assessment resident bytes overflow".to_owned())
        })
    }

    /// The charge of each memory role across disjoint physical phases:
    /// - Phase A (program qualification): `AttestedPrograms::DEVICE_BYTES +
    ///   qualification_peak_bytes` (+ driver context/programs), dropped before
    ///   graph sealing, state tables, or weight import.
    /// - Phase B1a (target import): `(target_weights - deferred_bank_bytes) +
    ///   prepared_target_resources + startup_state_bytes + target_upload_peak_bytes`
    ///   (neither `head` nor lazy `vision` is resident during target import).
    /// - Phase B1b (`bind_head` startup): `target_weights + head_weights +
    ///   head_binding_constants + prepared_target_resources + startup_state_bytes +
    ///   head_upload_peak_bytes` (no lazy `vision`).
    /// - Phase B2-Decode (serving with drafter): `target_weights + head_weights +
    ///   head_binding_constants + prepared_target_resources + state_slab_bytes`
    ///   (plus `head_upload_peak_bytes` at floor when `vision` is present and
    ///   `head` cannot park to host RAM).
    /// - Phase B2-Vision (serving with vision): `(target_weights - deferred_bank_bytes) +
    ///   vision_weights + vision_binding_constants + prepared_target_resources +
    ///   state_slab_bytes + component_upload_bytes` (elastic bank slots shrink
    ///   to floor and `head` parks/unloads while encoding images).
    pub fn charge(
        self,
        bounds: AssessmentMemoryBounds,
        state_slab_bytes: u64,
        startup_state_bytes: u64,
        held_pass: super::PassLaunches,
    ) -> Result<AssessmentMemoryCharge, String> {
        let components = if self.components == ComponentDemands::default()
            && (self.target_weights > 0 || self.head_weights > 0 || self.vision_weights > 0)
        {
            ComponentDemands {
                target: ClaimDemand {
                    device: self.target_weights,
                    ..ClaimDemand::default()
                },
                head: ClaimDemand {
                    device: self.head_weights,
                    ..ClaimDemand::default()
                },
                vision: ClaimDemand {
                    device: self.vision_weights,
                    ..ClaimDemand::default()
                },
                head_binding_constants: 0,
                vision_binding_constants: 0,
                head_parkable: false,
            }
        } else {
            self.components
        };
        AssessmentMemoryCharge::compose_components(
            components,
            bounds,
            state_slab_bytes,
            startup_state_bytes,
            self.host_table_bytes,
            self.deferred_bank_bytes,
            held_pass,
        )
    }
}

/// Per-phase device-store peaks and split-host adjustments derived from one
/// [`AssessmentMemoryCharge`] and `(topology, executor)`: the single owner read
/// by `store_demands_inner`, `startup_store_demands`, `bank_growth_slack`, and
/// `vision_only_slack`.
struct PhasePeaks {
    qualification: u64,
    target_loading: u64,
    head_loading: u64,
    decode_steady: u64,
    decode_reimport: u64,
    vision_serving: u64,
    vision_staging_host: u64,
    host_weights: u64,
    graph_host_addition: u64,
    head_park_host: u64,
}

impl PhasePeaks {
    fn non_vision_device_peak(&self) -> u64 {
        self.qualification
            .max(self.target_loading)
            .max(self.head_loading)
            .max(self.decode_steady)
    }

    fn device_peak(&self) -> u64 {
        self.non_vision_device_peak()
            .max(self.decode_reimport)
            .max(self.vision_serving)
    }

    fn growing_peak(&self) -> u64 {
        self.decode_steady.max(self.head_loading)
    }
}

impl AssessmentMemoryCharge {
    /// The charge of each memory role for a target-only weight demand
    /// (test convenience wrapper over [`Self::compose_components`]).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compose(
        weight_bytes: u64,
        weight_demand: ClaimDemand,
        bounds: AssessmentMemoryBounds,
        state_slab_bytes: u64,
        startup_state_bytes: u64,
        host_table_bytes: u64,
        deferred_bank_bytes: u64,
        held_pass: super::PassLaunches,
    ) -> Result<Self, String> {
        let target = if weight_demand == ClaimDemand::default() && weight_bytes > 0 {
            ClaimDemand {
                device: weight_bytes,
                ..ClaimDemand::default()
            }
        } else {
            weight_demand
        };
        Self::compose_components(
            ComponentDemands::target_only(target),
            bounds,
            state_slab_bytes,
            startup_state_bytes,
            host_table_bytes,
            deferred_bank_bytes,
            held_pass,
        )
    }

    /// The charge of each memory role across disjoint physical phases
    /// (`Phase A`, `Phase B1a`, `Phase B1b`, `Phase B2-Decode`,
    /// `Phase B2-Vision`): the one owner of how component weights, optional
    /// binding constants, prepared resources, upload windows, and state compose.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compose_components(
        components: ComponentDemands,
        bounds: AssessmentMemoryBounds,
        state_slab_bytes: u64,
        startup_state_bytes: u64,
        host_table_bytes: u64,
        deferred_bank_bytes: u64,
        held_pass: super::PassLaunches,
    ) -> Result<Self, String> {
        let target_bytes = components
            .target
            .checked_bytes()
            .ok_or("target weight demand overflows")?;
        let head_bytes = components
            .head
            .checked_bytes()
            .ok_or("head weight demand overflows")?;
        let vision_bytes = components
            .vision
            .checked_bytes()
            .ok_or("vision weight demand overflows")?;
        let target_floor_bytes = target_bytes
            .checked_sub(deferred_bank_bytes)
            .ok_or("deferred bank bytes exceed target weight bytes")?;
        let prepared_all = bounds.prepared_resource_bytes()?;
        let optional_consts = components.optional_binding_constants()?;
        let prepared_target = prepared_all
            .checked_sub(optional_consts)
            .ok_or("optional binding constants exceed prepared resources")?;
        let has_head = components.has_head(bounds.head_upload_peak_bytes);
        let vision_runtime_total = bounds.vision_runtime_graph.total_bytes()?;
        let vision_transient = bounds.component_upload_bytes.max(vision_runtime_total);
        let has_vision = components.has_vision(vision_transient);

        let qualification_phase_bytes = bounds.qualification_phase_bytes()?;
        // Phase B1a: target import before deferred bank growth and before
        // optional components (`head`, lazy `vision`) are imported.
        let target_loading_bytes = target_floor_bytes
            .checked_add(prepared_target)
            .and_then(|bytes| bytes.checked_add(startup_state_bytes))
            .and_then(|bytes| bytes.checked_add(bounds.target_upload_peak_bytes))
            .ok_or("assessment startup charge overflow")?;
        // Phase B1b: startup drafter head import (`bind_head`), after target
        // upload is released and the bank opens, without lazy `vision`.
        let head_loading_bytes = if has_head {
            target_bytes
                .checked_add(head_bytes)
                .and_then(|bytes| bytes.checked_add(components.head_binding_constants))
                .and_then(|bytes| bytes.checked_add(prepared_target))
                .and_then(|bytes| bytes.checked_add(startup_state_bytes))
                .and_then(|bytes| bytes.checked_add(bounds.head_upload_peak_bytes))
                .ok_or("assessment head startup charge overflow")?
        } else {
            0
        };
        let loading_phase_bytes = target_loading_bytes.max(head_loading_bytes);
        // Phase B2-Decode: steady serving with target + drafter (no vision).
        let serving_bytes = target_bytes
            .checked_add(head_bytes)
            .and_then(|bytes| bytes.checked_add(components.head_binding_constants))
            .and_then(|bytes| bytes.checked_add(prepared_target))
            .and_then(|bytes| bytes.checked_add(state_slab_bytes))
            .ok_or("assessment serving charge overflow")?;
        // Phase B2-Vision: lazy vision import/serving at bank floor with
        // drafter parked/unloaded. Vision weight import (`component_upload_bytes`)
        // and vision graph encode (`vision_runtime_graph`) are disjoint sub-phases,
        // so the peak adds `max(component_upload_bytes, vision_runtime_graph)`.
        let vision_serving_bytes = if has_vision {
            target_floor_bytes
                .checked_add(vision_bytes)
                .and_then(|bytes| bytes.checked_add(components.vision_binding_constants))
                .and_then(|bytes| bytes.checked_add(prepared_target))
                .and_then(|bytes| bytes.checked_add(state_slab_bytes))
                .and_then(|bytes| bytes.checked_add(vision_transient))
                .ok_or("assessment vision serving peak overflow")?
        } else {
            0
        };
        // Phase B2-Decode re-import floor (when both head and vision exist and
        // head cannot park to host RAM, e.g. unified memory). Runtime tries
        // keeping head resident beside vision (`coexist`) first and only
        // unloads/re-imports head (`swap_reimport`) on capacity refusal, so
        // the exact necessary and sufficient capacity is `min(coexist, swap)`.
        let decode_reimport_bytes = if has_head && has_vision {
            let coexist = vision_serving_bytes
                .checked_add(head_bytes)
                .and_then(|bytes| bytes.checked_add(components.head_binding_constants))
                .ok_or("assessment vision+head coexist overflow")?;
            let swap_reimport = target_floor_bytes
                .checked_add(head_bytes)
                .and_then(|bytes| bytes.checked_add(components.head_binding_constants))
                .and_then(|bytes| bytes.checked_add(prepared_target))
                .and_then(|bytes| bytes.checked_add(state_slab_bytes))
                .and_then(|bytes| bytes.checked_add(bounds.head_upload_peak_bytes))
                .ok_or("assessment head serving reimport overflow")?;
            coexist.min(swap_reimport)
        } else {
            0
        };
        let serving_phase_bytes = serving_bytes
            .max(decode_reimport_bytes)
            .max(vision_serving_bytes);
        let phase_b_allocation_bytes = serving_phase_bytes.max(loading_phase_bytes);
        let allocation_bytes = qualification_phase_bytes.max(phase_b_allocation_bytes);
        let peak_weight_demand =
            components.peak_weight_demand(deferred_bank_bytes, bounds.component_upload_bytes)?;
        let exact_resident_bytes = peak_weight_demand
            .checked_bytes()
            .and_then(|bytes| bytes.checked_add(state_slab_bytes))
            .ok_or("assessment resident bytes overflow")?;
        Ok(Self {
            exact_resident_bytes,
            state_bytes: state_slab_bytes,
            startup_state_bytes,
            bounds,
            serving_bytes,
            phase_b_allocation_bytes,
            allocation_bytes,
            staging_bytes: bounds
                .target_upload_peak_bytes
                .max(bounds.head_upload_peak_bytes)
                .max(bounds.component_upload_bytes),
            host_table_bytes,
            weight_demand: peak_weight_demand,
            components: Some(components),
            deferred_bank_bytes,
            binding_constant_allocations: Vec::new(),
            idle_class_demand: ClaimDemand::default(),
            held_pass,
            largest_single_allocation_bytes: 0,
        })
    }

    pub(crate) fn with_binding_constant_allocations(
        mut self,
        binding_constant_allocations: Vec<(usize, u64)>,
    ) -> Self {
        self.binding_constant_allocations = binding_constant_allocations;
        self
    }

    pub(crate) fn with_idle_class_demand(mut self, idle_class_demand: ClaimDemand) -> Self {
        self.idle_class_demand = idle_class_demand;
        self
    }

    pub fn with_largest_single_allocation(mut self, bytes: u64) -> Self {
        self.largest_single_allocation_bytes = bytes;
        self
    }

    /// The charge of `load`, a load that differs from this charge's only in
    /// its expert bank's slots: of its weight demand (all of its weights, a
    /// bank's committed records among them), its deferred bank bytes, its
    /// budget-dependent device
    /// block-packing slack (`device_process`), the terms a bank's slots move.
    /// Every other term is of the bank's structure alone
    /// (`assessment::StructuralCharge`); its upload windows are, which
    /// `load`'s must agree with.
    pub fn at_bank_slots(
        self,
        load: &ModelLoadPlan,
        executor: &Executor,
        budget: &super::MemoryBudget,
    ) -> Result<Self, String> {
        let components = ComponentDemands::from_load_and_constants(
            load,
            &self.binding_constant_allocations,
        )?;
        let deferred = deferred_bank_bytes(load)?;
        let committed = components.peak_committed_device_bytes(
            deferred, &self.binding_constant_allocations, self.startup_state_bytes,
        )?;
        let allocations = load
            .device_allocations()?
            .into_iter()
            .chain(self.binding_constant_allocations.iter().copied());
        let device_process = self.bounds.device_process.with_replayed_slack(
            executor,
            allocations,
            Some(budget.device_spare_budget(committed)),
        )?;
        let load_largest = load.largest_single_device_allocation()?;
        let largest_single = self.largest_single_allocation_bytes.max(load_largest);
        Self::compose_components(
            components,
            AssessmentMemoryBounds {
                device_process,
                ..self.bounds
            },
            self.state_bytes,
            self.startup_state_bytes,
            self.host_table_bytes,
            deferred,
            self.held_pass,
        )
        .map(|charge| {
            charge
                .with_binding_constant_allocations(self.binding_constant_allocations)
                .with_idle_class_demand(self.idle_class_demand)
                .with_largest_single_allocation(largest_single)
        })
    }

    /// The charge with `more` weight storage held beside its own: what
    /// [`AssessmentMemoryTerms::charge`] makes of weights that much
    /// larger, whose bytes every weight-inclusive figure carries. A linked
    /// host tier grown past the floor its bank commits at load is such
    /// storage (`ExecutionPlanDraft::with_host_tier`).
    pub fn with_weights(self, more: ClaimDemand) -> Result<Self, String> {
        let mut components = self
            .components
            .unwrap_or_else(|| ComponentDemands::target_only(self.weight_demand));
        components.target = components
            .target
            .checked_plus(more)
            .ok_or("weight demand overflows")?;
        Self::compose_components(
            components,
            self.bounds,
            self.state_bytes,
            self.startup_state_bytes,
            self.host_table_bytes,
            self.deferred_bank_bytes,
            self.held_pass,
        )
        .map(|charge| {
            charge
                .with_binding_constant_allocations(self.binding_constant_allocations)
                .with_idle_class_demand(self.idle_class_demand)
                .with_largest_single_allocation(self.largest_single_allocation_bytes)
        })
    }


    /// Everything the load holds in system RAM outside its device
    /// allocations: the host tables, the target graphs' sealed plans (the
    /// most a load seals) and static bindings, the drafter's graphs, and the
    /// worker's own host bytes. All are held together from the binding of the weights on.
    pub fn host_bytes(&self) -> Result<u64, String> {
        self.host_table_bytes
            .checked_add(self.bounds.sealed_graph_host_bytes.at_most)
            .and_then(|bytes| bytes.checked_add(self.bounds.bound_graph_host_bytes))
            .and_then(|bytes| bytes.checked_add(self.bounds.drafter_graph_host_bytes))
            .and_then(|bytes| bytes.checked_add(self.bounds.host_process.bytes().ok()?))
            .ok_or_else(|| "host charge overflows".to_owned())
    }

    /// Weight bytes whose executor placement lands in `host_ram` on a split
    /// (discrete) topology. Queries `executor.paths(kind)` directly so
    /// `Contract::Host`, `Contract::HostShared`, and backend-dependent
    /// `Contract::Upload` (pinned host RAM on CUDA vs ReBAR VRAM on Vulkan)
    /// agree with [`Self::assess_fit`] / [`Fit::demand`].
    fn split_host_weight_bytes(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<u64, String> {
        Ok(StoreDemands::from_claim_demand(topology, executor, self.weight_demand)?
            .host_store_bytes()
            .unwrap_or(0))
    }

    /// Subtract host-resident bytes from the single-store total using
    /// each backend's placement of Upload and Shared. These can differ
    /// even when both contracts are host visible.
    fn split_graph_upload_adjustment(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<(u64, u64), String> {
        let demand = ClaimDemand {
            upload: self.bounds.graph_upload_bytes
                .checked_add(self.bounds.recorded_graph_upload_bytes)
                .ok_or("startup upload bytes overflow")?,
            shared: self.bounds.graph_shared_bytes,
            ..Default::default()
        };
        let bytes = demand.checked_bytes().ok_or("host-visible storage overflows")?;
        if bytes == 0 {
            return Ok((0, 0));
        }
        let placed = StoreDemands::from_claim_demand(topology, executor, demand)?;
        let reduction = bytes.checked_sub(placed.device_bytes())
            .ok_or("placed device storage exceeds the startup storage")?;
        Ok((reduction, placed.host_store_bytes().unwrap_or(0)))
    }

    /// Per-store memory demand decomposed once from [`Self::weight_demand`] and
    /// `executor`'s store contracts in `topology`: the single owner used by
    /// assessment, `StableRoom`, `PlanningRoom`, and `SettleRoom`.
    ///
    /// - Unified (`DomainRole::Allocation` for host RAM — Metal, CPU): every
    ///   allocation and host-side byte lands in the single store, with
    ///   `staging_bytes` counted once inside `allocation_bytes`.
    /// - Split (discrete CUDA / Vulkan): weight contracts whose executor path
    ///   lands in host RAM (`Host`, `HostShared`, and non-ReBAR `Upload`) land
    ///   in host RAM beside `host_bytes()` and `staging_bytes`, leaving only
    ///   device-store bytes in `device`.
    pub fn store_demands(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<StoreDemands, String> {
        self.store_demands_inner(topology, executor, false)
    }

    /// Per-store memory demand for a whole-resident plan, optionally including
    /// serving-only elastic [`Self::idle_class_demand`] under actual executor store contracts:
    /// computes `serving + idle` per store first, then takes
    /// `max(qualification, loading, serving + idle)` so serving-only `IdleClass`
    /// is never charged beside earlier non-coexisting `qualification` or
    /// `loading` peaks, while split-store `Upload`/`HostShared`/`Host` idle
    /// demand is properly placed on its target store.
    pub fn resident_store_demands(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        include_idle: bool,
    ) -> Result<StoreDemands, String> {
        self.store_demands_inner(topology, executor, include_idle)
    }

    /// Single-owner per-phase device-store peak derivation from `components`
    /// and `(topology, executor)`.
    fn phase_peaks(
        &self,
        components: ComponentDemands,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<PhasePeaks, String> {
        let unified_host = is_unified_host(topology, executor);
        let place = |demand: ClaimDemand| -> Result<(u64, u64), String> {
            if unified_host {
                let bytes = demand
                    .checked_bytes()
                    .ok_or_else(|| "unified component weight demand overflows".to_owned())?;
                Ok((bytes, 0))
            } else {
                let placed = StoreDemands::from_claim_demand(topology, executor, demand)?;
                Ok((placed.device_bytes(), placed.host_store_bytes().unwrap_or(0)))
            }
        };
        let (target_dev, target_host) = place(components.target)?;
        let (head_dev, head_host) = place(components.head)?;
        let (vision_dev, vision_host) = place(components.vision)?;
        let target_floor_dev = target_dev
            .checked_sub(self.deferred_bank_bytes)
            .ok_or_else(|| "deferred bank bytes exceed target device weight bytes".to_owned())?;
        let (graph_device_reduction, graph_host_addition) = if unified_host {
            (0, 0)
        } else {
            self.split_graph_upload_adjustment(topology, executor)?
        };
        let prepared_all = self.bounds.prepared_resource_bytes()?;
        let optional_consts = components.optional_binding_constants()?;
        let prepared_target_dev = prepared_all
            .checked_sub(optional_consts)
            .and_then(|bytes| bytes.checked_sub(graph_device_reduction))
            .ok_or_else(|| "optional constants or graph upload exceed prepared resources".to_owned())?;
        let has_head = components.has_head(self.bounds.head_upload_peak_bytes);
        let (vision_runtime_dev, vision_runtime_host) = if unified_host {
            (self.bounds.vision_runtime_graph.total_bytes()?, 0)
        } else {
            self.bounds.vision_runtime_graph.placed(topology, executor)?
        };
        let vision_transient_dev = self.bounds.component_upload_bytes.max(vision_runtime_dev);
        let vision_staging_host = self.bounds.component_upload_bytes.max(vision_runtime_host);
        let has_vision = components.has_vision(vision_transient_dev);
        let qualification = self.bounds.qualification_phase_bytes()?;
        let target_loading = target_floor_dev
            .checked_add(prepared_target_dev)
            .and_then(|bytes| bytes.checked_add(self.startup_state_bytes))
            .and_then(|bytes| bytes.checked_add(self.bounds.target_upload_peak_bytes))
            .ok_or_else(|| "target startup phase charge overflows".to_owned())?;
        let head_loading = if has_head {
            target_dev
                .checked_add(head_dev)
                .and_then(|bytes| bytes.checked_add(components.head_binding_constants))
                .and_then(|bytes| bytes.checked_add(prepared_target_dev))
                .and_then(|bytes| bytes.checked_add(self.startup_state_bytes))
                .and_then(|bytes| bytes.checked_add(self.bounds.head_upload_peak_bytes))
                .ok_or_else(|| "head startup phase charge overflows".to_owned())?
        } else {
            0
        };
        let decode_steady = target_dev
            .checked_add(head_dev)
            .and_then(|bytes| bytes.checked_add(components.head_binding_constants))
            .and_then(|bytes| bytes.checked_add(prepared_target_dev))
            .and_then(|bytes| bytes.checked_add(self.state_bytes))
            .ok_or_else(|| "decode serving phase charge overflows".to_owned())?;
        let vision_serving = if has_vision {
            target_floor_dev
                .checked_add(vision_dev)
                .and_then(|bytes| bytes.checked_add(components.vision_binding_constants))
                .and_then(|bytes| bytes.checked_add(prepared_target_dev))
                .and_then(|bytes| bytes.checked_add(self.state_bytes))
                .and_then(|bytes| bytes.checked_add(vision_transient_dev))
                .ok_or_else(|| "vision serving phase charge overflows".to_owned())?
        } else {
            0
        };
        // On split discrete GPUs with whole (parkable) head weights, the
        // drafter parks in host RAM during vision encode and restores with
        // zero `head_upload_peak_bytes`. On unified memory (or non-parkable
        // heads), runtime tries keeping head resident beside vision (`coexist`)
        // first and only unloads/re-imports head (`swap_reimport`) on capacity
        // refusal, so the exact necessary and sufficient capacity is
        // `min(coexist, swap_reimport)`.
        let parks_head_for_vision =
            !unified_host && has_head && has_vision && components.head_parkable && head_dev > 0;
        let decode_reimport = if has_head && has_vision && !parks_head_for_vision {
            let coexist = vision_serving
                .checked_add(head_dev)
                .and_then(|bytes| bytes.checked_add(components.head_binding_constants))
                .ok_or_else(|| "vision+head coexist phase charge overflows".to_owned())?;
            let swap_reimport = target_floor_dev
                .checked_add(head_dev)
                .and_then(|bytes| bytes.checked_add(components.head_binding_constants))
                .and_then(|bytes| bytes.checked_add(prepared_target_dev))
                .and_then(|bytes| bytes.checked_add(self.state_bytes))
                .and_then(|bytes| bytes.checked_add(self.bounds.head_upload_peak_bytes))
                .ok_or_else(|| "decode reimport phase charge overflows".to_owned())?;
            coexist.min(swap_reimport)
        } else {
            0
        };
        let host_weights = target_host
            .checked_add(head_host.max(vision_host))
            .ok_or_else(|| "split host weight storage overflows".to_owned())?;
        let head_park_host = if parks_head_for_vision { head_dev } else { 0 };
        Ok(PhasePeaks {
            qualification,
            target_loading,
            head_loading,
            decode_steady,
            decode_reimport,
            vision_serving,
            vision_staging_host,
            host_weights,
            graph_host_addition,
            head_park_host,
        })
    }

    fn store_demands_inner(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        include_idle: bool,
    ) -> Result<StoreDemands, String> {
        let host_bytes = self.host_bytes()?;
        let idle_placed = if include_idle {
            StoreDemands::from_claim_demand(topology, executor, self.idle_class_demand)?
        } else {
            StoreDemands::Unified { device: 0, host: 0 }
        };
        let idle_device = idle_placed.device_bytes();
        let idle_host = idle_placed.host_store_bytes().unwrap_or(0);
        let unified_host = is_unified_host(topology, executor);
        if let Some(components) = self.components {
            let peaks = self.phase_peaks(components, topology, executor)?;
            let decode_with_idle = peaks
                .decode_steady
                .checked_add(idle_device)
                .ok_or_else(|| "serving idle device charge overflows".to_owned())?;
            let device = peaks.device_peak().max(decode_with_idle);
            if unified_host {
                let _ = device
                    .checked_add(host_bytes)
                    .ok_or_else(|| "unified allocation charge overflows".to_owned())?;
                return Ok(StoreDemands::Unified {
                    device,
                    host: host_bytes,
                });
            }
            let loading_staging = self
                .bounds
                .target_upload_peak_bytes
                .max(self.bounds.head_upload_peak_bytes);
            let vision_staging = peaks
                .vision_staging_host
                .checked_add(peaks.head_park_host)
                .ok_or_else(|| "split vision host staging overflows".to_owned())?;
            let serving_staging = if include_idle {
                let idle_staging = peaks
                    .vision_staging_host
                    .checked_add(idle_host)
                    .ok_or_else(|| "split serving host idle charge overflows".to_owned())?;
                vision_staging.max(idle_staging)
            } else {
                vision_staging
            };
            let host_peak_staging = loading_staging.max(serving_staging);
            let host = host_bytes
                .checked_add(peaks.host_weights)
                .and_then(|bytes| bytes.checked_add(peaks.graph_host_addition))
                .and_then(|bytes| bytes.checked_add(host_peak_staging))
                .ok_or_else(|| "host charge overflows".to_owned())?;
            return Ok(StoreDemands::Split { device, host });
        }
        // Synthetic struct-literal fixtures (constructed without `compose`).
        let serving_phase_bytes = self
            .serving_bytes
            .checked_add(self.bounds.component_upload_bytes)
            .ok_or_else(|| "assessment serving peak overflow".to_owned())?;
        let qualification_phase_bytes = self.bounds.qualification_phase_bytes()?;
        if unified_host {
            let serving_with_idle = serving_phase_bytes
                .checked_add(idle_device)
                .ok_or_else(|| "unified serving idle charge overflows".to_owned())?;
            let device = qualification_phase_bytes
                .max(self.phase_b_allocation_bytes.max(serving_with_idle));
            let _ = device
                .checked_add(host_bytes)
                .ok_or_else(|| "unified allocation charge overflows".to_owned())?;
            Ok(StoreDemands::Unified {
                device,
                host: host_bytes,
            })
        } else {
            let host_weights = self.split_host_weight_bytes(topology, executor)?;
            let (graph_device_reduction, graph_host_addition) =
                self.split_graph_upload_adjustment(topology, executor)?;
            let serving_device = serving_phase_bytes
                .checked_sub(host_weights)
                .and_then(|bytes| bytes.checked_sub(graph_device_reduction))
                .ok_or_else(|| "host weight storage exceeds serving charge".to_owned())?;
            let serving_device_with_idle = serving_device
                .checked_add(idle_device)
                .ok_or_else(|| "split serving idle device charge overflows".to_owned())?;
            let phase_b_device = self
                .phase_b_allocation_bytes
                .checked_sub(host_weights)
                .and_then(|bytes| bytes.checked_sub(graph_device_reduction))
                .ok_or_else(|| "host weight storage exceeds allocation charge".to_owned())?
                .max(serving_device_with_idle);
            let device = qualification_phase_bytes.max(phase_b_device);
            let host_peak_staging = if include_idle {
                let loading_staging = self
                    .bounds
                    .target_upload_peak_bytes
                    .max(self.bounds.head_upload_peak_bytes);
                let serving_staging = self
                    .bounds
                    .component_upload_bytes
                    .checked_add(idle_host)
                    .ok_or_else(|| "split serving host idle charge overflows".to_owned())?;
                loading_staging.max(serving_staging)
            } else {
                self.staging_bytes
            };
            let host = host_bytes
                .checked_add(host_weights)
                .and_then(|bytes| bytes.checked_add(graph_host_addition))
                .and_then(|bytes| bytes.checked_add(host_peak_staging))
                .ok_or_else(|| "host charge overflows".to_owned())?;
            Ok(StoreDemands::Split { device, host })
        }
    }

    /// Slack in the allocation store between the overall peak
    /// ([`Self::store_demands`]) and the bank-growing peak
    /// (`max(decode_steady, head_loading)`). When Phase A (qualification),
    /// Phase B1a (target upload), or Phase B2-Vision (lazy vision at bank
    /// floor) exceeds the bank-growing phases at a bank's floor, elastic
    /// `CacheKind::Bank` slots past floor absorb this slack before growing
    /// `allocation_bytes`.
    pub(crate) fn bank_growth_slack(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<u64, String> {
        if let Some(components) = self.components {
            let peaks = self.phase_peaks(components, topology, executor)?;
            return Ok(peaks.device_peak().saturating_sub(peaks.growing_peak()));
        }
        let serving_peak = self
            .serving_bytes
            .checked_add(self.bounds.component_upload_bytes)
            .ok_or_else(|| "assessment serving peak overflow".to_owned())?;
        let weight_bytes = self
            .weight_demand
            .checked_bytes()
            .ok_or_else(|| "weight demand overflows".to_owned())?;
        let head_loading_peak = weight_bytes
            .checked_add(self.bounds.prepared_resource_bytes()?)
            .and_then(|bytes| bytes.checked_add(self.startup_state_bytes))
            .and_then(|bytes| bytes.checked_add(self.bounds.head_upload_peak_bytes))
            .ok_or_else(|| "assessment head startup charge overflow".to_owned())?;
        let growing_peak = serving_peak.max(head_loading_peak);
        let unified_host = is_unified_host(topology, executor);
        let growing_allocation = if unified_host {
            growing_peak
                .checked_add(self.host_bytes()?)
                .ok_or_else(|| "unified serving peak overflows".to_owned())?
        } else {
            let host_weights = self.split_host_weight_bytes(topology, executor)?;
            let (graph_device_reduction, _) =
                self.split_graph_upload_adjustment(topology, executor)?;
            growing_peak
                .checked_sub(host_weights)
                .and_then(|bytes| bytes.checked_sub(graph_device_reduction))
                .ok_or_else(|| "host weight storage exceeds serving peak".to_owned())?
        };
        let peak_allocation = self.store_demands(topology, executor)?.allocation_bytes();
        Ok(peak_allocation.saturating_sub(growing_allocation))
    }

    /// Slack in the device allocation store attributable solely to the lazy
    /// Phase B2-Vision peak exceeding every non-vision phase (`qualification`,
    /// `B1a`, `B1b`, `B2-Decode`). Because lazy `vision` is never resident
    /// during startup or text prefill (`open_group`), split discrete devices
    /// have this room physically free when opening a prompt group class.
    pub(crate) fn vision_only_slack(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<u64, String> {
        let Some(components) = self.components else {
            return Ok(0);
        };
        let peaks = self.phase_peaks(components, topology, executor)?;
        Ok(peaks.device_peak().saturating_sub(peaks.non_vision_device_peak()))
    }

    /// Per-store startup peak demand: the max of Phase A (qualification),
    /// Phase B1a (non-banked + floor target weights, target prepared resources,
    /// startup state, and target upload window), and Phase B1b (target + head
    /// weights, head constants, target prepared resources, startup state, and
    /// head upload window after the target upload window is released and the
    /// bank opens), excluding lazy `vision` and elastic KV history allocated on
    /// demand as prompts grow.
    pub fn startup_store_demands(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<StoreDemands, String> {
        let host_bytes = self.host_bytes()?;
        let unified_host = is_unified_host(topology, executor);
        if let Some(components) = self.components {
            let peaks = self.phase_peaks(components, topology, executor)?;
            let device = peaks
                .qualification
                .max(peaks.target_loading.max(peaks.head_loading));
            if unified_host {
                let _ = device
                    .checked_add(host_bytes)
                    .ok_or_else(|| "unified startup byte count overflow".to_owned())?;
                return Ok(StoreDemands::Unified {
                    device,
                    host: host_bytes,
                });
            }
            let startup_staging = self
                .bounds
                .target_upload_peak_bytes
                .max(self.bounds.head_upload_peak_bytes);
            let host = host_bytes
                .checked_add(peaks.host_weights)
                .and_then(|bytes| bytes.checked_add(peaks.graph_host_addition))
                .and_then(|bytes| bytes.checked_add(startup_staging))
                .ok_or_else(|| "host startup charge overflows".to_owned())?;
            return Ok(StoreDemands::Split { device, host });
        }
        let weight_bytes = self
            .weight_demand
            .checked_bytes()
            .ok_or_else(|| "weight demand overflows".to_owned())?;
        let prepared_resources = self.bounds.prepared_resource_bytes()?;
        let qualification = self.bounds.qualification_phase_bytes()?;
        let loading_weights = weight_bytes
            .checked_sub(self.deferred_bank_bytes)
            .ok_or_else(|| "deferred bank bytes exceed weight bytes".to_owned())?;
        let phase_b1a = loading_weights
            .checked_add(prepared_resources)
            .and_then(|bytes| bytes.checked_add(self.startup_state_bytes))
            .and_then(|bytes| bytes.checked_add(self.bounds.target_upload_peak_bytes))
            .ok_or_else(|| "startup target load bytes overflow".to_owned())?;
        let phase_b1b = weight_bytes
            .checked_add(prepared_resources)
            .and_then(|bytes| bytes.checked_add(self.startup_state_bytes))
            .and_then(|bytes| bytes.checked_add(self.bounds.head_upload_peak_bytes))
            .ok_or_else(|| "startup head load bytes overflow".to_owned())?;
        let phase_b_startup = phase_b1a.max(phase_b1b);
        if unified_host {
            let device = qualification.max(phase_b_startup);
            let _ = device
                .checked_add(host_bytes)
                .ok_or_else(|| "unified startup byte count overflow".to_owned())?;
            Ok(StoreDemands::Unified {
                device,
                host: host_bytes,
            })
        } else {
            let host_weights = self.split_host_weight_bytes(topology, executor)?;
            let (graph_device_reduction, graph_host_addition) =
                self.split_graph_upload_adjustment(topology, executor)?;
            let phase_b_device = phase_b_startup
                .checked_sub(host_weights)
                .and_then(|bytes| bytes.checked_sub(graph_device_reduction))
                .ok_or_else(|| "host weight storage exceeds startup charge".to_owned())?;
            let device = qualification.max(phase_b_device);
            let host = host_bytes
                .checked_add(host_weights)
                .and_then(|bytes| bytes.checked_add(graph_host_addition))
                .and_then(|bytes| bytes.checked_add(self.staging_bytes))
                .ok_or_else(|| "host startup charge overflows".to_owned())?;
            Ok(StoreDemands::Split { device, host })
        }
    }

    /// Startup device-store bytes required to load this plan (weights in the
    /// device store + prepared resources + startup state + startup additional
    /// bytes, plus host-side bytes on unified memory). Used by `LoadPreview`.
    pub fn startup_required_bytes(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<u64, String> {
        Ok(self.startup_store_demands(topology, executor)?.allocation_bytes())
    }

    /// Steady-state allocation-store bytes at short context (`startup_state_bytes`
    /// instead of full `state_bytes`) when an elastic bank holds `extra_bank_bytes`
    /// above its planned settled slots (including unified host bytes on UMA).
    /// Single-owner derivation directly from [`Self::phase_peaks`] (`decode_steady`).
    pub(crate) fn short_context_decode_steady_bytes(
        &self,
        extra_bank_bytes: u64,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<u64, String> {
        let unallocated_kv = self.state_bytes.saturating_sub(self.startup_state_bytes);
        let unified_host = is_unified_host(topology, executor);
        if let Some(components) = self.components {
            let peaks = self.phase_peaks(components, topology, executor)?;
            let device = peaks
                .decode_steady
                .saturating_sub(unallocated_kv)
                .checked_add(extra_bank_bytes)
                .ok_or_else(|| "short-context decode steady device charge overflows".to_owned())?;
            return if unified_host {
                device
                    .checked_add(self.host_bytes()?)
                    .ok_or_else(|| "short-context decode steady unified charge overflows".to_owned())
            } else {
                Ok(device)
            };
        }
        self.store_demands(topology, executor)?
            .allocation_bytes()
            .saturating_sub(unallocated_kv)
            .checked_add(extra_bank_bytes)
            .ok_or_else(|| "short-context decode steady charge overflows".to_owned())
    }

    /// Physical weight allocation in the separate host domain on a split device.
    pub fn host_weight_bytes(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<u64, String> {
        match self.components {
            Some(components) => Ok(self.phase_peaks(components, topology, executor)?.host_weights),
            None => self.split_host_weight_bytes(topology, executor),
        }
    }

    /// Device-side runtime overhead (prepared programs, graph pools, recorded
    /// graphs, workspace, device process bytes, and loading peaks) excluding
    /// resident weights and workload state.
    pub fn device_overhead_bytes(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<u64, String> {
        let demands = self.store_demands(topology, executor)?;
        let total_weights = self
            .weight_demand
            .checked_bytes()
            .ok_or("weight demand overflows")?;
        let device_weights = match demands {
            StoreDemands::Unified { .. } => total_weights,
            StoreDemands::Split { .. } => {
                let host_weights = self.host_weight_bytes(topology, executor)?;
                total_weights.saturating_sub(host_weights)
            }
        };
        Ok(demands
            .device_bytes()
            .saturating_sub(device_weights)
            .saturating_sub(self.state_bytes))
    }

    /// What `domains`, this charge's fit, require in all: the weights (their
    /// complete physical demand, [`Self::weight_demand`], in every storage
    /// it lies in: of a streamed plan, what its bank and host tier hold),
    /// the workload's state, and the rest as overhead.
    pub fn breakdown(&self, domains: &[DomainFit]) -> Result<MemoryBreakdown, String> {
        let weights_bytes = self.weight_demand.checked_bytes().ok_or("weight demand overflows")?;
        MemoryBreakdown::from_domains(domains, weights_bytes, self.state_bytes)
    }

    /// Whether the charge fits `executor` at stable capacity via the single
    /// [`super::MemoryBudget::stable`] and [`Self::store_demands`] owner.
    pub fn assess_fit(
        &self,
        topology: &DeviceTopology,
        executor: &Executor,
        status: &Status,
    ) -> Result<AssessmentFit, String> {
        super::MemoryBudget::stable(topology, executor, status)
            .map_err(|error| error.to_string())?
            .fit(topology, executor, self)
            .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests;
