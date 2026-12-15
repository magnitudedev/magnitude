//! Single-owner compiler device specification (`DeviceSpec`), dialect version floor,
//! and soft/empirical on-chip hierarchy.
//!
//! Ownership boundaries (see `seismic_ownership_architecture.md` §2 Owner 1 & §4.1):
//! - Physical topology (`seismic_topology::PhysicalIdentity`, `StoreIdentity`,
//!   `ConstraintId`, routes) is owned by `seismic-topology`.
//! - [`DeviceSpec`] describes **one enabled API/compiler context** keyed to a
//!   physical [`PhysicalIdentity`]. Opening the same physical GPU through CUDA
//!   and Vulkan produces two distinct [`DeviceSpec`]s sharing one `device_id`.
//! - [`DeviceCapabilities`], [`HardExecutionLimits`], and [`DialectVersionFloor`]
//!   govern **legality** and **compile cache identity** (projected via
//!   [`DeviceLegalityKey`] / [`DeviceSpec::legality_digest_bytes`]).
//! - [`OnChipHierarchySpec`] governs **performance pricing** only and never
//!   alters legality or [`DeviceLegalityKey`].
//! - Leaf ISA emitters construct their own emitter configuration (`PtxTarget`,
//!   `SpirvTarget`, `SpirvCapFlags`, etc.) from [`DeviceSpec`]; this module
//!   carries zero emitter-internal config structs, zero `batch_m`, and zero
//!   vendor-name dispatch logic.

use std::fmt;
use std::hash::{Hash, Hasher};

use seismic_measure::{ExecutorKey, StoreKey};
use serde::{Deserialize, Serialize};

pub use seismic_topology::{HostNode, PhysicalIdentity};

use crate::recipe::{
    ExecutionModeEdge, ExecutionModeKind, FloatControlCapabilities, FloatControlsIndependence,
    FloatWidthControlCapabilities, MatrixAddressMapping, MatrixAtomScope, MatrixAtomSpec,
    MatrixElem, MatrixLayoutTransparency, MatrixOperandLoaderConstraint, MatrixScaleFormat,
    MatrixScaleSupport, PackedDotSignMode, PackedDotSpec, StorageCapabilities, SubgroupContract,
    SubgroupOps,
};

#[derive(Deserialize)]
struct DeviceSpecWire {
    device_id: PhysicalIdentity,
    capabilities: DeviceCapabilities,
    limits: HardExecutionLimits,
    dialect_floor: DialectVersionFloor,
    hierarchy: OnChipHierarchySpec,
    cpu_sibling_owners: Vec<u32>,
}

/// Single-owner compiler description of one enabled API/compiler context on a
/// physical device.
///
/// Sealed and validated by construction ([`Self::try_new`] and serde
/// `#[serde(try_from = "DeviceSpecWire")]`): dangling `mode_edge_index`
/// references, zero-dimension matrix atoms, and inconsistent hard limits are
/// structurally unrepresentable.
///
/// The four semantic pillars are strictly orthogonal:
/// 1. [`Self::capabilities`] — ISA & execution-model legality witnesses.
/// 2. [`Self::limits`] — hard per-launch ceilings (single owner).
/// 3. [`Self::dialect_floor`] — pure dialect/ABI version floor.
/// 4. [`Self::hierarchy`] — soft/empirical on-chip pricing physics (never alters legality).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DeviceSpecWire")]
pub struct DeviceSpec {
    /// Physical device identity shared across APIs/drivers in `seismic-topology`.
    device_id: PhysicalIdentity,
    /// Hardware ISA and execution-model capability witnesses.
    capabilities: DeviceCapabilities,
    /// Hard per-launch legality ceilings.
    limits: HardExecutionLimits,
    /// Pure dialect / ABI version floor for leaf ISA emitters.
    dialect_floor: DialectVersionFloor,
    /// Pure static on-chip memory and domain topology (never carries empirical rates
    /// and never alters legality).
    hierarchy: OnChipHierarchySpec,
    /// Additional permitted CPU workers, indexed after the physical cores.
    cpu_sibling_owners: Vec<u32>,
}

impl TryFrom<DeviceSpecWire> for DeviceSpec {
    type Error = DeviceSpecError;

    fn try_from(wire: DeviceSpecWire) -> Result<Self, Self::Error> {
        let mut spec = Self::try_new(
            wire.device_id,
            wire.capabilities,
            wire.limits,
            wire.dialect_floor,
            wire.hierarchy,
        )?;
        spec = spec.with_cpu_sibling_owners(wire.cpu_sibling_owners)?;
        Ok(spec)
    }
}

impl DeviceSpec {
    /// Construct and validate a [`DeviceSpec`], rejecting dangling `mode_edge_index`
    /// references, zero-dimension matrix atoms, and invalid/inconsistent hard limits.
    pub fn try_new(
        device_id: PhysicalIdentity,
        capabilities: DeviceCapabilities,
        limits: HardExecutionLimits,
        dialect_floor: DialectVersionFloor,
        hierarchy: OnChipHierarchySpec,
    ) -> Result<Self, DeviceSpecError> {
        let spec = Self {
            device_id,
            capabilities,
            limits,
            dialect_floor,
            hierarchy,
            cpu_sibling_owners: Vec::new(),
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Attach the opened pool's ordered mapping. Offline targets have no
    /// permission to schedule siblings unless they supply it explicitly.
    pub fn with_cpu_sibling_owners(mut self, owners: Vec<u32>) -> Result<Self, DeviceSpecError> {
        self.cpu_sibling_owners = owners;
        self.validate()?;
        Ok(self)
    }

    pub fn cpu_sibling_owners(&self) -> &[u32] {
        &self.cpu_sibling_owners
    }

    pub fn device_id(&self) -> &PhysicalIdentity {
        &self.device_id
    }

    pub fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    pub fn limits(&self) -> &HardExecutionLimits {
        &self.limits
    }

    pub fn dialect_floor(&self) -> DialectVersionFloor {
        self.dialect_floor
    }

    /// Native f32 packet capacity of each CPU worker. GPU lanes belong to
    /// the subgroup contract instead.
    pub fn cpu_simd_lanes(&self) -> Option<u32> {
        match self.dialect_floor {
            DialectVersionFloor::CpuIsa { simd_lanes, .. } => Some(simd_lanes),
            _ => None,
        }
    }

    pub fn hierarchy(&self) -> &OnChipHierarchySpec {
        &self.hierarchy
    }

    /// Decompose into owned parts for controlled reconstruction via [`Self::try_new`].
    pub fn into_parts(
        self,
    ) -> (
        PhysicalIdentity,
        DeviceCapabilities,
        HardExecutionLimits,
        DialectVersionFloor,
        OnChipHierarchySpec,
    ) {
        (
            self.device_id,
            self.capabilities,
            self.limits,
            self.dialect_floor,
            self.hierarchy,
        )
    }

    /// Return a validated copy with updated soft `hierarchy` (never alters legality).
    pub fn with_hierarchy(mut self, hierarchy: OnChipHierarchySpec) -> Result<Self, DeviceSpecError> {
        self.hierarchy = hierarchy;
        self.validate()?;
        Ok(self)
    }

    /// Whether this target supports Hopper/Blackwell Programmatic Dependent
    /// Launch (`griddepcontrol`, CUDA `sm_90+`).
    pub fn has_pdl(&self) -> bool {
        matches!(
            self.dialect_floor,
            DialectVersionFloor::CudaPtx { sm_arch, .. } if sm_arch >= 90
        )
    }

    /// Canonical cross-process [`ExecutorKey`] for this [`DeviceSpec`]'s
    /// `(dialect_floor, device_id)` context.
    pub fn default_executor_key(&self) -> ExecutorKey {
        let backend = match self.dialect_floor {
            DialectVersionFloor::CudaPtx { .. } => "cuda",
            DialectVersionFloor::MetalMsl { .. } => "metal",
            DialectVersionFloor::VulkanSpirv { .. } => "vulkan",
            DialectVersionFloor::CpuIsa { .. } => "cpu",
        };
        ExecutorKey::new(format!("{backend}:{}", self.device_id))
    }

    /// Canonical cross-process primary [`StoreKey`] for this [`DeviceSpec`]'s
    /// device memory (or `"host-ram"` for CPU contexts).
    pub fn default_store_key(&self) -> StoreKey {
        match self.dialect_floor {
            DialectVersionFloor::CpuIsa { .. } => StoreKey::from("host-ram"),
            _ => StoreKey::new(format!("device-memory:{}", self.device_id)),
        }
    }

    /// Validate structural invariants of this [`DeviceSpec`]:
    /// - Every `MatrixAtomSpec` has non-zero `(m, n, k)` and any `mode_edge_index`
    ///   resolves into `capabilities.execution_mode_edges` (never silently mapped to `None`).
    /// - Hard execution limits are internally consistent (`max_threads_per_cta > 0`,
    ///   each `max_local_size[axis]` in `1..=max_threads_per_cta` with 3D product
    ///   `>= max_threads_per_cta`, `max_static_smem_bytes_per_cta <= max_smem_bytes_per_cta`,
    ///   `reserved_smem_bytes_per_cta <= max_smem_bytes_per_cta`, and `max_grid_dim` axes `> 0`).
    pub fn validate(&self) -> Result<(), DeviceSpecError> {
        if let Some(&last) = self.cpu_sibling_owners.last() {
            if self.cpu_simd_lanes().is_none()
                || !self.cpu_sibling_owners.is_sorted()
                || last as usize >= self.hierarchy.execution_domain_ids.len()
            {
                return Err(DeviceSpecError::InvalidHardLimit("invalid CPU sibling placement"));
            }
        }
        if let Some(lanes) = self.cpu_simd_lanes() {
            if !matches!(lanes, 1 | 4 | 8 | 16) {
                return Err(DeviceSpecError::InvalidHardLimit("unsupported CPU SIMD packet width"));
            }
            if self.capabilities.subgroup != SubgroupContract::NoSubgroup
                || self.capabilities.subgroup_ops != SubgroupOps::NONE
            {
                return Err(DeviceSpecError::InvalidHardLimit(
                    "CPU workers cannot declare cooperative subgroups",
                ));
            }
        }
        use MemoryLevelRole::*;
        let pools = &self.hierarchy.shared_pools;
        for (index, pool) in pools.iter().enumerate() {
            if pool.total_bytes == 0 || !pool.register_union_tax.is_finite()
                || pool.register_union_tax < 0.0
                || pools[..index].iter().any(|other| other.id == pool.id)
            {
                return Err(DeviceSpecError::InvalidSharedPool(pool.id));
            }
        }
        let levels = &self.hierarchy.memory_levels;
        for (i, level) in levels.iter().enumerate() {
            if levels[..i].iter().any(|prev| {
                prev.role == level.role || matches!((prev.role, level.role),
                    (UnifiedL2Dram, L2 | Dram) | (L2 | Dram, UnifiedL2Dram))
            }) {
                return Err(DeviceSpecError::InvalidMemoryRole(level.role));
            }
        }
        self.capabilities.validate_matrix_atoms()?;
        self.limits.validate()?;
        Ok(())
    }

    /// Borrow the canonical legality-only projection (`capabilities`, `limits`,
    /// `dialect_floor`), excluding `hierarchy`, `device_id`, soft mode transition
    /// timings (`enter_cost_ns` / `exit_cost_ns`).
    pub fn legality_key(&self) -> DeviceLegalityKey<'_> {
        DeviceLegalityKey {
            capabilities: &self.capabilities,
            limits: &self.limits,
            dialect_floor: &self.dialect_floor,
            cpu_sibling_owners: &self.cpu_sibling_owners,
        }
    }

    /// Single authoritative deterministic byte encoding of [`Self::legality_key`]
    /// suitable for feeding into a cryptographic compile-equivalence digest.
    ///
    /// Changing only [`Self::hierarchy`] (backing kinds, empirical rates, shared
    /// pools, mode edge transition timings, diagnostic level names),
    /// `ExecutionModeEdge::{enter_cost_ns, exit_cost_ns}`,
    /// or [`Self::device_id`] produces
    /// bit-identical bytes.
    pub fn legality_digest_bytes(&self) -> Vec<u8> {
        self.legality_key().to_canonical_bytes()
    }

    /// Return validated, context-bound [`MatrixAtomHandle`]s for every enumerated
    /// matrix atom on this device, retaining exact subgroup/saturation/scale/mode/
    /// loader/fragment contracts without lossy projection.
    pub fn matrix_atom_handles(&self) -> Vec<MatrixAtomHandle<'_>> {
        self.capabilities
            .matrix_atoms
            .iter()
            .enumerate()
            .map(|(atom_index, atom)| {
                let mode_requirements = atom.mode_edge_index.map(|idx| {
                    let edge = &self.capabilities.execution_mode_edges[usize::from(idx)];
                    ExecutionModeRequirements::from_edge(edge)
                });
                MatrixAtomHandle {
                    atom_index,
                    atom,
                    mode_requirements,
                    subgroup_contract: &self.capabilities.subgroup,
                }
            })
            .collect()
    }

    /// Look up one validated, context-bound [`MatrixAtomHandle`] by index.
    pub fn matrix_atom_handle(&self, atom_index: usize) -> Option<MatrixAtomHandle<'_>> {
        let atom = self.capabilities.matrix_atoms.get(atom_index)?;
        let mode_requirements = atom.mode_edge_index.map(|idx| {
            let edge = &self.capabilities.execution_mode_edges[usize::from(idx)];
            ExecutionModeRequirements::from_edge(edge)
        });
        Some(MatrixAtomHandle {
            atom_index,
            atom,
            mode_requirements,
            subgroup_contract: &self.capabilities.subgroup,
        })
    }

    /// Structurally enforce [`Self::limits`] and [`Self::capabilities`]'s subgroup-pinning /
    /// full-subgroup contract against a concrete launch resource request.
    ///
    /// Single authoritative launch legality check. Never consults [`Self::hierarchy`]:
    /// empirical backing or calibrated rates cannot make a launch legal or illegal.
    pub fn check_launch_limits(
        &self,
        request: &LaunchResourceRequest,
    ) -> Result<(), LaunchLimitViolation> {
        self.limits
            .check_launch_with_subgroup(request, &self.capabilities.subgroup)
    }

    /// Alias for [`Self::check_launch_limits`]: enforces hard execution limits,
    /// subgroup-pinning permission, VUID 02756 (`max_subgroups_per_cta`), and
    /// `require_full_subgroups` local-X divisibility.
    pub fn check_launch(
        &self,
        request: &LaunchResourceRequest,
    ) -> Result<(), LaunchLimitViolation> {
        self.check_launch_limits(request)
    }
}

/// Structural validation error returned by [`DeviceSpec::try_new`] / [`DeviceSpec::validate`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DeviceSpecError {
    /// An ambiguous, duplicate or conflicting memory service.
    InvalidMemoryRole(MemoryLevelRole),
    InvalidSharedPool(u16),
    /// A `MatrixAtomSpec` references an out-of-range `mode_edge_index`.
    DanglingModeEdge {
        atom_index: usize,
        mode_edge_index: u16,
        edge_count: usize,
    },
    /// A `MatrixAtomSpec` has a zero `(m, n, k)` dimension.
    ZeroMatrixAtomDim {
        atom_index: usize,
        m: u32,
        n: u32,
        k: u32,
    },
    /// A hard execution limit is invalid (e.g. zero max threads or zero grid axis).
    InvalidHardLimit(&'static str),
}

impl fmt::Display for DeviceSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSharedPool(id) => write!(f, "invalid or duplicate memory pool {id}"),
            Self::InvalidMemoryRole(role) => write!(f, "ambiguous or duplicate memory service {role:?}"),
            Self::DanglingModeEdge {
                atom_index,
                mode_edge_index,
                edge_count,
            } => write!(
                f,
                "matrix_atoms[{atom_index}] references dangling mode_edge_index {mode_edge_index} (execution_mode_edges.len() = {edge_count})"
            ),
            Self::ZeroMatrixAtomDim { atom_index, m, n, k } => write!(
                f,
                "matrix_atoms[{atom_index}] has zero dimension ({m}x{n}x{k})"
            ),
            Self::InvalidHardLimit(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for DeviceSpecError {}

/// Legality-only stateful execution mode requirements (ABI/register clobbers and
/// OS permission obligations), strictly excluding soft transition timings
/// (`enter_cost_ns` / `exit_cost_ns`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExecutionModeRequirements {
    pub kind: ExecutionModeKind,
    pub clobbers_vector_regs: bool,
    pub clobbers_callee_saved_fp: bool,
    pub requires_os_perm: bool,
    pub cluster_shared_unit: bool,
}

impl ExecutionModeRequirements {
    /// Project an [`ExecutionModeEdge`] onto its legality-only requirements,
    /// stripping soft transition latency timings (`enter_cost_ns` / `exit_cost_ns`).
    pub const fn from_edge(edge: &ExecutionModeEdge) -> Self {
        let clobbers_callee_saved_fp = matches!(edge.kind, ExecutionModeKind::StreamingMatrix);
        let requires_os_perm = matches!(edge.kind, ExecutionModeKind::TileConfig);
        Self {
            kind: edge.kind,
            clobbers_vector_regs: edge.clobbers_vector_regs,
            clobbers_callee_saved_fp,
            requires_os_perm,
            cluster_shared_unit: edge.cluster_shared_unit,
        }
    }
}

/// Context-bound handle to a validated [`MatrixAtomSpec`] inside a [`DeviceSpec`].
///
/// Retains the exact subgroup, saturation, scale, mode-requirement, and fragment
/// layout contract without lossy projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixAtomHandle<'a> {
    atom_index: usize,
    atom: &'a MatrixAtomSpec,
    mode_requirements: Option<ExecutionModeRequirements>,
    subgroup_contract: &'a SubgroupContract,
}

impl<'a> MatrixAtomHandle<'a> {
    pub const fn atom_index(&self) -> usize {
        self.atom_index
    }

    pub const fn spec(&self) -> &'a MatrixAtomSpec {
        self.atom
    }

    pub const fn shape(&self) -> (u32, u32, u32) {
        (self.atom.m, self.atom.n, self.atom.k)
    }

    pub const fn dtypes(&self) -> (MatrixElem, MatrixElem, MatrixElem) {
        (self.atom.a, self.atom.b, self.atom.acc)
    }

    pub const fn scope(&self) -> MatrixAtomScope {
        self.atom.scope
    }

    pub const fn required_subgroup_size(&self) -> Option<u32> {
        self.atom.required_subgroup_size
    }

    pub const fn subgroup_contract(&self) -> &'a SubgroupContract {
        self.subgroup_contract
    }

    pub const fn scale_support(&self) -> MatrixScaleSupport {
        self.atom.scale_support
    }

    pub const fn layout(&self) -> MatrixLayoutTransparency {
        self.atom.layout
    }

    pub const fn saturating_accumulation(&self) -> bool {
        self.atom.saturating_accumulation
    }

    pub const fn mode_edge_index(&self) -> Option<u16> {
        self.atom.mode_edge_index
    }

    pub const fn mode_requirements(&self) -> Option<ExecutionModeRequirements> {
        self.mode_requirements
    }

    /// Explicit operand A loader realization contract (falls back conservatively
    /// to `LinearOnly { transpose_supported: false }` if not witnessed on the atom).
    pub fn loader_a(&self) -> MatrixOperandLoaderConstraint {
        self.atom.effective_loader_a()
    }

    /// Explicit operand B loader realization contract (falls back conservatively
    /// to `LinearOnly { transpose_supported: false }` if not witnessed on the atom).
    pub fn loader_b(&self) -> MatrixOperandLoaderConstraint {
        self.atom.effective_loader_b()
    }

    /// Returns `true` iff this atom's `required_subgroup_size` (if any) is legal
    /// under the bound context's [`SubgroupContract`].
    pub fn is_subgroup_legal(&self) -> bool {
        self.atom.admits_subgroup(self.subgroup_contract)
    }
}

/// Hardware ISA and execution-model capability witnesses for one enabled context.
///
/// Reuses the single-owner witness types from [`crate::recipe`] with zero
/// duplication, zero `batch_m`, and zero backend-name dispatch.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceCapabilities {
    /// Subgroup / warp / SIMD-group execution contract.
    pub subgroup: SubgroupContract,
    /// Legal subgroup operations mask.
    pub subgroup_ops: SubgroupOps,
    /// Enumerated hardware matrix multiply-accumulate atoms.
    pub matrix_atoms: Vec<MatrixAtomSpec>,
    /// Enumerated hardware packed integer dot-product instructions.
    pub packed_dots: Vec<PackedDotSpec>,
    /// Native storage, addressing, shared/workgroup memory, and explicit non-implied
    /// arithmetic/atomic/FMA witnesses.
    pub storage: StorageCapabilities,
    /// Per-width IEEE-754 float-control execution-mode witnesses and cross-width
    /// independence (`VkPhysicalDeviceFloatControlsProperties`).
    pub float_controls: FloatControlCapabilities,
    /// Stateful execution mode transition edges referenced by
    /// [`MatrixAtomSpec::mode_edge_index`].
    pub execution_mode_edges: Vec<ExecutionModeEdge>,
}

impl DeviceCapabilities {
    /// Validate that every `MatrixAtomSpec` has non-zero dimensions and that every
    /// `Some(idx)` `mode_edge_index` resolves into `execution_mode_edges`.
    pub fn validate_matrix_atoms(&self) -> Result<(), DeviceSpecError> {
        for (atom_index, atom) in self.matrix_atoms.iter().enumerate() {
            if atom.m == 0 || atom.n == 0 || atom.k == 0 {
                return Err(DeviceSpecError::ZeroMatrixAtomDim {
                    atom_index,
                    m: atom.m,
                    n: atom.n,
                    k: atom.k,
                });
            }
            let _ = self.mode_edge_for(atom_index, atom)?;
        }
        Ok(())
    }

    /// Look up the associated stateful [`ExecutionModeEdge`] for `atom`, failing
    /// closed with [`DeviceSpecError::DanglingModeEdge`] if `mode_edge_index` is
    /// `Some(idx)` and out of range (never silently mapped to `None`).
    pub fn mode_edge(
        &self,
        atom: &MatrixAtomSpec,
    ) -> Result<Option<&ExecutionModeEdge>, DeviceSpecError> {
        self.mode_edge_for(0, atom)
    }

    fn mode_edge_for(
        &self,
        atom_index: usize,
        atom: &MatrixAtomSpec,
    ) -> Result<Option<&ExecutionModeEdge>, DeviceSpecError> {
        match atom.mode_edge_index {
            None => Ok(None),
            Some(idx) => self
                .execution_mode_edges
                .get(usize::from(idx))
                .map(Some)
                .ok_or(DeviceSpecError::DanglingModeEdge {
                    atom_index,
                    mode_edge_index: idx,
                    edge_count: self.execution_mode_edges.len(),
                }),
        }
    }

    /// Exact device membership, including scope, loader, scale, saturation
    /// and execution mode. A width-specific atom needs a guaranteed width.
    pub fn has_matrix_atom(&self, atom: &MatrixAtomSpec) -> bool {
        self.matrix_atoms.contains(atom) && atom.admits_subgroup(&self.subgroup)
    }
}

/// Per-unit execution limits exposed by the target. A compiler-managed
/// backend reports only launch geometry. Its measured saturation grid is
/// not a physical count of resident workgroups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResidencyLimits {
    Reported(ReportedResidency),
    /// Independent host workers, without an SM, warp pool or resident grid.
    Cpu,
    CompilerManaged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ReportedResidency {
    pub max_ctas_per_sm: u32,
    pub max_warps_per_sm: u32,
    pub max_regs_per_thread: u32,
    /// 32-bit register slots per multiprocessor, before shared-pool constraints.
    pub max_regs_per_sm: u32,
    pub reg_alloc_granularity: u32,
}

impl ResidencyLimits {
    pub const fn reported(&self) -> Option<&ReportedResidency> {
        match self {
            Self::Reported(limits) => Some(limits),
            Self::Cpu | Self::CompilerManaged => None,
        }
    }

    pub fn reported_mut(&mut self) -> Option<&mut ReportedResidency> {
        match self {
            Self::Reported(limits) => Some(limits),
            Self::Cpu | Self::CompilerManaged => None,
        }
    }
}

/// Hard per-launch legality ceilings for one enabled device context.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HardExecutionLimits {
    /// Maximum total threads per CTA / workgroup / threadgroup.
    pub max_threads_per_cta: u32,
    /// Hard per-axis maximum local/workgroup/threadgroup dimensions `[x, y, z]`.
    pub max_local_size: [u32; 3],
    pub residency: ResidencyLimits,
    /// Hard maximum total (static + dynamic + reserved) shared/workgroup memory bytes per CTA.
    pub max_smem_bytes_per_cta: u32,
    /// Hard maximum static shared/workgroup memory bytes per CTA (may be strictly
    /// smaller than total `max_smem_bytes_per_cta` on opt-in dynamic SMEM targets).
    pub max_static_smem_bytes_per_cta: u32,
    /// Hardware/driver-reserved shared memory bytes per CTA deducted from available
    /// CTA shared memory capacity (single owner; e.g. sm_90+ 1 KiB reserved SMEM).
    pub reserved_smem_bytes_per_cta: u32,
    /// Hard maximum kernel parameter / push-constant byte footprint.
    pub max_param_bytes: u32,
    /// Hard maximum 3D grid launch dimensions `[x, y, z]`.
    pub max_grid_dim: [u32; 3],
    /// Minimum required storage buffer binding alignment in bytes.
    pub min_buffer_alignment_bytes: u32,
    /// Whether the device legally supports in-dispatch host polling / visibility.
    pub supports_in_dispatch_host_poll: bool,
    /// Optional hard upper bound on the number of subgroups per CTA/workgroup
    /// (`VkPhysicalDeviceSubgroupSizeControlProperties::maxComputeWorkgroupSubgroups`).
    /// Enforces VUID 02756 (`local_x * local_y * local_z <= pinned_subgroup_size * max_subgroups_per_cta`).
    pub max_subgroups_per_cta: Option<u32>,
}

/// Register demand per thread distinguishing a proven physical register count
/// (post-ISA-allocation / ptxas) from a pre-emission heuristic estimate.
///
/// Only [`Self::ProvenPhysical`] triggers a hard legality rejection against
/// [`ReportedResidency::max_regs_per_thread`]; a [`Self::PreEmissionEstimate`]
/// is evaluated separately via [`HardExecutionLimits::exceeds_estimated_register_budget`]
/// so pre-emission heuristics never masquerade as proven physical legality bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegisterDemand {
    /// Post-compilation / hardware-proven physical register count per thread.
    ProvenPhysical(u32),
    /// Pre-emission IR-level register pressure estimate per thread.
    PreEmissionEstimate(u32),
}

impl RegisterDemand {
    pub const fn count(self) -> u32 {
        match self {
            Self::ProvenPhysical(n) | Self::PreEmissionEstimate(n) => n,
        }
    }

    pub const fn is_proven_physical(self) -> bool {
        matches!(self, Self::ProvenPhysical(_))
    }
}

impl HardExecutionLimits {
    /// Validate internal consistency of hard execution ceilings.
    pub fn validate(&self) -> Result<(), DeviceSpecError> {
        if self.max_threads_per_cta == 0 {
            return Err(DeviceSpecError::InvalidHardLimit(
                "max_threads_per_cta must be > 0",
            ));
        }
        for &axis_max in &self.max_local_size {
            if axis_max == 0 {
                return Err(DeviceSpecError::InvalidHardLimit(
                    "max_local_size axes must all be > 0",
                ));
            }
            if axis_max > self.max_threads_per_cta {
                return Err(DeviceSpecError::InvalidHardLimit(
                    "max_local_size axis cannot exceed max_threads_per_cta",
                ));
            }
        }
        let max_local_product = u64::from(self.max_local_size[0])
            .saturating_mul(u64::from(self.max_local_size[1]))
            .saturating_mul(u64::from(self.max_local_size[2]));
        if max_local_product < u64::from(self.max_threads_per_cta) {
            return Err(DeviceSpecError::InvalidHardLimit(
                "product of max_local_size axes cannot be less than max_threads_per_cta",
            ));
        }
        if self.max_static_smem_bytes_per_cta > self.max_smem_bytes_per_cta {
            return Err(DeviceSpecError::InvalidHardLimit(
                "max_static_smem_bytes_per_cta cannot exceed max_smem_bytes_per_cta",
            ));
        }
        if self.reserved_smem_bytes_per_cta > self.max_smem_bytes_per_cta {
            return Err(DeviceSpecError::InvalidHardLimit(
                "reserved_smem_bytes_per_cta cannot exceed max_smem_bytes_per_cta",
            ));
        }
        if self.max_grid_dim.iter().any(|&d| d == 0) {
            return Err(DeviceSpecError::InvalidHardLimit(
                "max_grid_dim axes must all be > 0",
            ));
        }
        if let ResidencyLimits::Reported(r) = self.residency {
            if [r.max_regs_per_sm, r.max_regs_per_thread, r.reg_alloc_granularity,
                r.max_warps_per_sm, r.max_ctas_per_sm].contains(&0)
            {
                return Err(DeviceSpecError::InvalidHardLimit(
                    "reported residency limits must all be positive",
                ));
            }
        }
        if self.max_subgroups_per_cta == Some(0) {
            return Err(DeviceSpecError::InvalidHardLimit(
                "max_subgroups_per_cta must be > 0 when present",
            ));
        }
        Ok(())
    }

    /// Returns `true` iff `demand` (whether proven physical or pre-emission estimate)
    /// exceeds a reported per-thread maximum.
    pub const fn exceeds_estimated_register_budget(&self, demand: RegisterDemand) -> bool {
        match self.residency {
            ResidencyLimits::Reported(r) => demand.count() > r.max_regs_per_thread,
            ResidencyLimits::Cpu | ResidencyLimits::CompilerManaged => false,
        }
    }

    /// Single authoritative hard-limit check for a concrete [`LaunchResourceRequest`].
    pub fn check_launch(
        &self,
        request: &LaunchResourceRequest,
    ) -> Result<(), LaunchLimitViolation> {
        for (axis, (&req_dim, &max_dim)) in request
            .local_size
            .iter()
            .zip(self.max_local_size.iter())
            .enumerate()
        {
            if req_dim == 0 {
                return Err(LaunchLimitViolation::LocalSizeZero { axis: axis as u8 });
            }
            if req_dim > max_dim {
                return Err(LaunchLimitViolation::LocalSizeAxisExceeded {
                    axis: axis as u8,
                    requested: req_dim,
                    max: max_dim,
                });
            }
        }
        let total_threads = request
            .local_size
            .iter()
            .try_fold(1u32, |acc, &d| acc.checked_mul(d))
            .unwrap_or(u32::MAX);
        if total_threads > self.max_threads_per_cta {
            return Err(LaunchLimitViolation::ThreadsPerCtaExceeded {
                requested: total_threads,
                max: self.max_threads_per_cta,
            });
        }
        if request.static_smem_bytes_per_cta > self.max_static_smem_bytes_per_cta {
            return Err(LaunchLimitViolation::StaticSmemBytesPerCtaExceeded {
                requested: request.static_smem_bytes_per_cta,
                max: self.max_static_smem_bytes_per_cta,
            });
        }
        let total_smem = request
            .static_smem_bytes_per_cta
            .checked_add(request.dynamic_smem_bytes_per_cta)
            .and_then(|s| s.checked_add(self.reserved_smem_bytes_per_cta))
            .unwrap_or(u32::MAX);
        if total_smem > self.max_smem_bytes_per_cta {
            return Err(LaunchLimitViolation::SmemBytesPerCtaExceeded {
                requested: total_smem,
                max: self.max_smem_bytes_per_cta,
            });
        }
        if request.param_bytes > self.max_param_bytes {
            return Err(LaunchLimitViolation::ParamBytesExceeded {
                requested: request.param_bytes,
                max: self.max_param_bytes,
            });
        }
        if let (RegisterDemand::ProvenPhysical(regs), ResidencyLimits::Reported(r)) =
            (request.regs_per_thread, self.residency)
        {
            if regs > r.max_regs_per_thread {
                return Err(LaunchLimitViolation::RegsPerThreadExceeded {
                    requested: regs,
                    max: r.max_regs_per_thread,
                });
            }
        }
        for (axis, (&req_dim, &max_dim)) in request
            .grid_dim
            .iter()
            .zip(self.max_grid_dim.iter())
            .enumerate()
        {
            if req_dim == 0 {
                return Err(LaunchLimitViolation::GridDimZero { axis: axis as u8 });
            }
            if req_dim > max_dim {
                return Err(LaunchLimitViolation::GridDimExceeded {
                    axis: axis as u8,
                    requested: req_dim,
                    max: max_dim,
                });
            }
        }
        if let Some(align) = request.buffer_alignment_bytes {
            let device_min = self.min_buffer_alignment_bytes.max(1);
            if align < device_min || align % device_min != 0 {
                return Err(LaunchLimitViolation::BufferAlignmentInsufficient {
                    provided: align,
                    device_min,
                });
            }
        }
        if request.requires_in_dispatch_host_poll && !self.supports_in_dispatch_host_poll {
            return Err(LaunchLimitViolation::InDispatchHostPollUnsupported);
        }
        // VUID 02756: when a pinned subgroup size is requested and the device
        // imposes `max_subgroups_per_cta`, total workgroup invocations must not
        // exceed `pinned_subgroup_size * max_subgroups_per_cta`.
        if let (Some(w), Some(max_sg)) = (request.pinned_subgroup_size, self.max_subgroups_per_cta)
        {
            let max_threads_for_pinned = u64::from(w).saturating_mul(u64::from(max_sg));
            if u64::from(total_threads) > max_threads_for_pinned {
                return Err(LaunchLimitViolation::SubgroupsPerCtaExceeded {
                    requested_threads: total_threads,
                    subgroup_size: w,
                    max_subgroups: max_sg,
                });
            }
        }
        Ok(())
    }

    /// Authoritative hard-limit AND subgroup-pinning / full-subgroup legality check.
    ///
    /// Enforces:
    /// 1. All hard execution limits ([`Self::check_launch`]).
    /// 2. Subgroup pinning (`pinned_subgroup_size = Some(w)`): requires stage pin
    ///    permission (`subgroup.can_pin_size_at_pipeline_creation()`), legal width
    ///    (`subgroup.can_pin_width(w)`), and VUID 02756 (`total_threads <= w * max_subgroups_per_cta`).
    /// 3. Full subgroups (`require_full_subgroups = true`): requires
    ///    `subgroup.supports_require_full_subgroups()` and Vulkan's local-X
    ///    divisibility rule (`local_size[0] % effective_subgroup_width == 0`).
    pub fn check_launch_with_subgroup(
        &self,
        request: &LaunchResourceRequest,
        subgroup: &SubgroupContract,
    ) -> Result<(), LaunchLimitViolation> {
        // Check subgroup pinning permission & width legality BEFORE VUID 02756 so
        // an unpinnable device reports `SubgroupSizePinningUnsupported` directly.
        if let Some(w) = request.pinned_subgroup_size {
            if !subgroup.can_pin_size_at_pipeline_creation() {
                return Err(LaunchLimitViolation::SubgroupSizePinningUnsupported { requested: w });
            }
            if !subgroup.can_pin_width(w) {
                return Err(LaunchLimitViolation::SubgroupSizeUnsupported { requested: w });
            }
        }
        self.check_launch(request)?;

        if request.require_full_subgroups {
            let required_divisor = subgroup
                .full_subgroup_divisor(request.pinned_subgroup_size)
                .ok_or(LaunchLimitViolation::FullSubgroupsUnsupported)?;
            if !request.local_size[0].is_multiple_of(required_divisor) {
                return Err(LaunchLimitViolation::LocalSizeXNotDivisibleBySubgroupSize {
                    local_x: request.local_size[0],
                    subgroup_size: required_divisor,
                });
            }
        }
        Ok(())
    }
}

/// Concrete per-launch resource demand checked against [`HardExecutionLimits`]
/// and [`SubgroupContract`].
///
/// Device-reserved SMEM overhead is owned solely by
/// [`HardExecutionLimits::reserved_smem_bytes_per_cta`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LaunchResourceRequest {
    /// Per-axis local/workgroup/threadgroup dimensions `[x, y, z]`.
    pub local_size: [u32; 3],
    /// Static shared/workgroup memory allocation in bytes per CTA.
    pub static_smem_bytes_per_cta: u32,
    /// Dynamic shared/workgroup memory allocation in bytes per CTA.
    pub dynamic_smem_bytes_per_cta: u32,
    /// Kernel parameter / push-constant footprint in bytes.
    pub param_bytes: u32,
    /// Per-thread register demand (proven physical vs pre-emission estimate).
    pub regs_per_thread: RegisterDemand,
    pub grid_dim: [u32; 3],
    /// Optional provided storage buffer alignment in bytes to verify against
    /// [`HardExecutionLimits::min_buffer_alignment_bytes`].
    pub buffer_alignment_bytes: Option<u32>,
    /// True when the launch requires in-dispatch host polling.
    pub requires_in_dispatch_host_poll: bool,
    /// Optional subgroup width pinned at pipeline creation
    /// (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`).
    pub pinned_subgroup_size: Option<u32>,
    /// True when the launch requires full subgroups (`REQUIRE_FULL_SUBGROUPS_BIT`),
    /// enforcing both `supports_require_full_subgroups` and `local_size[0] % effective_width == 0`.
    pub require_full_subgroups: bool,
}

impl Default for LaunchResourceRequest {
    fn default() -> Self {
        Self {
            local_size: [1, 1, 1],
            static_smem_bytes_per_cta: 0,
            dynamic_smem_bytes_per_cta: 0,
            param_bytes: 0,
            regs_per_thread: RegisterDemand::PreEmissionEstimate(0),
            grid_dim: [1, 1, 1],
            buffer_alignment_bytes: None,
            requires_in_dispatch_host_poll: false,
            pinned_subgroup_size: None,
            require_full_subgroups: false,
        }
    }
}

/// Hard legality violation returned by [`DeviceSpec::check_launch_limits`] /
/// [`DeviceSpec::check_launch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LaunchLimitViolation {
    LocalSizeZero { axis: u8 },
    LocalSizeAxisExceeded { axis: u8, requested: u32, max: u32 },
    ThreadsPerCtaExceeded { requested: u32, max: u32 },
    StaticSmemBytesPerCtaExceeded { requested: u32, max: u32 },
    SmemBytesPerCtaExceeded { requested: u32, max: u32 },
    ParamBytesExceeded { requested: u32, max: u32 },
    RegsPerThreadExceeded { requested: u32, max: u32 },
    GridDimZero { axis: u8 },
    GridDimExceeded { axis: u8, requested: u32, max: u32 },
    BufferAlignmentInsufficient { provided: u32, device_min: u32 },
    InDispatchHostPollUnsupported,
    /// Launch requested `pinned_subgroup_size = Some(w)` on a context without
    /// compute-stage pipeline-creation pinning permission.
    SubgroupSizePinningUnsupported { requested: u32 },
    /// Launch requested `pinned_subgroup_size = Some(w)` outside the context's
    /// legal pinnable subgroup widths.
    SubgroupSizeUnsupported { requested: u32 },
    /// VUID 02756 violation: `local_x * local_y * local_z > subgroup_size * max_subgroups`.
    SubgroupsPerCtaExceeded {
        requested_threads: u32,
        subgroup_size: u32,
        max_subgroups: u32,
    },
    /// Launch requested `require_full_subgroups = true` on a context that does
    /// not witness `supports_require_full_subgroups`.
    FullSubgroupsUnsupported,
    /// Vulkan `REQUIRE_FULL_SUBGROUPS_BIT` violation: `local_size[0]` is not
    /// divisible by `subgroup_size`.
    LocalSizeXNotDivisibleBySubgroupSize {
        local_x: u32,
        subgroup_size: u32,
    },
}

impl fmt::Display for LaunchLimitViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::LocalSizeZero { axis } => write!(f, "local_size[{axis}] is 0"),
            Self::LocalSizeAxisExceeded {
                axis,
                requested,
                max,
            } => write!(f, "local_size[{axis}] {requested} exceeds device limit {max}"),
            Self::ThreadsPerCtaExceeded { requested, max } => {
                write!(f, "threads_per_cta {requested} exceeds device limit {max}")
            }
            Self::StaticSmemBytesPerCtaExceeded { requested, max } => {
                write!(
                    f,
                    "static_smem_bytes_per_cta {requested} exceeds device static limit {max}"
                )
            }
            Self::SmemBytesPerCtaExceeded { requested, max } => {
                write!(
                    f,
                    "total smem_bytes_per_cta (static+dynamic+reserved) {requested} exceeds device limit {max}"
                )
            }
            Self::ParamBytesExceeded { requested, max } => {
                write!(f, "param_bytes {requested} exceeds device limit {max}")
            }
            Self::RegsPerThreadExceeded { requested, max } => {
                write!(
                    f,
                    "proven physical regs_per_thread {requested} exceeds device limit {max}"
                )
            }
            Self::GridDimZero { axis } => write!(f, "grid_dim[{axis}] is 0"),
            Self::GridDimExceeded {
                axis,
                requested,
                max,
            } => write!(f, "grid_dim[{axis}] {requested} exceeds device limit {max}"),
            Self::BufferAlignmentInsufficient {
                provided,
                device_min,
            } => write!(
                f,
                "buffer alignment {provided}B does not satisfy device minimum {device_min}B"
            ),
            Self::InDispatchHostPollUnsupported => {
                f.write_str("in-dispatch host polling is not supported by this device")
            }
            Self::SubgroupSizePinningUnsupported { requested } => write!(
                f,
                "pinning subgroup size {requested} at pipeline creation is not permitted on this device"
            ),
            Self::SubgroupSizeUnsupported { requested } => write!(
                f,
                "requested pinned subgroup size {requested} is outside this device's supported sizes"
            ),
            Self::SubgroupsPerCtaExceeded {
                requested_threads,
                subgroup_size,
                max_subgroups,
            } => write!(
                f,
                "total threads {requested_threads} exceeds pinned subgroup_size ({subgroup_size}) * max_subgroups_per_cta ({max_subgroups}) (VUID 02756)"
            ),
            Self::FullSubgroupsUnsupported => {
                f.write_str("require_full_subgroups is not supported by this device")
            }
            Self::LocalSizeXNotDivisibleBySubgroupSize {
                local_x,
                subgroup_size,
            } => write!(
                f,
                "require_full_subgroups requires local_size[0] ({local_x}) to be divisible by subgroup_size ({subgroup_size})"
            ),
        }
    }
}

impl std::error::Error for LaunchLimitViolation {}

/// CPU host ISA family for [`DialectVersionFloor::CpuIsa`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CpuArchKind {
    Aarch64,
    X86_64,
    Riscv64,
}

/// Pure dialect / ABI version floor for one enabled API context.
///
/// Carries **only** dialect/ABI version facts — never emitter-internal config
/// structs (`PtxTarget`, `SpirvTarget`, `SpirvCapFlags`, etc.). Leaf ISA
/// emitters construct their own target configurations from [`DeviceSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DialectVersionFloor {
    CudaPtx {
        sm_arch: u16,
        ptx_major: u16,
        ptx_minor: u16,
    },
    MetalMsl {
        gpu_family: u32,
        msl_major: u16,
        msl_minor: u16,
    },
    VulkanSpirv {
        api_major: u16,
        api_minor: u16,
        spirv_major: u16,
        spirv_minor: u16,
    },
    CpuIsa {
        arch: CpuArchKind,
        /// Number of f32 elements in a native vector within a single worker.
        simd_lanes: u32,
    },
}

/// Physical backing model of an on-chip or device memory level (soft pricing only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryBackingKind {
    /// Dedicated SRAM backing (e.g. dedicated shared memory / LDS).
    Dedicated,
    /// Backed by a general cache hierarchy without dedicated SRAM reservation.
    CacheBacked,
    /// Dynamically partitioned from a shared on-chip capacity pool.
    SharedCapacity,
    /// Hybrid dedicated + cache/pool-backed hierarchy.
    Hybrid,
    /// Driver-opaque or unresolved backing model.
    Opaque,
}

/// Shared on-chip capacity pool (e.g. unified register/SMEM/L1 dynamic caching pool).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedPoolSpec {
    pub id: u16,
    pub total_bytes: u64,
    /// Soft pricing tax factor for register-vs-SMEM union pressure.
    pub register_union_tax: f64,
}

/// Service identity is independent of capacity, order, backing, and display name.
/// Omitted levels carry no negative evidence. In particular, only an explicit
/// alias proves that these two modeled services share a single endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryLevelRole {
    Workgroup,
    L1,
    L2,
    Dram,
    UnifiedL2Dram,
    /// Other physical tiers are retained separately, never priced as L2/DRAM.
    Other(u16),
}

/// One static memory level in [`OnChipHierarchySpec`] (topology & capacity only;
/// zero empirical rate fields).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryLevelSpec {
    pub role: MemoryLevelRole,
    /// Diagnostic level name (e.g. `"smem"`, `"l1"`, `"l2"`, `"dram"`).
    pub level_name: String,
    pub backing: MemoryBackingKind,
    /// Reported capacity in bytes, if known.
    pub capacity_bytes: Option<u64>,
    /// Optional reference to [`SharedPoolSpec::id`] for shared/hybrid backing.
    pub shared_pool_id: Option<u16>,
}

/// Pure static on-chip memory and execution-domain topology.
///
/// Carries zero empirical rates (all empirical measurements live exclusively in
/// [`crate::DevicePhysics`]). Never alters launch legality or [`DeviceLegalityKey`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OnChipHierarchySpec {
    pub memory_levels: Vec<MemoryLevelSpec>,
    pub shared_pools: Vec<SharedPoolSpec>,
    /// Host NUMA node affinity from `seismic-topology`.
    pub host_numa_node: HostNode,
    /// Topology execution-domain IDs (e.g. NUMA / cluster / worker-set IDs).
    pub execution_domain_ids: Vec<u32>,
}

/// Borrowed canonical legality projection of a [`DeviceSpec`].
///
/// Includes `capabilities` (with legality-only [`ExecutionModeRequirements`]),
/// hard `limits`, and `dialect_floor`.
/// Structurally excludes `hierarchy` (including `mode_edge_timings`), soft
/// `ExecutionModeEdge::{enter_cost_ns, exit_cost_ns}`,
/// and `device_id`.
#[derive(Clone, Copy, Debug)]
pub struct DeviceLegalityKey<'a> {
    pub capabilities: &'a DeviceCapabilities,
    pub limits: &'a HardExecutionLimits,
    pub dialect_floor: &'a DialectVersionFloor,
    pub cpu_sibling_owners: &'a [u32],
}

impl PartialEq for DeviceLegalityKey<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.to_canonical_bytes() == other.to_canonical_bytes()
    }
}

impl Eq for DeviceLegalityKey<'_> {}

impl Hash for DeviceLegalityKey<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.to_canonical_bytes().hash(state);
    }
}

impl DeviceLegalityKey<'_> {
    /// Single authoritative deterministic canonical byte encoding of this legality key.
    ///
    /// Two [`DeviceLegalityKey`] values are equal iff their canonical byte
    /// representations are bit-identical.
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut enc = CanonicalEncoder::new();
        enc.write_raw(b"seismic.compiler.device_legality\0");
        encode_dialect_floor(&mut enc, *self.dialect_floor);
        encode_hard_limits(&mut enc, self.limits);
        encode_capabilities(&mut enc, self.capabilities);
        for core in self.cpu_sibling_owners {
            enc.write_raw(&core.to_le_bytes());
        }
        enc.into_bytes()
    }
}

struct CanonicalEncoder {
    buf: Vec<u8>,
}

impl CanonicalEncoder {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    fn write_raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_opt_u16(&mut self, v: Option<u16>) {
        match v {
            None => self.write_u8(0),
            Some(x) => {
                self.write_u8(1);
                self.write_u16(x);
            }
        }
    }

    fn write_opt_u32(&mut self, v: Option<u32>) {
        match v {
            None => self.write_u8(0),
            Some(x) => {
                self.write_u8(1);
                self.write_u32(x);
            }
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

fn encode_dialect_floor(enc: &mut CanonicalEncoder, floor: DialectVersionFloor) {
    match floor {
        DialectVersionFloor::CudaPtx {
            sm_arch,
            ptx_major,
            ptx_minor,
        } => {
            enc.write_u8(1);
            enc.write_u16(sm_arch);
            enc.write_u16(ptx_major);
            enc.write_u16(ptx_minor);
        }
        DialectVersionFloor::MetalMsl {
            gpu_family,
            msl_major,
            msl_minor,
        } => {
            enc.write_u8(2);
            enc.write_u32(gpu_family);
            enc.write_u16(msl_major);
            enc.write_u16(msl_minor);
        }
        DialectVersionFloor::VulkanSpirv {
            api_major,
            api_minor,
            spirv_major,
            spirv_minor,
        } => {
            enc.write_u8(3);
            enc.write_u16(api_major);
            enc.write_u16(api_minor);
            enc.write_u16(spirv_major);
            enc.write_u16(spirv_minor);
        }
        DialectVersionFloor::CpuIsa { arch, simd_lanes } => {
            enc.write_u8(4);
            enc.write_u32(simd_lanes);
            let tag = match arch {
                CpuArchKind::Aarch64 => 1,
                CpuArchKind::X86_64 => 2,
                CpuArchKind::Riscv64 => 3,
            };
            enc.write_u8(tag);
        }
    }
}

fn encode_hard_limits(enc: &mut CanonicalEncoder, limits: &HardExecutionLimits) {
    enc.write_u32(limits.max_threads_per_cta);
    for dim in limits.max_local_size {
        enc.write_u32(dim);
    }
    match limits.residency {
        ResidencyLimits::Reported(r) => {
            enc.write_u32(1);
            enc.write_u32(r.max_ctas_per_sm);
            enc.write_u32(r.max_warps_per_sm);
            enc.write_u32(r.max_regs_per_thread);
            enc.write_u32(r.reg_alloc_granularity);
            enc.write_u32(r.max_regs_per_sm);
        }
        ResidencyLimits::Cpu => enc.write_u32(2),
        ResidencyLimits::CompilerManaged => enc.write_u32(0),
    }
    enc.write_u32(limits.max_smem_bytes_per_cta);
    enc.write_u32(limits.max_static_smem_bytes_per_cta);
    enc.write_u32(limits.reserved_smem_bytes_per_cta);
    enc.write_u32(limits.max_param_bytes);
    for dim in limits.max_grid_dim {
        enc.write_u32(dim);
    }
    enc.write_u32(limits.min_buffer_alignment_bytes);
    enc.write_bool(limits.supports_in_dispatch_host_poll);
    enc.write_opt_u32(limits.max_subgroups_per_cta);
}

fn encode_loader_constraint(enc: &mut CanonicalEncoder, loader: &MatrixOperandLoaderConstraint) {
    enc.write_u32(loader.min_align_bytes);
    enc.write_u32(loader.pitch_multiple_bytes);
    enc.write_u64(loader.allowed_mappings.len() as u64);
    for &mapping in &loader.allowed_mappings {
        match mapping {
            MatrixAddressMapping::LinearOnly {
                transpose_supported,
            } => {
                enc.write_u8(1);
                enc.write_bool(transpose_supported);
            }
            MatrixAddressMapping::RowMajor {
                transpose_supported,
            } => {
                enc.write_u8(2);
                enc.write_bool(transpose_supported);
            }
            MatrixAddressMapping::ColumnMajor {
                transpose_supported,
            } => {
                enc.write_u8(3);
                enc.write_bool(transpose_supported);
            }
            MatrixAddressMapping::SwizzledTile => {
                enc.write_u8(4);
            }
        }
    }
}

fn encode_matrix_elem(enc: &mut CanonicalEncoder, elem: MatrixElem) {
    let tag = match elem {
        MatrixElem::F16 => 1,
        MatrixElem::BF16 => 2,
        MatrixElem::TF32 => 3,
        MatrixElem::F32 => 4,
        MatrixElem::F8E4M3 => 5,
        MatrixElem::F8E5M2 => 6,
        MatrixElem::S8 => 7,
        MatrixElem::U8 => 8,
        MatrixElem::S32 => 9,
        MatrixElem::U32 => 10,
        MatrixElem::NvFp4 => 11,
        MatrixElem::MxFp4 => 12,
        MatrixElem::MxFp8 => 13,
    };
    enc.write_u8(tag);
}

fn encode_capabilities(enc: &mut CanonicalEncoder, caps: &DeviceCapabilities) {
    match &caps.subgroup {
        SubgroupContract::NoSubgroup => enc.write_u8(0),
        SubgroupContract::GuaranteedFixed(w) => {
            enc.write_u8(1);
            enc.write_u32(*w);
        }
        SubgroupContract::RequestableSet {
            sizes,
            require_full_subgroups,
        } => {
            enc.write_u8(2);
            enc.write_u64(sizes.len() as u64);
            for &s in sizes {
                enc.write_u32(s);
            }
            enc.write_bool(*require_full_subgroups);
        }
        SubgroupContract::VariableDomain { min, max } => {
            enc.write_u8(3);
            enc.write_u32(*min);
            enc.write_u32(*max);
        }
        SubgroupContract::Explicit {
            fixed_width,
            min_width,
            max_width,
            requestable_sizes,
            can_pin_size_at_pipeline_creation,
            allows_varying_subgroup_size,
            supports_require_full_subgroups,
            uniform_control_flow,
            maximal_reconvergence,
        } => {
            enc.write_u8(4);
            enc.write_opt_u32(*fixed_width);
            enc.write_u32(*min_width);
            enc.write_u32(*max_width);
            enc.write_u64(requestable_sizes.len() as u64);
            for &s in requestable_sizes {
                enc.write_u32(s);
            }
            enc.write_bool(*can_pin_size_at_pipeline_creation);
            enc.write_bool(*allows_varying_subgroup_size);
            enc.write_bool(*supports_require_full_subgroups);
            enc.write_bool(*uniform_control_flow);
            enc.write_bool(*maximal_reconvergence);
        }
    }

    enc.write_bool(caps.subgroup_ops.basic);
    enc.write_bool(caps.subgroup_ops.vote);
    enc.write_bool(caps.subgroup_ops.ballot);
    enc.write_bool(caps.subgroup_ops.shuffle);
    enc.write_bool(caps.subgroup_ops.arithmetic);
    enc.write_bool(caps.subgroup_ops.quad);

    enc.write_u64(caps.matrix_atoms.len() as u64);
    for atom in &caps.matrix_atoms {
        enc.write_u32(atom.m);
        enc.write_u32(atom.n);
        enc.write_u32(atom.k);
        encode_matrix_elem(enc, atom.a);
        encode_matrix_elem(enc, atom.b);
        encode_matrix_elem(enc, atom.acc);
        match atom.scope {
            MatrixAtomScope::Thread => enc.write_u8(1),
            MatrixAtomScope::Subgroup => enc.write_u8(2),
            MatrixAtomScope::Warpgroup { warps } => {
                enc.write_u8(3);
                enc.write_u8(warps);
            }
            MatrixAtomScope::Threadgroup { simdgroups } => {
                enc.write_u8(5);
                enc.write_u8(simdgroups.get());
            }
            MatrixAtomScope::CtaGroup { ctas } => {
                enc.write_u8(4);
                enc.write_u8(ctas);
            }
        }
        enc.write_opt_u32(atom.required_subgroup_size);
        match atom.scale_support {
            MatrixScaleSupport::None => enc.write_u8(0),
            MatrixScaleSupport::BlockScaled {
                group_elems,
                scale_vec_factor,
                scale_format,
            } => {
                enc.write_u8(1);
                enc.write_u32(group_elems);
                enc.write_u8(scale_vec_factor);
                let fmt_tag = match scale_format {
                    MatrixScaleFormat::Ue4m3 => 1,
                    MatrixScaleFormat::Ue8m0 => 2,
                };
                enc.write_u8(fmt_tag);
            }
        }
        let layout_tag = match atom.layout {
            MatrixLayoutTransparency::ExplicitLaneMap => 1,
            MatrixLayoutTransparency::OpaqueCooperative => 2,
        };
        enc.write_u8(layout_tag);
        enc.write_bool(atom.saturating_accumulation);
        enc.write_opt_u16(atom.mode_edge_index);
        encode_loader_constraint(enc, &atom.effective_loader_a());
        encode_loader_constraint(enc, &atom.effective_loader_b());
    }

    enc.write_u64(caps.packed_dots.len() as u64);
    for dot in &caps.packed_dots {
        enc.write_u8(dot.lanes_per_acc);
        enc.write_u8(dot.input_bits);
        enc.write_u8(dot.intermediate_bits);
        enc.write_u8(dot.acc_bits);
        enc.write_bool(dot.saturates_intermediate);
        enc.write_bool(dot.saturates_acc);
        enc.write_bool(dot.packed_4x8_input);
        enc.write_bool(dot.hardware_accelerated);
        enc.write_u64(dot.sign_modes.len() as u64);
        for &mode in &dot.sign_modes {
            let mode_tag = match mode {
                PackedDotSignMode::SignedSigned => 1,
                PackedDotSignMode::UnsignedUnsigned => 2,
                PackedDotSignMode::MixedSignedness => 3,
            };
            enc.write_u8(mode_tag);
        }
    }

    let s = &caps.storage;
    enc.write_bool(s.storage_buffer_16bit);
    enc.write_bool(s.storage_buffer_8bit);
    enc.write_bool(s.push_constant_16bit);
    enc.write_bool(s.workgroup_16bit);
    enc.write_bool(s.workgroup_explicit_layout_16bit);
    enc.write_bool(s.workgroup_8bit);
    enc.write_bool(s.buffer_device_address);
    enc.write_bool(s.descriptor_only_fallback);
    enc.write_u64(s.max_storage_buffer_range);
    enc.write_u32(s.min_storage_buffer_offset_alignment);
    enc.write_u8(s.native_shared_load_width_bytes);
    enc.write_bool(s.device_coherent_memory);
    enc.write_bool(s.shader_int8);
    enc.write_bool(s.shader_int16);
    enc.write_bool(s.shader_float16);
    enc.write_bool(s.shader_int64);
    enc.write_bool(s.buffer_int64_atomics);
    enc.write_bool(s.workgroup_int64_atomics);
    enc.write_bool(s.shader_fma_float16);
    enc.write_bool(s.shader_fma_float32);
    enc.write_bool(s.shader_fma_float64);

    encode_float_controls(enc, &caps.float_controls);

    enc.write_u64(caps.execution_mode_edges.len() as u64);
    for edge in &caps.execution_mode_edges {
        // Encode ONLY legality-relevant mode requirements (never soft
        // `enter_cost_ns` / `exit_cost_ns` transition timings).
        let req = ExecutionModeRequirements::from_edge(edge);
        let kind_tag = match req.kind {
            ExecutionModeKind::TileConfig => 1,
            ExecutionModeKind::StreamingMatrix => 2,
        };
        enc.write_u8(kind_tag);
        enc.write_bool(req.clobbers_vector_regs);
        enc.write_bool(req.clobbers_callee_saved_fp);
        enc.write_bool(req.requires_os_perm);
        enc.write_bool(req.cluster_shared_unit);
    }
}

fn encode_float_width_controls(enc: &mut CanonicalEncoder, w: &FloatWidthControlCapabilities) {
    enc.write_bool(w.denorm_preserve);
    enc.write_bool(w.denorm_flush_to_zero);
    enc.write_bool(w.signed_zero_inf_nan_preserve);
    enc.write_bool(w.rounding_mode_rte);
    enc.write_bool(w.rounding_mode_rtz);
}

fn encode_float_controls_independence(
    enc: &mut CanonicalEncoder,
    ind: FloatControlsIndependence,
) {
    let tag = match ind {
        FloatControlsIndependence::None => 0,
        FloatControlsIndependence::Bits32Only => 1,
        FloatControlsIndependence::All => 2,
    };
    enc.write_u8(tag);
}

fn encode_float_controls(enc: &mut CanonicalEncoder, fc: &FloatControlCapabilities) {
    encode_float_width_controls(enc, &fc.f16);
    encode_float_width_controls(enc, &fc.f32);
    encode_float_width_controls(enc, &fc.f64);
    encode_float_controls_independence(enc, fc.denorm_behavior_independence);
    encode_float_controls_independence(enc, fc.rounding_mode_independence);
}
