//! Captured execution descriptions. The caller supplies model metadata and
//! reference inputs. Only the runtime projects a verified invocation to its ABI.
use super::dispatch::{VerifiedOfflineBufferSlot, VerifiedOfflineLaunch};
use super::step_graph::{ComposedStepGraph, StepNodeAction, StepNodeId};
use crate::compile_bridge::{backend_name_from_device_spec, ProgramPayload};
use seismic_lang::registry::BackendName;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

pub use seismic_lang::device::SubgroupStageMode;
pub use seismic_schedule::ReductionOrder;

mod reduction_order_serde {
    use seismic_schedule::ReductionOrder;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(order: &ReductionOrder, s: S) -> Result<S::Ok, S::Error> {
        let tag = match order {
            ReductionOrder::ExactSerial => "exact_serial",
            ReductionOrder::AssociativeTree => "associative_tree",
        };
        s.serialize_str(tag)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<ReductionOrder, D::Error> {
        let tag = String::deserialize(d)?;
        match tag.as_str() {
            "exact_serial" => Ok(ReductionOrder::ExactSerial),
            "associative_tree" => Ok(ReductionOrder::AssociativeTree),
            other => Err(serde::de::Error::unknown_variant(
                other,
                &["exact_serial", "associative_tree"],
            )),
        }
    }
}

/// Subnormal (denormal) handling mode for floating-point operands (DAZ) or
/// rounded arithmetic outputs (FTZ).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubnormalMode {
    /// Preserve subnormals with gradual underflow (IEEE 754 default).
    #[default]
    Preserve,
    /// Flush subnormals to zero while preserving the sign bit.
    FlushToZeroPreserveSign,
    /// Flush subnormals to positive zero (`+0.0`).
    FlushToPositiveZero,
}

impl SubnormalMode {
    const fn tag(self) -> u8 {
        match self {
            Self::Preserve => 0,
            Self::FlushToZeroPreserveSign => 1,
            Self::FlushToPositiveZero => 2,
        }
    }
}

/// IEEE 754 rounding mode bound to a launch's arithmetic environment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoundingMode {
    /// Round to nearest, ties to even (IEEE 754 default).
    #[default]
    NearestTiesToEven,
    /// Round toward zero (truncation).
    TowardZero,
    /// Round toward +infinity.
    TowardPositiveInfinity,
    /// Round toward -infinity.
    TowardNegativeInfinity,
}

impl RoundingMode {
    const fn tag(self) -> u8 {
        match self {
            Self::NearestTiesToEven => 0,
            Self::TowardZero => 1,
            Self::TowardPositiveInfinity => 2,
            Self::TowardNegativeInfinity => 3,
        }
    }
}

/// Signed-zero preservation contract for a launch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignedZeroMode {
    /// Preserve IEEE 754 signed zero bit patterns (`+0.0` vs `-0.0`).
    #[default]
    Preserve,
    /// Signed zero is not guaranteed to be preserved.
    Ignore,
}

impl SignedZeroMode {
    const fn tag(self) -> u8 {
        match self {
            Self::Preserve => 0,
            Self::Ignore => 1,
        }
    }
}

/// NaN propagation and payload contract for a launch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NanMode {
    /// Canonicalize arithmetic NaN results to the format's positive quiet NaN
    /// (e.g. `0x7fc0_0000` for binary32).
    #[default]
    CanonicalQuiet,
    /// Preserve raw NaN sign and payload bits across storage transport.
    PreservePayload,
    /// No NaN guarantee (e.g. fast-math / finite-math-only).
    UnsafeUnchecked,
}

impl NanMode {
    const fn tag(self) -> u8 {
        match self {
            Self::CanonicalQuiet => 0,
            Self::PreservePayload => 1,
            Self::UnsafeUnchecked => 2,
        }
    }
}

/// Complete arithmetic environment provenance bound to a replay launch and its
/// compiled artifact digest (Claim N2).
///
/// Two booleans (`disable_fmad`, `require_safe_math`) cannot stand in for the
/// full arithmetic contract: reduction order, input DAZ, output FTZ, rounding
/// mode, signed-zero preservation, and NaN payload/canonicalization all alter
/// observable bit patterns and must invalidate cached/replayed launches on any
/// mismatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ArithmeticProvenance {
    #[serde(with = "reduction_order_serde")]
    pub reduction_order: ReductionOrder,
    pub denormals_are_zero: SubnormalMode,
    pub flush_to_zero: SubnormalMode,
    pub rounding_mode: RoundingMode,
    pub signed_zero: SignedZeroMode,
    pub nan_mode: NanMode,
}

impl Default for ArithmeticProvenance {
    fn default() -> Self {
        Self::exact_ieee754()
    }
}

impl ArithmeticProvenance {
    /// Conservative IEEE 754 gradual-underflow, nearest-ties-to-even,
    /// exact-serial-reduction baseline.
    pub const fn exact_ieee754() -> Self {
        Self {
            reduction_order: ReductionOrder::ExactSerial,
            denormals_are_zero: SubnormalMode::Preserve,
            flush_to_zero: SubnormalMode::Preserve,
            rounding_mode: RoundingMode::NearestTiesToEven,
            signed_zero: SignedZeroMode::Preserve,
            nan_mode: NanMode::CanonicalQuiet,
        }
    }

    /// Fixed-width injective encoding of every provenance field for digesting.
    pub const fn digest_bytes(self) -> [u8; 6] {
        let reduction_tag = match self.reduction_order {
            ReductionOrder::ExactSerial => 0,
            ReductionOrder::AssociativeTree => 1,
        };
        [
            reduction_tag,
            self.denormals_are_zero.tag(),
            self.flush_to_zero.tag(),
            self.rounding_mode.tag(),
            self.signed_zero.tag(),
            self.nan_mode.tag(),
        ]
    }
}

// V1 previously recorded only an optional pin. Preserve it when reading
// old captures, conservatively requiring full participation for a pin.
fn read_subgroup_mode<'de, D: serde::Deserializer<'de>>(d: D) -> Result<SubgroupStageMode, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Capture {
        Mode(SubgroupStageMode),
        Legacy(Option<u32>),
    }
    Ok(match Capture::deserialize(d)? {
        Capture::Mode(mode) => mode,
        Capture::Legacy(None) => SubgroupStageMode::DeviceDefault,
        Capture::Legacy(Some(size)) => SubgroupStageMode::Pinned { size, require_full_subgroups: true },
    })
}

/// Current supported `ReplayBundleV1` schema version.
pub const REPLAY_BUNDLE_SCHEMA_VERSION_V1: u32 = 1;

/// Byte shift applied to every bound buffer offset during changed-binding warm rebind.
/// 256 bytes satisfies buffer offset alignment across Metal, CUDA, Vulkan, and CPU SIMD.
pub const REBIND_OFFSET_SHIFT_BYTES: u64 = 256;

/// Target execution backend for a replay bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplayBackend {
    Metal,
    Vulkan,
    Cuda,
    Cpu,
}

impl fmt::Display for ReplayBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metal => f.write_str("metal"),
            Self::Vulkan => f.write_str("vulkan"),
            Self::Cuda => f.write_str("cuda"),
            Self::Cpu => f.write_str("cpu"),
        }
    }
}

impl FromStr for ReplayBackend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "metal" => Ok(Self::Metal),
            "vulkan" => Ok(Self::Vulkan),
            "cuda" => Ok(Self::Cuda),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!(
                "unsupported replay backend '{other}' (expected metal|vulkan|cuda|cpu)"
            )),
        }
    }
}

/// Semantic role of a buffer bound to a replay launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BufferRole {
    Input,
    Output,
    Scratch,
    Weight,
}

/// Optional symbolic weight tensor metadata for a weight buffer initialized
/// deterministically from `init_seed` rather than loaded from an on-disk file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayWeightMetaV1 {
    pub tensor_name: String,
    pub role: String,
    #[serde(default)]
    pub shape: Vec<u64>,
    pub dtype: String,
}

/// One buffer binding in a [`ReplayLaunchV1`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayBufferV1 {
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub size_bytes: u64,
    #[serde(default)]
    pub offset_bytes: u64,
    #[serde(default)]
    pub alias_group: Option<String>,
    pub role: BufferRole,
    pub dtype: String,
    #[serde(default)]
    pub shape: Vec<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub strides: Vec<usize>,
    #[serde(default)]
    pub init_seed: Option<u64>,
    #[serde(default)]
    pub weight_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_meta: Option<ReplayWeightMetaV1>,
}

/// Recorded warm-rebind offset delta between cold and warm bindings for a buffer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayWarmRebindOffsetV1 {
    pub launch_index: usize,
    pub buffer_index: usize,
    pub name: String,
    pub cold_offset_bytes: u64,
    pub warm_offset_bytes: u64,
}

/// Optional CPU reference parity configuration attached to a replay bundle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayCpuReferenceV1 {
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// SHA-256 of the concatenated cold output bytes in topological execution
    /// order, then increasing ABI ordinal within each launch.
    pub output_digest_sha256: Option<String>,
    pub rtol: f64,
    pub atol: f64,
}

/// Optional reference expectation for verifying an output buffer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayOutputExpectationV1 {
    pub buffer_index: usize,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub reference_file: Option<String>,
    #[serde(default)]
    pub atol: Option<f32>,
    #[serde(default)]
    pub rtol: Option<f32>,
}

/// One kernel launch inside a [`ReplayBundleV1`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayLaunchV1 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_node_id: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_node_name: Option<String>,
    pub entry_name: String,
    pub shader_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shader_sha256: Option<String>,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    #[serde(default)]
    pub smem_bytes: u32,
    #[serde(default, alias = "required_subgroup_size", deserialize_with = "read_subgroup_mode")]
    pub subgroup_mode: SubgroupStageMode,
    #[serde(default)]
    pub disable_fmad: bool,
    #[serde(default)]
    pub require_safe_math: bool,
    pub arithmetic_provenance: ArithmeticProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_status_ordinal: Option<(usize, seismic_loop_ir::CheckLayout)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(rename = "indirect_grid_ordinal")]
    pub indirect_command: Option<IndirectCommand>,
    pub buffers: Vec<ReplayBufferV1>,
    #[serde(default)]
    pub scalar_words: Vec<u64>,
    #[serde(default)]
    pub dependencies: Vec<usize>,
    #[serde(default)]
    pub expected_outputs: Vec<ReplayOutputExpectationV1>,
}

/// Versioned hardware replay bundle manifest (`<bundle_dir>/bundle.json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReplayBundleV1 {
    pub schema_version: u32,
    pub backend: ReplayBackend,
    pub case_id: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consumer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_device_spec: Option<seismic_operand::DeviceSpec>,
    pub launches: Vec<ReplayLaunchV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_reference: Option<ReplayCpuReferenceV1>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warm_rebind_offsets: Vec<ReplayWarmRebindOffsetV1>,
}

impl ReplayBundleV1 {
    /// Validate schema version, buffer indices, and dependency DAG acyclicity.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != REPLAY_BUNDLE_SCHEMA_VERSION_V1 {
            return Err(format!(
                "unsupported bundle schema_version {} (expected {})",
                self.schema_version, REPLAY_BUNDLE_SCHEMA_VERSION_V1
            ));
        }
        let n = self.launches.len();
        for (idx, launch) in self.launches.iter().enumerate() {
            if launch.entry_name.trim().is_empty() {
                return Err(format!("launch[{idx}] has empty entry_name"));
            }
            if launch.shader_file.trim().is_empty() {
                return Err(format!(
                    "launch[{idx}] ('{}') has empty shader_file",
                    launch.entry_name
                ));
            }
            let mut seen_indices = HashSet::new();
            for buf in &launch.buffers {
                if buf.index >= launch.buffers.len() || !seen_indices.insert(buf.index) {
                    return Err(format!(
                        "launch[{idx}] ('{}') has invalid or duplicate buffer index {}",
                        launch.entry_name, buf.index
                    ));
                }
            }
            let mut expected = HashSet::new();
            for exp in &launch.expected_outputs {
                if !expected.insert(exp.buffer_index)
                    || !launch
                        .buffers
                        .iter()
                        .any(|b| b.index == exp.buffer_index && b.role == BufferRole::Output)
                    || (exp.reference_file.is_none() && exp.sha256.is_none())
                {
                    return Err(format!(
                        "launch[{idx}] invalid expectation for buffer[{}]",
                        exp.buffer_index
                    ));
                }
            }
            for &dep in &launch.dependencies {
                if dep >= n {
                    return Err(format!(
                        "launch[{idx}] ('{}') depends on out-of-range launch index {dep} (launches.len() == {n})",
                        launch.entry_name
                    ));
                }
                if dep == idx {
                    return Err(format!(
                        "launch[{idx}] ('{}') cannot depend on itself",
                        launch.entry_name
                    ));
                }
            }
        }
        let mut rebound = HashSet::new();
        for (idx, entry) in self.warm_rebind_offsets.iter().enumerate() {
            let Some(launch) = self.launches.get(entry.launch_index) else {
                return Err(format!(
                    "warm_rebind_offsets[{idx}] references out-of-range launch_index {} (launches.len() == {n})",
                    entry.launch_index
                ));
            };
            if !rebound.insert((entry.launch_index, entry.buffer_index))
                || !launch.buffers.iter().any(|b| {
                    b.index == entry.buffer_index && b.offset_bytes == entry.cold_offset_bytes
                })
            {
                return Err(format!(
                    "warm_rebind_offsets[{idx}] conflicting or missing buffer_index {} on launch[{}] ('{}')",
                    entry.buffer_index, entry.launch_index, launch.entry_name
                ));
            }
        }
        let _ = self.topological_order()?;
        Ok(())
    }

    /// Compute a deterministic topological execution order (lowest index first).
    pub fn topological_order(&self) -> Result<Vec<usize>, String> {
        let n = self.launches.len();
        let mut in_degree = vec![0usize; n];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx, launch) in self.launches.iter().enumerate() {
            let mut unique_deps = BTreeSet::new();
            for &dep in &launch.dependencies {
                if dep >= n {
                    return Err(format!("launch[{idx}] invalid predecessor {dep}"));
                }
                if unique_deps.insert(dep) {
                    dependents[dep].push(idx);
                    in_degree[idx] += 1;
                }
            }
        }
        let mut ready: BTreeSet<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(u) = ready.pop_first() {
            order.push(u);
            for &v in &dependents[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    ready.insert(v);
                }
            }
        }
        if order.len() != n {
            return Err("launch dependency graph contains a cycle".to_string());
        }
        Ok(order)
    }
}

pub enum EmittedShaderPayload {
    Text(String),
    Bytes(Vec<u8>),
}

impl EmittedShaderPayload {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Text(s) => s.as_bytes(),
            Self::Bytes(b) => b.as_slice(),
        }
    }

    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::Bytes(_) => None,
        }
    }
}

fn shader_extension(backend: BackendName, authored: bool) -> &'static str {
    match backend {
        BackendName::Cuda if authored => "cu",
        BackendName::Cuda => "ptx",
        BackendName::Metal => "metal",
        BackendName::Vulkan => "spv",
        BackendName::Cpu => "c",
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn deterministic_seed(case_id: &str, launch_idx: usize, ordinal: usize, name: &str) -> u64 {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(case_id.as_bytes());
    h.update([0]);
    h.update((launch_idx as u64).to_le_bytes());
    h.update((ordinal as u64).to_le_bytes());
    h.update(name.as_bytes());
    let d = h.finalize();
    u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
}

fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn replay_backend_for(backend: BackendName) -> ReplayBackend {
    match backend {
        BackendName::Metal => ReplayBackend::Metal,
        BackendName::Vulkan => ReplayBackend::Vulkan,
        BackendName::Cuda => ReplayBackend::Cuda,
        BackendName::Cpu => ReplayBackend::Cpu,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_composed_replay_bundle<'a>(
    model: &str,
    consumer: &str,
    origin: &str,
    case_id: &str,
    target: &seismic_operand::DeviceSpec,
    graph: &ComposedStepGraph,
    actions: &HashMap<StepNodeId, StepNodeAction<'a>>,
    verified_launches: &HashMap<StepNodeId, VerifiedOfflineLaunch>,
    warm_verified_launches: &HashMap<StepNodeId, VerifiedOfflineLaunch>,
    selected_nodes: Option<&BTreeSet<StepNodeId>>,
    weight_refs: &HashMap<u64, ReplayWeightMetaV1>,
) -> Result<(ReplayBundleV1, Vec<(String, EmittedShaderPayload)>), String> {
    let backend = backend_name_from_device_spec(target);
    let mut launches = Vec::new();
    let mut shaders = Vec::new();
    let mut warm_rebind_offsets = Vec::new();
    let mut alias_map: HashMap<u64, usize> = HashMap::new();
    let mut node_last_launch: HashMap<StepNodeId, Vec<usize>> = HashMap::new();

    for &node_id in graph.topo_order() {
        if let Some(filter) = selected_nodes {
            if !filter.contains(&node_id) {
                continue;
            }
        }
        let step_node = graph
            .node(node_id)
            .expect("topological order references graph members");
        let step_node_name = step_node.name.clone();
        let mut node_deps = step_node
            .predecessors
            .iter()
            .flat_map(|id| node_last_launch.get(id).into_iter().flatten().copied())
            .collect::<Vec<_>>();
        node_deps.sort_unstable();
        node_deps.dedup();
        node_last_launch.insert(node_id, node_deps.clone());
        if matches!(actions.get(&node_id), Some(StepNodeAction::ControlOp)) {
            continue;
        }
        let Some((formed, _, None)) = actions.get(&node_id).and_then(StepNodeAction::kernel) else {
            return Err(format!(
                "node {node_id:?} cannot be represented as an isolated kernel launch"
            ));
        };
        let verified = verified_launches
            .get(&node_id)
            .ok_or_else(|| format!("missing verified launch for {node_id:?}"))?;
        if verified.identity != formed.launch_keys() {
            return Err(format!("verified origin changed for {node_id:?}"));
        }
        let prepared = formed.prepared();
        if prepared.dispatch_layout().has_ring_actions() {
            return Err(format!("node {node_id:?} needs a live ring producer for replay"));
        }
        let ext = shader_extension(backend, prepared.artifact().is_authored());
        let lowered_kernels = prepared.lowered_kernels();
        let warm_verified = warm_verified_launches
            .get(&node_id)
            .ok_or_else(|| format!("missing warm launch for {node_id:?}"))?;
        if warm_verified.identity != verified.identity
            || warm_verified.launches != verified.launches
            || warm_verified.words != verified.words
            || warm_verified.buffer_slots.len() != verified.buffer_slots.len()
        {
            return Err(format!("warm invocation changed for {node_id:?}"));
        }

        let buffers = build_replay_buffers_from_verified(
            case_id,
            node_id,
            launches.len(),
            &verified.buffer_slots,
            &mut alias_map,
            weight_refs,
        );

        let mut prev_sub_launch: Option<usize> = None;
        for sub_launch in &verified.launches {
            // Match production `dispatch.rs`: skip zero-grid launches and never
            // synthesize an empty shader when no lowered kernel exists.
            if sub_launch.grid[0] == 0 || sub_launch.grid[1] == 0 || sub_launch.grid[2] == 0 {
                continue;
            }
            // V1 archives inspection geometry. A live watchdog slice would
            // otherwise replay its own grid from the wrong workgroup origin.
            if sub_launch.dispatch_base != [0; 3] {
                return Err(format!("V1 cannot encode a nonzero dispatch base for {node_id:?}"));
            }
            let lk = &lowered_kernels[sub_launch.launch_index];
            let launch_index = launches.len();
            let shader_file = format!("kernel_{launch_index}.{ext}");
            let (entry_name, payload) = if let Some(c) = &lk.cpu_c_source {
                (
                    c.c_entry_name.clone(),
                    EmittedShaderPayload::Text(c.c_source.clone()),
                )
            } else {
                (
                    lk.source.entries[0].symbol.clone(),
                    match &lk.payload {
                        ProgramPayload::Text(s) => EmittedShaderPayload::Text(s.clone()),
                        ProgramPayload::SpirvWords(w) => {
                            EmittedShaderPayload::Bytes(spirv_words_to_bytes(w))
                        }
                    },
                )
            };
            let shader_sha256 = sha256_hex(payload.as_bytes());
            let [x, y, z] = sub_launch.grid.map(u32::try_from);
            let grid = (|| Ok::<_, std::num::TryFromIntError>([x?, y?, z?]))()
                .map_err(|_| format!("grid too wide in {node_id:?}"))?;
            let dependencies = if let Some(prev) = prev_sub_launch {
                vec![prev]
            } else {
                node_deps.clone()
            };

            // Record warm-rebind second-binding offsets directly from `prepare_launch_unbound`
            // where the warm ABI slot's true `byte_offset` differs from the cold slot.
            {
                for (cold_slot, warm_slot) in verified
                    .buffer_slots
                    .iter()
                    .zip(warm_verified.buffer_slots.iter())
                {
                    if cold_slot.ordinal != warm_slot.ordinal
                        || cold_slot.byte_len != warm_slot.byte_len
                        || cold_slot.dtype != warm_slot.dtype
                        || cold_slot.name != warm_slot.name
                        || cold_slot.shape != warm_slot.shape
                        || cold_slot.strides != warm_slot.strides
                        || cold_slot.mutable != warm_slot.mutable
                        || cold_slot.is_scratch != warm_slot.is_scratch
                    {
                        return Err(format!("warm slot changed for {node_id:?}"));
                    }
                    if warm_slot.byte_offset != cold_slot.byte_offset {
                        warm_rebind_offsets.push(ReplayWarmRebindOffsetV1 {
                            launch_index,
                            buffer_index: cold_slot.ordinal,
                            name: cold_slot.name.clone(),
                            cold_offset_bytes: cold_slot.byte_offset,
                            warm_offset_bytes: warm_slot.byte_offset,
                        });
                    }
                }
            }

            let reduction_order = prepared
                .artifact()
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    seismic_schedule::StepNode::Kernel(k) => Some(k.reduction_order()),
                    _ => None,
                })
                .nth(sub_launch.launch_index)
                .unwrap_or_else(|| {
                    if lk.disable_fmad || lk.require_safe_math {
                        ReductionOrder::ExactSerial
                    } else {
                        ReductionOrder::AssociativeTree
                    }
                });
            launches.push(ReplayLaunchV1 {
                step_node_id: Some(node_id.0 as usize),
                step_node_name: Some(step_node_name.clone()),
                entry_name,
                check_status_ordinal: sub_launch.check_status_ordinal.map(|ord| (ord, verified.checks.clone())),
                indirect_command: sub_launch.indirect_command,
                shader_file: shader_file.clone(),
                shader_sha256: Some(shader_sha256),
                grid,
                block: sub_launch.block,
                smem_bytes: sub_launch.dynamic_smem_bytes,
                subgroup_mode: lk.subgroup_mode,
                disable_fmad: lk.disable_fmad,
                require_safe_math: lk.require_safe_math,
                arithmetic_provenance: ArithmeticProvenance {
                    reduction_order,
                    ..ArithmeticProvenance::exact_ieee754()
                },
                buffers: buffers.clone(),
                scalar_words: verified.words.clone(),
                dependencies,
                expected_outputs: Vec::new(),
            });
            shaders.push((shader_file, payload));
            prev_sub_launch = Some(launch_index);
            node_last_launch.insert(node_id, vec![launch_index]);
        }
    }

    let bundle = ReplayBundleV1 {
        schema_version: REPLAY_BUNDLE_SCHEMA_VERSION_V1,
        backend: replay_backend_for(backend),
        case_id: case_id.to_owned(),
        model: model.to_owned(),
        consumer: Some(consumer.to_owned()),
        origin: Some(origin.to_owned()),
        target_device_spec: Some(target.clone()),
        launches,
        cpu_reference: Some(ReplayCpuReferenceV1 {
            enabled: false,
            output_digest_sha256: None,
            rtol: 1e-2,
            atol: 1e-2,
        }),
        warm_rebind_offsets,
    };
    bundle.validate()?;
    Ok((bundle, shaders))
}

pub fn build_replay_buffers_from_verified(
    case_id: &str,
    node_id: StepNodeId,
    launch_idx: usize,
    slots: &[VerifiedOfflineBufferSlot],
    alias_map: &mut HashMap<u64, usize>,
    weight_refs: &HashMap<u64, ReplayWeightMetaV1>,
) -> Vec<ReplayBufferV1> {
    let mut next_alias = alias_map.len();
    let mut alloc_alias = |id: u64| -> String {
        let group = *alias_map.entry(id).or_insert_with(|| {
            let g = next_alias;
            next_alias += 1;
            g
        });
        format!("alloc_{group}")
    };

    let mut buffers = Vec::with_capacity(slots.len());
    for slot in slots {
        let shape: Vec<usize> = slot.shape.iter().map(|&d| d as usize).collect();
        let strides: Vec<usize> = slot.strides.iter().map(|&s| s as usize).collect();
        if slot.is_scratch {
            buffers.push(ReplayBufferV1 {
                index: slot.ordinal,
                name: Some(slot.name.clone()),
                size_bytes: slot.byte_len,
                offset_bytes: slot.byte_offset,
                alias_group: Some(format!("scratch_node_{}", node_id.0)),
                role: BufferRole::Scratch,
                dtype: slot.dtype.clone(),
                shape,
                strides,
                init_seed: None,
                weight_ref: None,
                weight_meta: None,
            });
            continue;
        }

        let alias_group = slot.allocation_id.map(&mut alloc_alias);
        let init_seed = deterministic_seed(case_id, launch_idx, slot.ordinal, &slot.name);
        let (role, init_seed_opt, weight_meta) =
            if let Some(wref) = slot.allocation_id.and_then(|id| weight_refs.get(&id)) {
                (BufferRole::Weight, Some(init_seed), Some(wref.clone()))
            } else if slot.mutable {
                (BufferRole::Output, None, None)
            } else {
                (BufferRole::Input, Some(init_seed), None)
            };

        buffers.push(ReplayBufferV1 {
            index: slot.ordinal,
            name: Some(slot.name.clone()),
            size_bytes: slot.byte_len,
            offset_bytes: slot.byte_offset,
            alias_group,
            role,
            dtype: slot.dtype.clone(),
            shape,
            strides,
            init_seed: init_seed_opt,
            weight_ref: None,
            weight_meta,
        });
    }
    buffers
}

use super::dispatch::{IndirectCommand, PreparedKernelLaunch, ResolvedGrid};
use crate::api::device::DeviceInner;
use crate::compile_bridge::{
    form_lowered_kernels_for_device, spirv_words_content_key, CpuKernelCSource, FormationTarget,
    FormedCompiledRoute, LoweredKernelSource,
};
use crate::storage::Allocation;
use seismic_native_target::{ProgramEntry, ProgramSource};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum AllocationKey {
    Alias(String),
    Private(usize, usize),
}

impl AllocationKey {
    fn of(index: usize, slot: &ReplayBufferV1) -> Self {
        match &slot.alias_group {
            Some(group) if !group.is_empty() => Self::Alias(group.clone()),
            _ => Self::Private(index, slot.index),
        }
    }
}

type Bindings = Vec<(Arc<Allocation>, u64)>;

/// A single opening and the charged, alias-preserving storage for an archive.
pub struct ReplaySession<'a> {
    device: Arc<DeviceInner>,
    bundle: &'a ReplayBundleV1,
    bindings: Vec<ReplayBindings>,
}

struct ReplayBindings {
    cold: Bindings,
    warm: Option<(Bindings, Bindings)>,
}

/// Fixed to one launch and to its formation. The only legal rebindings are
/// those captured by the archive, in distinct backing from the cold graph.
pub struct RecordedKernel<'a> {
    pub(super) device: &'a Arc<DeviceInner>,
    pub(super) route: FormedCompiledRoute,
    #[cfg(not(target_os = "macos"))]
    pub(super) keys: Vec<crate::artifacts::ArtifactKey>,
    pub(super) geometry: PreparedKernelLaunch,
    pub(super) launch: &'a ReplayLaunchV1,
    source_digest: [u8; 32],
    bindings: &'a ReplayBindings,
    slots: Vec<&'a ReplayBufferV1>,
}

impl LoweredKernelSource {
    /// Compute the immutable SHA-256 digest of one lowered kernel bound to its
    /// full [`ArithmeticProvenance`] in addition to payload and backend flags.
    ///
    /// Any change to reduction order, DAZ/FTZ subnormal handling, rounding
    /// mode, signed-zero preservation, or NaN payload/canonicalization mode
    /// produces a distinct digest and invalidates cached or replayed launches
    /// by construction.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_source_digest_with_provenance(
        payload: &ProgramPayload,
        spirv_words: Option<&[u32]>,
        cpu_c_source: Option<&CpuKernelCSource>,
        dynamic_smem_bytes: u32,
        disable_fmad: bool,
        require_safe_math: bool,
        subgroup_mode: SubgroupStageMode,
        provenance: ArithmeticProvenance,
    ) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let base = Self::compute_source_digest(
            payload,
            spirv_words,
            cpu_c_source,
            dynamic_smem_bytes,
            disable_fmad,
            require_safe_math,
            subgroup_mode,
        );
        let mut h = Sha256::new();
        h.update(b"seismic.lowered_source_digest.arithmetic_provenance.v1\0");
        h.update(base);
        h.update(provenance.digest_bytes());
        h.finalize().into()
    }
}

impl ReplayLaunchV1 {
    /// Compute the provenance-bound source digest for this launch and its
    /// lowered payload.
    pub fn compute_source_digest(
        &self,
        payload: &ProgramPayload,
        spirv_words: Option<&[u32]>,
        cpu_c_source: Option<&CpuKernelCSource>,
    ) -> [u8; 32] {
        LoweredKernelSource::compute_source_digest_with_provenance(
            payload,
            spirv_words,
            cpu_c_source,
            self.smem_bytes,
            self.disable_fmad,
            self.require_safe_math,
            self.subgroup_mode,
            self.arithmetic_provenance,
        )
    }
}

#[derive(Clone, Copy)]
pub enum ReplayPass {
    Cold,
    Warm,
    Rebind,
}

impl<'a> ReplaySession<'a> {
    pub fn open(
        bundle: &'a ReplayBundleV1,
        backend: ReplayBackend,
        warm: bool,
    ) -> Result<Self, String> {
        bundle.validate()?;
        let backend = match backend {
            ReplayBackend::Cpu => BackendName::Cpu,
            ReplayBackend::Cuda => BackendName::Cuda,
            ReplayBackend::Vulkan => BackendName::Vulkan,
            ReplayBackend::Metal => BackendName::Metal,
        };
        let device = crate::devices::Devices::discover(&[])
            .map_err(|e| e.to_string())?
            .open_backend(backend)
            .map_err(|e| e.to_string())?;
        let charges = crate::memory::Charges::tally(&device);
        let offsets: HashMap<_, _> = bundle
            .warm_rebind_offsets
            .iter()
            .map(|o| ((o.launch_index, o.buffer_index), o.warm_offset_bytes))
            .collect();
        let mut sizes: HashMap<AllocationKey, (u64, u64)> = HashMap::new();
        let mut layout = Vec::new();
        for (idx, launch) in bundle.launches.iter().enumerate() {
            let mut ordered = Vec::new();
            for slot in &launch.buffers {
                let key = AllocationKey::of(idx, slot);
                let shifted = if !warm {
                    slot.offset_bytes
                } else if offsets.is_empty() {
                    slot.offset_bytes
                        .checked_add(REBIND_OFFSET_SHIFT_BYTES)
                        .ok_or("rebind offset overflow")?
                } else {
                    offsets
                        .get(&(idx, slot.index))
                        .copied()
                        .unwrap_or(slot.offset_bytes)
                };
                let size = sizes.entry(key.clone()).or_default();
                size.0 = size.0.max(
                    slot.offset_bytes
                        .checked_add(slot.size_bytes)
                        .ok_or("buffer extent overflow")?,
                );
                size.1 = size.1.max(size.0).max(
                    shifted
                        .checked_add(slot.size_bytes)
                        .ok_or("rebound extent overflow")?,
                );
                ordered.push((slot.index, key, slot.offset_bytes, shifted));
            }
            ordered.sort_unstable_by_key(|row| row.0);
            layout.push(ordered);
        }
        let mut allocations = HashMap::new();
        for (key, (cold, shifted)) in sizes {
            let allocate = |size: u64| {
                charges
                    .allocate_zeroed(size.max(16), 256)
                    .map_err(|e| e.to_string())
            };
            allocations.insert(
                key,
                (
                    allocate(cold)?,
                    warm.then(|| allocate(shifted)).transpose()?,
                ),
            );
        }
        let bindings = layout
            .into_iter()
            .map(|slots| {
                let cold = slots
                    .iter()
                    .map(|(_, key, offset, _)| (allocations[key].0.clone(), *offset))
                    .collect();
                let warm = warm.then(|| {
                    slots
                        .into_iter()
                        .map(|(_, key, offset, shifted)| {
                            let allocation = allocations[&key]
                                .1
                                .as_ref()
                                .expect("warm replay allocation");
                            ((allocation.clone(), offset), (allocation.clone(), shifted))
                        })
                        .unzip()
                });
                ReplayBindings { cold, warm }
            })
            .collect();
        Ok(Self {
            device,
            bundle,
            bindings,
        })
    }

    pub fn device_name(&self) -> String {
        self.device.info().name().to_owned()
    }

    /// Import trusted native code. The bundle must come from the same trusted
    /// source as the process, just as installing a native kernel requires.
    ///
    /// # Safety
    /// The binary interface, buffer coverage, scalar uses, independent work
    /// groups and address computations of native code must match the archive.
    pub unsafe fn form(&self, index: usize, bytes: Vec<u8>) -> Result<RecordedKernel<'_>, String> {
        let launch = self
            .bundle
            .launches
            .get(index)
            .ok_or("invalid replay launch")?;
        if let Some(expected) = &launch.shader_sha256 {
            if !sha256_hex(&bytes).eq_ignore_ascii_case(expected) {
                return Err(format!("shader digest mismatch: {}", launch.shader_file));
            }
        }
        let mut slots: Vec<_> = launch.buffers.iter().collect();
        slots.sort_unstable_by_key(|slot| slot.index);
        for (ord, len) in [
            launch.indirect_command.map(|c| (c.ordinal(), c.bytes())),
            match &launch.check_status_ordinal {
                Some((ord, layout)) => Some((*ord, layout.bytes(launch.grid.map(u64::from), launch.block)
                    .ok_or("invalid archived checked report geometry")?)),
                None => None,
            },
        ].into_iter().flatten() {
            if slots.get(ord).is_none_or(|slot| slot.size_bytes < len) {
                return Err("missing or short indirect grid or check status binding".into());
            }
        }
        let max_grid = launch.grid.map(u64::from);
        let geometry = PreparedKernelLaunch {
            dispatch_base: [0; 3],
            launch_index: 0,
            check_status_ordinal: launch.check_status_ordinal.as_ref().map(|(ord, _)| *ord),
            grid: match launch.indirect_command {
                None => ResolvedGrid::Direct(max_grid),
                Some(command) => ResolvedGrid::Indirect {
                    command,
                    max_grid,
                },
            },
            block: launch.block,
            dynamic_smem_bytes: launch.smem_bytes,
        };
        let device = &self.device;
        geometry
            .checked_grid(&launch.entry_name, index, device.device_spec())
            .map_err(|e| e.to_string())?;
        let backend = device.info().backend();
        let authored = backend == BackendName::Cuda
            && launch.shader_file.to_ascii_lowercase().ends_with(".cu");
        let symbol = launch.entry_name.clone();
        let (payload, text, spirv_words, cpu_c_source) = match backend {
            BackendName::Vulkan => {
                if !bytes.len().is_multiple_of(4) {
                    return Err("truncated SPIR-V".into());
                }
                let words: Vec<_> = bytes
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect();
                let key = spirv_words_content_key(&words, launch.subgroup_mode);
                (
                    ProgramPayload::SpirvWords(words.clone()),
                    key,
                    Some(words),
                    None,
                )
            }
            _ => {
                let text = String::from_utf8(bytes).map_err(|e| e.to_string())?;
                if text.as_bytes().contains(&0) {
                    return Err("NUL in native source".into());
                }
                if backend == BackendName::Cuda && !authored && launch.disable_fmad {
                    seismic_codegen::ptx::validate_separate_rounding(&text)?;
                }
                let c = (backend == BackendName::Cpu).then(|| CpuKernelCSource {
                    c_entry_name: symbol.clone(),
                    c_source: text.clone(),
                });
                (ProgramPayload::Text(text.clone()), text, None, c)
            }
        };
        let source_digest = launch.compute_source_digest(
            &payload,
            spirv_words.as_deref(),
            cpu_c_source.as_ref(),
        );
        let lowered = LoweredKernelSource {
            barrier_sites: None,
            payload,
            source: ProgramSource {
                text,
                entries: vec![ProgramEntry {
                    symbol,
                    group_size: Some(launch.block),
                    constants: vec![],
                }],
            },
            spirv_words,
            cpu_c_source,
            static_smem_bytes: 0,
            dynamic_smem_bytes: launch.smem_bytes,
            disable_fmad: launch.disable_fmad,
            require_safe_math: launch.require_safe_math,
            subgroup_mode: launch.subgroup_mode,
            source_digest,
            used_origin_aligned_16b: HashSet::new(),
        };
        let (route, _keys, _, _) = form_lowered_kernels_for_device(
            FormationTarget::Opened(device),
            &[lowered],
            &launch.entry_name,
            device.device_spec(),
            authored,
        )
        .map_err(|e| e.to_string())?;
        Ok(RecordedKernel {
            device,
            route,
            #[cfg(not(target_os = "macos"))]
            keys: _keys,
            geometry,
            launch,
            source_digest,
            bindings: &self.bindings[index],
            slots,
        })
    }
}

impl RecordedKernel<'_> {
    /// Provenance-bound source digest used to form and key this replay kernel.
    pub fn source_digest(&self) -> [u8; 32] {
        self.source_digest
    }

    /// Arithmetic provenance bound to this replay launch.
    pub fn arithmetic_provenance(&self) -> ArithmeticProvenance {
        self.launch.arithmetic_provenance
    }

    fn bindings(&self, pass: ReplayPass) -> Result<&Bindings, String> {
        match (pass, &self.bindings.warm) {
            (ReplayPass::Cold, _) => Ok(&self.bindings.cold),
            (ReplayPass::Warm, Some((base, _))) => Ok(base),
            (ReplayPass::Rebind, Some((_, shift))) => Ok(shift),
            _ => Err("warm bindings not requested".into()),
        }
    }

    pub fn shifted_bytes(&self) -> u64 {
        self.bindings
            .warm
            .as_ref()
            .and_then(|(base, shift)| base.iter().zip(shift).map(|(b, s)| b.1.abs_diff(s.1)).max())
            .unwrap_or(0)
    }

    /// Identity of the exact cold view for preserving aliased producer values.
    pub fn cold_view(&self, index: usize) -> (u64, u64, u64) {
        let (allocation, offset) = &self.bindings.cold[index];
        (
            allocation.identity(),
            *offset,
            *offset + self.slots[index].size_bytes,
        )
    }

    pub fn write(&self, pass: ReplayPass, index: usize, data: &[u8]) -> Result<(), String> {
        let (allocation, offset) = self
            .bindings(pass)?
            .get(index)
            .ok_or("invalid replay slot")?;
        if data.len() as u64 != self.slots[index].size_bytes {
            return Err("replay write length mismatch".into());
        }
        let _permit = allocation.acquire(true).map_err(|e| e.to_string())?;
        allocation.bump_write_generation();
        allocation
            .storage()
            .write(*offset, data)
            .map_err(|e| e.to_string())
    }

    pub fn read(&self, pass: ReplayPass, index: usize) -> Result<Vec<u8>, String> {
        let (allocation, offset) = self
            .bindings(pass)?
            .get(index)
            .ok_or("invalid replay slot")?;
        let _permit = allocation.acquire(false).map_err(|e| e.to_string())?;
        let mut bytes =
            vec![0; usize::try_from(self.slots[index].size_bytes).map_err(|e| e.to_string())?];
        allocation
            .storage()
            .read(*offset, &mut bytes)
            .map_err(|e| e.to_string())?;
        Ok(bytes)
    }

    pub fn run(&self, pass: ReplayPass) -> Result<f64, String> {
        let bindings = self.bindings(pass)?;
        let start = Instant::now();
        super::dispatch::issue_recorded(self, bindings).map_err(|e| e.to_string())?;
        Ok(start.elapsed().as_secs_f64() * 1e3)
    }
}
