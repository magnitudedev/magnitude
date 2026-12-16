//! What a native declaration reads of the device it runs on: `device.NAME`.
//!
//! Each backend declares its properties once ([`properties!`]): each
//! property's type and the sources that establish its value. The
//! declaration generates the backend's `Properties` struct (every field
//! required), its `describe`, which runs each property's sources and
//! nothing else, and the names its native declarations may read, so the
//! language and the runtime share one list. The declarations live here, in
//! the language, because the language checks a declaration's reads against
//! them and every backend crate sits above it; each backend implements its
//! declaration's `Queries`, one method per query, answering exactly what
//! the query names of the API, and hands `describe` what the measurement job
//! stored of its probes ([`ProbeResult`], the generated `Probed`).
//!
//! A property is a [`Support`] (it holds or not), a [`Count`] (a whole
//! number) or a [`Measured`] (a whole number only a probe establishes). None
//! has a constructor outside this module: the only way to make one is to run
//! its declared sources, so no device name, driver identity or constant can
//! set a property.
//!
//! Sources:
//! - `query(NAME)` asks the API one thing (a field, or whether its compiler
//!   forms a pipeline), running no kernel.
//! - `probe(NAME)` is the stored result of a probe kernel the backend owns,
//!   run by the measurement job once per device and driver version, in a
//!   process of its own, never by a load or by opening a device; it
//!   establishes what no query reports, or checks that a reported feature
//!   works where a driver has been seen to get it wrong.
//! - `a & b` holds only when both hold (`b` is not asked when `a` does not
//!   hold); `a | b` is the first of them the device answers.
//!
//! Until its probe has run for the device and driver, a probed property
//! takes its safe value: a first load claims nothing a probe has not shown,
//! so it may be slower, and a mode a probe decides (fp32 round-to-nearest-even
//! division) is the device's default until the probe holds:
//! - a `Support` probe does not hold: a capability a probe checks is never
//!   claimed before the probe shows it, and every reader of a `Support`
//!   already has its path for a device without it;
//! - a `Count` probe establishes a [`Measured`], which reads as not measured.
//!   No number is safe in its place (a guessed register file is a fact the
//!   device never reported), so a reader takes its own declared alternative
//!   through [`Measured::get`] or [`DeviceValues::measured`], never a value
//!   standing in for the device's.

use crate::registry::BackendName;

/// A capability of the device, established by its declared sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Support(bool);

/// A whole-number property of the device, established by its declared
/// sources.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Count(u64);

/// A whole-number property only a probe establishes: the device's value
/// once the measurement job has run the probe for its device and driver,
/// and not measured before. Its reader states what it takes in place of a
/// value not measured; no number stands in for the device's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Measured(Option<u64>);

impl Support {
    pub fn holds(self) -> bool {
        self.0
    }
}

impl Count {
    pub fn get(self) -> u64 {
        self.0
    }
}

impl Measured {
    /// The device's value; none until its probe has run for the device and
    /// driver version.
    pub fn get(self) -> Option<u64> {
        self.0
    }
}

/// The type of a property, as a declaration reads it: a [`Support`] reads
/// as 0 or 1 and can stand as a condition; a [`Count`] reads as its value;
/// a [`Measured`] reads only with the alternative its reader declares for a
/// device not measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PropertyKind {
    Support,
    Count,
    Measured,
}

/// A device's values of every property its backend provides, read by
/// name. Every [`Support`] and [`Count`] has a value; a [`Measured`] is read
/// apart, with its reader's alternative: there is no absent value at use.
pub trait DeviceValues {
    /// The value of `name`, a [`Support`] (0 or 1) or [`Count`] the
    /// device's backend provides ([`provided`]).
    fn value(&self, name: &str) -> u64;
    /// The value of `name`, a [`Measured`] the device's backend provides;
    /// none while not measured, where the reader takes its alternative.
    fn measured(&self, name: &str) -> Option<u64>;
}

/// What one run of a probe established, as the measurement job stores it
/// for a device and driver version.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ProbeResult<T> {
    /// The probe ran and checked its result against what is expected of it.
    Answer(T),
    /// The probe could not establish its answer on this device and driver:
    /// its process failed (the driver's compiler crashed, for one), or the
    /// device lacks what it needs. The property takes its safe value, and
    /// the probe runs again only for another driver version.
    Unanswerable(String),
}

/// What the measurement job stored of one backend's probes for a device and
/// driver version (each backend's generated `Probed`).
pub trait Probes: Default + Clone + serde::Serialize + serde::de::DeserializeOwned {
    /// Every declared probe, with the type it answers.
    const PROBES: &'static [(&'static str, PropertyKind)];
    /// The declared probes with no stored result.
    fn unrun(&self) -> Vec<&'static str>;
    /// Keep probe `name`'s result, its answer as the probe reports it: a
    /// `Support` probe's 0 or 1, a `Count` probe's value.
    fn record(&mut self, name: &str, result: ProbeResult<u64>) -> Result<(), String>;
}

/// The line a probe's process writes to its standard output once it has
/// opened the device and begins the probe: a process that ends before it
/// says nothing of the device.
pub const PROBING: &str = "probing";

/// The line a probe's process writes to its standard output after
/// [`PROBING`]: `answer VALUE` or `unanswerable REASON`. Its process exits 0
/// after it; a process that fails otherwise says nothing of the device.
impl ProbeResult<u64> {
    pub fn line(&self) -> String {
        match self {
            Self::Answer(value) => format!("answer {value}"),
            Self::Unanswerable(reason) => format!("unanswerable {}", reason.replace('\n', " ")),
        }
    }

    /// The result `line` states; none for any other text.
    pub fn parse(line: &str) -> Option<Self> {
        let line = line.trim_end_matches('\n');
        if let Some(value) = line.strip_prefix("answer ") {
            return value.parse().ok().map(Self::Answer);
        }
        line.strip_prefix("unanswerable ").map(|reason| Self::Unanswerable(reason.to_owned()))
    }
}

/// How a probe's stored result answers its source: the safe value until it
/// is answered.
trait ProbeAnswer: Sized {
    type Answer;
    const KIND: PropertyKind;
    fn answer(result: Option<&ProbeResult<Self>>) -> Self::Answer;
    fn of(raw: u64) -> Option<Self>;
}

/// A `Support` probe: holds only once it answered that it holds.
impl ProbeAnswer for bool {
    type Answer = bool;
    const KIND: PropertyKind = PropertyKind::Support;
    fn answer(result: Option<&ProbeResult<bool>>) -> bool {
        matches!(result, Some(ProbeResult::Answer(true)))
    }
    fn of(raw: u64) -> Option<bool> {
        match raw {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
}

/// A `Count` probe: its value once answered, not measured before.
impl ProbeAnswer for u64 {
    type Answer = Option<u64>;
    const KIND: PropertyKind = PropertyKind::Count;
    fn answer(result: Option<&ProbeResult<u64>>) -> Option<u64> {
        match result {
            Some(ProbeResult::Answer(value)) => Some(*value),
            _ => None,
        }
    }
    fn of(raw: u64) -> Option<u64> {
        Some(raw)
    }
}

/// The least group memory of a Vulkan device the backend opens: its floor
/// (`seismic_vulkan`'s admission). A declaration sizes what only some
/// devices hold against it, so every device it runs on holds it.
pub const VULKAN_FLOOR_SHARED_BYTES: u64 = 32 * 1024;

/// The minimal orthogonal universal GPU properties every GPU backend
/// (`metal`, `cuda`, `vulkan`) exposes to both `.seismic` declarations
/// (`device.<name>`) and compiled GPU kernel sources (`SEISMIC_DEVICE_<NAME>`).
pub const UNIVERSAL_GPU_PROPERTIES: [&str; 8] = [
    "units",
    "subgroup_width",
    "max_group_threads",
    "shared_bytes_per_group",
    "shared_bytes_per_unit",
    "max_grid_x",
    "max_grid_y",
    "max_grid_z",
];

/// The `SEISMIC_DEVICE_*` compile-time constant macros injected into every
/// compiled GPU kernel unit (MSL, CUDA, GLSL), in one-to-one correspondence
/// with [`UNIVERSAL_GPU_PROPERTIES`].
pub const UNIVERSAL_GPU_MACROS: [&str; 8] = [
    "SEISMIC_DEVICE_UNITS",
    "SEISMIC_DEVICE_SUBGROUP_WIDTH",
    "SEISMIC_DEVICE_MAX_GROUP_THREADS",
    "SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP",
    "SEISMIC_DEVICE_SHARED_BYTES_PER_UNIT",
    "SEISMIC_DEVICE_MAX_GRID_X",
    "SEISMIC_DEVICE_MAX_GRID_Y",
    "SEISMIC_DEVICE_MAX_GRID_Z",
];

/// One GPU device's values for the universal orthogonal capability basis,
/// extracted from the same [`DeviceValues`] that `.seismic` evaluates and
/// propagated into GPU kernel sources as `SEISMIC_DEVICE_*` macros.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct UniversalGpuProperties {
    pub units: u64,
    pub subgroup_width: u64,
    pub max_group_threads: u64,
    pub shared_bytes_per_group: u64,
    pub shared_bytes_per_unit: u64,
    pub max_grid_x: u64,
    pub max_grid_y: u64,
    pub max_grid_z: u64,
}

impl UniversalGpuProperties {
    /// Extract the universal GPU properties from any GPU backend's
    /// [`DeviceValues`] (`cuda::Properties`, `metal::Properties`,
    /// `vulkan::Properties`, or `BackendFloor` of a GPU backend).
    pub fn of(values: &impl DeviceValues) -> Self {
        Self {
            units: values.value("units"),
            subgroup_width: values.value("subgroup_width"),
            max_group_threads: values.value("max_group_threads"),
            shared_bytes_per_group: values.value("shared_bytes_per_group"),
            shared_bytes_per_unit: values.value("shared_bytes_per_unit"),
            max_grid_x: values.value("max_grid_x"),
            max_grid_y: values.value("max_grid_y"),
            max_grid_z: values.value("max_grid_z"),
        }
    }

    /// Conservative floor values for offline / unopened rendering on a GPU
    /// backend, sourced from [`BackendFloor`].
    pub fn floor(backend: BackendName) -> Self {
        Self::of(&BackendFloor(backend))
    }

    /// The `(macro_name, value)` pairs injected into GPU kernel sources.
    pub fn macros(self) -> [(&'static str, u64); 8] {
        [
            (UNIVERSAL_GPU_MACROS[0], self.units),
            (UNIVERSAL_GPU_MACROS[1], self.subgroup_width),
            (UNIVERSAL_GPU_MACROS[2], self.max_group_threads),
            (UNIVERSAL_GPU_MACROS[3], self.shared_bytes_per_group),
            (UNIVERSAL_GPU_MACROS[4], self.shared_bytes_per_unit),
            (UNIVERSAL_GPU_MACROS[5], self.max_grid_x),
            (UNIVERSAL_GPU_MACROS[6], self.max_grid_y),
            (UNIVERSAL_GPU_MACROS[7], self.max_grid_z),
        ]
    }
}

/// The type of property `name` when `backend` provides it.
pub fn provided(backend: BackendName, name: &str) -> Option<PropertyKind> {
    let names: &[(&str, PropertyKind)] = match backend {
        BackendName::Cuda => cuda::NAMES,
        BackendName::Vulkan => vulkan::NAMES,
        BackendName::Metal => metal::NAMES,
        BackendName::Cpu => cpu::NAMES,
    };
    names.iter().find(|(provided, _)| *provided == name).map(|(_, kind)| *kind)
}

/// One opened device's properties, of its backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum DeviceProperties {
    Cuda(cuda::Properties),
    Vulkan(vulkan::Properties),
    Metal(metal::Properties),
    Cpu(cpu::Properties),
}

impl DeviceProperties {
    /// The backend whose properties these are.
    pub fn backend(&self) -> BackendName {
        match self {
            Self::Cuda(_) => BackendName::Cuda,
            Self::Vulkan(_) => BackendName::Vulkan,
            Self::Metal(_) => BackendName::Metal,
            Self::Cpu(_) => BackendName::Cpu,
        }
    }
}

impl DeviceValues for DeviceProperties {
    fn value(&self, name: &str) -> u64 {
        match self {
            Self::Cuda(properties) => properties.value(name),
            Self::Vulkan(properties) => properties.value(name),
            Self::Metal(properties) => properties.value(name),
            Self::Cpu(properties) => properties.value(name),
        }
    }
    fn measured(&self, name: &str) -> Option<u64> {
        match self {
            Self::Cuda(properties) => properties.measured(name),
            Self::Vulkan(properties) => properties.measured(name),
            Self::Metal(properties) => properties.measured(name),
            Self::Cpu(properties) => properties.measured(name),
        }
    }
}

/// A device's sources did not establish property `.0`: no source of it
/// answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unanswered(pub &'static str);

impl std::fmt::Display for Unanswered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no source of device property `{}` answered", self.0)
    }
}

impl std::error::Error for Unanswered {}

/// How a property reads: a value, or a [`Measured`]'s value where measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reading {
    Value(u64),
    Measured(Option<u64>),
}

impl std::fmt::Display for Reading {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Value(value) | Self::Measured(Some(value)) => write!(f, "{value}"),
            Self::Measured(None) => f.write_str("unmeasured"),
        }
    }
}

/// How a property type is made from what its sources answer.
trait Established: Sized {
    type Answer;
    const KIND: PropertyKind;
    fn established(answer: Self::Answer) -> Self;
    fn reading(self) -> Reading;
}

impl Established for Support {
    type Answer = bool;
    const KIND: PropertyKind = PropertyKind::Support;
    fn established(answer: bool) -> Self {
        Self(answer)
    }
    fn reading(self) -> Reading {
        Reading::Value(u64::from(self.0))
    }
}

impl Established for Count {
    type Answer = u64;
    const KIND: PropertyKind = PropertyKind::Count;
    fn established(answer: u64) -> Self {
        Self(answer)
    }
    fn reading(self) -> Reading {
        Reading::Value(self.0)
    }
}

/// Established only by a `Count` probe, whose answer is the measured value
/// or none.
impl Established for Measured {
    type Answer = Option<u64>;
    const KIND: PropertyKind = PropertyKind::Measured;
    fn established(answer: Option<u64>) -> Self {
        Self(answer)
    }
    fn reading(self) -> Reading {
        Reading::Measured(self.0)
    }
}

/// A source as a property's declaration combines it: asked only when the
/// combination needs its answer.
struct Answer<'s, T>(Box<dyn FnOnce() -> Option<T> + 's>);

/// A declared query, as `query(NAME)` reads it.
struct Query<'s, T>(&'s dyn Fn() -> Option<T>);

/// A declared probe, as `probe(NAME)` reads it: its stored result, or its
/// safe value ([`ProbeAnswer`]).
struct Probe<'s, T>(&'s dyn Fn() -> Option<T>);

impl<T> Clone for Query<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Query<'_, T> {}
impl<T> Clone for Probe<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Probe<'_, T> {}

fn query<T>(source: Query<'_, T>) -> Answer<'_, T> {
    Answer(Box::new(move || (source.0)()))
}

fn probe<T>(source: Probe<'_, T>) -> Answer<'_, T> {
    Answer(Box::new(move || (source.0)()))
}

/// `a & b`: holds only when both hold; `b` is asked only when `a` holds.
impl<'s> std::ops::BitAnd for Answer<'s, bool> {
    type Output = Self;
    fn bitand(self, other: Self) -> Self {
        Answer(Box::new(move || match (self.0)() {
            Some(true) => (other.0)(),
            not_held => not_held,
        }))
    }
}

/// `a | b`: the first of them the device answers.
impl<'s, T: 's> std::ops::BitOr for Answer<'s, T> {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Answer(Box::new(move || (self.0)().or_else(other.0)))
    }
}

/// One backend's property declaration. `queries` and `probes` name each
/// source once with the type it answers; `properties` gives each property
/// its type and its sources, combined with `&` and `|`. A `Count` probe
/// answers only a `Measured` property, which the types enforce: its source
/// answers a measured value or none, which no `Count` takes.
macro_rules! properties {
    (
        $backend:ident;
        queries { $($query:ident: $query_kind:ident),* $(,)? }
        probes { $($probe:ident: $probe_kind:ident),* $(,)? }
        properties { $($name:ident: $kind:ident = $sources:expr);* $(;)? }
    ) => {
        pub mod $backend {
            #[allow(unused_imports)]
            use super::{
                probe, query, Answer, Count, DeviceValues, Established, Measured, Probe, ProbeAnswer,
                ProbeResult, Probes, PropertyKind, Query, Reading, Support, Unanswered,
            };

            /// Every property the backend provides, each established by
            /// its declared sources.
            #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
            pub struct Properties {
                $(pub $name: $kind,)*
            }

            /// The backend's queries, one method per declared query: the
            /// one API field it names; none where the device does not
            /// answer it.
            pub trait Queries {
                $(fn $query(&self) -> Option<properties!(@answer $query_kind)>;)*
            }

            /// What the measurement job stored of each declared probe for
            /// one device and driver version; none for a probe not run.
            #[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
            pub struct Probed {
                $(pub $probe: Option<ProbeResult<properties!(@answer $probe_kind)>>,)*
            }

            impl Probes for Probed {
                const PROBES: &'static [(&'static str, PropertyKind)] =
                    &[$((stringify!($probe), <properties!(@answer $probe_kind) as ProbeAnswer>::KIND)),*];

                #[allow(unused_mut)]
                fn unrun(&self) -> Vec<&'static str> {
                    let mut unrun = Vec::new();
                    $(if self.$probe.is_none() {
                        unrun.push(stringify!($probe));
                    })*
                    unrun
                }

                #[allow(unused_variables)]
                fn record(&mut self, name: &str, result: ProbeResult<u64>) -> Result<(), String> {
                    match name {
                        $(stringify!($probe) => {
                            self.$probe = Some(match result {
                                ProbeResult::Answer(raw) => ProbeResult::Answer(
                                    <properties!(@answer $probe_kind) as ProbeAnswer>::of(raw).ok_or_else(|| {
                                        format!("probe `{name}` answered {raw}, not a {:?}", <properties!(@answer $probe_kind) as ProbeAnswer>::KIND)
                                    })?,
                                ),
                                ProbeResult::Unanswerable(reason) => ProbeResult::Unanswerable(reason),
                            });
                            Ok(())
                        })*
                        other => Err(format!(concat!("`{}` is not a ", stringify!($backend), " probe"), other)),
                    }
                }
            }

            /// The device's properties, each from its declared sources and
            /// nothing else: `queries` answers each query, and `probed` each
            /// probe, with its safe value for a probe not run.
            pub fn describe(queries: &impl Queries, probed: &Probed) -> Result<Properties, Unanswered> {
                let _ = probed;
                $(let $query = || queries.$query();
                let $query = Query::<properties!(@answer $query_kind)>(&$query);)*
                $(let $probe = || {
                    Some(<properties!(@answer $probe_kind) as ProbeAnswer>::answer(probed.$probe.as_ref()))
                };
                let $probe = Probe::<<properties!(@answer $probe_kind) as ProbeAnswer>::Answer>(&$probe);)*
                Ok(Properties {
                    $($name: {
                        let answer: Answer<'_, <$kind as Established>::Answer> = $sources;
                        <$kind as Established>::established(
                            (answer.0)().ok_or(Unanswered(stringify!($name)))?,
                        )
                    },)*
                })
            }

            /// The names the backend's native declarations may read.
            pub const NAMES: &[(&str, PropertyKind)] =
                &[$((stringify!($name), <$kind as Established>::KIND)),*];

            impl Properties {
                fn reading(&self, name: &str) -> Reading {
                    match name {
                        $(stringify!($name) => Established::reading(self.$name),)*
                        other => panic!(concat!("`{}` is not a ", stringify!($backend), " device property"), other),
                    }
                }

                /// Every property as `name=value`, in declaration order:
                /// the part of an identity the properties decide.
                pub fn identity(&self) -> String {
                    [$(format!("{}={}", stringify!($name), Established::reading(self.$name))),*].join(";")
                }
            }

            impl DeviceValues for Properties {
                fn value(&self, name: &str) -> u64 {
                    match self.reading(name) {
                        Reading::Value(value) => value,
                        Reading::Measured(_) => panic!("`{name}` is measured: it is read with its reader's alternative"),
                    }
                }
                fn measured(&self, name: &str) -> Option<u64> {
                    match self.reading(name) {
                        Reading::Measured(value) => value,
                        Reading::Value(_) => panic!("`{name}` is not a measured property"),
                    }
                }
            }
        }
    };
    (@answer Support) => { bool };
    (@answer Count) => { u64 };
}

properties! {
    cuda;
    queries {
        multiprocessor_count: Count,
        warp_size: Count,
        max_threads_per_block: Count,
        max_threads_per_multiprocessor: Count,
        max_shared_memory_per_block_optin: Count,
        max_shared_memory_per_multiprocessor: Count,
        max_grid_dim_x: Count,
        max_grid_dim_y: Count,
        max_grid_dim_z: Count,
        l2_cache_size: Count,
        cooperative_launch: Support,
        fp4_mma: Support,
        max_registers_per_thread: Count,
        max_registers_per_block: Count,
    }
    probes {}
    properties {
        // Universal GPU properties.
        units: Count = query(multiprocessor_count);
        subgroup_width: Count = query(warp_size);
        max_group_threads: Count = query(max_threads_per_block);
        shared_bytes_per_group: Count = query(max_shared_memory_per_block_optin);
        shared_bytes_per_unit: Count = query(max_shared_memory_per_multiprocessor);
        max_grid_x: Count = query(max_grid_dim_x);
        max_grid_y: Count = query(max_grid_dim_y);
        max_grid_z: Count = query(max_grid_dim_z);
        // CUDA-specific properties.
        threads_per_unit: Count = query(max_threads_per_multiprocessor);
        l2_bytes: Count = query(l2_cache_size);
        cooperative_launch: Support = query(cooperative_launch);
        // SM 12x native FP4/MXFP8 block-scaled tensor operations (`PROJECTION_FP4_MMA`).
        fp4_mma: Support = query(fp4_mma);
        // Registers one thread may use: the documented ceiling of every
        // compute capability the backend serves, which no attribute reports.
        registers_per_thread: Count = query(max_registers_per_thread);
        // Registers one block may use (`MAX_REGISTERS_PER_BLOCK`).
        registers_per_group: Count = query(max_registers_per_block);
    }
}

properties! {
    vulkan;
    queries {
        amd_compute_units: Count,
        nv_shader_sm_count: Count,
        fallback_units: Count,
        required_subgroup_32: Count,
        fixed_subgroup_size: Count,
        max_compute_work_group_invocations: Count,
        max_compute_shared_memory_size: Count,
        max_compute_work_group_count_x: Count,
        max_compute_work_group_count_y: Count,
        max_compute_work_group_count_z: Count,
        shader_float16: Support,
        shader_rounding_mode_rte_float16: Support,
        shader_signed_zero_inf_nan_preserve_float16: Support,
        cooperative_matrix: Support,
        cooperative_matrix_f16_16x16x16: Support,
        integer_dot_product_4x8_mixed_signedness_accelerated: Support,
        integer_dot_product_4x8_signed_accelerated: Support,
        shader_buffer_float32_atomic_add: Support,
        shader_shared_int64_atomics: Support,
        shader_denorm_preserve_float32: Support,
        shader_fma_float32: Support,
        shader_rounding_mode_rte_float32: Support,
        shader_subgroup_uniform_control_flow: Support,
        shader_maximal_reconvergence: Support,
    }
    probes {
        // `seismic_vulkan::probe`: each probe's kernel and its expected result.
        rte_32_division: Support,
        denorm_preserve_32: Support,
        float16_arithmetic: Support,
        logical_subgroup_ops: Support,
        shader_fma_32: Support,
        maximal_reconvergence: Support,
        compute_numerics: Support,
        cooperative_matrix_f16: Support,
        wide_accumulators: Support,
        thread_registers: Count,
        register_file: Count,
    }
    properties {
        // Universal GPU properties.
        units: Count = query(amd_compute_units) | query(nv_shader_sm_count) | query(fallback_units);
        subgroup_width: Count = query(required_subgroup_32) | query(fixed_subgroup_size);
        max_group_threads: Count = query(max_compute_work_group_invocations);
        shared_bytes_per_group: Count = query(max_compute_shared_memory_size);
        shared_bytes_per_unit: Count = query(max_compute_shared_memory_size);
        max_grid_x: Count = query(max_compute_work_group_count_x);
        max_grid_y: Count = query(max_compute_work_group_count_y);
        max_grid_z: Count = query(max_compute_work_group_count_z);
        // Vulkan-specific extensions and driver probes.
        // Native fp16 arithmetic (`OpCapability Float16`, `RoundingModeRTE 16`,
        // `SignedZeroInfNanPreserve 16`): hardware conversion and mixed-width
        // fma/pack/unpack must match IEEE-754 f16 bit-for-bit (#615).
        float16: Support = query(shader_float16)
            & query(shader_rounding_mode_rte_float16)
            & query(shader_signed_zero_inf_nan_preserve_float16)
            & probe(float16_arithmetic);
        // Logical 32-lane subgroup operations (`subgroupAdd/Min/Max/All` on
        // 32-lane hardware, `subgroupClustered*` + `SEISMIC_LANE_BASE` shuffle
        // + high-half ballot on 64-lane hardware) verified bit-exact (#615).
        logical_subgroup_ops: Support = probe(logical_subgroup_ops);
        // End-to-end quantized compute pipeline (Vulkan memory model, 8/16/128-bit
        // BDA, aliased explicit workgroup memory, software FP16/BF16, Q4_0 repack
        // + RMSNorm + Wave32/Wave64 butterfly GEMV) verified against host reference (#749).
        compute_numerics: Support = probe(compute_numerics);
        // `VK_KHR_cooperative_matrix` f16 16x16x16 computes finite, accurate
        // outputs through both BDA and shared-memory `coopMatLoad`: Mesa ANV on
        // Intel Xe-LPG+ (Arrow Lake, #314) advertises the shape while producing
        // non-finite outputs under forced 32-lane subgroups. Also requires
        // `float16_arithmetic` so `device.matrix` and `SEISMIC_HAS_MATRIX`
        // agree unconditionally.
        matrix: Support = query(cooperative_matrix)
            & query(cooperative_matrix_f16_16x16x16)
            & probe(float16_arithmetic)
            & probe(cooperative_matrix_f16);
        // Wide per-subgroup output accumulators (`FLASH_WINDOW = 256` and
        // double-buffered non-matrix GEMM): on cooperative-matrix devices, 8-
        // and 16-fragment accumulator arrays compute accurately (catching the
        // NVIDIA 580 compiler bug); on 32-lane non-matrix devices, 128 live
        // fp32 accumulators per lane fit in hardware registers without scratch
        // spilling (separating 256-VGPR RDNA2/Pascal from 128-GRF SIMD32 Intel
        // Xe/Arc).
        wide_accumulators: Support = probe(wide_accumulators);
        // `RoundingModeRTE 32` forms and rounds fp32 as declared: the NVIDIA
        // 580 driver's compiler traps on fp32 `OpFDiv` under it.
        rounding_rte_32: Support = query(shader_rounding_mode_rte_float32) & probe(rte_32_division);
        // Registers one thread may use, the most a register-heavy kernel of
        // 32 threads is given ("Register Count").
        registers_per_thread: Measured = probe(thread_registers);
        // Registers one workgroup may use: the same kernel's registers at
        // 1024 threads, times 1024.
        registers_per_group: Measured = probe(register_file);
        mixed_dot: Support = query(integer_dot_product_4x8_mixed_signedness_accelerated);
        signed_dot: Support = query(integer_dot_product_4x8_signed_accelerated);
        f32_atomic_add: Support = query(shader_buffer_float32_atomic_add);
        shared_int64_atomics: Support = query(shader_shared_int64_atomics);
        // `DenormPreserve 32` preserves fp32 subnormals and computes uniform and
        // lane-varying `inversesqrt`, `log2`, `sqrt`, and `1/x` accurately: Mesa
        // RADV/ACO < 26.2.5 on AMD GFX6-9 (Polaris/Vega/Renoir) miscompiles
        // `emit_scaled_op` under `DenormPreserve 32` (illegal VOP3 `v_cndmask_b32`
        // with two SGPR operands), corrupting RMSNorm `inversesqrt` (#717, #749, #757).
        denorm_preserve_32: Support = query(shader_denorm_preserve_float32) & probe(denorm_preserve_32);
        // `VK_KHR_shader_fma` (`OpFmaKHR` / `SPV_KHR_fma`): verified bit-exact
        // fused fp32 FMA on hardware; degrades cleanly to GLSL `fma` if broken (#749).
        fma_32: Support = query(shader_fma_float32) & probe(shader_fma_32);
        // `VK_KHR_shader_subgroup_uniform_control_flow`: a selection entered
        // with subgroup-uniform control flow is guaranteed to rejoin at its
        // merge (`SubgroupUniformControlFlowKHR`).
        subgroup_uniform_control_flow: Support = query(shader_subgroup_uniform_control_flow);
        // `VK_KHR_shader_maximal_reconvergence`: invocations that leave a
        // loop apart rejoin after it (`MaximallyReconvergesKHR`); verified on
        // hardware so broken Wave64/driver implementations degrade cleanly to
        // uniform-round `seismic_strided` loops (#749).
        maximal_reconvergence: Support = query(shader_maximal_reconvergence) & probe(maximal_reconvergence);
    }
}

properties! {
    metal;
    queries {
        max_threadgroup_memory_length: Count,
        // The GPU's cores, as the device's IORegistry entry states them
        // (`gpu-core-count`), or one where it states none (an Intel, AMD or
        // paravirtualized GPU, which has no AGX entry).
        gpu_cores: Count,
        // The SIMD-group width of a compute pipeline on this device
        // (`MTLComputePipelineState.threadExecutionWidth`).
        thread_execution_width: Count,
        // The maximum threads in a threadgroup (`MTLDevice.maxThreadsPerThreadgroup`,
        // capped by a compute pipeline's `maxTotalThreadsPerThreadgroup`).
        max_threads_per_threadgroup: Count,
        // Maximum dispatch grid dimension along each axis (`u32::MAX`).
        max_grid_dim: Count,
        apple10_family: Support,
        // The compiler forms a `matmul2d` pipeline: asked of the API at
        // open, running nothing.
        tensor_matmul_forms: Support,
    }
    probes {}
    properties {
        // Universal GPU properties.
        units: Count = query(gpu_cores);
        subgroup_width: Count = query(thread_execution_width);
        max_group_threads: Count = query(max_threads_per_threadgroup);
        shared_bytes_per_group: Count = query(max_threadgroup_memory_length);
        shared_bytes_per_unit: Count = query(max_threadgroup_memory_length);
        max_grid_x: Count = query(max_grid_dim);
        max_grid_y: Count = query(max_grid_dim);
        max_grid_z: Count = query(max_grid_dim);
        // Metal-specific properties.
        tensor_ops: Support = query(apple10_family) & query(tensor_matmul_forms);
    }
}

properties! {
    cpu;
    queries {
        worker_cores: Count,
        bf16_tiles: Support,
    }
    probes {}
    properties {
        units: Count = query(worker_cores);
        bf16_tiles: Support = query(bf16_tiles);
    }
}

/// Conservative per-backend floor properties used ONLY when contract or
/// declaration evaluation runs without an opened device or discovered executor
/// properties (e.g., bare-`BackendName` offline tests or device-less listings).
/// Whenever an `Executor` or `Device` is in scope, its real [`DeviceProperties`]
/// are used instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BackendFloor(pub BackendName);

impl DeviceValues for BackendFloor {
    fn value(&self, name: &str) -> u64 {
        match (self.0, name) {
            (BackendName::Metal, "shared_bytes_per_group") => 32 * 1024,
            (BackendName::Metal, "shared_bytes_per_unit") => 32 * 1024,
            (BackendName::Metal, "max_group_threads") => 1024,
            (BackendName::Metal, "subgroup_width") => 32,
            (BackendName::Metal, "units") => 16,
            (BackendName::Metal, "max_grid_x" | "max_grid_y" | "max_grid_z") => u64::from(u32::MAX),
            (BackendName::Metal, "tensor_ops") => 0,
            (BackendName::Cuda, "shared_bytes_per_group") => 96 * 1024,
            (BackendName::Cuda, "shared_bytes_per_unit") => 96 * 1024,
            (BackendName::Cuda, "max_group_threads") => 1024,
            (BackendName::Cuda, "subgroup_width") => 32,
            (BackendName::Cuda, "units") => 48,
            (BackendName::Cuda, "max_grid_x") => (1 << 31) - 1,
            (BackendName::Cuda, "max_grid_y" | "max_grid_z") => 65_535,
            (BackendName::Cuda, "threads_per_unit") => 1536,
            (BackendName::Cuda, "l2_bytes") => 6 * 1024 * 1024,
            (BackendName::Cuda, "cooperative_launch") => 1,
            (BackendName::Cuda, "fp4_mma") => 0,
            (BackendName::Cuda, "registers_per_thread") => 255,
            (BackendName::Cuda, "registers_per_group") => 65536,
            (BackendName::Vulkan, "units") => 16,
            (BackendName::Vulkan, "shared_bytes_per_group") => VULKAN_FLOOR_SHARED_BYTES,
            (BackendName::Vulkan, "shared_bytes_per_unit") => VULKAN_FLOOR_SHARED_BYTES,
            (BackendName::Vulkan, "max_group_threads") => 1024,
            (BackendName::Vulkan, "subgroup_width") => 32,
            (BackendName::Vulkan, "max_grid_x" | "max_grid_y" | "max_grid_z") => 65_535,
            (BackendName::Vulkan, _) => 0,
            (BackendName::Cpu, "units") => 1,
            (BackendName::Cpu, "bf16_tiles") => 0,
            (backend, other) => {
                panic!("unknown device property `{other}` for backend `{}`", backend.as_str())
            }
        }
    }

    fn measured(&self, _name: &str) -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Answers {
        matrix: Option<bool>,
        later_asked: std::cell::Cell<bool>,
    }

    impl vulkan::Queries for Answers {
        fn amd_compute_units(&self) -> Option<u64> {
            None
        }
        fn nv_shader_sm_count(&self) -> Option<u64> {
            Some(48)
        }
        fn fallback_units(&self) -> Option<u64> {
            Some(1)
        }
        fn required_subgroup_32(&self) -> Option<u64> {
            None
        }
        fn fixed_subgroup_size(&self) -> Option<u64> {
            Some(64)
        }
        fn max_compute_work_group_invocations(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_compute_shared_memory_size(&self) -> Option<u64> {
            Some(49152)
        }
        fn max_compute_work_group_count_x(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_compute_work_group_count_y(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_compute_work_group_count_z(&self) -> Option<u64> {
            Some(65_535)
        }
        fn shader_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_rounding_mode_rte_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> {
            Some(false)
        }
        fn cooperative_matrix(&self) -> Option<bool> {
            self.matrix
        }
        fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> {
            self.later_asked.set(true);
            Some(true)
        }
        fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> {
            Some(true)
        }
        fn integer_dot_product_4x8_signed_accelerated(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_buffer_float32_atomic_add(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_shared_int64_atomics(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_denorm_preserve_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_fma_float32(&self) -> Option<bool> {
            Some(false)
        }
        fn shader_rounding_mode_rte_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_subgroup_uniform_control_flow(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_maximal_reconvergence(&self) -> Option<bool> {
            Some(true)
        }
    }

    /// `|` takes the first source that answers, `&` needs every source to
    /// hold and asks no further once one does not, and a property no
    /// source answers is an error naming it.
    #[test]
    fn sources_combine_as_declared() {
        let answers = Answers { matrix: Some(false), later_asked: Default::default() };
        let properties = vulkan::describe(&answers, &vulkan::Probed::default()).unwrap();
        assert_eq!(properties.subgroup_width.get(), 64);
        assert!(!properties.float16.holds());
        assert!(!properties.matrix.holds());
        assert!(!answers.later_asked.get(), "no source is asked once one does not hold");
        assert_eq!(DeviceValues::value(&properties, "shared_bytes_per_group"), 49152);
        assert_eq!(provided(BackendName::Vulkan, "matrix"), Some(PropertyKind::Support));
        assert_eq!(provided(BackendName::Metal, "matrix"), None);
        let unanswered = Answers { matrix: None, later_asked: Default::default() };
        assert_eq!(vulkan::describe(&unanswered, &vulkan::Probed::default()).unwrap_err(), Unanswered("matrix"));
    }

    /// A probe not run takes its safe value: a `Support` probe does not
    /// hold, a `Count` probe's `Measured` reads as not measured; once
    /// stored, the probe's answer is the property's, and an unanswerable
    /// probe keeps the safe value without running again.
    #[test]
    fn probes_take_their_safe_value_until_stored() {
        let answers = Answers { matrix: Some(true), later_asked: Default::default() };
        let unmeasured = vulkan::describe(&answers, &vulkan::Probed::default()).unwrap();
        assert!(!unmeasured.rounding_rte_32.holds());
        assert!(!unmeasured.denorm_preserve_32.holds());
        assert!(!unmeasured.float16.holds());
        assert!(!unmeasured.logical_subgroup_ops.holds());
        assert!(!unmeasured.compute_numerics.holds());
        assert!(!unmeasured.fma_32.holds());
        assert!(!unmeasured.maximal_reconvergence.holds());
        assert!(!unmeasured.matrix.holds());
        assert!(!unmeasured.wide_accumulators.holds());
        assert_eq!(unmeasured.registers_per_group.get(), None);
        assert_eq!(DeviceValues::measured(&unmeasured, "registers_per_group"), None);
        assert_eq!(provided(BackendName::Vulkan, "registers_per_group"), Some(PropertyKind::Measured));

        let mut probed = vulkan::Probed::default();
        assert_eq!(probed.unrun().len(), <vulkan::Probed as Probes>::PROBES.len());
        probed.record("rte_32_division", ProbeResult::Answer(1)).unwrap();
        probed.record("denorm_preserve_32", ProbeResult::Answer(1)).unwrap();
        probed.record("float16_arithmetic", ProbeResult::Answer(1)).unwrap();
        probed.record("logical_subgroup_ops", ProbeResult::Answer(1)).unwrap();
        probed.record("shader_fma_32", ProbeResult::Answer(1)).unwrap();
        probed.record("maximal_reconvergence", ProbeResult::Answer(1)).unwrap();
        probed.record("compute_numerics", ProbeResult::Answer(1)).unwrap();
        probed.record("cooperative_matrix_f16", ProbeResult::Answer(1)).unwrap();
        probed.record("wide_accumulators", ProbeResult::Unanswerable("the compiler crashed".into())).unwrap();
        probed.record("register_file", ProbeResult::Answer(65536)).unwrap();
        assert!(probed.record("rte_32_division", ProbeResult::Answer(2)).is_err(), "a Support probe answers 0 or 1");
        assert!(probed.record("matrix", ProbeResult::Answer(1)).is_err(), "only a declared probe is recorded");
        assert_eq!(probed.unrun(), ["thread_registers"]);
        let measured = vulkan::describe(&answers, &probed).unwrap();
        assert!(measured.rounding_rte_32.holds());
        assert!(measured.denorm_preserve_32.holds());
        assert!(measured.logical_subgroup_ops.holds());
        assert!(measured.compute_numerics.holds());
        assert!(measured.maximal_reconvergence.holds());
        assert!(!measured.fma_32.holds(), "query(shader_fma_float32) is false in Answers");
        assert!(measured.matrix.holds());
        assert!(!measured.wide_accumulators.holds());
        assert_eq!(measured.registers_per_group.get(), Some(65536));
        assert_eq!(measured.registers_per_thread.get(), None);
        assert!(measured.identity().contains("registers_per_thread=unmeasured;registers_per_group=65536"));

        // On non-matrix devices (`matrix = false`), `wide_accumulators` is
        // still governed solely by its probe so wide-register Wave32 devices
        // (RDNA2/Pascal) can hold 256-column windows while narrow-GRF devices
        // (Intel Xe/Arc) keep 64-column windows.
        let non_matrix = Answers { matrix: Some(false), later_asked: Default::default() };
        let mut non_matrix_probed = vulkan::Probed::default();
        assert!(!vulkan::describe(&non_matrix, &non_matrix_probed).unwrap().wide_accumulators.holds());
        non_matrix_probed.record("wide_accumulators", ProbeResult::Answer(1)).unwrap();
        let wide_non_matrix = vulkan::describe(&non_matrix, &non_matrix_probed).unwrap();
        assert!(!wide_non_matrix.matrix.holds());
        assert!(wide_non_matrix.wide_accumulators.holds());
        let mut narrow_probed = vulkan::Probed::default();
        narrow_probed.record("wide_accumulators", ProbeResult::Answer(0)).unwrap();
        assert!(!vulkan::describe(&non_matrix, &narrow_probed).unwrap().wide_accumulators.holds());
    }

    #[test]
    fn every_gpu_backend_provides_the_universal_orthogonal_basis() {
        for backend in [BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
            for name in UNIVERSAL_GPU_PROPERTIES {
                assert_eq!(
                    provided(backend, name),
                    Some(PropertyKind::Count),
                    "{backend:?} must provide universal property `{name}` as Count"
                );
            }
            let floor = UniversalGpuProperties::floor(backend);
            assert!(floor.units >= 1);
            assert!(floor.subgroup_width >= 32);
            assert!(floor.max_group_threads >= 1024);
            assert!(floor.shared_bytes_per_group >= VULKAN_FLOOR_SHARED_BYTES);
            assert!(floor.shared_bytes_per_unit >= floor.shared_bytes_per_group);
            assert!(floor.max_grid_x >= 65_535);
            assert!(floor.max_grid_y >= 65_535);
            assert!(floor.max_grid_z >= 65_535);
            let macros = floor.macros();
            for ((macro_name, value), expected_name) in macros.iter().zip(UNIVERSAL_GPU_MACROS) {
                assert_eq!(*macro_name, expected_name);
                assert!(*value > 0);
            }
        }
    }
}
