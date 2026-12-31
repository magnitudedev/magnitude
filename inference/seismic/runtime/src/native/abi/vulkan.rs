//! The Vulkan dialect of the generated prefix (Vulkan backend spec §5.2):
//! `#version` and the floor's extensions, the device feature macros, the
//! device library, the argument block, the workgroup size and the typed
//! group-memory views, and the suffix that calls the launch's kernel.

/// Device features a Vulkan prefix exposes as `SEISMIC_HAS_*` macros (and
/// the extensions they need). They are part of the rendered source, so of
/// the formation and tuning identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VulkanFeatures {
    /// Lanes of one hardware subgroup: 32, or 64 holding two logical
    /// subgroups (`SEISMIC_SUBGROUP_LANES`).
    pub(crate) subgroup_lanes: u32,
    /// fp16 arithmetic (`SEISMIC_HAS_FLOAT16`).
    pub(crate) float16: bool,
    /// Subgroup 16x16x16 cooperative matrix, f16->f32 and s8->s32.
    pub(crate) matrix: bool,
    /// The device has cooperative matrices, formed or not
    /// (`SEISMIC_HAS_MATRIX_HARDWARE`): only the machine line's probe reads it.
    pub(crate) matrix_hardware: bool,
    /// Accumulator arrays of more than 4 matrix fragments compile correctly.
    pub(crate) wide_accumulators: bool,
    /// Mixed-signedness packed 4x8 dot product is accelerated.
    pub(crate) mixed_dot: bool,
    pub(crate) f32_atomic_add: bool,
    pub(crate) shared_int64_atomics: bool,
    /// The module may rely on invocations rejoining after a lane-varying
    /// loop (`SEISMIC_HAS_MAXIMAL_RECONVERGENCE`): the seal pass declares
    /// `MaximallyReconvergesKHR` where it does, and the uniformity check
    /// accepts a subgroup operation after such a loop only then.
    pub(crate) maximal_reconvergence: bool,
    /// Universal GPU device properties propagated as `SEISMIC_DEVICE_*`.
    pub(crate) device: seismic_lang::device::UniversalGpuProperties,
}

impl VulkanFeatures {
    /// The features an opened device with `facts` and `device` properties exposes.
    pub(crate) fn of(
        facts: &seismic_vulkan::FormationTarget,
        device: seismic_lang::device::UniversalGpuProperties,
    ) -> Self {
        Self {
            subgroup_lanes: facts.subgroup_lanes,
            float16: facts.float16,
            matrix: facts.matrix,
            matrix_hardware: facts.matrix_hardware,
            wide_accumulators: facts.wide_accumulators,
            mixed_dot: facts.mixed_dot,
            f32_atomic_add: facts.f32_atomic_add,
            shared_int64_atomics: facts.shared_int64_atomics,
            maximal_reconvergence: facts.maximal_reconvergence,
            device,
        }
    }

    /// The features for offline / unopened rendering of `facts`, using
    /// conservative Vulkan floor universal properties aligned with
    /// `facts.subgroup_lanes`.
    pub(crate) fn of_target(facts: &seismic_vulkan::FormationTarget) -> Self {
        let mut device = seismic_lang::device::UniversalGpuProperties::floor(
            seismic_lang::registry::BackendName::Vulkan,
        );
        device.subgroup_width = u64::from(facts.subgroup_lanes);
        Self::of(facts, device)
    }
}

/// The typed views of a Vulkan launch's one group-memory region, in
/// specialization-constant order after the workgroup size (ids 3..): view
/// name suffix, GLSL element type and element bytes. Every view covers the
/// whole region, and all of them alias it.
///
/// There is intentionally no 8-bit (`uint8_t`) view: the Vulkan floor requires
/// `workgroupMemoryExplicitLayout` (base, 16-bit, scalar) without 8-bit access
/// (e.g. Qualcomm Adreno X2-90, Issue #653), so no generated or authored Vulkan
/// shader may emit `OpCapability WorkgroupMemoryExplicitLayout8BitAccessKHR`.
/// Byte-granularity shared reads (`conversion::GlslShared`) unpack from 32-bit
/// words instead.
const SHARED_VIEWS: [(&str, &str, u64); 7] = [
    ("F32", "float", 4),
    ("F16", "float16_t", 2),
    ("BF16", "uint16_t", 2),
    ("U16", "uint16_t", 2),
    ("U32", "uint", 4),
    ("I32", "int", 4),
    ("UVEC4", "uvec4", 16),
];

/// First specialization-constant id of the shared views; ids 0..2 are the
/// workgroup size.
const SHARED_VIEW_CONSTANT: usize = 3;

/// Lengths of the shared views of a region of `shared_bytes` (at least one
/// element each), in specialization-constant order.
pub(crate) fn shared_view_lengths(shared_bytes: u64) -> Vec<u64> {
    SHARED_VIEWS
        .iter()
        .map(|(_, _, bytes)| shared_bytes.div_ceil(*bytes).max(1))
        .collect()
}

/// Group memory a pipeline reserves for `shared_bytes`: its largest view.
pub(crate) fn shared_footprint(shared_bytes: u64) -> u64 {
    SHARED_VIEWS
        .iter()
        .zip(shared_view_lengths(shared_bytes))
        .map(|((_, _, bytes), length)| bytes * length)
        .max()
        .expect("there are shared views")
}

/// The Vulkan device library (`vulkan_prelude.glsl`): element references,
/// conversions, rounded arithmetic, subgroup shuffles and fixed-order
/// reductions, packed dot products.
const PRELUDE: &str = include_str!("../vulkan_prelude.glsl");

/// Extensions every Vulkan source enables: the device floor's.
const EXTENSIONS: [&str; 21] = [
    "GL_GOOGLE_cpp_style_line_directive",
    "GL_EXT_buffer_reference",
    "GL_EXT_buffer_reference2",
    "GL_EXT_scalar_block_layout",
    "GL_EXT_shader_explicit_arithmetic_types",
    "GL_EXT_shader_16bit_storage",
    "GL_EXT_shader_8bit_storage",
    "GL_EXT_shared_memory_block",
    "GL_EXT_control_flow_attributes",
    "GL_EXT_integer_dot_product",
    "GL_EXT_spirv_intrinsics",
    "GL_KHR_memory_scope_semantics",
    "GL_KHR_shader_subgroup_basic",
    "GL_KHR_shader_subgroup_vote",
    "GL_KHR_shader_subgroup_arithmetic",
    "GL_KHR_shader_subgroup_ballot",
    "GL_KHR_shader_subgroup_shuffle",
    "GL_KHR_shader_subgroup_shuffle_relative",
    "GL_KHR_shader_subgroup_clustered",
    "GL_KHR_shader_subgroup_quad",
    "GL_EXT_shader_subgroup_extended_types_int8",
];

/// `#version`, the extensions, the device feature macros, the prelude, and
/// the push constants (the argument block's address and the device's tables
/// buffer's) with the tables buffer's layout (`seismic_native_library::VULKAN_TABLES_LAYOUT`).
pub(super) fn header(features: VulkanFeatures) -> String {
    let mut header = String::from("#version 460\n");
    let gated = [
        (
            features.float16,
            "GL_EXT_shader_subgroup_extended_types_float16",
        ),
        (features.matrix || features.matrix_hardware, "GL_KHR_cooperative_matrix"),
        (features.f32_atomic_add, "GL_EXT_shader_atomic_float"),
        (features.shared_int64_atomics, "GL_EXT_shader_atomic_int64"),
    ];
    for extension in EXTENSIONS
        .iter()
        .chain(gated.iter().filter(|(on, _)| *on).map(|(_, name)| name))
    {
        header.push_str(&format!("#extension {extension} : require\n"));
    }
    // Every floor device enables `vulkanMemoryModel` and
    // `vulkanMemoryModelDeviceScope` (`seismic_vulkan::device`). Opting into
    // the Vulkan memory model here makes `OpMemoryModel ... Vulkan` active for
    // every shader so `coherent` accesses emit `NonPrivatePointer` +
    // `MakePointerAvailable`/`MakePointerVisible` and device-scope barriers
    // flush/invalidate per-Shader-Array GL1 caches (e.g. RDNA2) rather than
    // bypassing L0 alone.
    header.push_str("#pragma use_vulkan_memory_model\n");
    header.push_str(&format!(
        "#define SEISMIC_SUBGROUP_LANES {}\n",
        features.subgroup_lanes
    ));
    for (name, on) in [
        ("FLOAT16", features.float16),
        ("MATRIX", features.matrix),
        ("MATRIX_HARDWARE", features.matrix_hardware),
        ("WIDE_ACCUMULATORS", features.wide_accumulators),
        ("MIXED_DOT", features.mixed_dot),
        ("F32_ATOMIC_ADD", features.f32_atomic_add),
        ("SHARED_INT64_ATOMICS", features.shared_int64_atomics),
        ("MAXIMAL_RECONVERGENCE", features.maximal_reconvergence),
    ] {
        header.push_str(&format!("#define SEISMIC_HAS_{name} {}\n", u8::from(on)));
    }
    header.push_str(PRELUDE);
    // Fixed for every program, ahead of the generated code that reads the
    // tables buffer (`conversion::render_lookups`).
    header.push_str(
        "layout(push_constant, scalar) uniform seismic_push_t { uint64_t seismic_arguments; uint64_t seismic_tables; };\n",
    );
    header.push_str(seismic_native_library::VULKAN_TABLES_LAYOUT);
    header
}

/// The argument block (buffer addresses, the scalar-result address, then
/// the words: there is no words buffer), read-only flags and workgroup size
/// of a source binding `bound`, each absent one's address 0
/// (`super::addresses`). The addresses of the buffers the launch only
/// reads, and the words, are read through the input block; those of the
/// address tables of ports it may write through, which it only reads,
/// through the address-table block; the rest through the argument block. So
/// formation knows which memory nothing in the launch writes, and that what
/// an address table holds points into its port's own bytes
/// (`seismic_vulkan::formation::INPUT_BLOCK`, `ADDRESS_TABLE_BLOCK`).
pub(super) fn tail(bound: &[super::BoundBuffer]) -> String {
    use super::BufferAccess;
    use seismic_vulkan::formation::{ADDRESS_TABLE_BLOCK, ARGUMENT_BLOCK, INPUT_BLOCK};
    let buffers = bound.len();
    let mut tail = format!("#define SEISMIC_BUFFER_SCALAR_RESULTS {buffers}\n");
    for block in [ARGUMENT_BLOCK, INPUT_BLOCK, ADDRESS_TABLE_BLOCK] {
        tail.push_str(&format!(
            "layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer {block} {{ uint64_t w[]; }};\n"
        ));
    }
    tail.push_str(&super::addresses(
        bound,
        |index| {
            let block = match bound[index].access {
                BufferAccess::ReadOnly => INPUT_BLOCK,
                BufferAccess::AddressTable => ADDRESS_TABLE_BLOCK,
                BufferAccess::Written => ARGUMENT_BLOCK,
            };
            format!("({block}(seismic_arguments).w[{index}])")
        },
        |_| "0ul".to_owned(),
    ));
    tail.push_str(&format!(
        "#define SEISMIC_SCALAR_RESULTS ({ARGUMENT_BLOCK}(seismic_arguments).w[{buffers}])\n\
         #define seismic_words ({INPUT_BLOCK}(seismic_arguments + {}ul).w)\n",
        (buffers + 1) * 8
    ));
    tail.push_str("#define SEISMIC_READONLY_(index) SEISMIC_READONLY_##index\n#define SEISMIC_READONLY(index) SEISMIC_READONLY_(index)\n");
    for (index, buffer) in bound.iter().enumerate() {
        let read_only = buffer.access == BufferAccess::ReadOnly;
        tail.push_str(&format!("#define SEISMIC_READONLY_{index} {read_only}\n"));
    }
    tail.push_str("layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;\n");
    tail
}

/// The group-memory views (`SHARED_VIEWS`), declared before the
/// representations and conversions, whose code reads them (a conversion's
/// `_SHARED` functions).
pub(super) fn shared_views() -> String {
    let mut views = String::new();
    for (ordinal, (name, ty, bytes)) in SHARED_VIEWS.iter().enumerate() {
        let lower = name.to_ascii_lowercase();
        views.push_str(&format!(
            "layout(constant_id = {}) const uint SEISMIC_SHARED_{name} = {}u;\nshared seismic_shared_{lower}_t {{ {ty} seismic_shared_{lower}[SEISMIC_SHARED_{name}]; }};\n",
            SHARED_VIEW_CONSTANT + ordinal,
            SHARED_DEFAULT_BYTES / bytes
        ));
    }
    views
}

/// The group-memory region the compiler sees before specialization: the
/// largest any floor device has (64 KiB), so constant indices into the
/// views compile. Pipelines always specialize the lengths to the launch's
/// `shared_bytes`; drivers allocate only the specialized size.
const SHARED_DEFAULT_BYTES: u64 = 64 << 10;

/// Calls the launch's kernel, which formation names with `SEISMIC_KERNEL`.
pub(super) const SUFFIX: &str = "\nvoid main() {\n    SEISMIC_KERNEL();\n}\n";

/// The prelude's correctly rounded helpers against the host oracle on the
/// first Vulkan GPU (§13.1 Numerics): `seismic_div_rn`, `seismic_sqrt_rn`,
/// `seismic_fma_rn` and the bf16 conversion over edge cases (zeros,
/// subnormals, extremes, infinities, NaN) and random operands.
#[cfg(all(test, not(target_os = "macos")))]
mod tests {
    use super::*;
    use crate::artifacts::ProgramStore;
    use crate::formation::ProgramFormer;
    use seismic_native_target::{ProgramEntry, ProgramSource};
    use seismic_vulkan::direct::{DirectBatch, DirectLaunch};
    use seismic_vulkan::toolchain::VulkanToolchain;

    const KERNEL: &str = "
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer words_t { uint64_t w[]; };
void numerics() {
    // The scalar-result slot carries the data buffer: [cases][count * 3 in][count * 4 out].
    const uint64_t base = words_t(seismic_arguments).w[0];
    const uint count = seismic_u32(base)[0].v;
    const uint i = gl_GlobalInvocationID.x;
    if (i >= count)
        return;
    seismic_u32 data = seismic_u32(base + 4ul);
    const float a = uintBitsToFloat(data[3u * i].v);
    const float b = uintBitsToFloat(data[3u * i + 1u].v);
    const float c = uintBitsToFloat(data[3u * i + 2u].v);
    const uint result = 3u * count + 4u * i;
    data[result].v = floatBitsToUint(seismic_div_rn(a, b));
    // |a| by its bits: a float `abs` would flush a subnormal where the
    // device flushes (NVIDIA).
    data[result + 1u].v = floatBitsToUint(seismic_sqrt_rn(uintBitsToFloat(floatBitsToUint(a) & 0x7fffffffu)));
    data[result + 2u].v = floatBitsToUint(seismic_fma_rn(a, b, c));
    data[result + 3u].v = uint(seismic_f32_to_bf16(a));
}
void main() {
    numerics();
}
";

    fn bf16(value: f32) -> u32 {
        let bits = value.to_bits();
        if value.is_nan() {
            return 0x7fff;
        }
        (bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16
    }

    fn same(expected: f32, actual: u32) -> bool {
        (expected.is_nan() && f32::from_bits(actual).is_nan()) || expected.to_bits() == actual
    }

    #[test]
    fn rounded_helpers_match_the_host_oracle() {
        let Some(description) = seismic_vulkan::discover().ok().and_then(|devices| {
            devices
                .into_iter()
                .find(|device| device.floor.is_ok() && device.info.is_gpu())
        }) else {
            eprintln!("no Vulkan GPU meets the floor");
            return;
        };
        let stores = crate::backends::vulkan::test_stores(&description.info);
        let own = stores.host.own();
        let device = seismic_vulkan::Device::open(description.info.uuid, stores, &Default::default()).expect("device opens");
        let features = VulkanFeatures {
            subgroup_lanes: device.formation().subgroup_lanes,
            float16: device.formation().float16,
            matrix: false,
            matrix_hardware: false,
            wide_accumulators: false,
            mixed_dot: false,
            f32_atomic_add: false,
            shared_int64_atomics: false,
            maximal_reconvergence: false,
            device: seismic_lang::device::UniversalGpuProperties::of(device.properties()),
        };
        let source = format!("{}{KERNEL}", header(features));
        let former = ProgramFormer::new(VulkanToolchain::new(device.clone()), ProgramStore::user());
        let source = ProgramSource {
            text: source,
            entries: vec![ProgramEntry {
                symbol: "numerics".into(),
                group_size: Some([64, 1, 1]),
                constants: Vec::new(),
            }],
        };
        let formed = former.form(std::slice::from_ref(&source)).expect("the numerics kernel forms");
        let (module, _) = formed[0].program(&source.entries[0]);

        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            3.0,
            0.1,
            1e-45,
            -1e-45,
            1.1754942e-38,
            1.1754944e-38,
            2.3509887e-38,
            3.4028235e38,
            -3.4028235e38,
            1e30,
            1e-30,
            7.0e-39,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.0000001,
            0.99999994,
            16777215.0,
            1.5e-44,
        ];
        let mut cases = Vec::new();
        for a in specials {
            for b in specials {
                cases.push((
                    a,
                    b,
                    specials[(a.to_bits() ^ b.to_bits()) as usize % specials.len()],
                ));
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        while cases.len() < 1 << 16 {
            let word = next();
            // Uniform bits, and values of moderate exponent (the fast path).
            let a = f32::from_bits(word as u32);
            let b = f32::from_bits((word >> 32) as u32);
            let c = f32::from_bits(next() as u32);
            cases.push((a, b, c));
            let scale = |value: f32, word: u64| {
                value.abs().max(1e-30).min(1e30) * if word & 1 == 0 { 1.0 } else { -1.0 }
            };
            cases.push((scale(a, word), scale(b, word >> 1), scale(c, word >> 2)));
        }
        let count = cases.len() as u32;
        let mut bytes = count.to_le_bytes().to_vec();
        for (a, b, c) in &cases {
            for value in [a, b, c] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        let total = bytes.len() + cases.len() * 16;
        let data = device.allocate(total as u64, 256, &own).expect("allocation");
        device.write(&data, 0, &bytes).expect("upload");
        let mut batch = DirectBatch::new(&device).expect("batch");
        batch
            .launch(&DirectLaunch {
                module,
                function: 0,
                buffers: &[],
                words: &[],
                scalar_results: Some((&data, 0)),
                groups: [u64::from(count.div_ceil(64)), 1, 1],
                grid: None,
            })
            .expect("launch");
        batch
            .commit()
            .and_then(|submission| submission.finish())
            .expect("run");
        let mut results = vec![0u8; cases.len() * 16];
        device
            .read(&data, bytes.len() as u64, &mut results)
            .expect("download");
        // Without `DenormPreserve 32` the driver's default applies (NVIDIA:
        // flush to zero, §7.3): `fma` with a subnormal operand or result is
        // then outside the oracle. The integer paths preserve subnormals.
        let flushes = !device.properties().denorm_preserve_32.holds();
        let subnormal = |value: f32| value.is_subnormal();
        let mut failures = Vec::new();
        for (index, (a, b, c)) in cases.iter().enumerate() {
            let fma_defined = !flushes
                || ![*a, *b, *c, a.mul_add(*b, *c), a * b]
                    .into_iter()
                    .any(subnormal);
            let word = |slot: usize| {
                let at = index * 16 + slot * 4;
                u32::from_le_bytes(results[at..at + 4].try_into().expect("four bytes"))
            };
            let checks = [
                ("div", same(a / b, word(0)), (a / b).to_bits(), word(0)),
                (
                    "sqrt",
                    same(a.abs().sqrt(), word(1)),
                    a.abs().sqrt().to_bits(),
                    word(1),
                ),
                (
                    "fma",
                    !fma_defined || same(a.mul_add(*b, *c), word(2)),
                    a.mul_add(*b, *c).to_bits(),
                    word(2),
                ),
                ("bf16", bf16(*a) == word(3), bf16(*a), word(3)),
            ];
            for (name, ok, expected, actual) in checks {
                if !ok {
                    failures.push(format!(
                        "{name}({:#010x}, {:#010x}, {:#010x}): expected {expected:#010x}, got {actual:#010x}",
                        a.to_bits(),
                        b.to_bits(),
                        c.to_bits()
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {} cases differ on {}:\n{}",
            failures.len(),
            cases.len(),
            device.info().name,
            failures
                .iter()
                .take(20)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    const HALVES: &str = "
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer words_t { uint64_t w[]; };
void halves() {
    // [count][count f32 in][count * 3 out]: the f16 of input i, the f32 of
    // half i & 0xffff, and the high half of seismic_unpack_f16x2 on a pair
    // combining (i & 0xffff) with ((i ^ 0x5a5au) & 0xffff).
    const uint64_t base = words_t(seismic_arguments).w[0];
    const uint count = seismic_u32(base)[0].v;
    const uint i = gl_GlobalInvocationID.x;
    if (i >= count)
        return;
    seismic_u32 data = seismic_u32(base + 4ul);
    const uint lo = i & 0xffffu;
    const uint hi = (i ^ 0x5a5au) & 0xffffu;
    const vec2 pair = seismic_unpack_f16x2(lo | (hi << 16));
    data[count + 3u * i].v = uint(seismic_f32_to_f16(uintBitsToFloat(data[i].v)));
    data[count + 3u * i + 1u].v = floatBitsToUint(seismic_f16_to_f32(uint16_t(lo)));
    data[count + 3u * i + 2u].v = floatBitsToUint(pair.x == seismic_f16_to_f32(uint16_t(lo)) || (isnan(pair.x) && isnan(seismic_f16_to_f32(uint16_t(lo)))) ? pair.y : uintBitsToFloat(0xdeadbeefu));
}
void main() {
    halves();
}
";

    /// Without fp16 arithmetic, the prelude's integer fp16 conversions equal
    /// the CPU library's over every half and over f32 values at, between and
    /// around every half.
    #[test]
    fn integer_f16_conversions_match_the_cpu_library() {
        use seismic_native_cpu::element::{f16_to_f32, f32_to_f16};
        let Some(description) = seismic_vulkan::discover().ok().and_then(|devices| {
            devices
                .into_iter()
                .find(|device| device.floor.is_ok() && device.info.is_gpu())
        }) else {
            eprintln!("no Vulkan GPU meets the floor");
            return;
        };
        let stores = crate::backends::vulkan::test_stores(&description.info);
        let own = stores.host.own();
        let device = seismic_vulkan::Device::open(description.info.uuid, stores, &Default::default()).expect("device opens");
        let features = VulkanFeatures {
            subgroup_lanes: device.formation().subgroup_lanes,
            float16: false,
            matrix: false,
            matrix_hardware: false,
            wide_accumulators: false,
            mixed_dot: false,
            f32_atomic_add: false,
            shared_int64_atomics: false,
            maximal_reconvergence: false,
            device: seismic_lang::device::UniversalGpuProperties::of(device.properties()),
        };
        let source = format!("{}{HALVES}", header(features));
        let former = ProgramFormer::new(VulkanToolchain::new(device.clone()), ProgramStore::user());
        let source = ProgramSource {
            text: source,
            entries: vec![ProgramEntry {
                symbol: "halves".into(),
                group_size: Some([64, 1, 1]),
                constants: Vec::new(),
            }],
        };
        let formed = former.form(std::slice::from_ref(&source)).expect("the conversion kernel forms");
        let (module, _) = formed[0].program(&source.entries[0]);

        let mut inputs = Vec::new();
        for half in 0..=u16::MAX {
            let value = f16_to_f32(half);
            let bits = value.to_bits();
            // The half, its f32 neighbors, and the point halfway to the next
            // half up in magnitude (a tie) with its neighbors.
            let next = f16_to_f32(half.wrapping_add(1) & 0x7fff | half & 0x8000).to_bits();
            let middle = bits / 2 + next / 2 + (bits & next & 1);
            for candidate in [
                bits,
                bits.wrapping_add(1),
                bits.wrapping_sub(1),
                middle,
                middle + 1,
                middle.wrapping_sub(1),
            ] {
                inputs.push(candidate);
            }
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        while inputs.len() % 65536 != 0 || inputs.len() < 1 << 19 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            inputs.push(state as u32);
        }
        let count = inputs.len() as u32;
        let mut bytes = count.to_le_bytes().to_vec();
        for input in &inputs {
            bytes.extend_from_slice(&input.to_le_bytes());
        }
        let total = bytes.len() + inputs.len() * 12;
        let data = device.allocate(total as u64, 256, &own).expect("allocation");
        device.write(&data, 0, &bytes).expect("upload");
        let mut batch = DirectBatch::new(&device).expect("batch");
        batch
            .launch(&DirectLaunch {
                module,
                function: 0,
                buffers: &[],
                words: &[],
                scalar_results: Some((&data, 0)),
                groups: [u64::from(count.div_ceil(64)), 1, 1],
                grid: None,
            })
            .expect("launch");
        batch
            .commit()
            .and_then(|submission| submission.finish())
            .expect("run");
        let mut results = vec![0u8; inputs.len() * 12];
        device
            .read(&data, bytes.len() as u64, &mut results)
            .expect("download");
        let word = |at: usize| {
            u32::from_le_bytes(results[4 * at..4 * at + 4].try_into().expect("four bytes"))
        };
        let mut failures = Vec::new();
        for (index, input) in inputs.iter().enumerate() {
            let expected = u32::from(f32_to_f16(f32::from_bits(*input)));
            if word(3 * index) != expected {
                failures.push(format!(
                    "f32_to_f16({input:#010x}): expected {expected:#06x}, got {:#06x}",
                    word(3 * index)
                ));
            }
            let half = (index & 0xffff) as u16;
            let expected = f16_to_f32(half).to_bits();
            if word(3 * index + 1) != expected {
                failures.push(format!(
                    "f16_to_f32({half:#06x}): expected {expected:#010x}, got {:#010x}",
                    word(3 * index + 1)
                ));
            }
            let hi = ((index ^ 0x5a5a) & 0xffff) as u16;
            let expected_hi = f16_to_f32(hi).to_bits();
            if word(3 * index + 2) != expected_hi {
                failures.push(format!(
                    "unpack_f16x2_hi({hi:#06x}): expected {expected_hi:#010x}, got {:#010x}",
                    word(3 * index + 2)
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {} conversions differ on {}:\n{}",
            failures.len(),
            2 * inputs.len(),
            device.info().name,
            failures
                .iter()
                .take(20)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}
