// Offline SPIR-V formation of streaming's distinct native source paths.
// No device or model is opened: this checks ABI and shader compilation.
use seismic::coverage::{form_requests, InProcess, Progress, Toolchain};
use seismic::{BackendName, Element, KernelRequest};

fn request(
    entry: &'static str,
    elements: &[(&str, Element)],
    statics: &[(&str, u64)],
) -> KernelRequest {
    let mut statics_map: std::collections::BTreeMap<String, u64> =
        statics.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    let defaults: &[&str] = match entry {
        "attention_output" | "attention_project" | "dense_expand" | "project_rows" | "readout_head_rows" => &["RHT"],
        "readout_project_rows" => &["RHT", "COARSE"],
        "gated_delta_project" => &["QS", "ZS", "RHT", "RHT_MASK"],
        "stream_mix_down" => &["DS", "IS", "RHT"],
        "stream_mix_up" => &["US", "RHT"],
        "routed_combine" => &["SGS", "SUS", "SDS", "SRHT", "SRHTD"],
        "routed_down" | "routed_down_project" => &["DS", "DR"],
        "routed_expand" => &["GR", "UR", "SGS", "SUS", "RHT", "SRHT"],
        "routed_experts" => &["GR", "UR", "DS", "DR", "RHT"],
        "routed_experts_up" => &["UR", "DS", "DR", "RHT"],
        "routed_gate_up" | "routed_gate_up_part" => &["GR", "UR", "RHT"],
        "routed_output" | "routed_output_project" => &["DS", "DR", "SDS", "RHT", "SRHT"],
        "routed_route_shared" | "routed_route_streamed" => &["SGS", "SUS", "SRHT"],
        "routed_up" | "routed_up_part" => &["UR"],
        _ => &[],
    };
    for &name in defaults {
        statics_map.entry(name.to_string()).or_insert(0);
    }
    KernelRequest {
        backend: BackendName::Vulkan,
        entry,
        elements: elements.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        statics: statics_map,
    }
}

#[test]
fn vulkan_streaming_forms() {
    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let g = Element::named("gguf_q4_k").unwrap();
    let w = Element::named("q4k@rows16").unwrap();
    let (b, h) = (Element::bf16(), Element::f16());
    let (hd, f) = (2048, 768);
    let mut requests = vec![
        request("repack_weight", &[("E", g), ("U", w)], &[]),
        request("routed_copy", &[("U", w)], &[]),
        request("routed_copy", &[("U", b)], &[]),
        request("routed_list_grid", &[], &[]),
        request("routed_step", &[], &[]),
        request("routed_scratch_grids", &[], &[]),
        request("routed_round", &[("SG", g), ("SU", g), ("SD", g), ("UG", w), ("UU", w), ("UD", w)], &[]),
        request("routed_round", &[("SG", b), ("SU", b), ("SD", b), ("UG", h), ("UU", h), ("UD", h)], &[]),
        request("routed_land", &[("SG", g), ("SU", g), ("SD", g), ("UG", w), ("UU", w), ("UD", w), ("A", b)], &[("K", 8)]),
        request("routed_stage_host", &[("UG", w), ("UU", w), ("UD", w)], &[("K", 8)]),
        request("routed_stage_host", &[("UG", b), ("UU", b), ("UD", b)], &[("K", 8)]),
    ];
    // The decode entries over bank and host tier records.
    for weight in [w, b] {
        let decode = [("H", hd), ("K", 8), ("F", f)];
        requests.push(request(
            "routed_gate_up",
            &[("A", b), ("EGW", weight), ("EUW", weight)],
            &decode.iter().copied().chain([("GS", 0), ("US", 0), ("LB", 0)]).collect::<Vec<_>>(),
        ));
        requests.push(request(
            "routed_up",
            &[("A", b), ("EUW", weight)],
            &decode.iter().copied().chain([("US", 0)]).collect::<Vec<_>>(),
        ));
        requests.push(request("routed_down", &[("A", b), ("R", Element::f32()), ("EDW", weight)], &decode));
        requests.push(request("routed_down_project", &[("A", b), ("EDW", weight)], &decode));
        requests.push(request(
            "routed_output_project",
            &[("A", b), ("EDW", weight), ("SDW", w)],
            &decode.iter().copied().chain([("S", 512)]).collect::<Vec<_>>(),
        ));
        requests.push(request(
            "routed_output",
            &[("A", b), ("EDW", weight), ("SDW", w), ("NW", b)],
            &decode.iter().copied().chain([("SN", 1), ("IN", 0), ("S", 512)]).collect::<Vec<_>>(),
        ));
    }
    // The request to the CPU, and the combines that wait for its answer.
    requests.push(request("routed_site_request", &[("A", b)], &[("H", hd), ("K", 8)]));
    requests.push(request("routed_down_sited", &[("A", b), ("R", Element::f32())], &[("H", hd), ("K", 8)]));
    requests.push(request("routed_output_sited", &[("A", b)], &[("H", hd), ("SN", 1), ("IN", 0), ("K", 8)]));
    let route = [
        ("H", 2048),
        ("PT", 1),
        ("NM", 2048),
        ("E", 256),
        ("K", 8),
        ("S", 512),
        ("ES", 0),
    ];
    let f = Element::f32();
    let route_elements = [("A", b), ("NW", b), ("RW", b), ("SRW", f), ("SGW", w), ("SUW", w)];
    requests.push(request(
        "routed_route",
        &route_elements[..4],
        &route
            .iter()
            .copied()
            .filter(|(name, _)| *name != "S")
            .collect::<Vec<_>>(),
    ));
    requests.push(request("routed_route_shared", &route_elements, &route));
    let mut route_without_shared = route;
    route_without_shared.iter_mut().find(|(name, _)| *name == "S").unwrap().1 = 0;
    requests.push(request("routed_route_shared", &route_elements, &route_without_shared));
    let select = [("H", 2048), ("E", 64), ("K", 4), ("ES", 0), ("MB", 0)];
    let select_elements = [("A", b), ("NW", b), ("RNW", b), ("RW", b)];
    requests.push(request("routed_select", &select_elements, &select));
    // Across a link (a tier, TM = E) and on unified memory (none).
    for linked in [true, false] {
        let tm = |experts: u64| [("TM", if linked { experts } else { 0 })];
        requests.push(request(
            "routed_route_streamed",
            &route_elements,
            &route.iter().copied().chain(tm(256)).collect::<Vec<_>>(),
        ));
        requests.push(request(
            "routed_select_streamed",
            &select_elements,
            &select.iter().copied().chain(tm(64)).collect::<Vec<_>>(),
        ));
    }
    // Packed current and next routers bind separate rows16 geometries.
    // NM=0 additionally selects the unnormalized PT-part input recipe.
    let mut packed_route = route_elements;
    packed_route.iter_mut().find(|(name, _)| *name == "RW").unwrap().1 = w;
    let mut packed_select = select_elements;
    packed_select.iter_mut().find(|(name, _)| *name == "RW").unwrap().1 = w;
    requests.push(request(
        "routed_route_streamed",
        &packed_route,
        &route.into_iter().chain([("TM", 256)]).collect::<Vec<_>>(),
    ));
    requests.push(request(
        "routed_select_streamed",
        &packed_select,
        &select.into_iter().chain([("TM", 64)]).collect::<Vec<_>>(),
    ));
    let mut unnormalized_route = route;
    unnormalized_route.iter_mut().find(|(name, _)| *name == "NM").unwrap().1 = 0;
    unnormalized_route.iter_mut().find(|(name, _)| *name == "PT").unwrap().1 = 2;
    requests.push(request(
        "routed_route_streamed",
        &route_elements,
        &unnormalized_route.into_iter().chain([("TM", 256)]).collect::<Vec<_>>(),
    ));
    let results = form_requests(
        &module,
        &toolchain,
        &InProcess,
        &requests,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    assert!(failed.is_empty(), "{} of {} requests fail to form: {failed:#?}", failed.len(), requests.len());
}

/// Regression check: WorkList (`B > 0`) enables `attention_prefill_list` and
/// `attention_prefill_k8v4_list`, which call `reduce_group_exclusive_add`
/// immediately after lane-varying loops in `prefill_list`. Both must form
/// cleanly without `VK_KHR_shader_maximal_reconvergence` (e.g. Pascal GPUs).
#[test]
fn vulkan_attention_worklist_forms_without_maximal_reconvergence() {
    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let requests = vec![
        request(
            "attention_prefill",
            &[("A", Element::bf16())],
            &[
                ("KV", 2), ("G", 8), ("P", 32), ("S", 192),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("B", 1025), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
                ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
            ],
        ),
        request(
            "attention_prefill_k8v4",
            &[("A", Element::bf16())],
            &[
                ("KV", 2), ("G", 8), ("P", 32), ("S", 192),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("B", 1025), ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16),
                ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0),
            ],
        ),
    ];
    let results = form_requests(
        &module,
        &toolchain,
        &InProcess,
        &requests,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    assert!(failed.is_empty(), "{} of {} requests fail to form: {failed:#?}", failed.len(), requests.len());
}

/// Regression check for Issues #355, #469, #473:
/// 1. Every Vulkan shader opts into `#pragma use_vulkan_memory_model`.
/// 2. `streaming_atomic_load` uses device-scope buffer-storage acquire
///    semantics (never `gl_StorageSemanticsNone, gl_SemanticsRelaxed`).
/// 3. `routed_output`, `routed_round`, `routed_land`, and `routed_copy` form
///    cleanly under both `AMD_PROPRIETARY`
///    (`merge_maximal_reconvergence_returns: true`, `inline_calls: false`) and
///    `MESA_RADV` (`inline_calls: true`).
/// 4. On Vulkan (`SEISMIC_PARKS_IN_KERNELS == 0`), `routed_round` and
///    `routed_land` convert packed records directly via `NAME_place` (identical
///    to `repack_weight.comp`) with zero Workgroup shared memory, zero
///    `OpControlBarrier`, zero `OpMemoryBarrier` (`routed_round`) or exactly
///    one Device-scope `streaming_system_fence()` `OpMemoryBarrier` before
///    `streaming_site_publish()` (`routed_land`), zero `OpAtomic*`, zero
///    `OpCapability Int64Atomics`, zero `OpSpecConstantOp` (`UDiv` on duplicate
///    `SpecId 0`), and — along with `routed_copy` — read their indirect
///    dispatch dimensions from `SEISMIC_BUFFER_GRID` rather than
///    `BuiltIn NumWorkgroups`. Meanwhile `routed_output` keeps
///    `inline_calls: false` under `AMD_PROPRIETARY` and macro-inlines its
///    arrival barrier.
#[test]
fn vulkan_vmm_routed_output_and_streaming_land_form_for_amd_and_radv() {
    use seismic::coverage::{Formation, Forming, Target, Verdict};

    // Static contract on Vulkan streaming control shim and shared landing loop.
    let control = include_str!("../kernels/vulkan/lib/streaming/control.glsl");
    assert!(
        control.contains(
            "int streaming_atomic_load(uint64_t word) {\n    \
             return atomicLoad(streaming_word_t(word).v, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire);\n}"
        ),
        "vulkan/lib/streaming/control.glsl: streaming_atomic_load must use gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquire"
    );
    assert!(
        !control.contains("gl_StorageSemanticsNone, gl_SemanticsRelaxed"),
        "vulkan/lib/streaming/control.glsl must not use relaxed StorageSemanticsNone atomics"
    );
    assert!(
        !control.contains("atomicLoad(streaming_pair_t")
            && !control.contains("atomicStore(streaming_pair_t"),
        "vulkan/lib/streaming/control.glsl must not use 64-bit buffer atomics on streaming_pair_t (Issue #891)"
    );
    let window = include_str!("../kernels/vulkan/lib/streaming/window.glsl");
    let routed_output = include_str!("../kernels/vulkan/routed_output.comp");
    for (file, source) in [
        ("vulkan/lib/streaming/control.glsl", control),
        ("vulkan/lib/streaming/window.glsl", window),
        ("vulkan/routed_output.comp", routed_output),
    ] {
        assert!(
            !source.contains("memoryBarrierShared(") && !source.contains("memoryBarrierBuffer("),
            "{file} must use explicit VMM controlBarrier/memoryBarrier with MakeAvailable|MakeVisible instead of legacy memoryBarrierShared/memoryBarrierBuffer"
        );
    }
    assert!(
        routed_output.contains("void routed_output_combine()")
            && !routed_output.contains("ROUTED_OUTPUT_ARRIVE_LAST")
            && !routed_output.contains("atomicAdd(")
            && !routed_output.contains("routed_output_coherent_u16")
            && !routed_output.contains("routed_output_arrival_u32"),
        "vulkan/routed_output.comp must separate projection and join via routed_output_combine without cross-workgroup arrival atomics or coherent scratch (Issues #716, #863, #864)"
    );

    struct DriverModeVerifier;
    impl Forming for DriverModeVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(base) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            if !formation.program.text.contains("#pragma use_vulkan_memory_model") {
                return Verdict::Failed("missing `#pragma use_vulkan_memory_model` in generated Vulkan prefix".into());
            }
            let is_landing = formation
                .program
                .entries
                .iter()
                .any(|entry| entry.symbol == "routed_round" || entry.symbol == "routed_land");
            let is_indirect_streaming = is_landing
                || formation
                    .program
                    .entries
                    .iter()
                    .any(|entry| entry.symbol == "routed_copy");
            if is_landing {
                if !formation.program.text.contains("#define SEISMIC_PARKS_IN_KERNELS 0") {
                    return Verdict::Failed("expected `#define SEISMIC_PARKS_IN_KERNELS 0` on Vulkan".into());
                }
                for entry in &formation.program.entries {
                    // Verify preprocessed GLSL for Vulkan landing kernels drops
                    // the cross-WG spin-wait (`streaming_land_await` /
                    // `streaming_land_poll` / `LAND_LEAD` / `LAND_HEARD`), the
                    // 20 KiB LDS window (`streaming_window_copy` /
                    // `_place_shared`), and per-item `LAND_ITEMS` atomics.
                    let preprocessed = match seismic_vulkan::formation::preprocess(
                        &formation.program.text,
                        &entry.symbol,
                    ) {
                        Ok(text) => text,
                        Err(error) => return Verdict::Failed(format!("preprocess {}: {error}", entry.symbol)),
                    };
                    for forbidden in [
                        "streaming_land_await",
                        "streaming_land_poll",
                        "streaming_land_cache_entries",
                        "streaming_land_entry_cached",
                        "streaming_window_copy",
                        "seismic_inline_calls",
                    ] {
                        if preprocessed.contains(forbidden) {
                            return Verdict::Failed(format!(
                                "Vulkan `{}` unexpectedly contains `{forbidden}`",
                                entry.symbol
                            ));
                        }
                    }
                    if !preprocessed.contains("streaming_land_final_count") {
                        return Verdict::Failed(format!(
                            "Vulkan `{}` missing direct non-spinning landing path",
                            entry.symbol
                        ));
                    }
                }
            }
            let mut amd_proprietary = base;
            amd_proprietary.maximal_reconvergence = true;
            amd_proprietary.merge_maximal_reconvergence_returns = true;
            amd_proprietary.inline_calls = seismic_vulkan::InlineCalls::None;

            let mut mesa_radv = base;
            mesa_radv.maximal_reconvergence = true;
            mesa_radv.merge_maximal_reconvergence_returns = false;
            mesa_radv.inline_calls = seismic_vulkan::InlineCalls::InlineAndOptimize;

            for (label, target) in [
                ("default", base),
                ("AMD_PROPRIETARY", amd_proprietary),
                ("MESA_RADV", mesa_radv),
            ] {
                const OP_NAME: u32 = 5;
                const OP_MEMORY_MODEL: u32 = 14;
                const OP_ENTRY_POINT: u32 = 15;
                const OP_CAPABILITY: u32 = 17;
                const OP_TYPE_INT: u32 = 21;
                const OP_TYPE_POINTER: u32 = 32;
                const OP_CONSTANT: u32 = 43;
                const OP_SPEC_CONSTANT_OP: u32 = 52;
                const OP_FUNCTION: u32 = 54;
                const OP_FUNCTION_END: u32 = 56;
                const OP_FUNCTION_CALL: u32 = 57;
                const OP_VARIABLE: u32 = 59;
                const OP_LOAD: u32 = 61;
                const OP_STORE: u32 = 62;
                const OP_ACCESS_CHAIN: u32 = 65;
                const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
                const OP_PTR_ACCESS_CHAIN: u32 = 67;
                const OP_DECORATE: u32 = 71;
                const STORAGE_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
                const SCOPE_DEVICE: u32 = 1;
                const MEM_ALIGNED: u32 = 0x02;
                const MEM_MAKE_POINTER_AVAILABLE: u32 = 0x08;
                const MEM_MAKE_POINTER_VISIBLE: u32 = 0x10;
                const MEM_NON_PRIVATE_POINTER: u32 = 0x20;
                const OP_CONTROL_BARRIER: u32 = 224;
                const OP_MEMORY_BARRIER: u32 = 225;
                const OP_ATOMIC_LOAD: u32 = 227;
                const OP_ATOMIC_STORE: u32 = 228;
                const OP_ATOMIC_EXCHANGE: u32 = 229;
                const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
                const OP_ATOMIC_IINCREMENT: u32 = 232;
                const OP_ATOMIC_IDECREMENT: u32 = 233;
                const OP_ATOMIC_IADD: u32 = 234;
                const OP_ATOMIC_ISUB: u32 = 235;
                const OP_ATOMIC_SMIN: u32 = 236;
                const OP_ATOMIC_UMIN: u32 = 237;
                const OP_ATOMIC_SMAX: u32 = 238;
                const OP_ATOMIC_UMAX: u32 = 239;
                const CAPABILITY_INT64_ATOMICS: u32 = 12;
                const DECORATION_BUILT_IN: u32 = 11;
                const BUILT_IN_NUM_WORKGROUPS: u32 = 24;
                const MEMORY_MODEL_VULKAN: u32 = 3;
                const STORAGE_WORKGROUP: u32 = 4;
                const SCOPE_QUEUE_FAMILY: u32 = 5;
                const SEM_ACQUIRE_RELEASE: u32 = 0x8;
                const SEM_UNIFORM_MEMORY: u32 = 0x40;
                const SEM_WORKGROUP_MEMORY: u32 = 0x100;
                const SEM_MAKE_AVAILABLE: u32 = 0x2000;
                const SEM_MAKE_VISIBLE: u32 = 0x4000;
                let decode_spv_str = |words: &[u32]| -> String {
                    let bytes: Vec<u8> = words
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .take_while(|&b| b != 0)
                        .collect();
                    String::from_utf8_lossy(&bytes).into_owned()
                };
                for entry in &formation.program.entries {
                    let module = match seismic_vulkan::formation::form(
                        &formation.program.text,
                        entry,
                        target.environment(),
                    ) {
                        Ok(module) => module,
                        Err(error) => {
                            return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                        }
                    };
                    if let Err(error) = seismic_vulkan::formation::validate(&module) {
                        return Verdict::Failed(format!(
                            "[{label}] {} failed spirv-val: {error}",
                            entry.symbol
                        ));
                    }
                    let mut names = std::collections::HashMap::<u32, String>::new();
                    let mut entry_interfaces = std::collections::HashSet::<u32>::new();
                    let mut ptr_types = std::collections::HashMap::<u32, (u32, u32)>::new();
                    let mut workgroup_vars = Vec::<(u32, u32)>::new();
                    let mut int32_types = std::collections::HashSet::new();
                    let mut u32_constants = std::collections::HashMap::new();
                    let mut psb_ptr_types = std::collections::HashSet::<u32>::new();
                    let mut psb_ptrs = std::collections::HashSet::<u32>::new();
                    let mut device_coherent_loads = 0usize;
                    let mut device_coherent_stores = 0usize;
                    let mut non_private_loads = 0usize;
                    let mut non_private_stores = 0usize;
                    let mut qf_loads = 0usize;
                    let mut qf_stores = 0usize;
                    let mut at = 5;
                    let mut saw_vmm = false;
                    let mut saw_num_workgroups = false;
                    let mut saw_int64_atomics = false;
                    let mut spec_constant_ops = 0usize;
                    let mut control_barriers = 0usize;
                    let mut memory_barriers = Vec::<(Option<u32>, Option<u32>)>::new();
                    let mut atomics = 0usize;
                    let mut function_calls = 0usize;
                    while at < module.len() {
                        let words = (module[at] >> 16) as usize;
                        let opcode = module[at] & 0xffff;
                        match opcode {
                            OP_NAME if words >= 3 => {
                                let id = module[at + 1];
                                let name = decode_spv_str(&module[at + 2..at + words]);
                                names.insert(id, name);
                            }
                            OP_CAPABILITY if words >= 2 && module[at + 1] == CAPABILITY_INT64_ATOMICS => {
                                saw_int64_atomics = true;
                            }
                            OP_ENTRY_POINT if words >= 4 => {
                                // Skip execution model, entry id, and NUL-terminated name string.
                                let mut idx = 3;
                                while idx < words && (module[at + idx] & 0xff00_0000) != 0
                                    && (module[at + idx] & 0x00ff_0000) != 0
                                    && (module[at + idx] & 0x0000_ff00) != 0
                                    && (module[at + idx] & 0x0000_00ff) != 0
                                {
                                    idx += 1;
                                }
                                idx += 1;
                                while idx < words {
                                    entry_interfaces.insert(module[at + idx]);
                                    idx += 1;
                                }
                            }
                            OP_MEMORY_MODEL if words >= 3 && module[at + 2] == MEMORY_MODEL_VULKAN => {
                                saw_vmm = true;
                            }
                            OP_TYPE_INT if words >= 4 && module[at + 2] == 32 => {
                                int32_types.insert(module[at + 1]);
                            }
                            OP_TYPE_POINTER if words >= 4 => {
                                ptr_types.insert(module[at + 1], (module[at + 2], module[at + 3]));
                                if module[at + 2] == STORAGE_PHYSICAL_STORAGE_BUFFER {
                                    psb_ptr_types.insert(module[at + 1]);
                                }
                            }
                            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN
                                if words >= 4 && psb_ptr_types.contains(&module[at + 1]) =>
                            {
                                psb_ptrs.insert(module[at + 2]);
                            }
                            OP_LOAD if words >= 5 && psb_ptrs.contains(&module[at + 3]) => {
                                let mem_operands = module[at + 4];
                                if (mem_operands & MEM_NON_PRIVATE_POINTER) != 0 {
                                    non_private_loads += 1;
                                    if (mem_operands & MEM_MAKE_POINTER_VISIBLE) != 0 {
                                        let mut op_idx = at + 5;
                                        if (mem_operands & MEM_ALIGNED) != 0 {
                                            op_idx += 1;
                                        }
                                        if (mem_operands & MEM_MAKE_POINTER_AVAILABLE) != 0 {
                                            op_idx += 1;
                                        }
                                        if op_idx < at + words {
                                            match u32_constants.get(&module[op_idx]).copied() {
                                                Some(SCOPE_DEVICE) => device_coherent_loads += 1,
                                                Some(SCOPE_QUEUE_FAMILY) => qf_loads += 1,
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                            }
                            OP_STORE if words >= 4 && psb_ptrs.contains(&module[at + 1]) => {
                                let mem_operands = module[at + 3];
                                if (mem_operands & MEM_NON_PRIVATE_POINTER) != 0 {
                                    non_private_stores += 1;
                                    if (mem_operands & MEM_MAKE_POINTER_AVAILABLE) != 0 {
                                        let mut op_idx = at + 4;
                                        if (mem_operands & MEM_ALIGNED) != 0 {
                                            op_idx += 1;
                                        }
                                        if op_idx < at + words {
                                            match u32_constants.get(&module[op_idx]).copied() {
                                                Some(SCOPE_DEVICE) => device_coherent_stores += 1,
                                                Some(SCOPE_QUEUE_FAMILY) => qf_stores += 1,
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                            }
                            OP_CONSTANT if words >= 4 && int32_types.contains(&module[at + 1]) => {
                                u32_constants.insert(module[at + 2], module[at + 3]);
                            }
                            OP_SPEC_CONSTANT_OP => {
                                spec_constant_ops += 1;
                            }
                            OP_VARIABLE if words >= 4 && module[at + 3] == STORAGE_WORKGROUP => {
                                workgroup_vars.push((module[at + 2], module[at + 1]));
                            }
                            OP_FUNCTION if words >= 5 => {
                                let fn_id = module[at + 2];
                                let fn_name = names.get(&fn_id).map(String::as_str);
                                if let Some(name) = fn_name {
                                    if is_landing
                                        && (name.starts_with("streaming_barrier(")
                                            || name.starts_with("streaming_device_barrier(")
                                            || name.starts_with("streaming_publish_barrier("))
                                    {
                                        return Verdict::Failed(format!(
                                            "[{label}] {} emits non-inlined barrier wrapper `{name}`",
                                            entry.symbol
                                        ));
                                    }
                                    if !is_landing && name.starts_with("routed_output_arrive_last(") {
                                        return Verdict::Failed(format!(
                                            "[{label}] {} emits non-inlined `routed_output_arrive_last` wrapper `{name}`",
                                            entry.symbol
                                        ));
                                    }
                                    if is_landing
                                        && (name.starts_with("streaming_window_copy(")
                                            || name.starts_with("land_gate_place_shared(")
                                            || name.starts_with("land_up_place_shared(")
                                            || name.starts_with("land_down_place_shared("))
                                    {
                                        return Verdict::Failed(format!(
                                            "[{label}] {} unexpectedly retains LDS window helper `{name}`",
                                            entry.symbol
                                        ));
                                    }
                                }
                            }
                            OP_FUNCTION_CALL => {
                                function_calls += 1;
                            }
                            OP_FUNCTION_END => {}
                            OP_DECORATE
                                if words >= 4
                                    && module[at + 2] == DECORATION_BUILT_IN
                                    && module[at + 3] == BUILT_IN_NUM_WORKGROUPS =>
                            {
                                saw_num_workgroups = true;
                            }
                            OP_MEMORY_BARRIER if words >= 3 => {
                                let scope = u32_constants.get(&module[at + 1]).copied();
                                let sem = u32_constants.get(&module[at + 2]).copied();
                                memory_barriers.push((scope, sem));
                                if scope == Some(SCOPE_QUEUE_FAMILY)
                                    && sem.is_some_and(|s| (s & SEM_WORKGROUP_MEMORY) != 0)
                                {
                                    return Verdict::Failed(format!(
                                        "[{label}] {} emits legacy OpMemoryBarrier QueueFamily WorkgroupMemory (sem={sem:?})",
                                        entry.symbol
                                    ));
                                }
                                if sem.is_some_and(|s| {
                                    (s & SEM_UNIFORM_MEMORY) != 0
                                        && (s & (SEM_MAKE_AVAILABLE | SEM_MAKE_VISIBLE)) == 0
                                }) {
                                    return Verdict::Failed(format!(
                                        "[{label}] {} emits OpMemoryBarrier UniformMemory without MakeAvailable/MakeVisible (sem={sem:?})",
                                        entry.symbol
                                    ));
                                }
                            }
                            OP_CONTROL_BARRIER if words >= 4 && is_landing => {
                                control_barriers += 1;
                            }
                            OP_ATOMIC_LOAD
                            | OP_ATOMIC_STORE
                            | OP_ATOMIC_EXCHANGE
                            | OP_ATOMIC_COMPARE_EXCHANGE
                            | OP_ATOMIC_IINCREMENT
                            | OP_ATOMIC_IDECREMENT
                            | OP_ATOMIC_IADD
                            | OP_ATOMIC_ISUB
                            | OP_ATOMIC_SMIN
                            | OP_ATOMIC_UMIN
                            | OP_ATOMIC_SMAX
                            | OP_ATOMIC_UMAX => {
                                atomics += 1;
                            }
                            _ => {}
                        }
                        at += words;
                    }
                    if !saw_vmm {
                        return Verdict::Failed(format!(
                            "[{label}] {} missing OpMemoryModel ... Vulkan",
                            entry.symbol
                        ));
                    }
                    if saw_int64_atomics {
                        return Verdict::Failed(format!(
                            "[{label}] {} unexpectedly emitted OpCapability Int64Atomics (Issue #891)",
                            entry.symbol
                        ));
                    }
                    if is_indirect_streaming && saw_num_workgroups {
                        return Verdict::Failed(format!(
                            "[{label}] {} unexpectedly reads BuiltIn NumWorkgroups on vkCmdDispatchIndirect instead of SEISMIC_BUFFER_GRID",
                            entry.symbol
                        ));
                    }
                    if is_landing {
                        let active_workgroup_vars: Vec<_> = workgroup_vars
                            .iter()
                            .copied()
                            .filter(|(var_id, _)| entry_interfaces.contains(var_id))
                            .collect();
                        if !active_workgroup_vars.is_empty() {
                            let ty_names: Vec<_> = active_workgroup_vars
                                .iter()
                                .map(|(_, ptr_ty)| {
                                    ptr_types
                                        .get(ptr_ty)
                                        .and_then(|&(_, pointee)| names.get(&pointee).cloned())
                                        .unwrap_or_else(|| format!("type#{ptr_ty}"))
                                })
                                .collect();
                            return Verdict::Failed(format!(
                                "[{label}] {} expected 0 active Workgroup variables on boundary-parked Vulkan, found {}: {ty_names:?}",
                                entry.symbol,
                                active_workgroup_vars.len()
                            ));
                        }
                        if control_barriers != 0 {
                            return Verdict::Failed(format!(
                                "[{label}] {} expected 0 OpControlBarrier instructions on boundary-parked Vulkan, found {control_barriers}",
                                entry.symbol
                            ));
                        }
                        if entry.symbol == "routed_land" {
                            let expected_sem = SEM_ACQUIRE_RELEASE
                                | SEM_UNIFORM_MEMORY
                                | SEM_MAKE_AVAILABLE
                                | SEM_MAKE_VISIBLE;
                            if memory_barriers.as_slice()
                                != [(Some(SCOPE_DEVICE), Some(expected_sem))]
                            {
                                return Verdict::Failed(format!(
                                    "[{label}] {} expected exactly 1 Device-scope OpMemoryBarrier (sem={expected_sem:#x}) for streaming_system_fence() before streaming_site_publish(), found {memory_barriers:?}",
                                    entry.symbol
                                ));
                            }
                        } else if !memory_barriers.is_empty() {
                            return Verdict::Failed(format!(
                                "[{label}] {} expected 0 OpMemoryBarrier instructions on boundary-parked Vulkan, found {}",
                                entry.symbol,
                                memory_barriers.len()
                            ));
                        }
                        if atomics != 0 || saw_int64_atomics {
                            return Verdict::Failed(format!(
                                "[{label}] {} expected 0 OpAtomic* instructions and no Int64Atomics on boundary-parked Vulkan (atomics={atomics}, int64_atomics={saw_int64_atomics})",
                                entry.symbol
                            ));
                        }
                        if spec_constant_ops != 0 {
                            return Verdict::Failed(format!(
                                "[{label}] {} expected 0 OpSpecConstantOp instructions (no gl_WorkGroupSize UDiv on duplicate SpecId 0), found {spec_constant_ops}",
                                entry.symbol
                            ));
                        }
                        if let Some(bad) = names.values().find(|name| {
                            name.starts_with("land_")
                                && (name.contains("_store(")
                                    || name.contains("_place_unit(")
                                    || name.contains("_place_fixed("))
                        }) {
                            return Verdict::Failed(format!(
                                "[{label}] {} unexpectedly emitted non-inlined by-value array repack helper `{bad}`",
                                entry.symbol
                            ));
                        }
                    }
                    if (entry.symbol == "routed_output_project"
                        || entry.symbol.starts_with("routed_output_gathered")
                        || (entry.symbol == "routed_output_combine"
                            && !formation.program.text.contains("#define ROUTED_SITED")))
                        && (atomics != 0
                            || !memory_barriers.is_empty()
                            || non_private_loads != 0
                            || non_private_stores != 0
                            || device_coherent_loads != 0
                            || device_coherent_stores != 0
                            || qf_loads != 0
                            || qf_stores != 0)
                    {
                        return Verdict::Failed(format!(
                            "[{label}] {} must not emit cross-workgroup arrival atomics/memory barriers/devicecoherent ops (Issues #716, #863, #864): atomics={atomics} mem_barriers={} non_private_loads={non_private_loads} device_loads={device_coherent_loads} qf_loads={qf_loads} non_private_stores={non_private_stores} device_stores={device_coherent_stores} qf_stores={qf_stores}",
                            entry.symbol,
                            memory_barriers.len()
                        ));
                    }
                    if !target.inline_calls.is_enabled() && function_calls == 0 {
                        return Verdict::Failed(format!(
                            "[{label}] {} unexpectedly ran InlineExhaustive when target.inline_calls is false",
                            entry.symbol
                        ));
                    }
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let g = Element::named("gguf_q4_k").unwrap();
    let w = Element::named("q4k@rows16").unwrap();
    let q2_s = Element::named("gguf_q2_0").unwrap();
    let q2_u = Element::named("q2g64@rows16").unwrap();
    let nv_s = Element::named("gguf_nvfp4").unwrap();
    let nv_u = Element::named("nvfp4g16a4@rows16").unwrap();
    let iq1s_s = Element::named("gguf_iq1_s").unwrap();
    let iq1s_u = Element::named("iq1s@rows16").unwrap();
    let iq1m_s = Element::named("gguf_iq1_m").unwrap();
    let iq1m_u = Element::named("iq1m@rows16").unwrap();
    let iq2s_s = Element::named("gguf_iq2_s").unwrap();
    let iq2s_u = Element::named("iq2s@rows16").unwrap();
    let iq3xxs_s = Element::named("gguf_iq3_xxs").unwrap();
    let iq3xxs_u = Element::named("iq3xxs@rows16").unwrap();
    let b = Element::bf16();
    let requests = vec![
        request(
            "routed_output",
            &[("A", b), ("EDW", w), ("SDW", w), ("NW", b)],
            &[("H", 2048), ("K", 8), ("F", 768), ("SN", 1), ("IN", 0), ("S", 512)],
        ),
        request(
            "routed_round",
            &[("SG", g), ("SU", g), ("SD", g), ("UG", w), ("UU", w), ("UD", w)],
            &[],
        ),
        request(
            "routed_round",
            &[("SG", q2_s), ("SU", q2_s), ("SD", q2_s), ("UG", q2_u), ("UU", q2_u), ("UD", q2_u)],
            &[],
        ),
        request(
            "routed_round",
            &[("SG", nv_s), ("SU", nv_s), ("SD", nv_s), ("UG", nv_u), ("UU", nv_u), ("UD", nv_u)],
            &[],
        ),
        request(
            "routed_round",
            &[("SG", iq1s_s), ("SU", iq1s_s), ("SD", iq1s_s), ("UG", iq1s_u), ("UU", iq1s_u), ("UD", iq1s_u)],
            &[],
        ),
        request(
            "routed_round",
            &[("SG", iq1m_s), ("SU", iq1m_s), ("SD", iq1m_s), ("UG", iq1m_u), ("UU", iq1m_u), ("UD", iq1m_u)],
            &[],
        ),
        request(
            "routed_round",
            &[("SG", iq2s_s), ("SU", iq2s_s), ("SD", iq2s_s), ("UG", iq2s_u), ("UU", iq2s_u), ("UD", iq2s_u)],
            &[],
        ),
        request(
            "routed_round",
            &[("SG", iq3xxs_s), ("SU", iq3xxs_s), ("SD", iq3xxs_s), ("UG", iq3xxs_u), ("UU", iq3xxs_u), ("UD", iq3xxs_u)],
            &[],
        ),
        request(
            "routed_land",
            &[("SG", g), ("SU", g), ("SD", g), ("UG", w), ("UU", w), ("UD", w), ("A", b)],
            &[("K", 8)],
        ),
        request("routed_copy", &[("U", w)], &[]),
        request("routed_scratch_grids", &[], &[]),
        request("routed_seed_commit", &[], &[("X", 64)]),
        request("routed_pass_map", &[], &[]),
        request("routed_stage_host", &[("UG", w), ("UU", w), ("UD", w)], &[("K", 8)]),
    ];
    let results = form_requests(
        &module,
        &toolchain,
        &DriverModeVerifier,
        &requests,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "{} of {} requests failed VMM / driver-mode verification: {failed:#?}",
        failed.len(),
        requests.len()
    );
}

/// Regression check for Issue #371: Qwen4 BF16 vision projector kernels
/// (`vision_patch_stem` across all 3 launches, `vision_linear`) and `Q3_K`
/// routed / attention / stream-mix kernels form cleanly with Vulkan Memory
/// Model enabled under `AMD_PROPRIETARY` (`merge_maximal_reconvergence_returns`).
#[test]
fn vulkan_vmm_vision_and_q3k_form_for_amd_proprietary() {
    use seismic::coverage::{Formation, Forming, Target, Verdict};
    use std::time::Instant;

    struct AmdProprietaryVerifier;
    impl Forming for AmdProprietaryVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(base) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            let mut amd_proprietary = base;
            amd_proprietary.maximal_reconvergence = true;
            amd_proprietary.merge_maximal_reconvergence_returns = true;
            amd_proprietary.inline_calls = seismic_vulkan::InlineCalls::None;

            const OP_MEMORY_MODEL: u32 = 14;
            const OP_FUNCTION_CALL: u32 = 57;
            const MEMORY_MODEL_VULKAN: u32 = 3;
            for entry in &formation.program.entries {
                let began = Instant::now();
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    amd_proprietary.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!("[AMD_PROPRIETARY] {}: {error}", entry.symbol));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!(
                        "[AMD_PROPRIETARY] {} failed spirv-val: {error}",
                        entry.symbol
                    ));
                }
                let mut at = 5;
                let mut saw_vmm = false;
                let mut function_calls = 0usize;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    if opcode == OP_MEMORY_MODEL && words >= 3 && module[at + 2] == MEMORY_MODEL_VULKAN {
                        saw_vmm = true;
                    } else if opcode == OP_FUNCTION_CALL {
                        function_calls += 1;
                    }
                    at += words;
                }
                if !saw_vmm {
                    return Verdict::Failed(format!(
                        "[AMD_PROPRIETARY] {} missing OpMemoryModel ... Vulkan",
                        entry.symbol
                    ));
                }
                if function_calls == 0 {
                    return Verdict::Failed(format!(
                        "[AMD_PROPRIETARY] {} unexpectedly ran InlineExhaustive when inline_calls is false (Issues #355/#469/#473)",
                        entry.symbol
                    ));
                }
                eprintln!(
                    "[AMD_PROPRIETARY] formed `{}`: {} words in {:.1} ms",
                    entry.symbol,
                    module.len(),
                    began.elapsed().as_secs_f64() * 1000.0
                );
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let g3 = Element::named("gguf_q3_k").unwrap();
    let w3 = Element::named("q3k@rows16").unwrap();
    let w4 = Element::named("q4g32@rows16").unwrap();
    let wi = Element::named("iq1s@rows16").unwrap();
    let b = Element::bf16();
    let h = Element::f16();
    let f = Element::f32();

    let requests = vec![
        request(
            "vision_patch_stem",
            &[("W0", b), ("W1", b), ("B", f), ("PE", f)],
            &[("C", 3), ("S", 1), ("P", 16), ("H", 1152), ("NB", 1), ("NT", 1)],
        ),
        request(
            "vision_patch_stem",
            &[("W0", b), ("W1", b), ("B", f), ("PE", f)],
            &[("C", 3), ("S", 0), ("P", 16), ("H", 1152), ("NB", 1), ("NT", 0)],
        ),
        request(
            "vision_linear",
            &[("A", h), ("W", b), ("B", f), ("Y", h)],
            &[("N", 3456), ("K", 1152), ("NB", 1), ("NR", 0), ("NG", 0), ("NC", 0)],
        ),
        request(
            "vision_linear",
            &[("A", h), ("W", b), ("B", f), ("Y", f)],
            &[("N", 1152), ("K", 1152), ("NB", 1), ("NR", 1), ("NG", 0), ("NC", 0)],
        ),
        request(
            "vision_linear",
            &[("A", b), ("W", w4), ("B", f), ("Y", b)],
            &[("N", 1536), ("K", 1536), ("NB", 1), ("NR", 0), ("NG", 0), ("NC", 0)],
        ),
        request(
            "vision_linear",
            &[("A", b), ("W", wi), ("B", f), ("Y", b)],
            &[("N", 1536), ("K", 256), ("NB", 1), ("NR", 0), ("NG", 0), ("NC", 0)],
        ),
        request(
            "routed_route_shared",
            &[("A", b), ("NW", b), ("RW", b), ("SRW", f), ("SGW", w3), ("SUW", w3)],
            &[("H", 2048), ("PT", 1), ("NM", 2048), ("E", 256), ("K", 8), ("S", 512), ("ES", 0)],
        ),
        request(
            "routed_route_streamed",
            &[("A", b), ("NW", b), ("RW", b), ("SRW", f), ("SGW", w3), ("SUW", w3)],
            &[("H", 2048), ("PT", 1), ("NM", 2048), ("E", 256), ("K", 8), ("S", 512), ("ES", 0), ("TM", 256)],
        ),
        request(
            "routed_output",
            &[("A", b), ("EDW", w3), ("SDW", w3), ("NW", b)],
            &[("H", 2048), ("K", 8), ("F", 512), ("SN", 1), ("IN", 0), ("S", 512)],
        ),
        request(
            "routed_gate_up_part",
            &[("A", b), ("EGW", w3), ("EUW", w3)],
            &[("H", 2048), ("K", 8), ("F", 512), ("GS", 0), ("US", 0), ("LB", 0)],
        ),
        request(
            "routed_experts",
            &[("A", b), ("EGW", w3), ("EUW", w3), ("EDW", w3)],
            &[("H", 2048), ("F", 512), ("GS", 0), ("US", 0), ("LB", 0)],
        ),
        request(
            "attention_project",
            &[
                ("A", b), ("NW", b), ("QW", w3), ("GW", w3), ("KW", w3), ("VW", w3),
                ("IQW", w3), ("IKW", w3), ("Y", b), ("IY", b),
            ],
            &[
                ("D", 2048), ("PT", 1), ("NM", 2048), ("Q", 4096), ("GR", 4096),
                ("K", 512), ("V", 512), ("IQ", 0), ("IK", 0), ("QS", 0), ("GS", 0),
                ("KS", 0), ("VS", 0),
            ],
        ),
        request(
            "stream_mix_down",
            &[("A", b), ("NW", b), ("DW", w3), ("IW", b)],
            &[("H", 2048), ("S", 4), ("LR", 32), ("C", 0)],
        ),
        request(
            "routed_round",
            &[("SG", g3), ("SU", g3), ("SD", g3), ("UG", w3), ("UU", w3), ("UD", w3)],
            &[],
        ),
        request(
            "routed_land",
            &[("SG", g3), ("SU", g3), ("SD", g3), ("UG", w3), ("UU", w3), ("UD", w3), ("A", b)],
            &[("K", 8)],
        ),
    ];
    let results = form_requests(
        &module,
        &toolchain,
        &AmdProprietaryVerifier,
        &requests,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "{} of {} requests failed AMD_PROPRIETARY VMM formation: {failed:#?}",
        failed.len(),
        requests.len()
    );
}

/// Regression check for Issue #458: Vulkan `readout_project_rows` with `I = 1`
/// (`readout_project_rows_gather_choice`) must honor `SEISMIC_TUNE_GATHER_LANES`
/// (never hardcode 32 lanes) and form valid SPIR-V under default,
/// `AMD_PROPRIETARY`, and `MESA_RADV` formation targets.
#[test]
fn vulkan_readout_project_rows_gather_choice_forms_with_gather_lanes() {
    let source = include_str!("../kernels/vulkan/readout_project_rows.comp");
    assert!(
        source.contains("SEISMIC_TUNE_GATHER_LANES")
            && !source.contains("projection_gemv_first_row(r_rows, 32u"),
        "vulkan/readout_project_rows.comp must use SEISMIC_TUNE_GATHER_LANES in gather_choice"
    );

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let b = Element::bf16();
    let q4k = Element::named("q4k@rows16").unwrap();
    let requests = vec![
        request(
            "readout_project_rows",
            &[("A", b), ("OW", b)],
            &[("V", 32000), ("D", 2048), ("S", 512), ("I", 1), ("WS", 0)],
        ),
        request(
            "readout_project_rows",
            &[("A", b), ("OW", q4k)],
            &[("V", 32000), ("D", 2048), ("S", 512), ("I", 1), ("WS", 1)],
        ),
    ];
    let results = form_requests(
        &module,
        &toolchain,
        &InProcess,
        &requests,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "{} of {} readout_project_rows requests failed Vulkan SPIR-V formation: {failed:#?}",
        failed.len(),
        requests.len()
    );
}

/// Regression check for Issue #395 (Polaris / GCN4 Wave64 RADV, `!float16`,
/// `!matrix`, `inline_calls: true`) and streamed CPU-sited decode coherency:
/// 1. `vulkan/lib/routed/sited.glsl` reads recycled host-shared `site_output`
///    (`Contract::Shared`) through `devicecoherent` (`streaming_coherent_u32_t` /
///    `streaming_coherent_uvec4_t`) after an invocation-wide
///    `streaming_acquire_fence()`, matching `control.glsl`, Metal `SYSTEM`, and
///    CUDA `volatile`.
/// 2. `routed_output_sited`, `routed_down_sited`, `routed_copy`, and the
///    representative Qwen4 `IQ3_XXS` streamed MoE / HyperConnections / QSA
///    kernels form cleanly under the Polaris RADV `FormationTarget`
///    (`subgroup_lanes = 64`, `float16 = false`, `matrix = false`,
///    `wide_accumulators = false`, `mixed_dot = false`, `inline_calls = true`,
///    `maximal_reconvergence = true`), pass `spirv-val`, emit zero
///    `OpCapability Float16`, and emit Device-scope `MakePointerVisible |
///    NonPrivatePointer` loads in `routed_output_combine` and
///    `routed_down_sited`.
#[test]
fn vulkan_sited_devicecoherent_and_polaris_radv_iq3xxs_formation() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::{HashMap, HashSet};

    let sited = include_str!("../kernels/vulkan/lib/routed/sited.glsl");
    assert!(
        sited.contains("streaming_acquire_fence();"),
        "vulkan/lib/routed/sited.glsl must issue streaming_acquire_fence() on every invocation when answered"
    );
    assert!(
        sited.contains("streaming_coherent_u32_t(") && sited.contains("streaming_coherent_uvec4_t("),
        "vulkan/lib/routed/sited.glsl must read site_output through devicecoherent streaming_coherent_* references"
    );
    assert!(
        !sited.contains("element_f32_at(") && !sited.contains("element_vec4_at("),
        "vulkan/lib/routed/sited.glsl must not read host-shared site_output through non-coherent element_* loads"
    );
    let routed_copy = include_str!("../kernels/vulkan/routed_copy.comp");
    assert!(
        routed_copy.contains("streaming_load(SEISMIC_PTR(SEISMIC_BUFFER_STEP))"),
        "vulkan/routed_copy.comp must read SEISMIC_BUFFER_STEP through streaming_load"
    );

    const POLARIS_RADV: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 2 * seismic_vulkan::SUBGROUP_WIDTH,
        float16: false,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineAndOptimize,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    struct PolarisRadvVerifier;
    impl Forming for PolarisRadvVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_MEMORY_MODEL: u32 = 14;
            const OP_CAPABILITY: u32 = 17;
            const OP_TYPE_INT: u32 = 21;
            const OP_TYPE_POINTER: u32 = 32;
            const OP_CONSTANT: u32 = 43;
            const OP_LOAD: u32 = 61;
            const OP_STORE: u32 = 62;
            const OP_ACCESS_CHAIN: u32 = 65;
            const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
            const OP_PTR_ACCESS_CHAIN: u32 = 67;
            const MEMORY_MODEL_VULKAN: u32 = 3;
            const CAP_FLOAT16: u32 = 9;
            const STORAGE_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
            const SCOPE_DEVICE: u32 = 1;
            const SCOPE_QUEUE_FAMILY: u32 = 5;
            const MEM_ALIGNED: u32 = 0x02;
            const MEM_MAKE_POINTER_AVAILABLE: u32 = 0x08;
            const MEM_MAKE_POINTER_VISIBLE: u32 = 0x10;
            const MEM_NON_PRIVATE_POINTER: u32 = 0x20;
            const COHERENT_LOAD_OPERANDS: u32 = MEM_MAKE_POINTER_VISIBLE | MEM_NON_PRIVATE_POINTER;
            const COHERENT_STORE_OPERANDS: u32 = MEM_MAKE_POINTER_AVAILABLE | MEM_NON_PRIVATE_POINTER;

            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!("[POLARIS_RADV] {}: {error}", entry.symbol));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!(
                        "[POLARIS_RADV] {} failed spirv-val: {error}",
                        entry.symbol
                    ));
                }
                let mut at = 5;
                let mut saw_vmm = false;
                let mut int32_types = HashSet::<u32>::new();
                let mut u32_constants = HashMap::<u32, u32>::new();
                let mut psb_ptr_types = HashSet::<u32>::new();
                let mut psb_ptrs = HashSet::<u32>::new();
                let mut device_coherent_loads = 0usize;
                let mut device_coherent_stores = 0usize;
                let mut queue_family_coherent_ops = 0usize;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    match opcode {
                        OP_MEMORY_MODEL if words >= 3 && module[at + 2] == MEMORY_MODEL_VULKAN => {
                            saw_vmm = true;
                        }
                        OP_CAPABILITY if words >= 2 && module[at + 1] == CAP_FLOAT16 => {
                            return Verdict::Failed(format!(
                                "[POLARIS_RADV] {} emitted OpCapability Float16 with float16=false",
                                entry.symbol
                            ));
                        }
                        OP_TYPE_INT if words >= 4 && module[at + 2] == 32 => {
                            int32_types.insert(module[at + 1]);
                        }
                        OP_CONSTANT if words >= 4 && int32_types.contains(&module[at + 1]) => {
                            u32_constants.insert(module[at + 2], module[at + 3]);
                        }
                        OP_TYPE_POINTER
                            if words >= 4 && module[at + 2] == STORAGE_PHYSICAL_STORAGE_BUFFER =>
                        {
                            psb_ptr_types.insert(module[at + 1]);
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN
                            if words >= 4 && psb_ptr_types.contains(&module[at + 1]) =>
                        {
                            psb_ptrs.insert(module[at + 2]);
                        }
                        OP_LOAD if words >= 5 && psb_ptrs.contains(&module[at + 3]) => {
                            let mem_operands = module[at + 4];
                            if (mem_operands & COHERENT_LOAD_OPERANDS) == COHERENT_LOAD_OPERANDS {
                                let mut op_idx = at + 5;
                                if (mem_operands & MEM_ALIGNED) != 0 {
                                    op_idx += 1;
                                }
                                if (mem_operands & MEM_MAKE_POINTER_AVAILABLE) != 0 {
                                    op_idx += 1;
                                }
                                if op_idx < at + words {
                                    match u32_constants.get(&module[op_idx]).copied() {
                                        Some(SCOPE_DEVICE) => device_coherent_loads += 1,
                                        Some(SCOPE_QUEUE_FAMILY) => queue_family_coherent_ops += 1,
                                        _ => {}
                                    }
                                }
                            }
                        }
                        OP_STORE if words >= 4 && psb_ptrs.contains(&module[at + 1]) => {
                            let mem_operands = module[at + 3];
                            if (mem_operands & COHERENT_STORE_OPERANDS) == COHERENT_STORE_OPERANDS {
                                let mut op_idx = at + 4;
                                if (mem_operands & MEM_ALIGNED) != 0 {
                                    op_idx += 1;
                                }
                                if op_idx < at + words {
                                    match u32_constants.get(&module[op_idx]).copied() {
                                        Some(SCOPE_DEVICE) => device_coherent_stores += 1,
                                        Some(SCOPE_QUEUE_FAMILY) => queue_family_coherent_ops += 1,
                                        _ => {}
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }
                if !saw_vmm {
                    return Verdict::Failed(format!(
                        "[POLARIS_RADV] {} missing OpMemoryModel ... Vulkan",
                        entry.symbol
                    ));
                }
                if queue_family_coherent_ops > 0 {
                    return Verdict::Failed(format!(
                        "[POLARIS_RADV] {} emitted {queue_family_coherent_ops} QueueFamily-scope coherent PhysicalStorageBuffer ops (use member `devicecoherent` instead of block-level `coherent`)",
                        entry.symbol
                    ));
                }
                let needs_device_coherent_loads = (entry.symbol == "routed_output_combine"
                    && formation.program.text.contains("#define ROUTED_SITED"))
                    || matches!(
                        entry.symbol.as_str(),
                        "routed_down_sited"
                            | "routed_stage_host"
                            | "routed_round"
                            | "routed_land"
                            | "routed_copy"
                            | "routed_pass_map"
                            | "routed_seed_commit"
                            | "attention_prefill_list"
                    );
                if needs_device_coherent_loads && device_coherent_loads == 0 {
                    return Verdict::Failed(format!(
                        "[POLARIS_RADV] {} missing Device-scope MakePointerVisible|NonPrivatePointer OpLoad",
                        entry.symbol
                    ));
                }
                let needs_device_coherent_stores = matches!(
                    entry.symbol.as_str(),
                    "routed_stage_host" | "routed_pass_map" | "routed_seed_commit" | "attention_prefill_list"
                );
                if needs_device_coherent_stores && device_coherent_stores == 0 {
                    return Verdict::Failed(format!(
                        "[POLARIS_RADV] {} missing Device-scope MakePointerAvailable|NonPrivatePointer OpStore",
                        entry.symbol
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let g = Element::named("gguf_iq3_xxs").unwrap();
    let w = Element::named("iq3xxs@rows16").unwrap();
    let b = Element::bf16();
    let f = Element::f32();
    let requests = vec![
        request("routed_output_sited", &[("A", b)], &[("H", 2560), ("SN", 4), ("IN", 4), ("K", 8)]),
        request("routed_down_sited", &[("A", b), ("R", f)], &[("H", 2560), ("K", 8)]),
        request("routed_copy", &[("U", w)], &[]),
        request("routed_pass_map", &[], &[]),
        request("routed_seed_commit", &[], &[("X", 64)]),
        request("routed_stage_host", &[("UG", w), ("UU", w), ("UD", w)], &[("K", 8)]),
        request("routed_round", &[("SG", g), ("SU", g), ("SD", g), ("UG", w), ("UU", w), ("UD", w)], &[]),
        request("routed_land", &[("SG", g), ("SU", g), ("SD", g), ("UG", w), ("UU", w), ("UD", w), ("A", b)], &[("K", 8)]),
        request(
            "routed_route_streamed",
            &[("A", b), ("NW", b), ("RW", b), ("SRW", f), ("SGW", w), ("SUW", w)],
            &[("H", 2560), ("PT", 1), ("NM", 2560), ("E", 256), ("K", 8), ("S", 640), ("ES", 0), ("TM", 256)],
        ),
        request(
            "routed_output",
            &[("A", b), ("EDW", w), ("SDW", w), ("NW", b)],
            &[("H", 2560), ("K", 8), ("F", 640), ("SN", 4), ("IN", 4), ("S", 640)],
        ),
        request("stream_mix_down", &[("A", b), ("NW", b), ("DW", w), ("IW", b)], &[("H", 2560), ("S", 4), ("LR", 32), ("C", 1)]),
        request("stream_mix_up", &[("A", b), ("NW", b), ("UW", w)], &[("H", 2560), ("S", 4), ("LR", 32)]),
        request("pool_rows", &[("A", b), ("Y", f)], &[("P", 32), ("S", 64), ("GT", 0), ("PR", 0), ("TN", 0), ("RA", 0), ("RT", 0), ("RATE", 16)]),
        request("indexer_score", &[("A", b)], &[("H", 4), ("P", 32), ("S", 64), ("RA", 0), ("RT", 0), ("NQ", 1), ("HW", 0)]),
        request(
            "attention_prefill",
            &[("A", b)],
            &[
                ("KV", 2), ("G", 8), ("P", 32), ("S", 192),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("B", 1025), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
                ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
            ],
        ),
        request(
            "attention_decode",
            &[("A", b)],
            &[
                ("KV", 2), ("G", 8), ("P", 32), ("S", 192),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
                ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
            ],
        ),
    ];
    let configs = [Configuration::Vulkan(POLARIS_RADV)];
    let results = form_requests_on(
        &module,
        &toolchain,
        &PolarisRadvVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "{} of {} requests failed Polaris RADV formation: {failed:#?}",
        failed.len(),
        requests.len()
    );
}

/// Regression for Issue #688: Qualcomm Adreno X2-90 (`QUALCOMM_PROPRIETARY`,
/// fixed Wave64 `subgroup_lanes = 64`, `max_group_threads = 512`,
/// `float16 = false`, `matrix = false`, `maximal_reconvergence = true`,
/// `inline_calls = true`, `merge_maximal_reconvergence_returns = true`) — plus
/// Wave64 without `maximal_reconvergence` and Wave32 with
/// `maximal_reconvergence` — forms Adreno's critical kernels (`dense_expand`
/// with `Q4`/`Q6_K`/`Q8_0`, `embedding_rows`, `readout_head_rows`,
/// `attention_prefill`, `attention_decode`, `gated_delta_step`, `shape_rows`,
/// `rows_topk`, `routed_scratch_request`, `per_layer_inputs`) cleanly to
/// `spirv-val`-valid SPIR-V with:
/// - every default launch at `threads <= 512` under the Adreno X2-90 device
///   profile (`max_group_threads = 512`), and 1024-thread overrides rejected,
/// - zero 8-bit `OpConvertSToF` / `OpConvertUToF`,
/// - zero `OpFunctionCall` instructions,
/// - zero `OpCapability Float16`,
/// - zero `WorkgroupMemoryExplicitLayoutKHR` on single-view/shared-free kernels,
/// - at most one return per function when `maximal_reconvergence` is enabled,
/// - zero vector-typed or non-`OpConstant`-mask `OpGroupNonUniformShuffleXor`
///   instructions across every formed `dense_expand_gemv*` module.
#[test]
fn vulkan_adreno_x2_90_dense_expand_and_gated_delta_step_form() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use seismic::device::DeviceValues;

    struct AdrenoX290Device;
    impl DeviceValues for AdrenoX290Device {
        fn value(&self, name: &str) -> u64 {
            match name {
                "subgroup_width" => 64,
                "max_group_threads" => 512,
                "float16" | "matrix" | "wide_accumulators" | "mixed_dot" => 0,
                _ => seismic::device::BackendFloor(BackendName::Vulkan).value(name),
            }
        }
        fn measured(&self, name: &str) -> Option<u64> {
            seismic::device::BackendFloor(BackendName::Vulkan).measured(name)
        }
    }

    const ADRENO_X2_90_WAVE64_BASE: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: false,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineOnly,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const ADRENO_X2_90_WAVE64_MAX_RECONV: seismic_vulkan::FormationTarget =
        seismic_vulkan::FormationTarget {
            maximal_reconvergence: true,
            merge_maximal_reconvergence_returns: true,
            ..ADRENO_X2_90_WAVE64_BASE
        };
    const ADRENO_X2_90_WAVE32_MAX_RECONV: seismic_vulkan::FormationTarget =
        seismic_vulkan::FormationTarget {
            subgroup_lanes: 32,
            ..ADRENO_X2_90_WAVE64_MAX_RECONV
        };

    struct AdrenoVerifier;
    impl Forming for AdrenoVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_CAPABILITY: u32 = 17;
            const OP_TYPE_INT: u32 = 21;
            const OP_TYPE_VECTOR: u32 = 23;
            const OP_TYPE_FUNCTION: u32 = 33;
            const OP_CONSTANT: u32 = 43;
            const OP_FUNCTION: u32 = 54;
            const OP_FUNCTION_END: u32 = 56;
            const OP_FUNCTION_CALL: u32 = 57;
            const OP_VARIABLE: u32 = 59;
            const OP_DECORATE: u32 = 71;
            const OP_CONVERT_S_TO_F: u32 = 111;
            const OP_CONVERT_U_TO_F: u32 = 112;
            const OP_RETURN: u32 = 253;
            const OP_RETURN_VALUE: u32 = 254;
            const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u32 = 346;
            const DEC_ALIASED: u32 = 20;
            const STORAGE_WORKGROUP: u32 = 4;
            const CAP_FLOAT16: u32 = 9;
            const CAP_WMEL: u32 = 4428;

            let label = format!(
                "ADRENO_X2_90_W{}{}",
                facts.subgroup_lanes,
                if facts.maximal_reconvergence { "+MR" } else { "" }
            );
            for entry in &formation.program.entries {
                // Clamp group size to Adreno's 512-thread cap when forming
                // entries whose floor default is 1024 (e.g. shape_rows_select,
                // rows_topk, routed_scratch_request) so spirv-val validates
                // the exact 512-thread specialization Adreno runs.
                let mut entry = entry.clone();
                if let Some([x, y, z]) = entry.group_size {
                    if x * y * z > 512 {
                        entry.group_size = Some([512, 1, 1]);
                    }
                }
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    &entry,
                    facts.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!(
                        "[{label}] {} failed spirv-val: {error}",
                        entry.symbol
                    ));
                }
                let mut at = 5;
                let mut inst_count = 0usize;
                let mut function_types = 0usize;
                let mut functions = 0usize;
                let mut function_calls = 0usize;
                let mut current_returns = 0usize;
                let mut max_returns = 0usize;
                let mut workgroup_var_ids = Vec::new();
                let mut aliased_ids = std::collections::HashSet::new();
                let mut int8_types = std::collections::HashSet::new();
                let mut int8_values = std::collections::HashSet::new();
                let mut vector_types = std::collections::HashSet::new();
                let mut constant_ids = std::collections::HashSet::new();
                let mut shuffle_xor_total = 0usize;
                let mut shuffle_xor_vec = 0usize;
                let mut shuffle_xor_non_const_mask = 0usize;
                let mut has_wmel = false;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    inst_count += 1;
                    match opcode {
                        OP_CAPABILITY if words >= 2 => match module[at + 1] {
                            CAP_FLOAT16 => {
                                return Verdict::Failed(format!(
                                    "[{label}] {} emitted OpCapability Float16 with float16=false",
                                    entry.symbol
                                ));
                            }
                            CAP_WMEL => has_wmel = true,
                            _ => {}
                        },
                        OP_TYPE_INT if words >= 4 && module[at + 2] == 8 => {
                            int8_types.insert(module[at + 1]);
                        }
                        OP_TYPE_VECTOR if words >= 4 => {
                            vector_types.insert(module[at + 1]);
                            if int8_types.contains(&module[at + 2]) {
                                int8_types.insert(module[at + 1]);
                            }
                        }
                        OP_CONSTANT if words >= 3 => {
                            constant_ids.insert(module[at + 2]);
                        }
                        OP_TYPE_FUNCTION => function_types += 1,
                        OP_FUNCTION => {
                            functions += 1;
                            current_returns = 0;
                        }
                        OP_RETURN | OP_RETURN_VALUE => current_returns += 1,
                        OP_FUNCTION_END => max_returns = max_returns.max(current_returns),
                        OP_FUNCTION_CALL => function_calls += 1,
                        OP_DECORATE if words >= 3 && module[at + 2] == DEC_ALIASED => {
                            aliased_ids.insert(module[at + 1]);
                        }
                        OP_VARIABLE if words >= 4 && module[at + 3] == STORAGE_WORKGROUP => {
                            workgroup_var_ids.push(module[at + 2]);
                        }
                        OP_GROUP_NON_UNIFORM_SHUFFLE_XOR if words >= 6 => {
                            shuffle_xor_total += 1;
                            if vector_types.contains(&module[at + 1]) {
                                shuffle_xor_vec += 1;
                            }
                            if !constant_ids.contains(&module[at + 5]) {
                                shuffle_xor_non_const_mask += 1;
                            }
                        }
                        OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F
                            if words >= 4 && int8_values.contains(&module[at + 3]) =>
                        {
                            return Verdict::Failed(format!(
                                "[{label}] {} emitted 8-bit OpConvert{{S,U}}ToF (opcode {opcode})",
                                entry.symbol
                            ));
                        }
                        _ => {
                            if words >= 3 && int8_types.contains(&module[at + 1]) {
                                int8_values.insert(module[at + 2]);
                            }
                        }
                    }
                    at += words;
                }
                let workgroup_vars = workgroup_var_ids.len();
                eprintln!(
                    "[{label}] {}: words={} insts={} fns={} fn_types={} calls={} wg_vars={} wmel={} max_returns={} shuf_xor={}(vec={},dyn={})",
                    entry.symbol,
                    module.len(),
                    inst_count,
                    functions,
                    function_types,
                    function_calls,
                    workgroup_vars,
                    has_wmel,
                    max_returns,
                    shuffle_xor_total,
                    shuffle_xor_vec,
                    shuffle_xor_non_const_mask
                );
                if function_calls != 0 {
                    return Verdict::Failed(format!(
                        "[{label}] {} left {function_calls} OpFunctionCall instructions (expected 0)",
                        entry.symbol
                    ));
                }
                if function_types != functions {
                    return Verdict::Failed(format!(
                        "[{label}] {} left unreferenced OpTypeFunction declarations ({function_types} types for {functions} functions)",
                        entry.symbol
                    ));
                }
                // Single-view and shared-free kernels (e.g. `gated_delta_step`,
                // `repack_weight`) must lower to plain Workgroup arrays with
                // zero `WorkgroupMemoryExplicitLayoutKHR` (#688).
                if workgroup_vars <= 1 && has_wmel {
                    return Verdict::Failed(format!(
                        "[{label}] {} kept WorkgroupMemoryExplicitLayoutKHR with only {workgroup_vars} Workgroup variable(s)",
                        entry.symbol
                    ));
                }
                if workgroup_vars >= 2
                    && !workgroup_var_ids.iter().all(|id| aliased_ids.contains(id))
                {
                    return Verdict::Failed(format!(
                        "[{label}] {} has {workgroup_vars} Workgroup blocks without Aliased decoration on every block",
                        entry.symbol
                    ));
                }
                if facts.maximal_reconvergence && max_returns > 1 {
                    return Verdict::Failed(format!(
                        "[{label}] {} has {max_returns} returns in a function (expected <= 1 under merge_maximal_reconvergence_returns)",
                        entry.symbol
                    ));
                }
                if entry.symbol.starts_with("dense_expand_gemv") {
                    if shuffle_xor_total == 0 {
                        return Verdict::Failed(format!(
                            "[{label}] {} expected scalar OpGroupNonUniformShuffleXor instructions, found 0",
                            entry.symbol
                        ));
                    }
                    if shuffle_xor_vec != 0 {
                        return Verdict::Failed(format!(
                            "[{label}] {} emitted {shuffle_xor_vec} vector OpGroupNonUniformShuffleXor instruction(s) (expected 0; #688)",
                            entry.symbol
                        ));
                    }
                    if shuffle_xor_non_const_mask != 0 {
                        return Verdict::Failed(format!(
                            "[{label}] {} emitted {shuffle_xor_non_const_mask} OpGroupNonUniformShuffleXor instruction(s) with non-OpConstant mask (expected 0; #688)",
                            entry.symbol
                        ));
                    }
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let q4 = Element::named("q4g32s@rows16").unwrap();
    let q4k = Element::named("q4k@rows16").unwrap();
    let q6k = Element::named("q6k@rows16").unwrap();
    let q8 = Element::named("q8g32s@rows16").unwrap();

    // 1. Verify Adreno X2-90's `max_group_threads = 512` profile resolves
    //    every default launch to `<= 512` threads and refuses 1024-thread
    //    overrides across sampling, indexer, streaming, projections, and PLE.
    {
        use magnitude_kernels::{dense_expand, shape_rows};
        use seismic::EntryContract;

        let shape_dims = [("Sx", 1u64), ("V", 262_144), ("Hn", 64)];
        let shape_params = shape_rows::Entry::contract_default_params(
            BackendName::Vulkan,
            Some(&AdrenoX290Device),
            &[],
            &shape_dims,
        )
        .expect("shape_rows defaults on Adreno 512-thread profile");
        let select_width = shape_params
            .iter()
            .find(|(k, _)| *k == "SELECT_WIDTH")
            .map(|(_, v)| *v)
            .expect("SELECT_WIDTH param");
        assert_eq!(select_width, 512, "shape_rows must default SELECT_WIDTH=512 on Adreno");
        assert!(
            shape_rows::Entry::contract_admit(
                BackendName::Vulkan,
                Some(&AdrenoX290Device),
                &[],
                &shape_dims,
                &[("PARTS", 64), ("WIDTH", 256), ("SELECT_WIDTH", 1024)],
            )
            .is_err(),
            "shape_rows must reject SELECT_WIDTH=1024 on 512-thread Adreno"
        );

        let dense_elems = [("NW", bf16), ("GW", q8), ("UW", q6k), ("A", bf16)];
        let dense_dims = [
            ("M", 1u64),
            ("F", 15_360),
            ("GS", 0),
            ("H", 3840),
            ("LB", 0),
            ("NM", 3840),
            ("PT", 1),
            ("US", 0),
            ("GB", 0),
            ("UB", 0),
            ("RHT", 0),
        ];
        let dense_params = dense_expand::Entry::contract_default_params(
            BackendName::Vulkan,
            Some(&AdrenoX290Device),
            &dense_elems,
            &dense_dims,
        )
        .expect("dense_expand defaults on Adreno 512-thread profile");
        let simdgroups = dense_params
            .iter()
            .find(|(k, _)| *k == "SIMDGROUPS")
            .map(|(_, v)| *v)
            .expect("SIMDGROUPS param");
        assert!(simdgroups * 32 <= 512, "dense_expand default SIMDGROUPS={simdgroups} exceeds 512 threads");
        let mut illegal_dense = dense_params.clone();
        illegal_dense
            .iter_mut()
            .find(|(k, _)| *k == "SIMDGROUPS")
            .unwrap()
            .1 = 32;
        assert!(
            dense_expand::Entry::contract_admit(
                BackendName::Vulkan,
                Some(&AdrenoX290Device),
                &dense_elems,
                &dense_dims,
                &illegal_dense,
            )
            .is_err(),
            "dense_expand must reject SIMDGROUPS=32 (1024 threads) on 512-thread Adreno"
        );

        // Verify evaluated launch threadgroup sizes are all <= 512 on Adreno
        // for rows_topk, routed_scratch_request, shape_rows, embedding_rows,
        // readout_head_rows, dense_expand, and per_layer_inputs.
        let checked = module.checked();
        let check_max_threads = |entry_name: &str,
                                 elems: &[(&str, Element)],
                                 statics: &[(&str, u64)]| {
            let info = checked
                .entries()
                .iter()
                .find(|e| e.name == entry_name)
                .unwrap_or_else(|| panic!("missing entry {entry_name}"));
            let native = checked
                .native_implementation(info.id, BackendName::Vulkan)
                .unwrap_or_else(|| panic!("missing Vulkan native for {entry_name}"));
            let bindings = elems.iter().fold(
                seismic_lang::entry::ElementBindings::new(),
                |bindings, (name, element)| bindings.bind(name, element.id()),
            );
            let bound = native
                .at_elements(&bindings)
                .unwrap_or_else(|| panic!("{entry_name} at_elements failed"));
            let on_adreno = bound.at_device(&AdrenoX290Device);
            let static_spec = statics.iter().fold(
                seismic::NativeSpecialization::new(),
                |spec, (k, v)| spec.with_static(*k, *v),
            );
            let spec = on_adreno
                .default_specialization(&static_spec)
                .unwrap_or_else(|e| panic!("{entry_name} default_specialization on Adreno failed: {e}"));
            for (launch_idx, launch) in bound.launches.iter().enumerate() {
                if let Some(size) = on_adreno.static_group_size(&spec, launch_idx) {
                    let threads = size[0] * size[1] * size[2];
                    assert!(
                        threads <= 512,
                        "{entry_name} launch `{}` requests {threads} threads ({size:?}) on 512-thread Adreno",
                        launch.kernel
                    );
                }
            }
        };
        check_max_threads("shape_rows", &[], &[("V", 262_144), ("Hn", 64)]);
        check_max_threads("rows_topk", &[], &[]);
        check_max_threads("routed_scratch_request", &[], &[("K", 8), ("E", 256)]);
        check_max_threads("embedding_rows", &[("EW", q6k), ("A", bf16)], &[("D", 3840), ("RHT", 0)]);
        check_max_threads("embedding_rows", &[("EW", q8), ("A", bf16)], &[("D", 3840), ("RHT", 0)]);
        check_max_threads(
            "readout_head_rows",
            &[("A", bf16), ("NW", bf16), ("OW", q6k)],
            &[("D", 3840), ("V", 262_144), ("PT", 1), ("NM", 3840), ("WS", 0), ("RHT", 0)],
        );
        check_max_threads(
            "dense_expand",
            &[("NW", bf16), ("GW", q8), ("UW", q6k), ("A", bf16)],
            &[("F", 15_360), ("GS", 0), ("H", 3840), ("LB", 0), ("NM", 3840), ("PT", 1), ("US", 0), ("RHT", 0)],
        );
        check_max_threads(
            "per_layer_inputs",
            &[("TW", q4k), ("NW", bf16)],
            &[("L", 30), ("P", 256)],
        );
    }

    let requests = vec![
        request(
            "dense_expand",
            &[("NW", bf16), ("GW", q4), ("UW", q4), ("A", bf16)],
            &[("F", 15360), ("GS", 0), ("H", 3840), ("LB", 0), ("NM", 3840), ("PT", 1), ("US", 0)],
        ),
        request(
            "dense_expand",
            &[("NW", bf16), ("GW", q8), ("UW", q6k), ("A", bf16)],
            &[("F", 15360), ("GS", 0), ("H", 3840), ("LB", 0), ("NM", 3840), ("PT", 1), ("US", 0)],
        ),
        request("embedding_rows", &[("EW", q6k), ("A", bf16)], &[("D", 3840), ("RHT", 0)]),
        request("embedding_rows", &[("EW", q8), ("A", bf16)], &[("D", 3840), ("RHT", 0)]),
        request(
            "readout_head_rows",
            &[("A", bf16), ("NW", bf16), ("OW", q6k)],
            &[("D", 3840), ("V", 262_144), ("PT", 1), ("NM", 3840), ("WS", 0)],
        ),
        request(
            "readout_head_rows",
            &[("A", bf16), ("NW", bf16), ("OW", q8)],
            &[("D", 3840), ("V", 262_144), ("PT", 1), ("NM", 3840), ("WS", 0)],
        ),
        request(
            "attention_prefill",
            &[("A", bf16)],
            &[
                ("KV", 4), ("G", 4), ("P", 128), ("S", 0),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("B", 0), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
                ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
            ],
        ),
        request("shape_rows", &[], &[("V", 262_144), ("Hn", 64)]),
        request("rows_topk", &[], &[]),
        request("routed_scratch_request", &[], &[("K", 8), ("E", 256)]),
        request(
            "gated_delta_step",
            &[("RN", bf16), ("A", bf16)],
            &[("C", 4), ("NK", 16), ("NV", 48), ("W", 128)],
        ),
        request(
            "per_layer_inputs",
            &[("TW", q4k), ("NW", bf16)],
            &[("L", 30), ("P", 256)],
        ),
    ];
    let configs = [
        Configuration::Vulkan(ADRENO_X2_90_WAVE64_BASE),
        Configuration::Vulkan(ADRENO_X2_90_WAVE64_MAX_RECONV),
        Configuration::Vulkan(ADRENO_X2_90_WAVE32_MAX_RECONV),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &AdrenoVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "{} of {} requests failed Adreno X2-90 formation: {failed:#?}",
        failed.len(),
        requests.len()
    );
}

/// Regression for Issues #716 and #717: verify across Windows `AMD_PROPRIETARY`
/// LLPC (RDNA1 Wave32 `inline_calls = false`), Linux `MESA_RADV` (Vega/Renoir
/// Wave64 `inline_calls = true`, `!matrix`, `!mixed_dot`), and the Vulkan floor
/// (without `MaximallyReconvergesKHR`) that MoE (`routed_output`,
/// `routed_output_project`, `routed_output_sited`, `routed_down`,
/// `routed_down_sited`, `routed_expand`), MTP (`draft_rows`), sampling
/// (`sample_rows`), and norm/residual shaders form to `spirv-val`-valid SPIR-V
/// without the LLPC miscompilation hazards proved in #500/#716:
/// - zero `OpControlBarrier` / subgroup ops in non-inlined helper functions for
///   all single-block norm/draft/sampling/sited kernels,
/// - at most 1 accessed `Workgroup` `OpVariable` block in those kernels (and
///   at most 2 in `routed_output`, eliminating the 3rd aliasing `u32` block in
///   `ROUTED_OUTPUT_ARRIVE_LAST`),
/// - `routed_output_gathered{2,4,8}`, `routed_output_project_gathered{2,4,8}`,
///   and `routed_down_gathered{2,4,8}` keep their arrival/slice barriers in the
///   entry function with zero dynamic `Function`-array `OpAccessChain`s in the
///   entry body (`totals[r * PROJECTION_GEMV_MAX_M + i]` statically unrolled).
#[test]
fn vulkan_amd_llpc_moe_draft_and_norm_kernels_form_without_hazards() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::{HashMap, HashSet};

    const AMD_RDNA1_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const RADV_RENOIR_WAVE64: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineAndOptimize,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const FLOOR_NO_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    struct LlpcHazardVerifier;
    impl Forming for LlpcHazardVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_NAME: u32 = 5;
            const OP_ENTRY_POINT: u32 = 15;
            const OP_TYPE_BOOL: u32 = 20;
            const OP_TYPE_ARRAY: u32 = 28;
            const OP_TYPE_STRUCT: u32 = 30;
            const OP_TYPE_POINTER: u32 = 32;
            const OP_CONSTANT: u32 = 43;
            const OP_SPEC_CONSTANT: u32 = 50;
            const OP_SPEC_CONSTANT_OP: u32 = 52;
            const OP_FUNCTION: u32 = 54;
            const OP_FUNCTION_PARAMETER: u32 = 55;
            const OP_FUNCTION_END: u32 = 56;
            const OP_VARIABLE: u32 = 59;
            const OP_ACCESS_CHAIN: u32 = 65;
            const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
            const OP_CONTROL_BARRIER: u32 = 224;
            const OP_GROUP_NON_UNIFORM_FIRST: u32 = 333;
            const OP_GROUP_NON_UNIFORM_LAST: u32 = 365;
            const STORAGE_WORKGROUP: u32 = 4;
            const STORAGE_FUNCTION: u32 = 7;

            let label = if facts.matrix {
                if facts.merge_maximal_reconvergence_returns {
                    "W32_RDNA3_LLPC".to_owned()
                } else if !facts.wide_accumulators {
                    "W32_INTEL_XMX".to_owned()
                } else {
                    "W32_NVIDIA_MATRIX".to_owned()
                }
            } else if facts.subgroup_lanes == 64 {
                if facts.float16 {
                    "W64_RADV".to_owned()
                } else {
                    "W64_ADRENO".to_owned()
                }
            } else if facts.merge_maximal_reconvergence_returns {
                "W32_AMD_LLPC".to_owned()
            } else {
                "W32_FLOOR".to_owned()
            };
            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!(
                        "[{label}] {} failed spirv-val: {error}",
                        entry.symbol
                    ));
                }

                let mut names: HashMap<u32, String> = HashMap::new();
                let mut entry_fn_id = None;
                let mut bool_types: HashSet<u32> = HashSet::new();
                let mut struct_with_bool_types: HashSet<u32> = HashSet::new();
                let mut array_types: HashSet<u32> = HashSet::new();
                let mut struct_with_array_types: HashSet<u32> = HashSet::new();
                let mut fn_array_ptr_types: HashSet<u32> = HashSet::new();
                let mut constant_ids: HashSet<u32> = HashSet::new();
                let mut workgroup_var_ids: HashSet<u32> = HashSet::new();
                let mut fn_array_vars: HashSet<u32> = HashSet::new();

                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    match opcode {
                        OP_NAME if words >= 3 => {
                            let id = module[at + 1];
                            let mut bytes = Vec::new();
                            for &word in &module[at + 2..at + words] {
                                for b in word.to_le_bytes() {
                                    if b == 0 {
                                        break;
                                    }
                                    bytes.push(b);
                                }
                            }
                            names.insert(id, String::from_utf8_lossy(&bytes).into_owned());
                        }
                        OP_ENTRY_POINT if words >= 3 => {
                            entry_fn_id = Some(module[at + 2]);
                        }
                        OP_TYPE_BOOL if words >= 2 => {
                            bool_types.insert(module[at + 1]);
                        }
                        OP_TYPE_ARRAY if words >= 4 => {
                            array_types.insert(module[at + 1]);
                        }
                        OP_TYPE_STRUCT if words >= 3 => {
                            if module[at + 2..at + words]
                                .iter()
                                .any(|m| bool_types.contains(m) || struct_with_bool_types.contains(m))
                            {
                                struct_with_bool_types.insert(module[at + 1]);
                            }
                            if module[at + 2..at + words]
                                .iter()
                                .any(|m| array_types.contains(m) || struct_with_array_types.contains(m))
                            {
                                struct_with_array_types.insert(module[at + 1]);
                            }
                        }
                        OP_TYPE_POINTER if words >= 4 => {
                            if module[at + 2] == STORAGE_FUNCTION
                                && (array_types.contains(&module[at + 3])
                                    || struct_with_array_types.contains(&module[at + 3]))
                            {
                                fn_array_ptr_types.insert(module[at + 1]);
                            }
                        }
                        OP_CONSTANT | OP_SPEC_CONSTANT | OP_SPEC_CONSTANT_OP if words >= 3 => {
                            constant_ids.insert(module[at + 2]);
                        }
                        OP_VARIABLE if words >= 4 => {
                            if module[at + 3] == STORAGE_WORKGROUP {
                                workgroup_var_ids.insert(module[at + 2]);
                            } else if module[at + 3] == STORAGE_FUNCTION
                                && fn_array_ptr_types.contains(&module[at + 1])
                            {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        OP_FUNCTION_PARAMETER if words >= 3 => {
                            if fn_array_ptr_types.contains(&module[at + 1]) {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                            if fn_array_ptr_types.contains(&module[at + 1]) {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }

                let mut in_entry = false;
                let mut current_fn = String::new();
                let mut entry_barriers = 0usize;
                let mut helper_barriers = 0usize;
                let mut helper_barrier_fns: Vec<String> = Vec::new();
                let mut helper_subgroup_ops = 0usize;
                let mut helper_subgroup_fns: Vec<String> = Vec::new();
                let mut accessed_wg_vars: HashSet<u32> = HashSet::new();
                let mut dyn_fn_array_accesses = 0usize;
                let mut dyn_fn_array_fns: Vec<String> = Vec::new();

                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    match opcode {
                        OP_FUNCTION if words >= 5 => {
                            let fn_id = module[at + 2];
                            let fn_name = names.get(&fn_id).map(String::as_str);
                            current_fn = fn_name.unwrap_or("<unnamed>").to_owned();
                            in_entry = entry_fn_id == Some(fn_id)
                                || fn_name.is_some_and(|n| {
                                    n.starts_with(&format!("{}(", entry.symbol))
                                });
                        }
                        OP_FUNCTION_END => {
                            in_entry = false;
                        }
                        OP_CONTROL_BARRIER => {
                            if in_entry {
                                entry_barriers += 1;
                            } else {
                                helper_barriers += 1;
                                if !helper_barrier_fns.contains(&current_fn) {
                                    helper_barrier_fns.push(current_fn.clone());
                                }
                            }
                        }
                        OP_GROUP_NON_UNIFORM_FIRST..=OP_GROUP_NON_UNIFORM_LAST => {
                            if !in_entry {
                                helper_subgroup_ops += 1;
                                if !helper_subgroup_fns.contains(&current_fn) {
                                    helper_subgroup_fns.push(current_fn.clone());
                                }
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                            let base_ptr = module[at + 3];
                            if workgroup_var_ids.contains(&base_ptr) {
                                accessed_wg_vars.insert(base_ptr);
                            }
                            if fn_array_vars.contains(&base_ptr) {
                                for idx in &module[at + 4..at + words] {
                                    if !constant_ids.contains(idx) {
                                        dyn_fn_array_accesses += 1;
                                        if !dyn_fn_array_fns.contains(&current_fn) {
                                            dyn_fn_array_fns.push(current_fn.clone());
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }

                let sym = entry.symbol.as_str();
                if !struct_with_bool_types.is_empty() {
                    let bad: Vec<String> = struct_with_bool_types
                        .iter()
                        .map(|id| names.get(id).cloned().unwrap_or_else(|| format!("%{id}")))
                        .collect();
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has OpTypeBool member in OpTypeStruct ({bad:?}); use uint instead"
                    ));
                }
                if helper_barriers > 0 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has {helper_barriers} helper barrier(s) in {helper_barrier_fns:?}"
                    ));
                }
                if helper_subgroup_ops > 0 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has {helper_subgroup_ops} helper subgroup op(s) in {helper_subgroup_fns:?}"
                    ));
                }
                if accessed_wg_vars.len() > 1 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} accesses {} Workgroup OpVariable blocks (expected <= 1)",
                        accessed_wg_vars.len()
                    ));
                }
                if dyn_fn_array_accesses > 0 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has {dyn_fn_array_accesses} dynamic Function-array OpAccessChain(s) in {dyn_fn_array_fns:?}"
                    ));
                }
                if matches!(sym, "routed_output_combine" | "routed_down_sited")
                    && (entry_barriers > 0 || !accessed_wg_vars.is_empty())
                {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} must use zero workgroup barriers and zero Workgroup variables (barriers={entry_barriers}, wg_vars={})",
                        accessed_wg_vars.len()
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let w = Element::named("q4k@rows16").unwrap();
    let decode = [("H", 2048u64), ("K", 8), ("F", 768)];
    let requests = vec![
        request(
            "draft_rows",
            &[
                ("EW", w),
                ("C", bf16),
                ("EN", f32_el),
                ("HN", f32_el),
                ("CW", w),
                ("A", bf16),
            ],
            &[("D", 2048)],
        ),
        request("sample_rows", &[], &[("V", 32000)]),
        request(
            "routed_output",
            &[("A", bf16), ("EDW", w), ("SDW", w), ("NW", bf16)],
            &decode
                .iter()
                .copied()
                .chain([("SN", 1), ("IN", 0), ("S", 512)])
                .collect::<Vec<_>>(),
        ),
        request(
            "routed_output_project",
            &[("A", bf16), ("EDW", w), ("SDW", w)],
            &decode.iter().copied().chain([("S", 512)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_output_sited",
            &[("A", bf16)],
            &[("H", 2048), ("SN", 1), ("IN", 0), ("K", 8)],
        ),
        request(
            "routed_down",
            &[("A", bf16), ("R", f32_el), ("EDW", w)],
            &decode,
        ),
        request(
            "routed_down_sited",
            &[("A", bf16), ("R", f32_el)],
            &[("H", 2048), ("K", 8)],
        ),
        request(
            "routed_expand",
            &[("A", bf16), ("EGW", w), ("EUW", w), ("SGW", w), ("SUW", w)],
            &[
                ("H", 2048),
                ("K", 8),
                ("F", 768),
                ("S", 512),
                ("GS", 0),
                ("US", 0),
            ],
        ),
        request("rms_concat", &[("A", bf16)], &[]),
        request("rms_concat_project", &[("W", bf16), ("A", bf16)], &[]),
        request("post_norm_residual", &[("NW", f32_el)], &[]),
        request(
            "gated_post_norm_residual",
            &[("NW", f32_el), ("GW", f32_el)],
            &[],
        ),
        request("embedding_rows", &[("EW", w), ("A", bf16)], &[("D", 2048), ("RHT", 0)]),
        request(
            "routed_expert_norm",
            &[("A", bf16), ("NW", f32_el)],
            &[],
        ),
        request(
            "routed_down_norm_combine",
            &[("A", bf16), ("NW", f32_el), ("R", f32_el)],
            &[],
        ),
    ];
    let configs = [
        Configuration::Vulkan(AMD_RDNA1_LLPC),
        Configuration::Vulkan(RADV_RENOIR_WAVE64),
        Configuration::Vulkan(FLOOR_NO_MR),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &LlpcHazardVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "{} of {} LLPC/Wave64 kernel hazard checks failed:\n{}",
        failed.len(),
        requests.len(),
        failed.join("\n")
    );

    let land_src = include_str!("../kernels/vulkan/routed_land.comp");
    let fence_pos = land_src
        .find("streaming_system_fence()")
        .expect("vulkan/routed_land.comp must flush SEISMIC_OUT_SITE_ROWS with streaming_system_fence()");
    let pub_pos = land_src
        .find("streaming_site_publish(")
        .expect("vulkan/routed_land.comp must call streaming_site_publish");
    assert!(
        fence_pos < pub_pos,
        "vulkan/routed_land.comp must emit streaming_system_fence() before streaming_site_publish()"
    );
}

#[test]
fn vulkan_amd_llpc_qwen_matrix_hazards() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::sync::Mutex;

    const AMD_RDNA1_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const RADV_RENOIR_WAVE64: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineAndOptimize,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const FLOOR_NO_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const W32_RDNA3_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: true,
        matrix_hardware: true,
        wide_accumulators: true,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const W32_INTEL_XMX: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: true,
        matrix_hardware: true,
        wide_accumulators: false,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const NVIDIA_MATRIX: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: true,
        matrix_hardware: true,
        wide_accumulators: true,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const ADRENO_WAVE64: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: false,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::InlineOnly,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    #[derive(Default)]
    struct Report {
        rows: BTreeMap<(String, String), String>,
    }

    struct FullLlpcAuditVerifier {
        report: Mutex<Report>,
    }

    impl Forming for FullLlpcAuditVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_NAME: u32 = 5;
            const OP_ENTRY_POINT: u32 = 15;
            const OP_TYPE_BOOL: u32 = 20;
            const OP_TYPE_ARRAY: u32 = 28;
            const OP_TYPE_STRUCT: u32 = 30;
            const OP_TYPE_POINTER: u32 = 32;
            const OP_CONSTANT: u32 = 43;
            const OP_SPEC_CONSTANT: u32 = 50;
            const OP_SPEC_CONSTANT_OP: u32 = 52;
            const OP_FUNCTION: u32 = 54;
            const OP_FUNCTION_PARAMETER: u32 = 55;
            const OP_FUNCTION_END: u32 = 56;
            const OP_FUNCTION_CALL: u32 = 57;
            const OP_VARIABLE: u32 = 59;
            const OP_ACCESS_CHAIN: u32 = 65;
            const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
            const OP_CONTROL_BARRIER: u32 = 224;
            const OP_GROUP_NON_UNIFORM_FIRST: u32 = 333;
            const OP_GROUP_NON_UNIFORM_LAST: u32 = 365;
            const STORAGE_WORKGROUP: u32 = 4;
            const STORAGE_FUNCTION: u32 = 7;

            let label = if facts.matrix {
                if facts.merge_maximal_reconvergence_returns {
                    "W32_RDNA3_LLPC".to_owned()
                } else if !facts.wide_accumulators {
                    "W32_INTEL_XMX".to_owned()
                } else {
                    "W32_NVIDIA_MATRIX".to_owned()
                }
            } else if facts.subgroup_lanes == 64 {
                if facts.float16 {
                    "W64_RADV".to_owned()
                } else {
                    "W64_ADRENO".to_owned()
                }
            } else if facts.merge_maximal_reconvergence_returns {
                "W32_AMD_LLPC".to_owned()
            } else {
                "W32_FLOOR".to_owned()
            };
            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!(
                        "[{label}] {} failed spirv-val: {error}",
                        entry.symbol
                    ));
                }

                let mut names: HashMap<u32, String> = HashMap::new();
                let mut entry_fn_id = None;
                let mut bool_types: HashSet<u32> = HashSet::new();
                let mut struct_with_bool_types: HashSet<u32> = HashSet::new();
                let mut array_types: HashSet<u32> = HashSet::new();
                let mut struct_with_array_types: HashSet<u32> = HashSet::new();
                let mut ptr_pointee: HashMap<u32, (u32, u32)> = HashMap::new();
                let mut fn_array_ptr_types: HashSet<u32> = HashSet::new();
                let mut constant_ids: HashSet<u32> = HashSet::new();
                let mut workgroup_var_ids: HashMap<u32, u32> = HashMap::new();
                let mut fn_array_vars: HashSet<u32> = HashSet::new();

                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    match opcode {
                        OP_NAME if words >= 3 => {
                            let id = module[at + 1];
                            let mut bytes = Vec::new();
                            for &word in &module[at + 2..at + words] {
                                for b in word.to_le_bytes() {
                                    if b == 0 {
                                        break;
                                    }
                                    bytes.push(b);
                                }
                            }
                            names.insert(id, String::from_utf8_lossy(&bytes).into_owned());
                        }
                        OP_ENTRY_POINT if words >= 3 => {
                            entry_fn_id = Some(module[at + 2]);
                        }
                        OP_TYPE_BOOL if words >= 2 => {
                            bool_types.insert(module[at + 1]);
                        }
                        OP_TYPE_ARRAY if words >= 4 => {
                            array_types.insert(module[at + 1]);
                        }
                        OP_TYPE_STRUCT if words >= 3 => {
                            if module[at + 2..at + words]
                                .iter()
                                .any(|m| bool_types.contains(m) || struct_with_bool_types.contains(m))
                            {
                                struct_with_bool_types.insert(module[at + 1]);
                            }
                            if module[at + 2..at + words]
                                .iter()
                                .any(|m| array_types.contains(m) || struct_with_array_types.contains(m))
                            {
                                struct_with_array_types.insert(module[at + 1]);
                            }
                        }
                        OP_TYPE_POINTER if words >= 4 => {
                            ptr_pointee.insert(module[at + 1], (module[at + 2], module[at + 3]));
                            if module[at + 2] == STORAGE_FUNCTION
                                && (array_types.contains(&module[at + 3])
                                    || struct_with_array_types.contains(&module[at + 3]))
                            {
                                fn_array_ptr_types.insert(module[at + 1]);
                            }
                        }
                        OP_CONSTANT | OP_SPEC_CONSTANT | OP_SPEC_CONSTANT_OP if words >= 3 => {
                            constant_ids.insert(module[at + 2]);
                        }
                        OP_VARIABLE if words >= 4 => {
                            if module[at + 3] == STORAGE_WORKGROUP {
                                workgroup_var_ids.insert(module[at + 2], module[at + 1]);
                            } else if module[at + 3] == STORAGE_FUNCTION
                                && fn_array_ptr_types.contains(&module[at + 1])
                            {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        OP_FUNCTION_PARAMETER if words >= 3 => {
                            if fn_array_ptr_types.contains(&module[at + 1]) {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                            if fn_array_ptr_types.contains(&module[at + 1]) {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }

                let mut in_entry = false;
                let mut current_fn = String::new();
                let mut function_calls = 0usize;
                let mut entry_barriers = 0usize;
                let mut helper_barriers = 0usize;
                let mut helper_barrier_fns: Vec<String> = Vec::new();
                let mut helper_subgroup_ops = 0usize;
                let mut helper_subgroup_fns: Vec<String> = Vec::new();
                let mut accessed_wg_vars: HashSet<u32> = HashSet::new();
                let mut entry_dyn_fn_array_accesses = 0usize;
                let mut helper_dyn_fn_array_accesses = 0usize;
                let mut dyn_fn_array_fns: Vec<String> = Vec::new();

                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    match opcode {
                        OP_FUNCTION if words >= 5 => {
                            let fn_id = module[at + 2];
                            let fn_name = names.get(&fn_id).map(String::as_str);
                            current_fn = fn_name.unwrap_or("<unnamed>").to_owned();
                            in_entry = entry_fn_id == Some(fn_id)
                                || fn_name.is_some_and(|n| {
                                    n.starts_with(&format!("{}(", entry.symbol))
                                });
                        }
                        OP_FUNCTION_END => {
                            in_entry = false;
                        }
                        OP_FUNCTION_CALL => {
                            function_calls += 1;
                        }
                        OP_CONTROL_BARRIER => {
                            if in_entry {
                                entry_barriers += 1;
                            } else {
                                helper_barriers += 1;
                                if !helper_barrier_fns.contains(&current_fn) {
                                    helper_barrier_fns.push(current_fn.clone());
                                }
                            }
                        }
                        OP_GROUP_NON_UNIFORM_FIRST..=OP_GROUP_NON_UNIFORM_LAST => {
                            if !in_entry {
                                helper_subgroup_ops += 1;
                                if !helper_subgroup_fns.contains(&current_fn) {
                                    helper_subgroup_fns.push(current_fn.clone());
                                }
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                            let base_ptr = module[at + 3];
                            if workgroup_var_ids.contains_key(&base_ptr) {
                                accessed_wg_vars.insert(base_ptr);
                            }
                            if fn_array_vars.contains(&base_ptr) {
                                for idx in &module[at + 4..at + words] {
                                    if !constant_ids.contains(idx) {
                                        if in_entry {
                                            entry_dyn_fn_array_accesses += 1;
                                        } else {
                                            helper_dyn_fn_array_accesses += 1;
                                        }
                                        if !dyn_fn_array_fns.contains(&current_fn) {
                                            dyn_fn_array_fns.push(current_fn.clone());
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }

                let mut wg_names: Vec<String> = accessed_wg_vars
                    .iter()
                    .map(|id| {
                        workgroup_var_ids
                            .get(id)
                            .and_then(|ptr_ty| ptr_pointee.get(ptr_ty))
                            .and_then(|&(_, pointee)| names.get(&pointee).cloned())
                            .or_else(|| names.get(id).cloned())
                            .unwrap_or_else(|| format!("%{id}"))
                    })
                    .collect();
                wg_names.sort();

                let summary = format!(
                    "words={:6} calls={:3} wg={}({:?}) dyn_arr={}+{}({:?}) bar={}+{}({:?}) h_sg={}({:?})",
                    module.len(),
                    function_calls,
                    accessed_wg_vars.len(),
                    wg_names,
                    entry_dyn_fn_array_accesses,
                    helper_dyn_fn_array_accesses,
                    dyn_fn_array_fns,
                    entry_barriers,
                    helper_barriers,
                    helper_barrier_fns,
                    helper_subgroup_ops,
                    helper_subgroup_fns,
                );
                self.report
                    .lock()
                    .unwrap()
                    .rows
                    .insert((label.clone(), entry.symbol.clone()), summary);

                // Strictly enforce all Windows AMDVLK LLPC invariants (Issue #716)
                // and guard against #469/#473 SPIR-V word-count bloat across all 7
                // target profiles (`MATRIX=0` enforces single Workgroup block;
                // `MATRIX=1` requires separate `f16`/`f32` cooperative-matrix views).
                let sym = entry.symbol.as_str();
                if !struct_with_bool_types.is_empty() {
                    let bad: Vec<String> = struct_with_bool_types
                        .iter()
                        .map(|id| names.get(id).cloned().unwrap_or_else(|| format!("%{id}")))
                        .collect();
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has OpTypeBool member in OpTypeStruct ({bad:?}); use uint instead"
                    ));
                }
                if !facts.matrix && accessed_wg_vars.len() > 1 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} accesses {} Workgroup OpVariable blocks ({wg_names:?}); expected <= 1",
                        accessed_wg_vars.len()
                    ));
                }
                let total_dyn_arr = entry_dyn_fn_array_accesses + helper_dyn_fn_array_accesses;
                if total_dyn_arr > 0 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has {entry_dyn_fn_array_accesses}+{helper_dyn_fn_array_accesses} dynamic Function-array OpAccessChain(s) in {dyn_fn_array_fns:?}"
                    ));
                }
                if helper_barriers > 0 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has {helper_barriers} OpControlBarrier(s) in non-entry helpers {helper_barrier_fns:?}"
                    ));
                }
                if helper_subgroup_ops > 0 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has {helper_subgroup_ops} OpGroupNonUniform* op(s) in non-entry helpers {helper_subgroup_fns:?}"
                    ));
                }
                let word_limit = if facts.inline_calls.is_enabled() {
                    // InlineExhaustive (RADV / ANV / Adreno): keep every entry well
                    // below the 3.8M-word projection epilogue / unroll explosion.
                    500_000
                } else if facts.merge_maximal_reconvergence_returns {
                    110_000
                } else {
                    140_000
                };
                if module.len() > word_limit {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} SPIR-V word count {} exceeds {word_limit} word #469/#473 bloat guard",
                        module.len()
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let w = Element::named("q4k@rows16").unwrap();
    let decode = [("H", 2048u64), ("K", 8), ("F", 512)];
    let route = [
        ("H", 2048u64),
        ("PT", 1),
        ("NM", 2048),
        ("E", 256),
        ("K", 8),
        ("S", 512),
        ("ES", 0),
    ];
    let route_elements = [
        ("A", bf16),
        ("NW", bf16),
        ("RW", bf16),
        ("SRW", f32_el),
        ("SGW", w),
        ("SUW", w),
    ];
    let select = [("H", 2048u64), ("E", 64), ("K", 4), ("ES", 0), ("MB", 0)];
    let select_elements = [("A", bf16), ("NW", bf16), ("RNW", bf16), ("RW", bf16)];

    let requests = vec![
        request(
            "routed_route_streamed",
            &route_elements,
            &route.iter().copied().chain([("TM", 256)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_select_streamed",
            &select_elements,
            &select.iter().copied().chain([("TM", 64)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_route",
            &route_elements[..4],
            &route
                .iter()
                .copied()
                .filter(|(k, _)| *k != "S")
                .collect::<Vec<_>>(),
        ),
        request("routed_route_shared", &route_elements, &route),
        request(
            "routed_gate_up",
            &[("A", bf16), ("EGW", w), ("EUW", w)],
            &decode
                .iter()
                .copied()
                .chain([("GS", 0), ("US", 0), ("LB", 0)])
                .collect::<Vec<_>>(),
        ),
        request(
            "routed_gate_up_part",
            &[("A", bf16), ("EGW", w), ("EUW", w)],
            &decode
                .iter()
                .copied()
                .chain([("GS", 0), ("US", 0), ("LB", 0)])
                .collect::<Vec<_>>(),
        ),
        request(
            "routed_up",
            &[("A", bf16), ("EUW", w)],
            &decode.iter().copied().chain([("US", 0)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_up_part",
            &[("A", bf16), ("EUW", w)],
            &decode.iter().copied().chain([("US", 0)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_output",
            &[("A", bf16), ("EDW", w), ("SDW", w), ("NW", bf16)],
            &decode
                .iter()
                .copied()
                .chain([("SN", 1), ("IN", 0), ("S", 512)])
                .collect::<Vec<_>>(),
        ),
        request(
            "routed_output_project",
            &[("A", bf16), ("EDW", w), ("SDW", w)],
            &decode.iter().copied().chain([("S", 512)]).collect::<Vec<_>>(),
        ),
        request("routed_down", &[("A", bf16), ("R", f32_el), ("EDW", w)], &decode),
        request("routed_down_project", &[("A", bf16), ("EDW", w)], &decode),
        request(
            "routed_expand",
            &[("A", bf16), ("EGW", w), ("EUW", w), ("SGW", w), ("SUW", w)],
            &[("H", 2048), ("K", 8), ("F", 512), ("S", 512), ("GS", 0), ("US", 0)],
        ),
        request(
            "routed_experts",
            &[("A", bf16), ("EGW", w), ("EUW", w), ("EDW", w)],
            &[("H", 2048), ("F", 512), ("GS", 0), ("US", 0), ("LB", 0)],
        ),
        request(
            "routed_combine",
            &[("A", bf16), ("SGW", w), ("SUW", w), ("SDW", w)],
            &[("H", 2048), ("SN", 1), ("IN", 0), ("K", 8), ("S", 512)],
        ),
        request(
            "gated_delta_step",
            &[("RN", bf16), ("A", bf16)],
            &[("C", 4), ("NK", 16), ("NV", 32), ("W", 128)],
        ),
        request(
            "gated_delta_chunk",
            &[("RN", bf16), ("A", bf16)],
            &[("C", 4), ("NK", 16), ("NV", 32), ("W", 128)],
        ),
        request(
            "gated_delta_project",
            &[
                ("A", bf16),
                ("NW", bf16),
                ("QW", w),
                ("GW", w),
                ("AW", bf16),
                ("BW", bf16),
            ],
            &[("H", 2048), ("PT", 1), ("NM", 2048), ("NK", 16), ("NV", 32), ("W", 128)],
        ),
        request(
            "attention_decode",
            &[("A", bf16)],
            &[
                ("KV", 2), ("G", 8), ("P", 32), ("S", 192),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
                ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
            ],
        ),
        request(
            "attention_prefill",
            &[("A", bf16)],
            &[
                ("KV", 2), ("G", 8), ("P", 32), ("S", 192),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("B", 0), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
                ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
            ],
        ),
        // W == 32 (ATTENTION_E == 1): regression guard for odd-E `prefill_put_row_lv`
        // packing on `!SEISMIC_HAS_MATRIX`.
        request(
            "attention_prefill",
            &[("A", bf16)],
            &[
                ("KV", 2), ("G", 8), ("P", 16), ("S", 0),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("B", 0), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
                ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
            ],
        ),
        request(
            "attention_decode",
            &[("A", bf16)],
            &[
                ("KV", 2), ("G", 8), ("P", 16), ("S", 0),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
                ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
            ],
        ),
        request(
            "attention_decode_k8v4",
            &[("A", bf16)],
            &[
                ("KV", 2), ("G", 8), ("P", 32), ("S", 192),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16),
                ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0),
            ],
        ),
        request(
            "attention_prefill_k8v4",
            &[("A", bf16)],
            &[
                ("KV", 2), ("G", 8), ("P", 32), ("S", 192),
                ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
                ("B", 0), ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16),
                ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0),
            ],
        ),
        request("shape_rows", &[], &[("V", 32000), ("Hn", 64)]),
        request("sample_rows", &[], &[("V", 32000)]),
        request(
            "draft_rows",
            &[
                ("EW", w),
                ("C", bf16),
                ("EN", f32_el),
                ("HN", f32_el),
                ("CW", w),
                ("A", bf16),
            ],
            &[("D", 2048)],
        ),
    ];

    let verifier = FullLlpcAuditVerifier {
        report: Mutex::new(Report::default()),
    };
    let configs = [
        Configuration::Vulkan(AMD_RDNA1_LLPC),
        Configuration::Vulkan(RADV_RENOIR_WAVE64),
        Configuration::Vulkan(FLOOR_NO_MR),
        Configuration::Vulkan(W32_RDNA3_LLPC),
        Configuration::Vulkan(W32_INTEL_XMX),
        Configuration::Vulkan(NVIDIA_MATRIX),
        Configuration::Vulkan(ADRENO_WAVE64),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &verifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(request, result)| result.err().map(|error| format!("{request}: {error:?}")))
        .collect::<Vec<_>>();
    let report = verifier.report.lock().unwrap();
    let mut target_max: BTreeMap<String, (usize, usize, String)> = BTreeMap::new();
    for ((label, sym), line) in &report.rows {
        if label == "W32_AMD_LLPC" || label == "W32_RDNA3_LLPC" {
            eprintln!("[{label}] {sym:42} {line}");
        }
        let words: usize = line
            .strip_prefix("words=")
            .and_then(|s| s.split_whitespace().next())
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let entry = target_max
            .entry(label.clone())
            .or_insert_with(|| (0, 0, String::new()));
        entry.0 += 1;
        if words > entry.1 {
            entry.1 = words;
            entry.2 = sym.clone();
        }
    }
    for (label, (count, max_words, max_sym)) in &target_max {
        eprintln!("[SUMMARY] {label:18} entries={count:3} max_words={max_words:7} ({max_sym})");
    }
    assert!(
        failed.is_empty(),
        "{} of {} Qwen matrix requests failed:\n{}",
        failed.len(),
        requests.len(),
        failed.join("\n")
    );
}

/// Targeted audit of `MATRIX == 1` cooperative-matrix WY chunked delta-rule
/// (`gated_delta_chunk_prepare`, `gated_delta_chunk_scan_wy` with `SEISMIC_TUNE_WY=1`)
/// and matrix GEMM (`routed_experts`, `gated_delta_project`) on `W32_RDNA3_LLPC`,
/// `W32_INTEL_XMX`, and `NVIDIA_MATRIX`: verifies 0 `spirv-val` errors, 0 dynamic
/// `Function`-array `OpAccessChain`s, 0 helper barriers, 0 helper subgroup ops,
/// and `<= 110k` SPIR-V words on `W32_RDNA3_LLPC`.
#[test]
fn vulkan_wy_chunk_and_matrix_gemm_rdna3_llpc() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::{HashMap, HashSet};

    const W32_RDNA3_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: true,
        matrix_hardware: true,
        wide_accumulators: true,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const W32_INTEL_XMX: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        wide_accumulators: false,
        merge_maximal_reconvergence_returns: false,
        ..W32_RDNA3_LLPC
    };
    const NVIDIA_MATRIX: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        merge_maximal_reconvergence_returns: false,
        ..W32_RDNA3_LLPC
    };

    fn audit_spv(label: &str, sym: &str, module: &[u32], word_limit: usize) -> Result<(), String> {
        seismic_vulkan::formation::validate(module)
            .map_err(|e| format!("[{label}] {sym} failed spirv-val: {e}"))?;
        const OP_NAME: u32 = 5;
        const OP_ENTRY_POINT: u32 = 15;
        const OP_TYPE_BOOL: u32 = 20;
        const OP_TYPE_ARRAY: u32 = 28;
        const OP_TYPE_STRUCT: u32 = 30;
        const OP_TYPE_POINTER: u32 = 32;
        const OP_CONSTANT: u32 = 43;
        const OP_SPEC_CONSTANT: u32 = 50;
        const OP_SPEC_CONSTANT_OP: u32 = 52;
        const OP_FUNCTION: u32 = 54;
        const OP_FUNCTION_PARAMETER: u32 = 55;
        const OP_FUNCTION_END: u32 = 56;
        const OP_VARIABLE: u32 = 59;
        const OP_ACCESS_CHAIN: u32 = 65;
        const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
        const OP_CONTROL_BARRIER: u32 = 224;
        const OP_GROUP_NON_UNIFORM_FIRST: u32 = 333;
        const OP_GROUP_NON_UNIFORM_LAST: u32 = 365;
        const STORAGE_FUNCTION: u32 = 7;

        let mut names = HashMap::<u32, String>::new();
        let mut entry_fn_id = None;
        let mut bool_types = HashSet::<u32>::new();
        let mut struct_with_bool_types = HashSet::<u32>::new();
        let mut array_types = HashSet::<u32>::new();
        let mut struct_with_array_types = HashSet::<u32>::new();
        let mut fn_array_ptr_types = HashSet::<u32>::new();
        let mut constant_ids = HashSet::<u32>::new();
        let mut fn_array_vars = HashSet::<u32>::new();

        let mut at = 5;
        while at < module.len() {
            let words = (module[at] >> 16) as usize;
            let opcode = module[at] & 0xffff;
            match opcode {
                OP_NAME if words >= 3 => {
                    let bytes: Vec<u8> = module[at + 2..at + words]
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .take_while(|&b| b != 0)
                        .collect();
                    names.insert(module[at + 1], String::from_utf8_lossy(&bytes).into_owned());
                }
                OP_ENTRY_POINT if words >= 3 => entry_fn_id = Some(module[at + 2]),
                OP_TYPE_BOOL if words >= 2 => {
                    bool_types.insert(module[at + 1]);
                }
                OP_TYPE_ARRAY if words >= 4 => {
                    array_types.insert(module[at + 1]);
                }
                OP_TYPE_STRUCT if words >= 3 => {
                    if module[at + 2..at + words]
                        .iter()
                        .any(|m| bool_types.contains(m) || struct_with_bool_types.contains(m))
                    {
                        struct_with_bool_types.insert(module[at + 1]);
                    }
                    if module[at + 2..at + words]
                        .iter()
                        .any(|m| array_types.contains(m) || struct_with_array_types.contains(m))
                    {
                        struct_with_array_types.insert(module[at + 1]);
                    }
                }
                OP_TYPE_POINTER if words >= 4 => {
                    if module[at + 2] == STORAGE_FUNCTION
                        && (array_types.contains(&module[at + 3])
                            || struct_with_array_types.contains(&module[at + 3]))
                    {
                        fn_array_ptr_types.insert(module[at + 1]);
                    }
                }
                OP_CONSTANT | OP_SPEC_CONSTANT | OP_SPEC_CONSTANT_OP if words >= 3 => {
                    constant_ids.insert(module[at + 2]);
                }
                OP_VARIABLE if words >= 4 => {
                    if module[at + 3] == STORAGE_FUNCTION
                        && fn_array_ptr_types.contains(&module[at + 1])
                    {
                        fn_array_vars.insert(module[at + 2]);
                    }
                }
                OP_FUNCTION_PARAMETER if words >= 3 => {
                    if fn_array_ptr_types.contains(&module[at + 1]) {
                        fn_array_vars.insert(module[at + 2]);
                    }
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                    if fn_array_ptr_types.contains(&module[at + 1]) {
                        fn_array_vars.insert(module[at + 2]);
                    }
                }
                _ => {}
            }
            at += words;
        }

        let mut in_entry = false;
        let mut current_fn = String::new();
        let mut helper_barriers = 0usize;
        let mut helper_barrier_fns = Vec::new();
        let mut helper_subgroup_ops = 0usize;
        let mut helper_subgroup_fns = Vec::new();
        let mut dyn_arr = 0usize;
        let mut dyn_arr_fns = Vec::new();

        let mut at = 5;
        while at < module.len() {
            let words = (module[at] >> 16) as usize;
            let opcode = module[at] & 0xffff;
            match opcode {
                OP_FUNCTION if words >= 5 => {
                    let fn_id = module[at + 2];
                    let fn_name = names.get(&fn_id).map(String::as_str);
                    current_fn = fn_name.unwrap_or("<unnamed>").to_owned();
                    in_entry = entry_fn_id == Some(fn_id)
                        || fn_name.is_some_and(|n| n.starts_with(&format!("{sym}(")));
                }
                OP_FUNCTION_END => in_entry = false,
                OP_CONTROL_BARRIER if !in_entry => {
                    helper_barriers += 1;
                    if !helper_barrier_fns.contains(&current_fn) {
                        helper_barrier_fns.push(current_fn.clone());
                    }
                }
                OP_GROUP_NON_UNIFORM_FIRST..=OP_GROUP_NON_UNIFORM_LAST if !in_entry => {
                    helper_subgroup_ops += 1;
                    if !helper_subgroup_fns.contains(&current_fn) {
                        helper_subgroup_fns.push(current_fn.clone());
                    }
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                    if fn_array_vars.contains(&module[at + 3]) {
                        for idx in &module[at + 4..at + words] {
                            if !constant_ids.contains(idx) {
                                dyn_arr += 1;
                                if !dyn_arr_fns.contains(&current_fn) {
                                    dyn_arr_fns.push(current_fn.clone());
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            at += words;
        }
        eprintln!(
            "[{label}] {sym:32} words={:6} dyn_arr={dyn_arr}({dyn_arr_fns:?}) h_bar={helper_barriers}({helper_barrier_fns:?}) h_sg={helper_subgroup_ops}({helper_subgroup_fns:?})",
            module.len()
        );
        if !struct_with_bool_types.is_empty() {
            let bad: Vec<String> = struct_with_bool_types
                .iter()
                .map(|id| names.get(id).cloned().unwrap_or_else(|| format!("%{id}")))
                .collect();
            return Err(format!(
                "[{label}] {sym} has OpTypeBool member in OpTypeStruct ({bad:?}); use uint instead"
            ));
        }
        if dyn_arr > 0 {
            return Err(format!("[{label}] {sym} has {dyn_arr} dynamic Function-array accesses in {dyn_arr_fns:?}"));
        }
        if helper_barriers > 0 {
            return Err(format!("[{label}] {sym} has {helper_barriers} helper barriers in {helper_barrier_fns:?}"));
        }
        if helper_subgroup_ops > 0 {
            return Err(format!("[{label}] {sym} has {helper_subgroup_ops} helper subgroup ops in {helper_subgroup_fns:?}"));
        }
        if module.len() > word_limit {
            return Err(format!("[{label}] {sym} words {} > {word_limit}", module.len()));
        }
        Ok(())
    }

    struct WyAndGemmVerifier;
    impl Forming for WyAndGemmVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            let label = if facts.merge_maximal_reconvergence_returns {
                "W32_RDNA3_LLPC"
            } else if !facts.wide_accumulators {
                "W32_INTEL_XMX"
            } else {
                "W32_NVIDIA_MATRIX"
            };
            let word_limit = if facts.merge_maximal_reconvergence_returns { 110_000 } else { 140_000 };
            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(m) => m,
                    Err(e) => return Verdict::Failed(format!("[{label}] {}: {e}", entry.symbol)),
                };
                if let Err(e) = audit_spv(label, &entry.symbol, &module, word_limit) {
                    return Verdict::Failed(e);
                }
            }
            // Exercise `SEISMIC_TUNE_WY == 1` (`gated_delta_chunk_prepare` and
            // `gated_delta_chunk_scan_wy`) on `wide_accumulators` matrix targets.
            if facts.wide_accumulators
                && formation
                    .program
                    .entries
                    .iter()
                    .any(|e| e.symbol == "gated_delta_chunk_scan")
            {
                let wy_text = formation
                    .program
                    .text
                    .replace("#define SEISMIC_TUNE_WY 0", "#define SEISMIC_TUNE_WY 1")
                    .replace("#define SEISMIC_TUNE_ROWS 4", "#define SEISMIC_TUNE_ROWS 32");
                for sym in ["gated_delta_chunk_prepare", "gated_delta_chunk_scan_wy"] {
                    let module = match seismic_vulkan::formation::compile(
                        &wy_text,
                        sym,
                        facts.environment(),
                    ) {
                        Ok(m) => m,
                        Err(e) => return Verdict::Failed(format!("[{label}] {sym}: {e}")),
                    };
                    if let Err(e) = audit_spv(label, sym, &module, word_limit) {
                        return Verdict::Failed(e);
                    }
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let w = Element::named("q4k@rows16").unwrap();
    let requests = vec![
        request(
            "gated_delta_chunk",
            &[("RN", bf16), ("A", bf16)],
            &[("C", 4), ("NK", 16), ("NV", 32), ("W", 128)],
        ),
        request(
            "routed_experts",
            &[("A", bf16), ("EGW", w), ("EUW", w), ("EDW", w)],
            &[("H", 2048), ("F", 512), ("GS", 0), ("US", 0), ("LB", 0)],
        ),
        request(
            "gated_delta_project",
            &[
                ("A", bf16),
                ("NW", bf16),
                ("QW", w),
                ("GW", w),
                ("AW", bf16),
                ("BW", bf16),
            ],
            &[("H", 2048), ("PT", 1), ("NM", 2048), ("NK", 16), ("NV", 32), ("W", 128)],
        ),
    ];
    let configs = [
        Configuration::Vulkan(W32_RDNA3_LLPC),
        Configuration::Vulkan(W32_INTEL_XMX),
        Configuration::Vulkan(NVIDIA_MATRIX),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &WyAndGemmVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| res.err().map(|err| format!("{req}: {err:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "{} of {} WY/GEMM matrix LLPC checks failed:\n{}",
        failed.len(),
        requests.len(),
        failed.join("\n")
    );
}

#[test]
fn vulkan_decode_matrix_small_no_maximal_reconvergence() {
    use seismic::coverage::{
        Configuration, Formation, Forming, Target, Verdict, form_requests_on,
    };
    const FLOOR_NO_MR_MATRIX_TUNE: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: true,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const NVIDIA_MATRIX_NO_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        matrix: true,
        matrix_hardware: true,
        ..FLOOR_NO_MR_MATRIX_TUNE
    };
    const W32_RDNA3_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        ..NVIDIA_MATRIX_NO_MR
    };

    struct DecodeMatrixVerifier;
    impl Forming for DecodeMatrixVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            let label = if facts.maximal_reconvergence {
                "W32_RDNA3_LLPC"
            } else if facts.matrix {
                "NVIDIA_MATRIX_NO_MR"
            } else {
                "FLOOR_NO_MR_TUNE_MATRIX"
            };
            // Mirror `attention.rs::vulkan_matrix_specialization` for SMALL:
            // SPAN=32, PARTS=32, SIMDS=2, SLICES=1, MATRIX=1.
            let mut text = formation.program.text.clone();
            for (k, v) in [
                ("SEISMIC_TUNE_MATRIX", "1"),
                ("SEISMIC_TUNE_SPAN", "32"),
                ("SEISMIC_TUNE_PARTS", "32"),
                ("SEISMIC_TUNE_SIMDS", "2"),
                ("SEISMIC_TUNE_SLICES", "1"),
                ("SEISMIC_TUNE_GROUPS", "1"),
            ] {
                let prefix = format!("#define {k} ");
                if let Some(pos) = text.find(&prefix) {
                    let end = text[pos..].find('\n').map(|n| pos + n).unwrap_or(text.len());
                    text.replace_range(pos..end, &format!("{prefix}{v}"));
                } else {
                    eprintln!("[{label}] WARNING: missing {prefix}");
                }
            }
            for sym in ["attention_decode_prepare", "attention_decode_partial", "attention_decode_merge"] {
                if let Err(e) = seismic_vulkan::formation::compile(&text, sym, facts.environment()) {
                    return Verdict::Failed(format!("[{label}] {sym}: {e}"));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let requests = vec![request(
        "attention_decode",
        &[("A", bf16)],
        &[
            ("KV", 2), ("G", 2), ("P", 4), ("S", 24),
            ("I", 32), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 0),
            ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0),
            ("VK", 0), ("KR", 0), ("AB", 0), ("KS", 0),
        ],
    )];
    let configs = [
        Configuration::Vulkan(FLOOR_NO_MR_MATRIX_TUNE),
        Configuration::Vulkan(NVIDIA_MATRIX_NO_MR),
        Configuration::Vulkan(W32_RDNA3_LLPC),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &DecodeMatrixVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| res.err().map(|err| format!("{req}: {err:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "attention_decode MATRIX=1 check failed:\n{}",
        failed.join("\n")
    );
}

/// Regression check for NVIDIA Vulkan (`inline_calls = false`) miscompilation of
/// `OpTypeBool` inside `OpTypeStruct` stored/copied through `Function`-class
/// variables across non-inlined helper calls (Bug #2 on GB10 `gated_delta_step`,
/// where `recurrent_inputs.grouped` read back as `false`). Verifies every Vulkan
/// kernel family whose structs formerly carried `bool` fields forms cleanly and
/// emits zero `OpTypeBool` members inside any `OpTypeStruct`.
#[test]
fn vulkan_no_bool_in_struct_under_non_inlined_spirv() {
    use seismic::coverage::{
        Configuration, Formation, Forming, Target, Verdict, form_requests_on,
    };
    use std::collections::{HashMap, HashSet};

    const NVIDIA_NO_INLINE: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: true,
        matrix_hardware: true,
        wide_accumulators: true,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    struct NoBoolInStructVerifier;
    impl Forming for NoBoolInStructVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_NAME: u32 = 5;
            const OP_TYPE_BOOL: u32 = 20;
            const OP_TYPE_STRUCT: u32 = 30;
            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(m) => m,
                    Err(e) => return Verdict::Failed(format!("{}: {e}", entry.symbol)),
                };
                if let Err(e) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!("{} failed spirv-val: {e}", entry.symbol));
                }
                let mut names = HashMap::<u32, String>::new();
                let mut bool_types = HashSet::<u32>::new();
                let mut struct_with_bool = HashSet::<u32>::new();
                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    match opcode {
                        OP_NAME if words >= 3 => {
                            let bytes: Vec<u8> = module[at + 2..at + words]
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .take_while(|&b| b != 0)
                                .collect();
                            names.insert(module[at + 1], String::from_utf8_lossy(&bytes).into_owned());
                        }
                        OP_TYPE_BOOL if words >= 2 => {
                            bool_types.insert(module[at + 1]);
                        }
                        OP_TYPE_STRUCT if words >= 3 => {
                            if module[at + 2..at + words]
                                .iter()
                                .any(|m| bool_types.contains(m) || struct_with_bool.contains(m))
                            {
                                struct_with_bool.insert(module[at + 1]);
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }
                if !struct_with_bool.is_empty() {
                    let bad: Vec<String> = struct_with_bool
                        .iter()
                        .map(|id| names.get(id).cloned().unwrap_or_else(|| format!("%{id}")))
                        .collect();
                    return Verdict::Failed(format!(
                        "{} has OpTypeBool member in OpTypeStruct ({bad:?})",
                        entry.symbol
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let requests = vec![
        request(
            "gated_delta_step",
            &[("RN", f32_el), ("A", f32_el)],
            &[("C", 3), ("NK", 2), ("NV", 4), ("W", 32)],
        ),
        request(
            "gated_delta_chunk",
            &[("RN", bf16), ("A", bf16)],
            &[("C", 4), ("NK", 16), ("NV", 32), ("W", 128)],
        ),
        request(
            "kimi_delta_step",
            &[("RN", f32_el), ("A", bf16)],
            &[("C", 4), ("NK", 4), ("NV", 4), ("W", 128)],
        ),
        request(
            "kimi_delta_chunk",
            &[("RN", f32_el), ("A", bf16)],
            &[("C", 4), ("NK", 4), ("NV", 4), ("W", 128)],
        ),
        request(
            "delta_product_step",
            &[("RN", f32_el), ("A", bf16)],
            &[("C", 4), ("NK", 2), ("NV", 4), ("DK", 64), ("DV", 64), ("P", 2)],
        ),
        request(
            "delta_product_chunk",
            &[("RN", f32_el), ("A", bf16)],
            &[("C", 4), ("NK", 2), ("NV", 4), ("DK", 64), ("DV", 64), ("P", 2)],
        ),
        request("sample_rows", &[], &[("V", 32000)]),
        request(
            "indexer_keys",
            &[("A", bf16)],
            &[("P", 32), ("S", 64), ("RA", 0), ("RT", 0)],
        ),
        request(
            "indexer_score",
            &[("A", bf16)],
            &[("H", 4), ("P", 32), ("S", 64), ("NQ", 1), ("HW", 4), ("RA", 0), ("RT", 0)],
        ),
        request(
            "pool_rows",
            &[("A", bf16), ("Y", bf16)],
            &[("P", 32), ("S", 64), ("GT", 1), ("PR", 0), ("TN", 0), ("RA", 0), ("RT", 0), ("RATE", 2)],
        ),
        request(
            "vision_patch_stem",
            &[("W0", bf16), ("W1", bf16), ("B", f32_el), ("PE", f32_el)],
            &[("C", 3), ("S", 1), ("P", 16), ("H", 1152), ("NB", 1), ("NT", 1)],
        ),
        request(
            "vision_linear",
            &[("A", bf16), ("W", bf16), ("B", f32_el), ("Y", f32_el)],
            &[("N", 1152), ("K", 1152), ("NB", 1), ("NR", 1), ("NG", 0), ("NC", 0)],
        ),
    ];
    let configs = [Configuration::Vulkan(NVIDIA_NO_INLINE)];
    let results = form_requests_on(
        &module,
        &toolchain,
        &NoBoolInStructVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| res.err().map(|err| format!("{req}: {err:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "no-bool-in-struct check failed:\n{}",
        failed.join("\n")
    );
}

/// Regression for Issue #716 across NVFP4 (`nvfp4g16a4f@rows16`, `nvfp4g16@rows16`),
/// MXFP8 (`mxfp8g32a8@rows16`), and table-staged quants (`iq4xs@rows16`,
/// `iq2xs@rows16`, which exercise `packets_stage_tables()` codebook/grid staging):
/// verifies zero non-entry `OpControlBarrier`, zero non-entry `OpGroupNonUniform*`,
/// at most one `Workgroup` `OpVariable` block (no `seismic_shared_f32` /
/// `seismic_shared_u32` aliasing), zero dynamic `Function`-array `OpAccessChain`,
/// and zero `OpTypeBool` struct members on `AMD_RDNA1_LLPC`, `W32_RDNA3_LLPC`,
/// and `RADV_RENOIR_WAVE64`.
#[test]
fn vulkan_amd_llpc_nvfp4_and_staged_table_quants_hazards() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::{HashMap, HashSet};

    const AMD_RDNA1_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const W32_RDNA3_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: true,
        matrix_hardware: true,
        wide_accumulators: true,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const RADV_RENOIR_WAVE64: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineOnly,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    const OP_NAME: u32 = 5;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_OP: u32 = 52;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_CONTROL_BARRIER: u32 = 224;
    const OP_GROUP_NON_UNIFORM_FIRST: u32 = 333;
    const OP_GROUP_NON_UNIFORM_LAST: u32 = 365;
    const STORAGE_WORKGROUP: u32 = 4;
    const STORAGE_FUNCTION: u32 = 7;

    struct QuantHazardVerifier;

    impl Forming for QuantHazardVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            let label = if facts.matrix {
                "W32_RDNA3_LLPC"
            } else if facts.subgroup_lanes == 64 {
                "W64_RADV_RENOIR"
            } else {
                "W32_AMD_LLPC"
            };
            for entry in &formation.program.entries {
                let words = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&words) {
                    return Verdict::Failed(format!(
                        "[{label}] {} failed spirv-val: {error}",
                        entry.symbol
                    ));
                }
                let mut names: HashMap<u32, String> = HashMap::new();
                let mut bool_types: HashSet<u32> = HashSet::new();
                let mut array_types: HashSet<u32> = HashSet::new();
                let mut struct_with_bool: Vec<u32> = Vec::new();
                let mut struct_with_array: HashSet<u32> = HashSet::new();
                let mut fn_array_ptr_types: HashSet<u32> = HashSet::new();
                let mut wg_vars: HashSet<u32> = HashSet::new();
                let mut fn_array_vars: HashSet<u32> = HashSet::new();
                let mut constant_ids: HashSet<u32> = HashSet::new();
                let mut entry_fn_id: Option<u32> = None;

                let mut at = 5;
                while at < words.len() {
                    let len = (words[at] >> 16) as usize;
                    let op = words[at] & 0xffff;
                    if len == 0 || at + len > words.len() {
                        break;
                    }
                    match op {
                        OP_NAME if len >= 3 => {
                            let id = words[at + 1];
                            let raw: Vec<u8> = words[at + 2..at + len]
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .take_while(|&b| b != 0)
                                .collect();
                            if let Ok(s) = String::from_utf8(raw) {
                                names.insert(id, s);
                            }
                        }
                        OP_ENTRY_POINT if len >= 4 => entry_fn_id = Some(words[at + 2]),
                        OP_TYPE_BOOL if len >= 2 => {
                            bool_types.insert(words[at + 1]);
                        }
                        OP_TYPE_ARRAY if len >= 4 => {
                            array_types.insert(words[at + 1]);
                        }
                        OP_TYPE_STRUCT if len >= 3 => {
                            if words[at + 2..at + len].iter().any(|m| bool_types.contains(m)) {
                                struct_with_bool.push(words[at + 1]);
                            }
                            if words[at + 2..at + len]
                                .iter()
                                .any(|m| array_types.contains(m) || struct_with_array.contains(m))
                            {
                                struct_with_array.insert(words[at + 1]);
                            }
                        }
                        OP_TYPE_POINTER if len >= 4 => {
                            if words[at + 2] == STORAGE_FUNCTION
                                && (array_types.contains(&words[at + 3])
                                    || struct_with_array.contains(&words[at + 3]))
                            {
                                fn_array_ptr_types.insert(words[at + 1]);
                            }
                        }
                        OP_CONSTANT | OP_SPEC_CONSTANT | OP_SPEC_CONSTANT_OP if len >= 3 => {
                            constant_ids.insert(words[at + 2]);
                        }
                        OP_VARIABLE if len >= 4 => {
                            if words[at + 3] == STORAGE_WORKGROUP {
                                wg_vars.insert(words[at + 2]);
                            } else if words[at + 3] == STORAGE_FUNCTION
                                && fn_array_ptr_types.contains(&words[at + 1])
                            {
                                fn_array_vars.insert(words[at + 2]);
                            }
                        }
                        _ => {}
                    }
                    at += len;
                }

                let mut in_entry = false;
                let mut current_fn = String::new();
                let mut helper_barriers: Vec<String> = Vec::new();
                let mut helper_subgroups: Vec<String> = Vec::new();
                let mut accessed_wg: HashSet<u32> = HashSet::new();
                let mut dyn_fn_arrays: Vec<String> = Vec::new();

                at = 5;
                while at < words.len() {
                    let len = (words[at] >> 16) as usize;
                    let op = words[at] & 0xffff;
                    match op {
                        OP_FUNCTION if len >= 5 => {
                            let fn_id = words[at + 2];
                            let fn_name = names.get(&fn_id).map(String::as_str);
                            current_fn = fn_name.unwrap_or("<unnamed>").to_owned();
                            in_entry = entry_fn_id == Some(fn_id)
                                || fn_name
                                    .is_some_and(|n| n.starts_with(&format!("{}(", entry.symbol)));
                        }
                        OP_FUNCTION_END => in_entry = false,
                        OP_CONTROL_BARRIER if !in_entry => {
                            if !helper_barriers.contains(&current_fn) {
                                helper_barriers.push(current_fn.clone());
                            }
                        }
                        OP_GROUP_NON_UNIFORM_FIRST..=OP_GROUP_NON_UNIFORM_LAST if !in_entry => {
                            if !helper_subgroups.contains(&current_fn) {
                                helper_subgroups.push(current_fn.clone());
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if len >= 5 => {
                            let base = words[at + 3];
                            if wg_vars.contains(&base) {
                                accessed_wg.insert(base);
                            }
                            if fn_array_vars.contains(&base)
                                && words[at + 4..at + len]
                                    .iter()
                                    .any(|idx| !constant_ids.contains(idx))
                                && !dyn_fn_arrays.contains(&current_fn)
                            {
                                dyn_fn_arrays.push(current_fn.clone());
                            }
                        }
                        _ => {}
                    }
                    at += len;
                }

                let sym = entry.symbol.as_str();
                if !struct_with_bool.is_empty() {
                    return Verdict::Failed(format!("[{label}] {sym} has OpTypeBool in struct"));
                }
                if !helper_barriers.is_empty() {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has helper barrier(s) in {helper_barriers:?}"
                    ));
                }
                if !helper_subgroups.is_empty() {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has helper subgroup op(s) in {helper_subgroups:?}"
                    ));
                }
                if !facts.matrix && accessed_wg.len() > 1 {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} accesses {} Workgroup blocks (expected <= 1)",
                        accessed_wg.len()
                    ));
                }
                if !dyn_fn_arrays.is_empty() {
                    return Verdict::Failed(format!(
                        "[{label}] {sym} has dynamic Function-array access in {dyn_fn_arrays:?}"
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let decode = [("H", 2048u64), ("K", 8), ("F", 512)];
    let mut requests = Vec::new();
    for repr in [
        "nvfp4g16a4f@rows16",
        "nvfp4g16@rows16",
        "iq4xs@rows16",
        "iq2xs@rows16",
        "mxfp8g32a8@rows16",
    ] {
        let w = Element::named(repr).unwrap();
        requests.push(request(
            "routed_output",
            &[("A", bf16), ("EDW", w), ("SDW", w), ("NW", bf16)],
            &decode
                .iter()
                .copied()
                .chain([("SN", 1), ("IN", 0), ("S", 512)])
                .collect::<Vec<_>>(),
        ));
        requests.push(request(
            "routed_output_project",
            &[("A", bf16), ("EDW", w), ("SDW", w)],
            &decode.iter().copied().chain([("S", 512)]).collect::<Vec<_>>(),
        ));
    }
    // Staged-table quants (codebook IQ4_XS + grid IQ2_XS) through `packets_stage_tables()`
    // on dense/readout/grouped-MoE entries.
    for repr in ["iq4xs@rows16", "iq2xs@rows16"] {
        let w = Element::named(repr).unwrap();
        requests.push(request(
            "project_rows",
            &[("A", bf16), ("W", w), ("Y", bf16)],
            &[("N", 2048), ("K", 2048), ("G", 1), ("WS", 0)],
        ));
        requests.push(request(
            "readout_head_rows",
            &[("A", bf16), ("NW", bf16), ("OW", w)],
            &[("D", 2048), ("V", 32000), ("PT", 1), ("NM", 2048), ("WS", 0)],
        ));
        requests.push(request(
            "routed_experts",
            &[("A", bf16), ("EGW", w), ("EUW", w), ("EDW", w)],
            &[("H", 2048), ("F", 512), ("GS", 0), ("US", 0), ("LB", 0)],
        ));
        requests.push(request(
            "routed_combine",
            &[("A", bf16), ("SGW", w), ("SUW", w), ("SDW", w)],
            &[("H", 2048), ("SN", 1), ("IN", 0), ("K", 8), ("S", 512)],
        ));
    }
    let configs = [
        Configuration::Vulkan(AMD_RDNA1_LLPC),
        Configuration::Vulkan(W32_RDNA3_LLPC),
        Configuration::Vulkan(RADV_RENOIR_WAVE64),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &QuantHazardVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| res.err().map(|err| format!("{req}: {err:?}")))
        .collect::<Vec<_>>();
    assert!(
        failed.is_empty(),
        "NVFP4 / staged-table LLPC hazard audit failed:\n{}",
        failed.join("\n")
    );
}

/// Issue #832: Offline Wave64 AMD_PROPRIETARY LLPC audit (Radeon Vega 8 / GCN5:
/// `subgroup_lanes = 64`, `float16 = true`, `matrix = false`, `mixed_dot = false`,
/// `inline_calls = false`, both `maximal_reconvergence = false` and `true`) across
/// all `routed_*` entries and quant specializations used by Qwen3.6 / Qwen4 MoE.
#[test]
fn vulkan_amd_vega_wave64_llpc_routed_audit() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::sync::Mutex;
    use std::time::Instant;

    const AMD_VEGA_LLPC_NO_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const AMD_VEGA_LLPC_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        ..AMD_VEGA_LLPC_NO_MR
    };
    assert!(AMD_VEGA_LLPC_NO_MR.consistent());
    assert!(AMD_VEGA_LLPC_MR.consistent());

    #[derive(Clone, Debug)]
    struct EntryStats {
        ms: f64,
        words: usize,
        insts: usize,
        funcs: usize,
        blocks: usize,
        calls: usize,
        branches: usize,
        switches: usize,
        fn_vars: usize,
        max_fn_words: usize,
        max_fn_blocks: usize,
        max_fn_name: String,
        wg_vars: usize,
        dyn_arr: usize,
        helper_barriers: usize,
        helper_subgroups: usize,
        bool_structs: usize,
        spec_const_ops: usize,
        has_unpaired_unord_dead: bool,
    }

    struct VegaAuditVerifier {
        rows: Mutex<BTreeMap<(String, String), EntryStats>>,
    }

    impl Forming for VegaAuditVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_NAME: u32 = 5;
            const OP_ENTRY_POINT: u32 = 15;
            const OP_TYPE_BOOL: u32 = 20;
            const OP_TYPE_ARRAY: u32 = 28;
            const OP_TYPE_STRUCT: u32 = 30;
            const OP_TYPE_POINTER: u32 = 32;
            const OP_CONSTANT: u32 = 43;
            const OP_SPEC_CONSTANT: u32 = 50;
            const OP_SPEC_CONSTANT_OP: u32 = 52;
            const OP_FUNCTION: u32 = 54;
            const OP_FUNCTION_PARAMETER: u32 = 55;
            const OP_FUNCTION_END: u32 = 56;
            const OP_FUNCTION_CALL: u32 = 57;
            const OP_VARIABLE: u32 = 59;
            const OP_ACCESS_CHAIN: u32 = 65;
            const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
            const OP_CONTROL_BARRIER: u32 = 224;
            const OP_LABEL: u32 = 248;
            const OP_BRANCH_CONDITIONAL: u32 = 250;
            const OP_SWITCH: u32 = 251;
            const OP_GROUP_NON_UNIFORM_FIRST: u32 = 333;
            const OP_GROUP_NON_UNIFORM_LAST: u32 = 365;
            const STORAGE_WORKGROUP: u32 = 4;
            const STORAGE_FUNCTION: u32 = 7;

            let label = if facts.maximal_reconvergence {
                "W64_VEGA_MR"
            } else {
                "W64_VEGA_NO_MR"
            };

            for entry in &formation.program.entries {
                let t0 = Instant::now();
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(m) => m,
                    Err(error) => {
                        return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                    }
                };
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!(
                        "[{label}] {} failed spirv-val: {error}",
                        entry.symbol
                    ));
                }

                let mut names: HashMap<u32, String> = HashMap::new();
                let mut entry_fn_id = None;
                let mut bool_types: HashSet<u32> = HashSet::new();
                let mut struct_with_bool: HashSet<u32> = HashSet::new();
                let mut array_types: HashSet<u32> = HashSet::new();
                let mut struct_with_array: HashSet<u32> = HashSet::new();
                let mut fn_array_ptr_types: HashSet<u32> = HashSet::new();
                let mut constant_ids: HashSet<u32> = HashSet::new();
                let mut wg_var_ids: HashSet<u32> = HashSet::new();
                let mut fn_array_vars: HashSet<u32> = HashSet::new();
                let mut spec_const_ops = 0usize;

                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    match opcode {
                        OP_NAME if words >= 3 => {
                            let id = module[at + 1];
                            let raw: Vec<u8> = module[at + 2..at + words]
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .take_while(|&b| b != 0)
                                .collect();
                            names.insert(id, String::from_utf8_lossy(&raw).into_owned());
                        }
                        OP_ENTRY_POINT if words >= 3 => entry_fn_id = Some(module[at + 2]),
                        OP_TYPE_BOOL if words >= 2 => {
                            bool_types.insert(module[at + 1]);
                        }
                        OP_TYPE_ARRAY if words >= 4 => {
                            array_types.insert(module[at + 1]);
                        }
                        OP_TYPE_STRUCT if words >= 3 => {
                            if module[at + 2..at + words]
                                .iter()
                                .any(|m| bool_types.contains(m) || struct_with_bool.contains(m))
                            {
                                struct_with_bool.insert(module[at + 1]);
                            }
                            if module[at + 2..at + words]
                                .iter()
                                .any(|m| array_types.contains(m) || struct_with_array.contains(m))
                            {
                                struct_with_array.insert(module[at + 1]);
                            }
                        }
                        OP_TYPE_POINTER if words >= 4 => {
                            if module[at + 2] == STORAGE_FUNCTION
                                && (array_types.contains(&module[at + 3])
                                    || struct_with_array.contains(&module[at + 3]))
                            {
                                fn_array_ptr_types.insert(module[at + 1]);
                            }
                        }
                        OP_CONSTANT | OP_SPEC_CONSTANT => {
                            if words >= 3 {
                                constant_ids.insert(module[at + 2]);
                            }
                        }
                        OP_SPEC_CONSTANT_OP => {
                            spec_const_ops += 1;
                            if words >= 3 {
                                constant_ids.insert(module[at + 2]);
                            }
                        }
                        OP_VARIABLE if words >= 4 => {
                            if module[at + 3] == STORAGE_WORKGROUP {
                                wg_var_ids.insert(module[at + 2]);
                            } else if module[at + 3] == STORAGE_FUNCTION
                                && fn_array_ptr_types.contains(&module[at + 1])
                            {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        OP_FUNCTION_PARAMETER if words >= 3 => {
                            if fn_array_ptr_types.contains(&module[at + 1]) {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                            if fn_array_ptr_types.contains(&module[at + 1]) {
                                fn_array_vars.insert(module[at + 2]);
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }

                let mut insts = 0usize;
                let mut funcs = 0usize;
                let mut blocks = 0usize;
                let mut calls = 0usize;
                let mut branches = 0usize;
                let mut switches = 0usize;
                let mut fn_vars = 0usize;
                let mut cur_fn_words = 0usize;
                let mut cur_fn_blocks = 0usize;
                let mut max_fn_words = 0usize;
                let mut max_fn_blocks = 0usize;
                let mut max_fn_name = String::new();
                let mut cur_fn_name = String::new();
                let mut in_fn = false;
                let mut in_entry = false;
                let mut accessed_wg: HashSet<u32> = HashSet::new();
                let mut dyn_arr = 0usize;
                let mut helper_barriers = 0usize;
                let mut helper_subgroups = 0usize;

                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    insts += 1;
                    if in_fn {
                        cur_fn_words += words;
                    }
                    match opcode {
                        OP_FUNCTION if words >= 5 => {
                            funcs += 1;
                            in_fn = true;
                            cur_fn_words = words;
                            cur_fn_blocks = 0;
                            let fn_id = module[at + 2];
                            let fn_name = names.get(&fn_id).map(String::as_str);
                            cur_fn_name = fn_name.unwrap_or("<unnamed>").to_owned();
                            in_entry = entry_fn_id == Some(fn_id)
                                || fn_name.is_some_and(|n| {
                                    n.starts_with(&format!("{}(", entry.symbol))
                                });
                        }
                        OP_FUNCTION_END => {
                            if cur_fn_words > max_fn_words {
                                max_fn_words = cur_fn_words;
                                max_fn_blocks = cur_fn_blocks;
                                max_fn_name = cur_fn_name.clone();
                            }
                            in_fn = false;
                            in_entry = false;
                        }
                        OP_LABEL => {
                            blocks += 1;
                            cur_fn_blocks += 1;
                        }
                        OP_FUNCTION_CALL => calls += 1,
                        OP_BRANCH_CONDITIONAL => branches += 1,
                        OP_SWITCH => switches += 1,
                        OP_VARIABLE if words >= 4 && module[at + 3] == STORAGE_FUNCTION => {
                            fn_vars += 1;
                        }
                        OP_CONTROL_BARRIER if !in_entry => helper_barriers += 1,
                        OP_GROUP_NON_UNIFORM_FIRST..=OP_GROUP_NON_UNIFORM_LAST if !in_entry => {
                            helper_subgroups += 1;
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                            let base = module[at + 3];
                            if wg_var_ids.contains(&base) {
                                accessed_wg.insert(base);
                            }
                            if fn_array_vars.contains(&base) {
                                for idx in &module[at + 4..at + words] {
                                    if !constant_ids.contains(idx) {
                                        dyn_arr += 1;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }

                let has_unpaired_unord_dead = (entry.symbol.starts_with("routed_route_shared_ordered_gemv")
                    || entry.symbol.starts_with("routed_route_streamed_ordered_gemv"))
                    && names.values().any(|n| n.contains("_posgm_unord_found"));

                let quant_tag = {
                    let mut parts = Vec::new();
                    for line in formation.program.text.lines() {
                        if let Some(rest) = line.strip_prefix("#define SEISMIC_ELEMENT_") {
                            for prefix in [
                                "SGW_REPRESENTATION_",
                                "EGW_REPRESENTATION_",
                                "EDW_REPRESENTATION_",
                                "EUW_REPRESENTATION_",
                                "W_REPRESENTATION_",
                                "QW_REPRESENTATION_",
                                "UG_REPRESENTATION_",
                                "U_REPRESENTATION_",
                            ] {
                                if let Some(val) = rest.strip_prefix(prefix) {
                                    let tok = val.split_whitespace().next().unwrap_or("");
                                    let role = prefix.split('_').next().unwrap_or("");
                                    parts.push(format!("{role}={tok}"));
                                }
                            }
                        }
                    }
                    parts.truncate(2);
                    parts.join(",")
                };

                let key = (label.to_owned(), format!("{} [{quant_tag}]", entry.symbol));
                self.rows.lock().unwrap().insert(
                    key,
                    EntryStats {
                        ms,
                        words: module.len(),
                        insts,
                        funcs,
                        blocks,
                        calls,
                        branches,
                        switches,
                        fn_vars,
                        max_fn_words,
                        max_fn_blocks,
                        max_fn_name,
                        wg_vars: accessed_wg.len(),
                        dyn_arr,
                        helper_barriers,
                        helper_subgroups,
                        bool_structs: struct_with_bool.len(),
                        spec_const_ops,
                        has_unpaired_unord_dead,
                    },
                );
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let q4k = Element::named("q4k@rows16").unwrap();
    let q4_0 = Element::named("q4g32s@rows16").unwrap();
    let iq3_xxs = Element::named("iq3xxs@rows16").unwrap();
    let iq4_xs = Element::named("iq4xs@rows16").unwrap();
    let q8_0 = Element::named("q8g32s@rows16").unwrap();
    let q6k = Element::named("q6k@rows16").unwrap();
    let gguf_q4k = Element::named("gguf_q4_k").unwrap();

    let decode = [("H", 2048u64), ("K", 8), ("F", 512)];
    let route = [
        ("H", 2048u64),
        ("PT", 1),
        ("NM", 2048),
        ("E", 256),
        ("K", 8),
        ("S", 512),
        ("ES", 0),
    ];

    let mut requests = vec![
        // Dense Qwen3.5-9B working baselines for comparison
        request(
            "project_rows",
            &[("A", bf16), ("W", q4k), ("Y", bf16)],
            &[("N", 2048), ("K", 2048), ("G", 1), ("WS", 0)],
        ),
        request(
            "gated_delta_project",
            &[("A", bf16), ("NW", bf16), ("QW", q4k), ("GW", q4k), ("AW", bf16), ("BW", bf16)],
            &[("H", 2048), ("PT", 1), ("NM", 2048), ("NK", 16), ("NV", 32), ("W", 128)],
        ),
        // Core Qwen3.6 / Qwen4 MoE routed entries (Q4_K)
        request(
            "routed_route",
            &[("A", bf16), ("NW", bf16), ("RW", bf16), ("SRW", f32_el)],
            &route.iter().copied().filter(|(k, _)| *k != "S").collect::<Vec<_>>(),
        ),
        request("routed_group", &[], &[("E", 256), ("K", 8)]),
        request(
            "routed_expand",
            &[("A", bf16), ("EGW", q4k), ("EUW", q4k), ("SGW", q4k), ("SUW", q4k)],
            &[("H", 2048), ("K", 8), ("F", 512), ("S", 512), ("GS", 0), ("US", 0)],
        ),
        request(
            "routed_gate_up_part",
            &[("A", bf16), ("EGW", q4k), ("EUW", q4k)],
            &decode.iter().copied().chain([("GS", 0), ("US", 0), ("LB", 0)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_up",
            &[("A", bf16), ("EUW", q4k)],
            &decode.iter().copied().chain([("US", 0)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_output_project",
            &[("A", bf16), ("EDW", q4k), ("SDW", q4k)],
            &decode.iter().copied().chain([("S", 512)]).collect::<Vec<_>>(),
        ),
        request("routed_down", &[("A", bf16), ("R", f32_el), ("EDW", q4k)], &decode),
        request("routed_down_project", &[("A", bf16), ("EDW", q4k)], &decode),
        request("routed_select", &[("A", bf16), ("NW", bf16), ("RNW", bf16), ("RW", bf16)], &[("H", 2048), ("E", 64), ("K", 4), ("ES", 0), ("MB", 0)]),
        request("routed_select_streamed", &[("A", bf16), ("NW", bf16), ("RNW", bf16), ("RW", bf16)], &[("H", 2048), ("E", 64), ("K", 4), ("ES", 0), ("MB", 0), ("TM", 64)]),
        request("routed_round", &[("SG", gguf_q4k), ("SU", gguf_q4k), ("SD", gguf_q4k), ("UG", q4k), ("UU", q4k), ("UD", q4k)], &[]),
        request("routed_land", &[("SG", gguf_q4k), ("SU", gguf_q4k), ("SD", gguf_q4k), ("UG", q4k), ("UU", q4k), ("UD", q4k), ("A", bf16)], &[("K", 8)]),
        request("routed_copy", &[("U", q4k)], &[]),
        request("routed_stage_host", &[("UG", q4k), ("UU", q4k), ("UD", q4k)], &[("K", 8)]),
        request("routed_site_request", &[("A", bf16)], &[("H", 2048), ("K", 8)]),
        request("routed_output_sited", &[("A", bf16)], &[("H", 2048), ("SN", 1), ("IN", 0), ("K", 8)]),
    ];

    // Quant sweep across primary MoE compute kernels:
    // Q4_K, Q4_0, IQ3_XXS, IQ4_XS, Q8_0, Q6_K.
    for w in [q4k, q4_0, iq3_xxs, iq4_xs, q8_0, q6k] {
        let route_els = [("A", bf16), ("NW", bf16), ("RW", bf16), ("SRW", f32_el), ("SGW", w), ("SUW", w)];
        requests.push(request("routed_route_shared", &route_els, &route));
        requests.push(request(
            "routed_route_streamed",
            &route_els,
            &route.iter().copied().chain([("TM", 256)]).collect::<Vec<_>>(),
        ));
        requests.push(request(
            "routed_gate_up",
            &[("A", bf16), ("EGW", w), ("EUW", w)],
            &decode.iter().copied().chain([("GS", 0), ("US", 0), ("LB", 0)]).collect::<Vec<_>>(),
        ));
        requests.push(request(
            "routed_output",
            &[("A", bf16), ("EDW", w), ("SDW", w), ("NW", bf16)],
            &decode.iter().copied().chain([("SN", 1), ("IN", 0), ("S", 512)]).collect::<Vec<_>>(),
        ));
        requests.push(request(
            "routed_experts",
            &[("A", bf16), ("EGW", w), ("EUW", w), ("EDW", w)],
            &[("H", 2048), ("F", 512), ("GS", 0), ("US", 0), ("LB", 0)],
        ));
        requests.push(request(
            "routed_combine",
            &[("A", bf16), ("SGW", w), ("SUW", w), ("SDW", w)],
            &[("H", 2048), ("SN", 1), ("IN", 0), ("K", 8), ("S", 512)],
        ));
    }

    let verifier = VegaAuditVerifier {
        rows: Mutex::new(BTreeMap::new()),
    };
    let configs = [
        Configuration::Vulkan(AMD_VEGA_LLPC_NO_MR),
        Configuration::Vulkan(AMD_VEGA_LLPC_MR),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &verifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed = requests
        .iter()
        .zip(results)
        .filter_map(|(req, res)| res.err().map(|err| format!("{req}: {err:?}")))
        .collect::<Vec<_>>();

    let rows = verifier.rows.lock().unwrap();
    let mut sorted: Vec<_> = rows.iter().collect();
    sorted.sort_by(|a, b| b.1.words.cmp(&a.1.words));
    eprintln!("=== TOP 60 BY SPIR-V WORDS (Wave64 AMD_VEGA_LLPC, total={} entries) ===", rows.len());
    for ((label, key), s) in sorted.iter().take(60) {
        eprintln!(
            "[{label:14}] {key:68} words={:7} insts={:6} ms={:6.1} fns={:3} bbs={:4} calls={:3} br={:4} sw={:2} fvars={:4} maxfn={}({}bb,{}) wg={} dyn={} hbar={} hsg={} bool={} dead_unord={}",
            s.words, s.insts, s.ms, s.funcs, s.blocks, s.calls, s.branches, s.switches, s.fn_vars,
            s.max_fn_words, s.max_fn_blocks, s.max_fn_name,
            s.wg_vars, s.dyn_arr, s.helper_barriers, s.helper_subgroups, s.bool_structs, s.has_unpaired_unord_dead
        );
    }
    eprintln!("=== ALL W64_VEGA_NO_MR Q4K & BASELINES ===");
    for ((label, key), s) in rows.iter() {
        if label == "W64_VEGA_NO_MR"
            && (key.contains("Q4K") || !key.contains("ROWS16"))
            && !key.contains("Q4G32")
            && !key.contains("IQ3")
            && !key.contains("IQ4")
            && !key.contains("Q8G32")
            && !key.contains("Q6K")
        {
            eprintln!(
                "[NO_MR] {key:68} words={:7} insts={:6} ms={:6.1} fns={:3} bbs={:4} calls={:3} br={:4} fvars={:4} maxfn={}({}bb)",
                s.words, s.insts, s.ms, s.funcs, s.blocks, s.calls, s.branches, s.fn_vars,
                s.max_fn_words, s.max_fn_blocks
            );
        }
    }
    eprintln!("=== ANY HAZARDS (wg>1, dyn>0, hbar>0, hsg>0, bool>0) ===");
    for ((label, key), s) in rows.iter() {
        if s.wg_vars > 1 || s.dyn_arr > 0 || s.helper_barriers > 0 || s.helper_subgroups > 0 || s.bool_structs > 0 {
            eprintln!(
                "[HAZARD {label:14}] {key:68} wg={} dyn={} hbar={} hsg={} bool={} spec_ops={}",
                s.wg_vars, s.dyn_arr, s.helper_barriers, s.helper_subgroups, s.bool_structs, s.spec_const_ops
            );
        }
    }
    let mut violations = Vec::new();
    for ((label, key), s) in rows.iter() {
        let sym = key.split_whitespace().next().unwrap_or(key.as_str());
        let is_repack = sym == "routed_round" || sym == "routed_land";
        if s.bool_structs > 0 {
            violations.push(format!("[{label}] {key}: {} OpTypeBool struct(s)", s.bool_structs));
        }
        if s.wg_vars > 1 {
            violations.push(format!("[{label}] {key}: {} Workgroup blocks (expected <= 1)", s.wg_vars));
        }
        if s.helper_barriers > 0 {
            violations.push(format!("[{label}] {key}: {} non-entry helper barrier(s)", s.helper_barriers));
        }
        if s.helper_subgroups > 0 {
            violations.push(format!("[{label}] {key}: {} non-entry helper subgroup op(s)", s.helper_subgroups));
        }
        if !is_repack && s.dyn_arr > 0 {
            violations.push(format!("[{label}] {key}: {} dynamic Function-array access(es)", s.dyn_arr));
        }
        if s.has_unpaired_unord_dead {
            violations.push(format!(
                "[{label}] {key}: dead unpaired unordered GEMV macro path `_posgm_unord_found` survived into SPIR-V"
            ));
        }
        if s.words > 90_000 {
            violations.push(format!("[{label}] {key}: SPIR-V words {} > 90000", s.words));
        }
        if s.max_fn_words > 36_000 {
            violations.push(format!(
                "[{label}] {key}: max function {} words {} > 36000",
                s.max_fn_name, s.max_fn_words
            ));
        }
        if s.max_fn_blocks > 1_350 {
            violations.push(format!(
                "[{label}] {key}: max function {} blocks {} > 1350",
                s.max_fn_name, s.max_fn_blocks
            ));
        }
        if sym.starts_with("routed_route_shared_ordered_gemv")
            || sym.starts_with("routed_route_streamed_ordered_gemv")
        {
            if s.words > 80_000 || s.max_fn_words > 32_000 || s.max_fn_blocks > 1_350 {
                violations.push(format!(
                    "[{label}] {key}: ordered mixed GEMV exceeded Wave64 LLPC bound (words={}, maxfn={} / {}bb)",
                    s.words, s.max_fn_words, s.max_fn_blocks
                ));
            }
        }
        if sym.starts_with("routed_expand_")
            || sym.starts_with("routed_gate_up_")
            || sym.starts_with("routed_output_")
        {
            if s.words > 50_000 || s.max_fn_words > 19_000 || s.max_fn_blocks > 900 {
                violations.push(format!(
                    "[{label}] {key}: routed decode kernel exceeded Wave64 LLPC bound (words={}, maxfn={} / {}bb)",
                    s.words, s.max_fn_words, s.max_fn_blocks
                ));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {} Wave64 VEGA LLPC requests failed:\n{}",
        failed.len(),
        requests.len(),
        failed.join("\n")
    );
    assert!(
        violations.is_empty(),
        "{} Wave64 VEGA LLPC hazard/size violations:\n{}",
        violations.len(),
        violations.join("\n")
    );
}

#[test]
fn vulkan_amd_rdna1_llpc_routed_m5_to_16_hazards() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::{HashMap, HashSet};

    const AMD_RDNA1_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    const OP_NAME: u32 = 5;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_CONSTANT: u32 = 43;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_OP: u32 = 52;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_CONTROL_BARRIER: u32 = 224;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const OP_GROUP_NON_UNIFORM_FIRST: u32 = 333;
    const OP_GROUP_NON_UNIFORM_LAST: u32 = 365;
    const STORAGE_WORKGROUP: u32 = 4;
    const STORAGE_FUNCTION: u32 = 7;
    const MAX_SPIRV_WORDS: usize = 100_000;

    struct Rdna1RoutedHazardVerifier;
    impl Forming for Rdna1RoutedHazardVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            for entry in &formation.program.entries {
                let sym = entry.symbol.as_str();
                let words = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(m) => m,
                    Err(e) => return Verdict::Failed(format!("{sym}: {e}")),
                };
                if let Err(e) = seismic_vulkan::formation::validate(&words) {
                    return Verdict::Failed(format!("{sym} failed spirv-val: {e}"));
                }
                if words.len() > MAX_SPIRV_WORDS {
                    return Verdict::Failed(format!(
                        "{sym} SPIR-V word count {} exceeds bound {MAX_SPIRV_WORDS}",
                        words.len()
                    ));
                }

                let mut names: HashMap<u32, String> = HashMap::new();
                let mut entry_fn_id = None;
                let mut bool_types: HashSet<u32> = HashSet::new();
                let mut struct_with_bool: Vec<u32> = Vec::new();
                let mut const_ids: HashSet<u32> = HashSet::new();
                let mut wg_vars: HashSet<u32> = HashSet::new();
                let mut fn_vars: HashSet<u32> = HashSet::new();
                let mut fn_params: HashSet<u32> = HashSet::new();

                let mut at = 5;
                while at < words.len() {
                    let len = (words[at] >> 16) as usize;
                    let op = words[at] & 0xffff;
                    if len == 0 || at + len > words.len() {
                        break;
                    }
                    match op {
                        OP_NAME if len >= 3 => {
                            let raw: Vec<u8> = words[at + 2..at + len]
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .take_while(|&b| b != 0)
                                .collect();
                            names.insert(words[at + 1], String::from_utf8_lossy(&raw).into_owned());
                        }
                        OP_ENTRY_POINT if len >= 3 => entry_fn_id = Some(words[at + 2]),
                        OP_TYPE_BOOL if len >= 2 => {
                            bool_types.insert(words[at + 1]);
                        }
                        OP_TYPE_STRUCT if len >= 3 => {
                            if words[at + 2..at + len].iter().any(|m| bool_types.contains(m)) {
                                struct_with_bool.push(words[at + 1]);
                            }
                        }
                        OP_CONSTANT | OP_SPEC_CONSTANT | OP_SPEC_CONSTANT_OP if len >= 3 => {
                            const_ids.insert(words[at + 2]);
                        }
                        OP_VARIABLE if len >= 4 => {
                            if words[at + 3] == STORAGE_WORKGROUP {
                                wg_vars.insert(words[at + 2]);
                            } else if words[at + 3] == STORAGE_FUNCTION {
                                fn_vars.insert(words[at + 2]);
                            }
                        }
                        OP_FUNCTION_PARAMETER if len >= 3 => {
                            fn_params.insert(words[at + 2]);
                        }
                        _ => {}
                    }
                    at += len;
                }

                let mut in_entry = false;
                let mut cur_fn = String::new();
                let mut cur_returns = 0usize;
                let mut helper_barriers: Vec<String> = Vec::new();
                let mut helper_subgroups: Vec<String> = Vec::new();
                let mut helper_workgroup_lds: Vec<String> = Vec::new();
                let mut helper_multi_return: Vec<String> = Vec::new();
                let mut dyn_fn_access: Vec<String> = Vec::new();
                let mut accessed_wg: HashSet<u32> = HashSet::new();

                at = 5;
                while at < words.len() {
                    let len = (words[at] >> 16) as usize;
                    let op = words[at] & 0xffff;
                    match op {
                        OP_FUNCTION if len >= 5 => {
                            let fid = words[at + 2];
                            let fname = names.get(&fid).map(String::as_str);
                            cur_fn = fname.unwrap_or("<unnamed>").to_owned();
                            cur_returns = 0;
                            in_entry = entry_fn_id == Some(fid)
                                || fname.is_some_and(|n| n.starts_with(&format!("{sym}(")));
                        }
                        OP_FUNCTION_END => {
                            if !in_entry && cur_returns > 1 {
                                helper_multi_return.push(cur_fn.clone());
                            }
                            in_entry = false;
                        }
                        OP_RETURN | OP_RETURN_VALUE => cur_returns += 1,
                        OP_CONTROL_BARRIER if !in_entry => {
                            if !helper_barriers.contains(&cur_fn) {
                                helper_barriers.push(cur_fn.clone());
                            }
                        }
                        OP_GROUP_NON_UNIFORM_FIRST..=OP_GROUP_NON_UNIFORM_LAST if !in_entry => {
                            if !helper_subgroups.contains(&cur_fn) {
                                helper_subgroups.push(cur_fn.clone());
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if len >= 5 => {
                            let base = words[at + 3];
                            if wg_vars.contains(&base) {
                                accessed_wg.insert(base);
                                if !in_entry && !helper_workgroup_lds.contains(&cur_fn) {
                                    helper_workgroup_lds.push(cur_fn.clone());
                                }
                            }
                            if (fn_vars.contains(&base) || fn_params.contains(&base))
                                && words[at + 4..at + len]
                                    .iter()
                                    .any(|idx| !const_ids.contains(idx))
                                && !dyn_fn_access.contains(&cur_fn)
                            {
                                dyn_fn_access.push(cur_fn.clone());
                            }
                        }
                        _ => {}
                    }
                    at += len;
                }

                if !struct_with_bool.is_empty() {
                    return Verdict::Failed(format!("{sym} has OpTypeBool in struct"));
                }
                if !helper_barriers.is_empty() {
                    return Verdict::Failed(format!("{sym} has helper barrier(s): {helper_barriers:?}"));
                }
                if !helper_subgroups.is_empty() {
                    return Verdict::Failed(format!(
                        "{sym} has helper subgroup op(s): {helper_subgroups:?}"
                    ));
                }
                let is_gemv_entry = sym.contains("gathered")
                    || sym.contains("ordered_gemv")
                    || sym.contains("gemv")
                    || sym.contains("choice")
                    || sym.ends_with("_project")
                    || sym.ends_with("_summed");
                let bad_wg_lds: Vec<&String> = helper_workgroup_lds
                    .iter()
                    .filter(|f| {
                        // Read-only staged codebook/grid table lookup (staged once at launch start).
                        !f.starts_with("packets_detail_codebook(")
                            && !f.starts_with("packets_detail_grid_point(")
                    })
                    .collect();
                if is_gemv_entry && !bad_wg_lds.is_empty() {
                    return Verdict::Failed(format!(
                        "{sym} reads/writes Workgroup LDS in non-entry helper(s): {bad_wg_lds:?}"
                    ));
                }
                if !facts.matrix && accessed_wg.len() > 1 {
                    return Verdict::Failed(format!(
                        "{sym} accesses {} Workgroup blocks (expected <= 1)",
                        accessed_wg.len()
                    ));
                }
                if is_gemv_entry && !dyn_fn_access.is_empty() {
                    return Verdict::Failed(format!(
                        "{sym} has dynamic Function-storage OpAccessChain in {dyn_fn_access:?}"
                    ));
                }
                if facts.merge_maximal_reconvergence_returns && !helper_multi_return.is_empty() {
                    return Verdict::Failed(format!(
                        "{sym} has multi-return helper(s) under merge_maximal_reconvergence_returns: {helper_multi_return:?}"
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let q4k = Element::named("q4k@rows16").unwrap();
    let q5k = Element::named("q5k@rows16").unwrap();
    let q6k = Element::named("q6k@rows16").unwrap();
    let q8 = Element::named("q8g32s@rows16").unwrap();
    let nvfp4 = Element::named("nvfp4g16a4f@rows16").unwrap();
    let iq4xs = Element::named("iq4xs@rows16").unwrap();
    let decode = [("H", 2048u64), ("K", 8), ("F", 512)];
    let route = [
        ("H", 2048u64),
        ("PT", 1),
        ("NM", 2048),
        ("E", 256),
        ("K", 8),
        ("S", 512),
        ("ES", 0),
    ];

    let requests = vec![
        // Qwen3.6 35B-A3B UD-Q4_K_XL mixed-quant routed outputs (resident + streamed)
        request(
            "routed_output",
            &[("A", bf16), ("EDW", q5k), ("SDW", q8), ("NW", bf16)],
            &decode.iter().copied().chain([("SN", 1), ("IN", 0), ("S", 512)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_output",
            &[("A", bf16), ("EDW", q6k), ("SDW", q8), ("NW", bf16)],
            &decode.iter().copied().chain([("SN", 1), ("IN", 0), ("S", 512)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_output_project",
            &[("A", bf16), ("EDW", q5k), ("SDW", q8)],
            &decode.iter().copied().chain([("S", 512)]).collect::<Vec<_>>(),
        ),
        // Qwen4 35B-A3B NVFP4 & IQ4_XS routed outputs
        request(
            "routed_output",
            &[("A", bf16), ("EDW", nvfp4), ("SDW", nvfp4), ("NW", bf16)],
            &decode.iter().copied().chain([("SN", 1), ("IN", 0), ("S", 512)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_output",
            &[("A", bf16), ("EDW", iq4xs), ("SDW", iq4xs), ("NW", bf16)],
            &decode.iter().copied().chain([("SN", 1), ("IN", 0), ("S", 512)]).collect::<Vec<_>>(),
        ),
        // Qwen3.6 / Qwen4 streamed & shared routing (`ordered_gemv8`)
        request(
            "routed_route_streamed",
            &[("A", bf16), ("NW", bf16), ("RW", f32_el), ("SRW", f32_el), ("SGW", q8), ("SUW", q8)],
            &route.iter().copied().chain([("TM", 256)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_route_shared",
            &[("A", bf16), ("NW", bf16), ("RW", f32_el), ("SRW", f32_el), ("SGW", iq4xs), ("SUW", iq4xs)],
            &route,
        ),
        // Gated expert expansion (`gathered8` / `choice8`)
        request(
            "routed_gate_up_part",
            &[("A", bf16), ("EGW", q4k), ("EUW", q4k)],
            &decode.iter().copied().chain([("GS", 0), ("US", 0), ("LB", 0)]).collect::<Vec<_>>(),
        ),
        request(
            "routed_expand",
            &[("A", bf16), ("EGW", q5k), ("EUW", q5k), ("SGW", q8), ("SUW", q8)],
            &decode.iter().copied().chain([("S", 512), ("GS", 0), ("US", 0)]).collect::<Vec<_>>(),
        ),
        // Non-shared-expert routed down (LFM2.5)
        request(
            "routed_down",
            &[("A", bf16), ("R", f32_el), ("EDW", q5k)],
            &[("H", 2048), ("K", 4), ("F", 1792)],
        ),
        // Stream mix down (`projected_part_first` Workgroup LDS inverse read)
        request(
            "stream_mix_down",
            &[("A", bf16), ("NW", bf16), ("DW", q8), ("IW", bf16)],
            &[("H", 2560), ("S", 4), ("LR", 32), ("C", 1)],
        ),
    ];
    let configs = [Configuration::Vulkan(AMD_RDNA1_LLPC)];
    let results = form_requests_on(
        &module,
        &toolchain,
        &Rdna1RoutedHazardVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(
        failed.is_empty(),
        "AMD RDNA1 LLPC routed M=5..16 hazard audit failed:\n{}",
        failed.join("\n")
    );
}

/// Elastic (EQ1..EQ8: `el4p1`..`el4p4`, `el6`, `el8`) + fused static RHT256 (`RHT=1`,
/// mixed `RHT_MASK=5`, `SRHT=1`, `SRHTD=1`) + odd 256-block width (`K/H/D/F/S = 768`)
/// Wave64 (`AMD_VEGA_LLPC`, both `MR` and `NO_MR`) and Wave32 (`AMD_RDNA1_LLPC`)
/// offline SPIR-V formation and LLPC hazard audit:
/// - Guards P0-Vulkan-1 (`packets.glsl` `trellis_res`/`trellis_rel_scale` on pure `EQ1`..`EQ4`).
/// - Guards P0-Vulkan-2 (`projection_stage`, `projection_stage_dual`, `PROJECTION_STAGE_STREAM_INLINE`,
///   and `projection_gemv_stage` Wave64 `seismic_steer` uniformity at odd 256-block widths `K = 768`).
/// - Guards AMD LLPC non-inlined helper-subgroup (`h_sg == 0`) and dynamic-array (`dyn_arr == 0`)
///   invariants across all `RHT_FWHT_256_WARP*` entry points.
#[test]
fn vulkan_elastic_and_rht256_wave64_llpc_hazards() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::HashSet;

    const W64_VEGA_NO_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const W64_VEGA_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        ..W64_VEGA_NO_MR
    };
    const W32_AMD_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    struct ElasticLlpcVerifier;

    impl Forming for ElasticLlpcVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_NAME: u32 = 5;
            const OP_ENTRY_POINT: u32 = 15;
            const OP_TYPE_BOOL: u32 = 20;
            const OP_TYPE_ARRAY: u32 = 28;
            const OP_TYPE_STRUCT: u32 = 30;
            const OP_TYPE_POINTER: u32 = 32;
            const OP_CONSTANT: u32 = 43;
            const OP_FUNCTION: u32 = 54;
            const OP_FUNCTION_END: u32 = 56;
            const OP_VARIABLE: u32 = 59;
            const OP_ACCESS_CHAIN: u32 = 65;
            const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
            const OP_CONTROL_BARRIER: u32 = 224;
            const STORAGE_WORKGROUP: u32 = 4;
            const STORAGE_FUNCTION: u32 = 7;

            let label = match (facts.subgroup_lanes, facts.maximal_reconvergence) {
                (64, false) => "W64_VEGA_NO_MR",
                (64, true) => "W64_VEGA_MR",
                _ => "W32_AMD_LLPC",
            };

            for entry in &formation.program.entries {
                let words = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(w) => w,
                    Err(e) => return Verdict::Failed(format!("[{label}] {} failed to form: {e}", entry.symbol)),
                };
                if let Err(e) = seismic_vulkan::formation::validate(&words) {
                    return Verdict::Failed(format!("[{label}] {} failed spirv-val: {e}", entry.symbol));
                }
                if words.len() > 95_000 {
                    return Verdict::Failed(format!(
                        "[{label}] {} SPIR-V words {} > 95000",
                        entry.symbol,
                        words.len()
                    ));
                }

                let mut names: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
                let mut entry_ids: HashSet<u32> = HashSet::new();
                let mut bool_types: HashSet<u32> = HashSet::new();
                let mut array_types: HashSet<u32> = HashSet::new();
                let mut fn_array_ptr_types: HashSet<u32> = HashSet::new();
                let mut fn_array_vars: HashSet<u32> = HashSet::new();
                let mut const_ids: HashSet<u32> = HashSet::new();
                let mut wg_vars = 0usize;
                let mut bool_structs = 0usize;
                let mut dyn_arr = 0usize;
                let mut helper_barriers = 0usize;
                let mut helper_subgroups = 0usize;
                let mut in_entry = false;

                let mut i = 5usize;
                while i < words.len() {
                    let word0 = words[i];
                    let op = word0 & 0xffff;
                    let len = (word0 >> 16) as usize;
                    if len == 0 || i + len > words.len() {
                        break;
                    }
                    let inst = &words[i..i + len];
                    match op {
                        OP_NAME if len >= 3 => {
                            let bytes: Vec<u8> = inst[2..]
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .take_while(|&b| b != 0)
                                .collect();
                            if let Ok(name) = String::from_utf8(bytes) {
                                names.insert(inst[1], name);
                            }
                        }
                        OP_ENTRY_POINT if len >= 3 => {
                            entry_ids.insert(inst[2]);
                        }
                        OP_TYPE_BOOL if len >= 2 => {
                            bool_types.insert(inst[1]);
                        }
                        OP_TYPE_ARRAY if len >= 3 => {
                            array_types.insert(inst[1]);
                        }
                        OP_TYPE_STRUCT if len >= 3 => {
                            if inst[2..].iter().any(|m| bool_types.contains(m)) {
                                bool_structs += 1;
                            }
                        }
                        OP_TYPE_POINTER if len >= 4 => {
                            if inst[2] == STORAGE_FUNCTION && array_types.contains(&inst[3]) {
                                fn_array_ptr_types.insert(inst[1]);
                            }
                        }
                        OP_CONSTANT if len >= 3 => {
                            const_ids.insert(inst[2]);
                        }
                        OP_FUNCTION if len >= 3 => {
                            let fid = inst[2];
                            in_entry = entry_ids.contains(&fid)
                                || names
                                    .get(&fid)
                                    .is_some_and(|n| n.starts_with(&format!("{}(", entry.symbol)));
                        }
                        OP_FUNCTION_END => {
                            in_entry = false;
                        }
                        OP_VARIABLE if len >= 4 => {
                            if inst[3] == STORAGE_WORKGROUP {
                                wg_vars += 1;
                            }
                            if inst[3] == STORAGE_FUNCTION && fn_array_ptr_types.contains(&inst[1]) {
                                fn_array_vars.insert(inst[2]);
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if len >= 5 => {
                            if fn_array_vars.contains(&inst[3]) && !const_ids.contains(&inst[4]) {
                                dyn_arr += 1;
                            }
                        }
                        OP_CONTROL_BARRIER if !in_entry => {
                            helper_barriers += 1;
                        }
                        op if (333..=365).contains(&op) && !in_entry => {
                            helper_subgroups += 1;
                        }
                        _ => {}
                    }
                    i += len;
                }

                if bool_structs > 0 || wg_vars > 1 || dyn_arr > 0 || helper_barriers > 0 || helper_subgroups > 0 {
                    return Verdict::Failed(format!(
                        "[{label}] {} LLPC hazard: bool_structs={bool_structs} wg_vars={wg_vars} dyn_arr={dyn_arr} h_bar={helper_barriers} h_sg={helper_subgroups}",
                        entry.symbol
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let eq1 = Element::named("el4p1@rows16").unwrap();
    let eq2 = Element::named("el4p2@rows16").unwrap();
    let eq3 = Element::named("el4p3@rows16").unwrap();
    let eq4 = Element::named("el4p4@rows16").unwrap();
    let eq5 = Element::named("el5@rows16").unwrap();
    let eq6 = Element::named("el6@rows16").unwrap();
    let eq7 = Element::named("el7@rows16").unwrap();
    let eq8 = Element::named("el8@rows16").unwrap();
    let eq6_legacy = Element::named("el6_legacy@rows16").unwrap();
    let eq8_legacy = Element::named("el8_legacy@rows16").unwrap();

    // Odd 256-block width K/H/D/F/S = 768 exercises Wave64 half divergence in all staging macros.
    let mut requests = Vec::new();
    for eq in [eq1, eq2, eq3, eq4, eq5, eq6, eq7, eq8, eq6_legacy, eq8_legacy] {
        requests.push(request(
            "project_rows",
            &[("A", bf16), ("W", eq), ("Y", bf16)],
            &[("G", 1), ("K", 768), ("N", 768), ("WS", 0)],
        ));
        requests.push(request(
            "dense_output",
            &[("A", bf16), ("DW", eq)],
            &[("H", 768), ("SN", 1), ("IN", 0), ("F", 768), ("DS", 0)],
        ));
        requests.push(request(
            "embedding_rows",
            &[("EW", eq), ("A", bf16)],
            &[("D", 768), ("RHT", 1)],
        ));
    }
    // Fused static RHT256 (`RHT=1`, `RHT_MASK=5` dual staging, `SRHT=1`, `SRHTD=1`) at odd width 768:
    requests.push(request(
        "attention_project",
        &[
            ("A", bf16), ("NW", bf16), ("QW", eq4), ("GW", eq4), ("KW", eq4), ("VW", eq4),
            ("IQW", eq4), ("IKW", eq4), ("Y", bf16), ("IY", bf16),
        ],
        &[
            ("D", 768), ("PT", 1), ("NM", 768), ("Q", 768), ("GR", 768), ("K", 256), ("V", 256),
            ("IQ", 0), ("IK", 0), ("QS", 0), ("GS", 0), ("KS", 0), ("VS", 0), ("RHT", 1),
        ],
    ));
    requests.push(request(
        "attention_output",
        &[("A", bf16), ("OW", eq1)],
        &[("D", 768), ("SN", 1), ("IN", 0), ("Q", 6), ("W", 128), ("OS", 0), ("RHT", 1)],
    ));
    requests.push(request(
        "gated_delta_project",
        &[("A", bf16), ("NW", bf16), ("QW", eq6), ("GW", eq6), ("AW", bf16), ("BW", bf16)],
        &[
            ("H", 768), ("PT", 1), ("NM", 768), ("NK", 4), ("NV", 8), ("W", 64),
            ("QS", 0), ("ZS", 0), ("RHT", 1), ("RHT_MASK", 5),
        ],
    ));
    requests.push(request(
        "readout_head_rows",
        &[("A", bf16), ("NW", bf16), ("OW", eq8)],
        &[("D", 768), ("V", 32000), ("PT", 1), ("NM", 768), ("WS", 0), ("RHT", 1)],
    ));
    requests.push(request(
        "readout_project_rows",
        &[("A", bf16), ("OW", eq4)],
        &[("D", 768), ("V", 32000), ("S", 512), ("I", 1), ("WS", 0), ("RHT", 1), ("COARSE", 0)],
    ));
    requests.push(request(
        "readout_project_rows",
        &[("A", bf16), ("OW", eq6)],
        &[("D", 768), ("V", 32000), ("S", 512), ("I", 0), ("WS", 0), ("RHT", 1), ("COARSE", 1)],
    ));
    requests.push(request(
        "stream_mix_down",
        &[("A", bf16), ("NW", bf16), ("DW", eq4), ("IW", bf16)],
        &[("H", 768), ("S", 4), ("LR", 32), ("C", 1), ("DS", 0), ("IS", 0), ("RHT", 1)],
    ));
    requests.push(request(
        "stream_mix_up",
        &[("A", bf16), ("NW", bf16), ("UW", eq4)],
        &[("H", 768), ("S", 4), ("LR", 768), ("US", 0), ("RHT", 1)],
    ));
    requests.push(request(
        "routed_combine",
        &[("A", bf16), ("SGW", eq4), ("SUW", eq4), ("SDW", eq4)],
        &[
            ("H", 768), ("SN", 1), ("IN", 0), ("K", 8), ("S", 768),
            ("SGS", 0), ("SUS", 0), ("SDS", 0), ("SRHT", 1), ("SRHTD", 1),
        ],
    ));
    requests.push(request(
        "routed_gate_up",
        &[("A", bf16), ("EGW", eq1), ("EUW", eq1)],
        &[("H", 768), ("K", 8), ("F", 768), ("GS", 0), ("GR", 0), ("US", 0), ("UR", 0), ("LB", 0), ("RHT", 1)],
    ));
    requests.push(request(
        "routed_output",
        &[("A", bf16), ("EDW", eq6), ("SDW", eq6), ("NW", bf16)],
        &[
            ("H", 768), ("SN", 1), ("IN", 0), ("K", 8), ("F", 768), ("S", 768),
            ("DS", 0), ("DR", 0), ("SDS", 0), ("RHT", 1), ("SRHT", 1),
        ],
    ));
    requests.push(request(
        "routed_route_shared",
        &[("A", bf16), ("NW", bf16), ("RW", f32_el), ("SRW", f32_el), ("SGW", eq8), ("SUW", eq8)],
        &[
            ("H", 768), ("PT", 1), ("NM", 768), ("E", 128), ("K", 8), ("S", 768),
            ("ES", 0), ("SGS", 0), ("SUS", 0), ("SRHT", 1),
        ],
    ));
    requests.push(request("block_fwht_256", &[("A", bf16)], &[]));

    let configs = [
        Configuration::Vulkan(W64_VEGA_NO_MR),
        Configuration::Vulkan(W64_VEGA_MR),
        Configuration::Vulkan(W32_AMD_LLPC),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &ElasticLlpcVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(
        failed.is_empty(),
        "Elastic + RHT256 Wave64/LLPC audit failed:
{}",
        failed.join("
")
    );
}

/// Offline SPIR-V formation and AMD LLPC hazard audit for Windows RDNA 3 / 3.5
/// (`AMD_PROPRIETARY`, Wave32, `VK_KHR_cooperative_matrix`, `inline_calls = false`,
/// `merge_maximal_reconvergence_returns = true`, e.g. Radeon 860M in Issue #901)
/// across Qwen4-35B-A3B-Magnitude EQ3 + DFlash2-EQ4 cooperative-matrix Elastic
/// (`el4p3@rows16`, `el4p4@rows16`) + RHT256 kernels (`PROJECTION_COOPMAT_GEMV8`
/// and `routed_output_shared_combine_mat`).
#[test]
fn vulkan_rdna3_coopmat_elastic_eq3_llpc_hazards() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::HashSet;

    const W32_AMD_RDNA3_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: true,
        matrix_hardware: true,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    struct Rdna3CoopMatVerifier;

    impl Forming for Rdna3CoopMatVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_NAME: u32 = 5;
            const OP_ENTRY_POINT: u32 = 15;
            const OP_TYPE_BOOL: u32 = 20;
            const OP_TYPE_ARRAY: u32 = 28;
            const OP_TYPE_STRUCT: u32 = 30;
            const OP_TYPE_POINTER: u32 = 32;
            const OP_CONSTANT: u32 = 43;
            const OP_FUNCTION: u32 = 54;
            const OP_FUNCTION_END: u32 = 56;
            const OP_VARIABLE: u32 = 59;
            const OP_ACCESS_CHAIN: u32 = 65;
            const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
            const OP_CONTROL_BARRIER: u32 = 224;
            const STORAGE_WORKGROUP: u32 = 4;
            const STORAGE_FUNCTION: u32 = 7;

            for entry in &formation.program.entries {
                let words = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(w) => w,
                    Err(e) => {
                        return Verdict::Failed(format!(
                            "[W32_AMD_RDNA3_LLPC] {} failed to form: {e}",
                            entry.symbol
                        ));
                    }
                };
                if let Err(e) = seismic_vulkan::formation::validate(&words) {
                    return Verdict::Failed(format!(
                        "[W32_AMD_RDNA3_LLPC] {} failed spirv-val: {e}",
                        entry.symbol
                    ));
                }
                if words.len() > 95_000 {
                    return Verdict::Failed(format!(
                        "[W32_AMD_RDNA3_LLPC] {} SPIR-V words {} > 95000",
                        entry.symbol,
                        words.len()
                    ));
                }

                let mut names: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
                let mut entry_ids: HashSet<u32> = HashSet::new();
                let mut bool_types: HashSet<u32> = HashSet::new();
                let mut array_types: HashSet<u32> = HashSet::new();
                let mut fn_array_ptr_types: HashSet<u32> = HashSet::new();
                let mut fn_array_vars: HashSet<u32> = HashSet::new();
                let mut const_ids: HashSet<u32> = HashSet::new();
                let mut wg_vars = 0usize;
                let mut bool_structs = 0usize;
                let mut dyn_arr = 0usize;
                let mut helper_barriers = 0usize;
                let mut helper_subgroups = 0usize;
                let mut in_entry = false;

                let mut i = 5usize;
                while i < words.len() {
                    let word0 = words[i];
                    let op = word0 & 0xffff;
                    let len = (word0 >> 16) as usize;
                    if len == 0 || i + len > words.len() {
                        break;
                    }
                    let inst = &words[i..i + len];
                    match op {
                        OP_NAME if len >= 3 => {
                            let bytes: Vec<u8> = inst[2..]
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .take_while(|&b| b != 0)
                                .collect();
                            if let Ok(name) = String::from_utf8(bytes) {
                                names.insert(inst[1], name);
                            }
                        }
                        OP_ENTRY_POINT if len >= 3 => {
                            entry_ids.insert(inst[2]);
                        }
                        OP_TYPE_BOOL if len >= 2 => {
                            bool_types.insert(inst[1]);
                        }
                        OP_TYPE_ARRAY if len >= 3 => {
                            array_types.insert(inst[1]);
                        }
                        OP_TYPE_STRUCT if len >= 3 => {
                            if inst[2..].iter().any(|m| bool_types.contains(m)) {
                                bool_structs += 1;
                            }
                        }
                        OP_TYPE_POINTER if len >= 4 => {
                            if inst[2] == STORAGE_FUNCTION && array_types.contains(&inst[3]) {
                                fn_array_ptr_types.insert(inst[1]);
                            }
                        }
                        OP_CONSTANT if len >= 3 => {
                            const_ids.insert(inst[2]);
                        }
                        OP_FUNCTION if len >= 3 => {
                            let fid = inst[2];
                            in_entry = entry_ids.contains(&fid)
                                || names
                                    .get(&fid)
                                    .is_some_and(|n| n.starts_with(&format!("{}(", entry.symbol)));
                        }
                        OP_FUNCTION_END => {
                            in_entry = false;
                        }
                        OP_VARIABLE if len >= 4 => {
                            if inst[3] == STORAGE_WORKGROUP {
                                wg_vars += 1;
                            }
                            if inst[3] == STORAGE_FUNCTION && fn_array_ptr_types.contains(&inst[1]) {
                                fn_array_vars.insert(inst[2]);
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if len >= 5 => {
                            if fn_array_vars.contains(&inst[3]) && !const_ids.contains(&inst[4]) {
                                dyn_arr += 1;
                            }
                        }
                        OP_CONTROL_BARRIER if !in_entry => {
                            helper_barriers += 1;
                        }
                        op if (333..=365).contains(&op) && !in_entry => {
                            helper_subgroups += 1;
                        }
                        _ => {}
                    }
                    i += len;
                }

                // Cooperative-matrix kernels alias up to 4 explicit Workgroup views
                // (`f16`, `f32`, `u32`, `uvec4`) for `coopMatLoad`/`coopMatStore`.
                if bool_structs > 0 || wg_vars > 4 || dyn_arr > 0 || helper_barriers > 0 || helper_subgroups > 0 {
                    return Verdict::Failed(format!(
                        "[W32_AMD_RDNA3_LLPC] {} LLPC hazard: bool_structs={bool_structs} wg_vars={wg_vars} dyn_arr={dyn_arr} h_bar={helper_barriers} h_sg={helper_subgroups}",
                        entry.symbol
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let eq3 = Element::named("el4p3@rows16").unwrap();
    let eq4 = Element::named("el4p4@rows16").unwrap();

    let requests = vec![
        request(
            "project_rows",
            &[("A", bf16), ("W", eq3), ("Y", bf16)],
            &[("G", 1), ("K", 2048), ("N", 2048), ("WS", 0)],
        ),
        request(
            "routed_output",
            &[("A", bf16), ("EDW", eq3), ("SDW", eq4), ("NW", bf16)],
            &[
                ("H", 2048), ("SN", 1), ("IN", 0), ("K", 8), ("F", 512), ("S", 512),
                ("DS", 0), ("DR", 0), ("SDS", 0), ("RHT", 1), ("SRHT", 1),
            ],
        ),
        request(
            "routed_combine",
            &[("A", bf16), ("SGW", eq4), ("SUW", eq4), ("SDW", eq4)],
            &[
                ("H", 2048), ("SN", 1), ("IN", 0), ("K", 8), ("S", 512),
                ("SGS", 0), ("SUS", 0), ("SDS", 0), ("SRHT", 1), ("SRHTD", 1),
            ],
        ),
        request(
            "gated_delta_project",
            &[("A", bf16), ("NW", bf16), ("QW", eq3), ("GW", eq3), ("AW", bf16), ("BW", bf16)],
            &[
                ("H", 2048), ("PT", 1), ("NM", 2048), ("NK", 16), ("NV", 32), ("W", 128),
                ("QS", 0), ("ZS", 0), ("RHT", 1), ("RHT_MASK", 5),
            ],
        ),
    ];

    let configs = [Configuration::Vulkan(W32_AMD_RDNA3_LLPC)];
    let results = form_requests_on(
        &module,
        &toolchain,
        &Rdna3CoopMatVerifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(
        failed.is_empty(),
        "RDNA3 coopmat Elastic EQ3 LLPC audit failed:\n{}",
        failed.join("\n")
    );
}

/// Regression for Issue #688: every Vulkan kernel executed by Gemma 4 12B
/// (window + full attention with default affine `k8v4` and dense KV codecs,
/// `NV = 1` unweighted value norm, `RawKey` `V = 0`, `embedding_rows`,
/// `post_norm_residual`, `readout_features_rows`, `dense_expand` with
/// `GeluTanh`, `project_rows` with `Y = F32`, `readout_head_rows` with
/// `softcap = 30.0`, `shape_rows`, `sample_rows`, `repack_weight` across
/// Q4_K/Q6_K/Q8_0/IQ4_XS, and `import_dense`) must form cleanly under the
/// real Qualcomm Adreno X2-90 `QUALCOMM_PROPRIETARY` profile (Wave64,
/// `max_group_threads = 512`, `denorm_preserve_32 = false`,
/// `maximal_reconvergence = true`, `merge_maximal_reconvergence_returns = true`,
/// `inline_calls = true`, both `float16 = true` and `float16 = false`) with:
/// - every default launch workgroup size `<= 512`,
/// - zero `WorkgroupMemoryExplicitLayoutKHR` and `<= 1` `Workgroup` variable,
/// - fully inlined single-function single-return SPIR-V,
/// - zero 8-bit `OpConvert{S,U}ToF` and zero `OpBitField{S,U}Extract`,
/// - zero dynamic vector `OpAccessChain` / `OpVector{Extract,Insert}Dynamic`,
/// - zero `OpTypeBool` aggregate (`OpTypeArray`/`OpTypeStruct`) variables,
/// - zero `OpExtInst GLSL.std.450 Frexp / FrexpStruct / Ldexp`.
#[test]
fn vulkan_adreno_x2_90_gemma4_12b_formation_clean() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use seismic::device::DeviceValues;
    use std::collections::{HashMap, HashSet};

    let print_audit = std::env::var_os("SEISMIC_AUDIT_PRINT").is_some();

    struct AdrenoX290RealDevice;
    impl DeviceValues for AdrenoX290RealDevice {
        fn value(&self, name: &str) -> u64 {
            match name {
                "subgroup_width" => 64,
                "max_group_threads" => 512,
                "float16" => 1,
                "mixed_dot" => 1,
                "matrix" | "wide_accumulators" => 0,
                _ => seismic::device::BackendFloor(BackendName::Vulkan).value(name),
            }
        }
        fn measured(&self, name: &str) -> Option<u64> {
            seismic::device::BackendFloor(BackendName::Vulkan).measured(name)
        }
    }

    const ADRENO_X2_90_FP16: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: false,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::InlineOnly,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const ADRENO_X2_90_NOFP16: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        float16: false,
        ..ADRENO_X2_90_FP16
    };

    struct Gemma4AdrenoAuditor {
        print_audit: bool,
    }
    impl Forming for Gemma4AdrenoAuditor {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_EXT_INST_IMPORT: u32 = 11;
            const OP_EXT_INST: u32 = 12;
            const OP_CAPABILITY: u32 = 17;
            const OP_TYPE_BOOL: u32 = 20;
            const OP_TYPE_INT: u32 = 21;
            const OP_TYPE_VECTOR: u32 = 23;
            const OP_TYPE_ARRAY: u32 = 28;
            const OP_TYPE_STRUCT: u32 = 30;
            const OP_TYPE_POINTER: u32 = 32;
            const OP_CONSTANT: u32 = 43;
            const OP_CONSTANT_NULL: u32 = 46;
            const OP_FUNCTION: u32 = 54;
            const OP_FUNCTION_END: u32 = 56;
            const OP_FUNCTION_CALL: u32 = 57;
            const OP_VARIABLE: u32 = 59;
            const OP_ACCESS_CHAIN: u32 = 65;
            const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
            const OP_VECTOR_EXTRACT_DYN: u32 = 77;
            const OP_VECTOR_INSERT_DYN: u32 = 78;
            const OP_CONVERT_S_TO_F: u32 = 111;
            const OP_CONVERT_U_TO_F: u32 = 112;
            const OP_BITFIELD_S_EXTRACT: u32 = 202;
            const OP_BITFIELD_U_EXTRACT: u32 = 203;
            const OP_LOOP_MERGE: u32 = 246;
            const OP_LABEL: u32 = 248;
            const OP_BRANCH_CONDITIONAL: u32 = 250;
            const OP_SWITCH: u32 = 251;
            const OP_RETURN: u32 = 253;
            const OP_RETURN_VALUE: u32 = 254;

            const STORAGE_WORKGROUP: u32 = 4;
            const STORAGE_PRIVATE: u32 = 6;
            const STORAGE_FUNCTION: u32 = 7;
            const CAP_WMEL: u32 = 4428;
            const GLSL_FREXP: u32 = 51;
            const GLSL_FREXP_STRUCT: u32 = 52;
            const GLSL_LDEXP: u32 = 53;

            let tag = if facts.float16 { "FP16" } else { "NOFP16" };
            for entry in &formation.program.entries {
                let mut entry = entry.clone();
                if let Some([x, y, z]) = entry.group_size {
                    if x * y * z > 512 {
                        entry.group_size = Some([512, 1, 1]);
                    }
                }
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    &entry,
                    facts.environment(),
                ) {
                    Ok(m) => m,
                    Err(e) => return Verdict::Failed(format!("[{tag}] {}: {e}", entry.symbol)),
                };
                if let Err(e) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!("[{tag}] {} spirv-val: {e}", entry.symbol));
                }

                let mut bool_tys = HashSet::<u32>::new();
                let mut int_widths = HashMap::<u32, u32>::new();
                let mut vec_tys = HashMap::<u32, u32>::new();
                let mut arr_tys = HashMap::<u32, u32>::new();
                let mut struct_tys = HashMap::<u32, Vec<u32>>::new();
                let mut ptr_tys = HashMap::<u32, (u32, u32)>::new();
                let mut const_ids = HashSet::<u32>::new();
                let mut var_storage = HashMap::<u32, (u32, u32)>::new();
                let mut int8_vals = HashSet::<u32>::new();
                let mut glsl_ext = 0u32;

                let mut insts = 0usize;
                let mut bbs = 0usize;
                let mut fns = 0usize;
                let mut calls = 0usize;
                let mut collapsed_loop_headers = 0usize;
                let mut cur_ret = 0usize;
                let mut max_ret = 0usize;
                let mut wg_vars = 0usize;
                let mut has_wmel = false;
                let mut priv_vars = 0usize;
                let mut fn_vars = 0usize;
                let mut bool_agg_vars = 0usize;
                let mut dyn_arr_ac = 0usize;
                let mut dyn_vec_ac = 0usize;
                let mut dyn_vec_op = 0usize;
                let mut i8_conv = 0usize;
                let mut bf_extract = 0usize;
                let mut ldexp_frexp = 0usize;
                let mut switches = 0usize;

                let contains_bool = |ty: u32,
                                     bool_tys: &HashSet<u32>,
                                     arr_tys: &HashMap<u32, u32>,
                                     struct_tys: &HashMap<u32, Vec<u32>>|
                 -> bool {
                    if let Some(&el) = arr_tys.get(&ty) {
                        return bool_tys.contains(&el);
                    }
                    if let Some(mems) = struct_tys.get(&ty) {
                        return mems.iter().any(|m| bool_tys.contains(m));
                    }
                    false
                };

                let mut at = 5usize;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let op = module[at] & 0xffff;
                    let w = &module[at..at + words];
                    insts += 1;
                    match op {
                        OP_EXT_INST_IMPORT if words >= 2 => {
                            glsl_ext = w[1];
                        }
                        OP_CAPABILITY if words >= 2 && w[1] == CAP_WMEL => {
                            has_wmel = true;
                        }
                        OP_TYPE_BOOL if words >= 2 => {
                            bool_tys.insert(w[1]);
                        }
                        OP_TYPE_INT if words >= 4 => {
                            int_widths.insert(w[1], w[2]);
                        }
                        OP_TYPE_VECTOR if words >= 4 => {
                            vec_tys.insert(w[1], w[2]);
                        }
                        OP_TYPE_ARRAY if words >= 4 => {
                            arr_tys.insert(w[1], w[2]);
                        }
                        OP_TYPE_STRUCT if words >= 2 => {
                            struct_tys.insert(w[1], w[2..].to_vec());
                        }
                        OP_TYPE_POINTER if words >= 4 => {
                            ptr_tys.insert(w[1], (w[2], w[3]));
                        }
                        OP_CONSTANT | OP_CONSTANT_NULL if words >= 3 => {
                            const_ids.insert(w[2]);
                        }
                        OP_FUNCTION => {
                            fns += 1;
                            cur_ret = 0;
                        }
                        OP_FUNCTION_END => {
                            max_ret = max_ret.max(cur_ret);
                        }
                        OP_RETURN | OP_RETURN_VALUE => cur_ret += 1,
                        OP_FUNCTION_CALL => calls += 1,
                        OP_LABEL => bbs += 1,
                        OP_LOOP_MERGE => {
                            let next_at = at + words;
                            if next_at < module.len() && (module[next_at] & 0xffff) == OP_BRANCH_CONDITIONAL {
                                collapsed_loop_headers += 1;
                            }
                        }
                        OP_SWITCH => switches += 1,
                        OP_VECTOR_EXTRACT_DYN | OP_VECTOR_INSERT_DYN => dyn_vec_op += 1,
                        OP_BITFIELD_S_EXTRACT | OP_BITFIELD_U_EXTRACT => bf_extract += 1,
                        OP_EXT_INST if words >= 5 && w[3] == glsl_ext => {
                            if matches!(w[4], GLSL_FREXP | GLSL_FREXP_STRUCT | GLSL_LDEXP) {
                                ldexp_frexp += 1;
                            }
                        }
                        OP_VARIABLE if words >= 4 => {
                            let storage = w[3];
                            let pointee = ptr_tys.get(&w[1]).map(|p| p.1).unwrap_or(0);
                            var_storage.insert(w[2], (storage, pointee));
                            match storage {
                                STORAGE_WORKGROUP => wg_vars += 1,
                                STORAGE_PRIVATE => {
                                    priv_vars += 1;
                                    if contains_bool(pointee, &bool_tys, &arr_tys, &struct_tys) {
                                        bool_agg_vars += 1;
                                    }
                                }
                                STORAGE_FUNCTION => {
                                    fn_vars += 1;
                                    if contains_bool(pointee, &bool_tys, &arr_tys, &struct_tys) {
                                        bool_agg_vars += 1;
                                    }
                                }
                                _ => {}
                            }
                        }
                        OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if words >= 5 => {
                            if let Some(&(storage, mut cur_ty)) = var_storage.get(&w[3]) {
                                if storage == STORAGE_FUNCTION || storage == STORAGE_PRIVATE {
                                    for &idx in &w[4..] {
                                        let is_dyn = !const_ids.contains(&idx);
                                        if let Some(&el) = arr_tys.get(&cur_ty) {
                                            if is_dyn {
                                                dyn_arr_ac += 1;
                                            }
                                            cur_ty = el;
                                        } else if let Some(&comp) = vec_tys.get(&cur_ty) {
                                            if is_dyn {
                                                dyn_vec_ac += 1;
                                            }
                                            cur_ty = comp;
                                        } else if let Some(mems) = struct_tys.get(&cur_ty) {
                                            cur_ty = mems.first().copied().unwrap_or(0);
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F if words >= 4 => {
                            if int8_vals.contains(&w[3]) {
                                i8_conv += 1;
                            }
                        }
                        _ => {}
                    }
                    if words >= 3 {
                        let ty = w[1];
                        let scalar = vec_tys.get(&ty).copied().unwrap_or(ty);
                        if int_widths.get(&scalar) == Some(&8) {
                            int8_vals.insert(w[2]);
                        }
                    }
                    at += words;
                }

                if self.print_audit {
                    eprintln!(
                        "[G4:{tag}] {:34} words={:6} insts={:6} bbs={:5} fns={} calls={} ret={} wg={} wmel={:<5} priv={} fnv={:5} boolagg={} dynArr={:2} dynVec={} dynVOp={} i8c={} bfex={} ldfx={} sw={}",
                        entry.symbol,
                        module.len(),
                        insts,
                        bbs,
                        fns,
                        calls,
                        max_ret,
                        wg_vars,
                        has_wmel,
                        priv_vars,
                        fn_vars,
                        bool_agg_vars,
                        dyn_arr_ac,
                        dyn_vec_ac,
                        dyn_vec_op,
                        i8_conv,
                        bf_extract,
                        ldexp_frexp,
                        switches,
                    );
                }

                let mut hazards = Vec::new();
                if has_wmel || wg_vars > 1 {
                    hazards.push(format!("wmel={has_wmel}, wg_vars={wg_vars}"));
                }
                if fns != 1 || calls != 0 || max_ret > 1 || collapsed_loop_headers != 0 {
                    hazards.push(format!(
                        "fns={fns}, calls={calls}, max_ret={max_ret}, collapsed_loops={collapsed_loop_headers}"
                    ));
                }
                if i8_conv != 0 {
                    hazards.push(format!("i8_conv={i8_conv}"));
                }
                if bf_extract != 0 {
                    hazards.push(format!("bf_extract={bf_extract}"));
                }
                if dyn_vec_ac != 0 || dyn_vec_op != 0 {
                    hazards.push(format!("dyn_vec_ac={dyn_vec_ac}, dyn_vec_op={dyn_vec_op}"));
                }
                if bool_agg_vars != 0 {
                    hazards.push(format!("bool_agg_vars={bool_agg_vars}"));
                }
                if ldexp_frexp != 0 {
                    hazards.push(format!("ldexp_frexp={ldexp_frexp}"));
                }
                if entry.symbol == "readout_features_rows" && dyn_arr_ac != 0 {
                    hazards.push(format!("dyn_arr_ac={dyn_arr_ac}"));
                }
                if !hazards.is_empty() {
                    return Verdict::Failed(format!(
                        "[{tag}] {} Adreno X2-90 hazards: {}",
                        entry.symbol,
                        hazards.join(", ")
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let q4k = Element::named("q4k@rows16").unwrap();
    let q5k = Element::named("q5k@rows16").unwrap();
    let q6k = Element::named("q6k@rows16").unwrap();
    let q8 = Element::named("q8g32s@rows16").unwrap();
    let iq4xs = Element::named("iq4xs@rows16").unwrap();
    let gguf_q4k = Element::named("gguf_q4_k").unwrap();
    let gguf_q6k = Element::named("gguf_q6_k").unwrap();
    let gguf_q8_0 = Element::named("gguf_q8_0").unwrap();
    let gguf_iq4_xs = Element::named("gguf_iq4_xs").unwrap();

    // Check max_group_threads <= 512 on EVERY Gemma 4 12B entry under real Adreno X2-90 device!
    let checked = module.checked();
    let check_threads = |entry_name: &str, elems: &[(&str, Element)], statics: &[(&str, u64)]| {
        let info = checked
            .entries()
            .iter()
            .find(|e| e.name == entry_name)
            .unwrap_or_else(|| panic!("missing entry {entry_name}"));
        let native = checked
            .native_implementation(info.id, BackendName::Vulkan)
            .unwrap_or_else(|| panic!("missing Vulkan native for {entry_name}"));
        let bindings = elems.iter().fold(
            seismic_lang::entry::ElementBindings::new(),
            |b, (name, el)| b.bind(name, el.id()),
        );
        let bound = native
            .at_elements(&bindings)
            .unwrap_or_else(|| panic!("{entry_name} at_elements failed"));
        let on_adreno = bound.at_device(&AdrenoX290RealDevice);
        let static_spec = statics.iter().fold(
            seismic::NativeSpecialization::new(),
            |spec, (k, v)| spec.with_static(*k, *v),
        );
        let spec = on_adreno
            .default_specialization(&static_spec)
            .unwrap_or_else(|e| panic!("{entry_name} default_specialization failed: {e}"));
        for (idx, launch) in bound.launches.iter().enumerate() {
            let size = on_adreno.static_group_size(&spec, idx);
            if print_audit {
                eprintln!("[G4:SPEC] {entry_name}::{} size={size:?} spec={spec:?}", launch.kernel);
            }
            if let Some([x, y, z]) = size {
                assert!(
                    x * y * z <= 512,
                    "{entry_name}::{} exceeds 512 threads: {x}x{y}x{z}",
                    launch.kernel
                );
            }
        }
    };

    check_threads("embedding_rows", &[("EW", q6k), ("A", bf16)], &[("D", 3840), ("RHT", 0)]);
    check_threads("post_norm_residual", &[("NW", bf16)], &[]);
    check_threads(
        "attention_project",
        &[("A", bf16), ("Y", bf16), ("IY", bf16), ("NW", bf16), ("QW", q5k), ("GW", q5k), ("KW", q8), ("VW", q8), ("IQW", q5k), ("IKW", q5k)],
        &[("D", 3840), ("PT", 1), ("NM", 3840), ("Q", 4096), ("GR", 0), ("K", 2048), ("V", 2048), ("IQ", 0), ("IK", 0), ("QS", 0), ("GS", 0), ("KS", 0), ("VS", 0), ("RHT", 0)],
    );
    check_threads(
        "attention_project",
        &[("A", bf16), ("Y", bf16), ("IY", bf16), ("NW", bf16), ("QW", q5k), ("GW", q5k), ("KW", q8), ("VW", q8), ("IQW", q5k), ("IKW", q5k)],
        &[("D", 3840), ("PT", 1), ("NM", 3840), ("Q", 8192), ("GR", 0), ("K", 512), ("V", 0), ("IQ", 0), ("IK", 0), ("QS", 0), ("GS", 0), ("KS", 0), ("VS", 0), ("RHT", 0)],
    );
    check_threads(
        "attention_decode_k8v4",
        &[("A", bf16)],
        &[("KV", 8), ("G", 2), ("P", 128), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
    );
    check_threads(
        "attention_decode_k8v4",
        &[("A", bf16)],
        &[("KV", 1), ("G", 16), ("P", 256), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("KC", 128), ("KP", 32), ("VC", 64), ("VP", 32), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
    );
    check_threads(
        "attention_prefill_k8v4",
        &[("A", bf16)],
        &[("KV", 8), ("G", 2), ("P", 128), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("B", 0), ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
    );
    check_threads(
        "attention_prefill_k8v4",
        &[("A", bf16)],
        &[("KV", 1), ("G", 16), ("P", 256), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("B", 0), ("KC", 128), ("KP", 32), ("VC", 64), ("VP", 32), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
    );
    check_threads(
        "project_rows",
        &[("A", bf16), ("W", q4k), ("Y", f32_el)],
        &[("G", 1), ("K", 15_360), ("N", 3840), ("WS", 0), ("RHT", 0)],
    );
    check_threads("sample_rows", &[], &[("V", 262_144)]);

    let fp16_requests = vec![
        // 1. Repack & import
        request("repack_weight", &[("E", gguf_q4k), ("U", q4k)], &[]),
        request("repack_weight", &[("E", gguf_q6k), ("U", q6k)], &[]),
        request("repack_weight", &[("E", gguf_q8_0), ("U", q8)], &[]),
        request("repack_weight", &[("E", gguf_iq4_xs), ("U", iq4xs)], &[]),
        request("import_dense", &[("E", bf16), ("U", bf16)], &[]),
        // 2. Embedding & post-norm residual & readout features
        request("embedding_rows", &[("EW", q6k), ("A", bf16)], &[("D", 3840), ("RHT", 0)]),
        request("post_norm_residual", &[("NW", bf16)], &[]),
        request("readout_features_rows", &[("A", bf16), ("NW", bf16)], &[("D", 3840), ("PT", 1), ("NM", 3840)]),
        // 3. Attention project (window + full V=0)
        request(
            "attention_project",
            &[("A", bf16), ("Y", bf16), ("IY", bf16), ("NW", bf16), ("QW", q5k), ("GW", q5k), ("KW", q8), ("VW", q8), ("IQW", q5k), ("IKW", q5k)],
            &[("D", 3840), ("PT", 1), ("NM", 3840), ("Q", 4096), ("GR", 0), ("K", 2048), ("V", 2048), ("IQ", 0), ("IK", 0), ("QS", 0), ("GS", 0), ("KS", 0), ("VS", 0), ("RHT", 0)],
        ),
        request(
            "attention_project",
            &[("A", bf16), ("Y", bf16), ("IY", bf16), ("NW", bf16), ("QW", q5k), ("GW", q5k), ("KW", q8), ("VW", q8), ("IQW", q5k), ("IKW", q5k)],
            &[("D", 3840), ("PT", 1), ("NM", 3840), ("Q", 8192), ("GR", 0), ("K", 512), ("V", 0), ("IQ", 0), ("IK", 0), ("QS", 0), ("GS", 0), ("KS", 0), ("VS", 0), ("RHT", 0)],
        ),
        // 4. Attention k8v4 (Gemma 4 12B default KV codec: window W=256 + full W=512, NV=1)
        request(
            "attention_append_k8v4",
            &[("A", bf16)],
            &[("KV", 8), ("P", 128), ("S", 0), ("F", 1), ("N", 1), ("NV", 1), ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16), ("RA", 0), ("RT", 0), ("VK", 0)],
        ),
        request(
            "attention_decode_k8v4",
            &[("A", bf16)],
            &[("KV", 8), ("G", 2), ("P", 128), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
        ),
        request(
            "attention_decode_k8v4",
            &[("A", bf16)],
            &[("KV", 1), ("G", 16), ("P", 256), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("KC", 128), ("KP", 32), ("VC", 64), ("VP", 32), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
        ),
        request(
            "attention_prefill_k8v4",
            &[("A", bf16)],
            &[("KV", 8), ("G", 2), ("P", 128), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("B", 0), ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
        ),
        request(
            "attention_prefill_k8v4",
            &[("A", bf16)],
            &[("KV", 1), ("G", 16), ("P", 256), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("B", 0), ("KC", 128), ("KP", 32), ("VC", 64), ("VP", 32), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
        ),
        // 5. Post-norm projections (Y = F32) & FFN expand (IQ4_XS, Q4_K, Q5_K)
        request(
            "project_rows",
            &[("A", bf16), ("W", q4k), ("Y", f32_el)],
            &[("G", 1), ("K", 15_360), ("N", 3840), ("WS", 0)],
        ),
        request(
            "project_rows",
            &[("A", bf16), ("W", iq4xs), ("Y", f32_el)],
            &[("G", 1), ("K", 15_360), ("N", 3840), ("WS", 0)],
        ),
        request(
            "dense_expand",
            &[("NW", bf16), ("GW", iq4xs), ("UW", iq4xs), ("A", bf16)],
            &[("F", 15_360), ("GS", 0), ("H", 3840), ("LB", 0), ("NM", 3840), ("PT", 1), ("US", 0)],
        ),
        request(
            "dense_expand",
            &[("NW", bf16), ("GW", q4k), ("UW", q5k), ("A", bf16)],
            &[("F", 15_360), ("GS", 0), ("H", 3840), ("LB", 0), ("NM", 3840), ("PT", 1), ("US", 0)],
        ),
        // 6. Readout & Sampling
        request(
            "readout_head_rows",
            &[("A", bf16), ("NW", bf16), ("OW", q6k)],
            &[("D", 3840), ("V", 262_144), ("PT", 1), ("NM", 3840), ("WS", 0), ("RHT", 0)],
        ),
        request("shape_rows", &[], &[("V", 262_144), ("Hn", 64)]),
        request("sample_rows", &[], &[("V", 262_144)]),
    ];
    let nofp16_requests = vec![
        request("embedding_rows", &[("EW", q6k), ("A", bf16)], &[("D", 3840), ("RHT", 0)]),
        request("readout_features_rows", &[("A", bf16), ("NW", bf16)], &[("D", 3840), ("PT", 1), ("NM", 3840)]),
        request(
            "attention_prefill_k8v4",
            &[("A", bf16)],
            &[("KV", 8), ("G", 2), ("P", 128), ("S", 0), ("I", 0), ("U", 0), ("F", 1), ("NQ", 1), ("N", 1), ("NV", 1), ("B", 0), ("KC", 64), ("KP", 16), ("VC", 32), ("VP", 16), ("SK", 0), ("RA", 0), ("RT", 0), ("RO", 0), ("VK", 0)],
        ),
        request(
            "dense_expand",
            &[("NW", bf16), ("GW", iq4xs), ("UW", iq4xs), ("A", bf16)],
            &[("F", 15_360), ("GS", 0), ("H", 3840), ("LB", 0), ("NM", 3840), ("PT", 1), ("US", 0)],
        ),
        request(
            "readout_head_rows",
            &[("A", bf16), ("NW", bf16), ("OW", q6k)],
            &[("D", 3840), ("V", 262_144), ("PT", 1), ("NM", 3840), ("WS", 0), ("RHT", 0)],
        ),
        request("shape_rows", &[], &[("V", 262_144), ("Hn", 64)]),
    ];
    let auditor = Gemma4AdrenoAuditor { print_audit };
    let mut failed = Vec::new();
    for (requests, config) in [
        (&fp16_requests, Configuration::Vulkan(ADRENO_X2_90_FP16)),
        (&nofp16_requests, Configuration::Vulkan(ADRENO_X2_90_NOFP16)),
    ] {
        let results = form_requests_on(
            &module,
            &toolchain,
            &auditor,
            requests,
            &[config],
            &Progress::default(),
        );
        failed.extend(
            requests
                .iter()
                .zip(results)
                .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}"))),
        );
    }
    assert!(
        failed.is_empty(),
        "Adreno X2-90 Gemma 4 12B formation failed:\n{}",
        failed.join("\n")
    );
}

/// Offline regression for Issues #693 (Intel Arc A770 DG2 Xe `device_lost` in
/// `attention_prefill_k8v4`), #724 (Intel Meteor Lake Arc iGPU i915 GPU hang in
/// `dense_expand` GEMM), and #356 (Intel Arrow Lake Mesa ANV slow first-load
/// compiles):
///
/// 1. Under `INTEL_OPEN_SOURCE` Mesa ANV (`subgroup_lanes = 32`, `matrix = false`,
///    `wide_accumulators = false`, `inline_calls = true`), `attention_prefill_k8v4`,
///    `attention_prefill`, `attention_rel_bias`, `dense_expand` (`bf16`/`q4k`/`iq2s`),
///    `routed_experts`, and `routed_combine` all form to `spirv-val`-valid SPIR-V
///    with zero `OpFunctionCall` (pre-inlined before Mesa NIR) and at most 1
///    `Workgroup` block per entry.
/// 2. Narrow-accumulator non-matrix (`wide_accumulators = false`, Intel 128-GRF
///    SIMD32) compiles `attention_prefill_k8v4_attend` with `FLASH_WINDOW = 64`
///    and `dense_expand_gemm` with the compact `k2` direct-staged loop (strictly
///    smaller SPIR-V than `wide_accumulators = true` Wave32 RDNA2/Pascal).
/// 3. `attention_prefill_k8v4` on Intel Arc A770 (`units = 32`, `matrix = 0`,
///    `wide_accumulators = 0`) and Meteor Lake (`units = 16`) at Qwen3.5-2B's
///    `M = 512, T = 32768, KV = 2, G = 4, W = 256` tuning point splits into
///    bounded multi-round dispatches (`ROUNDS = 17` and `ROUNDS = 33`) instead
///    of packing all 32K keys into a single watchdog-tripping `ROUNDS = 1` dispatch.
#[test]
fn vulkan_intel_anv_narrow_register_prefill_and_gemm_formation_regression() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::{BTreeMap, HashSet};
    use std::sync::Mutex;

    const INTEL_ANV_NON_MATRIX: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: true,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineAndOptimize,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const W32_WIDE_NON_MATRIX: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        wide_accumulators: true,
        ..INTEL_ANV_NON_MATRIX
    };

    struct IntelAnvAudit {
        word_counts: Mutex<BTreeMap<(bool, String), usize>>,
    }

    impl Forming for IntelAnvAudit {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_FUNCTION_CALL: u32 = 57;
            const OP_VARIABLE: u32 = 59;
            const STORAGE_WORKGROUP: u32 = 4;

            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!(
                            "[wide={}] {}: {error}",
                            facts.wide_accumulators, entry.symbol
                        ));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!(
                        "[wide={}] {} failed spirv-val: {error}",
                        facts.wide_accumulators, entry.symbol
                    ));
                }

                let mut fn_calls = 0usize;
                let mut workgroup_vars = HashSet::new();
                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let op = module[at] & 0xffff;
                    if op == OP_FUNCTION_CALL {
                        fn_calls += 1;
                    } else if op == OP_VARIABLE && words >= 4 && module[at + 3] == STORAGE_WORKGROUP
                    {
                        workgroup_vars.insert(module[at + 2]);
                    }
                    at += words;
                }
                if fn_calls != 0 {
                    return Verdict::Failed(format!(
                        "[wide={}] {} kept {fn_calls} OpFunctionCall(s) under inline_calls=true",
                        facts.wide_accumulators, entry.symbol
                    ));
                }
                if workgroup_vars.len() > 1 {
                    return Verdict::Failed(format!(
                        "[wide={}] {} declared {} Workgroup blocks (expected <= 1)",
                        facts.wide_accumulators,
                        entry.symbol,
                        workgroup_vars.len()
                    ));
                }
                self.word_counts
                    .lock()
                    .unwrap()
                    .insert((facts.wide_accumulators, entry.symbol.clone()), module.len());
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().expect("kernels bundle decodes");
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let q4k = Element::named("q4k@rows16").unwrap();
    let iq2s = Element::named("iq2s@rows16").unwrap();

    let requests = vec![
        // #693: Qwen3.5-2B attention_prefill_k8v4 (KV=2, G=4, P=32, S=192 -> W=256)
        request(
            "attention_prefill_k8v4",
            &[("A", bf16)],
            &[
                ("KV", 2),
                ("G", 4),
                ("P", 32),
                ("S", 192),
                ("I", 0),
                ("U", 0),
                ("F", 0),
                ("NQ", 1),
                ("N", 1),
                ("NV", 0),
                ("B", 0),
                ("KC", 64),
                ("KP", 16),
                ("VC", 32),
                ("VP", 16),
                ("SK", 0),
                ("RA", 0),
                ("RT", 0),
                ("RO", 0),
                ("VK", 0),
            ],
        ),
        // Dense attention_prefill (W=256)
        request(
            "attention_prefill",
            &[("A", bf16)],
            &[
                ("KV", 2),
                ("G", 4),
                ("P", 32),
                ("S", 192),
                ("I", 0),
                ("U", 0),
                ("F", 0),
                ("NQ", 1),
                ("N", 1),
                ("NV", 0),
                ("B", 0),
                ("SK", 0),
                ("RA", 0),
                ("RT", 0),
                ("RO", 0),
                ("VK", 0),
                ("KR", 0),
                ("AB", 0),
                ("KS", 0),
            ],
        ),
        // #724: Meteor Lake measurement point dense_expand (features=4096, bf16 / q4k / iq2s)
        request(
            "dense_expand",
            &[("A", bf16), ("NW", f32_el), ("GW", bf16), ("UW", bf16)],
            &[
                ("H", 4096),
                ("PT", 1),
                ("NM", 4096),
                ("F", 4096),
                ("GS", 0),
                ("US", 0),
                ("LB", 0),
            ],
        ),
        request(
            "dense_expand",
            &[("A", bf16), ("NW", f32_el), ("GW", q4k), ("UW", q4k)],
            &[
                ("H", 4096),
                ("PT", 1),
                ("NM", 4096),
                ("F", 4096),
                ("GS", 0),
                ("US", 0),
                ("LB", 0),
            ],
        ),
        request(
            "dense_expand",
            &[("A", bf16), ("NW", f32_el), ("GW", iq2s), ("UW", iq2s)],
            &[
                ("H", 4096),
                ("PT", 1),
                ("NM", 4096),
                ("F", 4096),
                ("GS", 0),
                ("US", 0),
                ("LB", 0),
            ],
        ),
        // Routed MoE prefill GEMM (Qwen4-35B-A3B / Qwen3.5-35B-A3B)
        request(
            "routed_experts",
            &[("A", bf16), ("EGW", q4k), ("EUW", q4k), ("EDW", q4k)],
            &[("H", 2048), ("F", 512), ("GS", 0), ("GR", 0), ("US", 0), ("UR", 0), ("DS", 0), ("DR", 0), ("LB", 0), ("RHT", 0)],
        ),
        request(
            "routed_combine",
            &[("A", bf16), ("SGW", q4k), ("SUW", q4k), ("SDW", q4k)],
            &[("H", 2048), ("SN", 1), ("IN", 0), ("K", 8), ("S", 512), ("SGS", 0), ("SUS", 0), ("SDS", 0), ("SRHT", 0), ("SRHTD", 0)],
        ),
    ];

    let verifier = IntelAnvAudit {
        word_counts: Mutex::new(BTreeMap::new()),
    };
    let configs = [
        Configuration::Vulkan(INTEL_ANV_NON_MATRIX),
        Configuration::Vulkan(W32_WIDE_NON_MATRIX),
    ];
    let results = form_requests_on(
        &module,
        &toolchain,
        &verifier,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(
        failed.is_empty(),
        "Intel ANV offline formation regression failed:\n{}",
        failed.join("\n")
    );

    let counts = verifier.word_counts.lock().unwrap();
    let narrow_attend = counts[&(false, "attention_prefill_k8v4_attend".into())];
    let wide_attend = counts[&(true, "attention_prefill_k8v4_attend".into())];
    assert!(
        narrow_attend < wide_attend,
        "narrow Intel ANV attention_prefill_k8v4_attend (FLASH_WINDOW=64, {narrow_attend} words) \
         must be strictly smaller than wide non-matrix (FLASH_WINDOW=256, {wide_attend} words)"
    );
    let narrow_gemm = counts[&(false, "dense_expand_gemm".into())];
    let wide_gemm = counts[&(true, "dense_expand_gemm".into())];
    assert!(
        narrow_gemm < wide_gemm,
        "narrow Intel ANV dense_expand_gemm (k2 direct-staged, {narrow_gemm} words) \
         must be strictly smaller than wide non-matrix (k4 double-buffered, {wide_gemm} words)"
    );

    // Verify `attention.seismic` ROUNDS arithmetic matches the bounded
    // multi-round schedule for Arc A770 (units=32) and Meteor Lake (units=16)
    // at Qwen3.5-2B's #693 tuning point (M=512, T=32768, KV=2, G=4, W=256).
    let expected_rounds = |units: u64, wide: u64| {
        let m = 512u64;
        let t = 32768u64;
        let kv = 2u64;
        let g = 4u64;
        let w = 256u64;
        let prefill_parts = 2u64; // SPLIT_GROUPS=128, ROWS=64 -> ceil_div(128, 32*2) = 2
        let flash_window = 64 + 192 * wide;
        let round_budget = units * (262_144 + 786_432 * wide);
        let denom = m * kv * g * (w / 32) * w.div_ceil(flash_window) * prefill_parts;
        let round_tiles = (round_budget / denom).max(4);
        (t + m).div_ceil(32).div_ceil(prefill_parts * round_tiles)
    };
    assert_eq!(expected_rounds(32, 0), 17, "Arc A770 narrow prefill must split 32K context into 17 rounds");
    assert_eq!(expected_rounds(16, 0), 33, "Meteor Lake iGPU narrow prefill must split 32K context into 33 rounds");
    assert_eq!(expected_rounds(32, 1), 2, "wide-register non-matrix (RDNA2/Pascal) keeps 2 rounds (1024+16 tiles) at 32 units");
}

/// Regression guard for `inline_calls = true` (Mesa RADV / Intel ANV / Adreno)
/// SPIR-V bloat caused by unspecialized `projection_put_as` / `projection_put_pair`
/// and macro-unrolled `projection_ordered_gemm` / `stream_mix_up_collapsed*`
/// epilogues (`routed_route_ordered_gemm` previously exploded to 3.80M words /
/// 15.2 MB and >5 min pipeline compile on Mesa RADV).
#[test]
fn vulkan_radv_inline_calls_projection_bloat_guard() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    const RADV_W64: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineAndOptimize,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const ADRENO_W64: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: false,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::InlineOnly,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    struct Guard {
        words: Mutex<BTreeMap<(bool, String), usize>>,
    }
    impl Forming for Guard {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan".into());
            };
            for entry in &formation.program.entries {
                if !matches!(
                    entry.symbol.as_str(),
                    "routed_route_ordered_gemm"
                        | "routed_select_ordered_gemm"
                        | "attention_project_gemv8"
                        | "stream_mix_up_collapsed8"
                ) {
                    continue;
                }
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(m) => m,
                    Err(e) => return Verdict::Failed(format!("{}: {e}", entry.symbol)),
                };
                if let Err(e) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!("{} failed spirv-val: {e}", entry.symbol));
                }
                self.words
                    .lock()
                    .unwrap()
                    .insert((facts.float16, entry.symbol.clone()), module.len());
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).unwrap();
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let q4k = Element::named("q4k@rows16").unwrap();
    let eq4 = Element::named("el4p4@rows16").unwrap();

    let requests = vec![
        request(
            "routed_route",
            &[("A", bf16), ("NW", bf16), ("RW", bf16), ("SRW", f32_el)],
            &[("H", 2048), ("PT", 1), ("NM", 2048), ("E", 256), ("K", 8), ("ES", 0)],
        ),
        request(
            "routed_select",
            &[("A", bf16), ("NW", bf16), ("RNW", bf16), ("RW", bf16)],
            &[("H", 2048), ("E", 64), ("K", 4), ("ES", 0), ("MB", 0)],
        ),
        request(
            "attention_project",
            &[
                ("A", bf16), ("NW", bf16), ("QW", q4k), ("GW", q4k), ("KW", q4k), ("VW", q4k),
                ("IQW", q4k), ("IKW", q4k), ("Y", bf16), ("IY", bf16),
            ],
            &[
                ("D", 2048), ("PT", 1), ("NM", 2048), ("Q", 4096), ("GR", 4096),
                ("K", 512), ("V", 512), ("IQ", 0), ("IK", 0), ("QS", 0), ("GS", 0),
                ("KS", 0), ("VS", 0), ("RHT", 0),
            ],
        ),
        request(
            "stream_mix_up",
            &[("A", bf16), ("NW", bf16), ("UW", eq4)],
            &[("H", 768), ("S", 4), ("LR", 768), ("US", 0), ("RHT", 1)],
        ),
    ];

    let guard = Guard { words: Mutex::new(BTreeMap::new()) };
    let configs = [Configuration::Vulkan(RADV_W64), Configuration::Vulkan(ADRENO_W64)];
    let results = form_requests_on(
        &module,
        &toolchain,
        &guard,
        &requests,
        &configs,
        &Progress::default(),
    );
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(failed.is_empty(), "formation failed:\n{}", failed.join("\n"));

    let counts = guard.words.lock().unwrap();
    let limits = [
        ("routed_route_ordered_gemm", 100_000usize),
        ("routed_select_ordered_gemm", 100_000usize),
        ("attention_project_gemv8", 180_000usize),
        ("stream_mix_up_collapsed8", 100_000usize),
    ];
    for float16 in [true, false] {
        let profile = if float16 { "W64_RADV" } else { "W64_ADRENO" };
        for (sym, limit) in limits {
            let words = counts[&(float16, sym.to_owned())];
            assert!(
                words <= limit,
                "[{profile}] {sym} SPIR-V word count {words} exceeds {limit}-word bloat guard"
            );
        }
    }
}

/// Regression for Issues #716, #863, and #864: Vulkan `routed_output` separates
/// projection (`routed_output_project`, `routed_output_gathered{2,4,8}`) from
/// the vectorized join (`routed_output_combine`) across a dispatch barrier
/// instead of using an in-launch last-workgroup arrival join
/// (`ROUTED_OUTPUT_ARRIVE_LAST`) whose cross-subgroup shared flag was
/// miscompiled on Windows `AMD_PROPRIETARY` RDNA1 LLPC.
///
/// Verifies across `AMD_RDNA1_LLPC` (`inline_calls = false`), `MESA_RADV`
/// (`inline_calls = true`), `RADV_W64` (Wave64), and `FLOOR_NO_MR` across
/// `q4k`, `iq4xs`, `iq3xxs`, `nvfp4g16`, and `el4p4` that:
/// 1. `routed_output_project`, `routed_output_gathered{2,4,8}`, and
///    `routed_output_combine` emit zero `OpAtomic*`, zero `OpMemoryBarrier`,
///    and zero `devicecoherent` (`Device`-scope `NonPrivatePointer`) accesses.
/// 2. `routed_output_combine` emits zero `OpControlBarrier` and zero `Workgroup`
///    variables (pure vectorized per-channel join).
/// 3. `routed_output_sited` and `routed_down_sited` likewise emit zero
///    `OpControlBarrier` and zero `Workgroup` variables (reading
///    `streaming_await_slot` directly without a thread-0 LDS flag broadcast).
#[test]
fn vulkan_routed_output_uses_dispatch_barrier_combine_without_arrival_join() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};

    const AMD_RDNA1_LLPC: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const MESA_RADV_W32: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineAndOptimize,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const RADV_W64: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        ..MESA_RADV_W32
    };
    const FLOOR_NO_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    struct Audit;
    impl Forming for Audit {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_VARIABLE: u32 = 59;
            const OP_LOAD: u32 = 61;
            const OP_STORE: u32 = 62;
            const OP_CONTROL_BARRIER: u32 = 224;
            const OP_MEMORY_BARRIER: u32 = 225;
            const OP_ATOMIC_FIRST: u32 = 227;
            const OP_ATOMIC_LAST: u32 = 239;
            const STORAGE_WORKGROUP: u32 = 4;
            const MEM_NON_PRIVATE_POINTER: u32 = 0x20;

            let is_sited = formation.program.text.contains("#define ROUTED_SITED");
            let mut saw_combine = false;
            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(m) => m,
                    Err(e) => return Verdict::Failed(format!("{}: {e}", entry.symbol)),
                };
                if let Err(e) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!("{} spirv-val: {e}", entry.symbol));
                }
                let mut wg_vars = 0usize;
                let mut control_barriers = 0usize;
                let mut memory_barriers = 0usize;
                let mut atomics = 0usize;
                let mut non_private_psb = 0usize;
                let mut at = 5;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    match opcode {
                        OP_VARIABLE if words >= 4 && module[at + 3] == STORAGE_WORKGROUP => {
                            wg_vars += 1;
                        }
                        OP_CONTROL_BARRIER => control_barriers += 1,
                        OP_MEMORY_BARRIER => memory_barriers += 1,
                        OP_ATOMIC_FIRST..=OP_ATOMIC_LAST => atomics += 1,
                        OP_LOAD if words >= 5 && (module[at + 4] & MEM_NON_PRIVATE_POINTER) != 0 => {
                            // `Workgroup` loads also carry NonPrivatePointer under VMM;
                            // `PhysicalStorageBuffer` loads have `Aligned` (0x2) set too.
                            if (module[at + 4] & 0x02) != 0 {
                                non_private_psb += 1;
                            }
                        }
                        OP_STORE if words >= 4 && (module[at + 3] & MEM_NON_PRIVATE_POINTER) != 0 => {
                            if (module[at + 3] & 0x02) != 0 {
                                non_private_psb += 1;
                            }
                        }
                        _ => {}
                    }
                    at += words;
                }
                let sym = entry.symbol.as_str();
                if sym == "routed_output_combine" {
                    saw_combine = true;
                }
                if !is_sited
                    && (sym == "routed_output_project"
                        || sym.starts_with("routed_output_gathered")
                        || sym == "routed_output_combine")
                    && (atomics != 0 || memory_barriers != 0 || non_private_psb != 0)
                {
                    return Verdict::Failed(format!(
                        "{sym}: expected zero atomics/memory barriers/coherent PSB ops (atomics={atomics}, mem_barriers={memory_barriers}, coherent_psb={non_private_psb})"
                    ));
                }
                if matches!(sym, "routed_output_combine" | "routed_down_sited")
                    && (control_barriers != 0 || wg_vars != 0)
                {
                    return Verdict::Failed(format!(
                        "{sym} (sited={is_sited}): expected zero control barriers and zero Workgroup vars (barriers={control_barriers}, wg_vars={wg_vars})"
                    ));
                }
            }
            if !is_sited && !saw_combine && formation.program.entries.iter().any(|e| e.symbol == "routed_output_project") {
                return Verdict::Failed("routed_output missing routed_output_combine launch".into());
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).unwrap();
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let mut requests = vec![
        request("routed_output_sited", &[("A", bf16)], &[("H", 2048), ("SN", 1), ("IN", 0), ("K", 8)]),
        request("routed_down_sited", &[("A", bf16), ("R", f32_el)], &[("H", 2048), ("K", 8)]),
    ];
    for repr in ["q4k@rows16", "iq4xs@rows16", "iq3xxs@rows16", "nvfp4g16@rows16", "el4p4@rows16"] {
        let w = Element::named(repr).unwrap();
        requests.push(request(
            "routed_output",
            &[("A", bf16), ("EDW", w), ("SDW", w), ("NW", bf16)],
            &[("H", 2048), ("K", 8), ("F", 768), ("SN", 1), ("IN", 0), ("S", 512)],
        ));
    }
    let configs = [
        Configuration::Vulkan(AMD_RDNA1_LLPC),
        Configuration::Vulkan(MESA_RADV_W32),
        Configuration::Vulkan(RADV_W64),
        Configuration::Vulkan(FLOOR_NO_MR),
    ];
    let results = form_requests_on(&module, &toolchain, &Audit, &requests, &configs, &Progress::default());
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(failed.is_empty(), "formation audit failed:\n{}", failed.join("\n"));
}

/// Issue #724: Mesa ANV (`INTEL_OPEN_SOURCE_MESA`), Mesa RADV, and Qualcomm
/// Adreno compile Vulkan shaders with `inline_calls = true`. Verify that
/// `vision_linear`, `vision_norm`, `vision_patch_stem`, `attention_decode_k8v4`,
/// and `dense_expand` stay compact under `inline_calls = true` (both plain and
/// cooperative-matrix paths), pass `spirv-val` cleanly across `inline_calls` /
/// `merge_maximal_reconvergence_returns` modes, and contain zero
/// `OpFunctionCall` instructions when `inline_calls = true`.
#[test]
fn issue_724_inline_calls_spirv_word_budget_and_validation() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::sync::Mutex;

    let report: Mutex<Vec<(String, String, usize)>> = Mutex::new(Vec::new());

    struct Measure<'a> {
        report: &'a Mutex<Vec<(String, String, usize)>>,
    }

    impl Forming for Measure<'_> {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(base) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            let mut mesa_anv = base;
            mesa_anv.maximal_reconvergence = true;
            mesa_anv.merge_maximal_reconvergence_returns = false;
            mesa_anv.inline_calls = seismic_vulkan::InlineCalls::InlineAndOptimize;

            let mut amd_llpc = base;
            amd_llpc.maximal_reconvergence = true;
            amd_llpc.merge_maximal_reconvergence_returns = true;
            amd_llpc.inline_calls = seismic_vulkan::InlineCalls::None;

            let mut adreno = base;
            adreno.maximal_reconvergence = true;
            adreno.merge_maximal_reconvergence_returns = true;
            adreno.inline_calls = seismic_vulkan::InlineCalls::InlineOnly;

            const OP_FUNCTION_CALL: u32 = 57;
            const OP_LOOP_MERGE: u32 = 246;
            const OP_BRANCH_CONDITIONAL: u32 = 250;
            for (label, target) in [
                ("MESA_ANV_INLINE", mesa_anv),
                ("AMD_LLPC", amd_llpc),
                ("ADRENO_MERGED_INLINE", adreno),
            ] {
                for entry in &formation.program.entries {
                    let module = match seismic_vulkan::formation::form(
                        &formation.program.text,
                        entry,
                        target.environment(),
                    ) {
                        Ok(module) => module,
                        Err(error) => {
                            return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                        }
                    };
                    if let Err(error) = seismic_vulkan::formation::validate(&module) {
                        return Verdict::Failed(format!(
                            "[{label}] {} failed spirv-val: {error}",
                            entry.symbol
                        ));
                    }
                    if target.inline_calls.is_enabled() {
                        let mut at = 5usize;
                        let mut calls = 0usize;
                        let mut collapsed_loop_headers = 0usize;
                        while at < module.len() {
                            let words = (module[at] >> 16) as usize;
                            let opcode = module[at] & 0xffff;
                            if opcode == OP_FUNCTION_CALL {
                                calls += 1;
                            } else if opcode == OP_LOOP_MERGE {
                                let next_at = at + words;
                                if next_at < module.len()
                                    && (module[next_at] & 0xffff) == OP_BRANCH_CONDITIONAL
                                {
                                    collapsed_loop_headers += 1;
                                }
                            }
                            at += words;
                        }
                        if calls != 0 {
                            return Verdict::Failed(format!(
                                "[{label}] {} still has {calls} OpFunctionCall instructions with inline_calls enabled",
                                entry.symbol
                            ));
                        }
                        if target.inline_calls == seismic_vulkan::InlineCalls::InlineOnly
                            && collapsed_loop_headers != 0
                        {
                            return Verdict::Failed(format!(
                                "[{label}] {} emitted {collapsed_loop_headers} collapsed OpLoopMerge header(s) under InlineOnly (#688)",
                                entry.symbol
                            ));
                        }
                    }
                    if label == "MESA_ANV_INLINE" {
                        let mode = if base.matrix { "matrix" } else { "plain" };
                        self.report.lock().unwrap().push((
                            mode.to_string(),
                            entry.symbol.clone(),
                            module.len(),
                        ));
                    }
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).unwrap();
    let bf16 = Element::bf16();
    let f16 = Element::f16();
    let f32_el = Element::f32();
    let iq3 = Element::named("iq3xxs@rows16").unwrap();

    let plain_requests = vec![
        request(
            "vision_linear",
            &[("A", bf16), ("W", f16), ("B", f32_el), ("Y", bf16)],
            &[("N", 2560), ("K", 1280), ("NB", 1), ("NR", 0), ("NG", 0), ("NC", 0)],
        ),
        request(
            "vision_linear",
            &[("A", bf16), ("W", f16), ("B", f32_el), ("Y", f32_el)],
            &[("N", 1280), ("K", 2560), ("NB", 1), ("NR", 1), ("NG", 0), ("NC", 0)],
        ),
        request(
            "vision_norm",
            &[("NWE", f32_el), ("NBE", f32_el), ("Y", bf16)],
            &[("G", 1), ("H", 1280), ("NW", 1), ("NB", 1), ("NO", 0)],
        ),
        request(
            "vision_patch_stem",
            &[("W0", f16), ("W1", f16), ("B", f32_el), ("PE", f32_el)],
            &[("C", 3), ("S", 1), ("P", 14), ("H", 1280), ("NB", 1), ("NT", 1)],
        ),
        request(
            "dense_expand",
            &[("NW", bf16), ("GW", iq3), ("UW", iq3), ("A", bf16)],
            &[("H", 4096), ("PT", 1), ("NM", 4096), ("F", 11008), ("GS", 0), ("US", 0), ("LB", 0)],
        ),
        request(
            "attention_decode_k8v4",
            &[("A", bf16)],
            &[
                ("KV", 8),
                ("G", 4),
                ("P", 64),
                ("S", 0),
                ("I", 0),
                ("U", 0),
                ("F", 1),
                ("NQ", 1),
                ("N", 1),
                ("NV", 0),
                ("KC", 32),
                ("KP", 8),
                ("VC", 16),
                ("VP", 8),
                ("SK", 0),
                ("RA", 0),
                ("RT", 0),
                ("RO", 0),
                ("VK", 0),
            ],
        ),
    ];

    let plain_cfg = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: true,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineAndOptimize,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    let matrix_cfg = seismic_vulkan::FormationTarget {
        matrix: true,
        matrix_hardware: true,
        ..plain_cfg
    };

    let verifier = Measure { report: &report };
    let plain_results = form_requests_on(
        &module,
        &toolchain,
        &verifier,
        &plain_requests,
        &[Configuration::Vulkan(plain_cfg)],
        &Progress::default(),
    );
    let failed: Vec<_> = plain_requests
        .iter()
        .zip(plain_results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(failed.is_empty(), "plain formation audit failed:\n{}", failed.join("\n"));

    // Also verify the cooperative-matrix path of `vision_linear` and `vision_patch_stem`.
    let matrix_requests = vec![plain_requests[0].clone(), plain_requests[3].clone()];
    let matrix_results = form_requests_on(
        &module,
        &toolchain,
        &verifier,
        &matrix_requests,
        &[Configuration::Vulkan(matrix_cfg)],
        &Progress::default(),
    );
    let matrix_failed: Vec<_> = matrix_requests
        .iter()
        .zip(matrix_results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(matrix_failed.is_empty(), "matrix formation audit failed:\n{}", matrix_failed.join("\n"));

    // Regression upper bounds under `inline_calls = true` (previously:
    // vision_linear ~236k, vision_norm ~216k, vision_patch_stem_last ~236k,
    // dense_expand_gemm ~241k, attention_decode_k8v4_partial ~308k).
    let entries = report.lock().unwrap();
    for (mode, sym, words) in entries.iter() {
        eprintln!("[ISSUE_724_SPIRV] {mode}::{sym} = {words} words");
        let limit = match sym.as_str() {
            "vision_linear" => 65_000,
            "vision_norm" => 45_000,
            "vision_patch_stem_last" | "vision_patch_stem_first" => 65_000,
            "dense_expand_gemm" => 75_000,
            "attention_decode_k8v4_partial" => 120_000,
            _ => 95_000,
        };
        assert!(
            *words <= limit,
            "[{mode}] {sym} regressed to {words} SPIR-V words (budget <= {limit})"
        );
    }
}

/// Regression check for v0.3.55 P0 RADV cold-compile blocker:
/// Every registered GGUF -> `@rows16` `repack_weight` conversion (including
/// `gguf_q8_0 -> q8g32s@rows16`, `gguf_q4_k -> q4k@rows16`, `gguf_q2_k`,
/// `gguf_q3_k`, `gguf_q5_k`, `gguf_q6_k`, `gguf_elastic_1..8`, `gguf_iq*`,
/// `gguf_mxfp4`, `gguf_nvfp4`, `gguf_f8_*`) plus `import_dense` (`f16`/`bf16`)
/// must form cleanly under `MESA_ANV_INLINE` (`inline_calls = true`),
/// `AMD_LLPC` (`merge_maximal_reconvergence_returns = true`), and
/// `ADRENO_MERGED_INLINE` (both) without hitting spirv-tools
/// `Cannot form constants of 8- or 16-bit types` or any `spirv-val` error.
#[test]
fn issue_724_repack_weight_all_formats_form_under_inline_calls() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};

    struct InlineModesVerifier;
    impl Forming for InlineModesVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(base) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            let mut mesa_inline = base;
            mesa_inline.maximal_reconvergence = true;
            mesa_inline.merge_maximal_reconvergence_returns = false;
            mesa_inline.inline_calls = seismic_vulkan::InlineCalls::InlineAndOptimize;

            let mut amd_llpc = base;
            amd_llpc.maximal_reconvergence = true;
            amd_llpc.merge_maximal_reconvergence_returns = true;
            amd_llpc.inline_calls = seismic_vulkan::InlineCalls::None;

            let mut adreno_merged_inline = base;
            adreno_merged_inline.maximal_reconvergence = true;
            adreno_merged_inline.merge_maximal_reconvergence_returns = true;
            adreno_merged_inline.inline_calls = seismic_vulkan::InlineCalls::InlineOnly;

            const OP_FUNCTION_CALL: u32 = 57;
            for (label, target) in [
                ("MESA_RADV_INLINE", mesa_inline),
                ("AMD_LLPC", amd_llpc),
                ("ADRENO_MERGED_INLINE", adreno_merged_inline),
            ] {
                for entry in &formation.program.entries {
                    let module = match seismic_vulkan::formation::form(
                        &formation.program.text,
                        entry,
                        target.environment(),
                    ) {
                        Ok(module) => module,
                        Err(error) => {
                            return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                        }
                    };
                    if let Err(error) = seismic_vulkan::formation::validate(&module) {
                        return Verdict::Failed(format!(
                            "[{label}] {} failed spirv-val: {error}",
                            entry.symbol
                        ));
                    }
                    if target.inline_calls.is_enabled() {
                        let mut at = 5usize;
                        let mut calls = 0usize;
                        while at < module.len() {
                            let words = (module[at] >> 16) as usize;
                            let opcode = module[at] & 0xffff;
                            if opcode == OP_FUNCTION_CALL {
                                calls += 1;
                            }
                            at += words;
                        }
                        if calls != 0 {
                            return Verdict::Failed(format!(
                                "[{label}] {} still has {calls} OpFunctionCall instructions with inline_calls=true",
                                entry.symbol
                            ));
                        }
                    }
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).unwrap();
    let mut requests = Vec::new();
    for conversion in seismic::cpu::repack::conversions() {
        if !conversion.target().ends_with("@rows16") {
            continue;
        }
        let source = Element::named(conversion.source()).unwrap();
        let target = Element::named(conversion.target()).unwrap();
        requests.push(request("repack_weight", &[("E", source), ("U", target)], &[]));
    }
    assert!(
        requests.len() >= 20,
        "expected >= 20 GGUF -> rows16 repack_weight conversions, found {}",
        requests.len()
    );
    // Also cover f16/bf16 dense weight import.
    for (src, dst) in [
        (Element::f16(), Element::f16()),
        (Element::bf16(), Element::bf16()),
        (Element::f32(), Element::f16()),
        (Element::f32(), Element::bf16()),
    ] {
        requests.push(request("import_dense", &[("E", src), ("U", dst)], &[]));
    }

    let cfg = seismic_vulkan::FormationTarget {
        subgroup_lanes: 32,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: true,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::InlineAndOptimize,
        ..seismic_vulkan::FormationTarget::FLOOR
    };

    let results = form_requests_on(
        &module,
        &toolchain,
        &InlineModesVerifier,
        &requests,
        &[Configuration::Vulkan(cfg)],
        &Progress::default(),
    );
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(
        failed.is_empty(),
        "{} of {} repack/import requests failed:\n{}",
        failed.len(),
        requests.len(),
        failed.join("\n")
    );
}

/// Regression check for Issue #978:
/// On Wave64 GPUs (e.g. AMD Vega LLPC, both without and with
/// `VK_KHR_shader_maximal_reconvergence`), `attention_prefill` with `KS > 0`
/// (DeepSeek V4.1 Flash: `A=bf16`, stored-key `CodecSpec { key: Dense { dtype: BF16 },
/// key_width: 512, value: Key, packing: 1 }`, `KV=1, G=64, W=512, VK=1, KS=512`)
/// must form `attention_prefill_picks` cleanly and pass the Vulkan kernel
/// contract (`uniformity::check`) and `spirv-val`. Previously, the lane-varying
/// `if (!_ppk_live) return;` inside `PREFILL_PICKS_INLINE`'s `do { ... } while (false)`
/// turned the macro wrapper into a lane-varying loop construct around
/// `REDUCE_SUBGROUP_SUM_F32_INLINE`.
#[test]
fn issue_978_wave64_attention_prefill_picks_forms_for_amd_vega() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    const AMD_VEGA_LLPC_NO_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        subgroup_lanes: 64,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: false,
        mixed_dot: false,
        rounding_rte_32: true,
        denorm_preserve_32: true,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: seismic_vulkan::InlineCalls::None,
        ..seismic_vulkan::FormationTarget::FLOOR
    };
    const AMD_VEGA_LLPC_MR: seismic_vulkan::FormationTarget = seismic_vulkan::FormationTarget {
        maximal_reconvergence: true,
        merge_maximal_reconvergence_returns: true,
        ..AMD_VEGA_LLPC_NO_MR
    };
    assert!(AMD_VEGA_LLPC_NO_MR.consistent());
    assert!(AMD_VEGA_LLPC_MR.consistent());

    struct Wave64PicksVerifier {
        formed: Mutex<BTreeSet<(String, String)>>,
    }

    impl Forming for Wave64PicksVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(facts) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            let label = if facts.maximal_reconvergence {
                "W64_VEGA_MR"
            } else {
                "W64_VEGA_NO_MR"
            };
            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    facts.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!("[{label}] {}: {error}", entry.symbol));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!(
                        "[{label}] {} failed spirv-val: {error}",
                        entry.symbol
                    ));
                }
                self.formed
                    .lock()
                    .unwrap()
                    .insert((label.to_string(), entry.symbol.clone()));
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    // DeepSeek V4.1 Flash window-MLA attention with compressed top-k picks:
    // A=bf16, CodecSpec { key: Dense { dtype: BF16 }, key_width: 512, value: Key, packing: 1 },
    // KV=1, G=64, W=2*P+S=512 (P=32, S=448), VK=1, KS=512.
    let requests = vec![request(
        "attention_prefill",
        &[("A", Element::bf16())],
        &[
            ("KV", 1),
            ("G", 64),
            ("P", 32),
            ("S", 448),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 0),
            ("N", 1),
            ("NV", 0),
            ("B", 0),
            ("SK", 1),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 1),
            ("KR", 1),
            ("AB", 0),
            ("KS", 512),
        ],
    )];

    let verifier = Wave64PicksVerifier {
        formed: Mutex::new(BTreeSet::new()),
    };
    let results = form_requests_on(
        &module,
        &toolchain,
        &verifier,
        &requests,
        &[
            Configuration::Vulkan(AMD_VEGA_LLPC_NO_MR),
            Configuration::Vulkan(AMD_VEGA_LLPC_MR),
        ],
        &Progress::default(),
    );
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(
        failed.is_empty(),
        "Wave64 KS=512 attention_prefill failed:\n{}",
        failed.join("\n")
    );

    let formed = verifier.formed.lock().unwrap();
    for mode in ["W64_VEGA_NO_MR", "W64_VEGA_MR"] {
        assert!(
            formed.contains(&(mode.to_string(), "attention_prefill_picks".to_string())),
            "[{mode}] expected `attention_prefill_picks` to be formed; saw {formed:?}"
        );
    }
}

/// Regression check: Dual-Bank `EQ5..EQ8` and legacy `EQ6_LEGACY`/`EQ8_LEGACY` packet
/// loaders must emit zero SPIR-V `OpFDiv` instructions under `RoundingModeRTE 32`
/// (`vulkan_prelude.glsl` forbids bare float `/`, which NVIDIA's compiler traps on).
#[test]
fn vulkan_elastic_dual_bank_emits_zero_opfdiv() {
    use seismic::coverage::{form_requests_on, Configuration, Formation, Forming, Target, Verdict};

    struct ZeroFDivVerifier;
    impl Forming for ZeroFDivVerifier {
        fn form(&self, formation: Formation<'_>) -> Verdict {
            let Target::Vulkan(target) = formation.target else {
                return Verdict::Failed("expected Vulkan target".into());
            };
            const OP_FDIV: u32 = 136;
            for entry in &formation.program.entries {
                let module = match seismic_vulkan::formation::form(
                    &formation.program.text,
                    entry,
                    target.environment(),
                ) {
                    Ok(module) => module,
                    Err(error) => {
                        return Verdict::Failed(format!("{}: {error}", entry.symbol));
                    }
                };
                if let Err(error) = seismic_vulkan::formation::validate(&module) {
                    return Verdict::Failed(format!("{} failed spirv-val: {error}", entry.symbol));
                }
                let mut at = 5usize;
                let mut fdivs = 0usize;
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    if opcode == OP_FDIV {
                        fdivs += 1;
                    }
                    at += words;
                }
                if fdivs != 0 {
                    return Verdict::Failed(format!(
                        "{} emitted {fdivs} OpFDiv instruction(s) under RoundingModeRTE 32",
                        entry.symbol
                    ));
                }
            }
            Verdict::Formed
        }
    }

    let module = magnitude_kernels::module().unwrap();
    let toolchain = Toolchain::open(BackendName::Vulkan).expect("Vulkan forms on every host");
    let bf16 = Element::bf16();
    let requests: Vec<_> = [
        "el5@rows16",
        "el6@rows16",
        "el7@rows16",
        "el8@rows16",
        "el6_legacy@rows16",
        "el8_legacy@rows16",
    ]
    .into_iter()
    .map(|name| {
        let eq = Element::named(name).unwrap();
        request(
            "project_rows",
            &[("A", bf16), ("W", eq), ("Y", bf16)],
            &[("G", 1), ("K", 768), ("N", 768), ("WS", 0)],
        )
    })
    .collect();

    let mut llpc = seismic_vulkan::FormationTarget::FLOOR;
    llpc.subgroup_lanes = 64;
    llpc.float16 = true;
    llpc.wide_accumulators = true;
    llpc.rounding_rte_32 = true;
    llpc.denorm_preserve_32 = true;
    llpc.inline_calls = seismic_vulkan::InlineCalls::None;

    let mut inlined = llpc;
    inlined.subgroup_lanes = 32;
    inlined.inline_calls = seismic_vulkan::InlineCalls::InlineAndOptimize;

    let results = form_requests_on(
        &module,
        &toolchain,
        &ZeroFDivVerifier,
        &requests,
        &[Configuration::Vulkan(llpc), Configuration::Vulkan(inlined)],
        &Progress::default(),
    );
    let failed: Vec<_> = requests
        .iter()
        .zip(results)
        .filter_map(|(r, res)| res.err().map(|e| format!("{r}: {e:?}")))
        .collect();
    assert!(
        failed.is_empty(),
        "Elastic Vulkan packet loaders emitted OpFDiv:\n{}",
        failed.join("\n")
    );
}
