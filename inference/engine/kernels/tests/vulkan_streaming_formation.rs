// Offline SPIR-V formation of streaming's distinct native source paths.
// No device or model is opened: this checks ABI and shader compilation.
use seismic::coverage::{form_requests, InProcess, Progress, Toolchain};
use seismic::{BackendName, Element, KernelRequest};

fn request(
    entry: &'static str,
    elements: &[(&str, Element)],
    statics: &[(&str, u64)],
) -> KernelRequest {
    KernelRequest {
        backend: BackendName::Vulkan,
        entry,
        elements: elements.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        statics: statics.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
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
    let select = [("H", 2048), ("E", 64), ("K", 4), ("ES", 0)];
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

/// Regression check for Issue #355:
/// 1. Every Vulkan shader opts into `#pragma use_vulkan_memory_model`.
/// 2. `streaming_atomic_load` uses device-scope buffer-storage acquire
///    semantics (never `gl_StorageSemanticsNone, gl_SemanticsRelaxed`).
/// 3. `routed_output`, `routed_round`, and `routed_land` form cleanly under
///    both `AMD_PROPRIETARY` (`merge_maximal_reconvergence_returns: true`) and
///    `MESA_RADV` (`inline_calls: true`).
/// 4. On Vulkan (`SEISMIC_PARKS_IN_KERNELS == 0`), `routed_round` and
///    `routed_land` contain no spin-wait on `LAND_LEAD` / `LAND_HEARD`
///    (`streaming_land_await` / `streaming_land_poll`).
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
    let routed_output = include_str!("../kernels/vulkan/routed_output.comp");
    assert!(
        routed_output.contains("gl_SemanticsRelease | gl_SemanticsMakeAvailable")
            && routed_output.contains("gl_SemanticsAcquire | gl_SemanticsMakeVisible"),
        "vulkan/routed_output.comp must emit explicit MakeAvailable/MakeVisible barriers"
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
            if is_landing {
                if !formation.program.text.contains("#define SEISMIC_PARKS_IN_KERNELS 0") {
                    return Verdict::Failed("expected `#define SEISMIC_PARKS_IN_KERNELS 0` on Vulkan".into());
                }
                for entry in &formation.program.entries {
                    // Verify preprocessed GLSL for Vulkan landing kernels drops
                    // the cross-WG spin-wait (`streaming_land_await` /
                    // `streaming_land_poll` / `LAND_LEAD` / `LAND_HEARD`).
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
                    ] {
                        if preprocessed.contains(forbidden) {
                            return Verdict::Failed(format!(
                                "Vulkan `{}` unexpectedly contains `{forbidden}` spin-wait path",
                                entry.symbol
                            ));
                        }
                    }
                    if !preprocessed.contains("streaming_land_final_count")
                        || !preprocessed.contains("streaming_land_entry_direct")
                    {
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
            amd_proprietary.inline_calls = false;

            let mut mesa_radv = base;
            mesa_radv.maximal_reconvergence = true;
            mesa_radv.merge_maximal_reconvergence_returns = false;
            mesa_radv.inline_calls = true;

            for (label, target) in [
                ("default", base),
                ("AMD_PROPRIETARY", amd_proprietary),
                ("MESA_RADV", mesa_radv),
            ] {
                const OP_MEMORY_MODEL: u32 = 14;
                const MEMORY_MODEL_VULKAN: u32 = 3;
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
                    let mut at = 5;
                    let mut saw_vmm = false;
                    while at < module.len() {
                        let words = (module[at] >> 16) as usize;
                        let opcode = module[at] & 0xffff;
                        if opcode == OP_MEMORY_MODEL && words >= 3 && module[at + 2] == MEMORY_MODEL_VULKAN {
                            saw_vmm = true;
                            break;
                        }
                        at += words;
                    }
                    if !saw_vmm {
                        return Verdict::Failed(format!(
                            "[{label}] {} missing OpMemoryModel ... Vulkan",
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
            "routed_land",
            &[("SG", g), ("SU", g), ("SD", g), ("UG", w), ("UU", w), ("UD", w), ("A", b)],
            &[("K", 8)],
        ),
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
            amd_proprietary.inline_calls = false;

            const OP_MEMORY_MODEL: u32 = 14;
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
                while at < module.len() {
                    let words = (module[at] >> 16) as usize;
                    let opcode = module[at] & 0xffff;
                    if opcode == OP_MEMORY_MODEL && words >= 3 && module[at + 2] == MEMORY_MODEL_VULKAN {
                        saw_vmm = true;
                        break;
                    }
                    at += words;
                }
                if !saw_vmm {
                    return Verdict::Failed(format!(
                        "[AMD_PROPRIETARY] {} missing OpMemoryModel ... Vulkan",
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
