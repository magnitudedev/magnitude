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
