//! Regression tests for Issue #355: wide vocabulary readout projections
//! (`readout_project_rows`, `readout_head_rows`) must not reserve gigabytes of
//! dead split-K `partials` scratch in `NativeImplementation::scratch_bound`
//! across Vulkan, Metal, and CUDA, while narrow under-tiled single projections
//! (`attention_output`, `project_rows`) retain `SPLIT > 1`.

use seismic::device::DeviceValues;
use seismic::Element;
use seismic_lang::bundle::decode_checked_bundle;
use seismic_lang::entry::ElementBindings;
use seismic_lang::ids::RepresentationId;
use seismic_lang::registry::{BackendName, Layout};

struct UnitsDevice {
    backend: BackendName,
    units: Option<u64>,
}

impl DeviceValues for UnitsDevice {
    fn value(&self, name: &str) -> u64 {
        if name == "units" {
            if let Some(units) = self.units {
                return units;
            }
        }
        seismic::device::BackendFloor(self.backend).value(name)
    }

    fn measured(&self, name: &str) -> Option<u64> {
        seismic::device::BackendFloor(self.backend).measured(name)
    }
}

fn scratch_bound_for(
    entry_name: &str,
    backend: BackendName,
    device: &UnitsDevice,
    elements: &[(&str, RepresentationId)],
    dims: &[(&str, u64)],
) -> u64 {
    let module = decode_checked_bundle(magnitude_kernels::bundle_bytes())
        .expect("embedded kernel bundle decodes");
    let entry = module
        .entries()
        .iter()
        .find(|e| e.name == entry_name)
        .unwrap_or_else(|| panic!("entry `{entry_name}` exists in bundle"));
    let bindings = elements
        .iter()
        .fold(ElementBindings::new(), |b, &(name, elem)| b.bind(name, elem));
    let native = module
        .native_implementation_at(entry.id, backend, &bindings)
        .unwrap_or_else(|| panic!("`{entry_name}` has native implementation on {backend:?}"));
    let dim_fn = |name: &str| dims.iter().find(|&&(k, _)| k == name).map(|&(_, v)| v);
    let regions = native
        .at_device(device)
        .scratch_bound(&dim_fn)
        .unwrap_or_else(|err| panic!("`{entry_name}` scratch_bound on {backend:?}: {err}"));
    regions.iter().copied().sum()
}

#[test]
fn wide_vocab_readout_prunes_dead_split_k_scratch_across_gpu_backends() {
    let bf16 = Element::bf16().id();
    let q2g64 = Element::stored("q2g64", Layout::Rows16)
        .expect("q2g64@rows16 element exists")
        .id();

    // Issue #355 exact dimensions: Qwen3.5-4B + DFlash (O = 32 * 15 = 480,
    // V = S = 248_320, D = 2560, I = 0). Previously `SPLIT = 4` reserved
    // 4 * 480 * 248_320 * 4 = 1_907_097_600 B (~1.78 GiB) of dead partials on
    // Vulkan/Metal and 2 * 480 * 248_320 * 4 = 953_548_800 B (~909 MiB) on CUDA.
    let project_dims: &[(&str, u64)] = &[
        ("O", 480),
        ("V", 248_320),
        ("D", 2560),
        ("S", 248_320),
        ("I", 0),
        ("WS", 0),
    ];
    let head_dims: &[(&str, u64)] = &[
        ("M", 480),
        ("O", 480),
        ("V", 248_320),
        ("D", 2560),
        ("PT", 1),
        ("NM", 2560),
        ("WS", 0),
    ];

    // Any `SPLIT >= 2` adds at least `2 * 480 * 248_320 * 4 = 953_548_800` B
    // (~909 MiB on CUDA, ~1.78 GiB on Vulkan/Metal). With `SPLIT == 1`,
    // `readout_project_rows` needs 0 B scratch on Vulkan/CUDA and <= 128 MiB on
    // Metal (for `PACK`/`INT8` weight/token tables), while `readout_head_rows`
    // needs only normalized feature scratch (~2.5 MiB on Vulkan/CUDA, <= 128 MiB on Metal).
    const MAX_VULKAN_CUDA_HEAD_SCRATCH: u64 = 16 << 20;
    const MAX_METAL_NON_PARTIALS_SCRATCH: u64 = 128 << 20;

    let targets = [
        UnitsDevice { backend: BackendName::Vulkan, units: Some(80) }, // RX 6950 XT
        UnitsDevice { backend: BackendName::Vulkan, units: None },     // BackendFloor
        UnitsDevice { backend: BackendName::Metal, units: Some(20) },  // M4 Pro
        UnitsDevice { backend: BackendName::Metal, units: Some(80) },  // M5 Ultra
        UnitsDevice { backend: BackendName::Cuda, units: Some(82) },   // RTX 3090
        UnitsDevice { backend: BackendName::Cuda, units: Some(170) },  // RTX 5090
    ];

    for device in &targets {
        let (max_project, max_head) = match device.backend {
            seismic::BackendName::Hip => unreachable!("HIP has its own decoder kernel tests"),
            BackendName::Metal => (MAX_METAL_NON_PARTIALS_SCRATCH, MAX_METAL_NON_PARTIALS_SCRATCH),
            BackendName::Vulkan | BackendName::Cuda => {
                (MAX_VULKAN_CUDA_HEAD_SCRATCH, MAX_VULKAN_CUDA_HEAD_SCRATCH)
            }
            BackendName::Cpu => unreachable!(),
        };
        for ow in [bf16, q2g64] {
            let project_scratch = scratch_bound_for(
                "readout_project_rows",
                device.backend,
                device,
                &[("A", bf16), ("OW", ow)],
                project_dims,
            );
            assert!(
                project_scratch <= max_project,
                "readout_project_rows on {:?} (units={:?}, OW={ow:?}) reserved {project_scratch} B scratch (max {max_project} B; dead SPLIT > 1 partials leaked)",
                device.backend,
                device.units,
            );

            let head_scratch = scratch_bound_for(
                "readout_head_rows",
                device.backend,
                device,
                &[("A", bf16), ("NW", bf16), ("OW", ow)],
                head_dims,
            );
            assert!(
                head_scratch <= max_head,
                "readout_head_rows on {:?} (units={:?}, OW={ow:?}) reserved {head_scratch} B scratch (max {max_head} B; dead SPLIT > 1 partials leaked)",
                device.backend,
                device.units,
            );
        }
    }
}

#[test]
fn narrow_under_occupied_single_projections_retain_split_k() {
    let bf16 = Element::bf16().id();

    // Narrow-N under-occupied attention_output (D = 5120 -> 40 N-tiles < 2 * units):
    // must retain SPLIT > 1 across Vulkan, Metal, and CUDA.
    let attn_out_dims: &[(&str, u64)] = &[
        ("M", 512),
        ("D", 5120),
        ("SN", 4),
        ("IN", 20),
        ("Q", 8),
        ("W", 1024),
        ("OS", 0),
        ("OB", 0),
    ];
    for (backend, units) in [
        (BackendName::Vulkan, 80),
        (BackendName::Metal, 40),
        (BackendName::Cuda, 170),
    ] {
        let device = UnitsDevice { backend, units: Some(units) };
        let scratch = scratch_bound_for(
            "attention_output",
            backend,
            &device,
            &[("A", bf16), ("OW", bf16)],
            attn_out_dims,
        );
        // With SPLIT >= 2, partials alone is >= 2 * 512 * 5120 * 4 = 20 MiB.
        assert!(
            scratch >= 2 * 512 * 5120 * 4,
            "narrow attention_output on {backend:?} (units={units}) unexpectedly dropped SPLIT > 1 (scratch={scratch} B)"
        );
    }

    // Grouped project_rows (G = 3, N = 40, K = 256) on Metal/Vulkan:
    // G * ceil_div(N, 128) = 3 < 2 * units, so SPLIT > 1 remains admitted.
    let grouped_dims: &[(&str, u64)] = &[
        ("M", 4),
        ("G", 3),
        ("K", 256),
        ("N", 40),
        ("WS", 0),
        ("WB", 0),
    ];
    for (backend, units) in [(BackendName::Vulkan, 80), (BackendName::Metal, 20)] {
        let device = UnitsDevice { backend, units: Some(units) };
        let scratch = scratch_bound_for(
            "project_rows",
            backend,
            &device,
            &[("A", bf16), ("W", bf16), ("Y", bf16)],
            grouped_dims,
        );
        assert!(
            scratch > 0,
            "grouped project_rows on {backend:?} (units={units}) must retain SPLIT > 1"
        );
    }
}
