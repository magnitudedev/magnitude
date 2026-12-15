//! Compile the entire checked entry catalog. Validate SPIR-V directly on every
//! host. When a matching device is present, form with its production toolchain.
#[path = "common/formation.rs"]
mod formation;
use seismic::{kernel::RowRegime, BackendName, PrecisionContract};

fn every_entry_forms(backend: BackendName) {
    let target = formation::floor(backend);
    let devices = seismic_native_tests::devices(&[backend]);
    let mut exercised = Vec::new();
    for (source, module) in formation::corpus() {
        for (name, entry) in module.entries() {
            let bindings = formation::base(entry);
            let prepared = formation::compile(
                &target,
                source,
                name,
                &bindings,
                PrecisionContract::default(),
                RowRegime::General,
            );
            assert_eq!(prepared.target(), backend);
            for device in &devices {
                device
                    .form_entry(source, name, &bindings, PrecisionContract::default(), RowRegime::General)
                    .unwrap_or_else(|e| panic!("{name} on {backend:?}: {e}"));
            }
            exercised.push(name.clone());
        }
    }
    exercised.sort();
    assert!(!exercised.is_empty());
    assert_eq!(exercised, magnitude_kernels::entries::ENTRY_NAMES);
}

#[test]
fn every_vulkan_entry_forms() {
    every_entry_forms(BackendName::Vulkan)
}
#[test]
fn every_metal_entry_forms() {
    every_entry_forms(BackendName::Metal)
}
#[test]
fn every_cuda_entry_forms() {
    every_entry_forms(BackendName::Cuda)
}
#[test]
fn every_cpu_entry_forms() {
    every_entry_forms(BackendName::Cpu)
}
