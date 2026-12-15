use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct CompileFailFixture {
    package_name: &'static str,
    file: &'static str,
    expected_errors: &'static [&'static str],
}

#[test]
fn workflow_draft_cannot_bypass_admission() {
    let runtime = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    );
    let root = fresh_temp_root("workflow");
    run_fixture(
        &root,
        &runtime,
        &CompileFailFixture {
            package_name: "seismic-runtime-workflow-draft-submit",
            file: "workflow_draft_submit.rs",
            expected_errors: &["no method named `execute` found for struct `ComposedStepGraph`"],
        },
        false,
    );
    fs::remove_dir_all(&root).expect("remove compile-fail directory");
}

#[test]
fn h2_calibrated_physics_and_rate_contracts_compile_fail() {
    let runtime = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    );
    let root = fresh_temp_root("h2");
    let fixtures = [
        CompileFailFixture {
            package_name: "h2-device-physics-uncalibrated-construct",
            file: "device_physics_uncalibrated_construct.rs",
            expected_errors: &["cannot construct `DevicePhysics` with struct literal syntax due to private fields"],
        },
        CompileFailFixture {
            package_name: "h2-measured-fabricate-literal",
            file: "measured_fabricate_literal.rs",
            expected_errors: &["private field"],
        },
        CompileFailFixture {
            package_name: "h2-workgroup-services-missing-barrier",
            file: "workgroup_services_missing_barrier.rs",
            expected_errors: &[
                "missing field `barrier_ns` in initializer of `WorkgroupServices`",
                "missing field `subgroup_barrier_ns` in initializer of `GpuPhysics`",
            ],
        },
        CompileFailFixture {
            package_name: "h2-memory-physics-missing-l2-rate",
            file: "memory_physics_missing_l2_rate.rs",
            expected_errors: &["missing field `l2_read` in initializer of `MemoryPhysics`"],
        },
        CompileFailFixture {
            package_name: "h2-pricing-rates-missing-launch-field",
            file: "pricing_rates_missing_launch_field.rs",
            expected_errors: &["missing field `launch` in initializer of `Rates`"],
        },
        CompileFailFixture {
            package_name: "h2-resource-graph-rejects-uncalibrated-spec",
            file: "resource_graph_rejects_uncalibrated_spec.rs",
            expected_errors: &["expected `&DevicePhysics`, found `&DeviceSpec`"],
        },
    ];

    for fixture in &fixtures {
        run_fixture(&root, &runtime, fixture, true);
    }

    fs::remove_dir_all(&root).expect("remove compile-fail directory");
}

fn fresh_temp_root(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "seismic-runtime-compile-fail-{label}-{}",
        std::process::id()
    ));
    if root.exists() {
        fs::remove_dir_all(&root).expect("remove stale compile-fail directory");
    }
    fs::create_dir_all(&root).expect("create compile-fail directory");
    root
}

fn run_fixture(
    root: &Path,
    runtime: &Path,
    fixture: &CompileFailFixture,
    include_physics_crates: bool,
) {
    let source = runtime.join("tests").join("ui").join(fixture.file);
    let directory = root.join(fixture.package_name);
    fs::create_dir_all(directory.join("src")).expect("create fixture source directory");
    fs::copy(&source, directory.join("src/main.rs")).expect("copy compile-fail fixture");

    let mut deps = format!("seismic-runtime = {{ path = {:?} }}\n", runtime);
    if include_physics_crates {
        let operand = runtime.join("../compile/operand");
        let measure = runtime.join("../measure");
        let schedule = runtime.join("../compile/schedule");
        deps.push_str(&format!(
            "seismic-operand = {{ path = {:?} }}\nseismic-measure = {{ path = {:?} }}\nseismic-schedule = {{ path = {:?} }}\n",
            operand, measure, schedule
        ));
    }

    let manifest = format!(
        "[package]\nname = {:?}\nversion = \"0.0.0\"\nedition = \"2021\"\n\n[workspace]\n\n[dependencies]\n{deps}",
        fixture.package_name
    );
    fs::write(directory.join("Cargo.toml"), manifest).expect("write fixture manifest");
    fs::copy(workspace_lockfile(runtime), directory.join("Cargo.lock"))
        .expect("copy workspace Cargo.lock");

    let output = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args(["check", "--quiet", "--offline"])
        .current_dir(&directory)
        .env("CARGO_TARGET_DIR", root.join("target"))
        .output()
        .expect("run fixture cargo check");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "fixture `{}` unexpectedly compiled cleanly",
        fixture.file
    );
    for expected in fixture.expected_errors {
        assert!(
            stderr.contains(expected),
            "fixture `{}` failed for the wrong reason\nexpected substring: {expected}\nactual stderr:\n{stderr}",
            fixture.file
        );
    }
}

/// Locates the enclosing workspace `Cargo.lock` so offline fixture checks reuse
/// the workspace's exact dependency resolution (including yanked crates).
fn workspace_lockfile(manifest_dir: &Path) -> PathBuf {
    manifest_dir
        .ancestors()
        .map(|directory| directory.join("Cargo.lock"))
        .find(|path| path.is_file())
        .unwrap_or_else(|| {
            panic!(
                "workspace Cargo.lock not found in ancestors of {}",
                manifest_dir.display()
            )
        })
}
