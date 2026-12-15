//! Fingerprint the package and its dependencies, including the Seismic
//! computations, binding generator, compiler and runtime.

fn main() {
    println!(
        "cargo:rustc-env=MAGNITUDE_EXECUTOR_BUILD={}",
        magnitude_source_identity::of_closure(env!("CARGO_PKG_NAME"))
    );
}
