//! Build identity of the Seismic compiler closure
//! (`compile_cache::SEISMIC_COMPILER_BUILD_ID`): derived at compile time from
//! the sources and locked versions of `seismic-runtime` and its full compiler
//! dependency closure (`seismic-loop-ir`, `seismic-operand`, `seismic-schedule`,
//! `seismic-codegen`, `seismic-lang`, etc.). Keying every
//! `CompileCacheKey` on this identity ensures stale persistent `.seismic`
//! cache entries from an older compiler binary are never silently reused after
//! codegen or schedule edits.

fn main() {
    println!(
        "cargo:rustc-env=SEISMIC_COMPILER_BUILD={}",
        magnitude_source_identity::of_closure(env!("CARGO_PKG_NAME"))
    );
}
