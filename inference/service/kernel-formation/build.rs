//! Include validation code, the linked SPIR-V tools and compiler sources in ledger keys.
fn main() {
    println!(
        "cargo:rustc-env=KERNEL_FORMATION_SOURCES={}",
        magnitude_source_identity::of_closure("magnitude-kernel-formation")
    );
}
