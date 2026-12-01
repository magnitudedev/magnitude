fn main() {
    seismic_build::Build::new("fixtures")
        .source("fixtures")
        .native_library(seismic_native_library::NATIVE_LIBRARY)
        .std(false)
        .run()
        .unwrap_or_else(|error| panic!("checking native route fixtures failed: {error}"));
}
