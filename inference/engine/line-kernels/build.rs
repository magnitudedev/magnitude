fn main() {
    seismic_build::Build::new("line")
        .source("line")
        .native_library(seismic_native_library::NATIVE_LIBRARY)
        .run()
        .unwrap_or_else(|error| {
            panic!("checking machine line Seismic sources and generating bindings failed: {error}")
        });
}
