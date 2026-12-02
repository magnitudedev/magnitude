fn main() {
    seismic_build::Build::new("kernels")
        .source("../elementwise.seismic")
        .native_library(seismic_native_library::NATIVE_LIBRARY)
        .std(false)
        .run()
        .expect("generate native example bindings");
}
