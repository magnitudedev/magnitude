fn main() {
    seismic_build::bindings::BindingBuild::new("kernels")
        .source("../elementwise.seismic")
        .native_library(seismic_native_library::NATIVE_LIBRARY)
        .run()
        .expect("generate native example bindings");
}
