fn main() {
    seismic_build::bindings::BindingBuild::new("fixtures")
        .source("fixtures/route.seismic")
        .source("fixtures/ptx.seismic")
        .run()
        .expect("check device fixtures and generate their typed bindings");
}
