use magnitude_ggml::tables::*;
use std::{
    env,
    fmt::{Display, Write},
    fs,
    path::PathBuf,
};

fn table<T: Display>(out: &mut String, ty: &str, name: &str, values: &[T]) {
    write!(out, "__device__ const {ty} {name}[]={{").unwrap();
    for value in values {
        write!(out, "{value},").unwrap();
    }
    out.push_str("};\n");
}

fn main() {
    let mut out = String::new();
    table(&mut out, "unsigned long long", "grid2xxs", &IQ2XXS_GRID);
    table(&mut out, "unsigned long long", "grid2xs", &IQ2XS_GRID);
    table(&mut out, "unsigned long long", "grid2s", &IQ2S_GRID);
    table(&mut out, "unsigned", "grid3xxs", &IQ3XXS_GRID);
    table(&mut out, "unsigned", "grid3s", &IQ3S_GRID);
    table(&mut out, "signed char", "iq4_codes", &KVALUES_IQ4NL);
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("quant_tables.hip"),
        out,
    )
    .unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}
