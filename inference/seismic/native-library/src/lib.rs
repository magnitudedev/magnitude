//! Seismic's embedded GPU native shader library (`<seismic/*.h>`,
//! `<seismic/*.cuh>`, `<seismic/*.glsl>`) and pre-rendered lookup tables
//! (`VULKAN_TABLES`, `VULKAN_TABLES_LAYOUT`).
//!
//! Kept in its own crate apart from `seismic-lang` so editing GPU shader
//! headers never forces recompiling `seismic-lang`, `seismic-native-cpu`,
//! `seismic-build`, or `magnitude-kernels-cpu`.

use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::source::{CapturedAsset, LoadError, Loaded, NativeAssets};
use std::path::{Path, PathBuf};

/// Seismic's native library: `(name, text)`, included as `<seismic/<name>>`. A
/// name's extension selects its backend (`.h` Metal, `.cuh` CUDA, `.glsl`
/// Vulkan).
pub const NATIVE_LIBRARY: &[(&str, &str)] = &[
    ("element.h", include_str!("../metal/element.h")),
    ("coherent.h", include_str!("../metal/coherent.h")),
    ("packets.h", include_str!("../metal/packets.h")),
    ("gather.h", include_str!("../metal/gather.h")),
    ("slab.h", include_str!("../metal/slab.h")),
    ("forms.h", include_str!("../metal/forms.h")),
    ("activation.h", include_str!("../metal/activation.h")),
    ("repack.h", include_str!("../metal/repack.h")),
    ("producers.h", include_str!(concat!(env!("OUT_DIR"), "/producers.h"))),
    ("tables.h", include_str!(concat!(env!("OUT_DIR"), "/tables.h"))),
    ("element.cuh", include_str!("../cuda/element.cuh")),
    ("packets.cuh", include_str!("../cuda/packets.cuh")),
    ("slab.cuh", include_str!("../cuda/slab.cuh")),
    ("producers.cuh", include_str!(concat!(env!("OUT_DIR"), "/producers.cuh"))),
    ("tables.cuh", include_str!(concat!(env!("OUT_DIR"), "/tables.cuh"))),
    ("rows16.cuh", include_str!("../cuda/rows16.cuh")),
    ("gather.cuh", include_str!("../cuda/gather.cuh")),
    ("activation.cuh", include_str!("../cuda/activation.cuh")),
    ("repack.cuh", include_str!("../cuda/repack.cuh")),
    ("element.glsl", include_str!("../vulkan/element.glsl")),
    ("packets.glsl", include_str!("../vulkan/packets.glsl")),
    ("slab.glsl", include_str!("../vulkan/slab.glsl")),
    ("activation.glsl", include_str!("../vulkan/activation.glsl")),
    ("repack.glsl", include_str!("../vulkan/repack.glsl")),
    ("producers.glsl", include_str!(concat!(env!("OUT_DIR"), "/producers.glsl"))),
];

/// The layout of the Vulkan tables buffer (`seismic_tables_t`), the
/// bindings of its tables and each grid's and codebook's words: every Vulkan
/// program's prefix holds it, after the push constant `seismic_tables` its
/// arrays are read at.
pub const VULKAN_TABLES_LAYOUT: &str = include_str!(concat!(env!("OUT_DIR"), "/tables.glsl"));

/// The bytes of the Vulkan tables buffer, whose layout
/// [`VULKAN_TABLES_LAYOUT`] declares: a Vulkan device holds them read-only
/// at the push constant `seismic_tables`.
pub const VULKAN_TABLES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tables.bin"));

/// Load and check `.seismic` sources from `paths`, expanding all native
/// assets against [`NATIVE_LIBRARY`].
pub fn load(paths: &[PathBuf], prelude: SourceSet) -> Result<Loaded, LoadError> {
    seismic_lang::source::load(paths, prelude, NativeAssets::All(NATIVE_LIBRARY))
}

/// Check `sources`, expanding all native assets against [`NATIVE_LIBRARY`].
pub fn check_with_assets(
    sources: SourceSet,
    base: Option<&Path>,
    roots: &[PathBuf],
) -> Result<(CheckedModule, Vec<CapturedAsset>), LoadError> {
    seismic_lang::source::check_with_assets(sources, base, roots, NativeAssets::All(NATIVE_LIBRARY))
}

/// Check `sources` with native assets read from `directory`, expanding
/// against [`NATIVE_LIBRARY`].
pub fn check_beside(sources: SourceSet, directory: &Path) -> Result<CheckedModule, LoadError> {
    seismic_lang::source::check_beside(sources, directory, NativeAssets::All(NATIVE_LIBRARY))
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::source::{expand_includes_with_library, NativeAssetFile};

    fn fixture(name: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "seismic-native-library-{name}-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir_all(root.join("metal/common")).expect("fixture directory");
        root.canonicalize().expect("canonical fixture")
    }

    #[test]
    fn inlines_seismic_library_files_once_without_filesystem_dependencies() {
        let root = fixture("library");
        std::fs::write(
            root.join("metal/common/lib.h"),
            "#include <seismic/element.h>\nLIB\n",
        )
        .unwrap();
        let path = root.join("metal/kernel.metal");
        let text = "#include <seismic/packets.h>\n#include \"common/lib.h\"\n#include <seismic/element.h>\nBODY\n";
        std::fs::write(&path, text).unwrap();
        let asset = NativeAssetFile {
            path,
            text: text.to_owned(),
        };
        let (source, includes, library) =
            expand_includes_with_library(&asset, "h", &[root.clone()], NATIVE_LIBRARY).unwrap();
        assert_eq!(library, ["packets.h", "element.h", "slab.h", "producers.h", "tables.h"]);
        assert_eq!(includes.len(), 1, "library files are not filesystem includes");
        assert!(source.starts_with("#line 1 \"seismic/packets.h\"\n"));
        assert!(source.contains("#line 1 \"seismic/element.h\"\n"));
        assert!(!source.lines().any(|line| line.trim_start().starts_with("#include")));
        assert_eq!(source.matches("struct Rows16 {").count(), 1);
        assert_eq!(source.matches("#define ELEMENT_OF(prefix)").count(), 1);
        assert!(source.ends_with("\nBODY\n"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn every_library_file_expands_for_its_backend() {
        for (name, _) in NATIVE_LIBRARY {
            let extension = Path::new(name).extension().unwrap().to_str().unwrap();
            let asset = NativeAssetFile {
                path: std::env::temp_dir().join("kernel"),
                text: format!("#include <seismic/{name}>\n"),
            };
            let (_, _, library) = expand_includes_with_library(&asset, extension, &[], NATIVE_LIBRARY)
                .unwrap_or_else(|error| panic!("{name}: {error:?}"));
            assert_eq!(library.first(), Some(name), "{name}");
        }
    }
}
