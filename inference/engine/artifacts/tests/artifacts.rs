use magnitude_artifacts::{
    gguf::{self, ByteOrder, Encoding, Scalar, Value},
    Error, Package, PackageHeaders,
};
use std::{
    io::{Cursor, Read, Seek, SeekFrom},
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

struct Bytes {
    value: Vec<u8>,
    big: bool,
}

impl Bytes {
    fn raw(&mut self, bytes: &[u8]) {
        self.value.extend_from_slice(bytes);
    }

    fn u32(&mut self, value: u32) {
        self.raw(&if self.big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        });
    }

    fn u64(&mut self, value: u64) {
        self.raw(&if self.big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        });
    }

    fn string(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.raw(value.as_bytes());
    }
}

type Entry<'a> = (&'a str, Vec<u64>, u32, u64);

fn string_value(value: &str) -> Vec<u8> {
    let mut bytes = Bytes {
        value: Vec::new(),
        big: false,
    };
    bytes.string(value);
    bytes.value
}

fn container(big: bool, entries: &[Entry<'_>], metadata: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
    let mut bytes = Bytes {
        value: Vec::new(),
        big,
    };
    bytes.raw(b"GGUF");
    bytes.u32(3);
    bytes.u64(entries.len() as u64);
    bytes.u64(metadata.len() as u64);
    for (name, kind, value) in metadata {
        bytes.string(name);
        bytes.u32(*kind);
        bytes.raw(value);
    }
    let mut stored_size = 0;
    for (name, dimensions, encoding, offset) in entries {
        bytes.string(name);
        bytes.u32(dimensions.len() as u32);
        for dimension in dimensions {
            bytes.u64(*dimension);
        }
        bytes.u32(*encoding);
        bytes.u64(*offset);
        // Leave enough payload space for two blocks of every audited encoding;
        // individual parser assertions still verify the exact computed size.
        stored_size = stored_size.max(*offset as usize + 1024);
    }
    bytes.value.resize(bytes.value.len().div_ceil(32) * 32, 0);
    bytes.value.resize(bytes.value.len() + stored_size, 0);
    bytes.value
}

fn entry() -> Entry<'static> {
    ("weight", vec![256, 2], Encoding::Q4K.ggml_id(), 0)
}

fn temporary_directory(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "magnitude-artifacts-{label}-{}-{nonce}",
        std::process::id()
    ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn directory_is_bounded_portable_and_preserves_metadata() {
    struct Counted {
        source: Cursor<Vec<u8>>,
        read: usize,
    }
    impl Read for Counted {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            let count = self.source.read(out)?;
            self.read += count;
            Ok(count)
        }
    }
    impl Seek for Counted {
        fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
            self.source.seek(position)
        }
    }

    for big in [false, true] {
        let mut source = Counted {
            source: Cursor::new(container(big, &[entry()], &[])),
            read: 0,
        };
        let directory = gguf::read_directory(&mut source).unwrap();
        assert_eq!(
            directory.byte_order,
            if big {
                ByteOrder::Big
            } else {
                ByteOrder::Little
            }
        );
        assert_eq!(directory.tensor("weight").unwrap().shape, [2, 256]);
        // The header's read-ahead (the walk's estimate of its rest) stops short of the end of
        // the tensor storage.
        let tensor = directory.tensor("weight").unwrap();
        assert!((source.read as u64) < directory.data_offset + tensor.nbytes);
        assert_eq!(directory.require_execution_byte_order().is_err(), big);
    }

    let directory = gguf::read_directory(&mut Cursor::new(container(
        false,
        &[entry()],
        &[("general.name", 8, string_value("fixture"))],
    )))
    .unwrap();
    assert_eq!(
        directory.value("general.name"),
        Some(&Value::Scalar(Scalar::String("fixture".into())))
    );
}

#[test]
fn gguf_strips_trailing_ggml_unit_dimensions() {
    // Modern llama.cpp (`write_tensor_meta`) always writes `n_dims = GGML_MAX_DIMS`
    // (4) with trailing ones in GGML innermost-first order, e.g. `(3, 1, 1, 1)` for
    // a 1D vector, `(3072, 262144, 1, 1)` for a 2D matrix, `(4096, 768, 512, 1)`
    // for a 3D stack, and `(4, 1, 16, 1)` for a 4D conv1d.
    let bytes = container(
        false,
        &[
            ("vec", vec![3, 1, 1, 1], Encoding::F32.ggml_id(), 0),
            ("mat", vec![32, 8, 1, 1], Encoding::F32.ggml_id(), 64),
            ("stack", vec![32, 4, 2, 1], Encoding::F32.ggml_id(), 1152),
            ("conv", vec![4, 1, 16, 1], Encoding::F32.ggml_id(), 2240),
        ],
        &[],
    );
    let directory = gguf::read_directory(&mut Cursor::new(bytes)).unwrap();
    assert_eq!(directory.tensor("vec").unwrap().shape, [3]);
    assert_eq!(directory.tensor("mat").unwrap().shape, [8, 32]);
    assert_eq!(directory.tensor("stack").unwrap().shape, [2, 4, 32]);
    assert_eq!(directory.tensor("conv").unwrap().shape, [16, 1, 4]);
}

#[test]
fn header_inspection_accepts_declared_weights_without_payload() {
    let root = temporary_directory("header-only");
    let path = root.join("header.gguf");
    let full = container(false, &[entry()], &[]);
    let directory = gguf::read_directory(&mut Cursor::new(&full)).unwrap();
    std::fs::write(&path, &full[..directory.data_offset as usize]).unwrap();
    let inspected = gguf::inspect_header(&path).unwrap();
    assert_eq!(inspected.tensors, directory.tensors);
    let headers = PackageHeaders::open(&path, None).unwrap();
    assert_eq!(headers.target().tensors, directory.tensors);
    assert_eq!(headers.identity().projector, None);
    assert!(gguf::GgufArtifact::open(&path).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn package_keeps_payloads_generic_and_composes_component_identity() {
    let root = temporary_directory("package");
    let target_path = root.join("model.gguf");
    let projector_path = root.join("mmproj-model.gguf");
    std::fs::write(
        &target_path,
        container(
            false,
            &[entry()],
            &[
                ("tokenizer.ggml.pre", 8, string_value("family-owned-value")),
                ("tokenizer.chat_template", 8, string_value("{{ messages }}")),
                (
                    "tokenizer.chat_template.tools",
                    8,
                    string_value("{{ tools }}"),
                ),
            ],
        ),
    )
    .unwrap();
    std::fs::write(
        &projector_path,
        container(
            false,
            &[entry()],
            &[("general.type", 8, string_value("mmproj"))],
        ),
    )
    .unwrap();

    let package = Package::open(&target_path).unwrap();
    assert!(package.projector().is_some());
    assert_eq!(
        package.tokenizer().value("tokenizer.ggml.pre"),
        Some(&Value::Scalar(Scalar::String("family-owned-value".into())))
    );
    assert_eq!(
        package.tokenizer().value("tokenizer.chat_template"),
        None,
        "template sources have one package-owned payload, not a duplicate tokenizer entry"
    );
    assert_eq!(
        package
            .templates()
            .sources
            .iter()
            .map(|source| source.name.as_str())
            .collect::<Vec<_>>(),
        ["default", "tools"]
    );
    assert_eq!(package.identity().to_string().matches(':').count(), 1);
    assert_ne!(
        package.identity().to_string(),
        Package::open_without_projector(&target_path)
            .unwrap()
            .identity()
            .to_string()
    );
    assert!(matches!(
        Package::open_with_projector(&target_path, &target_path),
        Err(Error::Invalid(message)) if message.contains("distinct package components")
    ));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn opened_package_remains_bound_to_admitted_file() {
    let root = temporary_directory("manifest-race");
    let path = root.join("model.gguf");
    let admitted = container(
        false,
        &[entry()],
        &[("general.name", 8, string_value("admitted"))],
    );
    std::fs::write(&path, admitted).unwrap();

    let package = Package::open_without_projector(&path).unwrap();
    let manifest = package.manifest();
    assert!(manifest.target.path().is_absolute());

    let replacement = root.join("replacement.gguf");
    std::fs::write(
        &replacement,
        container(
            false,
            &[entry()],
            &[("general.name", 8, string_value("replacement"))],
        ),
    )
    .unwrap();
    std::fs::rename(replacement, &path).unwrap();

    assert_ne!(
        Package::open_without_projector(&path).unwrap().identity(),
        package.identity()
    );
    // The already-open package still refers to the admitted source and payload.
    assert_eq!(package.manifest(), manifest);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
#[test]
fn hardlinked_components_are_rejected() {
    let root = temporary_directory("hardlinked-components");
    let target = root.join("model.gguf");
    let projector = root.join("mmproj-model.gguf");
    std::fs::write(&target, container(false, &[entry()], &[])).unwrap();
    std::fs::hard_link(&target, &projector).unwrap();
    assert!(matches!(
        Package::open_with_projector(&target, &projector),
        Err(Error::Invalid(message)) if message.contains("distinct package components")
    ));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn open_source_pins_tensor_bytes_and_projector_discovery_is_unambiguous() {
    let root = temporary_directory("ownership");
    let path = root.join("model.gguf");
    let original = container(false, &[entry()], &[]);
    std::fs::write(&path, &original).unwrap();
    let artifact = gguf::GgufArtifact::open(&path).unwrap();
    let stored = artifact.tensor("weight").unwrap();

    let replacement = root.join("replacement.gguf");
    std::fs::write(&replacement, vec![0xa5; original.len()]).unwrap();
    std::fs::rename(&replacement, &path).unwrap();
    drop(artifact);
    assert_eq!(stored.read().unwrap(), vec![0; 288]);

    std::fs::write(&path, &original).unwrap();
    std::fs::write(root.join("mmproj-one.gguf"), &original).unwrap();
    std::fs::write(root.join("mmproj-two.gguf"), &original).unwrap();
    assert!(matches!(
        Package::open(&path),
        Err(Error::AmbiguousProjectors(projectors)) if projectors.len() == 2
    ));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn bf16_is_a_dense_two_byte_container_encoding() {
    let bytes = container(
        false,
        &[("weight", vec![4, 2], Encoding::BF16.ggml_id(), 0)],
        &[],
    );
    let directory = gguf::read_directory(&mut Cursor::new(bytes)).unwrap();
    let tensor = directory.tensor("weight").unwrap();
    assert_eq!(tensor.encoding, Encoding::BF16);
    assert_eq!(tensor.nbytes, 16);
}

#[test]
fn audited_encoding_ids_and_block_geometry_match_pinned_ggml() {
    // Pinned source of truth: ggml/llama.cpp
    // cd959bae99ff4bed22bef2604f45241c09bbb8c8 (v0.9.0), specifically
    // `ggml/include/ggml.h` and `ggml/src/ggml-common.h`.
    let cases = [
        (Encoding::F32, 0, 1, 4),
        (Encoding::F16, 1, 1, 2),
        (Encoding::Q4_0, 2, 32, 18),
        (Encoding::Q4_1, 3, 32, 20),
        (Encoding::Q5_0, 6, 32, 22),
        (Encoding::Q5_1, 7, 32, 24),
        (Encoding::Q8_0, 8, 32, 34),
        (Encoding::Q8_1, 9, 32, 36),
        (Encoding::Q2K, 10, 256, 84),
        (Encoding::Q3K, 11, 256, 110),
        (Encoding::Q4K, 12, 256, 144),
        (Encoding::Q5K, 13, 256, 176),
        (Encoding::Q6K, 14, 256, 210),
        (Encoding::Q8K, 15, 256, 292),
        (Encoding::Iq2Xxs, 16, 256, 66),
        (Encoding::Iq2Xs, 17, 256, 74),
        (Encoding::Iq3Xxs, 18, 256, 98),
        (Encoding::Iq1S, 19, 256, 50),
        (Encoding::Iq4Nl, 20, 32, 18),
        (Encoding::Iq3S, 21, 256, 110),
        (Encoding::Iq2S, 22, 256, 82),
        (Encoding::Iq4Xs, 23, 256, 136),
        (Encoding::I8, 24, 1, 1),
        (Encoding::I16, 25, 1, 2),
        (Encoding::I32, 26, 1, 4),
        (Encoding::I64, 27, 1, 8),
        (Encoding::F64, 28, 1, 8),
        (Encoding::Iq1M, 29, 256, 56),
        (Encoding::BF16, 30, 1, 2),
        (Encoding::Tq1_0, 34, 256, 54),
        (Encoding::Tq2_0, 35, 256, 66),
        (Encoding::Mxfp4, 39, 32, 17),
        (Encoding::Nvfp4, 40, 64, 36),
        (Encoding::Q1_0, 41, 128, 18),
        (Encoding::Q2_0, 42, 64, 18),
        (Encoding::F8E4M3, 43, 1, 1),
        (Encoding::Elastic1, 10101, 256, 35),
        (Encoding::Elastic2, 10102, 256, 68),
        (Encoding::Elastic3, 10103, 256, 101),
        (Encoding::Elastic4, 10104, 256, 134),
        (Encoding::Elastic5, 10105, 256, 169),
        (Encoding::Elastic6, 10106, 256, 202),
        (Encoding::Elastic7, 10107, 256, 235),
        (Encoding::Elastic8, 10108, 256, 268),
        (Encoding::Elastic6Legacy, 10106, 256, 197),
        (Encoding::Elastic8Legacy, 10108, 256, 263),
    ];
    assert_eq!(
        cases.map(|(encoding, ..)| encoding),
        Encoding::ALL,
        "every GGUF tensor type is audited"
    );

    for (encoding, type_id, block_elements, block_bytes) in cases {
        assert_eq!(encoding.ggml_id(), type_id);
        assert_eq!(encoding.block_elements(), block_elements);
        assert_eq!(encoding.block_bytes(), block_bytes);

        if matches!(encoding, Encoding::Elastic6Legacy | Encoding::Elastic8Legacy) {
            // Legacy 197 B / 263 B blocks share wire IDs 10106 / 10108 and are
            // unambiguously detected from their tensor span (to next tensor or EOF).
            let blocks = 8u64;
            let legacy_bytes = blocks * block_bytes;
            let next_off = legacy_bytes.next_multiple_of(32);
            let bytes = container(
                false,
                &[
                    ("weight", vec![block_elements, blocks], type_id, 0),
                    ("scale", vec![1], Encoding::F32.ggml_id(), next_off),
                ],
                &[],
            );
            let directory = gguf::read_directory(&mut Cursor::new(bytes)).unwrap();
            let tensor = directory.tensor("weight").unwrap();
            assert_eq!(tensor.encoding, encoding);
            assert_eq!(tensor.nbytes, legacy_bytes);
        } else {
            let bytes = container(
                false,
                &[("weight", vec![block_elements, 2], type_id, 0)],
                &[],
            );
            let directory = gguf::read_directory(&mut Cursor::new(bytes)).unwrap();
            let tensor = directory.tensor("weight").unwrap();
            assert_eq!(tensor.encoding, encoding);
            assert_eq!(tensor.nbytes, block_bytes * 2);
        }
    }
    // Legacy EQ6 (10106) vote propagates file-wide to trailing ambiguous EQ8 (10108).
    {
        let blocks = 8u64;
        let eq6_leg = blocks * Encoding::Elastic6Legacy.block_bytes();
        let eq8_leg = blocks * Encoding::Elastic8Legacy.block_bytes();
        let off_eq8 = eq6_leg.next_multiple_of(32);
        let bytes = container(
            false,
            &[
                ("w6", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0),
                ("w8", vec![256, blocks], Encoding::Elastic8.ggml_id(), off_eq8),
            ],
            &[],
        );
        // Header-only read (`read_header`): w8 has no next tensor and no file size hint,
        // so it must inherit Legacy from w6's inter-tensor span.
        let directory = gguf::read_header(bytes).unwrap();
        assert_eq!(directory.tensor("w6").unwrap().encoding, Encoding::Elastic6Legacy);
        assert_eq!(directory.tensor("w8").unwrap().encoding, Encoding::Elastic8Legacy);
        assert_eq!(directory.tensor("w8").unwrap().nbytes, eq8_leg);
    }

    // Legacy single-tensor file at EOF disambiguates via file length hint/require_size.
    {
        let root = temporary_directory("legacy-eof-disambig");
        let path = root.join("legacy_eq8.gguf");
        let blocks = 8u64;
        let eq8_leg = blocks * Encoding::Elastic8Legacy.block_bytes();
        let mut bytes = container(
            false,
            &[("w8", vec![256, blocks], Encoding::Elastic8.ggml_id(), 0)],
            &[],
        );
        // `container` appends 1024 dummy payload bytes after `data_offset`; replace with exact legacy payload.
        let data_offset = bytes.len() - 1024;
        bytes.resize(data_offset + eq8_leg as usize, 0);
        std::fs::write(&path, &bytes).unwrap();
        let inspected = gguf::inspect_header(&path).unwrap();
        assert_eq!(inspected.tensor("w8").unwrap().encoding, Encoding::Elastic8Legacy);
        assert_eq!(inspected.tensor("w8").unwrap().nbytes, eq8_leg);
        let opened = gguf::GgufArtifact::open(&path).unwrap();
        assert_eq!(opened.directory().tensor("w8").unwrap().encoding, Encoding::Elastic8Legacy);
        assert_eq!(opened.directory().tensor("w8").unwrap().nbytes, eq8_leg);
        std::fs::remove_dir_all(&root).ok();
    }

    // Conflicting legacy + Dual-Bank spans in one GGUF fail closed.
    {
        let blocks = 8u64;
        let eq6_leg = (blocks * Encoding::Elastic6Legacy.block_bytes()).next_multiple_of(32);
        let eq6_dual = (blocks * Encoding::Elastic6.block_bytes()).next_multiple_of(32);
        let bytes = container(
            false,
            &[
                ("legacy_w", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0),
                ("dual_w", vec![256, blocks], Encoding::Elastic6.ggml_id(), eq6_leg),
                ("tail", vec![1], Encoding::F32.ggml_id(), eq6_leg + eq6_dual),
            ],
            &[],
        );
        let err = gguf::read_directory(&mut Cursor::new(bytes)).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "expected Invalid on mixed layouts, got {err:?}");
    }

    // Corrupt span strictly between legacy aligned end and dual-bank byte length fails closed.
    {
        let blocks = 10u64; // legacy = 1970 (aligned 1984), dual = 2020 (aligned 2048)
        let corrupt_next = 2016u64; // neither aligned_legacy (1984) nor aligned_dual (2048)
        let bytes = container(
            false,
            &[
                ("w6", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0),
                ("next", vec![1], Encoding::F32.ggml_id(), corrupt_next),
            ],
            &[],
        );
        let err = gguf::read_directory(&mut Cursor::new(bytes)).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "expected Invalid on corrupt overlap, got {err:?}");
    }
}

/// A removed or unknown type id is a weight type this parser doesn't know, never a damaged header:
/// it is named with its tensor count, and the rest of the directory is still read.
#[test]
fn removed_or_unknown_encoding_ids_are_reported_with_the_rest_of_the_directory() {
    for type_id in [4, 5, 31, 32, 33, 36, 37, 38, 44, 48, 50, 200, 10100, 10109, u32::MAX] {
        let error = gguf::read_directory(&mut Cursor::new(container(
            false,
            &[("weight", vec![32], type_id, 0), ("norm", vec![32], 0, 32)],
            &[],
        )))
        .unwrap_err();
        let Error::UnknownTensorTypes { types, directory } = &error else {
            panic!("{type_id}: {error:?}");
        };
        assert_eq!(types, &[(type_id, 1)]);
        assert!(directory.tensor("norm").is_some() && directory.tensor("weight").is_none());
        assert!(!error.unreadable());
    }
}

#[test]
fn a_header_cut_short_is_truncated_and_one_past_the_limit_is_invalid() {
    let bytes = container(false, &[("weight", vec![32], 0, 0)], &[]);
    for end in [6, 20, 50] {
        let error = gguf::read_directory(&mut Cursor::new(bytes[..end].to_vec())).unwrap_err();
        assert!(matches!(error, Error::Truncated { .. }), "{end}: {error}");
        assert!(error.unreadable());
    }
    // A name whose declared length ends the header exactly at the limit is only cut short; one
    // byte longer, no header can hold it.
    let mut bytes = container(
        false,
        &[("weight", vec![32], 0, 0)],
        &[("general.name", 8, string_value(""))],
    );
    let Ok(gguf::Walk::Complete(header)) = gguf::walk(&bytes) else {
        panic!("a whole header");
    };
    let text = header.entries[0].head().end;
    for (length, beyond) in [(gguf::HEADER_LIMIT - text, false), (gguf::HEADER_LIMIT - text + 1, true)] {
        bytes[text - 8..text].copy_from_slice(&(length as u64).to_le_bytes());
        let error = gguf::read_directory(&mut Cursor::new(bytes.clone())).unwrap_err();
        assert_eq!(matches!(error, Error::Invalid(_)), beyond, "{error}");
        assert_eq!(matches!(error, Error::Truncated { .. }), !beyond, "{error}");
    }
}

fn u16_value(value: u16) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

/// One shard of a `gguf-split` GGUF (split.no/split.count are u16, the tensor
/// total i32), with each tensor's payload filled with `fill`.
fn shard(
    index: u16,
    count: u16,
    total: i32,
    entries: &[Entry<'_>],
    metadata: &[(&str, u32, Vec<u8>)],
    fill: u8,
) -> Vec<u8> {
    let mut all = vec![
        ("split.no", 2, u16_value(index)),
        ("split.count", 2, u16_value(count)),
        ("split.tensors.count", 5, total.to_le_bytes().to_vec()),
    ];
    all.extend(metadata.iter().cloned());
    let mut bytes = container(false, entries, &all);
    let directory = gguf::read_directory(&mut Cursor::new(&bytes)).unwrap();
    for tensor in &directory.tensors {
        let start = (directory.data_offset + tensor.offset) as usize;
        bytes[start..start + tensor.nbytes as usize].fill(fill);
    }
    bytes
}

/// A three-file split GGUF: metadata only in the first shard, one tensor in
/// each of the others. Returns the paths in shard order.
fn write_split(root: &std::path::Path, header_only: bool) -> Vec<PathBuf> {
    let shards = [
        shard(
            0,
            3,
            2,
            &[],
            &[("general.name", 8, string_value("split"))],
            0,
        ),
        shard(
            1,
            3,
            2,
            &[("first", vec![256, 2], Encoding::Q4K.ggml_id(), 0)],
            &[],
            0x11,
        ),
        shard(
            2,
            3,
            2,
            &[("second", vec![32, 3], Encoding::Q8_0.ggml_id(), 0)],
            &[],
            0x22,
        ),
    ];
    shards
        .iter()
        .enumerate()
        .map(|(index, bytes)| {
            let path = root.join(format!("model-{:05}-of-00003.gguf", index + 1));
            let bytes = if header_only {
                let directory = gguf::read_directory(&mut Cursor::new(bytes)).unwrap();
                &bytes[..directory.data_offset as usize]
            } else {
                &bytes[..]
            };
            std::fs::write(&path, bytes).unwrap();
            path
        })
        .collect()
}

#[test]
fn split_gguf_opens_as_one_component() {
    let root = temporary_directory("split");
    let paths = write_split(&root, false);
    let artifact = gguf::GgufArtifact::open(&paths[0]).unwrap();
    assert_eq!(artifact.sources().len(), 3);
    let directory = artifact.directory();
    assert_eq!(
        directory.value("general.name"),
        Some(&Value::Scalar(Scalar::String("split".into())))
    );
    assert_eq!(
        directory
            .tensors
            .iter()
            .map(|tensor| tensor.name.as_str())
            .collect::<Vec<_>>(),
        ["first", "second"]
    );
    assert_eq!(directory.data_offset, 0);
    let first = artifact.tensor("first").unwrap();
    let second = artifact.tensor("second").unwrap();
    assert_eq!(first.read().unwrap(), vec![0x11; 288]);
    assert_eq!(second.read().unwrap(), vec![0x22; 102]);
    assert!(!std::sync::Arc::ptr_eq(&first.source, &second.source));

    // The package, its manifest and a reopen by manifest cover every shard.
    let package = Package::open_without_projector(&paths[0]).unwrap();
    let manifest = package.manifest();
    assert_eq!(manifest.target.files.len(), 3);
    assert_eq!(manifest.target.path(), std::path::absolute(&paths[0]).unwrap());
    let reopened = Package::open_manifest(&manifest).unwrap();
    assert_eq!(reopened.identity(), package.identity());
    assert_eq!(reopened.manifest(), manifest);

    // Only the first shard names the component.
    assert!(matches!(
        gguf::GgufArtifact::open(&paths[1]),
        Err(Error::Split(magnitude_artifacts::SplitError::NotFirstShard {
            index: 1,
            count: 3,
            ..
        }))
    ));
    std::fs::remove_file(&paths[2]).unwrap();
    assert!(matches!(
        gguf::GgufArtifact::open(&paths[0]),
        Err(Error::Io(_))
    ));
    std::fs::remove_dir_all(root).unwrap();
}

/// A content-addressed store keeps each shard as a blob and names it by a
/// link. The package opens through the links and reopens from its manifest,
/// which keeps the links' split names.
#[cfg(unix)]
#[test]
fn split_gguf_opens_through_linked_blobs() {
    let root = temporary_directory("split-linked");
    let blobs = root.join("blobs");
    let snapshot = root.join("snapshot");
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::create_dir_all(&snapshot).unwrap();
    let links: Vec<PathBuf> = write_split(&root, false)
        .into_iter()
        .enumerate()
        .map(|(index, path)| {
            let blob = blobs.join(format!("sha256-{index}"));
            std::fs::rename(&path, &blob).unwrap();
            let link = snapshot.join(path.file_name().unwrap());
            std::os::unix::fs::symlink(&blob, &link).unwrap();
            link
        })
        .collect();
    let package = Package::open_without_projector(&links[0]).unwrap();
    let manifest = package.manifest();
    assert_eq!(manifest.target.files.len(), 3);
    assert_eq!(manifest.target.path(), std::path::absolute(&links[0]).unwrap());
    let reopened = Package::open_manifest(&manifest).unwrap();
    assert_eq!(reopened.identity(), package.identity());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn split_gguf_headers_match_the_payload_backed_directory() {
    let full_root = temporary_directory("split-full");
    let header_root = temporary_directory("split-headers");
    let full = write_split(&full_root, false);
    let headers = write_split(&header_root, true);
    let opened = gguf::GgufArtifact::open(&full[0]).unwrap();
    let inspected = PackageHeaders::open(&headers[0], None).unwrap();
    assert_eq!(inspected.target().tensors, opened.directory().tensors);
    assert_eq!(inspected.target().metadata, opened.directory().metadata);
    assert!(gguf::GgufArtifact::open(&headers[0]).is_err());
    std::fs::remove_dir_all(full_root).unwrap();
    std::fs::remove_dir_all(header_root).unwrap();
}

#[test]
fn split_gguf_requires_the_split_naming_and_consistent_shards() {
    let root = temporary_directory("split-naming");
    let paths = write_split(&root, false);
    let renamed = root.join("model.gguf");
    std::fs::copy(&paths[0], &renamed).unwrap();
    assert!(matches!(
        gguf::GgufArtifact::open(&renamed),
        Err(Error::Split(magnitude_artifacts::SplitError::MisnamedFirstShard { count: 3, .. }))
    ));
    // A shard declaring another position is rejected.
    std::fs::copy(&paths[1], &paths[2]).unwrap();
    assert!(matches!(
        gguf::GgufArtifact::open(&paths[0]),
        Err(Error::Split(magnitude_artifacts::SplitError::ShardPositionMismatch {
            expected: 3,
            count: 3
        }))
    ));
    std::fs::remove_dir_all(root).unwrap();
}

/// `gguf-split --merge` writes one whole file that keeps the first shard's
/// split metadata, with a count of zero.
#[test]
fn a_merged_split_gguf_opens_as_one_file() {
    let root = temporary_directory("split-merged");
    let path = root.join("model.gguf");
    let entries = [
        ("first", vec![256, 2], Encoding::Q4K.ggml_id(), 0),
        ("second", vec![32, 3], Encoding::Q8_0.ggml_id(), 288),
    ];
    let merged = shard(
        0,
        0,
        2,
        &entries,
        &[("general.name", 8, string_value("merged"))],
        0x11,
    );
    std::fs::write(&path, merged).unwrap();
    let artifact = gguf::GgufArtifact::open(&path).unwrap();
    assert_eq!(artifact.sources().len(), 1);
    let second = artifact.tensor("second").unwrap();
    assert_eq!(second.read().unwrap(), vec![0x11; 102]);
    let inspected = PackageHeaders::open(&path, None).unwrap();
    assert_eq!(inspected.target().tensors, artifact.directory().tensors);

    // A later shard still needs a count that holds it.
    let stray = root.join("stray.gguf");
    std::fs::write(&stray, shard(1, 0, 2, &entries, &[], 0x11)).unwrap();
    assert!(matches!(
        gguf::GgufArtifact::open(&stray),
        Err(Error::Split(
            magnitude_artifacts::SplitError::InconsistentMetadata(_)
        ))
    ));
    std::fs::remove_dir_all(root).unwrap();
}

/// A header encodes back to the bytes it was read from, every metadata value in its own stored
/// type, and an edited copy keeps those types.
#[test]
fn a_stored_header_encodes_back_to_its_bytes() {
    let array = |element: u32, count: u64, values: &[u8]| {
        let mut bytes = element.to_le_bytes().to_vec();
        bytes.extend(count.to_le_bytes());
        bytes.extend_from_slice(values);
        bytes
    };
    let metadata = [
        ("u8", 0, vec![7]),
        ("i8", 1, vec![0xff]),
        ("u16", 2, u16_value(513)),
        ("i16", 3, (-2i16).to_le_bytes().to_vec()),
        ("u32", 4, 70_000u32.to_le_bytes().to_vec()),
        ("i32", 5, (-3i32).to_le_bytes().to_vec()),
        ("f32", 6, 0.1f32.to_le_bytes().to_vec()),
        ("bool", 7, vec![1]),
        ("string", 8, string_value("text")),
        ("u64", 10, u64::MAX.to_le_bytes().to_vec()),
        ("i64", 11, i64::MIN.to_le_bytes().to_vec()),
        ("f64", 12, 0.1f64.to_le_bytes().to_vec()),
        ("u16s", 9, array(2, 2, &[1, 0, 2, 0])),
        ("f32s", 9, array(6, 1, &1.5f32.to_le_bytes())),
        (
            "strings",
            9,
            array(8, 2, &[string_value("a"), string_value("")].concat()),
        ),
        ("empty", 9, array(8, 0, &[])),
    ];
    let bytes = container(
        false,
        &[entry(), ("norm", vec![32], Encoding::F32.ggml_id(), 1024)],
        &metadata,
    );
    let header = gguf::StoredHeader::read(&mut Cursor::new(bytes.clone())).unwrap();
    let encoded = header.encode().unwrap();
    let directory = gguf::read_header(encoded.clone()).unwrap();
    assert_eq!(encoded, bytes[..directory.data_offset as usize]);
    assert_eq!(
        header.metadata[2].stored,
        gguf::StoredType::Scalar(gguf::ValueType::U16)
    );

    let mut edited = header.metadata.clone();
    edited[2].metadata.value = Value::Scalar(Scalar::Unsigned(9));
    let laid_out = gguf::StoredHeader::new(
        3,
        edited.clone(),
        header
            .tensors
            .iter()
            .map(|tensor| (tensor.name.clone(), tensor.shape.clone(), tensor.encoding)),
    )
    .unwrap();
    assert_eq!(
        laid_out
            .tensors
            .iter()
            .map(|tensor| tensor.offset)
            .collect::<Vec<_>>(),
        [0, 288]
    );
    let reread = gguf::StoredHeader::read(&mut Cursor::new(laid_out.encode().unwrap())).unwrap();
    assert_eq!(reread.metadata, edited);
    assert_eq!(reread.tensors, laid_out.tensors);
    edited[2].metadata.value = Value::Scalar(Scalar::Unsigned(70_000));
    assert!(gguf::StoredHeader::new(3, edited, []).unwrap().encode().is_err());
}

#[test]
fn stored_header_read_disambiguates_single_and_trailing_legacy_elastic() {
    let blocks = 8u64;
    let eq6_leg = blocks * Encoding::Elastic6Legacy.block_bytes();
    let eq8_leg = blocks * Encoding::Elastic8Legacy.block_bytes();

    // 1. Single-tensor legacy V3 EQ8 file read via `StoredHeader::read` must use stream length
    //    as hint_size so it does not misclassify as Dual-Bank EQ8.
    let mut single = container(
        false,
        &[("w8", vec![256, blocks], Encoding::Elastic8.ggml_id(), 0)],
        &[],
    );
    let data_offset = single.len() - 1024;
    single.resize(data_offset + eq8_leg as usize, 0);
    let header = gguf::StoredHeader::read(&mut Cursor::new(single.clone())).unwrap();
    assert_eq!(header.tensors.len(), 1);
    assert_eq!(header.tensors[0].encoding, Encoding::Elastic8Legacy);
    assert_eq!(header.tensors[0].nbytes, eq8_leg);
    assert_eq!(header.encode().unwrap(), single[..data_offset]);

    // 2. Multi-tensor file where the only 10106/10108 tensor is last (no next tensor):
    //    `StoredHeader::read` must still disambiguate it via EOF tail length.
    let mut trailing = container(
        false,
        &[
            ("norm", vec![8], Encoding::F32.ggml_id(), 0),
            ("w6", vec![256, blocks], Encoding::Elastic6.ggml_id(), 32),
        ],
        &[],
    );
    let trailing_data_offset = trailing.len() - (32 + 1024);
    trailing.resize(trailing_data_offset + 32 + eq6_leg as usize, 0);
    let header = gguf::StoredHeader::read(&mut Cursor::new(trailing)).unwrap();
    assert_eq!(header.tensors[1].encoding, Encoding::Elastic6Legacy);
    assert_eq!(header.tensors[1].nbytes, eq6_leg);

    // 3. Header-only stream (no payload bytes after data_offset) must still succeed and
    //    default ambiguous 10108 to canonical Dual-Bank Elastic8.
    let header_only = gguf::StoredHeader::read(&mut Cursor::new(&single[..data_offset])).unwrap();
    assert_eq!(header_only.tensors[0].encoding, Encoding::Elastic8);
    assert_eq!(
        header_only.tensors[0].nbytes,
        blocks * Encoding::Elastic8.block_bytes()
    );
}

#[test]
fn split_gguf_propagates_legacy_elastic_votes_and_rejects_contradictory_shards() {
    let blocks = 8u64;
    let eq6_leg = blocks * Encoding::Elastic6Legacy.block_bytes(); // 1576, aligned 1600
    let eq6_leg_aligned = eq6_leg.next_multiple_of(32); // 1600
    let eq6_dual = blocks * Encoding::Elastic6.block_bytes(); // 1616, aligned 1632
    let eq6_dual_aligned = eq6_dual.next_multiple_of(32); // 1632
    let small_blocks = 2u64;
    let eq8_small_leg = small_blocks * Encoding::Elastic8Legacy.block_bytes(); // 526, aligned 544
    // Note: 2 * 268 = 536 also aligns to 544, so a 32B-aligned 2-block EQ8 shard is
    // inherently ambiguous on its own even with full payload!
    assert_eq!(
        eq8_small_leg.next_multiple_of(32),
        (small_blocks * Encoding::Elastic8.block_bytes()).next_multiple_of(32)
    );

    let build_exact_shard = |index: u16,
                             count: u16,
                             total: i32,
                             entries: &[Entry<'_>],
                             payload_len: usize|
     -> Vec<u8> {
        let mut all = vec![
            ("split.no", 2, u16_value(index)),
            ("split.count", 2, u16_value(count)),
            ("split.tensors.count", 5, total.to_le_bytes().to_vec()),
        ];
        if index == 0 {
            all.push(("general.name", 8, string_value("elastic-split")));
        }
        let mut bytes = container(false, entries, &all);
        let max_off = entries
            .iter()
            .map(|(_, _, _, off)| *off as usize + 1024)
            .max()
            .unwrap_or(0);
        let data_offset = bytes.len() - max_off;
        bytes.resize(data_offset + payload_len, 0);
        bytes
    };

    // Case 1: Forward & backward propagation across shards (full files + header-only inspection).
    // Shard 0: single 2-block EQ8 padded to 32B (ambiguous on its own).
    // Shard 1: legacy EQ6 followed by F32 at offset 1600 (unambiguously Legacy).
    // Shard 2: single 8-block EQ6; header-only in header inspection (ambiguous on its own).
    {
        let root = temporary_directory("split-elastic-propagate");
        let s0_bytes = build_exact_shard(
            0,
            3,
            4,
            &[("w8_small", vec![256, small_blocks], Encoding::Elastic8.ggml_id(), 0)],
            eq8_small_leg.next_multiple_of(32) as usize,
        );
        let s1_bytes = build_exact_shard(
            1,
            3,
            4,
            &[
                ("w6_anchor", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0),
                ("norm", vec![8], Encoding::F32.ggml_id(), eq6_leg_aligned),
            ],
            (eq6_leg_aligned + 32) as usize,
        );
        let s2_bytes = build_exact_shard(
            2,
            3,
            4,
            &[("w6_tail", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0)],
            eq6_leg as usize,
        );
        let p0 = root.join("m-00001-of-00003.gguf");
        let p1 = root.join("m-00002-of-00003.gguf");
        let p2 = root.join("m-00003-of-00003.gguf");
        std::fs::write(&p0, &s0_bytes).unwrap();
        std::fs::write(&p1, &s1_bytes).unwrap();
        std::fs::write(&p2, &s2_bytes).unwrap();

        let opened = gguf::GgufArtifact::open(&p0).unwrap();
        let dir = opened.directory();
        assert_eq!(dir.tensor("w8_small").unwrap().encoding, Encoding::Elastic8Legacy);
        assert_eq!(dir.tensor("w8_small").unwrap().nbytes, eq8_small_leg);
        assert_eq!(dir.tensor("w6_anchor").unwrap().encoding, Encoding::Elastic6Legacy);
        assert_eq!(dir.tensor("w6_anchor").unwrap().nbytes, eq6_leg);
        assert_eq!(dir.tensor("w6_tail").unwrap().encoding, Encoding::Elastic6Legacy);
        assert_eq!(dir.tensor("w6_tail").unwrap().nbytes, eq6_leg);

        // Header-only files (truncated to data_offset): shard 0 and shard 2 are both
        // ambiguous on their own, so shard 1's inter-tensor Legacy vote must propagate
        // to both shard 0 (backward) and shard 2 (forward).
        let h_root = temporary_directory("split-elastic-propagate-header-only");
        let hp0 = h_root.join("m-00001-of-00003.gguf");
        let hp1 = h_root.join("m-00002-of-00003.gguf");
        let hp2 = h_root.join("m-00003-of-00003.gguf");
        let d0 = gguf::read_header(s0_bytes.clone()).unwrap().data_offset as usize;
        let d1 = gguf::read_header(s1_bytes.clone()).unwrap().data_offset as usize;
        let d2 = gguf::read_header(s2_bytes.clone()).unwrap().data_offset as usize;
        std::fs::write(&hp0, &s0_bytes[..d0]).unwrap();
        std::fs::write(&hp1, &s1_bytes[..d1]).unwrap();
        std::fs::write(&hp2, &s2_bytes[..d2]).unwrap();

        let (inspected, _) = gguf::inspect_component_header(&hp0, &gguf::FileHeaders).unwrap();
        assert_eq!(
            inspected.tensor("w8_small").unwrap().encoding,
            Encoding::Elastic8Legacy
        );
        assert_eq!(inspected.tensor("w8_small").unwrap().nbytes, eq8_small_leg);
        assert_eq!(
            inspected.tensor("w6_anchor").unwrap().encoding,
            Encoding::Elastic6Legacy
        );
        assert_eq!(
            inspected.tensor("w6_tail").unwrap().encoding,
            Encoding::Elastic6Legacy
        );
        assert_eq!(inspected.tensor("w6_tail").unwrap().nbytes, eq6_leg);

        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&h_root).ok();
    }

    // Case 2: Contradictory shards (one unambiguously Legacy, sibling unambiguously Dual-Bank)
    // must fail closed via both inter-tensor gap and EOF file-size evidence.
    {
        let root = temporary_directory("split-elastic-conflict-gap");
        let s0 = build_exact_shard(
            0,
            2,
            4,
            &[
                ("w6_leg", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0),
                ("n0", vec![8], Encoding::F32.ggml_id(), eq6_leg_aligned),
            ],
            (eq6_leg_aligned + 32) as usize,
        );
        let s1 = build_exact_shard(
            1,
            2,
            4,
            &[
                ("w6_dual", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0),
                ("n1", vec![8], Encoding::F32.ggml_id(), eq6_dual_aligned),
            ],
            (eq6_dual_aligned + 32) as usize,
        );
        let p0 = root.join("c-00001-of-00002.gguf");
        let p1 = root.join("c-00002-of-00002.gguf");
        std::fs::write(&p0, &s0).unwrap();
        std::fs::write(&p1, &s1).unwrap();
        assert!(matches!(
            gguf::GgufArtifact::open(&p0),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            gguf::inspect_component_header(&p0, &gguf::FileHeaders),
            Err(Error::Invalid(_))
        ));
        std::fs::remove_dir_all(&root).ok();
    }

    {
        let root = temporary_directory("split-elastic-conflict-eof");
        let s0 = build_exact_shard(
            0,
            2,
            2,
            &[("w6_leg", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0)],
            eq6_leg as usize,
        );
        let s1 = build_exact_shard(
            1,
            2,
            2,
            &[("w6_dual", vec![256, blocks], Encoding::Elastic6.ggml_id(), 0)],
            eq6_dual as usize,
        );
        let p0 = root.join("e-00001-of-00002.gguf");
        let p1 = root.join("e-00002-of-00002.gguf");
        std::fs::write(&p0, &s0).unwrap();
        std::fs::write(&p1, &s1).unwrap();
        assert!(matches!(
            gguf::GgufArtifact::open(&p0),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            gguf::inspect_component_header(&p0, &gguf::FileHeaders),
            Err(Error::Invalid(_))
        ));
        std::fs::remove_dir_all(&root).ok();
    }
}
