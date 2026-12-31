use magnitude_artifacts::{
    gguf::{
        Array, ByteOrder, Directory, Encoding, Metadata, Scalar, Strings, TensorDescriptor, Value,
    },
    ArtifactIdentity, PackageIdentity,
};
use magnitude_family_contracts::{Operator, RecurrentHeadMapping};
use magnitude_family_qwen35::inspect_components;
fn inspect(
    directory: &Directory,
    identity: ArtifactIdentity,
) -> Result<magnitude_family_contracts::ModelDefinition, magnitude_family_qwen35::Error> {
    inspect_components(
        directory,
        None,
        PackageIdentity {
            target: identity,
            projector: None,
        },
    )
}
fn directory(routed: bool) -> Directory {
    let architecture = if routed { "qwen35moe" } else { "qwen35" };
    let mut metadata = vec![Metadata {
        name: "general.architecture".into(),
        value: Value::Scalar(Scalar::String(architecture.into())),
    }];
    for (name, n) in [
        ("block_count", 2),
        ("full_attention_interval", 2),
        ("embedding_length", 8),
        ("feed_forward_length", 12),
        ("context_length", 64),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 4),
        ("attention.value_length", 4),
        ("rope.dimension_count", 4),
        ("ssm.conv_kernel", 3),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 2),
        ("ssm.state_size", 4),
        ("ssm.inner_size", 8),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 6),
        ("expert_shared_feed_forward_length", 8),
    ]
    .into_iter()
    // A dense header has a feed-forward width and a routed one expert
    // widths.
    .filter(|(name, _)| match *name {
        "feed_forward_length" => !routed,
        name if name.starts_with("expert_") => routed,
        _ => true,
    }) {
        metadata.push(Metadata {
            name: format!("{architecture}.{name}"),
            value: Value::Scalar(Scalar::Unsigned(n)),
        });
    }
    for (name, n) in [
        ("rope.freq_base", 10000.0),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        metadata.push(Metadata {
            name: format!("{architecture}.{name}"),
            value: Value::Scalar(Scalar::Float(n)),
        });
    }
    metadata.push(Metadata {
        name: format!("{architecture}.rope.dimension_sections"),
        value: Value::Array(vec![1_u64, 1, 0, 0].into()),
    });
    let mut tensors = Vec::new();
    let mut add = |name: String, shape: &[u64]| {
        tensors.push(TensorDescriptor {
            name,
            shape: shape.into(),
            encoding: Encoding::F32,
            offset: 0,
            nbytes: shape.iter().product::<u64>() * 4,
        })
    };
    add("token_embd.weight".into(), &[16, 8]);
    add("output_norm.weight".into(), &[8]);
    for (name, shape) in [
        ("attn_qkv.weight", vec![16, 8]),
        ("attn_gate.weight", vec![8, 8]),
        ("ssm_alpha.weight", vec![2, 8]),
        ("ssm_beta.weight", vec![2, 8]),
        ("ssm_conv1d.weight", vec![16, 3]),
        ("ssm_a", vec![2]),
        ("ssm_dt.bias", vec![2]),
        ("ssm_norm.weight", vec![4]),
        ("ssm_out.weight", vec![8, 8]),
    ] {
        add(format!("blk.0.{name}"), &shape);
    }
    for (name, shape) in [
        ("attn_q.weight", vec![16, 8]),
        ("attn_k.weight", vec![4, 8]),
        ("attn_v.weight", vec![4, 8]),
        ("attn_q_norm.weight", vec![4]),
        ("attn_k_norm.weight", vec![4]),
        ("attn_output.weight", vec![8, 8]),
    ] {
        add(format!("blk.1.{name}"), &shape);
    }
    for i in 0..2 {
        add(format!("blk.{i}.attn_norm.weight"), &[8]);
        add(format!("blk.{i}.post_attention_norm.weight"), &[8]);
        let roles = if routed {
            vec![
                ("ffn_gate_inp.weight", vec![4, 8]),
                ("ffn_gate_inp_shexp.weight", vec![8]),
                ("ffn_gate_exps.weight", vec![4, 6, 8]),
                ("ffn_up_exps.weight", vec![4, 6, 8]),
                ("ffn_down_exps.weight", vec![4, 8, 6]),
                ("ffn_gate_shexp.weight", vec![8, 8]),
                ("ffn_up_shexp.weight", vec![8, 8]),
                ("ffn_down_shexp.weight", vec![8, 8]),
            ]
        } else {
            vec![
                ("ffn_gate.weight", vec![12, 8]),
                ("ffn_up.weight", vec![12, 8]),
                ("ffn_down.weight", vec![8, 12]),
            ]
        };
        for (name, shape) in roles {
            add(format!("blk.{i}.{name}"), &shape);
        }
    }
    Directory {
        version: 3,
        byte_order: ByteOrder::Little,
        alignment: 32,
        data_offset: 0,
        metadata,
        tensors,
    }
}
fn set(d: &mut Directory, key: &str, value: Value) {
    let name = format!("qwen35.{key}");
    if let Some(m) = d.metadata.iter_mut().find(|m| m.name == name) {
        m.value = value;
    } else {
        d.metadata.push(Metadata { name, value });
    }
}
#[test]
fn dense_and_routed_roles_preserve_geometry_and_tied_output() {
    for routed in [false, true] {
        let d = directory(routed);
        let model = inspect(&d, ArtifactIdentity([0; 32])).unwrap();
        let blocks = &model.decoder.blocks;
        let Operator::GatedDelta(recurrent) = &blocks[0].sublayers[0].op else {
            panic!("first block must be recurrent")
        };
        assert_eq!(recurrent.channels().unwrap(), 16);
        assert_eq!(recurrent.head_mapping, RecurrentHeadMapping::Tiled);
        assert_eq!(model.decoder.exit.output, model.decoder.entry.embedding);
        assert!(matches!(&blocks[1].sublayers[0].op, Operator::Attention(_)));
        assert_eq!(
            matches!(&blocks[0].sublayers[1].op, Operator::RoutedFfn(_)),
            routed
        );
    }
}
#[test]
fn rejects_invalid_geometry_and_missing_wrong_or_unbound_roles() {
    for (key, value) in [
        ("attention.head_count", Scalar::Unsigned(3)),
        ("ssm.inner_size", Scalar::Unsigned(9)),
        (
            "attention.layer_norm_rms_epsilon",
            Scalar::Float(f64::INFINITY),
        ),
        ("block_count", Scalar::Bool(true)),
        ("recurrent_key_heads", Scalar::Unsigned(u64::MAX)),
    ] {
        let mut d = directory(false);
        let key = if key == "recurrent_key_heads" {
            "ssm.group_count"
        } else {
            key
        };
        set(&mut d, key, Value::Scalar(value));
        assert!(inspect(&d, ArtifactIdentity([0; 32])).is_err(), "{key}");
    }
    let mut d = directory(false);
    d.tensors.pop();
    assert!(inspect(&d, ArtifactIdentity([0; 32])).is_err());
    let mut d = directory(false);
    d.tensors[2].shape[0] += 1;
    assert!(inspect(&d, ArtifactIdentity([0; 32])).is_err());
    let mut d = directory(false);
    let mut extra = d.tensors[2].clone();
    extra.name = "blk.0.unbound.weight".into();
    d.tensors.push(extra);
    assert!(inspect(&d, ArtifactIdentity([0; 32])).is_err());
}
/// Explicit per-layer recurrent flags bind the layer order they name; flags
/// that are not booleans, or not one per layer, are rejected. (Speculative
/// nextn blocks are covered by the Qwen family's own MTP role test.)
#[test]
fn explicit_mixer_flags_bind_the_named_layer_order() {
    let mut d = directory(false);
    set(
        &mut d,
        "attention.recurrent_layers",
        Value::Array(vec![true, false].into()),
    );
    assert_eq!(
        inspect(&d, ArtifactIdentity([0; 32]))
            .unwrap()
            .decoder
            .blocks
            .len(),
        2
    );
    set(
        &mut d,
        "attention.recurrent_layers",
        Value::Array(vec![1_u64, 0].into()),
    );
    assert!(inspect(&d, ArtifactIdentity([0; 32])).is_err());
    set(
        &mut d,
        "attention.recurrent_layers",
        Value::Array(vec![true].into()),
    );
    assert!(inspect(&d, ArtifactIdentity([0; 32])).is_err());
}

#[test]
fn local_gguf_loading_shares_artifact_identity_with_tokenizer_and_templates() {
    use magnitude_chat::{ChatRequest, PreparedChat, TemplateSelection};
    use magnitude_engine::{
        host::HostArtifacts,
        options::{PackageOptions, ProjectorSelection},
    };
    let open = |target: &std::path::Path| {
        HostArtifacts::open(&PackageOptions::single(
            target.to_path_buf(),
            ProjectorSelection::Discover,
            None,
        ))
    };
    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    fn kind(value: &Scalar) -> u32 {
        match value {
            Scalar::String(_) => 8,
            Scalar::Bool(_) => 7,
            Scalar::Unsigned(_) => 10,
            Scalar::Signed(_) => 11,
            Scalar::Float(_) => 12,
        }
    }
    fn scalar(out: &mut Vec<u8>, value: &Scalar) {
        match value {
            Scalar::String(s) => string(out, s),
            Scalar::Bool(b) => out.push(u8::from(*b)),
            Scalar::Unsigned(n) => out.extend_from_slice(&n.to_le_bytes()),
            Scalar::Signed(n) => out.extend_from_slice(&n.to_le_bytes()),
            Scalar::Float(n) => out.extend_from_slice(&n.to_le_bytes()),
        }
    }
    let mut d = directory(false);
    let mut alphabet: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut codes: Vec<u32> = alphabet.iter().map(|&b| u32::from(b)).collect();
    let mut next = 256;
    for b in 0..=255 {
        if !alphabet.contains(&b) {
            alphabet.push(b);
            codes.push(next);
            next += 1;
        }
    }
    let mut pieces = vec![String::new(); 256];
    for (b, code) in alphabet.into_iter().zip(codes) {
        pieces[b as usize] = char::from_u32(code).unwrap().to_string();
    }
    pieces.push("<eos>".into());
    for (name, value) in [
        (
            "tokenizer.ggml.model",
            Value::Scalar(Scalar::String("gpt2".into())),
        ),
        (
            "tokenizer.ggml.pre",
            Value::Scalar(Scalar::String("qwen35".into())),
        ),
        (
            "tokenizer.ggml.tokens",
            Value::Array(Array::from(pieces.into_iter().collect::<Strings>())),
        ),
        (
            "tokenizer.ggml.token_type",
            Value::Array(
                (0..257)
                    .map(|i| if i == 256 { 3_u64 } else { 1 })
                    .collect::<Vec<_>>()
                    .into(),
            ),
        ),
        (
            "tokenizer.ggml.merges",
            Value::Array(Array::from(Strings::default())),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            Value::Scalar(Scalar::Unsigned(256)),
        ),
        (
            "tokenizer.chat_template",
            Value::Scalar(Scalar::String("{{ messages[0].content }}".into())),
        ),
    ] {
        d.metadata.push(Metadata {
            name: name.into(),
            value,
        });
    }
    let embedding = d
        .tensors
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .unwrap();
    embedding.shape[0] = 257;
    embedding.nbytes = 257 * 8 * 4;
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(d.tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(d.metadata.len() as u64).to_le_bytes());
    for item in &d.metadata {
        string(&mut bytes, &item.name);
        match &item.value {
            Value::Scalar(value) => {
                bytes.extend_from_slice(&kind(value).to_le_bytes());
                scalar(&mut bytes, value);
            }
            Value::Array(values) => {
                bytes.extend_from_slice(&9u32.to_le_bytes());
                let values = values.elements().unwrap();
                let element = values.iter().next().map(|value| kind(&value.to_scalar()));
                bytes.extend_from_slice(&element.unwrap_or(8).to_le_bytes());
                bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for value in values.iter() {
                    scalar(&mut bytes, &value.to_scalar());
                }
            }
        }
    }
    let mut offset = 0u64;
    for tensor in &d.tensors {
        string(&mut bytes, &tensor.name);
        bytes.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
        for dimension in tensor.shape.iter().rev() {
            bytes.extend_from_slice(&dimension.to_le_bytes());
        }
        bytes.extend_from_slice(&tensor.encoding.ggml_id().to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
        offset = (offset + tensor.nbytes).div_ceil(32) * 32;
    }
    bytes.resize(bytes.len().div_ceil(32) * 32 + offset as usize, 0);
    let path = std::env::temp_dir().join(format!(
        "seismic-qwen-loading-{}-{}.gguf",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    struct Temp(std::path::PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let temp = Temp(path);
    std::fs::write(&temp.0, bytes).unwrap();
    #[cfg(unix)]
    let (file_dev, file_ino) = {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::metadata(&temp.0).unwrap();
        (meta.dev(), meta.ino())
    };
    let directory_error = open(temp.0.parent().unwrap()).err().unwrap().to_string();
    assert!(
        directory_error.contains("not a regular file"),
        "{directory_error}"
    );
    let model = open(&temp.0).unwrap();
    // HostArtifacts must hold zero open OS file descriptors to the backing GGUF
    // so removing the file immediately reclaims disk space (Major #6).
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let fd_dir = if cfg!(target_os = "macos") {
            "/dev/fd"
        } else {
            "/proc/self/fd"
        };
        if let Ok(entries) = std::fs::read_dir(fd_dir) {
            for entry in entries.flatten() {
                if let Ok(meta) = std::fs::metadata(entry.path()) {
                    assert!(
                        !(meta.dev() == file_dev && meta.ino() == file_ino),
                        "HostArtifacts leaked an open file descriptor ({:?}) to {}",
                        entry.path(),
                        temp.0.display(),
                    );
                }
            }
        }
    }
    assert_eq!(model.definition().decoder.vocabulary, 257);
    let decoder = &model.definition().decoder;
    assert_eq!(decoder.exit.output, decoder.entry.embedding);
    let identity = model.definition().artifact_identity.to_string();
    // GGUF interpretation is retained; later pathname replacement cannot alter
    // its tokenizer/template metadata or pure in-memory properties.
    let replacement = temp.0.with_extension("replacement");
    std::fs::write(&replacement, b"invalid replacement").unwrap();
    std::fs::rename(&replacement, &temp.0).unwrap();
    let props = magnitude_engine::chat::model_properties(&model).unwrap();
    assert_eq!(props.model_path, temp.0);
    assert!(props.model_size_bytes > 0);
    assert_eq!(props.architecture.as_deref(), Some("qwen35"));
    let tokenizer = model.tokenizer();
    assert_eq!(tokenizer.artifact_identity(), identity);
    let prepared = PreparedChat::prepare(
        model.templates(),
        tokenizer,
        &ChatRequest::new(
            vec![serde_json::json!({"role":"user","content":"hello"})],
            0,
        ),
        &TemplateSelection::default(),
    )
    .unwrap();
    assert_eq!(prepared.prompt(), "hello");
    assert_eq!(prepared.prompt_tokens(), 5);
    assert!(open(&temp.0).is_err());
}
