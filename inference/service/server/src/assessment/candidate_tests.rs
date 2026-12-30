//! Candidate inspection, drafter enumeration, candidate assessment and bundles against a local
//! stub of the Hugging Face Hub serving synthetic GGUF headers, assessed on the CPU backend.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use magnitude_artifacts::gguf::Encoding;
use magnitude_service_contracts::models::{
    CandidateDrafter, CandidateInspectionPhase, CandidateInspectionProgress,
    CandidateInspectionProgressSink, CandidateInspectionRequest, CandidateSource, ContextChoice,
    DrafterCandidatesRequest, DrafterCategory, DrafterLineage, DrafterReference, DrafterVerdict,
    ExploreCatalog, ExploreModel, ExploreQuant, ExploreResponse, FoundSource,
    HuggingFaceArtifactSelector, HuggingFaceRepositoryId, KnownUnsupportedReason, LocalModel,
    LocalModelFile, LocalModelOrigin, LocalModelRemoval, LocalModelState, LocalModels,
    LocalModelsConfiguration, LocalModelsResponse, ModelAssessment, ModelCandidate,
    ModelCandidates, ModelDomainInvalidation, ModelId, ModelParameterization, ModelReleaseDate,
    ModelServingConfiguration, ProjectorVerdict, ServableModelBundle, ServingProfile,
    SpeculativeDraftSource, SpeculativeMethod, UnsupportedReason, VisionChoice,
};
use magnitude_service_contracts::{
    HuggingFaceRepositoryRequest, InventoryError, ModelPreviewSource,
};
use magnitude_service_models::lineage::CatalogLineage;
use magnitude_service_models::{
    CatalogBaseId, CatalogQuant, CatalogVariantId, InventoryConfig, ManagedModelStore,
    ModelDomainResolver, RecommendableModel, RecommendableModelCatalog, ReleaseCatalog,
    WeightSample, refresh_hugging_face_repository, servable_model_bundle_key_for_bundle,
};
use sha2::{Digest, Sha256};

use super::{FitChoice, ManagedModelCandidates};
use crate::assessment::assessor::ModelAssessor;
use crate::assessment::environment::AssessmentEnvironment;

// Synthetic GGUF headers ---------------------------------------------------------------------

#[derive(Clone)]
enum Meta {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    Strings(Vec<String>),
    I32s(Vec<i32>),
    U32s(Vec<u32>),
    F32s(Vec<f32>),
}

#[derive(Default)]
struct Gguf {
    metadata: Vec<(String, Meta)>,
    tensors: Vec<(String, Vec<u64>, Encoding)>,
}

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend((value.len() as u64).to_le_bytes());
    out.extend(value.as_bytes());
}

impl Gguf {
    fn set(&mut self, key: &str, value: Meta) {
        self.metadata.retain(|(name, _)| name != key);
        self.metadata.push((key.into(), value));
    }

    fn tensor(&mut self, name: &str, shape: &[u64], encoding: Encoding) {
        self.tensors.retain(|(existing, ..)| existing != name);
        self.tensors.push((name.into(), shape.to_vec(), encoding));
    }

    fn encode_all(&mut self, from: Encoding, to: Encoding) {
        for tensor in &mut self.tensors {
            if tensor.2 == from {
                tensor.2 = to;
            }
        }
    }

    /// The encoded bytes of one metadata entry: its key, value type and value.
    fn entry(key: &str, value: &Meta) -> Vec<u8> {
        fn array<T>(
            out: &mut Vec<u8>,
            element: u32,
            values: &[T],
            encode: impl Fn(&mut Vec<u8>, &T),
        ) {
            out.extend(9u32.to_le_bytes());
            out.extend(element.to_le_bytes());
            out.extend((values.len() as u64).to_le_bytes());
            for value in values {
                encode(out, value);
            }
        }
        let mut out = Vec::new();
        string(&mut out, key);
        match value {
            Meta::U32(value) => {
                out.extend(4u32.to_le_bytes());
                out.extend(value.to_le_bytes());
            }
            Meta::F32(value) => {
                out.extend(6u32.to_le_bytes());
                out.extend(value.to_le_bytes());
            }
            Meta::Bool(value) => {
                out.extend(7u32.to_le_bytes());
                out.push(u8::from(*value));
            }
            Meta::Str(value) => {
                out.extend(8u32.to_le_bytes());
                string(&mut out, value);
            }
            Meta::Strings(values) => array(&mut out, 8, values, |out, value| string(out, value)),
            Meta::I32s(values) => array(&mut out, 5, values, |out, value| {
                out.extend(value.to_le_bytes())
            }),
            Meta::U32s(values) => array(&mut out, 4, values, |out, value| {
                out.extend(value.to_le_bytes())
            }),
            Meta::F32s(values) => array(&mut out, 6, values, |out, value| {
                out.extend(value.to_le_bytes())
            }),
        }
        out
    }

    /// The header and the logical size of the file it heads.
    fn bytes(&self) -> (Vec<u8>, u64) {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            out.extend(Self::entry(key, value));
        }
        let mut offset = 0u64;
        for (name, shape, encoding) in &self.tensors {
            string(&mut out, name);
            out.extend((shape.len() as u32).to_le_bytes());
            for dimension in shape.iter().rev() {
                out.extend(dimension.to_le_bytes());
            }
            out.extend(encoding.ggml_id().to_le_bytes());
            out.extend(offset.to_le_bytes());
            let bytes =
                shape.iter().product::<u64>() / encoding.block_elements() * encoding.block_bytes();
            offset += bytes.div_ceil(32) * 32;
        }
        out.resize(out.len().div_ceil(32) * 32, 0);
        let logical = out.len() as u64 + offset;
        (out, logical)
    }
}

const HIDDEN: u64 = 2048;
const HEADS: u64 = 16;
const KV_HEADS: u64 = 8;
const WIDTH: u64 = 128;
const FEED_FORWARD: u64 = 5632;
const VOCABULARY: u64 = 32000;
const BLOCKS: u64 = 2;
const CHATML: &str = "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

fn tokens() -> Vec<String> {
    let mut tokens = (0..VOCABULARY)
        .map(|id| format!("t{id}"))
        .collect::<Vec<_>>();
    tokens[0] = "<unk>".into();
    tokens[1] = "<s>".into();
    tokens[2] = "</s>".into();
    tokens[3] = "<|im_start|>".into();
    tokens[4] = "<|im_end|>".into();
    // Byte-level BPE spells every byte (GPT-2's byte-to-character map), so the engine resolves a
    // stub target for loading as well as for assessment.
    let mut shifted = 0;
    for byte in 0..=255_u32 {
        let printable = (u32::from(b'!')..=u32::from(b'~')).contains(&byte)
            || (0xA1..=0xAC).contains(&byte)
            || (0xAE..=0xFF).contains(&byte);
        let character = if printable {
            byte
        } else {
            shifted += 1;
            255 + shifted
        };
        tokens[5 + byte as usize] = char::from_u32(character).unwrap().to_string();
    }
    tokens
}

/// A two-layer `llama` target with `general.file_type` `file_type`.
/// A local GGUF holding every byte of tensor data its header declares (zeros after `contents`),
/// as a model on disk does; a shorter file holds no weights and is never a version.
fn write_complete_bytes(path: &std::path::Path, contents: &[u8], length: u64) {
    std::fs::write(path, contents).unwrap();
    std::fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(length.max(contents.len() as u64))
        .unwrap();
}

fn llama(file_type: u32, weights: Encoding) -> Gguf {
    let mut gguf = Gguf::default();
    gguf.set("general.architecture", Meta::Str("llama".into()));
    gguf.set("general.file_type", Meta::U32(file_type));
    for (key, value) in [
        ("block_count", BLOCKS),
        ("context_length", 8192),
        ("embedding_length", HIDDEN),
        ("feed_forward_length", FEED_FORWARD),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", WIDTH),
        ("attention.value_length", WIDTH),
        ("rope.dimension_count", WIDTH),
        ("vocab_size", VOCABULARY),
    ] {
        gguf.set(&format!("llama.{key}"), Meta::U32(value as u32));
    }
    gguf.set("llama.attention.layer_norm_rms_epsilon", Meta::F32(1e-5));
    gguf.set("llama.rope.freq_base", Meta::F32(500_000.0));
    gguf.set("tokenizer.ggml.model", Meta::Str("gpt2".into()));
    gguf.set("tokenizer.ggml.pre", Meta::Str("llama-bpe".into()));
    gguf.set("tokenizer.ggml.tokens", Meta::Strings(tokens()));
    let mut kinds = vec![1; VOCABULARY as usize];
    kinds[..5].fill(3);
    gguf.set("tokenizer.ggml.token_type", Meta::I32s(kinds));
    gguf.set("tokenizer.ggml.merges", Meta::Strings(Vec::new()));
    gguf.set("tokenizer.ggml.bos_token_id", Meta::U32(1));
    gguf.set("tokenizer.ggml.eos_token_id", Meta::U32(4));
    gguf.set("tokenizer.chat_template", Meta::Str(CHATML.into()));
    let query = HEADS * WIDTH;
    let key = KV_HEADS * WIDTH;
    gguf.tensor("token_embd.weight", &[VOCABULARY, HIDDEN], Encoding::Q8_0);
    gguf.tensor("output_norm.weight", &[HIDDEN], Encoding::F32);
    gguf.tensor("output.weight", &[VOCABULARY, HIDDEN], Encoding::Q8_0);
    for block in 0..BLOCKS {
        let name = |role: &str| format!("blk.{block}.{role}.weight");
        gguf.tensor(&name("attn_norm"), &[HIDDEN], Encoding::F32);
        gguf.tensor(&name("attn_q"), &[query, HIDDEN], weights);
        gguf.tensor(&name("attn_k"), &[key, HIDDEN], weights);
        gguf.tensor(&name("attn_v"), &[key, HIDDEN], weights);
        gguf.tensor(&name("attn_output"), &[HIDDEN, query], weights);
        gguf.tensor(&name("ffn_norm"), &[HIDDEN], Encoding::F32);
        gguf.tensor(&name("ffn_gate"), &[FEED_FORWARD, HIDDEN], weights);
        gguf.tensor(&name("ffn_up"), &[FEED_FORWARD, HIDDEN], weights);
        gguf.tensor(&name("ffn_down"), &[HIDDEN, FEED_FORWARD], weights);
    }
    gguf
}

/// A one-layer DFlash drafter of width `hidden` tapping the target's first layer.
fn dflash(hidden: u64) -> Gguf {
    dflash_with_feed_forward(hidden, FEED_FORWARD)
}

/// A DFlash drafter whose layer has `feed_forward` units.
fn dflash_with_feed_forward(hidden: u64, feed_forward: u64) -> Gguf {
    let mut gguf = Gguf::default();
    gguf.set("general.architecture", Meta::Str("dflash".into()));
    for (key, value) in [
        ("block_count", 1),
        ("context_length", 4096),
        ("embedding_length", hidden),
        ("feed_forward_length", feed_forward),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", WIDTH),
        ("attention.value_length", WIDTH),
        ("block_size", 16),
    ] {
        gguf.set(&format!("dflash.{key}"), Meta::U32(value as u32));
    }
    gguf.set("dflash.attention.layer_norm_rms_epsilon", Meta::F32(1e-6));
    gguf.set("dflash.rope.freq_base", Meta::F32(1_000_000.0));
    gguf.set("dflash.target_layers", Meta::U32s(vec![1]));
    gguf.set("dflash.attention.causal", Meta::Bool(false));
    gguf.set("tokenizer.ggml.mask_token_id", Meta::U32(5));
    let query = HEADS * WIDTH;
    let key = KV_HEADS * WIDTH;
    gguf.tensor("fc.weight", &[hidden, hidden], Encoding::Q8_0);
    gguf.tensor("enc.output_norm.weight", &[hidden], Encoding::F32);
    gguf.tensor("output_norm.weight", &[hidden], Encoding::F32);
    let name = |role: &str| format!("blk.0.{role}.weight");
    gguf.tensor(&name("attn_norm"), &[hidden], Encoding::F32);
    gguf.tensor(&name("attn_q"), &[query, hidden], Encoding::Q8_0);
    gguf.tensor(&name("attn_q_norm"), &[WIDTH], Encoding::F32);
    gguf.tensor(&name("attn_k"), &[key, hidden], Encoding::Q8_0);
    gguf.tensor(&name("attn_k_norm"), &[WIDTH], Encoding::F32);
    gguf.tensor(&name("attn_v"), &[key, hidden], Encoding::Q8_0);
    gguf.tensor(&name("attn_output"), &[hidden, query], Encoding::Q8_0);
    gguf.tensor(&name("ffn_norm"), &[hidden], Encoding::F32);
    gguf.tensor(&name("ffn_gate"), &[feed_forward, hidden], Encoding::Q8_0);
    gguf.tensor(&name("ffn_up"), &[feed_forward, hidden], Encoding::Q8_0);
    gguf.tensor(&name("ffn_down"), &[hidden, feed_forward], Encoding::Q8_0);
    gguf
}

/// A DSpark drafter: a DFlash drafter with a Markov head and a confidence head.
fn dspark() -> Gguf {
    const RANK: u64 = 32;
    let mut gguf = dflash(HIDDEN);
    gguf.tensor("markov_w1.weight", &[VOCABULARY, RANK], Encoding::F32);
    gguf.tensor("markov_w2.weight", &[VOCABULARY, RANK], Encoding::F32);
    gguf.tensor("conf_proj.weight", &[HIDDEN + RANK], Encoding::F32);
    gguf.tensor("conf_proj.bias", &[1], Encoding::F32);
    gguf
}

/// A DFlash2 drafter: a DFlash drafter with convolutions around its layer and a candidate
/// selector.
fn dflash2() -> Gguf {
    const KERNEL: u64 = 4;
    const GROUP: u64 = 128;
    const RANK: u64 = 32;
    let mut gguf = dflash(HIDDEN);
    gguf.set("dflash.conv_kernel_size", Meta::U32(KERNEL as u32));
    gguf.set("dflash.conv_group_size", Meta::U32(GROUP as u32));
    gguf.set("dflash.selector_rank", Meta::U32(RANK as u32));
    gguf.set("dflash.selector_top_k", Meta::U32(4));
    for sublayer in ["attn", "ffn"] {
        gguf.tensor(
            &format!("blk.0.{sublayer}_conv_base"),
            &[2, KERNEL, HIDDEN],
            Encoding::F32,
        );
        gguf.tensor(
            &format!("blk.0.{sublayer}_conv_proj.weight"),
            &[2 * KERNEL * (HIDDEN / GROUP), HIDDEN],
            Encoding::F32,
        );
    }
    gguf.tensor("selector_hidden.weight", &[RANK, HIDDEN], Encoding::F32);
    gguf.tensor(
        "selector_predecessor.weight",
        &[VOCABULARY, RANK],
        Encoding::F32,
    );
    gguf.tensor(
        "selector_successor.weight",
        &[VOCABULARY, RANK],
        Encoding::F32,
    );
    gguf
}

fn projector() -> Gguf {
    let mut gguf = Gguf::default();
    gguf.set("general.architecture", Meta::Str("clip".into()));
    gguf.set("clip.has_vision_encoder", Meta::Bool(true));
    gguf.tensor("v.patch_embd.weight", &[64, 64], Encoding::F32);
    gguf
}

// A repository laid out as published ones are ------------------------------------------------

/// The tokenizer arrays every file of `LAYOUTS` shares, sized like a real vocabulary's relative to
/// the rest of a header: tokens, scores, token types and merges.
fn layout_tokenizer() -> Vec<(String, Meta)> {
    let tokens = (0..VOCABULARY)
        .map(|id| match id {
            0 => "<unk>".to_owned(),
            1 => "<s>".to_owned(),
            2 => "</s>".to_owned(),
            3 => "<|im_start|>".to_owned(),
            4 => "<|im_end|>".to_owned(),
            id => format!("t{id}-{:08x}", id.wrapping_mul(2_654_435_761) as u32),
        })
        .collect::<Vec<_>>();
    let mut kinds = vec![1; VOCABULARY as usize];
    kinds[..5].fill(3);
    let merges = (0..120_000_u64)
        .map(|index| format!("t{} t{}", 5 + index % 31_000, 5 + (index * 7919) % 31_000))
        .collect::<Vec<_>>();
    vec![
        ("tokenizer.ggml.tokens".to_owned(), Meta::Strings(tokens)),
        (
            "tokenizer.ggml.scores".to_owned(),
            Meta::F32s((0..VOCABULARY).map(|id| -(id as f32)).collect()),
        ),
        ("tokenizer.ggml.token_type".to_owned(), Meta::I32s(kinds)),
        ("tokenizer.ggml.merges".to_owned(), Meta::Strings(merges)),
    ]
}

/// The encoded length of the shared tokenizer arrays.
fn layout_shared_bytes() -> usize {
    layout_tokenizer()
        .iter()
        .map(|(key, value)| Gguf::entry(key, value).len())
        .sum()
}

/// `gguf` with the shared tokenizer in place of its token list, its metadata ordered as `order`
/// moves keys to the end.
fn with_layout_tokenizer(mut gguf: Gguf, padding: u32, to_end: &[&str]) -> Gguf {
    let at = gguf
        .metadata
        .iter()
        .position(|(key, _)| key == "tokenizer.ggml.tokens")
        .unwrap_or(gguf.metadata.len());
    gguf.metadata.retain(|(key, _)| {
        !matches!(
            key.as_str(),
            "tokenizer.ggml.tokens" | "tokenizer.ggml.token_type" | "tokenizer.ggml.merges"
        )
    });
    let at = at.min(gguf.metadata.len());
    gguf.metadata.splice(at..at, layout_tokenizer());
    gguf.set("tokenizer.ggml.padding_token_id", Meta::U32(padding));
    for key in to_end {
        if let Some(index) = gguf.metadata.iter().position(|(name, _)| name == key) {
            let entry = gguf.metadata.remove(index);
            gguf.metadata.push(entry);
        }
    }
    gguf
}

/// The files of `LAYOUTS`: quantizations whose metadata order, names, padding token and
/// imatrix keys differ around one shared tokenizer, one preceded by a large metadata array of its
/// own, a three-way split version, a projector, an MTP drafter whose end-of-sequence token and
/// first and last token types differ, an imatrix, and a file whose header the engine can't read.
fn layout_files() -> Vec<StubFile> {
    let mut bf16 = llama(32, Encoding::BF16);
    bf16.metadata.rotate_right(1);
    let bf16 = with_layout_tokenizer(bf16, 0, &[]);
    let mut q8 = with_layout_tokenizer(
        llama(7, Encoding::Q8_0),
        0,
        &["general.file_type", "tokenizer.chat_template"],
    );
    q8.set(
        "quantize.imatrix.file",
        Meta::Str("imatrix/imatrix.gguf".into()),
    );
    q8.set("quantize.imatrix.entries_count", Meta::U32(14));
    let mut q4 = with_layout_tokenizer(llama(15, Encoding::Q4K), 2, &["general.file_type"]);
    q4.set(
        "general.name",
        Meta::Str("Llama Layouts Abliterated Q4_K_M".into()),
    );
    let mut q2 = llama(10, Encoding::Q8_0);
    q2.encode_all(Encoding::Q8_0, Encoding::Q2K);
    q2.metadata.insert(
        2,
        (
            "prism.hadamard.sign_values".to_owned(),
            Meta::I32s((0..40_000).collect()),
        ),
    );
    let q2 = with_layout_tokenizer(q2, 0, &[]);
    let iq1 = with_layout_tokenizer(llama(29, Encoding::Q8_0), 0, &[]);
    let mut mtp = dflash(HIDDEN);
    mtp.metadata.extend(layout_tokenizer());
    if let Some((_, Meta::I32s(kinds))) = mtp
        .metadata
        .iter_mut()
        .find(|(key, _)| key == "tokenizer.ggml.token_type")
    {
        kinds[3] = 1;
        kinds[VOCABULARY as usize - 10] = 4;
    }
    mtp.set("tokenizer.ggml.eos_token_id", Meta::U32(2));
    let mut imatrix = Gguf::default();
    imatrix.set("general.type", Meta::Str("imatrix".into()));
    for block in 0..BLOCKS {
        imatrix.tensor(
            &format!("blk.{block}.ffn_up.weight.in_sum2"),
            &[HIDDEN],
            Encoding::F32,
        );
    }
    let mut files = vec![
        StubFile::new("Llama-Layouts-BF16.gguf", &bf16),
        StubFile::new("Llama-Layouts-Q8_0.gguf", &q8),
        StubFile::new("Llama-Layouts-Q4_K_M.gguf", &q4),
        StubFile::new("Llama-Layouts-Q2_K.gguf", &q2),
        StubFile::new("Llama-Layouts-IQ1_M.gguf", &iq1)
            .with_tensor_type("blk.0.ffn_up.weight", 142),
        StubFile::new("MTP/mtp-Llama-Layouts.gguf", &mtp),
        StubFile::new("mmproj-F16.gguf", &projector()),
        StubFile::new("imatrix/imatrix.gguf", &imatrix),
    ];
    let q6 = with_layout_tokenizer(llama(18, Encoding::Q8_0), 0, &[]);
    let shard_tensors = q6.tensors.len().div_ceil(3);
    for (index, tensors) in q6.tensors.chunks(shard_tensors).enumerate() {
        let mut shard = Gguf::default();
        if index == 0 {
            shard.metadata = q6
                .metadata
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
        }
        shard.set("split.no", Meta::U32(index as u32));
        shard.set("split.count", Meta::U32(3));
        shard.set("split.tensors.count", Meta::U32(q6.tensors.len() as u32));
        shard.tensors = tensors.to_vec();
        files.push(StubFile::new(
            &format!("Q6_K/Llama-Layouts-Q6_K-{:05}-of-00003.gguf", index + 1),
            &shard,
        ));
    }
    files
}

// The stub Hub -------------------------------------------------------------------------------

#[derive(Clone)]
struct StubFile {
    path: String,
    header: Vec<u8>,
    size_bytes: u64,
}

impl StubFile {
    fn new(path: &str, gguf: &Gguf) -> Self {
        let (header, size_bytes) = gguf.bytes();
        Self {
            path: path.to_owned(),
            header,
            size_bytes,
        }
    }

    /// The same file with `tensor` stored under a tensor type id the engine doesn't know, as
    /// files of since-removed ggml types (`Q4_0_4_4` is 31) are.
    fn with_tensor_type(mut self, tensor: &str, type_id: u32) -> Self {
        let mut name = (tensor.len() as u64).to_le_bytes().to_vec();
        name.extend(tensor.as_bytes());
        let start = self
            .header
            .windows(name.len())
            .position(|window| window == name)
            .expect("tensor in header")
            + name.len();
        let rank = u32::from_le_bytes(self.header[start..start + 4].try_into().unwrap()) as usize;
        let at = start + 4 + rank * 8;
        self.header[at..at + 4].copy_from_slice(&type_id.to_le_bytes());
        self
    }

    fn sha256(&self) -> String {
        let mut digest = Sha256::new();
        digest.update(&self.header);
        digest.update(self.size_bytes.to_le_bytes());
        format!("{:x}", digest.finalize())
    }
}

#[derive(Clone)]
struct StubRepository {
    commit: String,
    files: Vec<StubFile>,
    card_base_models: Vec<String>,
}

#[derive(Default)]
struct StubHub {
    repositories: BTreeMap<String, StubRepository>,
    search: Vec<serde_json::Value>,
    drafter_searches: AtomicUsize,
    header_requests: AtomicUsize,
    header_bytes: AtomicUsize,
    unreachable: AtomicBool,
}

fn commit(seed: char) -> String {
    seed.to_string().repeat(40)
}

impl StubHub {
    fn serve(self) -> (String, Arc<Self>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("hub listener");
        let endpoint = format!("http://{}", listener.local_addr().expect("hub address"));
        let hub = Arc::new(self);
        let served = Arc::clone(&hub);
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(connection) = connection else {
                    return;
                };
                let hub = Arc::clone(&served);
                std::thread::spawn(move || hub.respond(connection));
            }
        });
        (endpoint, hub)
    }

    fn respond(&self, mut connection: std::net::TcpStream) {
        let mut reader = BufReader::new(connection.try_clone().expect("stream"));
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).is_err() {
            return;
        }
        // An unreachable Hub never answers, as when its name doesn't resolve and every request
        // waits out its timeout.
        if self.unreachable.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_secs(3600));
            return;
        }
        let mut range = None;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':')
                && name.eq_ignore_ascii_case("range")
            {
                range = Some(value.trim().to_owned());
            }
        }
        let target = request_line
            .split_whitespace()
            .nth(1)
            .unwrap_or("/")
            .to_owned();
        let (path, query) = target.split_once('?').unwrap_or((&target, ""));
        let segments = path
            .trim_start_matches('/')
            .split('/')
            .map(|segment| segment.replace("%2F", "/"))
            .collect::<Vec<_>>();
        let (status, headers, body) = self.route(&segments, query, range.as_deref());
        let _ = write!(
            connection,
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\n{headers}Connection: close\r\n\r\n",
            body.len()
        );
        let _ = connection.write_all(&body);
    }

    fn route(
        &self,
        segments: &[String],
        query: &str,
        range: Option<&str>,
    ) -> (String, String, Vec<u8>) {
        let json = |value: serde_json::Value| {
            (
                "200 OK".to_owned(),
                "Content-Type: application/json\r\n".to_owned(),
                serde_json::to_vec(&value).unwrap(),
            )
        };
        let missing = || ("404 Not Found".to_owned(), String::new(), Vec::new());
        match segments {
            [api, models] if api == "api" && models == "models" => {
                if query.contains("base_model") {
                    self.drafter_searches.fetch_add(1, Ordering::SeqCst);
                    json(serde_json::Value::Array(Vec::new()))
                } else {
                    json(serde_json::Value::Array(self.search.clone()))
                }
            }
            [api, models, owner, name, revision_segment, revision]
                if api == "api" && models == "models" && revision_segment == "revision" =>
            {
                let Some(repository) = self.repositories.get(&format!("{owner}/{name}")) else {
                    return missing();
                };
                if revision != "main" && revision != &repository.commit {
                    return missing();
                }
                json(serde_json::json!({
                    "id": format!("{owner}/{name}"),
                    "sha": repository.commit,
                    "tags": ["gguf"],
                    "cardData": { "base_model": repository.card_base_models },
                    "siblings": repository.files.iter().map(|file| serde_json::json!({
                        "rfilename": file.path,
                        "size": file.size_bytes,
                        "lfs": { "sha256": file.sha256(), "size": file.size_bytes },
                    })).collect::<Vec<_>>(),
                }))
            }
            [api, models, owner, name] if api == "api" && models == "models" => {
                let Some(repository) = self.repositories.get(&format!("{owner}/{name}")) else {
                    return missing();
                };
                json(serde_json::json!({
                    "id": format!("{owner}/{name}"),
                    "baseModels": {
                        "relation": "finetune",
                        "models": repository.card_base_models.iter()
                            .map(|id| serde_json::json!({ "id": id }))
                            .collect::<Vec<_>>(),
                    },
                }))
            }
            [owner, name, resolve, revision, rest @ ..] if resolve == "resolve" => {
                let Some(repository) = self.repositories.get(&format!("{owner}/{name}")) else {
                    return missing();
                };
                let path = rest.join("/");
                let Some(file) = repository
                    .files
                    .iter()
                    .find(|file| file.path == path && revision == &repository.commit)
                else {
                    return missing();
                };
                self.header_requests.fetch_add(1, Ordering::SeqCst);
                let (start, end) = range
                    .and_then(|range| range.strip_prefix("bytes="))
                    .and_then(|range| range.split_once('-'))
                    .map(|(start, end)| {
                        (start.parse::<u64>().unwrap(), end.parse::<u64>().unwrap())
                    })
                    .unwrap_or((0, file.size_bytes - 1));
                let body = (start..=end)
                    .map(|offset| file.header.get(offset as usize).copied().unwrap_or(0))
                    .collect::<Vec<_>>();
                self.header_bytes.fetch_add(body.len(), Ordering::SeqCst);
                (
                    "206 Partial Content".to_owned(),
                    format!("Content-Range: bytes {start}-{end}/{}\r\n", file.size_bytes),
                    body,
                )
            }
            _ => missing(),
        }
    }
}

// Domain stubs -------------------------------------------------------------------------------

/// The listed custom models and the configuration that lists them.
struct StubLocal(Vec<LocalModel>, LocalModelsConfiguration);

impl LocalModels for StubLocal {
    fn configuration(&self) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        Box::pin(async { Ok(self.1.clone()) })
    }

    fn configure(
        &self,
        configuration: LocalModelsConfiguration,
    ) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        Box::pin(async move { Ok(configuration) })
    }

    fn list_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        Box::pin(async {
            Ok(LocalModelsResponse {
                revision: 1,
                reconciliation_complete: true,
                models: self.0.clone(),
                hidden: Vec::new(),
                unsupported: Vec::new(),
            })
        })
    }

    fn refresh_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        self.list_local()
    }

    fn remove_local(
        &self,
        model_id: &ModelId,
    ) -> BoxFuture<'_, Result<LocalModelRemoval, InventoryError>> {
        let model_id = model_id.clone();
        Box::pin(async move { Err(InventoryError::NotFound(model_id.as_str().to_owned())) })
    }

    fn prune_drafters(
        &self,
    ) -> BoxFuture<'_, Result<magnitude_service_contracts::models::DrafterPruning, InventoryError>>
    {
        Box::pin(async { Err(InventoryError::Unsupported("no drafters".to_owned())) })
    }

    fn watch_local(&self) -> BoxStream<'static, ModelDomainInvalidation> {
        Box::pin(futures_util::stream::empty())
    }
}

fn hf_drafter_ref(repository: &str, seed: char, path: &str) -> DrafterReference {
    DrafterReference::HuggingFace {
        repository: HuggingFaceRepositoryId::new(repository.to_owned()).unwrap(),
        commit: commit(seed),
        path: HuggingFaceArtifactSelector::new(path.to_owned()).unwrap().as_str().to_owned(),
    }
}

fn llama_test_drafter_ref() -> DrafterReference {
    hf_drafter_ref(CATALOG_DRAFT, 'b', "dflash.gguf")
}

fn qwen_drafter_ref() -> DrafterReference {
    hf_drafter_ref(QWEN_DRAFT, '2', QWEN_DRAFT_FILE)
}

fn qwen36_drafter_ref() -> DrafterReference {
    hf_drafter_ref(QWEN36_DRAFT, '8', QWEN36_DRAFT_FILE)
}

// Fixture ------------------------------------------------------------------------------------

const CATALOG_TARGET: &str = "catalog/Llama-GGUF";
const CATALOG_DRAFT: &str = "catalog/Llama-DFlash-GGUF";
const COMMUNITY: &str = "community/Llama-Finetune-GGUF";
const THIRD_PARTY: &str = "thirdparty/Llama-DFlash-GGUF";
const SPECULATIVE: &str = "community/Llama-Speculative-GGUF";
const LAYOUTS: &str = "layouts/Llama-Layouts-GGUF";
const REJECTED: &str = "community/Llama-Rejected-GGUF";
const PLAIN: &str = "community/Llama-Plain-GGUF";
const LEGACY: &str = "community/Llama-Legacy-GGUF";
const OTHER_SHAPE: &str = "other/Llama-Retokenized-GGUF";

fn repository(seed: char, files: Vec<StubFile>, base_models: &[&str]) -> StubRepository {
    StubRepository {
        commit: commit(seed),
        files,
        card_base_models: base_models.iter().map(|base| (*base).to_owned()).collect(),
    }
}

fn hub() -> StubHub {
    let q8 = llama(7, Encoding::Q8_0);
    let q4 = llama(15, Encoding::Q4K);
    // Weights the engine has no import for. Q8_1 is no file type, so its version is labelled by
    // its name.
    let mut q8_1 = llama(7, Encoding::Q8_0);
    q8_1.encode_all(Encoding::Q8_0, Encoding::Q8_1);
    q8_1.metadata.retain(|(key, _)| key != "general.file_type");
    let mut deepseek = llama(7, Encoding::Q8_0);
    deepseek.set("general.architecture", Meta::Str("deepseek4".into()));
    let mut repositories = BTreeMap::new();
    repositories.insert(
        CATALOG_TARGET.to_owned(),
        repository(
            'a',
            vec![StubFile::new("llama-Q8_0.gguf", &q8)],
            &["base/Llama"],
        ),
    );
    repositories.insert(
        CATALOG_DRAFT.to_owned(),
        repository(
            'b',
            vec![StubFile::new("dflash.gguf", &dflash(HIDDEN))],
            &["base/Llama"],
        ),
    );
    repositories.insert(
        COMMUNITY.to_owned(),
        repository(
            'c',
            vec![
                StubFile::new("llama-Q8_0.gguf", &q8),
                StubFile::new("llama-Q4_K_M.gguf", &q4),
                StubFile::new("llama-Q8_1.gguf", &q8_1),
                StubFile::new("llama-MTP-Q8_0.gguf", &q8),
                StubFile::new("dflash-draft.gguf", &dflash(HIDDEN)),
                StubFile::new("dflash-narrow.gguf", &dflash(HIDDEN / 2)),
            ],
            &["community/Llama-Finetune"],
        ),
    );
    repositories.insert(
        "community/Llama-Finetune".to_owned(),
        repository(
            'd',
            vec![StubFile::new("unused.gguf", &q8)],
            &["base/Llama"],
        ),
    );
    repositories.insert(
        "vision/Llama-Vision-GGUF".to_owned(),
        repository(
            'e',
            vec![
                StubFile::new("llama-Q8_0.gguf", &q8),
                StubFile::new("mmproj-F16.gguf", &projector()),
                StubFile::new("mmproj-F32.gguf", &{
                    let mut larger = projector();
                    larger.tensor("v.patch_embd.weight", &[128, 128], Encoding::F32);
                    larger
                }),
            ],
            &[],
        ),
    );
    repositories.insert(
        "unsloth/DeepSeek-V4-GGUF".to_owned(),
        repository(
            'f',
            vec![StubFile::new("deepseek-Q8_0.gguf", &deepseek)],
            &[],
        ),
    );
    repositories.insert(
        SPECULATIVE.to_owned(),
        repository(
            '1',
            vec![
                StubFile::new("llama-Q8_0.gguf", &q8),
                StubFile::new("drafters/dflash.gguf", &dflash(HIDDEN)),
                StubFile::new("dspark.gguf", &dspark()),
                StubFile::new("dflash2.gguf", &dflash2()),
            ],
            &["community/Llama-Finetune"],
        ),
    );
    repositories.insert(
        REJECTED.to_owned(),
        repository(
            '2',
            vec![
                StubFile::new("llama-Q8_0.gguf", &q8),
                StubFile::new("dflash-narrow.gguf", &dflash(HIDDEN / 2)),
            ],
            &["community/Llama-Finetune"],
        ),
    );
    repositories.insert(
        PLAIN.to_owned(),
        repository(
            '3',
            vec![StubFile::new("llama-Q8_0.gguf", &q8)],
            &["community/Llama-Finetune"],
        ),
    );
    repositories.insert(
        LEGACY.to_owned(),
        repository(
            '4',
            vec![
                // A newer quantization: a tensor type id and a file type the engine doesn't know.
                StubFile::new("llama-PTQ1_0.gguf", &llama(143, Encoding::Q8_0))
                    .with_tensor_type("blk.0.ffn_up.weight", 200),
                StubFile::new("llama-Q8_0.gguf", &q8),
            ],
            &[],
        ),
    );
    repositories.insert(LAYOUTS.to_owned(), repository('5', layout_files(), &[]));
    // The same architecture with another vocabulary: another shape fingerprint.
    let mut retokenized = llama(7, Encoding::Q8_0);
    let mut other_tokens = tokens();
    if let Some(last) = other_tokens.last_mut() {
        last.push_str("-other");
    }
    retokenized.set("tokenizer.ggml.tokens", Meta::Strings(other_tokens));
    repositories.insert(
        OTHER_SHAPE.to_owned(),
        repository(
            '6',
            vec![
                StubFile::new("llama-Q8_0.gguf", &retokenized),
                StubFile::new("dflash-narrow.gguf", &dflash(HIDDEN / 2)),
            ],
            &["base/Llama"],
        ),
    );
    repositories.insert(
        THIRD_PARTY.to_owned(),
        repository(
            '9',
            vec![StubFile::new("draft.gguf", &dflash(HIDDEN))],
            &["base/Llama"],
        ),
    );
    let search_result = |id: &str, seed: char, architecture: &str, base_models: &[&str]| {
        serde_json::json!({
            "id": id,
            "sha": commit(seed),
            "downloads": 10,
            "tags": ["gguf"],
            "gguf": { "architecture": architecture },
            "baseModels": {
                "relation": "quantized",
                "models": base_models.iter().map(|id| serde_json::json!({ "id": id })).collect::<Vec<_>>(),
            },
        })
    };
    StubHub {
        repositories,
        search: vec![
            search_result(CATALOG_TARGET, 'a', "llama", &["base/Llama"]),
            search_result("unsloth/DeepSeek-V4-GGUF", 'f', "deepseek4", &[]),
            search_result("vision/Llama-Vision-GGUF", 'e', "clip", &[]),
            search_result(COMMUNITY, 'c', "llama", &["community/Llama-Finetune"]),
        ],
        drafter_searches: AtomicUsize::new(0),
        header_requests: AtomicUsize::new(0),
        header_bytes: AtomicUsize::new(0),
        unreachable: AtomicBool::new(false),
    }
}

struct Fixture {
    _directory: tempfile::TempDir,
    hub: Arc<StubHub>,
    assessor: Arc<ModelAssessor>,
    models: Arc<ManagedModelStore>,
    lineage: Arc<CatalogLineage>,
    candidates: Arc<ManagedModelCandidates>,
    catalog_id: ModelId,
}

fn hugging_face_package<'a>(
    models: &'a Arc<ManagedModelStore>,
    repository: &'a str,
    path: &'a str,
) -> BoxFuture<'a, magnitude_service_contracts::models::ModelPackage> {
    Box::pin(async move {
        let snapshot = refresh_hugging_face_repository(
            models,
            HuggingFaceRepositoryRequest {
                repository: repository.to_owned(),
                revision: "main".to_owned(),
            },
        )
        .await
        .expect("stub snapshot");
        models
            .hugging_face_package(
                &ModelPreviewSource {
                    repository: repository.to_owned(),
                    revision: snapshot.commit.clone(),
                    shards: vec![PathBuf::from(path)],
                    additional_components: Vec::new(),
                },
                &snapshot,
            )
            .await
            .expect("stub package")
            .0
    })
}

pub(in crate::assessment) fn cpu_environment() -> Arc<AssessmentEnvironment> {
    let catalog = seismic::Devices::discover(&[]).expect("device catalog");
    let structure = magnitude_engine::assessment::AssessmentStructure::discover(
        &catalog,
        magnitude_executor::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        None,
        magnitude_executor::platform::ReleaseRate::of_machine(None),
        crate::assessment::environment::serving_policy(),
        magnitude_engine::options::standard_service_limits(),
    )
    .expect("the CPU backend is selectable");
    Arc::new(
        AssessmentEnvironment::new(
            Arc::new(structure),
            magnitude_engine::assessment::Measurements::Pending(
                magnitude_executor::assessment::PendingPrices::standing(
                    magnitude_executor::assessment::PointRequest::Costs(magnitude_executor::assessment::CostWalk::Required),
                ),
            ),
        )
        .expect("the CPU environment"),
    )
}

async fn fixture(custom: Vec<LocalModel>) -> Fixture {
    fixture_scanning(custom, LocalModelsConfiguration::default()).await
}

/// A fixture whose store has scanned the locations `local_models` names.
async fn fixture_scanning(
    custom: Vec<LocalModel>,
    local_models: LocalModelsConfiguration,
) -> Fixture {
    fixture_with(custom, local_models, false, BTreeMap::new()).await
}

/// A fixture whose catalog lists, before Llama Test, "Other Llama": a retokenized Llama (another
/// shape fingerprint) whose narrow DFlash drafter the engine rejects for Llama.
async fn fixture_with_other_catalog_model() -> Fixture {
    fixture_with(
        Vec::new(),
        LocalModelsConfiguration::default(),
        true,
        BTreeMap::new(),
    )
    .await
}

/// The catalog the fixtures serve: Llama Test, whose drafter is the DFlash file in its own
/// repository.
async fn llama_test_catalog(
    models: &Arc<ManagedModelStore>,
) -> (RecommendableModelCatalog, ModelId) {
    let target = hugging_face_package(models, CATALOG_TARGET, "llama-Q8_0.gguf").await;
    let draft = hugging_face_package(models, CATALOG_DRAFT, "dflash.gguf").await;
    let base = CatalogBaseId::new("llama-test").unwrap();
    let variant = CatalogVariantId::new("gguf:q8").unwrap();
    let catalog = RecommendableModelCatalog {
        models: vec![RecommendableModel {
            model_id: base.clone(),
            variant_id: variant.clone(),
            configuration: ModelServingConfiguration {
                bundle: ServableModelBundle::SpeculativeDecoding {
                    target,
                    draft_source: SpeculativeDraftSource::Separate { draft },
                    method: SpeculativeMethod::DFlash,
                    vision: VisionChoice::Auto,
                },
                profile: ServingProfile {
                    context_length: 8192,
                },
                image_tokens: None,
            },
            display_name: "Llama Test".to_owned(),
            variant_label: "Q8".to_owned(),
            description: "A test model".to_owned(),
            release_date: ModelReleaseDate::new("2026-01-01").unwrap(),
            license: "apache-2.0".to_owned(),
            parameterization: ModelParameterization::Dense {
                total_parameters: 1,
            },
            developer: magnitude_service_contracts::models::ModelDeveloper {
                lab: magnitude_service_contracts::models::LabId("alibaba".to_owned()),
                name: "Alibaba".to_owned(),
                country: "CN".to_owned(),
            },
            intelligence: 1,
            quant: CatalogQuant {
                repository: "publisher/model-GGUF".to_owned(),
                name: "Q4_K_M".to_owned(),
            },
            quantization_aware: false,
        }],
        diagnostics: Vec::new(),
    };
    (catalog, llama_test_id())
}

async fn fixture_with(
    custom: Vec<LocalModel>,
    local_models: LocalModelsConfiguration,
    other_catalog_model: bool,
    extra_repositories: BTreeMap<String, StubRepository>,
) -> Fixture {
    fixture_from(
        custom,
        local_models,
        other_catalog_model,
        extra_repositories,
        false,
        cpu_environment(),
    )
    .await
}

/// A fixture over every option: with `qwen`, the hub also serves the real Qwen repositories and
/// the catalog also lists Qwen3.5 4B, Qwen3.6 35B-A3B and Qwen3.8 27B with their drafters.
fn fixture_from(
    custom: Vec<LocalModel>,
    local_models: LocalModelsConfiguration,
    other_catalog_model: bool,
    extra_repositories: BTreeMap<String, StubRepository>,
    qwen: bool,
    environment: Arc<AssessmentEnvironment>,
) -> BoxFuture<'static, Fixture> {
    Box::pin(async move {
        let mut stub = hub();
        stub.repositories.extend(extra_repositories);
        if qwen {
            stub.repositories.extend(qwen_repositories());
            stub.repositories.extend(qwen_generation_repositories());
        }
        let (endpoint, hub) = stub.serve();
        let directory = tempfile::tempdir().expect("temporary directory");
        let mut config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("inventory config");
        config.hub_endpoint = Some(endpoint);
        config.local_models = local_models.clone();
        config.architectures = super::engine_architectures();
        let models = Arc::new(ManagedModelStore::open(config, std::sync::Arc::new(|_| Ok::<u64, std::convert::Infallible>(u64::MAX))).await.expect("model store"));
        models
            .ensure_model_inventory()
            .await
            .expect("location scan");
        let (catalog, catalog_id) = llama_test_catalog(&models).await;
        let mut catalog = catalog;
        if other_catalog_model {
            let mut other = catalog.models[0].clone();
            other.model_id =
                CatalogBaseId::new("other-llama").unwrap();
            other.display_name = "Other Llama".to_owned();
            other.configuration.bundle = ServableModelBundle::SpeculativeDecoding {
                target: hugging_face_package(&models, OTHER_SHAPE, "llama-Q8_0.gguf").await,
                draft_source: SpeculativeDraftSource::Separate {
                    draft: hugging_face_package(&models, OTHER_SHAPE, "dflash-narrow.gguf").await,
                },
                method: SpeculativeMethod::DFlash,
                vision: VisionChoice::Auto,
            };
            catalog.models.insert(0, other);
        }
        if qwen {
            catalog.models.push(qwen_catalog_model(&models).await);
            catalog.models.push(qwen36_catalog_model(&models).await);
            catalog.models.push(qwen38_catalog_model(&models).await);
        }
        let lineage = CatalogLineage::new(Arc::clone(&models), catalog.clone());
        let resolver = ModelDomainResolver::new(Arc::clone(&models), catalog.clone());
        let weight_samples = qwen_generation_weight_samples(&catalog);
        let assessor = Arc::new(ModelAssessor::new(
            Arc::clone(&models),
            resolver,
            Arc::new(
                ReleaseCatalog::without_material(catalog)
                    .expect("release catalog")
                    .with_target_weight_samples(weight_samples),
            ),
            environment,
        ));
        let candidates = ManagedModelCandidates::new(
            Arc::clone(&assessor),
            Arc::clone(&lineage),
            super::engine_architectures(),
            Arc::new(StubLocal(custom, local_models)),
            crate::assessment::HostDevice::new(&crate::device_lock::DeviceLock::default(), false),
        );
        Fixture {
            _directory: directory,
            hub,
            assessor,
            models,
            lineage,
            candidates,
            catalog_id,
        }
    })
}

/// A real file's weight sample, from the assessment fixtures.
fn weight_sample(name: &str) -> WeightSample {
    let path = fixtures_root().join(format!("weight-samples/{name}.json"));
    WeightSample::decode(&std::fs::read(path).expect("weight sample fixture"))
        .expect("weight sample")
}

/// The weight samples the release bundle carries for the real Qwen catalog targets listed.
fn qwen_generation_weight_samples(
    catalog: &RecommendableModelCatalog,
) -> BTreeMap<magnitude_service_models::ServableModelBundleKey, WeightSample> {
    catalog
        .models
        .iter()
        .filter_map(|model| {
            let name = match model.model_id.as_str() {
                "qwen3.6-35b-a3b" => "Qwen3.6-35B-A3B-UD-Q4_K_XL",
                "qwen3.8-27b" => "Qwen3.8-27B-UD-Q4_K_XL",
                _ => return None,
            };
            Some((
                servable_model_bundle_key_for_bundle(&model.configuration.bundle),
                weight_sample(name),
            ))
        })
        .collect()
}

/// A model store with nothing in it, for what reads local files through its caches.
pub(super) async fn bare_store() -> (tempfile::TempDir, Arc<ManagedModelStore>) {
    let directory = tempfile::tempdir().expect("temporary directory");
    let config = InventoryConfig::with_roots(
        directory.path().join("models"),
        directory.path().join("cache"),
    )
    .expect("inventory config");
    let store = Arc::new(ManagedModelStore::open(config, std::sync::Arc::new(|_| Ok::<u64, std::convert::Infallible>(u64::MAX))).await.expect("model store"));
    (directory, store)
}

fn hugging_face_candidate(repository: &str, seed: char, target: &str) -> ModelCandidate {
    ModelCandidate {
        source: CandidateSource::HuggingFace {
            repository: HuggingFaceRepositoryId::new(repository.to_owned()).unwrap(),
            commit: commit(seed),
        },
        target: vec![target.to_owned()],
        projector: None,
        drafter: None,
        context: ContextChoice::Auto,
    }
}

fn version<'a>(
    inspection: &'a magnitude_service_contracts::models::CandidateInspection,
    file: &str,
) -> &'a magnitude_service_contracts::models::CandidateVersion {
    inspection
        .versions
        .iter()
        .find(|version| version.files.iter().any(|candidate| candidate.path == file))
        .unwrap_or_else(|| panic!("no version for {file}"))
}

// Tests --------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn inspection_groups_versions_and_preserves_presentation_and_engine_verdicts() {
    let on_disk = ModelId::hugging_face(
        &HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
        &magnitude_service_contracts::models::HuggingFaceArtifactSelector::new(
            "llama-Q8_0.gguf".to_owned(),
        )
        .unwrap(),
    );
    let q8_size = llama(7, Encoding::Q8_0).bytes().1;
    // Found with a projector beside it, as an Ollama `hf.co/…` pull is: the version is still the
    // same bytes, so it is already on this computer.
    let mut found = custom_model(on_disk.clone(), q8_size + 1_000);
    found.files[0].size_bytes = q8_size;
    found.projector = Some(LocalModelFile {
        path: PathBuf::from("/found/mmproj.gguf"),
        size_bytes: 1_000,
    });
    let fixture = fixture(vec![found]).await;
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
            revision: "main".to_owned(),
        })
        .await
        .expect("inspection");

    assert_eq!(inspection.display_name, "Llama Finetune");
    assert_eq!(inspection.variant_of, Some(fixture.catalog_id.clone()));
    let CandidateSource::HuggingFace { commit, .. } = &inspection.source else {
        panic!("the inspected Hub commit is pinned");
    };
    for version in &inspection.versions {
        let cached = fixture.models.derived_cache()
            .read_model_presentation(&version.model_id, commit)
            .expect("inspection remembers every exact version before returning");
        assert_eq!(cached.display_name, inspection.display_name);
        assert_eq!(cached.variant_label, version.label);
        assert_eq!(cached.variant_of, Some(fixture.catalog_id.clone()));
    }
    assert!(inspection.unsupported_architecture.is_none());
    assert_eq!(
        inspection.versions.len(),
        4,
        "drafter companions are excluded and the MTP-named target is kept"
    );
    assert!(matches!(
        version(&inspection, "llama-Q8_0.gguf").assessment,
        Some(ModelAssessment::Fits { .. })
    ));
    assert!(matches!(
        version(&inspection, "llama-MTP-Q8_0.gguf").assessment,
        Some(ModelAssessment::Fits { .. })
    ));
    let Some(ModelAssessment::Unsupported { reasons, .. }) =
        &version(&inspection, "llama-Q8_1.gguf").assessment
    else {
        panic!("Q8_1 weights are unsupported");
    };
    assert!(matches!(
        reasons.as_slice(),
        [UnsupportedReason::Known(KnownUnsupportedReason::WeightTypes { types })] if types[0].ggml_type == "Q8_1"
    ));
    let recommended = inspection
        .versions
        .iter()
        .filter(|version| version.recommended)
        .map(|version| version.files[0].path.as_str())
        .collect::<Vec<_>>();
    assert_eq!(recommended, ["llama-Q4_K_M.gguf"]);
    let drafter = |file: &str| match &version(&inspection, file).assessment {
        Some(ModelAssessment::Fits { drafter, .. }) => drafter.clone(),
        other => panic!("{file} fits: {other:?}"),
    };
    assert!(
        matches!(drafter("llama-Q4_K_M.gguf"), DrafterVerdict::Bound { .. }),
        "the recommended version is composed with its preselected drafter, as it installs"
    );
    assert!(
        matches!(drafter("llama-Q8_0.gguf"), DrafterVerdict::Bound { .. }),
        "other fitting versions sharing the recommended model's fingerprint are composed with the same preselected drafter for like-for-like speed comparison"
    );
    assert_eq!(version(&inspection, "llama-Q4_K_M.gguf").label, "Q4_K_M");
    assert_eq!(
        version(&inspection, "llama-Q8_0.gguf").on_this_computer,
        Some(on_disk.clone())
    );
    assert_eq!(
        version(&inspection, "llama-Q4_K_M.gguf").on_this_computer,
        None
    );
    assert_eq!(version(&inspection, "llama-Q8_0.gguf").model_id, on_disk);
    assert_eq!(
        version(&inspection, "llama-Q4_K_M.gguf").model_id.as_str(),
        format!("hf:{COMMUNITY}/llama-Q4_K_M.gguf")
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failed_presentation_cache_write_does_not_republish_the_same_miss() {
    let fixture = fixture(Vec::new()).await;
    let blocked = fixture._directory.path().join("cache/indexes/inspections/candidate-presentation");
    std::fs::create_dir_all(blocked.parent().unwrap()).unwrap();
    std::fs::write(&blocked, b"not a directory").unwrap();
    let id = format!("hf:{COMMUNITY}/llama-Q4_K_M.gguf").parse().unwrap();
    assert!(!fixture.candidates.remember_presentation(&id, &commit('c'), magnitude_service_models::CachedModelPresentation {
        display_name: "Llama Finetune".to_owned(),
        variant_label: "Q4_K_M".to_owned(),
        variant_of: Some(fixture.catalog_id.clone()),
        license: None,
    }));
}

#[tokio::test(flavor = "multi_thread")]
async fn pending_presentation_is_restored_from_cached_headers_without_weights_or_hub() {
    let fixture = fixture(Vec::new()).await;
    let inspection = fixture.candidates.inspect(CandidateInspectionRequest::HuggingFace {
        repository: HuggingFaceRepositoryId::new(COMMUNITY).unwrap(),
        revision: "main".to_owned(),
    }).await.unwrap();
    let CandidateSource::HuggingFace { repository, commit } = &inspection.source else {
        panic!("Hub inspection");
    };
    let version = version(&inspection, "llama-Q4_K_M.gguf");
    let remembered = fixture.models.derived_cache().read_model_presentation(&version.model_id, commit)
        .expect("inspection preserves its presentation before the target is added");
    assert_eq!(remembered.display_name, inspection.display_name);
    assert_eq!(remembered.variant_label, version.label);
    assert_eq!(remembered.variant_of, Some(fixture.catalog_id.clone()));
    // An invalid derived entry is a cache miss, just like eviction or an older installation.
    fixture.models.derived_cache().write_model_presentation(&version.model_id, commit, &magnitude_service_models::CachedModelPresentation {
        display_name: String::new(),
        variant_label: version.label.clone(),
        variant_of: None,
        license: None,
    });
    let mut pending = custom_model(version.model_id.clone(), 0);
    pending.origin = LocalModelOrigin::Added { repository: repository.clone(), commit: commit.clone() };
    pending.state = LocalModelState::NotInstalled;
    assert!(fixture.candidates.restore_pending_presentation(&pending, super::Reach::Local).await.unwrap());
    let restored = fixture.models.derived_cache().read_model_presentation(&version.model_id, commit).unwrap();
    assert_eq!(restored.display_name, inspection.display_name);
    assert_eq!(restored.variant_label, version.label);
    assert_eq!(restored.variant_of, Some(fixture.catalog_id.clone()));
}

/// An inspection reports, in order: every header read, counted from none to all; each version
/// check with the rows it returns; then the recommended version's drafter checks. Each version's
/// verdict appears as soon as it is checked, and the rows end as the inspection's versions.
#[tokio::test(flavor = "multi_thread")]
async fn inspection_reports_its_progress_in_order_with_counts_and_each_verdict() {
    let fixture = fixture(Vec::new()).await;
    let reported = Arc::new(std::sync::Mutex::new(Vec::<CandidateInspectionProgress>::new()));
    let sink = {
        let reported = Arc::clone(&reported);
        CandidateInspectionProgressSink::new(move |progress| {
            reported.lock().unwrap().push(progress);
        })
    };
    let inspection = fixture
        .candidates
        .inspect_with_progress(
            CandidateInspectionRequest::HuggingFace {
                repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
                revision: "main".to_owned(),
            },
            sink,
        )
        .await
        .expect("inspection");
    let reported = reported.lock().unwrap().clone();
    let phase_rank = |progress: &CandidateInspectionProgress| match progress.phase {
        CandidateInspectionPhase::ReadingHeaders { .. } => 0,
        CandidateInspectionPhase::CheckingVersions { .. } => 1,
        CandidateInspectionPhase::CheckingDrafters { .. } => 2,
    };
    assert!(
        reported.windows(2).all(|pair| phase_rank(&pair[0]) <= phase_rank(&pair[1])),
        "phases never go back: {reported:#?}"
    );

    let headers = reported
        .iter()
        .filter_map(|progress| match progress.phase {
            CandidateInspectionPhase::ReadingHeaders { completed, total } => Some((completed, total)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let total = headers[0].1;
    assert!(total >= 4, "every GGUF of the repository has a header: {headers:?}");
    assert_eq!(
        headers,
        (0..=total).map(|completed| (completed, total)).collect::<Vec<_>>(),
        "each header read counts once"
    );
    assert!(
        reported[0].versions.iter().all(|row| row.assessment.is_none()),
        "files are named before any is checked"
    );

    let versions = reported
        .iter()
        .filter(|progress| matches!(progress.phase, CandidateInspectionPhase::CheckingVersions { .. }))
        .collect::<Vec<_>>();
    assert_eq!(versions.len(), inspection.versions.len() + 1);
    for (step, progress) in versions.iter().enumerate() {
        assert_eq!(
            progress.phase,
            CandidateInspectionPhase::CheckingVersions {
                completed: u32::try_from(step).unwrap(),
                total: u32::try_from(inspection.versions.len()).unwrap(),
            }
        );
        assert_eq!(
            progress.versions.iter().filter(|row| row.assessment.is_some()).count(),
            step,
            "one more verdict with each check"
        );
        assert_eq!(
            progress
                .versions
                .iter()
                .map(|row| (row.label.as_str(), row.size_bytes))
                .collect::<Vec<_>>(),
            inspection
                .versions
                .iter()
                .map(|version| (version.label.as_str(), version.size_bytes))
                .collect::<Vec<_>>(),
            "the rows are the versions the inspection returns"
        );
    }

    let drafters = reported
        .iter()
        .filter_map(|progress| match &progress.phase {
            CandidateInspectionPhase::CheckingDrafters { version, completed, total } => {
                Some((version.as_str(), *completed, *total))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(drafters.iter().all(|(version, completed, total)| *version == "Q4_K_M" && completed <= total));
    let (_, completed, total) = drafters.last().copied().expect("drafter checks are reported");
    assert!(total >= 1);
    assert_eq!(completed, total, "every planned drafter check finishes");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_local_file_is_identified_by_its_header_digest_unless_a_listed_model_has_it() {
    let folder = tempfile::tempdir().expect("model folder");
    let (header, length) = llama(7, Encoding::Q8_0).bytes();
    let path = folder.path().join("model.gguf");
    write_complete_bytes(&path, &header, length);
    let request = || CandidateInspectionRequest::Local { path: path.clone() };

    let unlisted = fixture(Vec::new()).await;
    let inspection = unlisted
        .candidates
        .inspect(request())
        .await
        .expect("inspection");
    let version = &inspection.versions[0];
    assert_eq!(version.model_id.as_str(), local_id(&path).as_str());
    assert_eq!(version.on_this_computer, None);

    let found = ModelId::hugging_face(
        &HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
        &magnitude_service_contracts::models::HuggingFaceArtifactSelector::new(
            "model.gguf".to_owned(),
        )
        .unwrap(),
    );
    let mut listed = custom_model(found.clone(), 0);
    listed.files = vec![LocalModelFile {
        path: path.clone(),
        size_bytes: 0,
    }];
    let listed = fixture(vec![listed]).await;
    let inspection = listed
        .candidates
        .inspect(request())
        .await
        .expect("inspection");
    let version = &inspection.versions[0];
    assert_eq!(version.model_id, found);
    assert_eq!(version.on_this_computer, Some(found));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_copy_of_a_listed_model_elsewhere_is_already_on_this_computer_as_that_model() {
    let folder = tempfile::tempdir().expect("model folders");
    let (bytes, length) = llama(7, Encoding::Q8_0).bytes();
    let found_path = folder
        .path()
        .join("lmstudio/community/Llama-GGUF/llama-Q8_0.gguf");
    let copy = folder.path().join("Downloads/llama-copy.gguf");
    for path in [&found_path, &copy] {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        write_complete_bytes(path, &bytes, length);
    }
    let found = local_id(&found_path);
    let mut listed = custom_model(found.clone(), length);
    listed.files[0].path = found_path;
    let fixture = fixture(vec![listed]).await;

    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::Local { path: copy.clone() })
        .await
        .expect("inspection");

    assert_eq!(
        inspection.versions[0]
            .on_this_computer
            .as_ref()
            .map(ModelId::as_str),
        Some(found.as_str()),
        "the same bytes at another path are the model already listed"
    );
    assert_eq!(
        inspection.versions[0].model_id.as_str(),
        local_id(&copy).as_str(),
        "the copy itself has the local: ID of its bytes, the listed model's, so it is one more location"
    );
}

/// The `local:` ID of a single-file model, from its content digest and header.
fn local_id(path: &std::path::Path) -> ModelId {
    let header = magnitude_service_models::gguf::inspect(path).unwrap();
    magnitude_service_models::gguf::local_model_id(
        &magnitude_service_models::candidate_files::local_model_digest(&[path.to_path_buf()])
            .unwrap(),
        header.name.as_deref(),
        header.architecture.as_deref(),
        header.file_type.as_deref(),
    )
    .unwrap()
}

/// Two files with the same header but different weights are two models: a file listed as one is
/// already on this computer as that model, never as its same-header twin listed before it, and
/// an unlisted file with a listed twin's header is not on this computer at all.
#[tokio::test(flavor = "multi_thread")]
async fn a_same_header_twin_with_other_weights_is_not_already_on_this_computer() {
    let folder = tempfile::tempdir().expect("model folders");
    let (mut bytes, length) = llama(7, Encoding::Q8_0).bytes();
    bytes.resize(bytes.len() + 8192, 0);
    let mut altered_bytes = bytes.clone();
    *altered_bytes.last_mut().unwrap() ^= 0xff;
    let twin = folder.path().join("B2/moved.gguf");
    let altered = folder.path().join("B/renamed-altered.gguf");
    for (path, contents) in [(&twin, &bytes), (&altered, &altered_bytes)] {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        write_complete_bytes(path, contents, length);
    }
    let digests = |path: &PathBuf| {
        (
            magnitude_service_models::candidate_files::local_header_digest(path).unwrap(),
            magnitude_service_models::candidate_files::local_model_digest(&[path.clone()])
                .unwrap(),
        )
    };
    let (twin_header, twin_digest) = digests(&twin);
    let (altered_header, altered_digest) = digests(&altered);
    assert_eq!(twin_header, altered_header);
    assert_ne!(twin_digest, altered_digest);
    let id = |digest: &str| {
        magnitude_service_models::gguf::local_model_id(digest, None, None, None).unwrap()
    };
    let listed = |digest: &str, path: &PathBuf| {
        let mut model = custom_model(id(digest), bytes.len() as u64);
        model.files[0].path = path.clone();
        model
    };
    let request = || CandidateInspectionRequest::Local {
        path: altered.clone(),
    };

    let both = fixture(vec![
        listed(&twin_digest, &twin),
        listed(&altered_digest, &altered),
    ])
    .await;
    let inspection = both.candidates.inspect(request()).await.expect("inspection");
    assert_eq!(
        inspection.versions[0].on_this_computer.as_ref().map(ModelId::as_str),
        Some(id(&altered_digest).as_str())
    );

    let twin_only = fixture(vec![listed(&twin_digest, &twin)]).await;
    let inspection = twin_only
        .candidates
        .inspect(request())
        .await
        .expect("inspection");
    assert_eq!(inspection.versions[0].on_this_computer, None);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drafter_already_in_another_apps_folder_is_on_this_computer() {
    let fixture = fixture(Vec::new()).await;
    let candidates = candidate_drafters(&fixture, PLAIN, '3').await;
    assert!(!candidates[0].on_this_computer, "{candidates:#?}");

    let lm_studio = tempfile::tempdir().expect("LM Studio folder");
    let copy = lm_studio
        .path()
        .join("someone/Mirror-GGUF/renamed-dflash.gguf");
    std::fs::create_dir_all(copy.parent().unwrap()).unwrap();
    let (header, length) = dflash(HIDDEN).bytes();
    std::fs::write(&copy, header).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&copy)
        .unwrap()
        .set_len(length)
        .unwrap();
    let fixture = fixture_scanning(
        Vec::new(),
        LocalModelsConfiguration {
            roots: vec![magnitude_service_contracts::models::ModelRoot {
                kind: magnitude_service_contracts::models::ModelRootKind::LmStudio,
                path: lm_studio.path().to_path_buf(),
                enabled: true,
            }],
            ..LocalModelsConfiguration::default()
        },
    )
    .await;

    let catalog = candidate_drafters(&fixture, PLAIN, '3').await;
    assert_eq!(catalog[0].category, DrafterCategory::CuratedDrafter);
    assert!(
        catalog[0].on_this_computer,
        "the catalog drafter's bytes in LM Studio are used where they are"
    );
    let own = candidate_drafters(&fixture, COMMUNITY, 'c').await;
    assert_eq!(hugging_face_path(&own[0]), "dflash-draft.gguf");
    assert!(
        own[0].on_this_computer,
        "a repository drafter's bytes elsewhere count too"
    );
    assert!(!own[1].on_this_computer, "a different drafter is not");

    use magnitude_service_models::CustomModelEnrichment as _;
    let header_digest =
        magnitude_service_models::candidate_files::local_header_digest(&copy).unwrap();
    let known = fixture
        .candidates
        .enrichment
        .drafter_content(&llama_test_drafter_ref())
        .expect("the catalog drafter's bytes are known to the projection");
    assert_eq!(known.header_digest, Some(header_digest));
    assert_eq!(known.size_bytes, std::fs::metadata(&copy).unwrap().len());
}

/// A tensor type id the engine doesn't know (a quantization newer than it, as PTQ1_0 is) is an
/// unsupported weight type, named by its id, never a damaged file; the header's metadata still gives
/// the shape, so the candidate is still a variant of its catalog model.
#[tokio::test(flavor = "multi_thread")]
async fn an_unknown_tensor_type_is_an_unsupported_weight_type_and_keeps_the_variant() {
    let fixture = fixture(Vec::new()).await;
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(LEGACY.to_owned()).unwrap(),
            revision: "main".to_owned(),
        })
        .await
        .expect("a file of an unknown weight type never fails the repository");

    assert_eq!(inspection.versions.len(), 2);
    assert_eq!(inspection.unsupported_architecture, None);
    assert_eq!(inspection.variant_of.as_ref(), Some(&fixture.catalog_id));
    let newer = version(&inspection, "llama-PTQ1_0.gguf");
    let Some(ModelAssessment::Unsupported { reasons, detail, .. }) = &newer.assessment else {
        panic!("the file is unsupported: {:?}", newer.assessment);
    };
    assert_eq!(
        reasons,
        &[UnsupportedReason::Known(KnownUnsupportedReason::WeightTypes {
            types: vec![magnitude_service_contracts::models::WeightTypeCount {
                ggml_type: "type 200".to_owned(),
                tensor_count: 1,
            }]
        })]
    );
    assert!(detail.contains("unknown GGUF tensor types 200"), "{detail}");
    assert_eq!(
        newer.model_id.as_str(),
        format!("hf:{LEGACY}/llama-PTQ1_0.gguf")
    );
    assert!(matches!(
        version(&inspection, "llama-Q8_0.gguf").assessment,
        Some(ModelAssessment::Fits { .. })
    ));
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_symlinked_local_file_is_inspected_through_its_link_under_its_own_name() {
    let folder = tempfile::tempdir().expect("model folder");
    let (header, length) = llama(7, Encoding::Q8_0).bytes();
    let blob = folder.path().join("blobs/0123abcd");
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    write_complete_bytes(&blob, &header, length);
    let snapshot = folder.path().join("snapshots/commit");
    std::fs::create_dir_all(&snapshot).unwrap();
    let link = snapshot.join("model-Q8_0.gguf");
    std::os::unix::fs::symlink("../../blobs/0123abcd", &link).unwrap();
    let blob_id = local_id(&blob);
    let fixture = fixture(Vec::new()).await;

    for request in [link.clone(), snapshot.clone()] {
        let inspection = fixture
            .candidates
            .inspect(CandidateInspectionRequest::Local { path: request })
            .await
            .expect("a symlinked file inspects like the file it links to");
        assert_eq!(inspection.versions.len(), 1);
        let version = &inspection.versions[0];
        assert_eq!(version.files[0].path, "model-Q8_0.gguf");
        assert_eq!(version.model_id.as_str(), blob_id.as_str());
        assert!(version.assessment.is_some());
    }
}

fn custom_model(model_id: ModelId, size_bytes: u64) -> LocalModel {
    LocalModel {
        model_id,
        origin: LocalModelOrigin::Found {
            source: magnitude_service_contracts::models::FoundSource::HuggingFaceCache,
        },
        display_name: "Found".to_owned(),
        variant_label: None,
        variant_of: None,
        developer: None,
        files: vec![LocalModelFile {
            path: PathBuf::from("/found/model.gguf"),
            size_bytes,
        }],
        size_bytes,
        projector: None,
        drafter: None,
        drafter_pending: false,
        drafter_withheld: false,
        drafter_withheld_reason: None,
        recommended_drafter: None,
        legacy_aliases: Vec::new(),
        license: None,
        profile: ServingProfile {
            context_length: 8192,
        },
        context_choice: ContextChoice::Auto,
        vision_choice: VisionChoice::Auto,
        update_commit: None,
        state: LocalModelState::Unavailable {
            installation:
                magnitude_service_contracts::models::ResolvedModelInstallation::Resolved {
                    installed_bytes: size_bytes,
                    primary_path: PathBuf::from("/found/model.gguf"),
                    ownership:
                        magnitude_service_contracts::models::ModelInstallationOwnership::External,
                },
            failure: magnitude_service_contracts::models::ModelFailure {
                code: "test".to_owned(),
                message: "test".to_owned(),
                retryable: false,
            },
        },
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn inspection_selects_the_smallest_projector_and_explains_unknown_architectures() {
    let fixture = fixture(Vec::new()).await;
    let vision = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new("vision/Llama-Vision-GGUF".to_owned())
                .unwrap(),
            revision: "main".to_owned(),
        })
        .await
        .expect("vision inspection");
    assert_eq!(vision.versions.len(), 1);
    assert_eq!(
        vision
            .projector
            .as_ref()
            .map(|projector| projector.path.as_str()),
        Some("mmproj-F16.gguf")
    );
    // QA (Linux CUDA, round 4): a projector the target's family can't bind (llama is text-only,
    // as Nemotron-H is for Nemotron 3.5 VL repositories) leaves the text model assessed without
    // it, the projector rejected with a mismatch, never an unreadable or unsupported version.
    match &vision.versions[0].assessment {
        Some(
            ModelAssessment::Fits { projector, .. } | ModelAssessment::DoesNotFit { projector, .. },
        ) => assert!(
            matches!(
                projector,
                ProjectorVerdict::Rejected { reasons, .. }
                    if matches!(
                        reasons.as_slice(),
                        [UnsupportedReason::Known(KnownUnsupportedReason::TargetMismatch { detail })]
                            if detail.contains("no vision projector")
                    )
            ),
            "{projector:?}"
        ),
        other => panic!("the text model is assessed without its projector: {other:?}"),
    }

    let deepseek = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new("unsloth/DeepSeek-V4-GGUF".to_owned())
                .unwrap(),
            revision: "main".to_owned(),
        })
        .await
        .expect("unsupported inspection");
    assert_eq!(
        deepseek.unsupported_architecture,
        Some(vec![UnsupportedReason::Known(
            KnownUnsupportedReason::Architecture {
                architecture: "deepseek4".to_owned()
            }
        )])
    );
    assert!(
        deepseek.versions.iter().all(|version| matches!(
            &version.assessment,
            Some(ModelAssessment::Unsupported { reasons, .. })
                if reasons.contains(&UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                    architecture: "deepseek4".to_owned()
                }))
        )),
        "each version carries the engine's own reasons: {:?}",
        deepseek.versions
    );
}

/// A file whose header names no architecture (a bare tensor container, as diffusion GGUFs are)
/// is unreadable, never an architecture without a name, so the client can decode it.
#[tokio::test(flavor = "multi_thread")]
async fn a_file_naming_no_architecture_is_unreadable_never_an_empty_architecture() {
    let image = Gguf {
        metadata: Vec::new(),
        tensors: vec![("img_in.weight".to_owned(), vec![64, 64], Encoding::Q8_0)],
    };
    let fixture = fixture_with(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::from([(
            "someone/Image-GGUF".to_owned(),
            repository('8', vec![StubFile::new("image-Q8_0.gguf", &image)], &[]),
        )]),
    )
    .await;
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new("someone/Image-GGUF".to_owned()).unwrap(),
            revision: "main".to_owned(),
        })
        .await
        .expect("inspection");
    let unreadable = UnsupportedReason::Known(KnownUnsupportedReason::Unreadable);
    assert_eq!(inspection.unsupported_architecture, Some(vec![unreadable.clone()]));
    assert!(
        inspection.versions.iter().all(|version| matches!(
            &version.assessment,
            Some(ModelAssessment::Unsupported { reasons, .. })
                if reasons.contains(&unreadable)
                    && !reasons.iter().any(|reason| matches!(
                        reason,
                        UnsupportedReason::Known(KnownUnsupportedReason::Architecture { .. })
                    ))
        )),
        "{:?}",
        inspection.versions
    );
}

/// The drafters offered for a Hugging Face candidate, with no explicit reference.
async fn candidate_drafters(
    fixture: &Fixture,
    repository: &str,
    seed: char,
) -> Vec<magnitude_service_contracts::models::DrafterCandidate> {
    fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: hugging_face_candidate(repository, seed, "llama-Q8_0.gguf"),
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates
}

fn preselected(
    candidates: &[magnitude_service_contracts::models::DrafterCandidate],
) -> &magnitude_service_contracts::models::DrafterCandidate {
    candidates
        .iter()
        .find(|candidate| candidate.automatic)
        .expect("an automatic drafter")
}

fn hugging_face_path(candidate: &magnitude_service_contracts::models::DrafterCandidate) -> &str {
    match &candidate.reference {
        DrafterReference::HuggingFace { path, .. } => path,
        other => panic!("not a Hugging Face drafter: {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drafter_in_the_model_repository_precedes_the_catalog_drafter() {
    let fixture = fixture(Vec::new()).await;
    let response = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: hugging_face_candidate(COMMUNITY, 'c', "llama-Q8_0.gguf"),
            other: Some(format!("{THIRD_PARTY}:draft.gguf")),
        })
        .await
        .expect("drafter candidates");
    let candidates = response.candidates;
    let categories = candidates
        .iter()
        .map(|candidate| candidate.category)
        .collect::<Vec<_>>();
    assert_eq!(
        categories,
        [
            DrafterCategory::NextToModel,
            DrafterCategory::NextToModel,
            DrafterCategory::CuratedDrafter,
            DrafterCategory::Other,
        ],
        "{candidates:#?}"
    );
    let own = &candidates[0];
    assert_eq!(hugging_face_path(own), "dflash-draft.gguf");
    assert_eq!(own.label, "In this repository");
    assert!(matches!(
        own.verdict,
        DrafterVerdict::Bound {
            method: SpeculativeMethod::DFlash,
            ..
        }
    ));
    assert_eq!(preselected(&candidates), own);
    let narrow = &candidates[1];
    assert_eq!(
        hugging_face_path(narrow),
        "dflash-narrow.gguf",
        "a rejected drafter follows the bound ones, though it is the smaller download"
    );
    assert!(matches!(
        &narrow.verdict,
        DrafterVerdict::Rejected { reasons, .. }
            if matches!(reasons.as_slice(), [UnsupportedReason::Known(KnownUnsupportedReason::TargetMismatch { .. })])
    ));
    let catalog = &candidates[2];
    assert_eq!(
        catalog.reference,
        llama_test_drafter_ref()
    );
    assert_eq!(catalog.lineage, DrafterLineage::Lineage);
    assert!(matches!(
        catalog.verdict,
        DrafterVerdict::Bound {
            method: SpeculativeMethod::DFlash,
            ..
        }
    ));
    assert_eq!(catalog.name, "Magnitude DFlash for Llama Test");
    assert_eq!(catalog.label, "Trained for Llama Test");
    assert_eq!(candidates[3].label, "Entered by you");
    assert!(matches!(
        candidates[3].verdict,
        DrafterVerdict::Bound { .. }
    ));
    assert_eq!(
        fixture.hub.drafter_searches.load(Ordering::SeqCst),
        0,
        "Hugging Face is never searched for drafters"
    );
}

/// A drafter the engine binds but with which a model that fits without one no longer fits is
/// listed, never chosen automatically: the next candidate (here the catalog drafter) is. A version's
/// verdict before adding it is the verdict of exactly what adding it installs: its target with
/// the preselected drafter, assessed the same way as that composition is afterwards.
#[tokio::test(flavor = "multi_thread")]
async fn a_drafter_that_stops_the_model_fitting_is_never_preselected_and_versions_carry_the_preselected_verdict()
 {
    const HEAVY: &str = "community/Llama-Heavy-Drafter-GGUF";
    let fixture = fixture_with(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::from([(
            HEAVY.to_owned(),
            repository(
                '7',
                vec![
                    StubFile::new("llama-Q8_0.gguf", &llama(7, Encoding::Q8_0)),
                    StubFile::new(
                        "dflash-heavy.gguf",
                        &dflash_with_feed_forward(HIDDEN, 1 << 27),
                    ),
                ],
                &["base/Llama"],
            ),
        )]),
    )
    .await;
    let candidates = candidate_drafters(&fixture, HEAVY, '7').await;
    let heavy = candidates
        .iter()
        .find(|candidate| matches!(&candidate.reference, DrafterReference::HuggingFace { path, .. } if path == "dflash-heavy.gguf"))
        .unwrap_or_else(|| panic!("the heavy drafter is listed: {candidates:#?}"));
    assert!(
        matches!(heavy.verdict, DrafterVerdict::Bound { .. }),
        "the engine binds it: {:?}",
        heavy.verdict
    );
    assert!(!heavy.automatic, "it would stop the model fitting");
    let chosen = preselected(&candidates);
    assert_eq!(
        chosen.reference,
        llama_test_drafter_ref()
    );

    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(HEAVY.to_owned()).unwrap(),
            revision: commit('7'),
        })
        .await
        .expect("inspection");
    let before = version(&inspection, "llama-Q8_0.gguf")
        .assessment
        .clone()
        .expect("an assessment");
    let after = fixture
        .candidates
        .assess_candidate(ModelCandidate {
            drafter: Some(CandidateDrafter {
                reference: chosen.reference.clone(),
                method: chosen.method.clone().expect("a bound method"),
            }),
            ..hugging_face_candidate(HEAVY, '7', "llama-Q8_0.gguf")
        })
        .await
        .expect("the installed composition's assessment");
    assert!(
        matches!(
            &before,
            ModelAssessment::Fits { drafter: DrafterVerdict::Bound { .. }, .. }
        ),
        "{before:?}"
    );
    assert_eq!(before, after, "the verdict before adding is the verdict after");
}


#[tokio::test(flavor = "multi_thread")]
async fn repository_drafters_follow_the_method_order_at_any_path() {
    let fixture = fixture(Vec::new()).await;
    let candidates = candidate_drafters(&fixture, SPECULATIVE, '1').await;
    let listed = candidates
        .iter()
        .map(|candidate| (candidate.category, candidate.method.clone()))
        .collect::<Vec<_>>();
    assert_eq!(
        listed,
        [
            (
                DrafterCategory::NextToModel,
                Some(SpeculativeMethod::DFlash2)
            ),
            (
                DrafterCategory::NextToModel,
                Some(SpeculativeMethod::DSpark)
            ),
            (
                DrafterCategory::NextToModel,
                Some(SpeculativeMethod::DFlash)
            ),
            (
                DrafterCategory::CuratedDrafter,
                Some(SpeculativeMethod::DFlash)
            ),
        ],
        "{candidates:#?}"
    );
    assert_eq!(hugging_face_path(&candidates[2]), "drafters/dflash.gguf");
    assert_eq!(hugging_face_path(preselected(&candidates)), "dflash2.gguf");
    assert_eq!(fixture.hub.drafter_searches.load(Ordering::SeqCst), 0);
}

/// Same-named drafters in a repository's subfolders are listed under their whole paths, so their
/// rows are told apart.
#[tokio::test(flavor = "multi_thread")]
async fn same_named_drafters_in_repository_subfolders_are_named_by_their_paths() {
    const SUBFOLDERS: &str = "community/Llama-Subfolders-GGUF";
    let fixture = fixture_with(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::from([(
            SUBFOLDERS.to_owned(),
            repository(
                '8',
                vec![
                    StubFile::new("llama-Q8_0.gguf", &llama(7, Encoding::Q8_0)),
                    StubFile::new("Q4/dflash.gguf", &dflash(HIDDEN)),
                    StubFile::new("Q8/dflash.gguf", &dflash(HIDDEN)),
                ],
                &["community/Llama-Finetune"],
            ),
        )]),
    )
    .await;
    let candidates = candidate_drafters(&fixture, SUBFOLDERS, '8').await;
    let names = candidates
        .iter()
        .filter(|candidate| candidate.category == DrafterCategory::NextToModel)
        .map(|candidate| candidate.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        names.iter().copied().collect::<std::collections::BTreeSet<_>>(),
        std::collections::BTreeSet::from([
            "community/Llama-Subfolders-GGUF/Q4/dflash.gguf",
            "community/Llama-Subfolders-GGUF/Q8/dflash.gguf",
        ]),
        "{candidates:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_repository_drafter_the_catalog_drafter_is_preselected() {
    let fixture = fixture(Vec::new()).await;
    let candidates = candidate_drafters(&fixture, PLAIN, '3').await;
    assert_eq!(candidates.len(), 1, "{candidates:#?}");
    assert_eq!(
        preselected(&candidates).category,
        DrafterCategory::CuratedDrafter
    );

    let rejected = candidate_drafters(&fixture, REJECTED, '2').await;
    assert_eq!(
        rejected
            .iter()
            .map(|candidate| candidate.category)
            .collect::<Vec<_>>(),
        [
            DrafterCategory::NextToModel,
            DrafterCategory::CuratedDrafter
        ]
    );
    assert!(matches!(
        rejected[0].verdict,
        DrafterVerdict::Rejected { .. }
    ));
    assert_eq!(
        preselected(&rejected).category,
        DrafterCategory::CuratedDrafter,
        "a rejected repository drafter is listed but never preselected"
    );
    assert_eq!(fixture.hub.drafter_searches.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn drafters_in_a_local_model_folder_precede_the_fingerprint_matched_catalog_drafter() {
    let fixture = fixture(Vec::new()).await;
    let folder = tempfile::tempdir().expect("model folder");
    let write = |name: &str, gguf: &Gguf| {
        let (header, length) = gguf.bytes();
        write_complete_bytes(&folder.path().join(name), &header, length);
    };
    write("model.gguf", &llama(7, Encoding::Q8_0));
    write("dflash.gguf", &dflash(HIDDEN));
    write("dflash-narrow.gguf", &dflash(HIDDEN / 2));
    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::Local {
                    path: folder.path().to_path_buf(),
                },
                target: vec!["model.gguf".to_owned()],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    let listed = candidates
        .iter()
        .map(|candidate| (candidate.category, candidate.label.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        listed,
        [
            (DrafterCategory::NextToModel, "In this folder"),
            (DrafterCategory::NextToModel, "In this folder"),
            (DrafterCategory::CuratedDrafter, "Untested · Trained for Llama Test"),
        ],
        "{candidates:#?}"
    );
    assert_eq!(
        preselected(&candidates).reference,
        DrafterReference::Local {
            path: folder.path().join("dflash.gguf")
        }
    );
    assert!(candidates[0].on_this_computer);
    assert_eq!(candidates[2].lineage, DrafterLineage::Fingerprint);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_explicit_drafter_is_listed_with_its_verdict_and_lineage() {
    let fixture = fixture(Vec::new()).await;
    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: hugging_face_candidate("vision/Llama-Vision-GGUF", 'e', "llama-Q8_0.gguf"),
            other: Some(format!("{COMMUNITY}:dflash-narrow.gguf")),
        })
        .await
        .expect("drafter candidates")
        .candidates;
    let other = candidates
        .iter()
        .find(|candidate| candidate.category == DrafterCategory::Other)
        .expect("the explicit drafter");
    assert!(matches!(other.verdict, DrafterVerdict::Rejected { .. }));
    assert_eq!(other.lineage, DrafterLineage::Lineage);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_local_file_without_lineage_matches_its_catalog_parent_by_fingerprint() {
    let fixture = fixture(Vec::new()).await;
    let folder = tempfile::tempdir().expect("model folder");
    let (header, _) = llama(7, Encoding::Q8_0).bytes();
    std::fs::write(folder.path().join("model.gguf"), header).unwrap();
    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::Local {
                    path: folder.path().to_path_buf(),
                },
                target: vec!["model.gguf".to_owned()],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    let catalog = candidates
        .iter()
        .find(|candidate| candidate.category == DrafterCategory::CuratedDrafter)
        .expect("the catalog drafter");
    assert_eq!(catalog.lineage, DrafterLineage::Fingerprint);
    assert!(matches!(catalog.verdict, DrafterVerdict::Bound { .. }));
    assert!(!catalog.automatic, "a shape match alone is untested");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_exact_catalog_target_and_a_catalog_model_use_only_the_catalog_drafter() {
    let fixture = fixture(Vec::new()).await;
    let exact = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: hugging_face_candidate(CATALOG_TARGET, 'a', "llama-Q8_0.gguf"),
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    assert_eq!(exact[0].lineage, DrafterLineage::Exact);
    assert_eq!(
        exact.len(),
        1,
        "an exact catalog target uses only its catalog drafter: {exact:#?}"
    );
    let catalog = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Model {
            model_id: fixture.catalog_id.clone(),
            other: None,
            vision: None,
        })
        .await
        .expect("catalog drafter")
        .candidates;
    assert_eq!(catalog.len(), 1);
    assert_eq!(catalog[0].category, DrafterCategory::CuratedDrafter);
}

#[tokio::test(flavor = "multi_thread")]
async fn inspecting_a_catalog_repository_names_the_catalog_model_a_version_is() {
    let fixture = fixture(Vec::new()).await;
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(CATALOG_TARGET.to_owned()).unwrap(),
            revision: commit('a'),
        })
        .await
        .expect("inspection");
    let version = version(&inspection, "llama-Q8_0.gguf");
    assert_eq!(version.model_id, fixture.catalog_id);
    assert_eq!(
        version.on_this_computer, None,
        "a catalog model not installed is not on this computer"
    );
}

/// QA (mac-m4, round 3c): pulling `openbmb/MiniCPM-V-4.7-1B-gguf:Q4_K_M` at the repository's
/// newer main commit declared an added model, but its download held exactly the catalog target's
/// bytes, so it installed as the catalog model and the added entry stayed "Assessing" forever. A
/// version with the catalog target's bytes, at any commit of its repository, is that catalog
/// model; other bytes or another repository are not.
#[tokio::test(flavor = "multi_thread")]
async fn a_version_with_the_catalog_targets_bytes_at_another_commit_is_the_catalog_model() {
    let fixture = fixture(Vec::new()).await;
    let ServableModelBundle::SpeculativeDecoding { target, .. } =
        &fixture.lineage.catalog().models[0].configuration.bundle
    else {
        panic!("the catalog model has a drafter");
    };
    let weights = target
        .files
        .iter()
        .filter(|file| file.role == magnitude_service_contracts::models::ModelFileRole::Weights)
        .map(|file| (file.path.clone(), file.sha256.clone()))
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        fixture
            .lineage
            .target_with_weights(&CATALOG_TARGET.to_uppercase(), &weights)
            .map(|matched| matched.model_id),
        Some(fixture.catalog_id.clone())
    );
    assert_eq!(
        fixture
            .lineage
            .target_with_weights(COMMUNITY, &weights)
            .map(|matched| matched.model_id),
        None,
        "the same bytes in another repository are found by content elsewhere, not here"
    );
    let other_bytes = weights
        .iter()
        .map(|(path, _)| (path.clone(), "f".repeat(64)))
        .collect();
    assert_eq!(
        fixture
            .lineage
            .target_with_weights(CATALOG_TARGET, &other_bytes)
            .map(|matched| matched.model_id),
        None
    );
    assert_eq!(
        fixture
            .lineage
            .target_with_weights(CATALOG_TARGET, &Default::default())
            .map(|matched| matched.model_id),
        None
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_repeated_inspection_reads_each_header_once_and_reports_download_sizes() {
    let fixture = fixture(Vec::new()).await;
    let request = CandidateInspectionRequest::HuggingFace {
        repository: HuggingFaceRepositoryId::new("vision/Llama-Vision-GGUF".to_owned()).unwrap(),
        revision: commit('e'),
    };
    let first = fixture
        .candidates
        .inspect(request.clone())
        .await
        .expect("inspection");
    let requests = fixture.hub.header_requests.load(Ordering::SeqCst);
    let version = version(&first, "llama-Q8_0.gguf");
    let projector = first.projector.as_ref().expect("projector");
    assert_eq!(
        version.download_bytes,
        version.size_bytes + projector.size_bytes
    );

    let second = fixture
        .candidates
        .inspect(request)
        .await
        .expect("cached inspection");
    assert_eq!(first, second);
    assert_eq!(
        fixture.hub.header_requests.load(Ordering::SeqCst),
        requests,
        "a repeated inspection reads no header again"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn candidate_assessment_is_cached_by_its_material() {
    let fixture = fixture(Vec::new()).await;
    let candidate = ModelCandidate {
        drafter: Some(CandidateDrafter {
            reference: DrafterReference::HuggingFace {
                repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
                commit: commit('c'),
                path: "dflash-draft.gguf".to_owned(),
            },
            method: SpeculativeMethod::DFlash,
        }),
        ..hugging_face_candidate(COMMUNITY, 'c', "llama-Q8_0.gguf")
    };
    let first = fixture
        .candidates
        .assess_candidate(candidate.clone())
        .await
        .expect("assessment");
    assert!(matches!(
        first,
        ModelAssessment::Fits {
            drafter: DrafterVerdict::Bound { .. },
            ..
        }
    ));
    let requests = fixture.hub.header_requests.load(Ordering::SeqCst);
    let second = fixture
        .candidates
        .assess_candidate(candidate)
        .await
        .expect("cached assessment");
    assert_eq!(first, second);
    assert_eq!(
        fixture.hub.header_requests.load(Ordering::SeqCst),
        requests,
        "a repeated assessment reads no header again"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_added_models_download_carries_the_exact_packages_a_rescan_produces() {
    use magnitude_service_contracts::models::{
        AddedModel, DrafterAttachment, DrafterChoice, HuggingFaceArtifactSelector,
    };
    use magnitude_service_models::ModelAcquisition as _;
    let added = AddedModel {
        repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
        path: HuggingFaceArtifactSelector::new("llama-Q8_0.gguf".to_owned()).unwrap(),
        revision: commit('c'),
        projector: None,
    };
    let model_id = added.model_id();
    // The catalog's ID, as `llama_test_catalog` names it, chosen as the added model's drafter.
    let catalog_id = llama_test_id();
    let fixture = fixture_scanning(
        Vec::new(),
        LocalModelsConfiguration {
            added: vec![added],
            drafters: vec![DrafterAttachment {
                model_id: model_id.clone(),
                drafter: DrafterChoice::Reference {
                    reference: llama_test_drafter_ref(),
                },
            }],
            ..LocalModelsConfiguration::default()
        },
    )
    .await;
    assert_eq!(fixture.catalog_id, catalog_id);
    let bundle = fixture
        .candidates
        .bundle(model_id.clone(), None)
        .await
        .expect("bundle")
        .expect("the added model has files to download");
    let expected_target = hugging_face_package(&fixture.models, COMMUNITY, "llama-Q8_0.gguf").await;
    let ServableModelBundle::SpeculativeDecoding {
        target,
        draft_source: SpeculativeDraftSource::Separate { draft },
        method,
        ..
    } = bundle
    else {
        panic!("a separate-drafter bundle");
    };
    assert_eq!(target.id, expected_target.id);
    assert_eq!(method, SpeculativeMethod::DFlash);
    assert_eq!(
        draft.id,
        hugging_face_package(&fixture.models, CATALOG_DRAFT, "dflash.gguf")
            .await
            .id
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_recommended_drafter_of_a_catalog_model_is_its_catalog_drafter() {
    let fixture = fixture(Vec::new()).await;
    let recommended = fixture
        .candidates
        .recommended_drafter(&fixture.catalog_id)
        .await
        .expect("recommendation")
        .expect("a bound drafter");
    assert_eq!(recommended.category, DrafterCategory::CuratedDrafter);
}

#[test]
fn enrichment_for_a_changed_target_keeps_the_models_last_answer_until_it_is_recomputed() {
    use super::Reach::Hub;
    use magnitude_service_models::{
        CustomModelEnrichment, CustomModelEnrichmentResult, CustomModelFacts,
    };
    let enrichment = super::CandidateEnrichment::default();
    let env = magnitude_service_contracts::models::AssessmentEnvironmentId("env-1".to_owned());
    let model_id: ModelId = "local:model:aaaaaaaaaaaa".parse().unwrap();
    let result = CustomModelEnrichmentResult {
        variant_of: Some(llama_test_id()),
        license: Some("apache-2.0".to_owned()),
        ..CustomModelEnrichmentResult::default()
    };
    let key = (model_id.clone(), "package_a".to_owned());
    assert!(enrichment.record(key.clone(), 1, env.clone(), Hub, result.clone()));
    assert!(enrichment.is_current(&key, 1, &env, Hub));
    assert!(
        !enrichment.is_current(&key, 2, &env, Hub),
        "a result is stale once the inputs it was computed from change"
    );
    assert!(!enrichment.record(key.clone(), 2, env.clone(), Hub, result.clone()));
    assert!(enrichment.is_current(&key, 2, &env, Hub));
    let origin = LocalModelOrigin::Found {
        source: FoundSource::Folder {
            path: PathBuf::from("/models"),
        },
    };
    let package = |id: &str| magnitude_service_contracts::models::ModelPackage {
        id: magnitude_service_contracts::models::ModelPackageId(id.to_owned()),
        source: magnitude_service_contracts::models::ModelPackageSource::Local {
            path: PathBuf::from("/models"),
        },
        files: Vec::new(),
        relationships: Vec::new(),
        properties: magnitude_service_contracts::models::ModelPackageProperties {
            format: "gguf".to_owned(),
            quantization: "Q8_0".to_owned(),
            quantization_name: "8-bit".to_owned(),
            architecture: "llama".to_owned(),
            maximum_context_length: None,
            intrinsic_model_id: None,
            intrinsic_quality_id: None,
        },
    };
    let facts = |target| CustomModelFacts {
        model_id: &model_id,
        origin: &origin,
        display_name: "model",
        target,
        hub: None,
        ollama_name: None,
        name: None,
        architecture: Some("llama"),
        base_models: &[],
        context_choice: ContextChoice::Auto,
        vision_choice: VisionChoice::Auto,
    };
    let (package_a, package_b) = (package("package_a"), package("package_b"));
    assert_eq!(enrichment.enrich(&facts(&package_a)), result);
    assert!(enrichment.knows(&facts(&package_a)));
    // QA (Debian, round 3b): a projector appearing beside a model changed its target package, and
    // the model showed "Drafter None" while its heads drafted, until the recompute finished.
    assert_eq!(
        enrichment.enrich(&facts(&package_b)),
        result,
        "the model's last answer stands while its new target is computed"
    );
    assert!(
        !enrichment.knows(&facts(&package_b)),
        "the new target is still pending"
    );
    assert!(enrichment.record(
        (model_id.clone(), "package_b".to_owned()),
        2,
        env,
        Hub,
        CustomModelEnrichmentResult::default()
    ));
    assert_eq!(
        enrichment.enrich(&facts(&package_b)),
        CustomModelEnrichmentResult::default()
    );
}

/// QA (macOS, round 4): what the files here say is published before the Hub answers, and stays
/// pending until it does; the Hub's answer then replaces it and is never replaced by it.
#[test]
fn a_local_enrichment_answers_until_the_hub_reaching_one_and_never_replaces_it() {
    use super::Reach::{Hub, Local};
    use magnitude_service_models::{
        CustomModelEnrichment, CustomModelEnrichmentResult, CustomModelFacts,
    };
    let enrichment = super::CandidateEnrichment::default();
    let model_id: ModelId = "local:model:bbbbbbbbbbbb".parse().unwrap();
    let local = CustomModelEnrichmentResult {
        variant_of: Some(llama_test_id()),
        ..CustomModelEnrichmentResult::default()
    };
    let hub = CustomModelEnrichmentResult {
        license: Some("apache-2.0".to_owned()),
        ..local.clone()
    };
    let key = (model_id.clone(), "package".to_owned());
    let origin = LocalModelOrigin::Found {
        source: FoundSource::Folder {
            path: PathBuf::from("/models"),
        },
    };
    let package = magnitude_service_contracts::models::ModelPackage {
        id: magnitude_service_contracts::models::ModelPackageId("package".to_owned()),
        source: magnitude_service_contracts::models::ModelPackageSource::Local {
            path: PathBuf::from("/models"),
        },
        files: Vec::new(),
        relationships: Vec::new(),
        properties: magnitude_service_contracts::models::ModelPackageProperties {
            format: "gguf".to_owned(),
            quantization: "Q8_0".to_owned(),
            quantization_name: "8-bit".to_owned(),
            architecture: "llama".to_owned(),
            maximum_context_length: None,
            intrinsic_model_id: None,
            intrinsic_quality_id: None,
        },
    };
    let facts = CustomModelFacts {
        model_id: &model_id,
        origin: &origin,
        display_name: "model",
        target: &package,
        hub: None,
        ollama_name: None,
        name: None,
        architecture: Some("llama"),
        base_models: &[],
        context_choice: ContextChoice::Auto,
        vision_choice: VisionChoice::Auto,
    };
    let env = magnitude_service_contracts::models::AssessmentEnvironmentId("env-1".to_owned());
    assert!(enrichment.record(key.clone(), 1, env.clone(), Local, local.clone()));
    assert_eq!(enrichment.enrich(&facts), local);
    assert!(
        !enrichment.knows(&facts),
        "a local answer leaves the automatic drafter pending"
    );
    assert!(enrichment.is_current(&key, 1, &env, Local));
    assert!(!enrichment.is_current(&key, 1, &env, Hub));
    assert!(enrichment.record(key.clone(), 1, env.clone(), Hub, hub.clone()));
    assert_eq!(enrichment.enrich(&facts), hub);
    assert!(enrichment.knows(&facts));
    assert!(
        enrichment.is_current(&key, 2, &env, Local),
        "once the Hub has answered, the local pass leaves the model to it"
    );
    assert!(!enrichment.record(key.clone(), 2, env, Local, local));
    assert_eq!(
        enrichment.enrich(&facts),
        hub,
        "the Hub's answer is never replaced locally"
    );
}

/// QA saw a cold inspection of multi-version repositories pull 450 MB to 1.4 GB, far beyond
/// their headers. A cold inspection, with the drafter list a CLI inspection asks for, reads each
/// file's own header bytes and the shared tokenizer once, whatever order the metadata is in, and a
/// split version's other shards only as far as their tensor directories.
#[tokio::test(flavor = "multi_thread")]
async fn a_cold_inspection_reads_about_the_distinct_header_bytes_of_every_layout() {
    let fixture = fixture(Vec::new()).await;
    let files = layout_files();
    let carrying = files
        .iter()
        .filter(|file| {
            file.header
                .windows(b"tokenizer.ggml.merges".len())
                .any(|window| window == b"tokenizer.ggml.merges")
        })
        .count();
    // The MTP drafter's token types are its own.
    let own_token_types = layout_tokenizer()
        .iter()
        .find(|(key, _)| key == "tokenizer.ggml.token_type")
        .map(|(key, value)| Gguf::entry(key, value).len())
        .unwrap();
    let needed = files.iter().map(|file| file.header.len()).sum::<usize>()
        - (carrying - 1) * layout_shared_bytes()
        + own_token_types;
    let before = fixture.hub.header_bytes.load(Ordering::SeqCst);
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(LAYOUTS.to_owned()).unwrap(),
            revision: "main".to_owned(),
        })
        .await
        .expect("inspection");
    fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: hugging_face_candidate(LAYOUTS, '5', "Llama-Layouts-Q8_0.gguf"),
            other: None,
        })
        .await
        .expect("drafter candidates");
    let served = fixture.hub.header_bytes.load(Ordering::SeqCst) - before;
    eprintln!(
        "cold inspection of {} files: {served} bytes served for {needed} distinct header bytes ({:.2}x); every header whole is {} bytes",
        files.len(),
        served as f64 / needed as f64,
        files.iter().map(|file| file.header.len()).sum::<usize>(),
    );
    assert!(carrying >= 7, "{carrying} files carry the shared tokenizer");
    for file in [
        "Llama-Layouts-BF16.gguf",
        "Llama-Layouts-Q8_0.gguf",
        "Llama-Layouts-Q4_K_M.gguf",
        "Llama-Layouts-Q2_K.gguf",
        "Q6_K/Llama-Layouts-Q6_K-00001-of-00003.gguf",
    ] {
        let assessment = &version(&inspection, file).assessment;
        assert!(
            assessment.as_ref().is_some_and(|assessment| !matches!(
                assessment,
                ModelAssessment::Unsupported { reasons, .. } if reasons.contains(&UnsupportedReason::Known(KnownUnsupportedReason::Unreadable))
            )),
            "{file} is assessed from its exact header: {assessment:?}"
        );
    }
    assert!(matches!(
        &version(&inspection, "Llama-Layouts-IQ1_M.gguf").assessment,
        Some(ModelAssessment::Unsupported { reasons, .. }) if reasons == &[UnsupportedReason::Known(KnownUnsupportedReason::WeightTypes {
            types: vec![magnitude_service_contracts::models::WeightTypeCount {
                ggml_type: "type 142".to_owned(),
                tensor_count: 1,
            }]
        })]
    ), "a tensor type id the engine doesn't know is an unsupported weight type");
    assert!(
        served <= 2 * needed,
        "{served} bytes served for {needed} distinct header bytes"
    );
    let snapshot = refresh_hugging_face_repository(
        &fixture.models,
        HuggingFaceRepositoryRequest {
            repository: LAYOUTS.to_owned(),
            revision: commit('5'),
        },
    )
    .await
    .expect("snapshot");
    for file in &files {
        let listed = snapshot
            .gguf_files
            .iter()
            .find(|listed| listed.path == PathBuf::from(&file.path))
            .expect("listed");
        let expected = format!("{:x}", Sha256::digest(&file.header));
        let digest = fixture
            .models
            .cached_hugging_face_header_digest(LAYOUTS, &snapshot.commit, listed)
            .or_else(|| {
                fixture
                    .models
                    .hugging_face_reference_header(LAYOUTS, &snapshot.commit, listed)
                    .map(|bytes| format!("{:x}", Sha256::digest(&bytes)))
            });
        assert_eq!(digest, Some(expected), "{} is read exactly", file.path);
    }
}

/// A local inspection reads each file once (its header and the two ends of its tensor data) and
/// never again for the engine, its drafters, its lineage or its identity; an unchanged file is not
/// read at all by a later inspection or drafter listing.
#[tokio::test(flavor = "multi_thread")]
async fn a_local_inspection_reads_each_file_at_most_once() {
    use magnitude_service_models::gguf::{CONTENT_SAMPLE_BYTES, LocalReads};
    let fixture = fixture(Vec::new()).await;
    let folder = tempfile::tempdir().expect("model folder");
    let model = folder.path().join("model.gguf");
    let drafter = folder.path().join("dflash.gguf");
    let target = llama(7, Encoding::Q8_0);
    write_complete(&model, &target);
    write_complete(&drafter, &dflash(HIDDEN));
    let model_reads = LocalReads::watch(&model);
    let drafter_reads = LocalReads::watch(&drafter);

    let request = || CandidateInspectionRequest::Local {
        path: model.clone(),
    };
    let first = fixture.candidates.inspect(request()).await.expect("inspection");
    assert!(
        matches!(
            first.versions[0].assessment,
            Some(ModelAssessment::Fits { .. } | ModelAssessment::DoesNotFit { .. })
        ),
        "{first:#?}"
    );
    let (header, length) = target.bytes();
    let (reads, bytes) = model_reads.reads();
    assert_eq!(reads, 1, "the model is read once");
    assert!(
        bytes <= length && bytes <= header.len() as u64 + 3 * CONTENT_SAMPLE_BYTES,
        "only the header and the two ends of the tensor data are read: {bytes} of {length}"
    );
    assert_eq!(drafter_reads.reads().0, 1, "the drafter beside it is read once");

    let second = fixture.candidates.inspect(request()).await.expect("inspection");
    assert_eq!(first, second);
    fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::Local {
                    path: folder.path().to_path_buf(),
                },
                target: vec!["model.gguf".to_owned()],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("drafter candidates");
    assert_eq!(model_reads.reads().0, 1, "an unchanged model is not read again");
    assert_eq!(drafter_reads.reads().0, 1, "an unchanged drafter is not read again");
}

pub(crate) fn write_test_dense_llama(path: &std::path::Path) {
    let mut gguf = llama(7, Encoding::Q8_0);
    gguf.set("llama.context_length", Meta::U32(65_536));
    write_complete(path, &gguf);
}

fn write_complete(path: &std::path::Path, gguf: &Gguf) {
    let (header, length) = gguf.bytes();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, header).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(length)
        .unwrap();
}

/// llama.cpp keeps every repository's files flat in one root as `<owner>_<repository>_<file>`. A
/// model whose repository's snapshot can't be read is offered only its own repository's flat
/// drafters, never another repository's beside it; with the snapshot read, the repository's own
/// drafter list replaces the folder entirely.
#[tokio::test(flavor = "multi_thread")]
async fn a_flat_llama_cpp_root_offers_only_the_models_own_repository_drafters() {
    use magnitude_service_contracts::models::FoundSource;
    let fixture = fixture(Vec::new()).await;
    let root = tempfile::tempdir().expect("llama.cpp root");
    let model = root.path().join("owner_Llama-GGUF_llama-Q8_0.gguf");
    write_complete(&model, &llama(7, Encoding::Q8_0));
    write_complete(
        &root.path().join("owner_Llama-GGUF_dflash.gguf"),
        &dflash(HIDDEN),
    );
    write_complete(
        &root.path().join("other_Qwen-GGUF_dflash.gguf"),
        &dflash(HIDDEN),
    );
    let found = LocalModelOrigin::Found {
        source: FoundSource::LlamaCpp,
    };

    assert!(
        super::drafter_folder(&found, Some("owner/Llama-GGUF"), true, Some(root.path())).is_none(),
        "with its snapshot read, a known repository lists its own drafters, not the folder"
    );
    let added = LocalModelOrigin::Added {
        repository: HuggingFaceRepositoryId::new("owner/Llama-GGUF".to_owned()).unwrap(),
        commit: commit('a'),
    };
    assert!(
        super::drafter_folder(&added, Some("owner/Llama-GGUF"), false, Some(root.path())).is_none()
    );

    let target = super::DrafterTarget {
        material: fixture
            .candidates
            .local_target(vec![model.clone()], None)
            .expect("target material"),
        repository: Some(("owner/Llama-GGUF".to_owned(), String::new())),
        primary: None,
        folders: super::drafter_folder(&found, Some("owner/Llama-GGUF"), false, Some(root.path()))
            .into_iter()
            .collect(),
        snapshot: None,
        downloaded_from: None,
        lineage: Default::default(),
        catalog: None,
        reach: super::Reach::Hub,
        weights: None,
    };
    let env = fixture.assessor.environment();
    let plain = fixture
        .candidates
        .assess_in(&env, &target.material, None, magnitude_engine::options::ModelMethod::Plain)
        .await
        .expect("plain assessment");
    let offered = fixture
        .candidates
        .next_to_model(
            &env,
            &target,
            ContextChoice::Auto,
            &plain.profile,
            None,
            &crate::assessment::inspection_progress::InspectionProgress::silent(),
            crate::assessment::assessor::AssessmentAdmission::Interactive,
        )
        .await
        .expect("drafters next to the model");
    assert_eq!(
        offered
            .iter()
            .map(|candidate| candidate.reference.clone())
            .collect::<Vec<_>>(),
        [DrafterReference::Local {
            path: root.path().join("owner_Llama-GGUF_dflash.gguf")
        }],
        "{offered:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_drafter_in_a_sibling_subfolder_is_not_in_this_folder() {
    let fixture = fixture(Vec::new()).await;
    let folder = tempfile::tempdir().expect("model folder");
    write_complete(&folder.path().join("model.gguf"), &llama(7, Encoding::Q8_0));
    write_complete(&folder.path().join("dflash.gguf"), &dflash(HIDDEN));
    write_complete(&folder.path().join("other/dflash.gguf"), &dflash(HIDDEN));
    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::Local {
                    path: folder.path().to_path_buf(),
                },
                target: vec!["model.gguf".to_owned()],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    let local = candidates
        .iter()
        .filter(|candidate| candidate.category == DrafterCategory::NextToModel)
        .map(|candidate| candidate.reference.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        local,
        [DrafterReference::Local {
            path: folder.path().join("dflash.gguf")
        }]
    );
}

/// A local Llama file whose header names `base` as its base model.
/// The Llama Q8_0 file declaring `base` as its base model.
fn llama_with_base(base: &str) -> Gguf {
    let mut gguf = llama(7, Encoding::Q8_0);
    gguf.set("general.base_model.count", Meta::U32(1));
    gguf.set(
        "general.base_model.0.repo_url",
        Meta::Str(format!("https://huggingface.co/{base}")),
    );
    gguf
}

fn local_llama_with_base(base: &str) -> (tempfile::TempDir, ModelCandidate) {
    let folder = tempfile::tempdir().expect("model folder");
    write_complete(&folder.path().join("model.gguf"), &llama_with_base(base));
    let candidate = ModelCandidate {
        source: CandidateSource::Local {
            path: folder.path().to_path_buf(),
        },
        target: vec!["model.gguf".to_owned()],
        projector: None,
        drafter: None,
        context: ContextChoice::Auto,
    };
    (folder, candidate)
}

/// "Variant of" is the shape match alone, as in search: a file naming a base model the catalog
/// doesn't know is still a variant of the catalog model whose shape it has, and so is a file
/// declaring no lineage. Its fingerprint also offers that catalog model's drafter.
#[tokio::test(flavor = "multi_thread")]
async fn variant_of_is_the_shape_match_whatever_lineage_a_file_declares() {
    let fixture = fixture(Vec::new()).await;
    let (unrelated, candidate) = local_llama_with_base("someone/Unrelated-Base");
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::Local {
            path: unrelated.path().join("model.gguf"),
        })
        .await
        .expect("inspection");
    assert_eq!(inspection.variant_of.as_ref(), Some(&fixture.catalog_id));
    let drafters = drafters_of(&fixture, candidate).await;
    assert!(
        drafters.iter().any(|candidate| candidate.category == DrafterCategory::CuratedDrafter
            && candidate.lineage == DrafterLineage::Fingerprint),
        "{drafters:#?}"
    );

    let plain = tempfile::tempdir().expect("model folder");
    write_complete(&plain.path().join("model.gguf"), &llama(7, Encoding::Q8_0));
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::Local {
            path: plain.path().join("model.gguf"),
        })
        .await
        .expect("inspection");
    assert_eq!(inspection.variant_of.as_ref(), Some(&fixture.catalog_id));
}

async fn drafters_of(
    fixture: &Fixture,
    candidate: ModelCandidate,
) -> Vec<magnitude_service_contracts::models::DrafterCandidate> {
    fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate,
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates
}

/// `general.base_model` drives the catalog match, and when two catalog models share the lineage
/// the one whose shape fingerprint equals the target's wins over catalog order.
#[tokio::test(flavor = "multi_thread")]
async fn of_two_lineage_matches_the_one_with_the_targets_fingerprint_supplies_the_drafter() {
    let fixture = fixture_with_other_catalog_model().await;
    let (_folder, candidate) = local_llama_with_base("base/Llama");
    let candidates = drafters_of(&fixture, candidate).await;
    let catalog = candidates
        .iter()
        .filter(|candidate| candidate.category == DrafterCategory::CuratedDrafter)
        .map(|candidate| (candidate.label.as_str(), candidate.lineage))
        .collect::<Vec<_>>();
    assert_eq!(
        catalog,
        [("Trained for Llama Test", DrafterLineage::Lineage)],
        "{candidates:#?}"
    );
}

/// When the lineage-matched catalog model's drafter is rejected, the fingerprint-matched catalog
/// model's drafter is offered too, untested and never preselected.
#[tokio::test(flavor = "multi_thread")]
async fn a_rejected_lineage_drafter_falls_back_to_the_fingerprint_matched_catalog_drafter() {
    let fixture = fixture_with_other_catalog_model().await;
    let (_folder, candidate) = local_llama_with_base(OTHER_SHAPE);
    let candidates = drafters_of(&fixture, candidate).await;
    let catalog = candidates
        .iter()
        .filter(|candidate| candidate.category == DrafterCategory::CuratedDrafter)
        .map(|candidate| {
            (
                candidate.label.as_str(),
                candidate.lineage,
                is_bound(&candidate.verdict),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        catalog,
        [
            ("Trained for Other Llama", DrafterLineage::Lineage, false),
            (
                "Untested · Trained for Llama Test",
                DrafterLineage::Fingerprint,
                true
            ),
        ],
        "{candidates:#?}"
    );
    assert!(
        candidates.iter().all(|candidate| !candidate.automatic),
        "{candidates:#?}"
    );
}

fn is_bound(verdict: &DrafterVerdict) -> bool {
    matches!(verdict, DrafterVerdict::Bound { .. })
}

/// A listed model added at one commit is not the same version at another commit of its
/// repository, even with the same Hub ID and file sizes; with no commit known, it still is.
#[tokio::test]
async fn a_version_at_another_commit_is_not_the_added_model_at_its_own() {
    use magnitude_service_models::candidate_files::{CandidateGguf, GgufGroup};
    let model_id = ModelId::hugging_face(
        &HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
        &magnitude_service_contracts::models::HuggingFaceArtifactSelector::new(
            "model.gguf".to_owned(),
        )
        .unwrap(),
    );
    let group = GgufGroup {
        files: vec![CandidateGguf {
            path: PathBuf::from("model.gguf"),
            size_bytes: 100,
        }],
    };
    let mut added = custom_model(model_id.clone(), 100);
    added.origin = LocalModelOrigin::Added {
        repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
        commit: commit('a'),
    };
    let (_directory, store) = bare_store().await;
    let classified = super::ClassifiedGroup {
        group,
        role: magnitude_service_models::candidate_files::CandidateFileRole::Target {
            architecture: None,
        },
        header_digest: "0".repeat(64),
        local_digest: None,
        local_id: None,
        quantization: None,
        embedded_mtp: false,
        base_repositories: std::collections::BTreeSet::new(),
        unreadable: None,
    };
    let at = |commit: &str, model: &LocalModel| {
        super::on_this_computer(
            &store,
            std::slice::from_ref(model),
            Some((&model_id, commit)),
            &classified,
            None,
        )
    };
    assert_eq!(at(&commit('a'), &added), Some(model_id.clone()));
    assert_eq!(at(&commit('b'), &added), None);
    let found = custom_model(model_id.clone(), 100);
    assert_eq!(at(&commit('b'), &found), Some(model_id.clone()));
}

// Shared real-header fixtures ---------------------------------------------------------------

/// One `inference/engine/fixtures/assessment` component.
#[derive(serde::Deserialize, Clone)]
struct FixtureComponent {
    header: String,
    repository: String,
    revision: String,
    path: String,
}

#[derive(serde::Deserialize)]
struct AssessmentFixture {
    name: String,
    target: Vec<FixtureComponent>,
    draft: Option<FixtureComponent>,
    expected: serde_json::Value,
}

fn fixtures_root() -> PathBuf {
    std::path::Path::new(
        &std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    )
    .join("../../engine/fixtures/assessment")
}

/// Search reads a shape from a header's first bytes: every fixture target whose fingerprint the
/// engine computes from its header alone has that fingerprint's shape, and the shape of its first
/// bytes is the same whenever they hold one.
#[test]
fn search_shapes_agree_with_engine_fingerprints() {
    use magnitude_service_models::{ModelShape, SHAPE_PREFIX_BYTES};
    use std::io::Read;
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(fixtures_root().join("manifest.json")).expect("manifest"),
    )
    .expect("manifest json");
    let fixtures: Vec<AssessmentFixture> =
        serde_json::from_value(manifest["fixtures"].clone()).expect("fixtures");
    let (mut compared, mut from_prefix) = (0, 0);
    for fixture in fixtures {
        let mut header = Vec::new();
        flate2::read::GzDecoder::new(
            std::fs::File::open(fixtures_root().join(&fixture.target[0].header)).unwrap(),
        )
        .read_to_end(&mut header)
        .unwrap();
        let Ok(fingerprint) = magnitude_engine::fingerprint::ModelFingerprint::from_directory(
            &magnitude_artifacts::gguf::read_header(header.clone()).unwrap(),
        ) else {
            continue;
        };
        let fingerprint = crate::assessment::assessor::model_fingerprint(&fingerprint);
        let shape = ModelShape::from_header_prefix(&Arc::new(header.to_vec()))
            .unwrap_or_else(|| panic!("{} has a shape", fixture.name));
        assert!(shape.matches(&fingerprint), "{}: {shape:?} {fingerprint:?}", fixture.name);
        compared += 1;
        let prefix = header[..header.len().min(SHAPE_PREFIX_BYTES)].to_vec();
        if let Some(prefix) = ModelShape::from_header_prefix(&Arc::new(prefix)) {
            assert_eq!(prefix, shape, "{}", fixture.name);
            from_prefix += 1;
        }
    }
    assert!(compared > 10, "{compared} fixtures compared");
    assert!(from_prefix > 10, "{from_prefix} of {compared} shapes read from a prefix");
}

/// A shared fixture's header (`headers/<name>.gz`) served as the repository file `path`, sized as
/// its tensor directory declares.
fn fixture_file(header: &str, path: &str) -> StubFile {
    use std::io::Read;
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(
        std::fs::File::open(fixtures_root().join(header)).expect("fixture header"),
    )
    .read_to_end(&mut bytes)
    .expect("gzipped header");
    let directory = magnitude_artifacts::gguf::read_header(bytes.clone()).expect("GGUF header");
    let size_bytes = directory.data_offset
        + directory
            .tensors
            .iter()
            .map(|tensor| tensor.offset + tensor.nbytes)
            .max()
            .unwrap_or(0);
    StubFile {
        path: path.to_owned(),
        header: bytes,
        size_bytes,
    }
}

/// The contract form of a reason in the engine's serde form: `"Unreadable"`, or
/// `{ "WeightTypes": { "types": [{ "ggml_type": .. }] } }` with snake-case fields.
fn contract_reason(engine: &serde_json::Value) -> serde_json::Value {
    fn camel(value: &serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Object(fields) => fields
                .iter()
                .map(|(key, value)| {
                    let mut parts = key.split('_');
                    let first = parts.next().unwrap_or_default().to_owned();
                    let key = parts.fold(first, |mut camel, part| {
                        let mut chars = part.chars();
                        if let Some(head) = chars.next() {
                            camel.extend(head.to_uppercase());
                            camel.push_str(chars.as_str());
                        }
                        camel
                    });
                    (key, camel(value))
                })
                .collect::<serde_json::Map<_, _>>()
                .into(),
            serde_json::Value::Array(values) => values.iter().map(camel).collect(),
            other => other.clone(),
        }
    }
    match engine {
        serde_json::Value::String(tag) => serde_json::json!({ "_tag": tag }),
        serde_json::Value::Object(variant) => {
            let (tag, fields) = variant.iter().next().expect("one variant");
            let mut reason = camel(fields).as_object().cloned().unwrap_or_default();
            if tag == "KernelDomain"
                && let Some(serde_json::Value::Array(statics)) = reason.get_mut("statics")
            {
                for entry in statics.iter_mut() {
                    if let serde_json::Value::Array(pair) = entry.clone() {
                        *entry = serde_json::json!({ "name": pair[0], "value": pair[1] });
                    }
                }
            }
            reason.insert("_tag".to_owned(), serde_json::json!(tag));
            reason.into()
        }
        other => panic!("unexpected reason form {other}"),
    }
}

/// Whether actual reasons are the expected ones: equal, except that a `TargetMismatch` detail
/// only has to occur in the actual one.
fn reasons_match(actual: &[UnsupportedReason], expected: &[serde_json::Value]) -> bool {
    actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(actual, expected)| {
            let actual = serde_json::to_value(actual).unwrap();
            let expected = contract_reason(expected);
            match (actual.get("_tag"), expected.get("detail")) {
                (Some(tag), Some(detail)) if tag == "TargetMismatch" => {
                    expected.get("_tag") == Some(tag)
                        && actual["detail"]
                            .as_str()
                            .is_some_and(|actual| actual.contains(detail.as_str().unwrap()))
                }
                _ => actual == expected,
            }
        })
}

fn method_name(method: &SpeculativeMethod) -> String {
    format!("{method:?}").to_lowercase()
}

/// The shared real-header fixtures, served from a stub Hugging Face hub and inspected through
/// the service: every target's verdict and unsupported reasons, and each listed drafter's verdict
/// (a separate draft's, or the built-in heads'), are the manifest's. Fingerprints are not compared:
/// the fixtures' token strings are blanked.
#[tokio::test(flavor = "multi_thread")]
async fn the_shared_real_header_fixtures_get_their_manifest_verdicts_through_the_service() {
    let root = fixtures_root();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).expect("manifest"))
            .expect("manifest JSON");
    let fixtures: Vec<AssessmentFixture> =
        serde_json::from_value(manifest["fixtures"].clone()).expect("fixtures");

    let mut repositories = BTreeMap::<String, StubRepository>::new();
    for component in fixtures
        .iter()
        .flat_map(|fixture| fixture.target.iter().chain(fixture.draft.iter()))
    {
        let StubFile {
            header, size_bytes, ..
        } = fixture_file(&component.header, &component.path);
        let repository = repositories
            .entry(component.repository.clone())
            .or_insert_with(|| StubRepository {
                commit: component.revision.clone(),
                files: Vec::new(),
                card_base_models: Vec::new(),
            });
        assert_eq!(
            repository.commit, component.revision,
            "one commit per repository"
        );
        if !repository
            .files
            .iter()
            .any(|file| file.path == component.path)
        {
            repository.files.push(StubFile {
                path: component.path.clone(),
                header,
                size_bytes,
            });
        }
    }
    let fixture = fixture_with(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        repositories,
    )
    .await;

    for case in &fixtures {
        let primary = &case.target[0];
        let inspection = fixture
            .candidates
            .inspect(CandidateInspectionRequest::HuggingFace {
                repository: HuggingFaceRepositoryId::new(primary.repository.clone()).unwrap(),
                revision: primary.revision.clone(),
            })
            .await
            .unwrap_or_else(|error| panic!("{}: inspection failed: {error}", case.name));
        let version = version(&inspection, &primary.path);
        let assessment = version
            .assessment
            .as_ref()
            .unwrap_or_else(|| panic!("{}: no assessment", case.name));
        match &case.expected["target"] {
            serde_json::Value::String(supported) if supported == "supported" => assert!(
                matches!(
                    assessment,
                    ModelAssessment::Fits { .. } | ModelAssessment::DoesNotFit { .. }
                ),
                "{}: {assessment:?}",
                case.name
            ),
            expected => {
                let expected = expected["unsupported"]
                    .as_array()
                    .expect("unsupported reasons");
                let ModelAssessment::Unsupported { reasons, .. } = assessment else {
                    panic!("{}: expected unsupported, got {assessment:?}", case.name);
                };
                assert!(
                    reasons_match(reasons, expected),
                    "{}: {reasons:?} != {expected:?}",
                    case.name
                );
                continue;
            }
        }

        let candidates = fixture
            .candidates
            .drafters(DrafterCandidatesRequest::Candidate {
                candidate: ModelCandidate {
                    source: CandidateSource::HuggingFace {
                        repository: HuggingFaceRepositoryId::new(primary.repository.clone())
                            .unwrap(),
                        commit: primary.revision.clone(),
                    },
                    target: case
                        .target
                        .iter()
                        .map(|component| component.path.clone())
                        .collect(),
                    projector: None,
                    drafter: None,
                    context: ContextChoice::Auto,
                },
                other: case
                    .draft
                    .as_ref()
                    .map(|draft| format!("{}@{}:{}", draft.repository, draft.revision, draft.path)),
            })
            .await
            .unwrap_or_else(|error| panic!("{}: drafters failed: {error}", case.name))
            .candidates;
        let listed = match &case.draft {
            Some(draft) => candidates.iter().find(|candidate| {
                matches!(
                    &candidate.reference,
                    DrafterReference::HuggingFace { repository, path, .. }
                        if repository.as_str() == draft.repository && *path == draft.path
                )
            }),
            None => candidates
                .iter()
                .find(|candidate| candidate.category == DrafterCategory::BuiltIn),
        };
        match (&case.expected["drafter"], listed) {
            (serde_json::Value::Null, None) => {}
            (serde_json::Value::String(none), None) if none == "none" => {}
            (expected, Some(candidate)) if expected.get("bound").is_some() => {
                let DrafterVerdict::Bound { method, .. } = &candidate.verdict else {
                    panic!("{}: expected bound, got {:?}", case.name, candidate.verdict);
                };
                assert_eq!(
                    method_name(method),
                    expected["bound"].as_str().unwrap(),
                    "{}",
                    case.name
                );
            }
            (expected, Some(candidate)) if expected.get("rejected").is_some() => {
                let DrafterVerdict::Rejected { reasons, .. } = &candidate.verdict else {
                    panic!(
                        "{}: expected rejected, got {:?}",
                        case.name, candidate.verdict
                    );
                };
                assert!(
                    reasons_match(reasons, expected["rejected"].as_array().unwrap()),
                    "{}: {reasons:?}",
                    case.name
                );
            }
            (expected, listed) => panic!("{}: expected {expected}, listed {listed:?}", case.name),
        }
    }
}

/// HauhauCS's Qwen3.8 27B MTP repository ships a FastMTP file: a `qwen35` prediction head alone,
/// declaring the target's metadata and `general.file_type` (Q3_K_M). Its header makes it a drafter,
/// so it is never a version; the engine doesn't bind a separate `qwen35` head, so the drafter list
/// shows it Rejected with the engine's reasons. Version labels come from each header's file type.
#[tokio::test(flavor = "multi_thread")]
async fn a_fastmtp_file_is_a_rejected_drafter_never_a_version() {
    const REPOSITORY: &str = "HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF";
    const REVISION: &str = "993a5971fda8f30dd1b7eb2654792ba4415c7460";
    const TARGET: &str = "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ3_XS.gguf";
    const FASTMTP: &str = "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-FastMTP-32K.gguf";
    let served = |path: &str| fixture_file(&format!("headers/{path}.gz"), path);
    let fixture = fixture_with(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::from([(
            REPOSITORY.to_owned(),
            StubRepository {
                commit: REVISION.to_owned(),
                files: vec![served(TARGET), served(FASTMTP)],
                card_base_models: Vec::new(),
            },
        )]),
    )
    .await;
    let repository = HuggingFaceRepositoryId::new(REPOSITORY.to_owned()).unwrap();
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: repository.clone(),
            revision: REVISION.to_owned(),
        })
        .await
        .expect("inspection");
    assert_eq!(
        inspection
            .versions
            .iter()
            .map(|version| version.label.as_str())
            .collect::<Vec<_>>(),
        ["IQ3_XS"],
        "{inspection:#?}"
    );

    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::HuggingFace {
                    repository,
                    commit: REVISION.to_owned(),
                },
                target: vec![TARGET.to_owned()],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    let fastmtp = candidates
        .iter()
        .find(|candidate| {
            matches!(&candidate.reference, DrafterReference::HuggingFace { path, .. } if path == FASTMTP)
        })
        .unwrap_or_else(|| panic!("the FastMTP drafter is listed: {candidates:#?}"));
    assert_eq!(fastmtp.category, DrafterCategory::NextToModel);
    let DrafterVerdict::Rejected { reasons, .. } = &fastmtp.verdict else {
        panic!("expected rejected, got {:?}", fastmtp.verdict);
    };
    assert!(
        reasons_match(
            reasons,
            &[
                serde_json::json!({ "WeightTypes": { "types": [{ "ggml_type": "I32", "tensor_count": 1 }] } }),
                serde_json::json!({ "DraftArchitecture": { "architecture": "qwen35" } }),
            ]
        ),
        "{reasons:?}"
    );
}

/// FadedRedStar's Qwen3.5 9B heretic repository ships MTP draft files that declare `qwen35` with a
/// prediction layer but hold no block, only the embedding and head. Their headers make them
/// drafters, so they are never versions (nor damaged versions), in the repository or in a folder;
/// the drafter list shows them Rejected with the engine's reason.
#[tokio::test(flavor = "multi_thread")]
async fn a_head_file_without_blocks_is_a_rejected_drafter_never_a_version() {
    const REPOSITORY: &str = "FadedRedStar/Qwen3.5-9B-heretic-GGUF";
    const REVISION: &str = "df0a5cba190b86ef81cc804bb24f7d6ccee4e83e";
    const TARGET: &str = "Qwen3.5-9B-heretic-Q4_K_M.gguf";
    const HEADS: [&str; 2] = [
        "mtp-Qwen3.5-9B-heretic-Q8_0.gguf",
        "mtp-Qwen3.5-9B-heretic-BF16.gguf",
    ];
    let served = |path: &str| fixture_file(&format!("headers/{path}.gz"), path);
    let fixture = fixture_with(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::from([(
            REPOSITORY.to_owned(),
            StubRepository {
                commit: REVISION.to_owned(),
                files: vec![served(TARGET), served(HEADS[0]), served(HEADS[1])],
                card_base_models: Vec::new(),
            },
        )]),
    )
    .await;
    let rejected_qwen35 = [serde_json::json!({ "DraftArchitecture": { "architecture": "qwen35" } })];
    let assert_heads_rejected =
        |candidates: &[magnitude_service_contracts::models::DrafterCandidate],
         is_head: &dyn Fn(&DrafterReference, &str) -> bool| {
            for head in HEADS {
                let listed = candidates
                    .iter()
                    .find(|candidate| is_head(&candidate.reference, head))
                    .unwrap_or_else(|| panic!("{head} is listed: {candidates:#?}"));
                assert_eq!(listed.category, DrafterCategory::NextToModel, "{head}");
                let DrafterVerdict::Rejected { reasons, .. } = &listed.verdict else {
                    panic!("{head}: expected rejected, got {:?}", listed.verdict);
                };
                assert!(reasons_match(reasons, &rejected_qwen35), "{head}: {reasons:?}");
            }
        };

    let repository = HuggingFaceRepositoryId::new(REPOSITORY.to_owned()).unwrap();
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: repository.clone(),
            revision: REVISION.to_owned(),
        })
        .await
        .expect("inspection");
    assert_eq!(
        inspection
            .versions
            .iter()
            .map(|version| version.label.as_str())
            .collect::<Vec<_>>(),
        ["Q4_K_M"],
        "{inspection:#?}"
    );
    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::HuggingFace {
                    repository,
                    commit: REVISION.to_owned(),
                },
                target: vec![TARGET.to_owned()],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    assert_heads_rejected(&candidates, &|reference, head| {
        matches!(reference, DrafterReference::HuggingFace { path, .. } if path == head)
    });

    let folder = tempfile::tempdir().expect("model folder");
    for name in [TARGET, HEADS[0], HEADS[1]] {
        let StubFile {
            header, size_bytes, ..
        } = served(name);
        let path = folder.path().join(name);
        std::fs::write(&path, &header).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(size_bytes)
            .unwrap();
    }
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::Local {
            path: folder.path().to_path_buf(),
        })
        .await
        .expect("folder inspection");
    assert_eq!(
        inspection
            .versions
            .iter()
            .flat_map(|version| version.files.iter().map(|file| file.path.as_str()))
            .collect::<Vec<_>>(),
        [TARGET],
        "{inspection:#?}"
    );
    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::Local {
                    path: folder.path().to_path_buf(),
                },
                target: vec![TARGET.to_owned()],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("folder drafter candidates")
        .candidates;
    assert_heads_rejected(&candidates, &|reference, head| {
        matches!(reference, DrafterReference::Local { path } if path.file_name().is_some_and(|name| name == head))
    });
}

/// A repository whose base model is a finetune of the catalog model's base reaches the catalog
/// model through two Hub lineage hops, and its catalog drafter is a lineage match.
#[tokio::test(flavor = "multi_thread")]
async fn two_hop_hub_lineage_matches_the_catalog_drafter() {
    let fixture = fixture(Vec::new()).await;
    let candidates = candidate_drafters(&fixture, PLAIN, '3').await;
    let catalog = candidates
        .iter()
        .find(|candidate| candidate.category == DrafterCategory::CuratedDrafter)
        .expect("the catalog drafter");
    assert_eq!(catalog.lineage, DrafterLineage::Lineage, "{candidates:#?}");
}

/// A drafter the user enters that shares no lineage with the model is labeled "Untested"; the
/// engine's verdict alone decides whether it can be chosen.
#[tokio::test(flavor = "multi_thread")]
async fn a_user_entered_drafter_without_lineage_is_untested() {
    let fixture = fixture(Vec::new()).await;
    let drafters = tempfile::tempdir().expect("drafter folder");
    let path = drafters.path().join("someone-dflash.gguf");
    write_complete(&path, &dflash(HIDDEN));
    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: hugging_face_candidate("vision/Llama-Vision-GGUF", 'e', "llama-Q8_0.gguf"),
            other: Some(path.to_string_lossy().into_owned()),
        })
        .await
        .expect("drafter candidates")
        .candidates;
    let entered = candidates
        .iter()
        .find(|candidate| candidate.category == DrafterCategory::Other)
        .expect("the entered drafter");
    assert_eq!(entered.lineage, DrafterLineage::None);
    assert_eq!(entered.label, "Untested");
    assert!(is_bound(&entered.verdict), "{:?}", entered.verdict);
}

struct NoModelEffects;

impl magnitude_service_contracts::models::ModelOptimizer for NoModelEffects {
    fn optimize_model(
        &self,
        _model_id: ModelId,
        _progress: Box<
            dyn Fn(magnitude_service_contracts::models::ModelOptimizationProgress) + Send + Sync,
        >,
    ) -> BoxFuture<'static, ()> {
        Box::pin(async {})
    }
}

impl magnitude_service_contracts::models::PackageRemover for NoModelEffects {
    fn remove_packages(
        &self,
        _package_ids: Vec<magnitude_service_contracts::models::ModelPackageId>,
        _loaded: magnitude_service_contracts::models::LoadedPackages,
    ) -> BoxFuture<'_, Result<u64, InventoryError>> {
        Box::pin(async { Err(InventoryError::Unsupported("no removal in tests".into())) })
    }
}

/// The service as it runs: the store scanning `local_models`, the unified local-models domain
/// over it, and the candidates enriching local models in the background.
struct LiveFixture {
    _directory: tempfile::TempDir,
    _hub: Arc<StubHub>,
    resolver: Arc<ModelDomainResolver>,
    assessor: Arc<ModelAssessor>,
    explore: Arc<dyn ExploreCatalog>,
    configurations: crate::configurations::ResolvedConfigurations,
    local: Arc<magnitude_service_models::ManagedLocalModels>,
    _candidates: Arc<ManagedModelCandidates>,
}

async fn live_fixture(local_models: LocalModelsConfiguration) -> LiveFixture {
    live_fixture_from(local_models, false, cpu_environment()).await
}

/// A live fixture whose catalog, with `qwen`, also lists Qwen3.5 4B with its DFlash drafter.
async fn live_fixture_from(
    local_models: LocalModelsConfiguration,
    qwen: bool,
    environment: Arc<AssessmentEnvironment>,
) -> LiveFixture {
    live_fixture_reaching(
        local_models,
        qwen,
        environment,
        LiveHub {
            reachable: true,
            ..LiveHub::default()
        },
    )
    .await
}

/// What a live fixture's Hub serves beyond the standard repositories, what this computer has
/// already read from it (repository snapshots, each at its revision, and their files' headers, as
/// inspecting a repository reads them), and whether it still answers once that is read, before
/// custom models are enriched.
#[derive(Default)]
struct LiveHub {
    repositories: BTreeMap<String, StubRepository>,
    snapshots_read: Vec<(&'static str, String)>,
    reachable: bool,
}

async fn live_fixture_reaching(
    local_models: LocalModelsConfiguration,
    qwen: bool,
    environment: Arc<AssessmentEnvironment>,
    live_hub: LiveHub,
) -> LiveFixture {
    let mut stub = hub();
    stub.repositories.extend(live_hub.repositories);
    if qwen {
        stub.repositories.extend(qwen_repositories());
    }
    let (endpoint, hub) = stub.serve();
    let directory = tempfile::tempdir().expect("temporary directory");
    let mut config = InventoryConfig::with_roots(
        directory.path().join("models"),
        directory.path().join("cache"),
    )
    .expect("inventory config");
    config.hub_endpoint = Some(endpoint);
    config.local_models = local_models;
    config.architectures = super::engine_architectures();
    let models = Arc::new(ManagedModelStore::open(config, std::sync::Arc::new(|_| Ok::<u64, std::convert::Infallible>(u64::MAX))).await.expect("model store"));
    models
        .ensure_model_inventory()
        .await
        .expect("location scan");
    let (mut catalog, _) = llama_test_catalog(&models).await;
    if qwen {
        catalog.models.push(qwen_catalog_model(&models).await);
    }
    for (repository, revision) in live_hub.snapshots_read {
        let snapshot = magnitude_service_models::pinned_hugging_face_repository(
            &models,
            HuggingFaceRepositoryRequest {
                repository: repository.to_owned(),
                revision,
            },
        )
        .await
        .expect("the snapshot is read");
        for file in &snapshot.gguf_files {
            models
                .classify_hugging_face_gguf(
                    &snapshot.repository,
                    &snapshot.commit,
                    file,
                    &super::engine_architectures(),
                    &[],
                )
                .await
                .expect("the file is classified");
        }
    }
    let lineage = CatalogLineage::new(Arc::clone(&models), catalog.clone());
    let resolver = ModelDomainResolver::new(Arc::clone(&models), catalog.clone());
    let downloads = Arc::new(
        magnitude_service_models::ManagedModelDownloads::open(Arc::clone(&models))
            .await
            .expect("downloads"),
    );
    let services = magnitude_service_models::managed_model_services(
        resolver.clone(),
        downloads,
        Arc::new(NoModelEffects),
        Arc::new(NoModelEffects),
    )
    .expect("model services");
    let release = Arc::new(ReleaseCatalog::without_material(catalog).expect("release catalog"));
    let assessor = Arc::new(ModelAssessor::new(Arc::clone(&models), resolver.clone(), release.clone(), environment));
    let candidates = ManagedModelCandidates::new(
        Arc::clone(&assessor),
        lineage,
        super::engine_architectures(),
        services.local.clone(),
        crate::assessment::HostDevice::new(&crate::device_lock::DeviceLock::default(), false),
    );
    hub.unreachable.store(!live_hub.reachable, Ordering::SeqCst);
    candidates.start_enrichment(resolver.clone());
    let configurations = crate::configurations::ResolvedConfigurations::new(
        Arc::clone(&models),
        directory.path().join("kernels"),
        magnitude_executor::platform::ReleaseRate::of_machine(None),
        crate::assessment::environment::ServingDevice::of(seismic::ExecutorSelector::HostCpu),
        Default::default(),
    );
    LiveFixture {
        _directory: directory,
        _hub: hub,
        resolver,
        assessor,
        explore: services.explore,
        configurations,
        local: services.local,
        _candidates: candidates,
    }
}

impl LiveFixture {
    /// Resolves the model for loading and opens its material as a worker does, returning the
    /// target and draft files it reads.
    fn load_files<'a>(&'a self, model_id: &'a ModelId) -> BoxFuture<'a, (PathBuf, Option<PathBuf>)> {
        Box::pin(async move {
            let configuration = self
                .resolver
                .serving_configuration(model_id)
                .expect("serving configuration");
            let resolved = self
                .configurations
                .resolve(&configuration)
                .await
                .expect("the model resolves for loading");
            magnitude_artifacts::Package::open_manifest(&resolved.manifest.package)
                .expect("the worker opens the files it is given");
            (
                resolved.manifest.package.target.path().to_path_buf(),
                resolved
                    .manifest
                    .package
                    .draft
                    .as_ref()
                    .map(|draft| draft.path().to_path_buf()),
            )
        })
    }

    /// Rescans every location, as a watch event does, then waits until the attached drafter of the
    /// custom model whose file is `file` is `expected` (its reference, and whether it serves).
    async fn rescan_until(
        &self,
        file: &std::path::Path,
        expected: Option<(&DrafterReference, bool)>,
        what: &str,
    ) -> LocalModel {
        self.local.refresh_local().await.expect("rescan");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
        loop {
            let listed = self.local.list_local().await.expect("local models");
            let model = listed
                .models
                .iter()
                .find(|model| model.files.first().is_some_and(|first| first.path == file))
                .unwrap_or_else(|| panic!("{what}: no model at {}", file.display()));
            let serves = matches!(
                self.resolver
                    .serving_configuration(&model.model_id)
                    .map(|configuration| configuration.bundle),
                Ok(ServableModelBundle::SpeculativeDecoding { .. })
            );
            let attached = model.drafter.as_ref().map(|drafter| {
                (
                    &drafter.reference,
                    drafter.state
                        == magnitude_service_contracts::models::AttachedDrafterState::Ready
                        && serves,
                )
            });
            if attached == expected {
                return model.clone();
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{what}: attached {attached:?}, recommended {:?}",
                model
                    .recommended_drafter
                    .as_ref()
                    .map(|candidate| &candidate.reference)
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    }
}

fn write_sparse(path: &std::path::Path, gguf: &Gguf) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let (header, length) = gguf.bytes();
    std::fs::write(path, header).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(length)
        .unwrap();
}

/// QA (Debian, round 3): a drafter added to a found model's folder was listed as recommended but
/// never attached until a restart, and once moved into a subfolder the model kept naming the
/// missing file and served without the catalog drafter that was on disk. The automatic drafter
/// follows every change to the files, live.
#[tokio::test(flavor = "multi_thread")]
async fn a_found_models_automatic_drafter_follows_its_folder_and_the_catalog_drafter_live() {
    let locations = tempfile::tempdir().expect("locations");
    let folder = locations.path().join("A");
    let drafters = locations.path().join("drafters");
    let model = folder.join("model-IQ3_XXS.gguf");
    write_sparse(&model, &llama_with_base("base/Llama"));
    let catalog_copy = drafters.join("catalog-dflash.gguf");
    write_sparse(&catalog_copy, &dflash(HIDDEN));
    let root = |path: &std::path::Path| magnitude_service_contracts::models::ModelRoot {
        kind: magnitude_service_contracts::models::ModelRootKind::Folder,
        path: path.to_path_buf(),
        enabled: true,
    };
    let fixture = live_fixture(LocalModelsConfiguration {
        roots: vec![root(&folder), root(&drafters)],
        ..LocalModelsConfiguration::default()
    })
    .await;
    let catalog = llama_test_drafter_ref();
    fixture
        .rescan_until(
            &model,
            Some((&catalog, true)),
            "the catalog drafter on disk",
        )
        .await;

    let beside = folder.join("dflash2.gguf");
    write_sparse(&beside, &dflash2());
    let in_folder = DrafterReference::Local {
        path: beside.clone(),
    };
    fixture
        .rescan_until(
            &model,
            Some((&in_folder, true)),
            "a drafter added to the folder takes over without a restart",
        )
        .await;

    let moved = folder.join("sub/dflash2.gguf");
    std::fs::create_dir_all(moved.parent().unwrap()).unwrap();
    std::fs::rename(&beside, &moved).unwrap();
    fixture
        .rescan_until(
            &model,
            Some((&catalog, true)),
            "moved into a subfolder, the drafter gives way to the catalog drafter on disk",
        )
        .await;

    std::fs::remove_file(&catalog_copy).unwrap();
    fixture
        .rescan_until(
            &model,
            Some((&catalog, false)),
            "without the catalog drafter on disk the model serves plain and offers it",
        )
        .await;

    std::fs::rename(&moved, &beside).unwrap();
    fixture
        .rescan_until(
            &model,
            Some((&in_folder, true)),
            "moved back, it attaches again",
        )
        .await;
}

/// QA (Arch, round 3): a copy of a model with its last 4 KiB changed (the same header, other
/// weights) is a second model, and it was offered and attached the "In this folder" drafter beside
/// the first model, in another folder. Each model's folder drafters come from its own folder.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_sharing_a_header_with_another_never_takes_the_drafter_in_its_folder() {
    let locations = tempfile::tempdir().expect("locations");
    let pair = locations.path().join("gemma-pair");
    let picked = locations.path().join("picked");
    let drafters = locations.path().join("drafters");
    let original = pair.join("model-Q8_0.gguf");
    write_sparse(&original, &llama_with_base("base/Llama"));
    let beside = pair.join("mtp-model-Q8_0.gguf");
    write_sparse(&beside, &dflash2());
    write_sparse(&drafters.join("catalog-dflash.gguf"), &dflash(HIDDEN));
    let copy = picked.join("model-Q8_0.gguf");
    std::fs::create_dir_all(&picked).unwrap();
    std::fs::copy(&original, &copy).unwrap();
    {
        use std::io::{Seek, SeekFrom};
        let mut file = std::fs::OpenOptions::new().write(true).open(&copy).unwrap();
        let length = file.metadata().unwrap().len();
        file.seek(SeekFrom::Start(length - 4096)).unwrap();
        file.write_all(&[0xff; 4096]).unwrap();
    }
    let root = |path: &std::path::Path| magnitude_service_contracts::models::ModelRoot {
        kind: magnitude_service_contracts::models::ModelRootKind::Folder,
        path: path.to_path_buf(),
        enabled: true,
    };
    let fixture = live_fixture(LocalModelsConfiguration {
        roots: vec![root(&pair), root(&picked), root(&drafters)],
        ..LocalModelsConfiguration::default()
    })
    .await;
    let in_pair = DrafterReference::Local {
        path: beside.clone(),
    };
    let catalog = llama_test_drafter_ref();

    let first = fixture
        .rescan_until(
            &original,
            Some((&in_pair, true)),
            "the pair keeps its drafter",
        )
        .await;
    let second = fixture
        .rescan_until(
            &copy,
            Some((&catalog, true)),
            "the copy with other weights takes the catalog drafter, never the pair's",
        )
        .await;
    assert_ne!(first.model_id, second.model_id, "two models");
    assert_eq!(
        second
            .recommended_drafter
            .as_ref()
            .map(|candidate| &candidate.reference),
        Some(&catalog)
    );
    let offered = fixture
        ._candidates
        .drafters(DrafterCandidatesRequest::Model {
            model_id: second.model_id.clone(),
            other: None,
            vision: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    assert!(
        offered
            .iter()
            .all(|candidate| candidate.category != DrafterCategory::NextToModel),
        "no drafter from another folder is offered: {offered:#?}"
    );
    let served = |model_id: &ModelId| match fixture
        .resolver
        .serving_configuration(model_id)
        .unwrap()
        .bundle
    {
        ServableModelBundle::SpeculativeDecoding { target, .. }
        | ServableModelBundle::Standalone { package: target, .. } => target.id,
    };
    assert_ne!(
        served(&first.model_id),
        served(&second.model_id),
        "each model serves its own weights"
    );
}

/// QA (Fedora and arm64, round 3): with the drafter's bytes in two places, moving the attached copy
/// into a subfolder switched the model to the catalog drafter (the same package, the other copy),
/// but every load kept the resolution of the moved file and failed until a restart. Moving the
/// target itself did the same. A resolution follows where its packages are now.
#[tokio::test(flavor = "multi_thread")]
async fn a_load_after_a_file_moves_reads_it_where_it_is_now_without_a_restart() {
    let locations = tempfile::tempdir().expect("locations");
    let folder = locations.path().join("lfm-own");
    let elsewhere = locations.path().join("lfm-imp");
    let other = locations.path().join("other");
    let model = folder.join("model-Q4_K_M.gguf");
    write_sparse(&model, &llama_with_base("base/Llama"));
    let beside = folder.join("folder-dflash.gguf");
    write_sparse(&beside, &dflash(HIDDEN));
    let copy = elsewhere.join("dflash-copy.gguf");
    write_sparse(&copy, &dflash(HIDDEN));
    std::fs::create_dir_all(&other).unwrap();
    let root = |path: &std::path::Path| magnitude_service_contracts::models::ModelRoot {
        kind: magnitude_service_contracts::models::ModelRootKind::Folder,
        path: path.to_path_buf(),
        enabled: true,
    };
    let fixture = live_fixture(LocalModelsConfiguration {
        roots: vec![root(&folder), root(&elsewhere), root(&other)],
        ..LocalModelsConfiguration::default()
    })
    .await;
    let in_folder = DrafterReference::Local {
        path: beside.clone(),
    };
    let catalog = llama_test_drafter_ref();

    let listed = fixture
        .rescan_until(&model, Some((&in_folder, true)), "the folder drafter")
        .await;
    let id = listed.model_id.clone();
    // The drafter package is one content in two places; the load reads one of them.
    let (target, read) = fixture.load_files(&id).await;
    assert_eq!(target, model);
    let read = read.expect("a draft");
    assert!(read == beside || read == copy, "{}", read.display());

    let moved = read
        .parent()
        .unwrap()
        .join("sub")
        .join(read.file_name().unwrap());
    std::fs::create_dir_all(moved.parent().unwrap()).unwrap();
    std::fs::rename(&read, &moved).unwrap();
    let attached = if read == beside { &catalog } else { &in_folder };
    fixture
        .rescan_until(&model, Some((attached, true)), "after the move")
        .await;
    let (target, draft) = fixture.load_files(&id).await;
    assert_eq!(target, model);
    let draft = draft.expect("a draft");
    assert_ne!(
        draft, read,
        "the load never reads the moved file's old path"
    );
    assert!(draft.exists(), "{}", draft.display());

    let relocated = other.join("model-Q4_K_M.gguf");
    std::fs::rename(&model, &relocated).unwrap();
    let listed = fixture
        .rescan_until(&relocated, Some((attached, true)), "the moved target")
        .await;
    assert_eq!(listed.model_id, id, "a moved file keeps its ID");
    let (target, draft) = fixture.load_files(&id).await;
    assert_eq!(target, relocated, "the target loads from its new path");
    assert!(draft.is_some_and(|draft| draft.exists()));
}

/// QA (Debian, round 3b): once a projector appeared beside a model, its target package changed
/// and the model showed "Drafter None" for half a minute while its drafter served. However the
/// target package changes, an attached drafter stays shown while the enrichment catches up.
#[tokio::test(flavor = "multi_thread")]
async fn a_projector_appearing_beside_a_model_never_shows_its_drafter_as_none() {
    let locations = tempfile::tempdir().expect("locations");
    let folder = locations.path().join("A");
    let model = folder.join("model-Q4_K_M.gguf");
    write_sparse(&model, &llama(7, Encoding::Q8_0));
    let beside = folder.join("dflash2.gguf");
    write_sparse(&beside, &dflash2());
    let fixture = live_fixture(LocalModelsConfiguration {
        roots: vec![magnitude_service_contracts::models::ModelRoot {
            kind: magnitude_service_contracts::models::ModelRootKind::Folder,
            path: folder.clone(),
            enabled: true,
        }],
        ..LocalModelsConfiguration::default()
    })
    .await;
    let in_folder = DrafterReference::Local {
        path: beside.clone(),
    };
    let before = fixture
        .rescan_until(&model, Some((&in_folder, true)), "the folder drafter")
        .await;

    write_sparse(&folder.join("mmproj-F16.gguf"), &projector());
    fixture.local.refresh_local().await.expect("rescan");
    // Until the enrichment has answered for the model's new target (the stub projector leaves the
    // engine nothing to bind, so its eventual answer offers no drafter), the drafter it had stays.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let mut pending_seen = 0;
    loop {
        let listed = fixture.local.list_local().await.expect("local models");
        let now = listed
            .models
            .iter()
            .find(|listed| listed.model_id == before.model_id)
            .expect("the model");
        assert!(now.projector.is_some(), "the projector is part of the model");
        let target = match fixture
            .resolver
            .serving_configuration(&now.model_id)
            .expect("serving configuration")
            .bundle
        {
            ServableModelBundle::SpeculativeDecoding { target, .. }
            | ServableModelBundle::Standalone { package: target, .. } => target.id.0,
        };
        if fixture
            ._candidates
            .enrichment
            .knows_key(&now.model_id, &target, FitChoice::default())
        {
            break;
        }
        pending_seen += 1;
        assert_eq!(
            now.drafter.as_ref().map(|drafter| &drafter.reference),
            Some(&in_folder),
            "while the new target is pending, the attached drafter is never shown as none"
        );
        assert!(std::time::Instant::now() < deadline, "the enrichment answers");
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    eprintln!("pending samples: {pending_seen}");
}

/// Arki05's shard-set repositories ship `skeleton.gguf`: a whole Qwen3.5 4B header (the real one)
/// whose directory declares 8.41 GB of tensor data, in a 10,968,000-byte file. It holds no weights,
/// so it is never a version, in the repository or in a folder; the model beside it is.
#[tokio::test(flavor = "multi_thread")]
async fn a_shard_set_skeleton_holding_no_weights_is_never_a_version() {
    const REPOSITORY: &str = "Arki05/Qwen3.5-4B-GGUF-shards";
    const REVISION: &str = "a3b39a557f0d8cf364f196911e0ba220ae0e48f2";
    const SKELETON: &str = "skeleton.gguf";
    const SKELETON_BYTES: u64 = 10_968_000;
    const TARGET: &str = "Qwen3.5-4B-Q3_K_M.gguf";
    let served = |path: &str| fixture_file(&format!("headers/{path}.gz"), path);
    let skeleton = StubFile {
        size_bytes: SKELETON_BYTES,
        ..served(SKELETON)
    };
    let target = served(TARGET);
    let fixture = fixture_with(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::from([(
            REPOSITORY.to_owned(),
            StubRepository {
                commit: REVISION.to_owned(),
                files: vec![skeleton.clone(), target.clone()],
                card_base_models: Vec::new(),
            },
        )]),
    )
    .await;
    let labels = |inspection: &magnitude_service_contracts::models::CandidateInspection| {
        inspection
            .versions
            .iter()
            .map(|version| version.label.clone())
            .collect::<Vec<_>>()
    };
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(REPOSITORY.to_owned()).unwrap(),
            revision: REVISION.to_owned(),
        })
        .await
        .expect("inspection");
    assert_eq!(labels(&inspection), ["Q3_K_M"], "{inspection:#?}");

    let folder = tempfile::tempdir().expect("model folder");
    for file in [&skeleton, &target] {
        let path = folder.path().join(&file.path);
        std::fs::write(&path, &file.header).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(file.size_bytes)
            .unwrap();
    }
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::Local {
            path: folder.path().to_path_buf(),
        })
        .await
        .expect("folder inspection");
    assert_eq!(labels(&inspection), ["Q3_K_M"], "{inspection:#?}");
}

// Fit with built-in heads ------------------------------------------------------------------------

const QWEN_TARGET: &str = "unsloth/Qwen3.5-4B-MTP-GGUF";
const QWEN_DRAFT: &str = "magnitudedev/Qwen3.5-4B-DFlash-GGUF";
const QWEN_COMMUNITY: &str = "community/Qwen3.5-4B-GGUF";
const QWEN_FILE: &str = "Qwen3.5-4B-UD-Q4_K_XL.gguf";
const QWEN_Q3_FILE: &str = "Qwen3.5-4B-Q3_K_M.gguf";
const QWEN_DRAFT_FILE: &str = "Qwen3.5-4B-DFlash-Q8_0.gguf";

/// The real Qwen3.5 4B headers, whose targets carry built-in MTP heads: the catalog target and
/// its DFlash drafter, and a community repository with the same UD-Q4_K_XL file and a Q3_K_M.
fn qwen_repositories() -> BTreeMap<String, StubRepository> {
    let served = |path: &str| fixture_file(&format!("headers/{path}.gz"), path);
    BTreeMap::from([
        (
            QWEN_TARGET.to_owned(),
            repository('1', vec![served(QWEN_FILE)], &["Qwen/Qwen3.5-4B"]),
        ),
        (
            QWEN_DRAFT.to_owned(),
            repository('2', vec![served(QWEN_DRAFT_FILE)], &["Qwen/Qwen3.5-4B"]),
        ),
        (
            QWEN_COMMUNITY.to_owned(),
            repository(
                '3',
                vec![served(QWEN_FILE), served(QWEN_Q3_FILE)],
                &["Qwen/Qwen3.5-4B"],
            ),
        ),
    ])
}

/// The catalog's Qwen3.5 4B, served with its DFlash drafter.
async fn qwen_catalog_model(models: &Arc<ManagedModelStore>) -> RecommendableModel {
    let (mut catalog, _) = llama_test_catalog(models).await;
    let mut model = catalog.models.remove(0);
    model.model_id = CatalogBaseId::new("qwen3.5-4b").unwrap();
    model.variant_id = CatalogVariantId::new("gguf:q4").unwrap();
    model.display_name = "Qwen3.5 4B".to_owned();
    model.configuration.bundle = ServableModelBundle::SpeculativeDecoding {
        target: hugging_face_package(models, QWEN_TARGET, QWEN_FILE).await,
        draft_source: SpeculativeDraftSource::Separate {
            draft: hugging_face_package(models, QWEN_DRAFT, QWEN_DRAFT_FILE).await,
        },
        method: SpeculativeMethod::DFlash,
        vision: VisionChoice::Auto,
    };
    model
}

fn qwen_catalog_id() -> ModelId {
    format!("hf:{QWEN_TARGET}/{QWEN_FILE}").parse().unwrap()
}

fn qwen36_catalog_id() -> ModelId {
    format!("hf:{QWEN36_TARGET}/{QWEN36_FILE}").parse().unwrap()
}

fn qwen38_catalog_id() -> ModelId {
    format!("hf:{QWEN38_TARGET}/{QWEN38_FILE}").parse().unwrap()
}

// Catalog drafters matched by shape ---------------------------------------------------------------

const QWEN36_TARGET: &str = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF";
const QWEN36_DRAFT: &str = "magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF";
const QWEN36_FILE: &str = "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf";
const QWEN36_DRAFT_FILE: &str = "Qwen3.6-35B-A3B-DFlash-Q8_0.gguf";
const QWEN38_TARGET: &str = "unsloth/Qwen3.8-27B-GGUF";
const QWEN38_DRAFT: &str = "magnitudedev/Qwen3.8-27B-DFlash2-GGUF";
const QWEN38_FILE: &str = "Qwen3.8-27B-UD-Q4_K_XL.gguf";
const QWEN38_DRAFT_FILE: &str = "Qwen3.8-27B-DFlash2-Q8_0.gguf";
/// Ollama's `qwen3.6:35b-a3b` model blob.
const OLLAMA_QWEN36_FILE: &str = "ollama-qwen3.6-35b-a3b.gguf";
/// lmstudio-community's Qwen3.6 27B: Qwen3.8 27B's shape and token table, another generation.
const QWEN36_27B_FILE: &str = "Qwen3.6-27B-Q4_K_M.gguf";

/// The real catalog targets of Qwen3.6 35B-A3B (with built-in MTP heads) and Qwen3.8 27B, and
/// their catalog drafters.
fn qwen_generation_repositories() -> BTreeMap<String, StubRepository> {
    let served = |path: &str| fixture_file(&format!("headers/{path}.gz"), path);
    BTreeMap::from([
        (
            QWEN36_TARGET.to_owned(),
            repository('7', vec![served(QWEN36_FILE)], &["Qwen/Qwen3.6-35B-A3B"]),
        ),
        (
            QWEN36_DRAFT.to_owned(),
            repository('8', vec![served(QWEN36_DRAFT_FILE)], &["Qwen/Qwen3.6-35B-A3B"]),
        ),
        (
            QWEN38_TARGET.to_owned(),
            repository('a', vec![served(QWEN38_FILE)], &["Qwen/Qwen3.8-27B"]),
        ),
        (
            QWEN38_DRAFT.to_owned(),
            repository('b', vec![served(QWEN38_DRAFT_FILE)], &["Qwen/Qwen3.8-27B"]),
        ),
    ])
}

/// A catalog model of the Qwen fixtures, served with its separate drafter.
async fn qwen_generation_catalog_model(
    models: &Arc<ManagedModelStore>,
    (id, display_name): (&str, &str),
    (target, target_file): (&str, &str),
    (draft, draft_file): (&str, &str),
    method: SpeculativeMethod,
) -> RecommendableModel {
    let mut model = qwen_catalog_model(models).await;
    model.model_id = CatalogBaseId::new(id).unwrap();
    model.display_name = display_name.to_owned();
    model.configuration.bundle = ServableModelBundle::SpeculativeDecoding {
        target: hugging_face_package(models, target, target_file).await,
        draft_source: SpeculativeDraftSource::Separate {
            draft: hugging_face_package(models, draft, draft_file).await,
        },
        method,
        vision: VisionChoice::Auto,
    };
    model
}

async fn qwen36_catalog_model(models: &Arc<ManagedModelStore>) -> RecommendableModel {
    qwen_generation_catalog_model(
        models,
        ("qwen3.6-35b-a3b", "Qwen3.6 35B-A3B"),
        (QWEN36_TARGET, QWEN36_FILE),
        (QWEN36_DRAFT, QWEN36_DRAFT_FILE),
        SpeculativeMethod::DFlash,
    )
    .await
}

async fn qwen38_catalog_model(models: &Arc<ManagedModelStore>) -> RecommendableModel {
    qwen_generation_catalog_model(
        models,
        ("qwen3.8-27b", "Qwen3.8 27B"),
        (QWEN38_TARGET, QWEN38_FILE),
        (QWEN38_DRAFT, QWEN38_DRAFT_FILE),
        SpeculativeMethod::DFlash2,
    )
    .await
}

/// A fixture serving the Qwen repositories and listing their catalog models, and a folder holding
/// only the shared fixture header `name`.
async fn found_qwen(name: &str) -> (Fixture, tempfile::TempDir) {
    found_qwen_with_weights(name, None).await
}

/// `found_qwen`, with the file's tensor data holding `weights`, a real file's weight sample, where
/// its header locates the sampled tensors.
async fn found_qwen_with_weights(
    name: &str,
    weights: Option<&str>,
) -> (Fixture, tempfile::TempDir) {
    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::new(),
        true,
        cpu_environment(),
    )
    .await;
    let folder = tempfile::tempdir().expect("model folder");
    let StubFile {
        header, size_bytes, ..
    } = fixture_file(&format!("headers/{name}.gz"), name);
    let contents = match weights {
        Some(weights) => with_weights(&header, weights),
        None => header,
    };
    write_complete_bytes(&folder.path().join(name), &contents, size_bytes);
    (fixture, folder)
}

/// A file's leading bytes: `header`, then zeros but where it locates the tensors a weight sample
/// reads, which hold `weights`, a real file's weight sample.
fn with_weights(header: &[u8], weights: &str) -> Vec<u8> {
    let directory = magnitude_artifacts::gguf::read_header(header.to_vec()).expect("GGUF header");
    let reads = WeightSample::reads(&directory);
    let mut bytes = header.to_vec();
    for (tensor, values) in weight_sample(weights).tensors() {
        let read = reads
            .iter()
            .find(|read| read.tensor == tensor)
            .expect("a sampled F32 tensor");
        let start = usize::try_from(read.start).unwrap();
        let end = start + values.len() * 4;
        if bytes.len() < end {
            bytes.resize(end, 0);
        }
        for (index, value) in values.iter().enumerate() {
            bytes[start + index * 4..start + index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// The variant a found file is shown as, and its drafter candidates.
async fn found_variant_and_drafters(
    fixture: &Fixture,
    folder: &std::path::Path,
    name: &str,
) -> (
    Option<ModelId>,
    Vec<magnitude_service_contracts::models::DrafterCandidate>,
) {
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::Local {
            path: folder.join(name),
        })
        .await
        .expect("inspection");
    let drafters = drafters_of(
        fixture,
        ModelCandidate {
            source: CandidateSource::Local {
                path: folder.to_path_buf(),
            },
            target: vec![name.to_owned()],
            projector: None,
            drafter: None,
            context: ContextChoice::Auto,
        },
    )
    .await;
    (inspection.variant_of, drafters)
}

/// Ollama's `qwen3.6:35b-a3b` declares no lineage, writes a zero dense `feed_forward_length`, and
/// writes its tokenizer's audio and padding entries as `[PAD<n>]`, so its token table is not the
/// catalog target's though its shape is. As a variant of the catalog Qwen3.6 35B-A3B, it is
/// offered that model's DFlash drafter, which binds, ahead of its built-in heads; with nothing
/// but its shape to go on, the drafter is untested and never chosen automatically.
#[tokio::test(flavor = "multi_thread")]
async fn a_variant_without_lineage_is_offered_its_catalog_drafter_as_untested() {
    let (fixture, blobs) = found_qwen(OLLAMA_QWEN36_FILE).await;
    let (variant_of, candidates) =
        found_variant_and_drafters(&fixture, blobs.path(), OLLAMA_QWEN36_FILE).await;
    assert_eq!(variant_of, Some(qwen36_catalog_id()));
    let listed = candidates
        .iter()
        .map(|candidate| {
            (
                candidate.category,
                candidate.reference.clone(),
                candidate.lineage,
                candidate.method.clone(),
                is_bound(&candidate.verdict),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        listed,
        [
            (
                DrafterCategory::CuratedDrafter,
                qwen36_drafter_ref(),
                DrafterLineage::Fingerprint,
                Some(SpeculativeMethod::DFlash),
                true,
            ),
            (
                DrafterCategory::BuiltIn,
                DrafterReference::Embedded,
                DrafterLineage::Exact,
                Some(SpeculativeMethod::Mtp),
                true,
            ),
        ],
        "{candidates:#?}"
    );
    assert_eq!(candidates[0].label, "Untested · Trained for Qwen3.6 35B-A3B");
    assert!(!candidates[0].automatic, "{candidates:#?}");
}

/// The same Ollama blob holding its real weights: its early normalization weights are the catalog
/// Qwen3.6 35B-A3B target's bit for bit, which is lineage the header can't state, so the catalog
/// DFlash drafter is known to work and chosen automatically, ahead of the built-in heads.
#[tokio::test(flavor = "multi_thread")]
async fn a_variant_carrying_its_catalog_models_weights_gets_its_catalog_drafter_automatically() {
    let (fixture, blobs) =
        found_qwen_with_weights(OLLAMA_QWEN36_FILE, Some("ollama-qwen3.6-35b-a3b")).await;
    let (variant_of, candidates) =
        found_variant_and_drafters(&fixture, blobs.path(), OLLAMA_QWEN36_FILE).await;
    assert_eq!(variant_of, Some(qwen36_catalog_id()));
    let catalog = &candidates[0];
    assert_eq!(
        (
            catalog.category,
            catalog.lineage,
            catalog.label.as_str(),
            is_bound(&catalog.verdict)
        ),
        (
            DrafterCategory::CuratedDrafter,
            DrafterLineage::Lineage,
            "Trained for Qwen3.6 35B-A3B",
            true
        ),
        "{candidates:#?}"
    );
    assert_eq!(
        preselected(&candidates).reference,
        qwen36_drafter_ref(),
        "{candidates:#?}"
    );
}

/// A Hub file without declared lineage is sampled by range requests: the Ollama blob's weights
/// re-uploaded get the catalog Qwen3.6 35B-A3B DFlash automatically as lineage, and Qwen3.6 27B,
/// whose weights are not Qwen3.8 27B's, is only offered its DFlash2 as untested.
#[tokio::test(flavor = "multi_thread")]
async fn a_hub_files_weights_are_sampled_for_its_catalog_drafter() {
    let weighted = |name: &str, weights: &str| {
        let file = fixture_file(&format!("headers/{name}.gz"), name);
        StubFile {
            header: with_weights(&file.header, weights),
            ..file
        }
    };
    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::from([
            (
                "someone/Qwen3.6-35B-A3B-GGUF".to_owned(),
                repository(
                    'c',
                    vec![weighted(OLLAMA_QWEN36_FILE, "ollama-qwen3.6-35b-a3b")],
                    &[],
                ),
            ),
            (
                "someone/Qwen3.6-27B-GGUF".to_owned(),
                repository(
                    'd',
                    vec![weighted(QWEN36_27B_FILE, "Qwen3.6-27B-Q4_K_M")],
                    &[],
                ),
            ),
        ]),
        true,
        cpu_environment(),
    )
    .await;
    let catalog_drafter = |candidates: &[magnitude_service_contracts::models::DrafterCandidate]| {
        candidates
            .iter()
            .find(|candidate| candidate.category == DrafterCategory::CuratedDrafter)
            .map(|candidate| (candidate.lineage, candidate.automatic, candidate.label.clone()))
    };
    let same_weights = drafters_of(
        &fixture,
        hugging_face_candidate("someone/Qwen3.6-35B-A3B-GGUF", 'c', OLLAMA_QWEN36_FILE),
    )
    .await;
    assert_eq!(
        catalog_drafter(&same_weights),
        Some((
            DrafterLineage::Lineage,
            true,
            "Trained for Qwen3.6 35B-A3B".to_owned()
        )),
        "{same_weights:#?}"
    );
    let other_generation = drafters_of(
        &fixture,
        hugging_face_candidate("someone/Qwen3.6-27B-GGUF", 'd', QWEN36_27B_FILE),
    )
    .await;
    assert_eq!(
        catalog_drafter(&other_generation),
        None,
        "{other_generation:#?}"
    );
}

/// Qwen3.6 27B has every fingerprinted dimension and the token table of Qwen3.8 27B, so it is shown
/// as its variant, and Qwen3.8 27B's DFlash2 binds to it; but that drafter was trained on another
/// generation's hidden states and slows it down. When its real weights are sampled and explicitly
/// reject Qwen3.8 27B's lineage, no cross-generation catalog drafter is offered at all; when no
/// weight sample is available, a shape-only match never makes it automatic.
#[tokio::test(flavor = "multi_thread")]
async fn a_catalog_drafter_matched_by_shape_alone_is_never_automatic() {
    let (rejected_fixture, rejected_folder) =
        found_qwen_with_weights(QWEN36_27B_FILE, Some("Qwen3.6-27B-Q4_K_M")).await;
    let (variant_of, rejected_candidates) =
        found_variant_and_drafters(&rejected_fixture, rejected_folder.path(), QWEN36_27B_FILE)
            .await;
    assert_eq!(variant_of, Some(qwen38_catalog_id()));
    assert!(
        rejected_candidates.is_empty(),
        "explicit weight-lineage rejection must not fall back to shape-only catalog drafter: {rejected_candidates:#?}"
    );

    let (shape_only_fixture, shape_only_folder) =
        found_qwen_with_weights(QWEN36_27B_FILE, None).await;
    let (variant_of, candidates) = found_variant_and_drafters(
        &shape_only_fixture,
        shape_only_folder.path(),
        QWEN36_27B_FILE,
    )
    .await;
    assert_eq!(variant_of, Some(qwen38_catalog_id()));
    let listed = candidates
        .iter()
        .map(|candidate| {
            (
                candidate.category,
                candidate.lineage,
                candidate.method.clone(),
                is_bound(&candidate.verdict),
                candidate.automatic,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        listed,
        [(
            DrafterCategory::CuratedDrafter,
            DrafterLineage::Fingerprint,
            Some(SpeculativeMethod::DFlash2),
            true,
            false,
        )],
        "{candidates:#?}"
    );
}

/// What a file needs on the standard CPU environment served plain, with its built-in heads, and
/// with the catalog DFlash: each composition's required bytes.
struct Requirements {
    plain: u64,
    heads: u64,
    dflash: u64,
}

impl Requirements {
    /// What the model needs served plain, with its heads and with the catalog DFlash, each at the
    /// smallest served context: whether a drafter keeps a model fitting is judged there, since
    /// above it the model is served at a smaller context instead.
    async fn of(file: &str) -> Self {
        let standard = fixture_from(
            Vec::new(),
            LocalModelsConfiguration::default(),
            false,
            BTreeMap::new(),
            true,
            cpu_environment(),
        )
        .await;
        let ModelAssessment::Fits { memory, .. } = standard
            .candidates
            .assess_candidate(hugging_face_candidate(QWEN_COMMUNITY, '3', file))
            .await
            .expect("assessment")
        else {
            panic!("everything fits the standard host");
        };
        let capacity = memory.first().expect("a memory domain").capacity_bytes;
        let plain = Self::required_at_floor(file, capacity, None).await;
        let heads = Self::required_at_floor(
            file,
            capacity,
            Some(CandidateDrafter {
                reference: DrafterReference::Embedded,
                method: SpeculativeMethod::Mtp,
            }),
        )
        .await;
        let dflash = Self::required_at_floor(
            file,
            capacity,
            Some(CandidateDrafter {
                reference: qwen_drafter_ref(),
                method: SpeculativeMethod::DFlash,
            }),
        )
        .await;
        assert!(
            plain < heads.min(dflash),
            "the heads and the drafter each need more than the model served plain"
        );
        Self {
            plain,
            heads,
            dflash,
        }
    }

    /// What `file` needs with `drafter` at the smallest served context: from a host that may use
    /// `capacity`, each budget is set just below what the last assessment required, until the
    /// model is served at the floor.
    fn required_at_floor(
        file: &str,
        capacity: u64,
        drafter: Option<CandidateDrafter>,
    ) -> BoxFuture<'_, u64> {
        Box::pin(async move {
            let mut budget = capacity;
            loop {
                let fixture = fixture_from(
                    Vec::new(),
                    LocalModelsConfiguration::default(),
                    false,
                    BTreeMap::new(),
                    true,
                    budget_environment(budget),
                )
                .await;
                let assessment = fixture
                    .candidates
                    .assess_candidate(ModelCandidate {
                        drafter: drafter.clone(),
                        ..hugging_face_candidate(QWEN_COMMUNITY, '3', file)
                    })
                    .await
                    .expect("assessment");
                let ModelAssessment::Fits { served, memory, .. } = &assessment else {
                    panic!("it fits within the budget of its last context: {assessment:?}");
                };
                let required = memory.first().expect("a memory domain").required_bytes;
                if served.context_length == magnitude_engine::assessment::SERVED_CONTEXT_FLOOR {
                    return required;
                }
                budget = required - 1;
            }
        })
    }

    /// A CPU environment whose host may use halfway between serving plain and serving with the
    /// cheaper drafter at the smallest context: the model fits plain and with neither its heads
    /// nor the DFlash.
    fn between(&self) -> Arc<AssessmentEnvironment> {
        self.with_budget((self.plain + self.heads.min(self.dflash)) / 2)
    }

    /// A CPU environment whose host may use a little less than serving plain needs: the model
    /// fits neither plain nor with its heads or the DFlash.
    fn short(&self) -> Arc<AssessmentEnvironment> {
        self.with_budget(self.plain - (self.heads.min(self.dflash) - self.plain) / 2)
    }

    fn with_budget(&self, budget: u64) -> Arc<AssessmentEnvironment> {
        budget_environment(budget)
    }
}

/// A CPU environment whose host may use `budget`: its host RAM bound by a limit of `budget`
/// bytes, as a cgroup or job binds it, so every plan's host demand fits within it.
fn budget_environment(budget: u64) -> Arc<AssessmentEnvironment> {
    let catalog = seismic::Devices::discover(&[]).expect("device catalog");
    let release = magnitude_executor::platform::ReleaseRate::new(1e9);
    let mut structure = magnitude_engine::assessment::AssessmentStructure::discover(
        &catalog,
        magnitude_executor::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        None,
        release,
        crate::assessment::environment::serving_policy(),
        magnitude_engine::options::standard_service_limits(),
    )
    .expect("the CPU backend is selectable");
    let host = &mut structure.status.sample.host;
    host.total = budget;
    host.reclaim_band = host.reclaim_band.min(budget);
    // Keep the host sample invariant (`supply.total() <= total`) when capping
    // `total` below the test host's physical RAM.
    host.supply = seismic::Supply {
        free_beyond_target: i64::try_from(budget).unwrap_or(i64::MAX),
        clean_cache: 0,
        cold_reclaimable: 0,
    };
    let selected = &structure.selected;
    structure.selected = magnitude_executor::platform::selected(
        &structure.topology,
        &structure.status,
        &release,
        selected.info.clone(),
        selected.graph_cost,
    );
    Arc::new(
        AssessmentEnvironment::new(
            Arc::new(structure),
            magnitude_engine::assessment::Measurements::Pending(
                magnitude_executor::assessment::PendingPrices::standing(
                    magnitude_executor::assessment::PointRequest::Costs(magnitude_executor::assessment::CostWalk::Required),
                ),
            ),
        )
        .expect("the CPU environment"),
    )
}

/// QA (Windows CUDA 8 GB, round 3b): a found Qwen3.5 4B with built-in MTP heads fit served plain,
/// yet its catalog DFlash was preselected and attached and the load was refused: whether it fits
/// "without a drafter" was judged with its heads. A drafter that would push a model that fits
/// plain out of fitting is never automatic, for a file from any repository, the exact catalog
/// target and the catalog model alike; a version's verdict is then the model served plain.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_fits_only_served_plain_gets_no_automatic_drafter_even_with_built_in_heads() {
    let requirements = Requirements::of(QWEN_FILE).await;
    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::new(),
        true,
        requirements.between(),
    )
    .await;
    let drafters = |repository: &'static str, seed: char| {
        let candidates = Arc::clone(&fixture.candidates);
        async move {
            candidates
                .drafters(DrafterCandidatesRequest::Candidate {
                    candidate: hugging_face_candidate(repository, seed, QWEN_FILE),
                    other: None,
                })
                .await
                .expect("drafter candidates")
                .candidates
        }
    };

    let community = drafters(QWEN_COMMUNITY, '3').await;
    for category in [DrafterCategory::CuratedDrafter, DrafterCategory::BuiltIn] {
        let listed = community
            .iter()
            .find(|candidate| candidate.category == category)
            .unwrap_or_else(|| panic!("{category:?} is listed: {community:#?}"));
        assert!(is_bound(&listed.verdict), "{category:?} binds: {listed:?}");
        assert!(!listed.automatic, "{category:?} would stop the model fitting");
    }
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(QWEN_COMMUNITY.to_owned()).unwrap(),
            revision: commit('3'),
        })
        .await
        .expect("inspection");
    let verdict = version(&inspection, QWEN_FILE).assessment.clone();
    assert!(
        matches!(verdict, Some(ModelAssessment::Fits { .. })),
        "adding it installs the model served plain, which fits: {verdict:?}"
    );

    let exact = drafters(QWEN_TARGET, '1').await;
    assert_eq!(
        exact
            .iter()
            .map(|candidate| candidate.category)
            .collect::<Vec<_>>(),
        [DrafterCategory::CuratedDrafter, DrafterCategory::BuiltIn],
        "{exact:#?}"
    );
    for candidate in &exact {
        assert!(is_bound(&candidate.verdict));
        assert!(
            !candidate.automatic,
            "the exact catalog target serves plain"
        );
    }
    assert_eq!(
        fixture
            .candidates
            .recommended_drafter(&qwen_catalog_id())
            .await
            .expect("recommendation"),
        None,
        "the catalog model serves plain"
    );
    assert_eq!(
        fixture
            .candidates
            .explore_drafter_withheld(&qwen_catalog_id()).await.expect("explore drafter fit"), true,
        "served plain, never with heads that would stop it fitting"
    );
}

/// QA (V710 27 GB, round 4): Qwen3.6 35B-A3B MXFP4 needed 83.5 MB more served plain, yet Auto
/// attached its catalog DFlash and the refusal asked for 1.4 GB more. When the model doesn't fit
/// served plain, no drafter is automatic, for a file from any repository, the exact catalog target
/// and the catalog model alike; each stays listed with its verdict, and the shortfall reported is
/// the model's own.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_does_not_fit_served_plain_gets_no_automatic_drafter() {
    let requirements = Requirements::of(QWEN_FILE).await;
    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::new(),
        true,
        requirements.short(),
    )
    .await;
    let drafters = |repository: &'static str, seed: char| {
        let candidates = Arc::clone(&fixture.candidates);
        async move {
            candidates
                .drafters(DrafterCandidatesRequest::Candidate {
                    candidate: hugging_face_candidate(repository, seed, QWEN_FILE),
                    other: None,
                })
                .await
                .expect("drafter candidates")
                .candidates
        }
    };

    for (repository, seed) in [(QWEN_COMMUNITY, '3'), (QWEN_TARGET, '1')] {
        let listed = drafters(repository, seed).await;
        for category in [DrafterCategory::CuratedDrafter, DrafterCategory::BuiltIn] {
            let candidate = listed
                .iter()
                .find(|candidate| candidate.category == category)
                .unwrap_or_else(|| panic!("{category:?} is listed: {listed:#?}"));
            assert!(is_bound(&candidate.verdict), "{category:?} binds: {candidate:?}");
            assert!(
                !candidate.automatic,
                "{repository}: {category:?} is not automatic for a model that doesn't fit plain"
            );
        }
    }

    let plain = fixture
        .candidates
        .assess_candidate(hugging_face_candidate(QWEN_COMMUNITY, '3', QWEN_FILE))
        .await
        .expect("plain assessment");
    let ModelAssessment::DoesNotFit {
        deficit_bytes: plain_deficit,
        ..
    } = plain
    else {
        panic!("the model doesn't fit served plain: {plain:?}");
    };
    let inspection = fixture
        .candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(QWEN_COMMUNITY.to_owned()).unwrap(),
            revision: commit('3'),
        })
        .await
        .expect("inspection");
    let verdict = version(&inspection, QWEN_FILE).assessment.clone();
    assert!(
        matches!(
            verdict,
            Some(ModelAssessment::DoesNotFit { deficit_bytes, .. }) if deficit_bytes == plain_deficit
        ),
        "the shortfall reported is the model's own, {plain_deficit} bytes: {verdict:?}"
    );

    assert_eq!(
        fixture
            .candidates
            .recommended_drafter(&qwen_catalog_id())
            .await
            .expect("recommendation"),
        None,
        "the catalog model is recommended no drafter"
    );
    assert_eq!(
        fixture
            .candidates
            .explore_drafter_withheld(&qwen_catalog_id()).await.expect("explore drafter fit"), true,
        "the catalog model is served plain"
    );
}

/// QA (mac-m4, round 3c): the catalog's Qwen3.5 4B, its exact target found in a Hugging Face
/// cache and its DFlash drafter not yet downloaded, served plain although its target has built-in
/// MTP heads, while a found non-catalog Qwen3.5 4B in the same state drafted with its heads. A
/// catalog model lists its built-in heads after its catalog drafter, and they serve while that
/// drafter is not on this computer.
#[tokio::test(flavor = "multi_thread")]
async fn a_catalog_model_with_built_in_heads_serves_them_while_its_catalog_drafter_is_missing() {
    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::new(),
        true,
        cpu_environment(),
    )
    .await;
    let catalog = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Model {
            model_id: qwen_catalog_id(),
            other: None,
            vision: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    assert_eq!(
        catalog
            .iter()
            .map(|candidate| (candidate.category, candidate.automatic))
            .collect::<Vec<_>>(),
        [
            (DrafterCategory::CuratedDrafter, true),
            (DrafterCategory::BuiltIn, true)
        ],
        "{catalog:#?}"
    );
    assert_eq!(
        fixture
            .candidates
            .recommended_drafter(&qwen_catalog_id())
            .await
            .expect("recommendation")
            .map(|candidate| candidate.category),
        Some(DrafterCategory::CuratedDrafter),
        "the catalog drafter stays the one recommended"
    );
    assert_eq!(
        fixture
            .candidates
            .explore_drafter_withheld(&qwen_catalog_id()).await.expect("explore drafter fit"), false
    );
}

/// Regression: assessing an explicit Hugging Face drafter (`chosen_candidate` -> `other_drafter` ->
/// `drafter_verdict` with `ModelMethod::Auto`) against a catalog target backed by in-memory
/// `ReleaseBundleHeaders` (virtual `target/...` paths not on disk) must resolve the target header
/// from `ReleaseBundleHeaders` rather than failing `std::fs::metadata("target/...")` with
/// `NotFound` / Windows `os error 3`, and `enrich_model` must also reuse an already-assessed
/// non-automatic candidate on `Reach::Local`.
#[tokio::test(flavor = "multi_thread")]
async fn explicit_hf_drafter_against_release_bundle_catalog_target_resolves() {
    use super::Reach;
    use magnitude_service_contracts::models::DrafterChoice;
    let requirements = Requirements::of(QWEN_FILE).await;
    let budget = (requirements.heads + requirements.dflash) / 2;
    let dflash_ref = DrafterReference::HuggingFace {
        repository: HuggingFaceRepositoryId::new(QWEN_DRAFT.to_owned()).unwrap(),
        commit: commit('2'),
        path: QWEN_DRAFT_FILE.to_owned(),
    };
    let local_models = LocalModelsConfiguration {
        drafters: vec![magnitude_service_contracts::models::DrafterAttachment {
            model_id: qwen_catalog_id(),
            drafter: DrafterChoice::Reference {
                reference: dflash_ref.clone(),
            },
        }],
        ..LocalModelsConfiguration::default()
    };
    let fixture = fixture_from(
        Vec::new(),
        local_models.clone(),
        false,
        BTreeMap::new(),
        true,
        requirements.with_budget(budget),
    )
    .await;
    let catalog = fixture.assessor.release_catalog().catalog().clone();
    let qwen_model = catalog
        .models
        .iter()
        .find(|model| model.model_id.as_str() == "qwen3.5-4b")
        .expect("qwen catalog model")
        .clone();
    let target_file = fixture_file(&format!("headers/{QWEN_FILE}.gz"), QWEN_FILE);
    let draft_file = fixture_file(&format!("headers/{QWEN_DRAFT_FILE}.gz"), QWEN_DRAFT_FILE);
    let release = Arc::new(
        ReleaseCatalog::without_material(catalog.clone())
            .expect("release catalog")
            .with_bundle_headers(
                &qwen_model,
                BTreeMap::from([(PathBuf::from(QWEN_FILE), target_file.header)]),
                BTreeMap::from([(PathBuf::from(QWEN_DRAFT_FILE), draft_file.header)]),
            )
            .expect("release bundle headers"),
    );
    assert!(
        release
            .bundle_headers(&qwen_model.configuration.bundle)
            .expect("bundle headers")
            .is_some(),
        "catalog target must use virtual ReleaseBundleHeaders paths"
    );
    let resolver = ModelDomainResolver::new(Arc::clone(&fixture.models), catalog);
    let assessor = Arc::new(ModelAssessor::new(
        Arc::clone(&fixture.models),
        resolver,
        release,
        requirements.with_budget(budget),
    ));
    let candidates = ManagedModelCandidates::new(
        assessor,
        Arc::clone(&fixture.lineage),
        super::engine_architectures(),
        Arc::new(StubLocal(Vec::new(), local_models)),
        crate::assessment::HostDevice::new(&crate::device_lock::DeviceLock::default(), false),
    );

    // 1. Direct `chosen_candidate` (`other_drafter` -> `drafter_verdict`) with virtual target
    //    paths and an empty `listed` slice must resolve via `StoredHeaders::release`.
    let target = candidates
        .model_target(&qwen_catalog_id(), Reach::Hub)
        .await
        .expect("catalog target");
    assert!(
        !target.material.target_shards[0].exists(),
        "virtual ReleaseBundleHeaders target path must not exist on disk: {:?}",
        target.material.target_shards
    );
    let checked = candidates
        .chosen_candidate(
            &candidates.assessor.environment(),
            &target,
            ContextChoice::Auto,
            &dflash_ref,
            &[],
            crate::assessment::assessor::AssessmentAdmission::Interactive,
        )
        .await
        .expect("chosen_candidate must assess explicit HF drafter against ReleaseBundleHeaders");
    assert!(
        matches!(
            checked.verdict,
            DrafterVerdict::Bound {
                method: SpeculativeMethod::DFlash,
                ..
            }
        ),
        "expected Bound(DFlash), got {:?}",
        checked.verdict
    );
    assert_eq!(
        checked.withheld_reason,
        Some(magnitude_service_contracts::models::DrafterWithheldReason::DoesNotFit),
        "explicit HF drafter that exceeds budget must report DoesNotFit"
    );

    // 2. `enrich_model` on `Reach::Local` reuses the already-assessed non-automatic DFlash
    //    candidate without failing or requiring a Hub round-trip.
    let enriched = candidates
        .enrich_model(&qwen_catalog_id(), Reach::Local)
        .await
        .expect("local enrichment");
    let chosen = enriched
        .chosen
        .expect("non-automatic chosen drafter must populate enriched.chosen on Reach::Local");
    assert_eq!(chosen.reference, dflash_ref);
    assert!(
        matches!(
            chosen.verdict,
            DrafterVerdict::Bound {
                method: SpeculativeMethod::DFlash,
                ..
            }
        ),
        "expected Bound(DFlash), got {:?}",
        chosen.verdict
    );
}

/// Callout 2 regression: an explicit `DrafterReference::Local` evaluated via `other_drafter`
/// must flow through the single-owner drafter fit verdict, reporting
/// `withheld_reason == Some(DrafterWithheldReason::DoesNotFit)` when it does not fit and
/// `None` when it fits.
#[tokio::test(flavor = "multi_thread")]
async fn explicit_local_drafter_reports_does_not_fit_when_tight_and_none_when_roomy() {
    use super::Reach;
    let requirements = Requirements::of(QWEN_FILE).await;
    let dir = tempfile::tempdir().expect("tempdir");
    let local_draft = dir.path().join(QWEN_DRAFT_FILE);
    write_fixture_sparse(&local_draft, QWEN_DRAFT_FILE);
    let local_ref = DrafterReference::Local {
        path: local_draft.clone(),
    };

    for (label, budget, expected_withheld) in [
        (
            "tight (does not fit)",
            (requirements.heads + requirements.dflash) / 2,
            Some(magnitude_service_contracts::models::DrafterWithheldReason::DoesNotFit),
        ),
        (
            "roomy (fits)",
            requirements.dflash.saturating_add(1 << 30),
            None,
        ),
    ] {
        let fixture = fixture_from(
            Vec::new(),
            LocalModelsConfiguration::default(),
            false,
            BTreeMap::new(),
            true,
            requirements.with_budget(budget),
        )
        .await;
        let target = fixture
            .candidates
            .model_target(&qwen_catalog_id(), Reach::Local)
            .await
            .expect("catalog target");
        let checked = fixture
            .candidates
            .chosen_candidate(
                &fixture.candidates.assessor.environment(),
                &target,
                ContextChoice::Auto,
                &local_ref,
                &[],
                crate::assessment::assessor::AssessmentAdmission::Interactive,
            )
            .await
            .expect("chosen_candidate must assess explicit local drafter");
        assert_eq!(checked.reference, local_ref, "{label}");
        assert!(!checked.automatic, "{label}: explicit Other drafter is never automatic");
        assert!(
            matches!(
                checked.verdict,
                DrafterVerdict::Bound {
                    method: SpeculativeMethod::DFlash,
                    ..
                }
            ),
            "{label}: expected Bound(DFlash), got {:?}",
            checked.verdict
        );
        assert_eq!(
            checked.withheld_reason, expected_withheld,
            "{label}: DrafterReference::Local withheld_reason mismatch"
        );
    }
}

/// When a catalog/curated DFlash drafter doesn't fit on this computer (`automatic == false`) but
/// built-in MTP heads DO fit (`automatic == true`), `enrich_model` selects the built-in heads and
/// must NOT report `drafter_withheld: true` (the model is drafting with MTP, not running plain).
#[tokio::test(flavor = "multi_thread")]
async fn built_in_heads_fitting_when_curated_drafter_does_not_clears_drafter_withheld() {
    use super::Reach;
    let requirements = Requirements::of(QWEN_FILE).await;
    assert!(
        requirements.heads < requirements.dflash,
        "built-in MTP heads ({}) must require less memory than DFlash ({})",
        requirements.heads,
        requirements.dflash
    );
    let budget = (requirements.heads + requirements.dflash) / 2;
    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::new(),
        true,
        requirements.with_budget(budget),
    )
    .await;
    let enriched = fixture
        .candidates
        .enrich_model(&qwen_catalog_id(), Reach::Local)
        .await
        .expect("enrichment");
    assert_eq!(
        enriched
            .drafters
            .iter()
            .map(|candidate| candidate.category)
            .collect::<Vec<_>>(),
        [DrafterCategory::BuiltIn],
        "built-in MTP heads remain automatic when DFlash doesn't fit: {enriched:#?}"
    );
    assert!(
        !enriched.drafter_withheld(),
        "drafter_withheld must be false when BuiltIn MTP heads are automatic: {enriched:#?}"
    );
}

fn folder_root(path: &std::path::Path) -> magnitude_service_contracts::models::ModelRoot {
    magnitude_service_contracts::models::ModelRoot {
        kind: magnitude_service_contracts::models::ModelRootKind::Folder,
        path: path.to_path_buf(),
        enabled: true,
    }
}

/// Writes a shared fixture header at `path`, sized as its tensor directory declares.
fn write_fixture_sparse(path: &std::path::Path, name: &str) {
    let StubFile {
        header, size_bytes, ..
    } = fixture_file(&format!("headers/{name}.gz"), name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, &header).unwrap();
    std::fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(size_bytes)
        .unwrap();
}

/// The QA case end to end: a found Qwen3.5 4B with heads that fits only served plain, with the
/// catalog DFlash on this computer, attaches no drafter and is recommended none, so it loads.
#[tokio::test(flavor = "multi_thread")]
async fn a_found_model_that_fits_only_served_plain_never_attaches_its_catalog_drafter_on_disk() {
    let requirements = Requirements::of(QWEN_Q3_FILE).await;
    let locations = tempfile::tempdir().expect("locations");
    let model = locations.path().join("found").join(QWEN_Q3_FILE);
    write_fixture_sparse(&model, QWEN_Q3_FILE);
    write_fixture_sparse(
        &locations.path().join("drafters").join(QWEN_DRAFT_FILE),
        QWEN_DRAFT_FILE,
    );
    let fixture = live_fixture_from(
        LocalModelsConfiguration {
            roots: vec![
                folder_root(&locations.path().join("found")),
                folder_root(&locations.path().join("drafters")),
            ],
            ..LocalModelsConfiguration::default()
        },
        true,
        requirements.between(),
    )
    .await;
    // Let the enrichment answer before checking that nothing is attached.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
    loop {
        fixture.local.refresh_local().await.expect("rescan");
        let listed = fixture.local.list_local().await.expect("local models");
        let found = listed
            .models
            .iter()
            .find(|candidate| candidate.files.first().is_some_and(|first| first.path == model))
            .expect("the found model");
        if found.variant_of.is_some() {
            assert_eq!(found.recommended_drafter, None, "{found:#?}");
            assert_eq!(found.drafter, None, "{found:#?}");
            assert!(matches!(
                fixture
                    .resolver
                    .serving_configuration(&found.model_id)
                    .expect("serving configuration")
                    .bundle,
                ServableModelBundle::Standalone { .. }
            ));
            break;
        }
        assert!(std::time::Instant::now() < deadline, "the enrichment answers");
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

/// QA (Linux CUDA, round 3b): with the catalog drafter's bytes gone, a found model with working
/// built-in heads showed "Drafter None · Add" and served plain, because only the first automatic
/// drafter was known. Attachment follows the whole automatic order over what is on this
/// computer: the heads serve while the better catalog drafter stays recommended, to be added.
#[tokio::test(flavor = "multi_thread")]
async fn a_found_model_falls_back_to_its_built_in_heads_while_the_catalog_drafter_is_missing() {
    let locations = tempfile::tempdir().expect("locations");
    let model = locations.path().join("found").join(QWEN_Q3_FILE);
    write_fixture_sparse(&model, QWEN_Q3_FILE);
    let catalog_copy = locations.path().join("drafters").join(QWEN_DRAFT_FILE);
    write_fixture_sparse(&catalog_copy, QWEN_DRAFT_FILE);
    let fixture = live_fixture_from(
        LocalModelsConfiguration {
            roots: vec![
                folder_root(&locations.path().join("found")),
                folder_root(&locations.path().join("drafters")),
            ],
            ..LocalModelsConfiguration::default()
        },
        true,
        cpu_environment(),
    )
    .await;
    let catalog = qwen_drafter_ref();
    fixture
        .rescan_until(&model, Some((&catalog, true)), "the catalog drafter on disk")
        .await;

    std::fs::remove_file(&catalog_copy).unwrap();
    let listed = fixture
        .rescan_until(
            &model,
            Some((&DrafterReference::Embedded, true)),
            "without the catalog drafter the built-in heads serve",
        )
        .await;
    assert_eq!(
        listed
            .recommended_drafter
            .as_ref()
            .map(|candidate| &candidate.reference),
        Some(&catalog),
        "the catalog drafter stays recommended, offered to add"
    );

    write_fixture_sparse(&catalog_copy, QWEN_DRAFT_FILE);
    fixture
        .rescan_until(
            &model,
            Some((&catalog, true)),
            "back on disk, the catalog drafter takes over again",
        )
        .await;
}

/// QA (macOS, round 4): a folder added while Hugging Face was unreachable listed its found models
/// with no "Variant of" and no drafter for minutes, and a model with built-in MTP heads loaded in
/// that window served plain: every enrichment waited for the Hub (catalog lineage, the catalog
/// drafter's header) before publishing anything. What the files here say is published first: the
/// heads attach and a load uses them while the Hub never answers, and stay recommended: the catalog
/// drafter it matches by shape alone is never automatic.
#[tokio::test(flavor = "multi_thread")]
async fn a_found_models_built_in_heads_serve_while_the_hub_is_unreachable() {
    let locations = tempfile::tempdir().expect("locations");
    let found = locations.path().join("found");
    let model = found.join(QWEN_Q3_FILE);
    write_fixture_sparse(&model, QWEN_Q3_FILE);
    let fixture = live_fixture_reaching(
        LocalModelsConfiguration {
            roots: vec![folder_root(&found)],
            ..LocalModelsConfiguration::default()
        },
        true,
        cpu_environment(),
        LiveHub::default(),
    )
    .await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
    let listed = loop {
        let listed = fixture.local.list_local().await.expect("local models");
        let found = listed
            .models
            .into_iter()
            .find(|listed| {
                listed
                    .files
                    .first()
                    .is_some_and(|first| first.path == model)
            })
            .expect("the found model is listed");
        if found
            .drafter
            .as_ref()
            .is_some_and(|drafter| drafter.reference == DrafterReference::Embedded)
        {
            break found;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the built-in heads attach without the Hub: attached {:?}",
            found.drafter
        );
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    };
    assert_eq!(
        listed.variant_of.as_ref(),
        Some(&qwen_catalog_id()),
        "Variant of comes from the file's shape, never the Hub"
    );
    assert_eq!(
        listed
            .recommended_drafter
            .as_ref()
            .map(|candidate| &candidate.reference),
        Some(&DrafterReference::Embedded),
        "without the Hub's lineage the catalog drafter matches by shape alone, offered but never \
         automatic, so the built-in heads are recommended"
    );
    assert!(
        matches!(
            fixture
                .resolver
                .serving_configuration(&listed.model_id)
                .map(|configuration| configuration.bundle),
            Ok(ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Embedded,
                method: SpeculativeMethod::Mtp,
                ..
            })
        ),
        "a load in this window serves with the heads"
    );
}

/// A catalog model that fits only without its catalog drafter is assessed, and would be served,
/// without it, so it loads rather than being refused; with room for the drafter it keeps it.
#[tokio::test(flavor = "multi_thread")]
async fn a_catalog_model_that_fits_only_without_its_drafter_is_served_plain() {
    use magnitude_service_contracts::models::ModelAssessmentSubject;
    let requirements = Requirements::of(QWEN_FILE).await;
    let desired = |fixture: &LiveFixture| {
        fixture
            .resolver
            .assessment_configuration(&ModelAssessmentSubject {
                model_id: qwen_catalog_id(),
            })
            .expect("configuration")
            .bundle
    };
    let constrained = live_fixture_from(
        LocalModelsConfiguration::default(),
        true,
        requirements.between(),
    )
    .await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
    while !matches!(desired(&constrained), ServableModelBundle::Standalone { .. }) {
        assert!(
            std::time::Instant::now() < deadline,
            "the catalog model is served plain"
        );
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }

    let standard =
        live_fixture_from(LocalModelsConfiguration::default(), true, cpu_environment()).await;
    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    assert!(
        matches!(
            desired(&standard),
            ServableModelBundle::SpeculativeDecoding { .. }
        ),
        "with room for it, the catalog drafter stays"
    );
}

/// A different drafter that is the catalog drafter's own file (its package's repository, commit
/// and path) is that listed catalog candidate: no Other row is added, and it is what the entered
/// drafter resolves to. Any other file is its own Other row.
#[tokio::test(flavor = "multi_thread")]
async fn a_different_drafter_that_is_the_catalog_drafters_file_resolves_to_the_catalog_candidate() {
    let fixture = fixture(Vec::new()).await;
    let drafters = |other: String| {
        fixture
            .candidates
            .drafters(DrafterCandidatesRequest::Candidate {
                candidate: hugging_face_candidate(COMMUNITY, 'c', "llama-Q8_0.gguf"),
                other: Some(other),
            })
    };
    let listed = candidate_drafters(&fixture, COMMUNITY, 'c').await;
    let catalog = listed
        .iter()
        .find(|candidate| candidate.category == DrafterCategory::CuratedDrafter)
        .expect("the catalog drafter is listed")
        .reference
        .clone();

    let same = drafters(format!("{CATALOG_DRAFT}:dflash.gguf"))
        .await
        .expect("drafter candidates");
    assert_eq!(same.candidates, listed, "no second row for the same file");
    assert_eq!(same.entered, Some(catalog));

    let third_party = drafters(format!("{THIRD_PARTY}:draft.gguf"))
        .await
        .expect("drafter candidates");
    let other = third_party
        .candidates
        .last()
        .expect("the different drafter is listed");
    assert_eq!(other.category, DrafterCategory::Other);
    assert_eq!(third_party.entered, Some(other.reference.clone()));
}

struct NoCatalogFingerprints;

impl magnitude_service_models::CatalogFingerprints for NoCatalogFingerprints {
    fn catalog_fingerprints(
        &self,
    ) -> BoxFuture<'_, Vec<(ModelId, magnitude_service_contracts::models::ModelFingerprint)>> {
        Box::pin(async { Vec::new() })
    }
}

impl magnitude_service_models::RecommendedVersions for NoCatalogFingerprints {
    fn recommended_version(
        &self,
        _: String,
        _: String,
        _: bool,
    ) -> BoxFuture<'_, magnitude_service_models::SearchRecommendation> {
        Box::pin(async { magnitude_service_models::SearchRecommendation::Unknown })
    }
}

/// A listed repository's check applies the engine's interpretation to the model file header it
/// reads, so a repository whose header the engine refuses is unsupported with the engine's reasons: a tokenizer the
/// leading metadata declares, read from the first bytes alone, and a tensor no admitted role binds,
/// seen when the whole header is read (here because the writer put the block count after the token
/// list). Weight types never disable a row, since another version may have supported ones.
#[tokio::test(flavor = "multi_thread")]
async fn a_check_refuses_a_repository_whose_header_the_engine_refuses() {
    // The tokenizer scheme where writers put it, before the token list.
    let mut sentencepiece = llama(7, Encoding::Q8_0);
    for (key, value) in &mut sentencepiece.metadata {
        if key == "tokenizer.ggml.model" {
            *value = Meta::Str("llama".into());
        }
    }
    let mut biased = llama(7, Encoding::Q8_0);
    let block_count = biased
        .metadata
        .iter()
        .position(|(key, _)| key == "llama.block_count")
        .expect("a block count");
    let block_count = biased.metadata.remove(block_count);
    biased.metadata.push(block_count);
    biased.tensor("blk.0.attn_q.bias", &[HEADS * WIDTH], Encoding::F32);
    let mut q2 = llama(10, Encoding::Q8_0);
    q2.encode_all(Encoding::Q8_0, Encoding::Q2K);
    let mut stub = hub();
    let mut search = Vec::new();
    for (id, seed, gguf) in [
        ("someone/Sentencepiece-GGUF", '7', &sentencepiece),
        ("someone/Biased-GGUF", '8', &biased),
        ("someone/Q2-GGUF", '0', &q2),
    ] {
        stub.repositories.insert(
            id.to_owned(),
            repository(seed, vec![StubFile::new("model-Q8_0.gguf", gguf)], &[]),
        );
        search.push(serde_json::json!({
            "id": id,
            "sha": commit(seed),
            "downloads": 10,
            "tags": ["gguf"],
            "gguf": { "architecture": "llama" },
        }));
    }
    stub.search = search;
    let (endpoint, _hub) = stub.serve();
    let directory = tempfile::tempdir().expect("temporary directory");
    let mut config = InventoryConfig::with_roots(
        directory.path().join("models"),
        directory.path().join("cache"),
    )
    .expect("inventory config");
    config.hub_endpoint = Some(endpoint);
    config.architectures = super::engine_architectures();
    let models = Arc::new(ManagedModelStore::open(config, std::sync::Arc::new(|_| Ok::<u64, std::convert::Infallible>(u64::MAX))).await.expect("model store"));
    let (catalog, _) = llama_test_catalog(&models).await;
    let discovery = magnitude_service_models::HuggingFaceDiscovery::new(
        Arc::clone(&models),
        super::engine_architectures(),
        Arc::new(crate::assessment::assessor::EngineHeaderVerdicts),
        CatalogLineage::new(Arc::clone(&models), catalog),
        Arc::new(NoCatalogFingerprints),
        Arc::new(NoCatalogFingerprints),
    );
    let results = magnitude_service_contracts::HuggingFaceModelCatalog::search(
        &discovery,
        magnitude_service_contracts::HuggingFaceModelSearchRequest {
            query: "llama".to_owned(),
            limit: 10,
            cursor: None,
        },
    )
    .await
    .expect("search");
    let mut checks = std::collections::BTreeMap::new();
    for result in results.results {
        let check = magnitude_service_contracts::HuggingFaceModelCatalog::check(
            &discovery,
            magnitude_service_contracts::HuggingFaceRepositoryCheckRequest {
                repository: result.repository.clone(),
                commit: result.commit,
                architecture: result.architecture,
                restricted: result.gated || result.private,
                background: false,
            },
        )
        .await
        .expect("check");
        checks.insert(result.repository, check);
    }
    let unsupported = |id: &str| match checks.get(id).unwrap_or_else(|| panic!("{id} is a result")) {
        magnitude_service_contracts::HuggingFaceRepositoryCheck::Model { unsupported, .. } => unsupported.clone(),
        magnitude_service_contracts::HuggingFaceRepositoryCheck::NotAModel => panic!("{id} is a model"),
    };
    assert_eq!(
        unsupported("someone/Sentencepiece-GGUF"),
        [UnsupportedReason::Known(KnownUnsupportedReason::Tokenizer {
            model: "llama".to_owned(),
            pre: Some("llama-bpe".to_owned()),
        })]
    );
    assert_eq!(
        unsupported("someone/Biased-GGUF"),
        [UnsupportedReason::Known(
            KnownUnsupportedReason::UnrecognizedTensor {
                name: "blk.0.attn_q.bias".to_owned()
            }
        )]
    );
    assert_eq!(unsupported("someone/Q2-GGUF"), []);
}

/// A split GGUF whose first shard carries metadata after the token list (so search reads the
/// first shard's full header via the remote header reader) or fits within the initial prefix
/// never refuses the repository as unreadable for tensors that live in sibling shards.
#[tokio::test(flavor = "multi_thread")]
async fn a_check_does_not_refuse_a_split_gguf_for_tensors_in_sibling_shards() {
    let split_pair = |mut full: Gguf, pad_prefix: bool| -> (Gguf, Gguf) {
        if pad_prefix {
            let block_count = full
                .metadata
                .iter()
                .position(|(key, _)| key == "llama.block_count")
                .expect("a block count");
            let block_count = full.metadata.remove(block_count);
            // Push the token list past SHAPE_PREFIX_BYTES so the 64 KiB prefix never reaches
            // `llama.block_count`, forcing the remote full-header read on shard 1.
            let pad = "x".repeat(magnitude_service_models::SHAPE_PREFIX_BYTES);
            full.set("general.description", Meta::Str(pad));
            full.metadata.push(block_count);
        }
        let total = full.tensors.len() as u32;
        let last = full.tensors.pop().expect("at least one tensor for shard 2");
        let mut shard1 = full;
        shard1.set("split.no", Meta::U32(0));
        shard1.set("split.count", Meta::U32(2));
        shard1.set("split.tensors.count", Meta::U32(total));
        let mut shard2 = Gguf::default();
        shard2.set("split.no", Meta::U32(1));
        shard2.set("split.count", Meta::U32(2));
        shard2.set("split.tensors.count", Meta::U32(total));
        shard2.tensors.push(last);
        (shard1, shard2)
    };

    let (post_tok_1, post_tok_2) = split_pair(llama(7, Encoding::Q8_0), true);
    let (compact_1, compact_2) = split_pair(llama(7, Encoding::Q8_0), false);
    let mut bad_tok = llama(7, Encoding::Q8_0);
    for (key, value) in &mut bad_tok.metadata {
        if key == "tokenizer.ggml.model" {
            *value = Meta::Str("llama".into());
        }
    }
    let (bad_tok_1, bad_tok_2) = split_pair(bad_tok, true);

    let mut stub = hub();
    let mut search = Vec::new();
    for (id, seed, shard1, shard2) in [
        ("oracomputing/Split-PostTok-GGUF", 'a', &post_tok_1, &post_tok_2),
        ("someone/Split-Compact-GGUF", 'b', &compact_1, &compact_2),
        ("someone/Split-BadTok-GGUF", 'c', &bad_tok_1, &bad_tok_2),
    ] {
        stub.repositories.insert(
            id.to_owned(),
            repository(
                seed,
                vec![
                    StubFile::new("model-Q8_0-00001-of-00002.gguf", shard1),
                    StubFile::new("model-Q8_0-00002-of-00002.gguf", shard2),
                ],
                &[],
            ),
        );
        search.push(serde_json::json!({
            "id": id,
            "sha": commit(seed),
            "downloads": 10,
            "tags": ["gguf"],
            "gguf": { "architecture": "llama" },
        }));
    }
    stub.search = search;
    let (endpoint, _hub) = stub.serve();
    let directory = tempfile::tempdir().expect("temporary directory");
    let mut config = InventoryConfig::with_roots(
        directory.path().join("models"),
        directory.path().join("cache"),
    )
    .expect("inventory config");
    config.hub_endpoint = Some(endpoint);
    config.architectures = super::engine_architectures();
    let models = Arc::new(
        ManagedModelStore::open(
            config,
            std::sync::Arc::new(|_| Ok::<u64, std::convert::Infallible>(u64::MAX)),
        )
        .await
        .expect("model store"),
    );
    let (catalog, _) = llama_test_catalog(&models).await;
    let discovery = magnitude_service_models::HuggingFaceDiscovery::new(
        Arc::clone(&models),
        super::engine_architectures(),
        Arc::new(crate::assessment::assessor::EngineHeaderVerdicts),
        CatalogLineage::new(Arc::clone(&models), catalog),
        Arc::new(NoCatalogFingerprints),
        Arc::new(NoCatalogFingerprints),
    );
    let results = magnitude_service_contracts::HuggingFaceModelCatalog::search(
        &discovery,
        magnitude_service_contracts::HuggingFaceModelSearchRequest {
            query: "llama".to_owned(),
            limit: 10,
            cursor: None,
        },
    )
    .await
    .expect("search");
    let mut checks = std::collections::BTreeMap::new();
    for result in results.results {
        let check = magnitude_service_contracts::HuggingFaceModelCatalog::check(
            &discovery,
            magnitude_service_contracts::HuggingFaceRepositoryCheckRequest {
                repository: result.repository.clone(),
                commit: result.commit,
                architecture: result.architecture,
                restricted: result.gated || result.private,
                background: false,
            },
        )
        .await
        .expect("check");
        checks.insert(result.repository, check);
    }
    let unsupported = |id: &str| match checks.get(id).unwrap_or_else(|| panic!("{id} is a result")) {
        magnitude_service_contracts::HuggingFaceRepositoryCheck::Model { unsupported, .. } => {
            unsupported.clone()
        }
        magnitude_service_contracts::HuggingFaceRepositoryCheck::NotAModel => {
            panic!("{id} is a model")
        }
    };
    assert_eq!(unsupported("oracomputing/Split-PostTok-GGUF"), []);
    assert_eq!(unsupported("someone/Split-Compact-GGUF"), []);
    assert_eq!(
        unsupported("someone/Split-BadTok-GGUF"),
        [UnsupportedReason::Known(KnownUnsupportedReason::Tokenizer {
            model: "llama".to_owned(),
            pre: Some("llama-bpe".to_owned()),
        })]
    );
}

// Declared Hub lineage -------------------------------------------------------------------------

const LM_STUDIO_LLAMA: &str = "lmstudio-community/Llama-GGUF";
const QUANTIZED_LLAMA: &str = "community/Llama-Quantized-GGUF";
const LM_STUDIO_QWEN36_27B: &str = "lmstudio-community/Qwen3.6-27B-GGUF";
const QUANTIZED_FILE: &str = "Llama-Q4_K_M.gguf";

fn llama_test_id() -> ModelId {
    format!("hf:{CATALOG_TARGET}/llama-Q8_0.gguf").parse().unwrap()
}

fn quantized_llama() -> StubFile {
    StubFile::new(QUANTIZED_FILE, &llama(15, Encoding::Q4K))
}

fn location(
    kind: magnitude_service_contracts::models::ModelRootKind,
    path: &std::path::Path,
) -> LocalModelsConfiguration {
    LocalModelsConfiguration {
        roots: vec![magnitude_service_contracts::models::ModelRoot {
            kind,
            path: path.to_path_buf(),
            enabled: true,
        }],
        ..LocalModelsConfiguration::default()
    }
}

impl LiveFixture {
    /// Waits until the custom model whose file is `file` is recommended `expected`.
    async fn recommended_until(
        &self,
        file: &std::path::Path,
        expected: Option<&DrafterReference>,
        what: &str,
    ) -> LocalModel {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(240);
        loop {
            let listed = self.local.list_local().await.expect("local models");
            let model = listed
                .models
                .iter()
                .find(|model| model.files.first().is_some_and(|first| first.path == file))
                .unwrap_or_else(|| panic!("{what}: no model at {}: {listed:#?}", file.display()));
            let recommended = model
                .recommended_drafter
                .as_ref()
                .map(|candidate| &candidate.reference);
            if recommended == expected {
                return model.clone();
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{what}: recommended {recommended:?}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    }
}

/// QA (Linux, round 4): LM Studio's lmstudio-community/gemma-4-E2B-it-GGUF declares
/// google/gemma-4-E2B-it as its base model, and the catalog Gemma 4 E2B's target is a
/// quantization of google/gemma-4-E2B-it-qat-q4_0-unquantized, a finetune of it, so the found
/// model got no catalog drafter. The catalog's upstream follows the same two hops a model's
/// lineage does, so the repository LM Studio's folders name gives the found model lineage, and its
/// catalog drafter is chosen automatically.
#[tokio::test(flavor = "multi_thread")]
async fn a_found_lm_studio_model_whose_repository_names_the_catalog_targets_parent_takes_its_catalog_drafter()
 {
    let lm_studio = tempfile::tempdir().expect("LM Studio folder");
    let model = lm_studio.path().join(LM_STUDIO_LLAMA).join(QUANTIZED_FILE);
    write_sparse(&model, &llama(15, Encoding::Q4K));
    let fixture = live_fixture_reaching(
        location(
            magnitude_service_contracts::models::ModelRootKind::LmStudio,
            lm_studio.path(),
        ),
        false,
        cpu_environment(),
        LiveHub {
            repositories: BTreeMap::from([
                (
                    "base/Llama".to_owned(),
                    repository('0', Vec::new(), &["base/Llama-Instruct"]),
                ),
                (
                    LM_STUDIO_LLAMA.to_owned(),
                    repository('8', vec![quantized_llama()], &["base/Llama-Instruct"]),
                ),
            ]),
            reachable: true,
            ..LiveHub::default()
        },
    )
    .await;
    let listed = fixture
        .recommended_until(
            &model,
            Some(&llama_test_drafter_ref()),
            "the LM Studio model's repository lineage",
        )
        .await;
    let recommended = listed.recommended_drafter.expect("a recommended drafter");
    assert_eq!(recommended.lineage, DrafterLineage::Lineage);
    assert_eq!(recommended.label, "Trained for Llama Test");
}

/// QA (Linux, round 4): an unsloth quantization added from Hugging Face, whose repository declares
/// the catalog target's base model, showed no drafter: the answer from what is on this computer
/// used only the lineage its header declares, and the Hub's answer had not replaced it. Its
/// repository's lineage and the catalog's upstream, once read, are on this computer, so with the
/// Hub unreachable that answer already chooses the catalog drafter.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_models_repository_lineage_already_read_chooses_the_catalog_drafter_while_the_hub_is_unreachable()
 {
    let cache = tempfile::tempdir().expect("Hugging Face cache");
    let file = quantized_llama();
    let repository_root = cache.path().join("models--community--Llama-Quantized-GGUF");
    let blob = repository_root.join("blobs").join(file.sha256());
    write_sparse(&blob, &llama(15, Encoding::Q4K));
    let model = repository_root
        .join("snapshots")
        .join(commit('7'))
        .join(QUANTIZED_FILE);
    std::fs::create_dir_all(model.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&blob, &model).unwrap();
    std::fs::create_dir_all(repository_root.join("refs")).unwrap();
    std::fs::write(repository_root.join("refs/main"), commit('7')).unwrap();
    let fixture = live_fixture_reaching(
        location(
            magnitude_service_contracts::models::ModelRootKind::HuggingFaceCache,
            cache.path(),
        ),
        false,
        cpu_environment(),
        LiveHub {
            repositories: BTreeMap::from([(
                QUANTIZED_LLAMA.to_owned(),
                repository('7', vec![file], &["base/Llama"]),
            )]),
            snapshots_read: vec![
                (QUANTIZED_LLAMA, commit('7')),
                (QUANTIZED_LLAMA, "main".to_owned()),
                (CATALOG_TARGET, commit('a')),
            ],
            reachable: false,
        },
    )
    .await;
    let listed = fixture
        .recommended_until(
            &model,
            Some(&llama_test_drafter_ref()),
            "the repository lineage on this computer",
        )
        .await;
    assert_eq!(
        listed
            .recommended_drafter
            .map(|candidate| candidate.lineage),
        Some(DrafterLineage::Lineage)
    );
}

/// An added model's drafter downloaded with it from its own repository is its automatic drafter
/// from what is on this computer, never the catalog drafter that isn't here: with the Hub out of
/// reach, the repository's drafters already downloaded are listed by their Hub reference, so the
/// model serves with the drafter it was downloaded with and none is shown missing.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn an_added_models_drafter_downloaded_from_its_repository_serves_while_the_hub_is_unreachable()
 {
    use magnitude_service_contracts::models::{AddedModel, HuggingFaceArtifactSelector};
    let cache = tempfile::tempdir().expect("Hugging Face cache");
    let repository_root = cache.path().join("models--community--Llama-Finetune-GGUF");
    let snapshot = repository_root.join("snapshots").join(commit('c'));
    std::fs::create_dir_all(&snapshot).unwrap();
    for (name, gguf) in [
        ("llama-Q8_0.gguf", llama(7, Encoding::Q8_0)),
        ("dflash-draft.gguf", dflash(HIDDEN)),
    ] {
        let blob = repository_root
            .join("blobs")
            .join(StubFile::new(name, &gguf).sha256());
        write_sparse(&blob, &gguf);
        std::os::unix::fs::symlink(&blob, snapshot.join(name)).unwrap();
    }
    std::fs::create_dir_all(repository_root.join("refs")).unwrap();
    std::fs::write(repository_root.join("refs/main"), commit('c')).unwrap();
    let fixture = live_fixture_reaching(
        LocalModelsConfiguration {
            added: vec![AddedModel {
                repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
                path: HuggingFaceArtifactSelector::new("llama-Q8_0.gguf".to_owned()).unwrap(),
                revision: commit('c'),
                projector: None,
            }],
            ..location(
                magnitude_service_contracts::models::ModelRootKind::HuggingFaceCache,
                cache.path(),
            )
        },
        false,
        cpu_environment(),
        LiveHub {
            snapshots_read: vec![(COMMUNITY, commit('c'))],
            reachable: false,
            ..LiveHub::default()
        },
    )
    .await;
    let in_repository = DrafterReference::HuggingFace {
        repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
        commit: commit('c'),
        path: "dflash-draft.gguf".to_owned(),
    };
    let model = fixture
        .rescan_until(
            &snapshot.join("llama-Q8_0.gguf"),
            Some((&in_repository, true)),
            "the drafter downloaded with the added model",
        )
        .await;
    assert!(matches!(
        model.origin,
        LocalModelOrigin::Added { .. }
    ));
    assert_eq!(
        fixture
            .resolver
            .custom_model_fetched_drafter(&model.model_id)
            .expect("the model is projected"),
        None,
        "nothing is missing to fetch"
    );
}

/// mac-r4-16: lmstudio-community/Qwen3.6-27B-GGUF declares Qwen/Qwen3.6-27B, and the catalog
/// Qwen3.8 27B's upstream is Qwen/Qwen3.8-27B. Declared lineage naming another generation is no
/// lineage, so the catalog drafter it shares every dimension with stays untested and never
/// automatic.
#[tokio::test(flavor = "multi_thread")]
async fn a_repository_declaring_another_generation_never_makes_the_shape_matched_drafter_automatic()
{
    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::from([(
            LM_STUDIO_QWEN36_27B.to_owned(),
            repository(
                '9',
                vec![fixture_file(
                    &format!("headers/{QWEN36_27B_FILE}.gz"),
                    QWEN36_27B_FILE,
                )],
                &["Qwen/Qwen3.6-27B"],
            ),
        )]),
        true,
        cpu_environment(),
    )
    .await;
    let candidates = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: hugging_face_candidate(LM_STUDIO_QWEN36_27B, '9', QWEN36_27B_FILE),
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    let listed = candidates
        .iter()
        .map(|candidate| {
            (
                candidate.category,
                candidate.lineage,
                candidate.method.clone(),
                is_bound(&candidate.verdict),
                candidate.automatic,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        listed,
        [(
            DrafterCategory::CuratedDrafter,
            DrafterLineage::Fingerprint,
            Some(SpeculativeMethod::DFlash2),
            true,
            false,
        )],
        "{candidates:#?}"
    );
}

/// The Explore feed the pool reads: `model`, not installed, at its desired profile.
struct ListedExplore(ModelId);

impl ExploreCatalog for ListedExplore {
    fn explore(&self) -> BoxFuture<'_, Result<ExploreResponse, InventoryError>> {
        let model = ExploreModel {
            id: self.0.clone(),
            group_id: "llama-test".to_owned(),
            desired: magnitude_service_contracts::models::ReadyModel {
                metadata: magnitude_service_contracts::models::ModelMetadata {
                    format: "gguf".to_owned(),
                    architecture: "llama".to_owned(),
                    quantization: "q8_0".to_owned(),
                    quantization_name: "Q8_0".to_owned(),
                    storage_bytes: 0,
                    maximum_context_length: None,
                },
                profile: ServingProfile {
                    context_length: 8192,
                },
                speculative_method: None,
            },
            display_name: "Llama Test".to_owned(),
            variant_label: "Q8".to_owned(),
            description: "A test model".to_owned(),
            release_date: ModelReleaseDate::new("2026-01-01").unwrap(),
            license: "apache-2.0".to_owned(),
            source_urls: Vec::new(),
            parameterization: ModelParameterization::Dense {
                total_parameters: 1,
            },
            developer: magnitude_service_contracts::models::ModelDeveloper {
                lab: magnitude_service_contracts::models::LabId("alibaba".to_owned()),
                name: "Alibaba".to_owned(),
                country: "CN".to_owned(),
            },
            intelligence: 1,
            quant: ExploreQuant {
                repository: HuggingFaceRepositoryId::new("publisher/model-GGUF".to_owned())
                    .unwrap(),
                path: HuggingFaceArtifactSelector::new("llama-Q8_0.gguf".to_owned()).unwrap(),
                revision: commit('a'),
                name: "Q4_K_M".to_owned(),
                projector: None,
                download_bytes: 0,
            },
            drafter: None,
            quantization_aware: false,
            legacy_aliases: Vec::new(),
        };
        Box::pin(async move {
            Ok(ExploreResponse {
                models: vec![model],
                families: Vec::new(),
                legacy_aliases: BTreeMap::new(),
                legacy_drafter_aliases: BTreeMap::new(),
            })
        })
    }
}

/// No custom models, as a live source: its changes never end.
struct NoLocal(StubLocal);

impl LocalModels for NoLocal {
    fn configuration(&self) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        self.0.configuration()
    }

    fn configure(
        &self,
        configuration: LocalModelsConfiguration,
    ) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        self.0.configure(configuration)
    }

    fn list_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        self.0.list_local()
    }

    fn refresh_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        self.0.refresh_local()
    }

    fn remove_local(
        &self,
        model_id: &ModelId,
    ) -> BoxFuture<'_, Result<LocalModelRemoval, InventoryError>> {
        self.0.remove_local(model_id)
    }

    fn prune_drafters(
        &self,
    ) -> BoxFuture<'_, Result<magnitude_service_contracts::models::DrafterPruning, InventoryError>>
    {
        self.0.prune_drafters()
    }

    fn watch_local(&self) -> BoxStream<'static, ModelDomainInvalidation> {
        Box::pin(futures_util::stream::pending())
    }
}

/// The catalog's only model as the pool has assessed it in `environment`.
async fn assessed_in(
    assessments: &crate::assessment::ManagedModelAssessments,
    environment: &magnitude_service_contracts::models::AssessmentEnvironmentId,
) -> Vec<ModelAssessment> {
    use magnitude_service_contracts::models::{
        ModelAssessmentDomainSnapshot, ModelAssessmentEntryState, ModelAssessments,
    };
    loop {
        let snapshot = assessments.snapshot().await.expect("the pool's snapshot");
        if let ModelAssessmentDomainSnapshot::Available { entries, .. } = &snapshot.models
            && let [entry] = entries.as_slice()
            && &snapshot.environment_id == environment
        {
            match &entry.state {
                ModelAssessmentEntryState::Assessed { profiles, .. } => return profiles.clone(),
                ModelAssessmentEntryState::Dropped => panic!("the catalog model was dropped"),
                ModelAssessmentEntryState::Assessing => {}
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// QA: a first catalog after install is assessed before the measurement job has recorded the
/// device's graph memory, its graphs priced at the backend's bound, and a model that fit only
/// under the device's own cost stayed refused until the service restarted: the pool kept the
/// structure it started with and finished its models again over their first preparation. Once
/// the record lands, the pool prepares the model again on the structure the records give, and
/// offers it, with no restart.
#[tokio::test]
async fn a_model_refused_at_the_graph_bound_is_offered_once_its_graph_cost_lands() {
    use crate::assessment::measurement::MeasurementStatus;
    use magnitude_engine::assessment::{AssessmentSetup, AssessmentStructure, Measurements};
    use magnitude_executor::platform::GraphPricing;
    let records = tempfile::tempdir().expect("kernel cache");
    let devices = seismic::Devices::discover(&[]).expect("device catalog");
    let mut structure = AssessmentStructure::discover(
        &devices,
        magnitude_executor::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
        Some(records.path()),
        magnitude_executor::platform::ReleaseRate::of_machine(None),
        crate::assessment::environment::serving_policy(),
        magnitude_engine::options::standard_service_limits(),
    )
    .expect("the CPU backend is selectable");
    // The CPU records nothing of its graphs, so its records price them at none from the start.
    // An unrecorded device's bound stands in for them: one no model fits beside.
    let recorded = GraphPricing::Measured(seismic::GraphCost::None);
    assert_eq!(structure.selected.graph_cost, recorded);
    structure.selected.graph_cost = GraphPricing::Bound(seismic::GraphCost::Pooled {
        graph: 0,
        launch: 1 << 40,
        granule: 1,
    });
    let structure = Arc::new(structure);
    let environment = Arc::new(
        AssessmentEnvironment::new(
            Arc::clone(&structure),
            Measurements::Pending(magnitude_executor::assessment::PendingPrices::standing(
                magnitude_executor::assessment::PointRequest::Costs(magnitude_executor::assessment::CostWalk::Required),
            )),
        )
            .expect("the CPU environment"),
    );
    let bound = environment.id.clone();
    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::new(),
        false,
        environment,
    )
    .await;
    let (status, measurement) = tokio::sync::watch::channel(MeasurementStatus::stored(AssessmentSetup {
        structure: Arc::clone(&structure),
        measurements: Measurements::Pending(magnitude_executor::assessment::PendingPrices::standing(
            magnitude_executor::assessment::PointRequest::Costs(magnitude_executor::assessment::CostWalk::Required),
        )),
    }));
    let assessments = crate::assessment::ManagedModelAssessments::start(
        Arc::clone(&fixture.assessor),
        Arc::new(ListedExplore(fixture.catalog_id.clone())),
        Arc::new(NoLocal(StubLocal(Vec::new(), LocalModelsConfiguration::default()))),
        measurement,
        crate::assessment::HostDevice::new(&crate::device_lock::DeviceLock::default(), false),
    );
    let within = std::time::Duration::from_secs(120);
    let refused = tokio::time::timeout(within, assessed_in(&assessments, &bound))
        .await
        .expect("the model is assessed at the bound");
    assert!(
        matches!(refused.as_slice(), [ModelAssessment::DoesNotFit { .. }]),
        "{refused:?}"
    );

    // The record lands: the job's next read of the records prices the graphs at the device's
    // own cost.
    let stored = structure.stored(records.path(), records.path());
    assert_eq!(stored.structure.selected.graph_cost, recorded);
    let measured = AssessmentEnvironment::new(Arc::clone(&stored.structure), stored.measurements.clone())
        .expect("the recorded environment")
        .id;
    assert_ne!(measured, bound);
    status.send(MeasurementStatus::stored(stored)).expect("the pool watches");
    let offered = tokio::time::timeout(within, assessed_in(&assessments, &measured))
        .await
        .expect("the model is assessed again once the record lands");
    assert!(
        matches!(offered.as_slice(), [ModelAssessment::Fits { .. }]),
        "{offered:?}"
    );
}

/// How an Explore model serves without its drafter is news once it first becomes known, even when
/// it keeps the drafter, so a model waiting for it is assessed; and when fits may not be worked out
/// soon, every model still waiting is released to serve as before.
#[test]
fn an_explore_drafter_fit_is_news_once_known_or_unreachable() {
    use magnitude_service_contracts::models::{AssessmentEnvironmentId, DrafterWithheldReason};
    use magnitude_service_models::CustomModelEnrichment;
    let knows = |enrichment: &super::CandidateEnrichment, model: &ModelId| {
        CustomModelEnrichment::knows_explore_drafter_fit(
            enrichment,
            model,
            ContextChoice::Auto,
            VisionChoice::Auto,
        )
    };
    let enrichment = super::CandidateEnrichment::default();
    let model = qwen_catalog_id();
    let env_pending = AssessmentEnvironmentId("env-pending".to_owned());
    let env_measured = AssessmentEnvironmentId("env-measured".to_owned());
    assert!(!knows(&enrichment, &model));
    assert!(enrichment.record_explore_drafter_withheld(
        model.clone(),
        env_pending.clone(),
        FitChoice::default(),
        None,
    ));
    assert!(knows(&enrichment, &model));
    assert!(enrichment.has_explore_drafter_fit(&model, &env_pending, FitChoice::default()));
    assert!(!enrichment.has_explore_drafter_fit(&model, &env_measured, FitChoice::default()));
    assert!(!enrichment.record_explore_drafter_withheld(
        model.clone(),
        env_pending.clone(),
        FitChoice::default(),
        None
    ));
    assert!(enrichment.record_explore_drafter_withheld(
        model.clone(),
        env_measured.clone(),
        FitChoice::default(),
        Some(DrafterWithheldReason::DoesNotFit)
    ));
    assert!(enrichment.has_explore_drafter_fit(&model, &env_measured, FitChoice::default()));
    assert!(CustomModelEnrichment::explore_drafter_withheld(
        &enrichment,
        &model,
        ContextChoice::Auto,
        VisionChoice::Auto,
    ));
    assert_eq!(
        CustomModelEnrichment::explore_drafter_withheld_reason(
            &enrichment,
            &model,
            ContextChoice::Auto,
            VisionChoice::Auto,
        ),
        Some(DrafterWithheldReason::DoesNotFit)
    );
    // Changing context choice invalidates the cached Explore fit until recomputed for that choice.
    let fixed = ContextChoice::Fixed { tokens: 65_536 };
    let fixed_fit = FitChoice {
        context: fixed,
        vision: VisionChoice::Auto,
    };
    assert!(!CustomModelEnrichment::knows_explore_drafter_fit(
        &enrichment,
        &model,
        fixed,
        VisionChoice::Auto,
    ));
    assert!(!enrichment.has_explore_drafter_fit(&model, &env_measured, fixed_fit));

    let unreachable = super::CandidateEnrichment::default();
    let other = qwen_catalog_id();
    assert!(!knows(&unreachable, &other));
    assert!(unreachable.record_explore_drafter_fits_unreachable());
    assert!(!unreachable.record_explore_drafter_fits_unreachable());
    assert!(knows(&unreachable, &other));
}

/// Startup `Pending` -> `assessor.adopt(Measured)` never withholds a fitting automatic drafter
/// based on pre-load decode-speed estimates, even when the measured environment looks compute-bound
/// under generic priors — runtime adaptive draft control decides whether drafting pays off.
#[tokio::test(flavor = "multi_thread")]
async fn explore_drafter_admission_keeps_fitting_drafter_after_environment_adoption() {
    use magnitude_engine::assessment::{AssessmentSetup, Measurements};
    use magnitude_executor::assessment::{
        ChainCost, ExecutorCosts, HISTORY_LAYOUTS, HistoryCosts, MatrixCosts, MeasuredCost,
        Placement, Placements, Priced, RouteCosts, WeightRate,
    };
    use magnitude_service_models::ModelDomainResolver;

    let make_costs = |weight_bps: f64, flops: f64| -> ExecutorCosts {
        let cost = |value| MeasuredCost {
            value,
            interval: None,
            samples: 1,
        };
        let route = seismic::NativeKind {
            backend: seismic::BackendName::Cpu,
            id: 0,
        };
        let rate = WeightRate {
            bytes_per_second: cost(weight_bps),
            features: 16384,
        };
        let matrix = MatrixCosts {
            flops: cost(flops),
            features: 16384,
        };
        ExecutorCosts {
            placements: Placements {
                device: Placement::along(route),
                upload: Placement::along(route),
                host: Placement::along(route),
            },
            first: RouteCosts {
                route,
                activation: rate,
                formats: Vec::new(),
            },
            routes: Vec::new(),
            activation_matrix: Some(matrix),
            decode_line: None,
            matrices: Vec::new(),
            dense: HistoryCosts::new(HISTORY_LAYOUTS[0], Vec::new()).expect("dense history"),
            affine: HistoryCosts::new(HISTORY_LAYOUTS[1], Vec::new()).expect("affine history"),
            chain: ChainCost {
                timing: seismic::measure::Timing {
                    median: 1.2 * 8.0 * 5e-6,
                    interval: None,
                    samples: 8,
                },
                layers: 8,
                calls: vec![seismic::measure::pricing::Work::default()],
            },
            launch_seconds: cost(5e-6),
            step_pipelined_seconds: cost(50e-6),
            step_round_trip_seconds: cost(150e-6),
            unobtainable: Vec::new(),
        }
    };
    let make_record = |case_id: u64| {
        vec![(
            seismic::PointKey {
                subject: seismic::PointSubject::Host(seismic::PhysicalIdentity::Host {
                    machine: "test".to_owned(),
                }),
                kernels: Vec::new(),
                configuration: BTreeMap::new(),
                point: BTreeMap::from([("case".to_owned(), case_id)]),
            },
            seismic::measure::Record::Measured(seismic::measure::Timing {
                median: 1e-3,
                interval: None,
                samples: 1,
            }),
        )]
    };

    let fixture = fixture_from(
        Vec::new(),
        LocalModelsConfiguration::default(),
        false,
        BTreeMap::new(),
        true,
        cpu_environment(),
    )
    .await;
    let resolver = ModelDomainResolver::new(
        Arc::clone(&fixture.models),
        fixture.assessor.release_catalog().catalog().clone(),
    );
    let model_id = qwen_catalog_id();
    fixture.candidates.start_enrichment(Arc::clone(&resolver));

    let wait_until = |pred: Box<dyn Fn() -> bool + Send>| async move {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if pred() {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for explore drafter admission update"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    };

    // 1. Under Pending measurements, both plain and DFlash fit, so DFlash is admitted.
    {
        let resolver = Arc::clone(&resolver);
        let model_id = model_id.clone();
        wait_until(Box::new(move || resolver.knows_explore_drafter_fit(&model_id))).await;
    }
    assert_eq!(resolver.explore_drafter_withheld_reason(&model_id), None);
    assert!(!resolver.explore_drafter_withheld(&model_id));

    // 2. Adopt a compute-bound Measured environment: DFlash still fits, so pre-load admission
    //    keeps it automatic instead of withholding it on pre-load speed priors.
    let structure = Arc::clone(&fixture.assessor.environment().setup.structure);
    let slow_setup = AssessmentSetup {
        structure,
        measurements: Measurements::Measured {
            costs: Arc::new(make_costs(300e9, 1e9)),
            records: Arc::new(make_record(1)),
            pending: false,
            streamed: Priced::Unavailable("resident test".to_owned()),
        },
    };
    assert!(
        fixture.assessor.adopt(slow_setup).is_some(),
        "adopting measured environment must advance environment ID"
    );

    let listed = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Model {
            model_id: model_id.clone(),
            other: None,
            vision: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;
    let curated = listed
        .iter()
        .find(|candidate| candidate.category == DrafterCategory::CuratedDrafter)
        .expect("curated DFlash candidate listed");
    assert!(is_bound(&curated.verdict));
    assert!(curated.automatic);
    assert_eq!(curated.withheld_reason, None);
    assert!(!resolver.explore_drafter_withheld(&model_id));
    assert!(matches!(
        resolver
            .assessment_configuration(&magnitude_service_contracts::models::ModelAssessmentSubject {
                model_id: model_id.clone(),
            })
            .expect("assessment configuration")
            .bundle,
        ServableModelBundle::SpeculativeDecoding { .. }
    ));
    fixture.candidates.shutdown();
}

/// What an assessment concludes from a header: its fingerprint and its whole header's verdict.
type HeaderAnswer = (
    Result<
        magnitude_engine::fingerprint::ModelFingerprint,
        magnitude_engine::fingerprint::FingerprintError,
    >,
    Option<magnitude_engine::error::UnsupportedModel>,
);

fn header_answer(directory: &magnitude_artifacts::gguf::Directory) -> HeaderAnswer {
    use magnitude_engine::assessment::{HeaderExtent, header_refusal};
    (
        magnitude_engine::fingerprint::ModelFingerprint::from_directory(directory),
        header_refusal(directory, HeaderExtent::Whole),
    )
}

/// A store whose header cache holds the header of the file `model.gguf` with every payload chunk
/// damaged, with that file's path, the header's digest and the whole header's answer. Its token
/// list is one no other test's header has, so no other reader holds its verified payload.
async fn damaged_cached_header() -> (
    tempfile::TempDir,
    Arc<ManagedModelStore>,
    PathBuf,
    String,
    HeaderAnswer,
) {
    let (directory, store) = bare_store().await;
    let path = directory.path().join("model.gguf");
    let mut header = fixture_file("headers/Qwen3.5-4B-Q6_K.gguf.gz", "model.gguf").header;
    let first_token = match magnitude_artifacts::gguf::walk(&header) {
        Ok(magnitude_artifacts::gguf::Walk::Complete(whole)) => {
            let tokens = whole
                .entries
                .iter()
                .find(|entry| entry.head().key == "tokenizer.ggml.tokens");
            // The strings follow the array's head, each a u64 length and its text; the first
            // token of this fixture is empty, so its first text byte is the first of a
            // non-empty string.
            let mut at = tokens.expect("a token list").head().end;
            loop {
                let length = u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
                at += 8;
                if length > 0 {
                    break at;
                }
            }
        }
        _ => panic!("a whole header"),
    };
    header[first_token] = b'~';
    std::fs::write(&path, &header).unwrap();
    let digest = store
        .local_gguf_header(&path)
        .unwrap()
        .0
        .inspection
        .header_digest;
    let whole = header_answer(&magnitude_artifacts::gguf::read_header(header).unwrap());
    let chunks = walk_files(directory.path())
        .into_iter()
        .filter(|file| {
            file.parent()
                .is_some_and(|parent| parent.ends_with("gguf-header-chunks"))
        })
        .collect::<Vec<_>>();
    assert!(!chunks.is_empty(), "the header's large payloads are chunks");
    for chunk in &chunks {
        let mut bytes = std::fs::read(chunk).unwrap();
        bytes[20] ^= 1;
        std::fs::write(chunk, bytes).unwrap();
    }
    (directory, store, path, digest, whole)
}

/// A payload apart from a cached skeleton that turns out damaged never decides an assessment: the
/// header is read again from its file, so the fingerprint and verdict are the whole header's, and
/// its cache entry, discarded, is stored whole again.
#[tokio::test(flavor = "multi_thread")]
async fn a_damaged_skeleton_payload_is_assessed_from_the_header_s_file() {
    use magnitude_artifacts::gguf::HeaderSource;
    let (_directory, store, path, digest, whole) = damaged_cached_header().await;
    let known = BTreeMap::from([(path.clone(), digest.clone())]);
    let served = std::sync::atomic::AtomicUsize::new(0);
    let assessed = super::StoredHeaders::read(
        &store,
        known,
        BTreeMap::new(),
        Vec::new(),
        |headers| {
            served.fetch_add(1, Ordering::Relaxed);
            header_answer(&headers.header(&path).unwrap().directory)
        },
    );
    assert_eq!(assessed, whole);
    assert_eq!(
        served.load(Ordering::Relaxed),
        2,
        "the skeleton's answer was discarded"
    );
    let Some(Ok(cached)) = store.cached_header_directory(&digest) else {
        panic!("the header is cached whole again");
    };
    assert_eq!(header_answer(&cached), whole);
}

/// A skeleton that lost a payload is never served again in the same read, even when discarding
/// its cache entry fails: every pass here puts the damaged entry back, as a cache whose entries
/// can't be removed keeps it, and the read still ends with the whole header's answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_lost_skeleton_is_not_served_again_when_its_discard_fails() {
    use magnitude_artifacts::gguf::HeaderSource;
    let (directory, store, path, digest, whole) = damaged_cached_header().await;
    let cache = walk_files(directory.path())
        .into_iter()
        .filter(|file| {
            file.parent().is_some_and(|parent| {
                parent.ends_with("gguf-header-chunks") || parent.ends_with("gguf-headers")
            })
        })
        .map(|file| {
            let bytes = std::fs::read(&file).unwrap();
            (file, bytes)
        })
        .collect::<Vec<_>>();
    let known = BTreeMap::from([(path.clone(), digest)]);
    let passes = std::sync::atomic::AtomicUsize::new(0);
    let assessed = super::StoredHeaders::read(
        &store,
        known,
        BTreeMap::new(),
        Vec::new(),
        |headers| {
            let pass = passes.fetch_add(1, Ordering::Relaxed) + 1;
            assert!(pass <= 2, "a skeleton found lost is served again");
            for (file, bytes) in &cache {
                std::fs::write(file, bytes).unwrap();
            }
            header_answer(&headers.header(&path).unwrap().directory)
        },
    );
    assert_eq!(assessed, whole);
    assert_eq!(passes.load(Ordering::Relaxed), 2);
}

/// Every file under `root`.
fn walk_files(root: &std::path::Path) -> Vec<PathBuf> {
    std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .flat_map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                walk_files(&path)
            } else {
                vec![path]
            }
        })
        .collect()
}

/// Regression test (BUG-054): when `target + auto_drafter` fits at 32K (`Auto`) and only `target`
/// plain fits at 64K (`Fits · Without DFlash`), `context_candidates`, local model projection,
/// `ManagedModelAssessments`, drafter candidates, and live load resolution MUST all agree via the
/// single-owner admission rule:
/// - Setting explicit context `64K` with `drafter = Auto` sheds the drafter cleanly so assessment
///   reports `Fits` at `64K` (`DrafterVerdict::None`) and load resolution omits the drafter.
/// - Resetting context back to `Auto` restores the drafter (`SpeculativeDecoding` at `32K`).
/// - Explicitly pinning the drafter (`DrafterChoice::Reference`) honestly refuses `64K` across
///   BOTH `context_candidates` (`fits: false`, no `Withholds`) AND assessment (`DoesNotFit`).
#[tokio::test(flavor = "multi_thread")]
async fn explicit_context_sheds_auto_drafter_consistently_across_candidates_assessment_and_load() {
    Box::pin(explicit_context_sheds_auto_drafter_consistently_body()).await;
}

async fn probe_explicit_context_budget(
    base_root: magnitude_service_contracts::models::ModelRoot,
    target_path: &std::path::Path,
    draft_path: &std::path::Path,
) -> (ModelId, u32, u64) {
    let probe_config = LocalModelsConfiguration {
        roots: vec![base_root],
        ..LocalModelsConfiguration::default()
    };
    let probe = Box::pin(live_fixture_from(
        probe_config,
        false,
        budget_environment(64 * 1024 * 1024 * 1024),
    ))
    .await;
    let probe_listed = probe.local.list_local().await.expect("probe list");
    let model_id = probe_listed
        .models
        .iter()
        .find(|m| m.files.first().is_some_and(|f| f.path == target_path))
        .expect("target model discovered")
        .model_id
        .clone();
    let target_mat = Box::pin(probe._candidates.model_target(&model_id, super::Reach::Local))
        .await
        .expect("target material")
        .material;
    let draft_mat = probe
        ._candidates
        .local_drafter(draft_path.to_path_buf())
        .expect("draft material");
    let plain_64k_bytes = match probe
        ._candidates
        .assess_with_context(
            &target_mat,
            None,
            magnitude_engine::options::ModelMethod::Plain,
            ContextChoice::Fixed { tokens: 65_536 },
        )
        .await
        .expect("plain 64k")
        .profile
    {
        ModelAssessment::Fits { memory, .. } => memory[0].required_bytes,
        other => panic!("plain 64K should fit in 64 GB probe: {other:?}"),
    };
    let drafted_32k_bytes = match probe
        ._candidates
        .assess_with_context(
            &target_mat,
            Some(&draft_mat),
            magnitude_engine::options::ModelMethod::Auto,
            ContextChoice::Fixed { tokens: 32_768 },
        )
        .await
        .expect("drafted 32k")
        .profile
    {
        ModelAssessment::Fits { memory, .. } => memory[0].required_bytes,
        other => panic!("drafted 32K should fit in 64 GB probe: {other:?}"),
    };
    let drafted_48k_bytes = match probe
        ._candidates
        .assess_with_context(
            &target_mat,
            Some(&draft_mat),
            magnitude_engine::options::ModelMethod::Auto,
            ContextChoice::Fixed { tokens: 49_152 },
        )
        .await
        .expect("drafted 48k")
        .profile
    {
        ModelAssessment::Fits { memory, .. } => memory[0].required_bytes,
        other => panic!("drafted 48K should fit in 64 GB probe: {other:?}"),
    };
    let drafted_64k_bytes = match probe
        ._candidates
        .assess_with_context(
            &target_mat,
            Some(&draft_mat),
            magnitude_engine::options::ModelMethod::Auto,
            ContextChoice::Fixed { tokens: 65_536 },
        )
        .await
        .expect("drafted 64k")
        .profile
    {
        ModelAssessment::Fits { memory, .. } => memory[0].required_bytes,
        other => panic!("drafted 64K should fit in 64 GB probe: {other:?}"),
    };
    probe._candidates.shutdown();

    let (expected_auto_rung, lower, upper) = if drafted_32k_bytes.max(plain_64k_bytes) < drafted_48k_bytes {
        (32_768_u32, drafted_32k_bytes.max(plain_64k_bytes), drafted_48k_bytes)
    } else {
        (49_152_u32, drafted_48k_bytes.max(plain_64k_bytes), drafted_64k_bytes)
    };
    assert!(
        lower < upper,
        "expected lower={lower} < upper={upper} (32K={drafted_32k_bytes}, 48K={drafted_48k_bytes}, 64K={drafted_64k_bytes}, plain64K={plain_64k_bytes})"
    );
    (model_id, expected_auto_rung, lower + (upper - lower) / 2)
}

async fn explicit_context_sheds_auto_drafter_consistently_body() {
    use magnitude_service_contracts::models::{
        ContextAttachment, ContextCandidatesRequest, ContextDrafterEffect, DrafterAttachment,
        DrafterChoice, DrafterWithheldReason, ModelAssessmentDomainSnapshot,
        ModelAssessmentEntryState, ModelAssessments as _, ModelRoot, ModelRootKind,
    };

    let folder = tempfile::tempdir().expect("model folder");
    let mut target_gguf = llama(7, Encoding::Q8_0);
    target_gguf.set("llama.context_length", Meta::U32(65_536));
    let (target_bytes, target_len) = target_gguf.bytes();
    let target_path = folder.path().join("llama-64k-Q8_0.gguf");
    write_complete_bytes(&target_path, &target_bytes, target_len);

    let (draft_bytes, draft_len) = dflash(HIDDEN).bytes();
    let draft_path = folder.path().join("llama-dflash.gguf");
    write_complete_bytes(&draft_path, &draft_bytes, draft_len);

    let base_root = ModelRoot {
        kind: ModelRootKind::Folder,
        path: folder.path().to_path_buf(),
        enabled: true,
    };
    let (model_id, expected_auto_rung, budget) =
        Box::pin(probe_explicit_context_budget(base_root.clone(), &target_path, &draft_path)).await;

    let initial_config = LocalModelsConfiguration {
        roots: vec![base_root.clone()],
        ..LocalModelsConfiguration::default()
    };
    let fixture = Box::pin(live_fixture_from(
        initial_config.clone(),
        false,
        budget_environment(budget),
    ))
    .await;
    let (_measurement_tx, measurement_rx) = tokio::sync::watch::channel(
        crate::assessment::measurement::MeasurementStatus::stored(
            fixture.assessor.environment().setup.clone(),
        ),
    );
    let assessments = crate::assessment::ManagedModelAssessments::start(
        Arc::clone(&fixture.assessor),
        Arc::clone(&fixture.explore),
        fixture.local.clone(),
        measurement_rx,
        crate::assessment::HostDevice::new(&crate::device_lock::DeviceLock::default(), false),
    );

    let wait_assessed = |expected_choice: ContextChoice| {
        let assessments = Arc::clone(&assessments);
        let model_id = model_id.clone();
        async move {
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
            loop {
                let snapshot = assessments.snapshot().await.expect("snapshot");
                if let ModelAssessmentDomainSnapshot::Available { entries, .. } = &snapshot.models
                    && let Some(entry) = entries.iter().find(|e| e.subject.model_id() == &model_id)
                    && let ModelAssessmentEntryState::Assessed {
                        context_choice,
                        drafter_withheld,
                        drafter_withheld_reason,
                        profiles,
                        ..
                    } = &entry.state
                    && *context_choice == expected_choice
                    && !profiles.is_empty()
                {
                    return (
                        *drafter_withheld,
                        *drafter_withheld_reason,
                        profiles[0].clone(),
                    );
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "timed out waiting for assessment at {expected_choice:?}"
                );
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        }
    };

    // 1. At Auto + Auto: `expected_auto_rung` fits with DFlash (`Auto`), 64K fits without DFlash (`Withholds`).
    let contexts = fixture
        ._candidates
        .contexts(ContextCandidatesRequest::Model {
            model_id: model_id.clone(),
            vision: None,
        })
        .await
        .expect("context candidates");
    assert_eq!(
        contexts.auto_rung,
        Some(expected_auto_rung),
        "Auto chooses {expected_auto_rung} with DFlash: {contexts:#?}"
    );
    let rung_auto = contexts
        .rungs
        .iter()
        .find(|r| r.tokens == expected_auto_rung)
        .expect("auto rung");
    assert!(rung_auto.fits);
    assert_eq!(rung_auto.drafter_effect, None);
    let rung_64k = contexts.rungs.iter().find(|r| r.tokens == 65_536).expect("64K rung");
    assert!(rung_64k.fits, "64K rung fits without DFlash: {rung_64k:#?}");
    assert_eq!(
        rung_64k.drafter_effect,
        Some(ContextDrafterEffect::Withholds {
            method: SpeculativeMethod::DFlash,
        })
    );

    let (withheld_auto, _, assessment_auto) = wait_assessed(ContextChoice::Auto).await;
    assert!(!withheld_auto);
    assert!(
        matches!(
            assessment_auto,
            ModelAssessment::Fits {
                served: ServingProfile {
                    context_length
                },
                drafter: DrafterVerdict::Bound {
                    method: SpeculativeMethod::DFlash,
                    ..
                },
                ..
            } if context_length == expected_auto_rung
        ),
        "Auto assessment fits at {expected_auto_rung} with bound DFlash: {assessment_auto:#?}"
    );
    let (_, draft_at_auto) = fixture.load_files(&model_id).await;
    assert_eq!(draft_at_auto.as_deref(), Some(draft_path.as_path()));

    // 2. User sets explicit context 64K with drafter = Auto:
    //    Auto drafter MUST be shed consistently across projection, assessment, drafters, and load!
    let fixed_64k = ContextChoice::Fixed { tokens: 65_536 };
    let mut cfg_64k = initial_config.clone();
    cfg_64k.contexts.push(ContextAttachment {
        model_id: model_id.clone(),
        context: fixed_64k,
    });
    fixture.local.configure(cfg_64k).await.expect("configure 64K");
    fixture
        ._candidates
        .refresh_context_drafter_fit(&model_id)
        .await
        .expect("refresh context drafter fit");

    let serving_64k = fixture
        .resolver
        .serving_configuration(&model_id)
        .expect("serving config at 64K");
    assert!(
        matches!(serving_64k.bundle, ServableModelBundle::Standalone { .. }),
        "serving bundle at explicit 64K must shed Auto DFlash: {serving_64k:#?}"
    );
    let listed_64k = fixture.local.list_local().await.expect("list at 64K");
    let row_64k = listed_64k
        .models
        .iter()
        .find(|m| m.model_id == model_id)
        .expect("row at 64K");
    assert_eq!(row_64k.drafter, None);
    assert!(row_64k.drafter_withheld);
    assert_eq!(
        row_64k.drafter_withheld_reason,
        Some(DrafterWithheldReason::DoesNotFit)
    );

    let (withheld_64k, withheld_reason_64k, assessment_64k) = wait_assessed(fixed_64k).await;
    assert!(withheld_64k);
    assert_eq!(withheld_reason_64k, Some(DrafterWithheldReason::DoesNotFit));
    assert!(
        matches!(
            assessment_64k,
            ModelAssessment::Fits {
                served: ServingProfile {
                    context_length: 65_536
                },
                drafter: DrafterVerdict::None,
                ..
            }
        ),
        "explicit 64K assessment must report Fits without drafter (no HTTP 422 DoesNotFit): {assessment_64k:#?}"
    );
    let (_, draft_at_64k) = fixture.load_files(&model_id).await;
    assert_eq!(
        draft_at_64k, None,
        "live load resolution at explicit 64K must omit the shed Auto drafter"
    );
    let drafters_64k = fixture
        ._candidates
        .drafters(DrafterCandidatesRequest::Model {
            model_id: model_id.clone(),
            other: None,
            vision: None,
        })
        .await
        .expect("drafters at 64K");
    let dflash_64k = drafters_64k
        .candidates
        .iter()
        .find(|c| c.reference == DrafterReference::Local { path: draft_path.clone() })
        .expect("DFlash listed at 64K");
    assert!(is_bound(&dflash_64k.verdict));
    assert!(!dflash_64k.automatic);
    assert_eq!(
        dflash_64k.withheld_reason,
        Some(DrafterWithheldReason::DoesNotFit)
    );

    // 3. Resetting context back to Auto cleanly restores the Auto drafter!
    fixture
        .local
        .configure(initial_config.clone())
        .await
        .expect("reset context to Auto");
    fixture
        ._candidates
        .refresh_context_drafter_fit(&model_id)
        .await
        .expect("refresh back to Auto");
    let serving_restored = fixture
        .resolver
        .serving_configuration(&model_id)
        .expect("serving config restored");
    assert!(
        matches!(
            serving_restored.bundle,
            ServableModelBundle::SpeculativeDecoding {
                method: SpeculativeMethod::DFlash,
                ..
            }
        ),
        "resetting context to Auto must restore Auto DFlash: {serving_restored:#?}"
    );
    let (withheld_restored, _, assessment_restored) = wait_assessed(ContextChoice::Auto).await;
    assert!(!withheld_restored);
    assert!(matches!(
        assessment_restored,
        ModelAssessment::Fits {
            served: ServingProfile {
                context_length
            },
            drafter: DrafterVerdict::Bound {
                method: SpeculativeMethod::DFlash,
                ..
            },
            ..
        } if context_length == expected_auto_rung
    ));
    let (_, draft_restored) = fixture.load_files(&model_id).await;
    assert_eq!(draft_restored.as_deref(), Some(draft_path.as_path()));

    // 4. Explicitly pinned drafter (`DrafterChoice::Reference`) still refuses 64K honestly across
    //    BOTH `context_candidates` AND assessment!
    let mut cfg_pinned_64k = initial_config;
    cfg_pinned_64k.drafters.push(DrafterAttachment {
        model_id: model_id.clone(),
        drafter: DrafterChoice::Reference {
            reference: DrafterReference::Local {
                path: draft_path.clone(),
            },
        },
    });
    cfg_pinned_64k.contexts.push(ContextAttachment {
        model_id: model_id.clone(),
        context: fixed_64k,
    });
    fixture
        .local
        .configure(cfg_pinned_64k)
        .await
        .expect("configure pinned drafter + 64K");
    fixture
        ._candidates
        .refresh_context_drafter_fit(&model_id)
        .await
        .expect("refresh pinned");

    let pinned_contexts = fixture
        ._candidates
        .contexts(ContextCandidatesRequest::Model {
            model_id: model_id.clone(),
            vision: None,
        })
        .await
        .expect("pinned context candidates");
    let pinned_64k_rung = pinned_contexts
        .rungs
        .iter()
        .find(|r| r.tokens == 65_536)
        .expect("pinned 64K rung");
    assert!(
        !pinned_64k_rung.fits,
        "pinned drafter must honestly refuse 64K in context_candidates: {pinned_64k_rung:#?}"
    );
    assert_eq!(pinned_64k_rung.drafter_effect, None);

    let (withheld_pinned, _, assessment_pinned) = wait_assessed(fixed_64k).await;
    assert!(!withheld_pinned);
    assert!(
        matches!(
            assessment_pinned,
            ModelAssessment::DoesNotFit {
                drafter: DrafterVerdict::Bound {
                    method: SpeculativeMethod::DFlash,
                    ..
                },
                ..
            }
        ),
        "pinned drafter at 64K must report DoesNotFit: {assessment_pinned:#?}"
    );

    assessments.shutdown();
    fixture._candidates.shutdown();
}

/// Regression test (BUG-054): an uninstalled Explore model's drafter withholding also updates
/// whenever its configured context choice transitions between `Auto` (fits with DFlash) and an
/// explicit `Fixed` rung (fits only plain), and back to `Auto`.
#[tokio::test(flavor = "multi_thread")]
async fn explore_model_drafter_withholding_updates_on_context_choice_change() {
    Box::pin(explore_model_drafter_withholding_updates_body()).await;
}

async fn explore_model_drafter_withholding_updates_body() {
    use magnitude_service_contracts::models::{ContextAttachment, DrafterWithheldReason};

    let model_id = qwen_catalog_id();
    let probe = live_fixture_from(
        LocalModelsConfiguration::default(),
        true,
        budget_environment(64 * 1024 * 1024 * 1024),
    )
    .await;
    let matched = probe
        ._candidates
        .lineage
        .variant(&model_id)
        .expect("Qwen catalog model");
    let (target, drafter) = probe
        ._candidates
        .catalog_bundle_materials(&matched.model.configuration.bundle)
        .await
        .expect("catalog materials");
    let high_rung = 262_144_u32;
    let plain_high = match probe
        ._candidates
        .assess_with_context(
            &target,
            None,
            magnitude_engine::options::ModelMethod::Plain,
            ContextChoice::Fixed { tokens: high_rung },
        )
        .await
        .expect("plain high")
        .profile
    {
        ModelAssessment::Fits { memory, .. } => memory[0].required_bytes,
        other => panic!("expected plain high fit: {other:?}"),
    };
    let drafted_32k = match probe
        ._candidates
        .assess_with_context(
            &target,
            drafter.as_ref(),
            magnitude_engine::options::ModelMethod::DFlash,
            ContextChoice::Fixed { tokens: 32_768 },
        )
        .await
        .expect("drafted 32k")
        .profile
    {
        ModelAssessment::Fits { memory, .. } => memory[0].required_bytes,
        other => panic!("expected drafted 32K fit: {other:?}"),
    };
    let drafted_high = match probe
        ._candidates
        .assess_with_context(
            &target,
            drafter.as_ref(),
            magnitude_engine::options::ModelMethod::DFlash,
            ContextChoice::Fixed { tokens: high_rung },
        )
        .await
        .expect("drafted high")
        .profile
    {
        ModelAssessment::Fits { memory, .. } => memory[0].required_bytes,
        other => panic!("expected drafted high fit: {other:?}"),
    };
    probe._candidates.shutdown();

    let lower = drafted_32k.max(plain_high);
    assert!(lower < drafted_high);
    let budget = lower + (drafted_high - lower) / 2;

    let fixture = live_fixture_from(
        LocalModelsConfiguration::default(),
        true,
        budget_environment(budget),
    )
    .await;
    let subject = magnitude_service_contracts::models::ModelAssessmentSubject {
        model_id: model_id.clone(),
    };

    // Wait for initial Auto Explore drafter fit to settle (DFlash admitted at Auto).
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    while !fixture.resolver.knows_explore_drafter_fit(&model_id) {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(fixture.resolver.explore_drafter_withheld_reason(&model_id), None);
    assert!(matches!(
        fixture
            .resolver
            .assessment_configuration(&subject)
            .expect("config at Auto")
            .bundle,
        ServableModelBundle::SpeculativeDecoding { .. }
    ));

    // Configure Fixed(256K): Explore drafter withholding flips to DoesNotFit and bundle becomes Standalone!
    let fixed_cfg = LocalModelsConfiguration {
        contexts: vec![ContextAttachment {
            model_id: model_id.clone(),
            context: ContextChoice::Fixed { tokens: high_rung },
        }],
        ..LocalModelsConfiguration::default()
    };
    fixture.local.configure(fixed_cfg).await.expect("configure fixed");
    fixture
        ._candidates
        .refresh_context_drafter_fit(&model_id)
        .await
        .expect("refresh explore fixed");
    assert_eq!(
        fixture.resolver.explore_drafter_withheld_reason(&model_id),
        Some(DrafterWithheldReason::DoesNotFit)
    );
    assert!(matches!(
        fixture
            .resolver
            .assessment_configuration(&subject)
            .expect("config at Fixed")
            .bundle,
        ServableModelBundle::Standalone { .. }
    ));

    // Reset back to Auto: Explore drafter is restored!
    fixture
        .local
        .configure(LocalModelsConfiguration::default())
        .await
        .expect("reset Auto");
    fixture
        ._candidates
        .refresh_context_drafter_fit(&model_id)
        .await
        .expect("refresh explore Auto");
    assert_eq!(fixture.resolver.explore_drafter_withheld_reason(&model_id), None);
    assert!(matches!(
        fixture
            .resolver
            .assessment_configuration(&subject)
            .expect("config restored Auto")
            .bundle,
        ServableModelBundle::SpeculativeDecoding { .. }
    ));

    fixture._candidates.shutdown();
}

#[tokio::test]
async fn model_assessor_release_caches_clears_preparations() {
    let (_dir, models) = bare_store().await;
    let catalog = RecommendableModelCatalog {
        models: Vec::new(),
        diagnostics: Vec::new(),
    };
    let resolver = ModelDomainResolver::new(Arc::clone(&models), catalog.clone());
    let release = Arc::new(ReleaseCatalog::without_material(catalog).unwrap());
    let assessor = ModelAssessor::new(models, resolver, release, cpu_environment());

    let key = (
        Arc::<str>::from("structure-1"),
        magnitude_service_models::ServableModelBundleKey("bundle-1".to_owned()),
    );
    let _cell = assessor.preparation_cell(&key);
    assert_eq!(assessor.preparation_cache_len(), 1);

    assessor.release_caches();
    assert_eq!(assessor.preparation_cache_len(), 0);
}

#[test]
fn search_recommendation_early_exit_prunes_non_resident_and_probes_smallest_on_does_not_fit() {
    use crate::assessment::candidates::{
        prune_search_recommendation_queue, CancelOnDrop, ClassifiedGroup, SearchProgress,
    };
    use crate::assessment::CachedModelAssessment;
    use magnitude_service_contracts::models::{
        ColdExperts, MemoryBreakdown, ModelAssessmentId, ModelCapabilities, ModelPerformance,
        ModelPlacement, ModelReasoningCapabilities, ModelResidency, PerformanceEvidence,
        ProjectorVerdict, StreamedBank, StreamedBankParts,
    };
    use magnitude_service_models::candidate_files::{CandidateFileRole, CandidateGguf, GgufGroup};
    use std::collections::{BTreeSet, VecDeque};
    use std::num::NonZeroU64;

    const GIB: u64 = 1 << 30;
    const VRAM_12G: u64 = 12 * GIB;

    let make_group = |name: &str, gib: u64| GgufGroup {
        files: vec![CandidateGguf {
            path: PathBuf::from(format!("model-{name}.gguf")),
            size_bytes: gib * GIB,
        }],
    };
    let make_classified = |name: &str, gib: u64| ClassifiedGroup {
        group: make_group(name, gib),
        role: CandidateFileRole::Target {
            architecture: Some("qwen3moe".to_owned()),
        },
        header_digest: format!("digest-{name}"),
        local_digest: None,
        local_id: None,
        quantization: Some(name.to_owned()),
        embedded_mtp: false,
        base_repositories: BTreeSet::new(),
        unreadable: None,
    };
    let make_caps = || ModelCapabilities {
        vision: false,
        tools: false,
        structured_output: false,
        reasoning: ModelReasoningCapabilities {
            supported: false,
            efforts: Vec::new(),
            default_effort: None,
        },
    };
    let make_streamed = |tok_s: f64| CachedModelAssessment {
        capabilities: make_caps(),
        template_fingerprint: "tpl".to_owned(),
        fingerprint: None,
        profile: ModelAssessment::Fits {
            profile: ServingProfile { context_length: 131_072 },
            served: ServingProfile { context_length: 65_536 },
            assessment_id: ModelAssessmentId("a".to_owned()),
            memory: Vec::new(),
            memory_breakdown: MemoryBreakdown {
                weights_bytes: 20 * GIB,
                context_bytes: GIB,
                overhead_bytes: GIB,
            },
            placement: ModelPlacement {
                device_bytes: 8 * GIB,
                host_bytes: 12 * GIB,
                disk_bytes: 0,
                lookup_disk_bytes: 0,
                mesh: None,
            },
            residency: ModelResidency::Streamed {
                bank: StreamedBank::try_from(StreamedBankParts {
                    experts: NonZeroU64::new(128).unwrap(),
                    slots: 64,
                    floor_slots: 16,
                    cold_experts: ColdExperts::HostRam {
                        cache_bytes: 12 * GIB,
                    },
                })
                .unwrap(),
                performance: ModelPerformance::Estimated {
                    samples: vec![PerformanceEvidence {
                        context_tokens: 50_000,
                        estimated_tokens_per_second: tok_s,
                    }],
                },
                floor_performance: ModelPerformance::Pending,
            },
            projector: ProjectorVerdict::None,
            drafter: DrafterVerdict::None,
        },
    };
    let make_does_not_fit = || CachedModelAssessment {
        capabilities: make_caps(),
        template_fingerprint: "tpl".to_owned(),
        fingerprint: None,
        profile: ModelAssessment::DoesNotFit {
            profile: ServingProfile { context_length: 131_072 },
            shortfall: ServingProfile { context_length: 32_768 },
            assessment_id: ModelAssessmentId("b".to_owned()),
            memory: Vec::new(),
            limiting_resource: "cuda:0".to_owned(),
            deficit_bytes: 4 * GIB,
            projector: ProjectorVerdict::None,
            drafter: DrafterVerdict::None,
            tight_fit_context: None,
            fits_without_vision: false,
        },
    };

    // Case 1: Fast Streamed MoE fit on 12 GB GPU where NO remaining quant fits < 12 GB VRAM
    // must stop immediately instead of scanning all 20+ intermediate quants.
    let assessed_streamed = vec![
        (make_classified("Q8_0", 36), Some(make_streamed(22.0))),
        (make_classified("Q6_K", 28), Some(make_streamed(24.0))),
    ];
    let mut remaining_large = VecDeque::from([
        make_group("Q5_K_M", 24),
        make_group("Q4_K_M", 20),
        make_group("Q3_K_M", 16),
        make_group("Q2_K", 13),
    ]);
    let mut probed = false;
    assert_eq!(
        prune_search_recommendation_queue(
            &assessed_streamed,
            &mut remaining_large,
            &mut probed,
            Some(VRAM_12G),
        ),
        SearchProgress::Done
    );
    assert!(remaining_large.is_empty());

    // Case 2: Fast Streamed fit on 12 GB GPU WITH a sub-12 GB quant available skips all
    // intermediate >= 12 GB quants and checks ONLY the sub-12 GB quant(s) for Resident.
    let mut remaining_mixed = VecDeque::from([
        make_group("Q5_K_M", 24),
        make_group("Q4_K_M", 20),
        make_group("Q3_K_M", 15),
        make_group("IQ2_XS", 10),
        make_group("BF16", 70),
    ]);
    assert_eq!(
        prune_search_recommendation_queue(
            &assessed_streamed,
            &mut remaining_mixed,
            &mut probed,
            Some(VRAM_12G),
        ),
        SearchProgress::Continue
    );
    assert_eq!(remaining_mixed.len(), 1);
    assert_eq!(remaining_mixed[0].size_bytes(), 10 * GIB);

    // Case 3: All-DoesNotFit probes the smallest quantized version immediately, then stops
    // once the smallest quant also returns DoesNotFit (no 25-quant crawl).
    let mut assessed_dnf = vec![
        (make_classified("Q8_0", 72), Some(make_does_not_fit())),
        (make_classified("Q6_K", 58), Some(make_does_not_fit())),
    ];
    let mut remaining_dnf = VecDeque::from([
        make_group("Q5_K_M", 48),
        make_group("Q4_K_M", 40),
        make_group("Q3_K_M", 32),
        make_group("Q2_K", 26),
        make_group("BF16", 140),
    ]);
    let mut probed_smallest = false;
    assert_eq!(
        prune_search_recommendation_queue(
            &assessed_dnf,
            &mut remaining_dnf,
            &mut probed_smallest,
            Some(VRAM_12G),
        ),
        SearchProgress::Continue
    );
    assert!(probed_smallest);
    assert_eq!(
        remaining_dnf.front().unwrap().size_bytes(),
        26 * GIB,
        "smallest quantized version must be promoted to front"
    );
    // Simulate evaluating that smallest quant as DoesNotFit -> stops immediately!
    assessed_dnf.push((make_classified("Q2_K", 26), Some(make_does_not_fit())));
    assert_eq!(
        prune_search_recommendation_queue(
            &assessed_dnf,
            &mut remaining_dnf,
            &mut probed_smallest,
            Some(VRAM_12G),
        ),
        SearchProgress::Done
    );

    // Case 4: Slow Streamed fit (< 10 tok/s) on 12 GB GPU where no remaining quant fits < 12 GB
    // probes only the smallest quant next and then stops (avoiding 8 slow giant-MoE assessments).
    let mut assessed_slow = vec![
        (make_classified("Q8_0", 200), Some(make_streamed(2.5))),
        (make_classified("Q6_K", 160), Some(make_streamed(2.8))),
    ];
    let mut remaining_slow = VecDeque::from([
        make_group("Q5_K_M", 135),
        make_group("Q4_K_M", 110),
        make_group("Q3_K_M", 85),
        make_group("Q2_K", 60),
    ]);
    let mut probed_slow = false;
    assert_eq!(
        prune_search_recommendation_queue(
            &assessed_slow,
            &mut remaining_slow,
            &mut probed_slow,
            Some(VRAM_12G),
        ),
        SearchProgress::Continue
    );
    assert!(probed_slow);
    assert_eq!(remaining_slow.len(), 1);
    assert_eq!(remaining_slow[0].size_bytes(), 60 * GIB);
    assessed_slow.push((make_classified("Q2_K", 60), Some(make_streamed(4.0))));
    remaining_slow.clear();
    assert_eq!(
        prune_search_recommendation_queue(
            &assessed_slow,
            &mut remaining_slow,
            &mut probed_slow,
            Some(VRAM_12G),
        ),
        SearchProgress::Done
    );

    // Case 5: CancelOnDrop flips cooperative cancellation flag on drop.
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let _guard = CancelOnDrop(Arc::clone(&flag));
        assert!(!flag.load(std::sync::atomic::Ordering::Relaxed));
    }
    assert!(flag.load(std::sync::atomic::Ordering::Relaxed));
}

/// Regression (#694): assessing HF candidates (`hugging_face_target`, `hugging_face_drafter`,
/// `search_recommendation`, `inspect_hugging_face`, and pairing a virtual HF target with a
/// curated `ReleaseBundleHeaders` drafter) must produce accurate results with zero `.work`
/// materialization and zero orphaned `indexes/inspections/gguf` writes.
#[tokio::test(flavor = "multi_thread")]
async fn hf_assessment_and_curated_drafter_pairing_write_zero_work_or_inspection_files() {
    use magnitude_engine::options::ModelMethod;
    use magnitude_service_models::RecommendedVersions;
    use std::path::Path;

    let fixture = fixture(Vec::new()).await;
    let catalog = fixture.assessor.release_catalog().catalog().clone();
    let catalog_model = catalog.models[0].clone();
    let target_bytes = llama(7, Encoding::Q8_0).bytes().0;
    let draft_bytes = dflash(HIDDEN).bytes().0;
    let release = Arc::new(
        ReleaseCatalog::without_material(catalog.clone())
            .expect("release catalog")
            .with_bundle_headers(
                &catalog_model,
                BTreeMap::from([(PathBuf::from("llama-Q8_0.gguf"), target_bytes)]),
                BTreeMap::from([(PathBuf::from("dflash.gguf"), draft_bytes)]),
            )
            .expect("release bundle headers"),
    );
    let resolver = ModelDomainResolver::new(Arc::clone(&fixture.models), catalog);
    let assessor = Arc::new(ModelAssessor::new(
        Arc::clone(&fixture.models),
        resolver,
        release,
        cpu_environment(),
    ));
    let candidates = ManagedModelCandidates::new(
        assessor,
        Arc::clone(&fixture.lineage),
        super::engine_architectures(),
        Arc::new(StubLocal(Vec::new(), LocalModelsConfiguration::default())),
        crate::assessment::HostDevice::new(&crate::device_lock::DeviceLock::default(), false),
    );

    let cache_root = fixture._directory.path().join("cache");
    // Fixture setup calls `hugging_face_package` to build the stub catalog; remove any setup
    // `.work` directory now and verify `build_model` did not leak any orphaned GGUF inspections.
    let _ = std::fs::remove_dir_all(cache_root.join(".work"));
    assert!(
        walk_files(&cache_root.join("indexes/inspections/gguf")).is_empty(),
        "ephemeral remote_preview build_model must not write orphaned indexes/inspections/gguf"
    );

    let snapshot = candidates
        .snapshot(COMMUNITY, &commit('c'))
        .await
        .expect("community snapshot");

    // 1. `hugging_face_target` uses virtual paths and matches cached identity.
    let target_material = candidates
        .hugging_face_target(&snapshot, vec![PathBuf::from("llama-Q8_0.gguf")], None)
        .await
        .expect("virtual hf target");
    assert!(
        !target_material.primary().exists(),
        "virtual HF target path must not exist on disk: {:?}",
        target_material.primary()
    );
    let q8_file = snapshot
        .gguf_files
        .iter()
        .find(|f| f.path == Path::new("llama-Q8_0.gguf"))
        .expect("q8 snapshot file");
    let group = magnitude_service_models::candidate_files::GgufGroup {
        files: vec![magnitude_service_models::candidate_files::CandidateGguf {
            path: q8_file.path.clone(),
            size_bytes: q8_file.size_bytes,
        }],
    };
    let cached_id = candidates
        .cached_hugging_face_identity(&snapshot, &group, None)
        .await
        .expect("cached hf identity");
    assert_eq!(target_material.identity, cached_id);
    let plain_assessed = candidates
        .assess(&target_material, None, ModelMethod::Plain)
        .await
        .expect("assess virtual hf target");
    assert!(matches!(plain_assessed.profile, ModelAssessment::Fits { .. }));

    // 2. `hugging_face_drafter` uses virtual paths and pairs with virtual HF target.
    let hf_drafter = candidates
        .hugging_face_drafter(&snapshot, Path::new("dflash-draft.gguf"))
        .await
        .expect("virtual hf drafter");
    assert!(
        !hf_drafter.path.exists(),
        "virtual HF drafter path must not exist on disk: {:?}",
        hf_drafter.path
    );
    let hf_drafted = candidates
        .assess(&target_material, Some(&hf_drafter), ModelMethod::DFlash)
        .await
        .expect("assess virtual hf target + virtual hf drafter");
    assert!(matches!(hf_drafted.profile, ModelAssessment::Fits { .. }));

    // 3. `drafter_material` uses in-memory `ReleaseBundleHeaders` (draft-only) when paired with a
    //    virtual HF target, without materializing sparse files.
    let curated_drafter = candidates
        .drafter_material(catalog_model.configuration.bundle.clone())
        .await
        .expect("curated drafter material")
        .expect("separate curated drafter");
    assert!(
        !curated_drafter.path.exists(),
        "curated release drafter path must be virtual, not materialized on disk: {:?}",
        curated_drafter.path
    );
    let curated_drafted = candidates
        .assess(&target_material, Some(&curated_drafter), ModelMethod::DFlash)
        .await
        .expect("assess virtual hf target + in-memory curated drafter");
    assert!(matches!(curated_drafted.profile, ModelAssessment::Fits { .. }));

    // 4. `search_recommendation` (`recommended_version`) succeeds cleanly in both foreground and
    // background (`IdleDrip`) modes and shares the same recommendation cache.
    let recommended = candidates
        .recommended_version(COMMUNITY.to_owned(), commit('c'), false)
        .await;
    assert!(
        matches!(
            recommended,
            magnitude_service_models::SearchRecommendation::Version(_)
        ),
        "expected Version from search_recommendation, got {recommended:?}"
    );
    let background_recommended = candidates
        .recommended_version(COMMUNITY.to_owned(), commit('c'), true)
        .await;
    assert_eq!(background_recommended, recommended);

    // 5. `inspect_hugging_face` assesses all versions accurately.
    let inspection = candidates
        .inspect(CandidateInspectionRequest::HuggingFace {
            repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
            revision: "main".to_owned(),
        })
        .await
        .expect("inspect hugging face");
    assert_eq!(inspection.versions.len(), 4);
    assert!(matches!(
        version(&inspection, "llama-Q8_0.gguf").assessment,
        Some(ModelAssessment::Fits { .. })
    ));

    // 6. `drafters` on the HF candidate binds both the curated drafter and the companion HF drafter.
    let drafter_list = candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: hugging_face_candidate(COMMUNITY, 'c', "llama-Q8_0.gguf"),
            other: None,
        })
        .await
        .expect("drafter list for hf candidate");
    assert!(
        drafter_list.candidates.iter().any(|c| {
            c.category == DrafterCategory::CuratedDrafter
                && matches!(c.verdict, DrafterVerdict::Bound { .. })
        }),
        "curated drafter must bind against virtual HF target"
    );
    assert!(
        drafter_list.candidates.iter().any(|c| {
            c.category == DrafterCategory::NextToModel
                && matches!(c.verdict, DrafterVerdict::Bound { .. })
        }),
        "repository HF drafter must bind against virtual HF target"
    );

    // Final invariant: zero files/directories in cache/.work and zero orphaned GGUF inspections!
    assert!(
        !cache_root.join(".work").exists(),
        "HF candidate assessment must never create cache/.work"
    );
    assert!(
        walk_files(&cache_root.join("indexes/inspections/gguf")).is_empty(),
        "HF candidate assessment must never write indexes/inspections/gguf"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn exact_catalog_target_discovers_local_sibling_drafter_and_explicit_other() {
    let fixture = fixture(Vec::new()).await;
    let folder = tempfile::tempdir().expect("local folder");
    let target_gguf = llama(7, Encoding::Q8_0);
    write_complete(&folder.path().join("llama-Q8_0.gguf"), &target_gguf);
    let mut sibling_drafter = dflash(HIDDEN);
    sibling_drafter.set("general.name", Meta::Str("DFlash-EQ4".into()));
    write_complete(
        &folder.path().join("llama-DFlash-EQ4.gguf"),
        &sibling_drafter,
    );

    let drafters = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::Local {
                    path: folder.path().to_path_buf(),
                },
                target: vec!["llama-Q8_0.gguf".to_owned()],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("drafter candidates")
        .candidates;

    assert!(
        drafters.iter().any(|candidate| {
            candidate.category == DrafterCategory::NextToModel
                && candidate.name == "llama-DFlash-EQ4.gguf"
                && matches!(candidate.verdict, DrafterVerdict::Bound { .. })
        }),
        "exact catalog target in a local folder must discover sibling drafter next to it: {drafters:#?}"
    );
    assert_eq!(
        drafters[0].name, "llama-DFlash-EQ4.gguf",
        "local sibling drafter must be preferred ahead of curated remote drafter: {drafters:#?}"
    );

    let explicit_local = folder.path().join("llama-DFlash-EQ4.gguf");
    let catalog_with_other = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Model {
            model_id: fixture.catalog_id.clone(),
            other: Some(explicit_local.display().to_string()),
            vision: None,
        })
        .await
        .expect("explicit local drafter on HF catalog model");
    assert_eq!(
        catalog_with_other.entered,
        Some(DrafterReference::Local {
            path: explicit_local.clone(),
        }),
        "explicit local drafter path on catalog model must resolve to entered=Some(Local): {catalog_with_other:#?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn hub_enrichment_failure_does_not_contaminate_local_fit_state() {
    Box::pin(async {
        use magnitude_service_contracts::models::{ModelRoot, ModelRootKind};
        use magnitude_service_models::CustomModelEnrichment as _;

        let directory = tempfile::tempdir().expect("tempdir");
        let hf_cache = directory.path().join("hf-cache");
        let repo_root = hf_cache.join("models--community--Llama-Finetune-GGUF");
        let blob_path = repo_root.join("blobs").join("a".repeat(64));
        write_complete(&blob_path, &llama(7, Encoding::Q8_0));
        let snapshot_dir = repo_root.join("snapshots").join(commit('c'));
        std::fs::create_dir_all(&snapshot_dir).expect("snapshot dir");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&blob_path, snapshot_dir.join("llama-Q8_0.gguf"))
            .expect("symlink");
        #[cfg(not(unix))]
        write_complete(&snapshot_dir.join("llama-Q8_0.gguf"), &llama(7, Encoding::Q8_0));

        let closed_listener =
            std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let closed_port = closed_listener.local_addr().expect("addr").port();
        drop(closed_listener);

        let mut config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("inventory config");
        config.hub_endpoint = Some(format!("http://127.0.0.1:{closed_port}"));
        config.local_models = LocalModelsConfiguration {
            roots: vec![ModelRoot {
                kind: ModelRootKind::HuggingFaceCache,
                path: hf_cache,
                enabled: true,
            }],
            ..LocalModelsConfiguration::default()
        };
        config.architectures = super::engine_architectures();
        let models = Arc::new(
            ManagedModelStore::open(
                config,
                Arc::new(|_| Ok::<u64, std::convert::Infallible>(u64::MAX)),
            )
            .await
            .expect("open store"),
        );
        models.ensure_model_inventory().await.expect("scan");
        let catalog = RecommendableModelCatalog {
            models: Vec::new(),
            diagnostics: Vec::new(),
        };
        let lineage = CatalogLineage::new(Arc::clone(&models), catalog.clone());
        let resolver = ModelDomainResolver::new(Arc::clone(&models), catalog.clone());
        let downloads = Arc::new(
            magnitude_service_models::ManagedModelDownloads::open(Arc::clone(&models))
                .await
                .expect("downloads"),
        );
        let services = magnitude_service_models::managed_model_services(
            resolver.clone(),
            downloads,
            Arc::new(NoModelEffects),
            Arc::new(NoModelEffects),
        )
        .expect("services");
        let release = Arc::new(ReleaseCatalog::without_material(catalog).expect("release"));
        let assessor = Arc::new(ModelAssessor::new(
            Arc::clone(&models),
            resolver.clone(),
            release,
            cpu_environment(),
        ));
        let candidates = ManagedModelCandidates::new(
            Arc::clone(&assessor),
            lineage,
            super::engine_architectures(),
            services.local.clone(),
            crate::assessment::HostDevice::new(&crate::device_lock::DeviceLock::default(), false),
        );
        let _ = candidates.resolver.set(resolver.clone());
        let hf_model = &services.local.list_local().await.expect("list").models[0];
        let hf_cfg = resolver
            .serving_configuration(&hf_model.model_id)
            .expect("hf cfg");
        let hf_target_id = super::bundle_target(&hf_cfg.bundle).id.0.clone();

        assert!(hf_model.model_id.as_str().starts_with("hf:"));
        assert!(
            candidates
                .enrich_model(&hf_model.model_id, super::Reach::Hub)
                .await
                .is_err(),
            "Reach::Hub enrichment must fail when Hub refuses connections"
        );
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            candidates.enrich_custom_models(&resolver, super::Reach::Hub),
        )
        .await;
        assert!(
            !candidates.enrichment.knows_local_drafter_fit(
                &hf_model.model_id,
                &hf_target_id,
                ContextChoice::Auto,
                VisionChoice::Auto,
            ),
            "Reach::Hub enrichment failure must never call record_local_fit_failed"
        );
    })
    .await;
}

/// Regression test for the CPU-only load hang where background enrichment
/// (`AssessmentPriority::BackgroundCatalog`) acquired `self.gates.lock(evidence)` before
/// awaiting `self.host.share(priority)` (`DeviceLock::share_for_background_host`), while an
/// interactive load (`EngineResidency::load` -> `refresh_auto_target_if_measured` ->
/// `settle_model_enrichment` -> `enrich_model_in(..., Interactive)`) held residency's
/// `DeviceShare` and awaited the same `self.gates.lock(evidence)` — causing an AB-BA deadlock
/// until the request timed out.
#[tokio::test(flavor = "multi_thread")]
async fn background_host_assessment_blocked_by_residency_never_deadlocks_interactive_enrichment() {
    Box::pin(async {
        use magnitude_service_contracts::models::{ModelRoot, ModelRootKind};

        let directory = tempfile::tempdir().expect("tempdir");
        let hf_cache = directory.path().join("hf-cache");
        let repo_root = hf_cache.join("models--community--Llama-Finetune-GGUF");
        let blob_path = repo_root.join("blobs").join("b".repeat(64));
        write_complete(&blob_path, &llama(7, Encoding::Q8_0));
        let snapshot_dir = repo_root.join("snapshots").join(commit('d'));
        std::fs::create_dir_all(&snapshot_dir).expect("snapshot dir");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&blob_path, snapshot_dir.join("llama-Q8_0.gguf"))
            .expect("symlink");
        #[cfg(not(unix))]
        write_complete(&snapshot_dir.join("llama-Q8_0.gguf"), &llama(7, Encoding::Q8_0));

        let mut config = InventoryConfig::with_roots(
            directory.path().join("models"),
            directory.path().join("cache"),
        )
        .expect("inventory config");
        config.local_models = LocalModelsConfiguration {
            roots: vec![ModelRoot {
                kind: ModelRootKind::HuggingFaceCache,
                path: hf_cache,
                enabled: true,
            }],
            ..LocalModelsConfiguration::default()
        };
        config.architectures = super::engine_architectures();
        let models = Arc::new(
            ManagedModelStore::open(
                config,
                Arc::new(|_| Ok::<u64, std::convert::Infallible>(u64::MAX)),
            )
            .await
            .expect("open store"),
        );
        models.ensure_model_inventory().await.expect("scan");
        let catalog = RecommendableModelCatalog {
            models: Vec::new(),
            diagnostics: Vec::new(),
        };
        let lineage = CatalogLineage::new(Arc::clone(&models), catalog.clone());
        let resolver = ModelDomainResolver::new(Arc::clone(&models), catalog.clone());
        let downloads = Arc::new(
            magnitude_service_models::ManagedModelDownloads::open(Arc::clone(&models))
                .await
                .expect("downloads"),
        );
        let services = magnitude_service_models::managed_model_services(
            resolver.clone(),
            downloads,
            Arc::new(NoModelEffects),
            Arc::new(NoModelEffects),
        )
        .expect("services");
        let release = Arc::new(ReleaseCatalog::without_material(catalog).expect("release"));
        let env = cpu_environment();
        let assessor = Arc::new(ModelAssessor::new(
            Arc::clone(&models),
            resolver.clone(),
            release,
            Arc::clone(&env),
        ));
        let device = crate::device_lock::DeviceLock::default();
        let candidates = Arc::new(ManagedModelCandidates::new(
            Arc::clone(&assessor),
            lineage,
            super::engine_architectures(),
            services.local.clone(),
            crate::assessment::HostDevice::new(&device, true),
        ));
        let _ = candidates.resolver.set(resolver.clone());
        let model_id = services.local.list_local().await.expect("list").models[0]
            .model_id
            .clone();

        // Simulate `EngineResidency::load` holding a residency `DeviceShare` (non-idle)
        // right after `preview()` (`the load's experts are placed`) and before
        // `refresh_auto_target_if_measured()`.
        let residency_share = device.try_share().expect("residency share");

        // Concurrent background enrichment for the same model must yield to the loading
        // residency share without holding `self.gates.lock(evidence)`.
        let bg_candidates = Arc::clone(&candidates);
        let bg_env = Arc::clone(&env);
        let bg_model_id = model_id.clone();
        let bg_task = tokio::spawn(async move {
            let permit = bg_candidates
                .assessor
                .acquire_background_permit(
                    crate::assessment::assessor::BackgroundPriority::BackgroundCatalog,
                )
                .await;
            bg_candidates
                .enrich_model_in(
                    &bg_env,
                    &bg_model_id,
                    super::Reach::Local,
                    crate::assessment::assessor::AssessmentAdmission::Background(&permit),
                )
                .await
        });

        // Give the background task time to reach `HostDevice::share(Background)`.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(
            !bg_task.is_finished(),
            "background host enrichment must wait while residency holds an active loading share"
        );

        // Interactive enrichment called from `EngineResidency::load` while holding
        // `residency_share` must complete promptly rather than deadlocking on `self.gates`.
        let interactive = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            candidates.enrich_model_in(
                &env,
                &model_id,
                super::Reach::Local,
                crate::assessment::assessor::AssessmentAdmission::Interactive,
            ),
        )
        .await
        .expect("interactive enrichment deadlocked against background host share")
        .expect("interactive enrichment succeeded");
        let _ = interactive;

        // Releasing residency unblocks the waiting background task, which hits the cache.
        drop(residency_share);
        tokio::time::timeout(std::time::Duration::from_secs(5), bg_task)
            .await
            .expect("background enrichment did not resume after residency released")
            .expect("background task join")
            .expect("background enrichment succeeded");
    })
    .await;
}

#[tokio::test]
async fn candidate_target_resolves_shared_shard_split_when_caller_passes_naive_split_set() {
    let mut full = llama(7, Encoding::Q8_0);
    let total = full.tensors.len() as u32;
    let last = full.tensors.pop().expect("at least one tensor for shard 2");
    let mut shard1 = full;
    shard1.set("split.no", Meta::U32(0));
    shard1.set("split.count", Meta::U32(2));
    shard1.set("split.tensors.count", Meta::U32(total));
    let mut shard2 = Gguf::default();
    shard2.set("split.no", Meta::U32(1));
    shard2.set("split.count", Meta::U32(2));
    shard2.set("split.tensors.count", Meta::U32(total));
    shard2.tensors.push(last);

    let repo = "magnitudedev/Shared-Shard-Test";
    let rev = commit('d');
    let extra = BTreeMap::from([(
        repo.to_owned(),
        StubRepository {
            commit: rev.clone(),
            files: vec![
                StubFile::new("EQ4/Model-EQ4-00001-of-00002.gguf", &shard1),
                StubFile::new("ngram/Model-ngram-IQ4_NL.gguf", &shard2),
            ],
            card_base_models: Vec::new(),
        },
    )]);
    let fixture = fixture_with(Vec::new(), LocalModelsConfiguration::default(), false, extra).await;

    // A caller that only knew the primary shard or its naive `split_set` guess (e.g. a NotInstalled
    // shared-shard Added model) must resolve through `resolve_snapshot_shards` instead of failing
    // with 422 `integrity_failed: preview GGUF EQ4/Model-EQ4-00002-of-00002.gguf does not exist`.
    let response = fixture
        .candidates
        .drafters(DrafterCandidatesRequest::Candidate {
            candidate: ModelCandidate {
                source: CandidateSource::HuggingFace {
                    repository: HuggingFaceRepositoryId::new(repo).unwrap(),
                    commit: rev,
                },
                target: vec![
                    "EQ4/Model-EQ4-00001-of-00002.gguf".to_owned(),
                    "EQ4/Model-EQ4-00002-of-00002.gguf".to_owned(),
                ],
                projector: None,
                drafter: None,
                context: ContextChoice::Auto,
            },
            other: None,
        })
        .await
        .expect("shared-shard candidate drafters must resolve real ngram shard");
    let _ = response;
}

/// Regression test 1 (Class A lock-order unification): Warm CPU `IdleDrip` already holding a
/// `HostDevice` share (`L1`) when `ForegroundLoadGuard` (`L0`) starts must drain cleanly through
/// the non-pausable `preparation_scheduler` (`L3`) so `DeviceLock::quiet_for_tuning()` never
/// deadlocks.
#[tokio::test(flavor = "multi_thread")]
async fn warm_cpu_idle_drip_foreground_load_guard_quiet_for_tuning_never_deadlocks() {
    use crate::assessment::HostDevice;
    use crate::assessment::assessor::{AssessmentAdmission, BackgroundPriority};

    let fixture = fixture(Vec::new()).await;
    let assessor = Arc::clone(&fixture.assessor);
    let device = crate::device_lock::DeviceLock::default();
    let host = HostDevice::new(&device, true);

    let has_share = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());

    let drip_assessor = Arc::clone(&assessor);
    let drip_host = host.clone();
    let drip_has_share = Arc::clone(&has_share);
    let drip_proceed = Arc::clone(&proceed);
    let drip = tokio::spawn(async move {
        let permit = drip_assessor
            .acquire_background_permit(BackgroundPriority::IdleDrip)
            .await;
        let _share = drip_host
            .share(AssessmentAdmission::Background(&permit))
            .await
            .expect("host CPU share");
        drip_has_share.notify_one();
        drip_proceed.notified().await;
        drip_assessor
            .run_preparation_with_admission(AssessmentAdmission::Background(&permit), || 42usize)
            .await
    });

    has_share.notified().await;
    let load_guard = assessor.pause_background_for_load();
    proceed.notify_one();

    let quiet = tokio::time::timeout(std::time::Duration::from_secs(2), device.quiet_for_tuning())
        .await
        .expect("quiet_for_tuning deadlocked against IdleDrip under ForegroundLoadGuard");
    let value = tokio::time::timeout(std::time::Duration::from_secs(2), drip)
        .await
        .expect("IdleDrip preparation did not drain under ForegroundLoadGuard")
        .expect("IdleDrip join");
    assert_eq!(value, 42);
    drop(quiet);
    drop(load_guard);
}

/// Regression test 2 (Class A lock-order unification): Cold CPU `IdleDrip` × `ForegroundLoadGuard`
/// × `demand_measurement()` / `device.try_job()` must drain the in-flight `IdleDrip` share and
/// keep queued `IdleDrip` paused at `background_scheduler` (`L0'`) so the measurement job acquires
/// the device promptly.
#[tokio::test(flavor = "multi_thread")]
async fn cold_cpu_idle_drip_foreground_load_guard_demand_measurement_never_deadlocks() {
    use crate::assessment::HostDevice;
    use crate::assessment::assessor::{AssessmentAdmission, BackgroundPriority};

    let fixture = fixture(Vec::new()).await;
    let assessor = Arc::clone(&fixture.assessor);
    let device = crate::device_lock::DeviceLock::default();
    let host = HostDevice::new(&device, true);

    let has_share = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());

    let drip1_assessor = Arc::clone(&assessor);
    let drip1_host = host.clone();
    let drip1_has_share = Arc::clone(&has_share);
    let drip1_proceed = Arc::clone(&proceed);
    let drip1 = tokio::spawn(async move {
        let permit = drip1_assessor
            .acquire_background_permit(BackgroundPriority::IdleDrip)
            .await;
        let _share = drip1_host
            .share(AssessmentAdmission::Background(&permit))
            .await
            .expect("host CPU share");
        drip1_has_share.notify_one();
        drip1_proceed.notified().await;
        drip1_assessor
            .run_preparation_with_admission(AssessmentAdmission::Background(&permit), || 7usize)
            .await
    });

    has_share.notified().await;
    let load_guard = assessor.pause_background_for_load();
    let demand = device.demand_measurement();

    // A second IdleDrip arriving under ForegroundLoadGuard must stay paused at L0'.
    let drip2_assessor = Arc::clone(&assessor);
    let drip2_host = host.clone();
    let drip2 = tokio::spawn(async move {
        let permit = drip2_assessor
            .acquire_background_permit(BackgroundPriority::IdleDrip)
            .await;
        let _share = drip2_host
            .share(AssessmentAdmission::Background(&permit))
            .await;
    });

    proceed.notify_one();

    // Measurement job waits for the in-flight IdleDrip share to drop and takes the device.
    let mut changes = device.changes();
    let job = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let Some(job) = device.try_job() {
                return job;
            }
            changes.changed().await;
        }
    })
    .await
    .expect("measurement job deadlocked waiting for IdleDrip under ForegroundLoadGuard");

    assert_eq!(
        tokio::time::timeout(std::time::Duration::from_secs(2), drip1)
            .await
            .expect("in-flight IdleDrip did not finish")
            .expect("drip1 join"),
        7
    );
    assert!(
        !drip2.is_finished(),
        "queued IdleDrip must remain paused at background_scheduler while ForegroundLoadGuard is held"
    );

    drop(job);
    drop(demand);
    drop(load_guard);
    tokio::time::timeout(std::time::Duration::from_secs(2), drip2)
        .await
        .expect("queued IdleDrip did not resume after ForegroundLoadGuard dropped")
        .expect("drip2 join");
}

/// Regression test 3 (Class A lock-order unification): On GPU (`host == false`), an `IdleDrip`
/// task holding a shared evidence gate and preparation `OnceCell` (`L2`) when
/// `ForegroundLoadGuard` starts must drain through `preparation_scheduler` (`L3`) so an
/// `Interactive` request waiting on the same gate/`OnceCell` never deadlocks.
#[tokio::test(flavor = "multi_thread")]
async fn gpu_idle_drip_foreground_load_guard_interactive_same_evidence_never_deadlocks() {
    use crate::assessment::{HostDevice, KeyedGate};
    use crate::assessment::assessor::{AssessmentAdmission, BackgroundPriority};

    let fixture = fixture(Vec::new()).await;
    let assessor = Arc::clone(&fixture.assessor);
    let device = crate::device_lock::DeviceLock::default();
    let host = HostDevice::new(&device, false);
    let gates = Arc::new(KeyedGate::<String>::new());
    let cell = Arc::new(tokio::sync::OnceCell::<usize>::new());

    let in_cell = Arc::new(tokio::sync::Notify::new());
    let proceed = Arc::new(tokio::sync::Notify::new());

    let drip_assessor = Arc::clone(&assessor);
    let drip_host = host.clone();
    let drip_gates = Arc::clone(&gates);
    let drip_cell = Arc::clone(&cell);
    let drip_in_cell = Arc::clone(&in_cell);
    let drip_proceed = Arc::clone(&proceed);
    let drip = tokio::spawn(async move {
        let permit = drip_assessor
            .acquire_background_permit(BackgroundPriority::IdleDrip)
            .await;
        assert!(
            drip_host
                .share(AssessmentAdmission::Background(&permit))
                .await
                .is_none()
        );
        let _gate = drip_gates.lock("same-evidence".to_owned()).await;
        let value = drip_cell
            .get_or_try_init(|| async {
                drip_in_cell.notify_one();
                drip_proceed.notified().await;
                Ok::<usize, ()>(
                    drip_assessor
                        .run_preparation_with_admission(
                            AssessmentAdmission::Background(&permit),
                            || 99usize,
                        )
                        .await,
                )
            })
            .await
            .copied()
            .expect("cell init");
        value
    });

    in_cell.notified().await;
    let load_guard = assessor.pause_background_for_load();

    let inter_assessor = Arc::clone(&assessor);
    let inter_gates = Arc::clone(&gates);
    let inter_cell = Arc::clone(&cell);
    let interactive = tokio::spawn(async move {
        let _gate = inter_gates.lock("same-evidence".to_owned()).await;
        inter_cell
            .get_or_try_init(|| async {
                Ok::<usize, ()>(
                    inter_assessor
                        .run_preparation_with_admission(AssessmentAdmission::Interactive, || 0usize)
                        .await,
                )
            })
            .await
            .copied()
            .expect("interactive cell read")
    });

    proceed.notify_one();

    let (drip_val, inter_val) = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        let d = drip.await.expect("drip join");
        let i = interactive.await.expect("interactive join");
        (d, i)
    })
    .await
    .expect("GPU Interactive deadlocked on same-evidence gate/OnceCell held by IdleDrip");
    assert_eq!(drip_val, 99);
    assert_eq!(inter_val, 99);
    drop(load_guard);
}

/// Regression test 4 (Class A lock-order unification): `ForegroundLoadGuard` pauses
/// `background_scheduler` (`IdleDrip` queued at `L0'`) while already-admitted background work on
/// the non-pausable `preparation_scheduler` (`L3`) drains unpaused.
#[tokio::test(flavor = "multi_thread")]
async fn foreground_load_guard_pauses_background_scheduler_while_preparation_scheduler_drains_unpaused() {
    use crate::assessment::assessor::{AssessmentAdmission, BackgroundPriority};

    let fixture = fixture(Vec::new()).await;
    let assessor = Arc::clone(&fixture.assessor);

    let prep_started = Arc::new(tokio::sync::Notify::new());
    let release_prep = Arc::new(std::sync::Barrier::new(2));

    let pre_permit = assessor
        .acquire_background_permit(BackgroundPriority::IdleDrip)
        .await;
    let in_flight_assessor = Arc::clone(&assessor);
    let in_flight_started = Arc::clone(&prep_started);
    let in_flight_release = Arc::clone(&release_prep);
    let in_flight = tokio::spawn(async move {
        let val = in_flight_assessor
            .run_preparation_with_admission(
                AssessmentAdmission::Background(&pre_permit),
                move || {
                    in_flight_started.notify_one();
                    in_flight_release.wait();
                    123usize
                },
            )
            .await;
        // A second leaf preparation under the already-admitted permit must ALSO run unpaused
        // while `ForegroundLoadGuard` is active.
        let val2 = in_flight_assessor
            .run_preparation_with_admission(AssessmentAdmission::Background(&pre_permit), || 456usize)
            .await;
        (val, val2)
    });

    prep_started.notified().await;

    let quiesce_assessor = Arc::clone(&assessor);
    let quiesce = tokio::spawn(async move {
        quiesce_assessor.quiesce_and_release_caches_for_load().await
    });
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    assert!(
        !quiesce.is_finished(),
        "quiesce must wait for the in-flight preparation closure to drain"
    );

    // New IdleDrip work must pause at background_scheduler (L0').
    let queued_assessor = Arc::clone(&assessor);
    let queued_drip = tokio::spawn(async move {
        let _permit = queued_assessor
            .acquire_background_permit(BackgroundPriority::IdleDrip)
            .await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    assert!(
        !queued_drip.is_finished(),
        "IdleDrip must pause at background_scheduler while ForegroundLoadGuard is active"
    );

    // Unblock the in-flight preparation closure: both preparations drain unpaused and quiesce returns.
    release_prep.wait();
    let (v1, v2) = tokio::time::timeout(std::time::Duration::from_secs(2), in_flight)
        .await
        .expect("already-admitted IdleDrip did not drain unpaused through preparation_scheduler")
        .expect("in_flight join");
    assert_eq!((v1, v2), (123, 456));

    let load_guard = tokio::time::timeout(std::time::Duration::from_secs(2), quiesce)
        .await
        .expect("quiesce_and_release_caches_for_load timed out")
        .expect("quiesce join");
    assert_eq!(assessor.preparation_active_counts(), (0, 0, 0));
    assert!(
        !queued_drip.is_finished(),
        "queued IdleDrip must remain paused until ForegroundLoadGuard drops"
    );

    drop(load_guard);
    tokio::time::timeout(std::time::Duration::from_secs(2), queued_drip)
        .await
        .expect("queued IdleDrip did not wake after ForegroundLoadGuard dropped")
        .expect("queued_drip join");
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn projector_acquisition_returns_none_when_projector_is_already_attached() {
    use magnitude_service_contracts::models::{
        AddedModel, HuggingFaceArtifactSelector, LocalModelPart,
    };
    use magnitude_service_models::ModelAcquisition as _;

    let cache = tempfile::tempdir().expect("Hugging Face cache");
    let repository_root = cache.path().join("models--community--Llama-Finetune-GGUF");
    let snapshot = repository_root.join("snapshots").join(commit('c'));
    std::fs::create_dir_all(&snapshot).unwrap();
    for (name, gguf) in [
        ("llama-Q8_0.gguf", llama(7, Encoding::Q8_0)),
        ("mmproj-F16.gguf", projector()),
    ] {
        let blob = repository_root
            .join("blobs")
            .join(StubFile::new(name, &gguf).sha256());
        write_sparse(&blob, &gguf);
        std::os::unix::fs::symlink(&blob, snapshot.join(name)).unwrap();
    }
    std::fs::create_dir_all(repository_root.join("refs")).unwrap();
    std::fs::write(repository_root.join("refs/main"), commit('c')).unwrap();

    let added = AddedModel {
        repository: HuggingFaceRepositoryId::new(COMMUNITY.to_owned()).unwrap(),
        path: HuggingFaceArtifactSelector::new("llama-Q8_0.gguf".to_owned()).unwrap(),
        revision: commit('c'),
        projector: Some("mmproj-F16.gguf".to_owned()),
    };
    let model_id = added.model_id();
    let fixture = live_fixture_reaching(
        LocalModelsConfiguration {
            added: vec![added],
            ..location(
                magnitude_service_contracts::models::ModelRootKind::HuggingFaceCache,
                cache.path(),
            )
        },
        false,
        cpu_environment(),
        LiveHub {
            snapshots_read: vec![(COMMUNITY, commit('c'))],
            reachable: false,
            ..LiveHub::default()
        },
    )
    .await;

    let listed = fixture.local.list_local().await.expect("list local");
    let local = listed
        .models
        .iter()
        .find(|model| model.model_id == model_id)
        .expect("installed added model");
    assert!(
        local
            .projector
            .as_ref()
            .is_some_and(|p| p.path.ends_with("mmproj-F16.gguf")),
        "projector must already be attached: {:?}",
        local.projector
    );

    // Asking to acquire LocalModelPart::Projector again must be an idempotent no-op without
    // touching the unreachable Hub.
    let bundle = fixture
        ._candidates
        .bundle(model_id, Some(LocalModelPart::Projector))
        .await
        .expect("idempotent projector acquisition");
    assert!(
        bundle.is_none(),
        "already-attached projector must return Ok(None), got {bundle:?}"
    );
}
