//! Real-weight Mistral 5 ("NemoChonk") 4-block parity against the standalone
//! PyTorch reference golden (`golden.json`).
//!
//! Covers all 6 end-to-end execution paths on a real backend
//! (`MAGNITUDE_TEST_DEVICE=auto|cuda|metal|vulkan|cpu`):
//! 1. Short prompt prefill + 4-token greedy decode logits (`M-`, `M`, `*E`, `ME`)
//! 2. Embedded MTP `depth = 3` sequential draft proposals (`HeadComponent::Target`)
//! 3. Separate standalone `MTP.gguf` `depth = 3` draft proposals bound to a
//!    trunk-only target (`HeadComponent::Draft`)
//! 4. Speculative 4-token verify + partial acceptance rollback (`acc = 1, 2, 3, 4`)
//!    both in short context and across `L = 2048` (`2047 + 4 -> 2051 > 2048` DSA)
//! 5. Long prompt `L = 2100 > 2048` DSA sparse selection logits
//! 6. Pixtral `120x160` `bicubic_f32` vision encoding (35 tokens) + trunk logits
//!
//! Run with:
//! `NEMOCHONK_PARITY_DIR=/path/to/nemochonk-nano-4blk [MAGNITUDE_TEST_DEVICE=cuda] \
//!   cargo test --release -p magnitude-engine --test nemochonk_parity -- --nocapture`
//! Without `NEMOCHONK_PARITY_DIR`, the test skips cleanly.

#![allow(
    clippy::disallowed_methods,
    reason = "a test starts threads and runtimes of its own"
)]

use magnitude_artifacts::gguf::{
    self, Array, Elements, Scalar, StoredHeader, StoredMetadata, Strings, Value as GgufValue,
};
use magnitude_chat::{
    output::OutputJournal,
    request::{
        ChatInput, Conversation, Entry, GenerationControls, GenerationRequest, ImageInput,
        OutputFormat, PromptCache, SamplingControls, ToolDefinition, Tools, UserPart,
    },
    schema::JsonSchema,
    ReasoningIntent, ToolChoice,
};
use magnitude_engine::{
    build_native_domain,
    chat::{generate as chat_generate, SessionEvent, SessionLimits},
    composition::{
        in_process_priced, EngineConfiguration, ReadyEngine, ResolvedEngineConfiguration,
    },
    invocation::{Invocation, ReleaseGuard},
    options::{
        standard_service_limits, DeviceSelection, ModelMethod, ModelPolicy, PackageOptions,
        ProjectorSelection,
    },
    worker::{connect_worker, run_worker, transport::channel_pair},
    LoadAttempt,
};
use magnitude_executor::UnpreparedUnits;
use magnitude_generation::EndOfGeneration;
use seismic::BackendName;
use magnitude_executor::{
    platform::{DeviceRequest, ReleaseRate},
    AheadVerdict, Demand, DraftForm, ExecutionPath, ExecutorDomain, FeatureReader, FeatureSpan,
    HeadPhase, Operation, Outcome, PhysicalDecision, RequestId, ReservedResources, RowResult, Rows,
    Sampling, SelectSpec, Selected, Shaping, StateBindings, TokenId, WorkKind,
};
use magnitude_family_contracts::{HeadComponent, InputLayout, PreparedModelInput, TokenPlan};
use magnitude_scheduler::{PrefillAllowance, ServiceLimits};
use magnitude_state::KvCodec;
use serde_json::Value;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempfile::NamedTempFile;

fn parity_dir() -> Option<PathBuf> {
    std::env::var_os("NEMOCHONK_PARITY_DIR").map(PathBuf::from)
}

fn target_gguf(dir: &Path) -> PathBuf {
    if let Some(name) = std::env::var_os("NEMOCHONK_PARITY_MODEL") {
        let p = PathBuf::from(name);
        return if p.is_absolute() { p } else { dir.join(p) };
    }
    for candidate in ["nemochonk-nano-4blk.gguf", "nemochonk-flash-4blk.gguf"] {
        let p = dir.join(candidate);
        if p.exists() {
            return p;
        }
    }
    dir.join("nemochonk-nano-4blk.gguf")
}

fn mtp_gguf(dir: &Path) -> PathBuf {
    if let Some(name) = std::env::var_os("NEMOCHONK_PARITY_MTP") {
        let p = PathBuf::from(name);
        return if p.is_absolute() { p } else { dir.join(p) };
    }
    let target = target_gguf(dir);
    let stem = target
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("nemochonk-nano-4blk");
    dir.join(format!("{stem}-mtp.gguf"))
}

/// RAII handle for the trunk-only target GGUF used to test separate MTP draft
/// binding (`HeadComponent::Draft`). Removes any synthesized temp file on Drop.
enum TrunkModel {
    Existing(PathBuf),
    Temp(NamedTempFile),
}

impl TrunkModel {
    fn path(&self) -> &Path {
        match self {
            Self::Existing(path) => path,
            Self::Temp(file) => file.path(),
        }
    }
}

/// Return a trunk-only target GGUF (no embedded MTP block) so `inspect_head`
/// binds the separate MTP draft GGUF rather than rejecting it because
/// `target.head.is_some()`. Uses `NEMOCHONK_PARITY_TRUNK_MODEL` when provided,
/// otherwise strips the trailing embedded MTP block (`blk.{block_count - 1}.*`)
/// into a temporary file cleaned up on Drop.
fn trunk_only_gguf(dir: &Path) -> TrunkModel {
    if let Some(name) = std::env::var_os("NEMOCHONK_PARITY_TRUNK_MODEL") {
        let p = PathBuf::from(name);
        return TrunkModel::Existing(if p.is_absolute() { p } else { dir.join(p) });
    }
    let src_path = target_gguf(dir);
    let mut src = std::fs::File::open(&src_path)
        .unwrap_or_else(|e| panic!("open target GGUF {src_path:?}: {e}"));
    let src_dir = gguf::read_directory(&mut src)
        .unwrap_or_else(|e| panic!("read GGUF directory {src_path:?}: {e}"));
    let src_data_offset = src_dir.data_offset;
    src.seek(SeekFrom::Start(0)).unwrap();
    let header = StoredHeader::read(&mut src)
        .unwrap_or_else(|e| panic!("read stored GGUF header {src_path:?}: {e}"));

    let nextn = header
        .value("nemochonk.nextn_predict_layers")
        .and_then(GgufValue::unsigned)
        .unwrap_or(0);
    if nextn == 0 {
        return TrunkModel::Existing(src_path);
    }
    assert_eq!(
        nextn, 1,
        "expected nemochonk.nextn_predict_layers == 1 in embedded target, got {nextn}"
    );

    let block_count = header
        .value("nemochonk.block_count")
        .and_then(GgufValue::unsigned)
        .expect("nemochonk.block_count metadata");
    assert!(
        block_count >= 2,
        "expected block_count >= 2 with embedded MTP, got {block_count}"
    );
    let trunk_blocks = block_count - 1;
    let mtp_prefix = format!("blk.{trunk_blocks}.");

    // Pre-filter `nemochonk.operand_recipe.{tensors,recipes}` removing any
    // tensor belonging to the stripped MTP block.
    let filtered_recipes: Option<(Vec<String>, Vec<String>)> = match (
        header.value("nemochonk.operand_recipe.tensors"),
        header.value("nemochonk.operand_recipe.recipes"),
    ) {
        (Some(GgufValue::Array(tensors)), Some(GgufValue::Array(recipes))) => {
            let Elements::String(t_names) = tensors.elements().expect("decode recipe tensors")
            else {
                panic!("nemochonk.operand_recipe.tensors must be a string array");
            };
            let Elements::String(r_names) = recipes.elements().expect("decode recipe ids") else {
                panic!("nemochonk.operand_recipe.recipes must be a string array");
            };
            assert_eq!(
                t_names.len(),
                r_names.len(),
                "operand_recipe.tensors and operand_recipe.recipes length mismatch"
            );
            let mut kept_t = Vec::with_capacity(t_names.len());
            let mut kept_r = Vec::with_capacity(r_names.len());
            for (t, r) in t_names.iter().zip(r_names.iter()) {
                if !t.starts_with(&mtp_prefix) {
                    kept_t.push(t.to_owned());
                    kept_r.push(r.to_owned());
                }
            }
            Some((kept_t, kept_r))
        }
        _ => None,
    };
    let drop_operand_recipes = filtered_recipes
        .as_ref()
        .is_some_and(|(tensors, _)| tensors.is_empty());

    let mut new_metadata: Vec<StoredMetadata> = Vec::with_capacity(header.metadata.len());
    for mut entry in header.metadata {
        match entry.metadata.name.as_str() {
            "nemochonk.nextn_predict_layers" | "nemochonk.nextn_shared_target_tensors" => continue,
            "nemochonk.block_count" => {
                entry.metadata.value = match entry.metadata.value {
                    GgufValue::Scalar(Scalar::Unsigned(_)) => {
                        GgufValue::Scalar(Scalar::Unsigned(trunk_blocks))
                    }
                    GgufValue::Scalar(Scalar::Signed(_)) => {
                        GgufValue::Scalar(Scalar::Signed(trunk_blocks as i64))
                    }
                    other => panic!("unexpected nemochonk.block_count scalar: {other:?}"),
                };
            }
            "nemochonk.attention.head_count"
            | "nemochonk.attention.head_count_kv"
            | "nemochonk.feed_forward_length"
            | "nemochonk.expert_feed_forward_length" => {
                if let GgufValue::Array(ref arr) = entry.metadata.value {
                    if arr.len() == block_count as usize {
                        let sliced = match arr.elements().expect("decode per-block array") {
                            Elements::Unsigned(vals) => {
                                Array::from(vals[..trunk_blocks as usize].to_vec())
                            }
                            Elements::Signed(vals) => {
                                Array::from(vals[..trunk_blocks as usize].to_vec())
                            }
                            other => panic!(
                                "unexpected per-block array kind for {}: {other:?}",
                                entry.metadata.name
                            ),
                        };
                        entry.metadata.value = GgufValue::Array(sliced);
                    }
                }
            }
            "nemochonk.operand_recipe.version" => {
                if drop_operand_recipes {
                    continue;
                }
            }
            "nemochonk.operand_recipe.tensors" => {
                if drop_operand_recipes {
                    continue;
                }
                if let Some((ref kept_t, _)) = filtered_recipes {
                    let strings: Strings = kept_t.iter().map(String::as_str).collect();
                    entry.metadata.value = GgufValue::Array(Array::from(strings));
                }
            }
            "nemochonk.operand_recipe.recipes" => {
                if drop_operand_recipes {
                    continue;
                }
                if let Some((_, ref kept_r)) = filtered_recipes {
                    let strings: Strings = kept_r.iter().map(String::as_str).collect();
                    entry.metadata.value = GgufValue::Array(Array::from(strings));
                }
            }
            _ => {}
        }
        new_metadata.push(entry);
    }

    let kept_tensors: Vec<_> = header
        .tensors
        .iter()
        .filter(|t| !t.name.starts_with(&mtp_prefix))
        .collect();
    assert!(
        kept_tensors.len() < header.tensors.len(),
        "expected at least one {mtp_prefix}* tensor to strip from {src_path:?}"
    );

    let new_header = StoredHeader::new(
        header.version,
        new_metadata,
        kept_tensors
            .iter()
            .map(|t| (t.name.clone(), t.shape.clone(), t.encoding)),
    )
    .expect("construct trunk-only GGUF header");
    let encoded_header = new_header.encode().expect("encode trunk-only GGUF header");

    let temp = tempfile::Builder::new()
        .prefix(".nemochonk-trunk-")
        .suffix(".gguf")
        .tempfile_in(dir)
        .or_else(|_| {
            tempfile::Builder::new()
                .prefix("nemochonk-trunk-")
                .suffix(".gguf")
                .tempfile()
        })
        .expect("create temporary trunk-only GGUF");

    {
        let mut dst = BufWriter::with_capacity(4 * 1024 * 1024, temp.as_file());
        dst.write_all(&encoded_header).expect("write trunk header");
        let mut copy_buf = vec![0u8; 4 * 1024 * 1024];
        let zero_pad = [0u8; 4096];
        let mut dst_data_pos = 0u64;
        for (src_tensor, dst_tensor) in kept_tensors.iter().zip(&new_header.tensors) {
            assert_eq!(src_tensor.nbytes, dst_tensor.nbytes);
            let mut pad = dst_tensor
                .offset
                .checked_sub(dst_data_pos)
                .expect("monotone tensor offsets");
            while pad > 0 {
                let chunk = (pad as usize).min(zero_pad.len());
                dst.write_all(&zero_pad[..chunk]).expect("write alignment pad");
                pad -= chunk as u64;
                dst_data_pos += chunk as u64;
            }
            src.seek(SeekFrom::Start(src_data_offset + src_tensor.offset))
                .expect("seek source tensor");
            let mut remaining = src_tensor.nbytes;
            while remaining > 0 {
                let chunk = (remaining as usize).min(copy_buf.len());
                src.read_exact(&mut copy_buf[..chunk])
                    .expect("read source tensor bytes");
                dst.write_all(&copy_buf[..chunk])
                    .expect("write trunk tensor bytes");
                remaining -= chunk as u64;
                dst_data_pos += chunk as u64;
            }
        }
        dst.flush().expect("flush trunk-only GGUF");
    }

    eprintln!(
        "[trunk_only_gguf] stripped {mtp_prefix}* ({} -> {} tensors, block_count {block_count} -> {trunk_blocks}) into {:?}",
        header.tensors.len(),
        new_header.tensors.len(),
        temp.path()
    );
    TrunkModel::Temp(temp)
}

fn device_request() -> DeviceRequest {
    std::env::var("MAGNITUDE_TEST_DEVICE")
        .map(|s| s.parse().expect("valid MAGNITUDE_TEST_DEVICE"))
        .unwrap_or(DeviceRequest::Automatic)
}

fn resolve_config(
    target: PathBuf,
    projector: ProjectorSelection,
    draft: Option<PathBuf>,
    method: ModelMethod,
    context_tokens: usize,
) -> ResolvedEngineConfiguration {
    EngineConfiguration {
        package: PackageOptions::single(target, projector, draft),
        model: ModelPolicy {
            draft_policy: None,
            method,
            mtp_proposals: matches!(method, ModelMethod::Mtp).then_some(3),
            kv_codec: Some(KvCodec::Dense),
            lookahead: false,
            exported_logits_rows: 16,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        },
        context_tokens: Some(context_tokens),
        image_cells: None,
        service: ServiceLimits {
            prefill: PrefillAllowance::Explicit(512),
            decode_tokens: 16,
            decode_share: 0.5,
            locality_seconds: 1.0,
            conversations: std::num::NonZeroUsize::MIN,
        },
        path: ExecutionPath::Native,
        device: device_request(),
        kernel_cache: std::env::var_os("MAGNITUDE_TEST_KERNEL_CACHE").map(PathBuf::from),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .expect("resolve engine configuration")
}

fn greedy(position: usize) -> SelectSpec {
    SelectSpec {
        sampling: Sampling::Greedy,
        seed: 0,
        position,
        domain: 0,
        mask: None,
        shaping: Shaping::default(),
        history: None,
    }
}

fn argmax(logits: &[f32]) -> (u32, f32) {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        assert!(v.is_finite(), "non-finite logit at {i}: {v}");
        if v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    (best_i, best_v)
}

fn top10_check(label: &str, logits: &[f32], golden_top10: &Value, max_logit_tol: f32) {
    let ids: Vec<u32> = golden_top10["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let ref_vals: Vec<f32> = golden_top10["logits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let (got_top1, got_top1_val) = argmax(logits);
    let mut max_diff = 0.0f32;
    for (&id, &rv) in ids.iter().zip(&ref_vals) {
        let diff = (logits[id as usize] - rv).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    eprintln!(
        "[{label}] top1: got={got_top1} ({got_top1_val:.4}) ref={} ({:.4}) | top10 max_abs_diff={max_diff:.4}",
        ids[0], ref_vals[0]
    );
    assert_eq!(
        got_top1, ids[0],
        "{label}: top-1 token mismatch (got {got_top1} val={got_top1_val:.4}, ref {} val={:.4}, our[ref]={:.4})",
        ids[0], ref_vals[0], logits[ids[0] as usize]
    );
    assert!(
        max_diff <= max_logit_tol,
        "{label}: top-10 max_abs_diff {max_diff:.4} > tol {max_logit_tol}"
    );
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path:?}: {e}"))
}

#[inline(never)]
fn run_short_prefill(
    domain: &mut ExecutorDomain,
    mut bindings: StateBindings,
    req: RequestId,
    prompt: &[TokenId],
    golden_top10: &Value,
    tag: &str,
) -> (magnitude_executor::FeatureRows, StateBindings) {
    let prefill_op = Operation::Forward {
        request: req,
        position: 0,
        tokens: prompt.to_vec(),
        kind: WorkKind::Prefill,
        conditioning: None,
        demand: Demand::SELECT | Demand::LOGITS | Demand::FEATURES,
        select: vec![greedy(prompt.len() - 1)],
        committed: prompt.len(),
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let ReservedResources::Target(res) = domain
        .reserve(&mut bindings, std::slice::from_ref(&prefill_op))
        .unwrap()
        .into_resources()
    else {
        panic!("expected target reservation");
    };
    let flight = domain
        .submit_target(bindings, std::slice::from_ref(&prefill_op), res)
        .unwrap_or_else(|e| panic!("submit prefill: {:?}", e.error()));
    let (mut done, bindings) = domain.finish_target(flight).unwrap();
    let pending = done.pop().unwrap();
    let Outcome::Forward { rows, .. } = pending.outcome().clone() else {
        panic!("expected Forward outcome");
    };
    let prefill_logits = rows
        .last()
        .unwrap()
        .logits
        .as_ref()
        .unwrap()
        .read_to_host()
        .unwrap();
    let feat_ref = rows.iter().find_map(|r| r.features.clone()).unwrap();
    let prefill_features = domain
        .read(&FeatureSpan::new(feat_ref, 0, prompt.len()).unwrap())
        .unwrap();
    domain
        .reconcile(pending, PhysicalDecision::rows(prompt.len()))
        .unwrap();

    top10_check(
        &format!("{tag}/short_prefill"),
        &prefill_logits,
        golden_top10,
        0.5,
    );
    (prefill_features, bindings)
}

#[inline(never)]
fn run_head_op(
    domain: &mut ExecutorDomain,
    mut bindings: StateBindings,
    op: Operation,
    accepted: usize,
    label: &str,
) -> (Outcome, StateBindings) {
    let ReservedResources::Head(ws, out, adv) = domain
        .reserve(&mut bindings, std::slice::from_ref(&op))
        .unwrap()
        .into_resources()
    else {
        panic!("expected head reservation for {label}");
    };
    let flight = domain
        .submit_head(bindings, std::slice::from_ref(&op), ws, out, adv)
        .unwrap_or_else(|e| panic!("submit {label}: {:?}", e.error()));
    let (mut done, bindings) = domain.finish_head(flight).unwrap();
    let pending = done.pop().unwrap();
    let outcome = pending.outcome().clone();
    domain
        .reconcile(pending, PhysicalDecision::rows(accepted))
        .unwrap();
    (outcome, bindings)
}

#[inline(never)]
fn run_mtp_depth3(
    domain: &mut ExecutorDomain,
    bindings: StateBindings,
    req: RequestId,
    prompt: &[TokenId],
    prefill_features: &magnitude_executor::FeatureRows,
    golden: &Value,
    tag: &str,
) -> (u32, StateBindings) {
    // 2. MTP depth-3 sequential drafting:
    //    First prime the MTP head on prompt[1..] paired with prefill_features[..n-1],
    //    then run Generation on the 1 anchor token (seed_next) paired with prefill_features[n-1]
    //    to produce 3 sequential chained proposals.
    let seed_next = golden["mtp_depth3"]["seed_next_token"].as_u64().unwrap() as u32;
    let feat_row_bytes = prefill_features.bytes().len() / prefill_features.rows();
    let prime_len = prompt.len() - 1;
    let prime_features = magnitude_executor::FeatureRows::new(
        prefill_features.bytes()[..prime_len * feat_row_bytes]
            .to_vec()
            .into(),
        prime_len,
    )
    .unwrap();
    let anchor_features = magnitude_executor::FeatureRows::new(
        prefill_features.bytes()[prime_len * feat_row_bytes..]
            .to_vec()
            .into(),
        1,
    )
    .unwrap();

    let prime_op = Operation::Head {
        request: req,
        phase: HeadPhase::Priming { draft_from: 0 },
        tokens: prompt[1..].to_vec(),
        conditioning: prime_features.into(),
        position: 0,
        proposals: Vec::new(),
        form: DraftForm::Chained,
    };
    let (_, bindings) = run_head_op(domain, bindings, prime_op, prime_len, "head priming");

    let mtp_op = Operation::Head {
        request: req,
        phase: HeadPhase::Generation,
        tokens: vec![TokenId(seed_next)],
        conditioning: anchor_features.into(),
        position: prime_len,
        proposals: (0..3).map(|d| greedy(prompt.len() + d)).collect(),
        form: DraftForm::Chained,
    };
    let (outcome, bindings) = run_head_op(domain, bindings, mtp_op, 1, "head");
    let Outcome::Head { proposals, .. } = outcome else {
        panic!("expected Head outcome");
    };
    let got_mtp: Vec<u32> = proposals
        .iter()
        .map(|s| match *s {
            Selected::Token(t) => t.0,
            other => panic!("unexpected MTP selection: {other:?}"),
        })
        .collect();
    let mtp_steps = golden["mtp_depth3"]["steps"].as_array().unwrap();
    assert_eq!(
        got_mtp.len(),
        3,
        "{tag}/mtp_depth3: expected 3 drafted proposals, got {}",
        got_mtp.len()
    );
    assert_eq!(
        mtp_steps.len(),
        3,
        "{tag}/mtp_depth3: expected 3 golden steps, got {}",
        mtp_steps.len()
    );
    let ref_mtp: Vec<u32> = mtp_steps
        .iter()
        .map(|s| s["top10"]["token_ids"][0].as_u64().unwrap() as u32)
        .collect();
    eprintln!("[{tag}/mtp_depth3] got={got_mtp:?} ref={ref_mtp:?}");
    for (d, (&got, step)) in got_mtp.iter().zip(mtp_steps).enumerate() {
        let top_ids: Vec<u32> = step["top10"]["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let top_logits: Vec<f32> = step["top10"]["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let margin = top_logits[0] - top_logits[1];
        if margin >= 0.15 {
            assert_eq!(got, top_ids[0], "{tag}/mtp_depth3[{d}] mismatch (margin={margin:.4})");
        } else {
            assert!(
                got == top_ids[0] || got == top_ids[1],
                "{tag}/mtp_depth3[{d}] got={got}, expected top-2 {:?} (margin={margin:.4})",
                &top_ids[..2]
            );
        }
    }
    (seed_next, bindings)
}

#[inline(never)]
fn run_short_decode(
    domain: &mut ExecutorDomain,
    mut bindings: StateBindings,
    req: RequestId,
    prompt_len: usize,
    seed_next: u32,
    decode_steps: &[Value],
    tag: &str,
) -> StateBindings {
    let mut cur = seed_next;
    for (i, step) in decode_steps.iter().enumerate() {
        let (rows, b_back) = run_forward(
            domain,
            bindings,
            req,
            prompt_len + i,
            vec![TokenId(cur)],
            WorkKind::Decode,
            Demand::SELECT | Demand::LOGITS,
            vec![greedy(0)],
            1,
            1,
        );
        bindings = b_back;
        let logits = rows[0].logits.as_ref().unwrap().read_to_host().unwrap();
        top10_check(
            &format!("{tag}/decode_step_{i}"),
            &logits,
            &step["top10"],
            0.5,
        );
        cur = argmax(&logits).0;
    }
    bindings
}

fn check_short_and_mtp(dir: &Path, golden: &Value, separate_mtp: Option<PathBuf>, tag: &str) {
    let is_separate = separate_mtp.is_some();
    let trunk_guard = is_separate.then(|| trunk_only_gguf(dir));
    let target = match &trunk_guard {
        Some(trunk) => trunk.path().to_path_buf(),
        None => target_gguf(dir),
    };
    let resolved = resolve_config(
        target,
        ProjectorSelection::Disabled,
        separate_mtp,
        ModelMethod::Mtp,
        2048,
    );
    let head = resolved
        .manifest
        .definition
        .head
        .as_ref()
        .expect("nemochonk MTP head must be bound");
    let expected_component = if is_separate {
        HeadComponent::Draft
    } else {
        HeadComponent::Target
    };
    assert_eq!(
        head.component, expected_component,
        "{tag}: expected head component {expected_component:?}, got {:?}",
        head.component
    );
    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap(),
    );
    let (mut domain, mut bindings, _) = build_native_domain(&resolved.manifest, package).unwrap();

    let prompt: Vec<TokenId> = golden["short_prompt"]["prompt_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| TokenId(v.as_u64().unwrap() as u32))
        .collect();
    let req = RequestId(1);
    let prepared = PreparedModelInput::from_text_coordinates(
        TokenPlan::new(
            prompt.clone(),
            InputLayout::new(prompt.len(), vec![]).unwrap(),
        )
        .unwrap(),
        (0..prompt.len()).map(|r| [r as i32; 3]).collect(),
    )
    .unwrap();
    domain.install_input(req, prepared).unwrap();
    domain.open_served(&mut bindings, req, None).unwrap();

    // 1. Short prompt prefill (demand logits + features for MTP).
    let (prefill_features, bindings) = run_short_prefill(
        &mut domain,
        bindings,
        req,
        &prompt,
        &golden["short_prompt"]["prefill_top10"],
        tag,
    );

    // 2. MTP depth-3 sequential drafting.
    let (seed_next, bindings) = run_mtp_depth3(
        &mut domain,
        bindings,
        req,
        &prompt,
        &prefill_features,
        golden,
        tag,
    );

    // 3. 4-token greedy decode (only needed on primary embedded pass).
    let _bindings = if tag == "embedded" {
        run_short_decode(
            &mut domain,
            bindings,
            req,
            prompt.len(),
            seed_next,
            golden["short_prompt"]["decode_steps"].as_array().unwrap(),
            tag,
        )
    } else {
        bindings
    };
    domain.close(req).unwrap();
    drop(trunk_guard);
}

fn run_forward(
    domain: &mut ExecutorDomain,
    mut bindings: StateBindings,
    request: RequestId,
    position: usize,
    tokens: Vec<TokenId>,
    kind: WorkKind,
    demand: Demand,
    select: Vec<SelectSpec>,
    committed: usize,
    accepted: usize,
) -> (Vec<RowResult>, StateBindings) {
    let verify_rows = (kind == WorkKind::Verify && tokens.len() > 1)
        .then(|| Rows::verify(tokens[1..].to_vec()));
    let op = Operation::Forward {
        request,
        position,
        tokens,
        kind,
        conditioning: None,
        demand,
        select,
        committed,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let ReservedResources::Target(res) = domain
        .reserve(&mut bindings, std::slice::from_ref(&op))
        .unwrap()
        .into_resources()
    else {
        panic!("expected target reservation");
    };
    let flight = domain
        .submit_target(bindings, std::slice::from_ref(&op), res)
        .unwrap_or_else(|e| panic!("submit forward ({kind:?}, pos={position}): {:?}", e.error()));
    let (mut done, bindings) = domain.finish_target(flight).unwrap();
    let pending = done.pop().unwrap();
    let Outcome::Forward { rows, .. } = pending.outcome().clone() else {
        panic!("expected Forward outcome");
    };
    let decision = if let Some(verify_rows) = verify_rows {
        let samples: Vec<TokenId> = rows
            .iter()
            .map(|r| match r.selected.as_ref().expect("verify row selected") {
                Selected::Token(t) => *t,
                other => panic!("unexpected verify selection: {other:?}"),
            })
            .collect();
        PhysicalDecision {
            accepted_rows: accepted,
            ahead: AheadVerdict::new(&verify_rows, &samples),
        }
    } else {
        PhysicalDecision::rows(accepted)
    };
    domain.reconcile(pending, decision).unwrap();
    (rows, bindings)
}

fn open_and_prefill(
    domain: &mut ExecutorDomain,
    mut bindings: StateBindings,
    req: RequestId,
    prompt: &[TokenId],
) -> StateBindings {
    let prepared = PreparedModelInput::from_text_coordinates(
        TokenPlan::new(
            prompt.to_vec(),
            InputLayout::new(prompt.len(), vec![]).unwrap(),
        )
        .unwrap(),
        (0..prompt.len()).map(|r| [r as i32; 3]).collect(),
    )
    .unwrap();
    domain.install_input(req, prepared).unwrap();
    domain.open_served(&mut bindings, req, None).unwrap();

    let mut pos = 0usize;
    while pos < prompt.len() {
        let len = (prompt.len() - pos).min(512);
        let (_, next) = run_forward(
            domain,
            bindings,
            req,
            pos,
            prompt[pos..pos + len].to_vec(),
            WorkKind::Prefill,
            Demand::NONE,
            Vec::new(),
            len,
            len,
        );
        bindings = next;
        pos += len;
    }
    bindings
}

fn decode_one_logits(
    domain: &mut ExecutorDomain,
    bindings: StateBindings,
    req: RequestId,
    position: usize,
    token: TokenId,
) -> (Vec<f32>, StateBindings) {
    let (rows, bindings) = run_forward(
        domain,
        bindings,
        req,
        position,
        vec![token],
        WorkKind::Decode,
        Demand::SELECT | Demand::LOGITS,
        vec![greedy(position)],
        1,
        1,
    );
    let logits = rows[0].logits.as_ref().unwrap().read_to_host().unwrap();
    (logits, bindings)
}

fn top2_ids_and_margin(logits: &[f32]) -> (u32, u32, f32) {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_i = 0u32;
    let mut second_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        assert!(v.is_finite(), "non-finite logit at {i}: {v}");
        if v > best_v {
            second_i = best_i;
            second_v = best_v;
            best_i = i as u32;
            best_v = v;
        } else if v > second_v {
            second_i = i as u32;
            second_v = v;
        }
    }
    (best_i, second_i, best_v - second_v)
}

fn assert_logits_parity(
    label: &str,
    got: &[f32],
    expected: &[f32],
    max_abs_tol: f32,
    strict_top1: bool,
) {
    assert_eq!(got.len(), expected.len(), "{label}: vocab size mismatch");
    let (got_top1, got_val) = argmax(got);
    let (ref_top1, ref_top2, ref_margin) = top2_ids_and_margin(expected);
    let mut max_diff = 0.0f32;
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite got logit at {i}: {g}");
        assert!(e.is_finite(), "{label}: non-finite expected logit at {i}: {e}");
        let d = (g - e).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    let bit_exact = got
        .iter()
        .zip(expected)
        .all(|(g, e)| g.to_bits() == e.to_bits());
    eprintln!(
        "[{label}] top1: got={got_top1} ({got_val:.4}) ref={ref_top1} ({:.4}) | full_vocab max_abs_diff={max_diff:.6e} bit_exact={bit_exact}",
        expected[ref_top1 as usize]
    );
    if strict_top1 || ref_margin >= 0.15 {
        assert_eq!(
            got_top1, ref_top1,
            "{label}: top-1 mismatch (got={got_top1} val={got_val:.4}, ref={ref_top1} val={:.4}, margin={ref_margin:.4})",
            expected[ref_top1 as usize]
        );
    } else {
        assert!(
            got_top1 == ref_top1 || got_top1 == ref_top2,
            "{label}: top-1 got={got_top1}, expected top-2 [{ref_top1}, {ref_top2}] (margin={ref_margin:.4})"
        );
    }
    assert!(
        max_diff <= max_abs_tol,
        "{label}: full-vocab max_abs_diff {max_diff:.5} > tol {max_abs_tol}"
    );
}

/// Exercise 4-token speculative verification (`WorkKind::Verify`, `committed = 1`)
/// followed by partial acceptance rollback (`PhysicalDecision::rows(acc)`) and
/// continuation decoding, proving next-step logits match both:
/// - a stopped `WorkKind::Verify` (`committed = acc`) within `1e-3` (isolating
///   recurrent tape save + rollback replay), and
/// - a clean serial 1-token-at-a-time decode of the accepted prefix.
/// Runs in short context for EVERY acceptance length `acc in [1, 2, 3, 4]` and
/// across the `L = 2048` sparse DSA boundary (`2047` prefix + 4-token verify ->
/// `2051 > 2048`) for partial rollbacks `acc in [1, 2]`.
fn check_speculative_verify_rollback(dir: &Path, golden: &Value) {
    let tokens_path = dir.join("long_prompt_tokens.json");
    assert!(
        tokens_path.exists(),
        "missing {:?} for L>2048 DSA speculative rollback check",
        tokens_path
    );
    let long_tokens: Vec<TokenId> = read_json(&tokens_path)
        .as_array()
        .unwrap()
        .iter()
        .map(|v| TokenId(v.as_u64().unwrap() as u32))
        .collect();
    assert!(
        long_tokens.len() >= 2055,
        "expected >= 2055 tokens in long_prompt_tokens.json, got {}",
        long_tokens.len()
    );

    let short_prompt: Vec<TokenId> = golden["short_prompt"]["prompt_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| TokenId(v.as_u64().unwrap() as u32))
        .collect();
    let seed_next = golden["mtp_depth3"]["seed_next_token"].as_u64().unwrap() as u32;
    let draft_tokens: Vec<u32> = golden["mtp_depth3"]["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["top10"]["token_ids"][0].as_u64().unwrap() as u32)
        .collect();
    assert_eq!(draft_tokens.len(), 3, "expected 3 golden MTP draft tokens");
    let short_verify = vec![
        TokenId(seed_next),
        TokenId(draft_tokens[0]),
        TokenId(draft_tokens[1]),
        TokenId(draft_tokens[2]),
    ];
    let short_probe = TokenId(
        golden["short_prompt"]["decode_steps"][0]["top10"]["token_ids"][0]
            .as_u64()
            .unwrap() as u32,
    );

    let resolved = resolve_config(
        target_gguf(dir),
        ProjectorSelection::Disabled,
        None,
        ModelMethod::Mtp,
        4096,
    );
    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap(),
    );
    let (mut domain, mut bindings, _) = build_native_domain(&resolved.manifest, package).unwrap();
    let mut next_req_id = 100u64;
    let mut alloc_req = || {
        let id = RequestId(next_req_id);
        next_req_id += 1;
        id
    };

    #[allow(clippy::too_many_arguments)]
    fn run_case(
        domain: &mut ExecutorDomain,
        mut bindings: StateBindings,
        alloc_req: &mut dyn FnMut() -> RequestId,
        label: &str,
        prefix: &[TokenId],
        verify_batch: &[TokenId],
        acc: usize,
        probe: TokenId,
        probe2: TokenId,
    ) -> StateBindings {
        assert_eq!(verify_batch.len(), 4);
        assert!((1..=4).contains(&acc));
        if acc < verify_batch.len() {
            assert_ne!(
                probe, verify_batch[acc],
                "{label}/acc={acc}: replacement probe must differ from first rejected token"
            );
        }
        let base_pos = prefix.len();
        let probe_pos = base_pos + acc;

        // 1. Clean serial reference: prefill -> acc x 1-token decode -> probe -> probe2.
        let req_serial = alloc_req();
        bindings = open_and_prefill(domain, bindings, req_serial, prefix);
        for (i, &tok) in verify_batch[..acc].iter().enumerate() {
            let (_, next) = run_forward(
                domain,
                bindings,
                req_serial,
                base_pos + i,
                vec![tok],
                WorkKind::Decode,
                Demand::NONE,
                Vec::new(),
                1,
                1,
            );
            bindings = next;
        }
        let (serial_logits, next) =
            decode_one_logits(domain, bindings, req_serial, probe_pos, probe);
        let (serial_logits2, next) =
            decode_one_logits(domain, next, req_serial, probe_pos + 1, probe2);
        bindings = next;
        domain.close(req_serial).unwrap();

        // 2. Stopped 4-token verify (`committed = acc`, no tape replay) -> probe -> probe2.
        let req_stopped = alloc_req();
        bindings = open_and_prefill(domain, bindings, req_stopped, prefix);
        let (_, next) = run_forward(
            domain,
            bindings,
            req_stopped,
            base_pos,
            verify_batch.to_vec(),
            WorkKind::Verify,
            Demand::SELECT | Demand::LOGITS,
            (0..verify_batch.len())
                .map(|r| greedy(base_pos + r))
                .collect(),
            acc,
            acc,
        );
        let (stopped_logits, next) =
            decode_one_logits(domain, next, req_stopped, probe_pos, probe);
        let (stopped_logits2, next) =
            decode_one_logits(domain, next, req_stopped, probe_pos + 1, probe2);
        bindings = next;
        domain.close(req_stopped).unwrap();

        // 3. Taped 4-token speculative verify (`committed = 1`, rollback/replay to `acc`) -> probe -> probe2.
        let req_taped = alloc_req();
        bindings = open_and_prefill(domain, bindings, req_taped, prefix);
        let (_, next) = run_forward(
            domain,
            bindings,
            req_taped,
            base_pos,
            verify_batch.to_vec(),
            WorkKind::Verify,
            Demand::SELECT | Demand::LOGITS,
            (0..verify_batch.len())
                .map(|r| greedy(base_pos + r))
                .collect(),
            1,
            acc,
        );
        let (taped_logits, next) =
            decode_one_logits(domain, next, req_taped, probe_pos, probe);
        let (taped_logits2, next) =
            decode_one_logits(domain, next, req_taped, probe_pos + 1, probe2);
        bindings = next;
        domain.close(req_taped).unwrap();

        assert_logits_parity(
            &format!("{label}/acc={acc}/step1/taped_vs_stopped"),
            &taped_logits,
            &stopped_logits,
            1e-3,
            true,
        );
        assert_logits_parity(
            &format!("{label}/acc={acc}/step1/taped_vs_serial"),
            &taped_logits,
            &serial_logits,
            0.5,
            false,
        );
        assert_logits_parity(
            &format!("{label}/acc={acc}/step2_after_overwrite/taped_vs_stopped"),
            &taped_logits2,
            &stopped_logits2,
            1e-3,
            true,
        );
        assert_logits_parity(
            &format!("{label}/acc={acc}/step2_after_overwrite/taped_vs_serial"),
            &taped_logits2,
            &serial_logits2,
            0.5,
            false,
        );
        bindings
    }

    let distinct_token = |avoid: Option<TokenId>, candidate: TokenId| -> TokenId {
        if avoid == Some(candidate) {
            TokenId(if candidate.0 == 1784 { 1785 } else { 1784 })
        } else {
            candidate
        }
    };

    // Short context: every acceptance length 1, 2, 3, 4 (0, 1, 2, 3 drafts accepted).
    for acc in 1..=4 {
        let probe = distinct_token(short_verify.get(acc).copied(), short_probe);
        let probe2 = distinct_token(short_verify.get(acc + 1).copied(), TokenId(1947));
        bindings = run_case(
            &mut domain,
            bindings,
            &mut alloc_req,
            "spec_verify_short",
            &short_prompt,
            &short_verify,
            acc,
            probe,
            probe2,
        );
    }

    // Long context crossing L = 2048 (`2047` prefix + 4-token verify -> `2051 > 2048`):
    // - acc = 1 rolls back from 2051 > 2048 down to 2048, overwrites slot 2048 with a guaranteed
    //   different token, then decodes one more token at 2049 to verify overwritten KV/indexer state.
    // - acc = 2 commits 2049 > 2048, rolls back 2 rejected drafts, overwrites slot 2049 with a
    //   different token, then decodes at 2050.
    let dsa_prefix = &long_tokens[..2047];
    let dsa_verify = &long_tokens[2047..2051];
    for acc in [1usize, 2usize] {
        let rejected = dsa_verify[acc];
        let probe = distinct_token(Some(rejected), TokenId(4242 + acc as u32));
        let probe2 = distinct_token(dsa_verify.get(acc + 1).copied(), TokenId(5353 + acc as u32));
        bindings = run_case(
            &mut domain,
            bindings,
            &mut alloc_req,
            "spec_verify_dsa_2047_to_2051",
            dsa_prefix,
            dsa_verify,
            acc,
            probe,
            probe2,
        );
    }
    let _ = bindings;
}

fn check_long_dsa(dir: &Path, golden: &Value) {
    let tokens_path = dir.join("long_prompt_tokens.json");
    assert!(
        tokens_path.exists(),
        "missing {:?} for L=2100 DSA check",
        tokens_path
    );
    let long_tokens: Vec<TokenId> = read_json(&tokens_path)
        .as_array()
        .unwrap()
        .iter()
        .map(|v| TokenId(v.as_u64().unwrap() as u32))
        .collect();
    assert_eq!(long_tokens.len(), 2100);

    let resolved = resolve_config(
        target_gguf(dir),
        ProjectorSelection::Disabled,
        None,
        ModelMethod::Plain,
        4096,
    );
    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap(),
    );
    let (mut domain, mut bindings, _) = build_native_domain(&resolved.manifest, package).unwrap();

    let req = RequestId(2);
    let prepared = PreparedModelInput::from_text_coordinates(
        TokenPlan::new(
            long_tokens.clone(),
            InputLayout::new(long_tokens.len(), vec![]).unwrap(),
        )
        .unwrap(),
        (0..long_tokens.len()).map(|r| [r as i32; 3]).collect(),
    )
    .unwrap();
    domain.install_input(req, prepared).unwrap();
    domain.open_served(&mut bindings, req, None).unwrap();

    let mut pos = 0usize;
    let mut final_logits = Vec::new();
    while pos < long_tokens.len() {
        let len = (long_tokens.len() - pos).min(512);
        let is_last = pos + len == long_tokens.len();
        let op = Operation::Forward {
            request: req,
            position: pos,
            tokens: long_tokens[pos..pos + len].to_vec(),
            kind: WorkKind::Prefill,
            conditioning: None,
            demand: if is_last {
                Demand::SELECT | Demand::LOGITS
            } else {
                Demand::NONE
            },
            select: if is_last {
                vec![greedy(len - 1)]
            } else {
                Vec::new()
            },
            committed: len,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let ReservedResources::Target(res) = domain
            .reserve(&mut bindings, std::slice::from_ref(&op))
            .unwrap()
            .into_resources()
        else {
            panic!("expected target reservation");
        };
        let flight = domain
            .submit_target(bindings, std::slice::from_ref(&op), res)
            .unwrap_or_else(|e| panic!("submit DSA chunk {pos}: {:?}", e.error()));
        let (mut done, b_back) = domain.finish_target(flight).unwrap();
        bindings = b_back;
        let pending = done.pop().unwrap();
        if is_last {
            let Outcome::Forward { rows, .. } = pending.outcome().clone() else {
                panic!("expected Forward outcome");
            };
            final_logits = rows
                .last()
                .unwrap()
                .logits
                .as_ref()
                .unwrap()
                .read_to_host()
                .unwrap();
        }
        domain.reconcile(pending, PhysicalDecision::rows(len)).unwrap();
        pos += len;
    }

    top10_check(
        "long_prompt_dsa_2100",
        &final_logits,
        &golden["long_prompt_dsa"]["sparse_top10"],
        0.5,
    );
}

fn check_vision(dir: &Path, golden: &Value) {
    let image_path = dir.join("test_image.png");
    assert!(
        image_path.exists(),
        "missing {:?} for Pixtral vision check",
        image_path
    );
    let resolved = resolve_config(
        target_gguf(dir),
        ProjectorSelection::Explicit(dir.join("mmproj.gguf")),
        None,
        ModelMethod::Plain,
        2048,
    );
    let host = &resolved.host;
    let placeholder = host.media_placeholder().expect("vision placeholder");
    let img_tok = host
        .tokenizer()
        .encode(placeholder, magnitude_chat::SpecialTokens::Recognize)
        .unwrap();
    assert_eq!(img_tok.len(), 1);
    let prefix: Vec<TokenId> = golden["vision_prompt"]["prefix_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| TokenId(v.as_u64().unwrap() as u32))
        .collect();
    let suffix: Vec<TokenId> = golden["vision_prompt"]["suffix_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| TokenId(v.as_u64().unwrap() as u32))
        .collect();
    let mut raw_tokens = prefix.clone();
    let slot_start = raw_tokens.len();
    raw_tokens.push(img_tok[0]);
    let slot_end = raw_tokens.len();
    raw_tokens.extend_from_slice(&suffix);

    let image = ImageInput {
        media_type: "image/png".into(),
        bytes: std::fs::read(&image_path).unwrap().into(),
    };
    let prepared = host
        .prepare_input(raw_tokens, vec![slot_start..slot_end], &[image])
        .unwrap();
    let [span] = prepared.layout().spans() else {
        panic!("expected one vision span");
    };
    let expected_vis_tokens = golden["vision_prompt"]["num_vision_tokens"].as_u64().unwrap() as usize;
    let vis_cells = span.end - span.start;
    eprintln!("[vision] expanded span={span:?} ({vis_cells} tokens), expected={expected_vis_tokens}");
    assert_eq!(vis_cells, expected_vis_tokens, "vision token count mismatch");
    let full_tokens = prepared.tokens().to_vec();

    let package = Arc::new(
        magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap(),
    );
    let (mut domain, mut bindings, _) = build_native_domain(&resolved.manifest, package).unwrap();
    let req = RequestId(3);
    domain.install_input(req, prepared).unwrap();
    let encodes = domain.open_served(&mut bindings, req, None).unwrap();
    let [encode_op] = encodes.as_slice() else {
        panic!("expected 1 vision encode op, got {}", encodes.len());
    };
    let ReservedResources::Vision(ws, out) = domain
        .reserve(&mut bindings, std::slice::from_ref(encode_op))
        .unwrap()
        .into_resources()
    else {
        panic!("expected vision reservation");
    };
    let flight = domain
        .submit_vision(bindings, encode_op, ws, out)
        .unwrap_or_else(|e| panic!("submit vision: {:?}", e.error()));
    let (vis_pending, mut bindings) = domain.finish_vision(flight).unwrap();
    let Outcome::Encode { features } = vis_pending.outcome().clone() else {
        panic!("expected Encode outcome");
    };
    let vis_rows = domain
        .read(&FeatureSpan::new(features, 0, vis_cells).unwrap())
        .unwrap();
    let vis_vals: Vec<f32> = vis_rows
        .bytes()
        .chunks_exact(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let our_l2 = vis_vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    let ref_l2 = golden["vision_prompt"]["vision_embeds_summary"]["l2_norm"]
        .as_f64()
        .unwrap();
    let ref_first16: Vec<f32> = golden["vision_prompt"]["vision_first_token"]["first16"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let first_max_diff = vis_vals[..16]
        .iter()
        .zip(&ref_first16)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "[vision] features l2_norm: got={our_l2:.4} ref={ref_l2:.4} | first16 max_abs_diff={first_max_diff:.5}"
    );
    assert!(
        first_max_diff < 0.01,
        "vision first16 max_abs_diff mismatch: {first_max_diff}"
    );
    assert!(
        (our_l2 - ref_l2).abs() / ref_l2 < 0.03,
        "vision feature L2 norm mismatch: got={our_l2} ref={ref_l2}"
    );

    domain
        .reconcile(vis_pending, PhysicalDecision::rows(0))
        .unwrap();

    // Now run trunk prefill with the reconciled vision features.
    let fwd_op = Operation::Forward {
        request: req,
        position: 0,
        tokens: full_tokens.clone(),
        kind: WorkKind::Prefill,
        conditioning: None,
        demand: Demand::SELECT | Demand::LOGITS,
        select: vec![greedy(full_tokens.len() - 1)],
        committed: full_tokens.len(),
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let ReservedResources::Target(res) = domain
        .reserve(&mut bindings, std::slice::from_ref(&fwd_op))
        .unwrap()
        .into_resources()
    else {
        panic!("expected target reservation");
    };
    let flight = domain
        .submit_target(bindings, std::slice::from_ref(&fwd_op), res)
        .unwrap_or_else(|e| panic!("submit vision trunk: {:?}", e.error()));
    let (mut done, _bindings) = domain.finish_target(flight).unwrap();
    let pending = done.pop().unwrap();
    let Outcome::Forward { rows, .. } = pending.outcome().clone() else {
        panic!("expected Forward outcome");
    };
    let vis_logits = rows
        .last()
        .unwrap()
        .logits
        .as_ref()
        .unwrap()
        .read_to_host()
        .unwrap();
    domain
        .reconcile(pending, PhysicalDecision::rows(full_tokens.len()))
        .unwrap();

    top10_check(
        "vision_prompt_trunk",
        &vis_logits,
        &golden["vision_prompt"]["top10"],
        0.5,
    );
}

#[test]
fn nemochonk_nano_4blk_matches_pytorch_golden() {
    let Some(dir) = parity_dir() else {
        eprintln!("NEMOCHONK_PARITY_DIR unset; skipping real-weight NemoChonk parity test.");
        return;
    };
    let golden = read_json(&dir.join("golden.json"));
    check_short_and_mtp(&dir, &golden, None, "embedded");
    check_short_and_mtp(
        &dir,
        &golden,
        Some(mtp_gguf(&dir)),
        "separate_mtp",
    );
    check_speculative_verify_rollback(&dir, &golden);
    check_long_dsa(&dir, &golden);
    check_vision(&dir, &golden);
}

/// Build an uncompressed/zlib-compressed 24-bit RGB PNG with a centered red
/// square on a blue background for real E2E Pixtral vision testing.
fn make_red_on_blue_png(w: u32, h: u32) -> Vec<u8> {
    use flate2::{write::ZlibEncoder, Compression};
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let c = crc32(&out[start..]);
        out.extend_from_slice(&c.to_be_bytes());
    }
    let mut raw = Vec::with_capacity((h as usize) * (1 + (w as usize) * 3));
    for y in 0..h {
        raw.push(0u8);
        for x in 0..w {
            if (48..112).contains(&x) && (48..112).contains(&y) {
                raw.extend_from_slice(&[240, 20, 20]);
            } else {
                raw.extend_from_slice(&[20, 40, 230]);
            }
        }
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw).unwrap();
    let compressed = enc.finish().unwrap();

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &compressed);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

/// Full multi-GPU (`P >= 2`, `DeviceSelection::AutoMesh`) E2E verification and
/// throughput measurement for Mistral 5 (Nano 95B or Flash 422B):
/// - Asserts `active_devices.len() >= 2` (never silently falls back to 1 GPU)
/// - Measures 2K prefill + plain decode on `ShardedMeshExecutor`
/// - Measures embedded MTP depth-3 decode + acceptance on `ShardedMeshExecutor`
/// - Verifies Pixtral 30L vision encoding + broadcast overlay across all ranks
/// - Verifies Tekken v15 tool calling across all ranks
///
/// Run through `mrig script` on a multi-GPU host with `NEMOCHONK_2GPU_GGUF`
/// (and optional `NEMOCHONK_2GPU_MMPROJ`) set. Skips cleanly when unset.
#[test]
fn nemochonk_2gpu_auto_mesh_e2e() {
    let _ = magnitude_engine::telemetry::log_to_stderr();
    let Some(target_path) = std::env::var_os("NEMOCHONK_2GPU_GGUF").map(PathBuf::from) else {
        eprintln!("NEMOCHONK_2GPU_GGUF unset; skipping 2-GPU NemoChonk AutoMesh E2E test.");
        return;
    };
    let mmproj_path = std::env::var_os("NEMOCHONK_2GPU_MMPROJ").map(PathBuf::from);
    let kernel_cache = std::env::var_os("MAGNITUDE_TEST_KERNEL_CACHE").map(PathBuf::from);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let run_chat_once = |engine: &ReadyEngine,
                         input: ChatInput,
                         max_tokens: u32|
     -> (magnitude_chat::output::Output, magnitude_chat::output::Completion) {
        let req = GenerationRequest {
            input,
            controls: GenerationControls {
                max_output_tokens: std::num::NonZeroU32::new(max_tokens),
                sampling: SamplingControls {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    min_p: 0.0,
                    repetition_penalty: 1.0,
                    presence_penalty: 0.0,
                    frequency_penalty: 0.0,
                    seed: 0,
                },
                stops: Vec::new(),
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: None,
                suppressed_tokens: Default::default(),
                prompt_cache: PromptCache::Disabled,
            },
        };
        let inv = Invocation {
            host: Arc::clone(engine.host()),
            engine: engine.client().clone(),
            release: ReleaseGuard::none(),
        };
        let limits = SessionLimits {
            output_capacity: 64,
            max_output_bytes: 1024 * 1024,
        };
        rt.block_on(async {
            let (tx, mut rx) = tokio::sync::mpsc::channel(64);
            let task = tokio::spawn(chat_generate(inv, req, limits, tx));
            let mut journal = OutputJournal::default();
            let mut completion = None;
            while let Some(ev) = rx.recv().await {
                match ev {
                    SessionEvent::Output { event, .. } => {
                        journal.push(&event).expect("journal push");
                    }
                    SessionEvent::Completed(done) => {
                        completion = Some(done);
                        break;
                    }
                    SessionEvent::Failed(err) => panic!("2-GPU chat generation failed: {err}"),
                    SessionEvent::Progress(_) | SessionEvent::Admitted { .. } => {}
                }
            }
            task.await.unwrap();
            let done = completion.expect("expected Completed event");
            let output = journal.finish(&done.termination).expect("journal finish");
            (output, done)
        })
    };

    let start_mesh_engine = |method: ModelMethod,
                             mtp_proposals: Option<u8>,
                             projector: ProjectorSelection,
                             context_tokens: usize|
     -> (ReadyEngine, std::thread::JoinHandle<()>) {
        let mut resolved = EngineConfiguration {
            package: PackageOptions::single(target_path.clone(), projector, None),
            model: ModelPolicy {
                draft_policy: None,
                method,
                mtp_proposals,
                kv_codec: None,
                lookahead: true,
                exported_logits_rows: 0,
                numerical_profile: None,
                weight_bound: None,
                record_routes: false,
            },
            context_tokens: Some(context_tokens),
            image_cells: None,
            service: standard_service_limits(),
            path: ExecutionPath::Native,
            device: DeviceRequest::Backend(BackendName::Cuda),
            kernel_cache: kernel_cache.clone(),
            release: ReleaseRate::of_machine(None),
        }
        .resolve()
        .expect("resolve 2-GPU AutoMesh manifest");
        resolved.manifest = resolved
            .manifest
            .with_device_selection(DeviceSelection::AutoMesh {
                backend: Some(BackendName::Cuda),
            });
        let try_connect = |manifest: &magnitude_engine::options::ExecutionManifest| {
            let (host_tx, worker_tx) = channel_pair();
            let m = manifest.clone();
            let handle = std::thread::spawn(move || {
                run_worker(m, UnpreparedUnits::ServeDefaults, worker_tx);
            });
            match connect_worker(host_tx, None, |_| {}) {
                Ok(LoadAttempt::Loaded(conn)) => {
                    let engine = ReadyEngine::new(Arc::clone(&resolved.host), *conn)
                        .expect("ReadyEngine::new");
                    Ok((engine, handle))
                }
                Ok(LoadAttempt::Unprepared { .. }) => {
                    let _ = handle.join();
                    panic!("connect_worker unexpectedly returned Unprepared with ServeDefaults");
                }
                Err(err) => {
                    let _ = handle.join();
                    Err(err)
                }
            }
        };
        let (engine, handle) = in_process_priced(&resolved.manifest, || try_connect(&resolved.manifest))
            .expect("connect 2-GPU worker via in_process_priced");
        let ready = engine.ready_info();
        eprintln!(
            "[2GPU AutoMesh {:?}] active_devices={:?} split_percents={:?} interconnect={:?} single_gpu_reason={:?} method={:?} vision={}",
            method,
            ready.active_devices,
            ready.split_percents,
            ready.interconnect,
            ready.single_gpu_reason,
            ready.model.method,
            ready.modalities.image,
        );
        assert!(
            ready.active_devices.len() >= 2,
            "expected P >= 2 active GPUs on 2-GPU host, got {:?} (reason: {:?})",
            ready.active_devices,
            ready.single_gpu_reason,
        );
        (engine, handle)
    };

    // --- Pass 1: Plain 2K prefill + plain decode on P >= 2 ---
    {
        let (engine, handle) = start_mesh_engine(ModelMethod::Plain, None, ProjectorSelection::Disabled, 4096);
        let mut entries = Vec::new();
        for i in 0..38 {
            entries.push(Entry::User(vec![UserPart::Text(format!(
                "Turn {i}: Explain why a 4:1 ratio of Gated DeltaProduct linear recurrence to sparse multi-query attention works well for long-context LLMs."
            ))]));
            entries.push(Entry::Assistant(magnitude_chat::request::AssistantTurn {
                reasoning: None,
                text: Some(format!(
                    "Answer {i}: Linear recurrence gives constant-memory O(1) decode across 4/5 of layers while sparse MQA preserves exact retrieval across 1M context."
                )),
                tool_calls: Vec::new(),
            }));
        }
        entries.push(Entry::User(vec![UserPart::Text(
            "Summarize the architectural tradeoff concisely in three bullet points.".into(),
        )]));
        let input_2k = ChatInput {
            conversation: Conversation::new(None, entries).unwrap(),
            tools: Tools::new(Vec::new(), ToolChoice::Auto, true).unwrap(),
            reasoning: ReasoningIntent::ModelDefault,
            output: OutputFormat::Text,
            template_arguments: Default::default(),
        };
        // Warmup short request first so CUDA graphs/allocs settle
        let warm_in = ChatInput {
            conversation: Conversation::new(
                None,
                vec![Entry::User(vec![UserPart::Text("Say hello.".into())])],
            )
            .unwrap(),
            tools: Tools::new(Vec::new(), ToolChoice::Auto, true).unwrap(),
            reasoning: ReasoningIntent::ModelDefault,
            output: OutputFormat::Text,
            template_arguments: Default::default(),
        };
        let _ = run_chat_once(&engine, warm_in, 16);

        let (out, comp) = run_chat_once(&engine, input_2k, 64);
        let pf_tps = (comp.usage.input_tokens as f64) / (comp.timings.prompt_ms / 1000.0).max(1e-6);
        let dec_tps =
            (comp.usage.output_tokens as f64) / (comp.timings.decode_ms / 1000.0).max(1e-6);
        eprintln!(
            "[2GPU PLAIN] prompt={}t in {:.1} ms ({:.1} tok/s) | decode={}t in {:.1} ms ({:.2} tok/s, {:.2} ms/tok) | snippet={:?}",
            comp.usage.input_tokens,
            comp.timings.prompt_ms,
            pf_tps,
            comp.usage.output_tokens,
            comp.timings.decode_ms,
            dec_tps,
            comp.timings.decode_ms / (comp.usage.output_tokens.max(1) as f64),
            out.text
                .as_deref()
                .or(out.reasoning.as_deref())
                .unwrap_or("")
                .chars()
                .take(160)
                .collect::<String>(),
        );
        assert!(comp.usage.input_tokens >= 1800, "expected ~2K prompt, got {}", comp.usage.input_tokens);
        assert!(comp.usage.output_tokens >= 20, "expected >=20 plain output tokens");
        drop(engine);
        handle.join().unwrap();
    }

    // --- Pass 2: Embedded MTP depth-3 + Pixtral Vision + Tool Call on P >= 2 ---
    {
        let proj = match mmproj_path.clone() {
            Some(p) => ProjectorSelection::Explicit(p),
            None => ProjectorSelection::Disabled,
        };
        let (engine, handle) = start_mesh_engine(ModelMethod::Mtp, Some(3), proj, 4096);
        assert!(
            matches!(
                engine.ready_info().model.method,
                magnitude_engine::options::ResolvedMethod::Mtp {
                    greedy_proposals: 3,
                    ..
                }
            ),
            "expected admitted MTP with greedy_proposals=3 on P >= 2, got {:?}",
            engine.ready_info().model.method,
        );
        let plain_tools = Tools::new(Vec::new(), ToolChoice::Auto, true).unwrap();

        // 2a. Warmup + measured MTP depth-3 code generation
        let mtp_req1 = ChatInput {
            conversation: Conversation::new(
                None,
                vec![Entry::User(vec![UserPart::Text(
                    "Write a clean Python implementation of a red-black tree with insert and search methods.".into(),
                )])],
            )
            .unwrap(),
            tools: plain_tools.clone(),
            reasoning: ReasoningIntent::ModelDefault,
            output: OutputFormat::Text,
            template_arguments: Default::default(),
        };
        let (_, c1) = run_chat_once(&engine, mtp_req1, 128);
        eprintln!(
            "[2GPU MTP Req 1] prompt={}t decode={}t in {:.1}ms ({:.2} tok/s) draft={} accepted={} acc_rate={:.2}",
            c1.usage.input_tokens,
            c1.usage.output_tokens,
            c1.timings.decode_ms,
            (c1.usage.output_tokens as f64) / (c1.timings.decode_ms / 1000.0).max(1e-6),
            c1.timings.draft_tokens,
            c1.timings.accepted_draft_tokens,
            (c1.timings.accepted_draft_tokens as f64) / (c1.timings.draft_tokens.max(1) as f64),
        );

        let mtp_req2 = ChatInput {
            conversation: Conversation::new(
                None,
                vec![Entry::User(vec![UserPart::Text(
                    "Write a complete Rust implementation of an LRU cache with O(1) get and put using a Vec arena.".into(),
                )])],
            )
            .unwrap(),
            tools: plain_tools.clone(),
            reasoning: ReasoningIntent::ModelDefault,
            output: OutputFormat::Text,
            template_arguments: Default::default(),
        };
        let (o2, c2) = run_chat_once(&engine, mtp_req2, 200);
        let mtp_tps = (c2.usage.output_tokens as f64) / (c2.timings.decode_ms / 1000.0).max(1e-6);
        eprintln!(
            "[2GPU MTP Req 2] prompt={}t decode={}t in {:.1}ms ({:.2} tok/s) draft={} accepted={} acc_rate={:.2} | snippet={:?}",
            c2.usage.input_tokens,
            c2.usage.output_tokens,
            c2.timings.decode_ms,
            mtp_tps,
            c2.timings.draft_tokens,
            c2.timings.accepted_draft_tokens,
            (c2.timings.accepted_draft_tokens as f64) / (c2.timings.draft_tokens.max(1) as f64),
            o2.text
                .as_deref()
                .or(o2.reasoning.as_deref())
                .unwrap_or("")
                .chars()
                .take(180)
                .collect::<String>(),
        );
        assert!(
            c2.timings.draft_tokens > 0,
            "expected active MTP drafting on P >= 2, got draft_tokens=0"
        );
        assert!(
            c2.timings.accepted_draft_tokens > 0,
            "expected positive MTP acceptance on P >= 2"
        );

        // 2b. Pixtral 30L Vision across P >= 2
        if mmproj_path.is_some() {
            assert!(
                engine.ready_info().modalities.image,
                "expected vision modality enabled on P >= 2"
            );
            let png = make_red_on_blue_png(160, 160);
            let vis_in = ChatInput {
                conversation: Conversation::new(
                    None,
                    vec![Entry::User(vec![
                        UserPart::Image(ImageInput {
                            media_type: "image/png".into(),
                            bytes: Arc::from(png),
                        }),
                        UserPart::Text(
                            "What shapes and colors are in this image? Answer in one short sentence.".into(),
                        ),
                    ])],
                )
                .unwrap(),
                tools: plain_tools.clone(),
                reasoning: ReasoningIntent::ModelDefault,
                output: OutputFormat::Text,
                template_arguments: Default::default(),
            };
            let (ov, cv) = run_chat_once(&engine, vis_in, 384);
            let answer = ov.text.as_deref().unwrap_or("");
            eprintln!(
                "[2GPU VISION] prompt={}t ttft={:.1}ms | text={:?} | reasoning={:?}",
                cv.usage.input_tokens,
                cv.timings.time_to_first_token_ms,
                answer,
                ov.reasoning.as_deref().unwrap_or("").chars().take(160).collect::<String>(),
            );
            let lower = format!("{answer} {}", ov.reasoning.as_deref().unwrap_or("")).to_lowercase();
            assert!(
                lower.contains("red") && lower.contains("blue"),
                "expected 2-GPU Pixtral vision response to identify red and blue, got text={answer:?}"
            );
        }

        // 2c. Tekken v15 Tool Call across P >= 2
        let schema_obj: serde_json::Map<String, Value> = serde_json::from_value(serde_json::json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" }
            },
            "required": ["city"]
        }))
        .unwrap();
        let tools = Tools::new(
            vec![ToolDefinition {
                name: "get_weather".into(),
                description: Some("Get current weather for a city".into()),
                parameters: JsonSchema::new(schema_obj).unwrap(),
            }],
            ToolChoice::Auto,
            true,
        )
        .unwrap();
        let tc_in = ChatInput {
            conversation: Conversation::new(
                None,
                vec![Entry::User(vec![UserPart::Text(
                    "What is the weather in Tokyo right now?".into(),
                )])],
            )
            .unwrap(),
            tools,
            reasoning: ReasoningIntent::ModelDefault,
            output: OutputFormat::Text,
            template_arguments: Default::default(),
        };
        let (ot, ct) = run_chat_once(&engine, tc_in, 256);
        eprintln!(
            "[2GPU TOOLCALL] prompt={}t calls={:?} text={:?}",
            ct.usage.input_tokens,
            ot.tool_calls,
            ot.text,
        );
        assert!(
            ot.tool_calls.iter().any(|tc| {
                tc.name == "get_weather"
                    && Value::Object(tc.arguments.clone())
                        .to_string()
                        .to_lowercase()
                        .contains("tokyo")
            }),
            "expected get_weather(Tokyo) tool call on P >= 2, got {:?}",
            ot.tool_calls,
        );

        drop(engine);
        handle.join().unwrap();
    }
}
