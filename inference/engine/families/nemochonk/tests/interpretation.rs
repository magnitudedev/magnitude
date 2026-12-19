use magnitude_artifacts::{
    gguf::{Array, ByteOrder, Directory, Encoding, Metadata, Scalar, TensorDescriptor, Value},
    media::{DType, PreparedMedia, PreparedTensor},
    ArtifactIdentity, ImageProcessor, InputLayout, PackageIdentity, TokenId,
};
use magnitude_family_contracts::{
    ActivationFunction, Block, CellReduction, CenteredNorm, ExitNorm, ExitSite, ExpertSelection,
    FeedForwardUp, GateFunction, GateNormOrder, GateProjection, GluCap, HeadChain, HeadComponent,
    HeadHistory, HeadInput, HeadNorm, HeadWeights, HistoryReads, HyperConnectionExit,
    HyperConnectionMixing, HyperConnectionWeights, ImportTransform, IndexerInput, IndexerKeys,
    InputNorm, MarkerTokens, ModelFamily, Operator, OutputForm, Pool, PoolNorm, RecurrentDecay,
    ResidualForm, Rotary, RouteNormalization, RouterBiasSpace, ScaleCodes, ScaledActivations,
    ScoreFunction, Selection, TokenPlan, VisionActivation, VisionOperator, VisionResampling,
    VisionResize,
};
use magnitude_family_nemochonk::{
    inspect_components, inspect_head, NemochonkFamily, FAMILY_ID, IMAGE_END_TOKEN,
    IMAGE_PLACEHOLDER, IMAGE_WITH_END_PLACEHOLDER,
};

fn meta_str(k: &str, v: &str) -> Metadata {
    Metadata {
        name: k.into(),
        value: Value::Scalar(Scalar::String(v.into())),
    }
}

fn meta_u32(k: &str, v: u64) -> Metadata {
    Metadata {
        name: k.into(),
        value: Value::Scalar(Scalar::Unsigned(v)),
    }
}

fn meta_f32(k: &str, v: f64) -> Metadata {
    Metadata {
        name: k.into(),
        value: Value::Scalar(Scalar::Float(v)),
    }
}

fn meta_bool(k: &str, v: bool) -> Metadata {
    Metadata {
        name: k.into(),
        value: Value::Scalar(Scalar::Bool(v)),
    }
}

fn test_identity(seed: u8, with_projector: bool) -> PackageIdentity {
    PackageIdentity {
        target: ArtifactIdentity([seed; 32]),
        projector: with_projector.then_some(ArtifactIdentity([seed.wrapping_add(1); 32])),
    }
}

fn meta_u32_arr(k: &str, values: &[u64]) -> Metadata {
    Metadata {
        name: k.into(),
        value: Value::Array(
            Array::of(values.iter().map(|&v| Scalar::Unsigned(v))).unwrap(),
        ),
    }
}

fn meta_f32_arr(k: &str, values: &[f64]) -> Metadata {
    Metadata {
        name: k.into(),
        value: Value::Array(
            Array::of(values.iter().map(|&v| Scalar::Float(v))).unwrap(),
        ),
    }
}

fn meta_str_arr(k: &str, values: &[&str]) -> Metadata {
    Metadata {
        name: k.into(),
        value: Value::Array(
            Array::of(values.iter().map(|&v| Scalar::String(v.into()))).unwrap(),
        ),
    }
}

fn tensor(name: impl Into<String>, shape: &[u64], encoding: Encoding) -> TensorDescriptor {
    TensorDescriptor {
        name: name.into(),
        shape: shape.to_vec(),
        encoding,
        offset: 0,
        nbytes: 0,
    }
}

#[derive(Clone, Copy)]
struct ModelSpec {
    dim: u64,
    heads: u64,
    head_dim: u64,
    dense_ff: u64,
    experts: u64,
    selected: u64,
    exp_ff: u64,
    latent: u64,
    gdp_heads: u64,
    gdp_dk: u64,
    gdp_dv: u64,
    idx_heads: u64,
    idx_dim: u64,
    bias_space: &'static str,
    decay_min: Option<f64>,
    fp8_trunk_attn_and_ffn: bool,
    mtp_shortcut: bool,
}

const NANO: ModelSpec = ModelSpec {
    dim: 3072,
    heads: 16,
    head_dim: 256,
    dense_ff: 12288,
    experts: 512,
    selected: 10,
    exp_ff: 4096,
    latent: 768,
    gdp_heads: 24,
    gdp_dk: 128,
    gdp_dv: 64,
    idx_heads: 4,
    idx_dim: 128,
    bias_space: "score",
    decay_min: None,
    fp8_trunk_attn_and_ffn: true,
    mtp_shortcut: true,
};

const FLASH: ModelSpec = ModelSpec {
    dim: 5632,
    heads: 32,
    head_dim: 256,
    dense_ff: 22528,
    experts: 512,
    selected: 10,
    exp_ff: 7168,
    latent: 1536,
    gdp_heads: 40,
    gdp_dk: 128,
    gdp_dv: 64,
    idx_heads: 8,
    idx_dim: 128,
    bias_space: "logit",
    decay_min: Some(-20.0),
    fp8_trunk_attn_and_ffn: false,
    mtp_shortcut: false,
};

fn push_weight(
    tensors: &mut Vec<TensorDescriptor>,
    mxfp8_tensors: &mut Vec<String>,
    name: String,
    shape: &[u64],
    fp8: bool,
) {
    if fp8 {
        assert_eq!(shape.len(), 2);
        assert_eq!(shape[1] % 32, 0);
        let scale_name = format!("{}.scale", name.strip_suffix(".weight").unwrap());
        mxfp8_tensors.push(name.clone());
        tensors.push(tensor(name, shape, Encoding::F8E4M3));
        tensors.push(tensor(scale_name, &[shape[0], shape[1] / 32], Encoding::I8));
    } else {
        tensors.push(tensor(name, shape, Encoding::BF16));
    }
}

fn push_block_tensors(
    spec: &ModelSpec,
    tensors: &mut Vec<TensorDescriptor>,
    mxfp8_tensors: &mut Vec<String>,
    bid: usize,
    kv_heads: u64,
    dense_ff: u64,
    exp_ff: u64,
    is_mtp: bool,
) {
    let p = format!("blk.{bid}.");
    tensors.push(tensor(format!("{p}attn_norm.weight"), &[spec.dim], Encoding::F32));
    if is_mtp {
        tensors.push(tensor(format!("{p}nextn.enorm.weight"), &[spec.dim], Encoding::F32));
        tensors.push(tensor(format!("{p}nextn.hnorm.weight"), &[spec.dim], Encoding::F32));
        tensors.push(tensor(
            format!("{p}nextn.eh_proj.weight"),
            &[spec.dim, 2 * spec.dim],
            Encoding::BF16,
        ));
        tensors.push(tensor(
            format!("{p}nextn.shared_head_norm.weight"),
            &[spec.dim],
            Encoding::F32,
        ));
    } else {
        tensors.push(tensor(format!("{p}hc_attn_read.weight"), &[3], Encoding::F32));
        tensors.push(tensor(format!("{p}hc_attn_write.weight"), &[3], Encoding::F32));
        tensors.push(tensor(format!("{p}hc_attn_mix.weight"), &[3, 3], Encoding::F32));
    }

    if kv_heads == 0 {
        let q = spec.gdp_heads * spec.gdp_dk;
        let k = 3 * q;
        let inner = spec.gdp_heads * spec.gdp_dv;
        let v = 3 * inner;
        let channels = q + k + v;
        tensors.push(tensor(format!("{p}attn_q.weight"), &[q, spec.dim], Encoding::BF16));
        tensors.push(tensor(format!("{p}attn_k.weight"), &[k, spec.dim], Encoding::BF16));
        tensors.push(tensor(format!("{p}attn_v.weight"), &[v, spec.dim], Encoding::BF16));
        tensors.push(tensor(format!("{p}attn_output.weight"), &[spec.dim, inner], Encoding::BF16));
        tensors.push(tensor(format!("{p}attn_gate.weight"), &[inner, spec.dim], Encoding::BF16));
        tensors.push(tensor(format!("{p}ssm_conv1d.weight"), &[channels, 4], Encoding::F32));
        tensors.push(tensor(format!("{p}ssm_alpha.weight"), &[spec.gdp_heads, spec.dim], Encoding::BF16));
        tensors.push(tensor(format!("{p}ssm_beta.weight"), &[3 * spec.gdp_heads, spec.dim], Encoding::BF16));
        tensors.push(tensor(format!("{p}ssm_a.weight"), &[spec.gdp_heads], Encoding::F32));
        tensors.push(tensor(format!("{p}ssm_dt.bias"), &[spec.gdp_heads], Encoding::F32));
        tensors.push(tensor(format!("{p}ssm_norm.weight"), &[inner], Encoding::F32));
    } else {
        let fp8 = spec.fp8_trunk_attn_and_ffn;
        let q_rows = spec.heads * spec.head_dim;
        push_weight(tensors, mxfp8_tensors, format!("{p}attn_q.weight"), &[q_rows, spec.dim], fp8);
        push_weight(tensors, mxfp8_tensors, format!("{p}attn_k.weight"), &[spec.head_dim, spec.dim], fp8);
        push_weight(tensors, mxfp8_tensors, format!("{p}attn_v.weight"), &[spec.head_dim, spec.dim], fp8);
        push_weight(tensors, mxfp8_tensors, format!("{p}attn_output.weight"), &[spec.dim, q_rows], fp8);

        tensors.push(tensor(format!("{p}indexer.q_norm.weight"), &[spec.dim], Encoding::F32));
        tensors.push(tensor(format!("{p}indexer.q_norm.bias"), &[spec.dim], Encoding::F32));
        tensors.push(tensor(format!("{p}indexer.k_norm.weight"), &[spec.idx_dim], Encoding::F32));
        tensors.push(tensor(format!("{p}indexer.k_norm.bias"), &[spec.idx_dim], Encoding::F32));
        push_weight(
            tensors,
            mxfp8_tensors,
            format!("{p}indexer.attn_q_b.weight"),
            &[spec.idx_heads * spec.idx_dim, spec.dim],
            fp8,
        );
        tensors.push(tensor(
            format!("{p}indexer.attn_k.weight"),
            &[spec.idx_dim, spec.dim],
            Encoding::BF16,
        ));
        tensors.push(tensor(
            format!("{p}indexer.proj.weight"),
            &[spec.idx_heads, spec.dim],
            Encoding::BF16,
        ));
    }

    if dense_ff == 0 && exp_ff == 0 {
        return;
    }

    tensors.push(tensor(format!("{p}ffn_norm.weight"), &[spec.dim], Encoding::F32));
    if !is_mtp {
        tensors.push(tensor(format!("{p}hc_ffn_read.weight"), &[3], Encoding::F32));
        tensors.push(tensor(format!("{p}hc_ffn_write.weight"), &[3], Encoding::F32));
        tensors.push(tensor(format!("{p}hc_ffn_mix.weight"), &[3, 3], Encoding::F32));
    }

    if dense_ff > 0 {
        let fp8 = spec.fp8_trunk_attn_and_ffn;
        push_weight(tensors, mxfp8_tensors, format!("{p}ffn_up.weight"), &[dense_ff, spec.dim], fp8);
        push_weight(tensors, mxfp8_tensors, format!("{p}ffn_down.weight"), &[spec.dim, dense_ff], fp8);
    } else {
        if !is_mtp {
            tensors.push(tensor(format!("{p}hc_moe_read.weight"), &[3], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_pre_exp_norm.weight"), &[spec.dim], Encoding::F32));
        } else if spec.mtp_shortcut {
            tensors.push(tensor(format!("{p}ffn_pre_exp_norm.weight"), &[spec.dim], Encoding::F32));
        }
        tensors.push(tensor(
            format!("{p}ffn_gate_inp.weight"),
            &[spec.experts, spec.dim],
            Encoding::F32,
        ));
        tensors.push(tensor(format!("{p}exp_probs_b.bias"), &[spec.experts], Encoding::F32));
        tensors.push(tensor(
            format!("{p}ffn_latent_down.weight"),
            &[spec.latent, spec.dim],
            Encoding::BF16,
        ));
        tensors.push(tensor(
            format!("{p}ffn_latent_up.weight"),
            &[spec.dim, spec.latent],
            Encoding::BF16,
        ));
        tensors.push(tensor(
            format!("{p}ffn_routed_norm.weight"),
            &[spec.latent],
            Encoding::F32,
        ));
        tensors.push(tensor(
            format!("{p}ffn_up_exps.weight"),
            &[spec.experts, exp_ff, spec.latent],
            Encoding::Mxfp4,
        ));
        tensors.push(tensor(
            format!("{p}ffn_down_exps.weight"),
            &[spec.experts, spec.latent, exp_ff],
            Encoding::Mxfp4,
        ));
        let fp8 = spec.fp8_trunk_attn_and_ffn;
        push_weight(tensors, mxfp8_tensors, format!("{p}ffn_up_shexp.weight"), &[exp_ff, spec.dim], fp8);
        push_weight(tensors, mxfp8_tensors, format!("{p}ffn_down_shexp.weight"), &[spec.dim, exp_ff], fp8);
    }
}

fn build_target(spec: &ModelSpec, pattern: &[(u64, u64, u64)], include_mtp: bool) -> Directory {
    let vocab = 262144u64;
    let mut kv_arr: Vec<u64> = pattern.iter().map(|&(kv, _, _)| kv).collect();
    let mut ff_arr: Vec<u64> = pattern.iter().map(|&(_, ff, _)| ff).collect();
    let mut exp_arr: Vec<u64> = pattern.iter().map(|&(_, _, exp)| exp).collect();
    if include_mtp {
        kv_arr.push(1);
        ff_arr.push(0);
        exp_arr.push(spec.exp_ff);
    }
    let total_blocks = kv_arr.len() as u64;

    let mut metadata = vec![
        meta_str("general.architecture", FAMILY_ID),
        meta_u32("nemochonk.context_length", 1_048_576),
        meta_u32("nemochonk.embedding_length", spec.dim),
        meta_u32("nemochonk.block_count", total_blocks),
        meta_u32("nemochonk.vocab_size", vocab),
        meta_u32("nemochonk.attention.head_count", spec.heads),
        meta_u32_arr("nemochonk.attention.head_count_kv", &kv_arr),
        meta_u32("nemochonk.attention.key_length", spec.head_dim),
        meta_u32("nemochonk.attention.value_length", spec.head_dim),
        meta_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5),
        meta_f32("nemochonk.attention.layer_norm_epsilon", 1e-6),
        meta_u32("nemochonk.attention.indexer.head_count", spec.idx_heads),
        meta_u32("nemochonk.attention.indexer.key_length", spec.idx_dim),
        meta_u32("nemochonk.attention.indexer.top_k", 2048),
        meta_f32("nemochonk.rope.freq_base", 10000.0),
        meta_u32("nemochonk.ssm.conv_kernel", 4),
        meta_u32("nemochonk.ssm.group_count", spec.gdp_heads),
        meta_u32("nemochonk.ssm.state_size", spec.gdp_dk),
        meta_u32("nemochonk.ssm.time_step_rank", spec.gdp_heads),
        meta_u32("nemochonk.ssm.inner_size", spec.gdp_heads * spec.gdp_dv),
        meta_u32("nemochonk.hyper_connection.count", 3),
        meta_u32_arr("nemochonk.feed_forward_length", &ff_arr),
        meta_u32_arr("nemochonk.expert_feed_forward_length", &exp_arr),
        meta_u32("nemochonk.expert_count", spec.experts),
        meta_u32("nemochonk.expert_used_count", spec.selected),
        meta_u32("nemochonk.expert_shared_count", 1),
        meta_u32("nemochonk.moe_latent_size", spec.latent),
        meta_f32("nemochonk.expert_weights_scale", 3.16),
        meta_bool("nemochonk.expert_weights_norm", true),
        meta_u32("nemochonk.expert_gating_func", 2),
        meta_str("nemochonk.router_bias_space", spec.bias_space),
    ];
    if let Some(decay_min) = spec.decay_min {
        metadata.push(meta_f32("nemochonk.ssm.decay_min", decay_min));
    }
    if include_mtp {
        metadata.push(meta_u32("nemochonk.nextn_predict_layers", 1));
    }

    let mut tensors = vec![
        tensor("token_embd.weight", &[vocab, spec.dim], Encoding::BF16),
        tensor("output.weight", &[vocab, spec.dim], Encoding::BF16),
        tensor("output_norm.weight", &[spec.dim], Encoding::F32),
        tensor("hc_head_read.weight", &[3], Encoding::F32),
    ];
    let mut mxfp8_tensors = Vec::new();
    for (bid, &(kv, ff, exp)) in pattern.iter().enumerate() {
        push_block_tensors(spec, &mut tensors, &mut mxfp8_tensors, bid, kv, ff, exp, false);
    }
    if include_mtp {
        push_block_tensors(
            spec,
            &mut tensors,
            &mut mxfp8_tensors,
            pattern.len(),
            1,
            0,
            spec.exp_ff,
            true,
        );
    }
    if !mxfp8_tensors.is_empty() {
        let names: Vec<&str> = mxfp8_tensors.iter().map(String::as_str).collect();
        let recipes: Vec<&str> = vec![ScaledActivations::V1_MXFP8_UE8M0; names.len()];
        metadata.push(meta_u32("nemochonk.operand_recipe.version", 1));
        metadata.push(meta_str_arr("nemochonk.operand_recipe.tensors", &names));
        metadata.push(meta_str_arr("nemochonk.operand_recipe.recipes", &recipes));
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

fn build_separate_mtp(
    spec: &ModelSpec,
    trunk_blocks: Option<usize>,
    include_token_tables: bool,
) -> Directory {
    let vocab = 262144u64;
    let total_blocks = trunk_blocks.map_or(1, |t| t + 1);
    let mtp_bid = total_blocks - 1;
    let mut kv_arr = vec![0u64; total_blocks];
    let ff_arr = vec![0u64; total_blocks];
    let mut exp_arr = vec![0u64; total_blocks];
    kv_arr[mtp_bid] = 1;
    exp_arr[mtp_bid] = spec.exp_ff;

    let mut metadata = vec![
        meta_str("general.architecture", FAMILY_ID),
        meta_u32("nemochonk.context_length", 1_048_576),
        meta_u32("nemochonk.embedding_length", spec.dim),
        meta_u32("nemochonk.block_count", total_blocks as u64),
        meta_u32("nemochonk.nextn_predict_layers", 1),
        meta_u32("nemochonk.vocab_size", vocab),
        meta_u32("nemochonk.attention.head_count", spec.heads),
        meta_u32_arr("nemochonk.attention.head_count_kv", &kv_arr),
        meta_u32("nemochonk.attention.key_length", spec.head_dim),
        meta_u32("nemochonk.attention.value_length", spec.head_dim),
        meta_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5),
        meta_f32("nemochonk.attention.layer_norm_epsilon", 1e-6),
        meta_u32("nemochonk.attention.indexer.head_count", spec.idx_heads),
        meta_u32("nemochonk.attention.indexer.key_length", spec.idx_dim),
        meta_u32("nemochonk.attention.indexer.top_k", 2048),
        meta_f32("nemochonk.rope.freq_base", 10000.0),
        meta_u32("nemochonk.ssm.conv_kernel", 4),
        meta_u32("nemochonk.ssm.group_count", spec.gdp_heads),
        meta_u32("nemochonk.ssm.state_size", spec.gdp_dk),
        meta_u32("nemochonk.ssm.time_step_rank", spec.gdp_heads),
        meta_u32("nemochonk.ssm.inner_size", spec.gdp_heads * spec.gdp_dv),
        meta_u32("nemochonk.hyper_connection.count", 3),
        meta_u32_arr("nemochonk.feed_forward_length", &ff_arr),
        meta_u32_arr("nemochonk.expert_feed_forward_length", &exp_arr),
        meta_u32("nemochonk.expert_count", spec.experts),
        meta_u32("nemochonk.expert_used_count", spec.selected),
        meta_u32("nemochonk.expert_shared_count", 1),
        meta_u32("nemochonk.moe_latent_size", spec.latent),
        meta_f32("nemochonk.expert_weights_scale", 3.16),
        meta_bool("nemochonk.expert_weights_norm", true),
        meta_u32("nemochonk.expert_gating_func", 2),
        meta_str("nemochonk.router_bias_space", spec.bias_space),
    ];
    if let Some(decay_min) = spec.decay_min {
        metadata.push(meta_f32("nemochonk.ssm.decay_min", decay_min));
    }

    let mut tensors = Vec::new();
    if include_token_tables {
        tensors.push(tensor("token_embd.weight", &[vocab, spec.dim], Encoding::BF16));
        tensors.push(tensor("output.weight", &[vocab, spec.dim], Encoding::BF16));
    }
    let mut mxfp8_tensors = Vec::new();
    push_block_tensors(spec, &mut tensors, &mut mxfp8_tensors, mtp_bid, 1, 0, spec.exp_ff, true);
    if !mxfp8_tensors.is_empty() {
        let names: Vec<&str> = mxfp8_tensors.iter().map(String::as_str).collect();
        let recipes: Vec<&str> = vec![ScaledActivations::V1_MXFP8_UE8M0; names.len()];
        metadata.push(meta_u32("nemochonk.operand_recipe.version", 1));
        metadata.push(meta_str_arr("nemochonk.operand_recipe.tensors", &names));
        metadata.push(meta_str_arr("nemochonk.operand_recipe.recipes", &recipes));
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

fn build_pixtral_projector(target_dim: u64, depth: u64, with_img_end: bool) -> Directory {
    let hidden = 2048u64;
    let intermediate = 6144u64;
    let heads = 16u64;
    let patch = 14u64;
    let merge = 2u64;

    let metadata = vec![
        meta_str("general.architecture", "clip"),
        meta_str("general.type", "mmproj"),
        meta_bool("clip.has_vision_encoder", true),
        meta_str("clip.projector_type", "pixtral"),
        meta_bool("clip.use_silu", true),
        meta_u32("clip.vision.block_count", depth),
        meta_u32("clip.vision.embedding_length", hidden),
        meta_u32("clip.vision.feed_forward_length", intermediate),
        meta_u32("clip.vision.attention.head_count", heads),
        meta_u32("clip.vision.patch_size", patch),
        meta_u32("clip.vision.spatial_merge_size", merge),
        meta_u32("clip.vision.projection_dim", target_dim),
        meta_u32("clip.vision.image_size", 1540),
        meta_u32("clip.vision.preproc_image_size", 1540),
        meta_str("clip.vision.image_resize_algo", "bicubic_f32"),
        meta_f32("clip.rope.freq_base", 10000.0),
        meta_f32("clip.vision.attention.layer_norm_epsilon", 1e-5),
        meta_f32_arr("clip.vision.image_mean", &[0.48145466, 0.4578275, 0.40821073]),
        meta_f32_arr("clip.vision.image_std", &[0.26862954, 0.26130258, 0.27577711]),
    ];

    let mut tensors = vec![
        tensor("v.patch_embd.weight", &[hidden, 3, patch, patch], Encoding::F32),
        tensor("v.pre_ln.weight", &[hidden], Encoding::F32),
    ];
    for i in 0..depth {
        let p = format!("v.blk.{i}.");
        tensors.push(tensor(format!("{p}ln1.weight"), &[hidden], Encoding::F32));
        tensors.push(tensor(format!("{p}attn_q.weight"), &[hidden, hidden], Encoding::BF16));
        tensors.push(tensor(format!("{p}attn_k.weight"), &[hidden, hidden], Encoding::BF16));
        tensors.push(tensor(format!("{p}attn_v.weight"), &[hidden, hidden], Encoding::BF16));
        tensors.push(tensor(format!("{p}attn_out.weight"), &[hidden, hidden], Encoding::BF16));
        tensors.push(tensor(format!("{p}ln2.weight"), &[hidden], Encoding::F32));
        tensors.push(tensor(format!("{p}ffn_gate.weight"), &[intermediate, hidden], Encoding::BF16));
        tensors.push(tensor(format!("{p}ffn_up.weight"), &[intermediate, hidden], Encoding::BF16));
        tensors.push(tensor(format!("{p}ffn_down.weight"), &[hidden, intermediate], Encoding::BF16));
    }
    tensors.push(tensor("mm.input_norm.weight", &[hidden], Encoding::F32));
    tensors.push(tensor("mm.patch_merger.weight", &[hidden, hidden * merge * merge], Encoding::F32));
    tensors.push(tensor("mm.1.weight", &[target_dim, hidden], Encoding::BF16));
    tensors.push(tensor("mm.2.weight", &[target_dim, target_dim], Encoding::BF16));
    tensors.push(tensor("v.token_embd.img_break", &[target_dim], Encoding::F32));
    if with_img_end {
        tensors.push(tensor("v.token_embd.img_end", &[target_dim], Encoding::F32));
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

fn nano_golden_pattern() -> [(u64, u64, u64); 4] {
    [
        (0, NANO.dense_ff, 0), // M- (GDP + dense)
        (0, 0, 0),             // M  (mixer-only!)
        (1, 0, NANO.exp_ff),   // *E (Sparse MQA + Latent Shortcut MoE)
        (0, 0, NANO.exp_ff),   // ME (GDP + Latent Shortcut MoE)
    ]
}

#[test]
fn nano_golden_slice_with_embedded_mtp_and_fp8_mxfp8_scales() {
    let dir = build_target(&NANO, &nano_golden_pattern(), true);
    let def = inspect_components(&dir, None, test_identity(1, false)).unwrap();
    assert_eq!(def.family.0, FAMILY_ID);
    assert_eq!(def.decoder.hidden, 3072);
    assert_eq!(def.decoder.blocks.len(), 4);
    assert_eq!(
        def.decoder.residual,
        ResidualForm::HyperConnections(magnitude_family_contracts::HyperConnections {
            streams: 3,
            mixing: HyperConnectionMixing::Static,
        })
    );
    assert!(matches!(
        &def.decoder.exit.norm,
        ExitNorm::HyperConnectionHead(HyperConnectionExit {
            site: ExitSite::Static { read },
            norm: Some(norm),
        }) if read.name == "hc_head_read.weight" && norm.weight.name == "output_norm.weight"
    ));

    // Block 0: M- (GDP + DenseFfn with clamped ReLU^2 cap 16).
    let Block { sublayers: s0, .. } = &def.decoder.blocks[0];
    assert_eq!(s0.len(), 2);
    assert!(matches!(
        &s0[0].input,
        InputNorm::HyperConnectionMix(hc)
            if matches!(hc.site, HyperConnectionWeights::Static(_)) && hc.norm.is_some()
    ));
    assert_eq!(s0[0].output, OutputForm::Scatter);
    let Operator::GatedDelta(gdp) = &s0[0].op else {
        panic!("expected GatedDelta on block 0");
    };
    assert_eq!(gdp.key_heads, 24);
    assert_eq!(gdp.value_heads, 24);
    assert_eq!(gdp.width, 128);
    assert_eq!(gdp.value_width, Some(64));
    assert_eq!(gdp.householder_steps, 3);
    assert_eq!(gdp.gate_norm_order, GateNormOrder::GateBeforeNorm);
    assert_eq!(gdp.key_norm_epsilon, 1e-6);
    assert!(matches!(
        &gdp.decay,
        RecurrentDecay::PerHead { decay_min: None, .. }
    ));
    assert!(matches!(
        &gdp.output_gate.projection,
        GateProjection::Full(w) if w.name == "blk.0.attn_gate.weight"
    ));
    assert_eq!(gdp.output_gate.function, GateFunction::Silu);
    assert_eq!(gdp.channels().unwrap(), 24 * (128 + 3 * (128 + 64)));

    let Operator::DenseFfn(dense) = &s0[1].op else {
        panic!("expected DenseFfn on block 0");
    };
    assert_eq!(dense.intermediate, 12288);
    let FeedForwardUp::Plain {
        activation,
        limit,
        up,
    } = &dense.up
    else {
        panic!("expected Plain up");
    };
    assert_eq!(*activation, ActivationFunction::ReluSquared);
    assert_eq!(*limit, Some(GluCap::new(16.0).unwrap()));
    assert!(matches!(
        up.transforms.as_slice(),
        [ImportTransform::ScaleBlocks {
            tensor,
            tile: [1, 32],
            codes: ScaleCodes::Ue8m0,
            activations: ScaledActivations::Mxfp8,
        }] if tensor == "blk.0.ffn_up.scale"
    ));

    // Block 1: M (mixer-only: 1 sublayer!).
    assert_eq!(def.decoder.blocks[1].sublayers.len(), 1);
    assert!(matches!(def.decoder.blocks[1].sublayers[0].op, Operator::GatedDelta(_)));

    // Block 2: *E (Sparse MQA + Indexer + Latent Shortcut MoE).
    let s2 = &def.decoder.blocks[2].sublayers;
    assert_eq!(s2.len(), 2);
    let Operator::Attention(attn) = &s2[0].op else {
        panic!("expected Sparse MQA on block 2");
    };
    assert_eq!((attn.heads, attn.kv_heads, attn.width), (16, 1, 256));
    assert_eq!(attn.rotary, Rotary::None);
    assert!((attn.scale - (256.0f64).powf(-0.5)).abs() < 1e-12);
    let HistoryReads::Selected(Selection::Own(indexer)) = &attn.history[0].reads else {
        panic!("expected own indexer");
    };
    assert_eq!((indexer.heads, indexer.width, indexer.top), (4, 128, 2048));
    assert_eq!(indexer.query.input, IndexerInput::Hidden);
    assert!(matches!(
        &indexer.query.pre_norm,
        Some(CenteredNorm { weight, bias, epsilon })
            if weight.name == "blk.2.indexer.q_norm.weight"
                && bias.name == "blk.2.indexer.q_norm.bias"
                && (*epsilon - 1e-6).abs() < 1e-12
    ));
    assert_eq!(indexer.query.norm, HeadNorm::None);
    assert!(matches!(
        &indexer.keys,
        IndexerKeys::Pooled(p) if p.rate == 1 && p.pool == Pool::Identity && matches!(p.norm, PoolNorm::Token { .. })
    ));
    assert!(matches!(&indexer.head_weights, HeadWeights::Projected(w) if w.name == "blk.2.indexer.proj.weight"));
    assert!((indexer.scale - (4.0f64 * 128.0).powf(-0.5)).abs() < 1e-12);

    let Operator::RoutedFfn(moe) = &s2[1].op else {
        panic!("expected RoutedFfn on block 2");
    };
    assert_eq!((moe.experts, moe.selected, moe.intermediate), (512, 10, 4096));
    assert_eq!(moe.router.score, ScoreFunction::Sigmoid);
    assert!(matches!(
        &moe.router.selection,
        ExpertSelection::TopK {
            bias: Some(b),
            bias_space: RouterBiasSpace::Score,
        } if b.name == "blk.2.exp_probs_b.bias"
    ));
    assert_eq!(moe.router.normalization, RouteNormalization::Sum);
    assert!((moe.router.scale - 3.16).abs() < 1e-12);
    let latent = moe.latent.as_ref().expect("latent experts");
    assert_eq!(latent.width, 768);
    assert_eq!(latent.norm.as_ref().unwrap().weight.name, "blk.2.ffn_routed_norm.weight");
    let shortcut = moe.routed_input.as_ref().expect("shortcut MoE on trunk");
    assert_eq!(shortcut.stream_read.as_ref().unwrap().name, "blk.2.hc_moe_read.weight");
    assert_eq!(shortcut.norm.weight.name, "blk.2.ffn_pre_exp_norm.weight");

    // Embedded Nano MTP head (with single-stream shortcut MoE!).
    let head = def.head.as_ref().expect("embedded MTP head");
    assert_eq!(head.component, HeadComponent::Target);
    assert_eq!(head.history, HeadHistory::Own);
    assert_eq!(head.blocks.len(), 1);
    let hb = &head.blocks[0];
    assert_eq!(hb.residual, ResidualForm::Single);
    assert_eq!(hb.chain, HeadChain::Output);
    assert!(matches!(
        &hb.input,
        HeadInput::Combine { embedding_norm, hidden_norm, combine }
            if embedding_norm.weight.name == "blk.4.nextn.enorm.weight"
                && hidden_norm.weight.name == "blk.4.nextn.hnorm.weight"
                && combine.name == "blk.4.nextn.eh_proj.weight"
    ));
    let Operator::RoutedFfn(mtp_moe) = &hb.blocks[0].sublayers[1].op else {
        panic!("expected RoutedFfn in MTP");
    };
    let mtp_shortcut = mtp_moe.routed_input.as_ref().expect("Nano MTP has shortcut MoE");
    assert!(mtp_shortcut.stream_read.is_none());
    assert_eq!(mtp_shortcut.norm.weight.name, "blk.4.ffn_pre_exp_norm.weight");
}

#[test]
fn flash_slice_with_logit_bias_decay_min_and_embedded_mtp_without_shortcut() {
    let pattern = [
        (0, FLASH.dense_ff, 0),
        (1, 0, FLASH.exp_ff),
    ];
    let dir = build_target(&FLASH, &pattern, true);
    let def = inspect_components(&dir, None, test_identity(2, false)).unwrap();
    assert_eq!(def.decoder.hidden, 5632);

    let Operator::GatedDelta(gdp) = &def.decoder.blocks[0].sublayers[0].op else {
        panic!("expected GDP");
    };
    assert!(matches!(
        &gdp.decay,
        RecurrentDecay::PerHead { decay_min: Some(v), .. } if (*v - (-20.0)).abs() < 1e-12
    ));

    let Operator::RoutedFfn(moe) = &def.decoder.blocks[1].sublayers[1].op else {
        panic!("expected MoE");
    };
    assert!(matches!(
        &moe.router.selection,
        ExpertSelection::TopK {
            bias: Some(_),
            bias_space: RouterBiasSpace::Logit,
        }
    ));
    assert!(moe.routed_input.is_some());

    // Flash MTP has NO shortcut MoE.
    let head = def.head.as_ref().expect("embedded Flash MTP");
    let Operator::RoutedFfn(mtp_moe) = &head.blocks[0].blocks[0].sublayers[1].op else {
        panic!("expected MTP MoE");
    };
    assert!(mtp_moe.routed_input.is_none());
}

#[test]
fn separate_mtp_head_supports_pr35028_and_compact_layouts() {
    let target_dir = build_target(&NANO, &nano_golden_pattern(), false);
    let target = inspect_components(&target_dir, None, test_identity(3, false)).unwrap();
    assert!(target.head.is_none());

    // PR #35028 layout: block_count = trunk + 1, repeated token_embd & output.
    let mtp_pr35028 = build_separate_mtp(&NANO, Some(4), true);
    let head_a = inspect_head(&mtp_pr35028, &target).unwrap();
    assert_eq!(head_a.component, HeadComponent::Draft);
    assert_eq!(head_a.blocks.len(), 1);
    let Operator::RoutedFfn(moe_a) = &head_a.blocks[0].blocks[0].sublayers[1].op else {
        panic!("expected MoE");
    };
    assert!(moe_a.routed_input.is_some());

    // Loading a PR #35028 MTP-only file directly as a target must fail cleanly.
    assert!(inspect_components(&mtp_pr35028, None, test_identity(4, false)).is_err());

    // Compact layout: block_count = 1, blk.0.*, no token tables.
    let mtp_compact = build_separate_mtp(&NANO, None, false);
    let head_b = inspect_head(&mtp_compact, &target).unwrap();
    assert_eq!(head_b.component, HeadComponent::Draft);

    // Mismatched Flash MTP against Nano target must fail.
    let flash_mtp = build_separate_mtp(&FLASH, Some(4), true);
    assert!(inspect_head(&flash_mtp, &target).is_err());
}

struct TestMarkers;
impl MarkerTokens for TestMarkers {
    fn marker(&self, text: &str) -> Result<TokenId, magnitude_family_contracts::FamilyError> {
        match text {
            "[IMG]" => Ok(TokenId(10)),
            "[IMG_BREAK]" => Ok(TokenId(12)),
            "[IMG_END]" => Ok(TokenId(13)),
            other => Err(magnitude_family_contracts::FamilyError::invalid(format!(
                "unknown marker {other}"
            ))),
        }
    }
}

#[test]
fn pixtral_projector_with_and_without_img_end_and_input_adapter() {
    let target_dir = build_target(&NANO, &nano_golden_pattern(), false);

    // Case 1: upstream llama.cpp Pixtral mmproj (img_break only, no img_end).
    let proj_break_only = build_pixtral_projector(NANO.dim, 30, false);
    let def_a = inspect_components(
        &target_dir,
        Some(&proj_break_only),
        test_identity(5, true),
    )
    .unwrap();
    let vision_a = def_a.vision.as_ref().expect("vision attached");
    assert_eq!(vision_a.blocks.len(), 30);
    assert_eq!(vision_a.hidden, 2048);
    assert_eq!(vision_a.output_hidden, 3072);
    assert_eq!(vision_a.preprocessing.resize, VisionResize::LongestEdge { max_size: 1540 });
    assert_eq!(vision_a.preprocessing.resampling, VisionResampling::BicubicF32);
    assert_eq!(vision_a.merger.reduction, CellReduction::Interleave);
    assert_eq!(vision_a.merger.stages.len(), 3);
    assert_eq!(vision_a.merger.stages[1].activation, Some(VisionActivation::GeluTanh));

    // Verify 2D RoPE PermuteRows on Q and K.
    let VisionOperator::Attention(vattn) = &vision_a.blocks[0].operator else {
        panic!("expected vision attention");
    };
    assert!(matches!(
        vattn.query.weight.transforms.as_slice(),
        [ImportTransform::PermuteRows { order }] if order.len() == 128 && order[0] == 0 && order[1] == 2 && order[64] == 1
    ));
    assert!(matches!(
        vattn.key.weight.transforms.as_slice(),
        [ImportTransform::PermuteRows { order }] if order.len() == 128
    ));

    let framing_a = vision_a.merger.framing.as_ref().unwrap();
    assert!(framing_a.start.is_none());
    assert!(framing_a.row_end.is_some());
    assert!(framing_a.end.is_none());
    assert!(!framing_a.row_end_on_last_row);
    // For a 4x6 patch grid -> 2x3 cell grid: 6 cells + (2 - 1) row breaks = 7 rows.
    assert_eq!(vision_a.output_rows([1, 4, 6]).unwrap(), 7);
    assert_eq!(NemochonkFamily.media_placeholder(&def_a), Some(IMAGE_WITH_END_PLACEHOLDER));

    // Prepare media input with [IMG][IMG_END] slot.
    let proc_a = ImageProcessor::new(vision_a.image_processor_config().unwrap()).unwrap();
    let patch_width = vision_a.patch_row_width().unwrap() as usize;
    let fake_media_a = PreparedMedia::new(
        proc_a.identity().to_owned(),
        vec![
            PreparedTensor::new(
                "pixel_values".into(),
                DType::F32,
                vec![24, patch_width],
                vec![0u8; 24 * patch_width * 4],
            )
            .unwrap(),
            PreparedTensor::new(
                "image_grid_thw".into(),
                DType::I64,
                vec![1, 3],
                [1i64, 4, 6]
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            )
            .unwrap(),
        ],
    )
    .unwrap();
    let adapter_a = NemochonkFamily.input_adapter(&def_a, &TestMarkers).unwrap();
    let plan_a = TokenPlan::with_media_slots(
        vec![TokenId(1), TokenId(10), TokenId(13), TokenId(2)],
        InputLayout::new(4, Vec::new()).unwrap(),
        vec![1..3],
    )
    .unwrap();
    let prepared_a = adapter_a.prepare(&def_a, plan_a, &[fake_media_a]).unwrap();
    // 1 leading + 7 image rows + 1 [IMG_END] text token + 1 trailing = 10 tokens!
    assert_eq!(prepared_a.tokens().len(), 10);
    assert_eq!(prepared_a.tokens()[8], TokenId(13));
    assert_eq!(prepared_a.layout().spans().len(), 1);
    assert_eq!(prepared_a.layout().spans()[0].start, 1);
    assert_eq!(prepared_a.layout().spans()[0].end, 8);

    // Case 2: mmproj with both v.token_embd.img_break and v.token_embd.img_end.
    let proj_both = build_pixtral_projector(NANO.dim, 2, true);
    let def_b = inspect_components(
        &target_dir,
        Some(&proj_both),
        test_identity(6, true),
    )
    .unwrap();
    let vision_b = def_b.vision.as_ref().unwrap();
    assert_eq!(vision_b.output_rows([1, 4, 6]).unwrap(), 8); // 6 cells + 1 break + 1 end
    assert_eq!(NemochonkFamily.media_placeholder(&def_b), Some(IMAGE_PLACEHOLDER));
    assert_eq!(IMAGE_END_TOKEN, "[IMG_END]");

    // Case 3: ggml-org mmproj declares `bicubic_opencv` resize algorithm.
    let mut proj_opencv = build_pixtral_projector(NANO.dim, 2, false);
    for kv in &mut proj_opencv.metadata {
        if kv.name == "clip.vision.image_resize_algo" {
            kv.value = Value::Scalar(Scalar::String("bicubic_opencv".into()));
        }
    }
    let def_c = inspect_components(
        &target_dir,
        Some(&proj_opencv),
        test_identity(7, true),
    )
    .unwrap();
    assert_eq!(
        def_c.vision.as_ref().unwrap().preprocessing.resampling,
        VisionResampling::BicubicF32
    );
}

fn meta_bool_arr(k: &str, values: &[bool]) -> Metadata {
    Metadata {
        name: k.into(),
        value: Value::Array(Array::of(values.iter().map(|&v| Scalar::Bool(v))).unwrap()),
    }
}

fn build_mistral5_directory(spec: ModelSpec, blocks: &[&str]) -> Directory {
    let n_blocks = blocks.len() as u64;
    let vocab = 262_144u64;
    let dim = spec.dim;
    let inner = spec.gdp_heads * spec.gdp_dv;
    let q_rows = spec.gdp_heads * spec.gdp_dk;
    let k_rows = 3 * q_rows;
    let v_rows = 3 * inner;
    let conv_ch = q_rows + k_rows + v_rows;
    let beta_rows = 3 * spec.gdp_heads;
    let attn_q_rows = spec.heads * spec.head_dim;

    let mut metadata = vec![
        meta_str("general.architecture", "mistral5"),
        meta_u32("mistral5.block_count", n_blocks),
        meta_u32("mistral5.context_length", 1_048_576),
        meta_u32("mistral5.embedding_length", dim),
        meta_u32("mistral5.vocab_size", vocab),
        meta_u32("mistral5.attention.head_count", spec.heads),
        meta_u32_arr(
            "mistral5.attention.head_count_kv",
            &blocks
                .iter()
                .map(|b| if b.contains('M') { 0 } else { 1 })
                .collect::<Vec<_>>(),
        ),
        meta_bool_arr(
            "mistral5.attention.indexer.types",
            &blocks.iter().map(|b| b.contains('*')).collect::<Vec<_>>(),
        ),
        meta_u32("mistral5.attention.key_length", spec.head_dim),
        meta_u32("mistral5.attention.value_length", spec.head_dim),
        meta_f32("mistral5.attention.layer_norm_rms_epsilon", 1e-5),
        meta_f32("mistral5.attention.layer_norm_epsilon", 1e-6),
        meta_u32("mistral5.attention.indexer.head_count", spec.idx_heads),
        meta_u32("mistral5.attention.indexer.key_length", spec.idx_dim),
        meta_u32("mistral5.attention.indexer.top_k", 2048),
        meta_u32("mistral5.wide_residual.stream_count", 3),
        meta_f32("mistral5.wide_residual.max_forget", 0.1),
        meta_f32("mistral5.activation.relu_sqr_clamp", 16.0),
        meta_u32("mistral5.gdp.householder_count", 3),
        meta_u32("mistral5.ssm.conv_kernel", 4),
        meta_u32("mistral5.ssm.group_count", spec.gdp_heads),
        meta_u32("mistral5.ssm.time_step_rank", spec.gdp_heads),
        meta_u32("mistral5.ssm.state_size", spec.gdp_dk),
        meta_u32("mistral5.ssm.inner_size", inner),
        meta_u32_arr(
            "mistral5.feed_forward_length",
            &blocks
                .iter()
                .map(|b| if b.contains('-') { spec.dense_ff } else { 0 })
                .collect::<Vec<_>>(),
        ),
        meta_u32_arr(
            "mistral5.expert_feed_forward_length",
            &blocks
                .iter()
                .map(|b| if b.contains('E') { spec.exp_ff } else { 0 })
                .collect::<Vec<_>>(),
        ),
        meta_u32("mistral5.expert_count", spec.experts),
        meta_u32("mistral5.expert_used_count", spec.selected),
        meta_u32("mistral5.expert_shared_count", 1),
        meta_u32("mistral5.expert_shared_feed_forward_length", spec.exp_ff),
        meta_u32("mistral5.expert_latent_length", spec.latent),
        meta_u32("mistral5.expert_gating_func", 2),
        meta_bool("mistral5.expert_weights_norm", true),
        meta_f32("mistral5.expert_weights_scale", 3.16),
        meta_bool("mistral5.expert_bias_in_logits", spec.bias_space == "logit"),
    ];
    if let Some(dmin) = spec.decay_min {
        metadata.push(meta_f32("mistral5.gdp.decay_lower_bound", dmin));
    }

    let mut tensors = vec![
        tensor("token_embd.weight", &[vocab, dim], Encoding::Q8_0),
        tensor("output.weight", &[vocab, dim], Encoding::Q8_0),
        tensor("output_norm.weight", &[dim], Encoding::F32),
        tensor("wide_res_readout.weight", &[3], Encoding::F32),
    ];

    for (b, &kind) in blocks.iter().enumerate() {
        let p = format!("blk.{b}.");
        tensors.push(tensor(format!("{p}attn_wide_res_read.weight"), &[3], Encoding::F32));
        tensors.push(tensor(format!("{p}attn_wide_res_write.weight"), &[3], Encoding::F32));
        tensors.push(tensor(format!("{p}attn_wide_res_retention.weight"), &[3], Encoding::F32));
        tensors.push(tensor(format!("{p}attn_norm.weight"), &[dim], Encoding::F32));

        if kind.contains('M') {
            tensors.push(tensor(format!("{p}attn_q.weight"), &[q_rows, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}attn_k.weight"), &[k_rows, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}attn_v.weight"), &[v_rows, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}ssm_conv1d.weight"), &[conv_ch, 4], Encoding::F32));
            tensors.push(tensor(format!("{p}ssm_beta.weight"), &[beta_rows, dim], Encoding::BF16));
            tensors.push(tensor(format!("{p}ssm_alpha.weight"), &[spec.gdp_heads, dim], Encoding::BF16));
            tensors.push(tensor(format!("{p}ssm_dt.bias"), &[spec.gdp_heads], Encoding::F32));
            tensors.push(tensor(format!("{p}ssm_a"), &[spec.gdp_heads], Encoding::F32));
            tensors.push(tensor(format!("{p}attn_gate.weight"), &[inner, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}ssm_norm.weight"), &[inner], Encoding::F32));
            tensors.push(tensor(format!("{p}ssm_out.weight"), &[dim, inner], Encoding::Q8_0));
        } else {
            tensors.push(tensor(format!("{p}attn_q.weight"), &[attn_q_rows, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}attn_k.weight"), &[spec.head_dim, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}attn_v.weight"), &[spec.head_dim, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}attn_output.weight"), &[dim, attn_q_rows], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}indexer.q_norm.weight"), &[dim], Encoding::F32));
            tensors.push(tensor(format!("{p}indexer.q_norm.bias"), &[dim], Encoding::F32));
            tensors.push(tensor(format!("{p}indexer.attn_q_b.weight"), &[spec.idx_heads * spec.idx_dim, dim], Encoding::BF16));
            tensors.push(tensor(format!("{p}indexer.attn_k.weight"), &[spec.idx_dim, dim], Encoding::BF16));
            tensors.push(tensor(format!("{p}indexer.k_norm.weight"), &[spec.idx_dim], Encoding::F32));
            tensors.push(tensor(format!("{p}indexer.k_norm.bias"), &[spec.idx_dim], Encoding::F32));
            tensors.push(tensor(format!("{p}indexer.proj.weight"), &[spec.idx_heads, dim], Encoding::BF16));
        }

        if kind.contains('-') {
            tensors.push(tensor(format!("{p}ffn_wide_res_read.weight"), &[3], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_wide_res_write.weight"), &[3], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_wide_res_retention.weight"), &[3], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_norm.weight"), &[dim], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_up.weight"), &[spec.dense_ff, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}ffn_down.weight"), &[dim, spec.dense_ff], Encoding::Q8_0));
        } else if kind.contains('E') {
            tensors.push(tensor(format!("{p}ffn_wide_res_read.weight"), &[3], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_wide_res_write.weight"), &[3], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_wide_res_retention.weight"), &[3], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_norm.weight"), &[dim], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_shortcut_wide_res_read.weight"), &[3], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_shortcut_norm.weight"), &[dim], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_gate_inp.weight"), &[spec.experts, dim], Encoding::F32));
            tensors.push(tensor(format!("{p}exp_probs_b.bias"), &[spec.experts], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_routed_down.weight"), &[spec.latent, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}ffn_routed_norm.weight"), &[spec.latent], Encoding::F32));
            tensors.push(tensor(format!("{p}ffn_routed_up.weight"), &[dim, spec.latent], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}ffn_up_exps.weight"), &[spec.experts, spec.exp_ff, spec.latent], Encoding::Mxfp4));
            tensors.push(tensor(format!("{p}ffn_down_exps.weight"), &[spec.experts, spec.latent, spec.exp_ff], Encoding::Mxfp4));
            tensors.push(tensor(format!("{p}ffn_up_shexp.weight"), &[spec.exp_ff, dim], Encoding::Q8_0));
            tensors.push(tensor(format!("{p}ffn_down_shexp.weight"), &[dim, spec.exp_ff], Encoding::Q8_0));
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

#[test]
fn mistral5_dialect_interprets_nano_and_flash_with_logit_and_gdp_transforms() {
    for (spec, expected_bias, expected_decay_min) in [
        (NANO, RouterBiasSpace::Score, None),
        (FLASH, RouterBiasSpace::Logit, Some(-20.0)),
    ] {
        let dir = build_mistral5_directory(spec, &["M-", "M", "*E", "ME"]);
        assert!(NemochonkFamily.recognizes(&dir));
        let def = NemochonkFamily
            .inspect(&dir, None, test_identity(10, false))
            .unwrap();
        assert_eq!(def.family.0, FAMILY_ID);
        assert_eq!(def.decoder.blocks.len(), 4);

        // Exit readout uses SigmoidScale { scale: 1.0 } on wide_res_readout.weight.
        let ExitNorm::HyperConnectionHead(HyperConnectionExit {
            site: ExitSite::Static { read },
            ..
        }) = &def.decoder.exit.norm
        else {
            panic!("expected Static HyperConnectionHead exit");
        };
        assert_eq!(read.name, "wide_res_readout.weight");
        assert_eq!(read.transforms, [ImportTransform::SigmoidScale { scale: 1.0 }]);

        // Block 0: wide_res site transforms + GDP [H, P, ...] -> [P, H, ...] row permutations.
        let b0 = &def.decoder.blocks[0];
        let InputNorm::HyperConnectionMix(hc) = &b0.sublayers[0].input else {
            panic!("expected HyperConnectionMix");
        };
        let HyperConnectionWeights::Static(site) = &hc.site else {
            panic!("expected Static hyper-connection site");
        };
        assert_eq!(site.read.transforms, [ImportTransform::SigmoidScale { scale: 1.0 }]);
        assert_eq!(site.write.transforms, [ImportTransform::SigmoidScale { scale: 2.0 }]);
        assert_eq!(site.mix.shape, [3, 3]);
        assert_eq!(
            site.mix.transforms,
            [ImportTransform::DiagonalRetention { max_forget: 0.1 }]
        );

        let Operator::GatedDelta(gdp) = &b0.sublayers[0].op else {
            panic!("expected GatedDelta in block 0");
        };
        assert_eq!(gdp.output.name, "blk.0.ssm_out.weight");
        assert!(matches!(
            gdp.decay,
            RecurrentDecay::PerHead { decay_min, .. } if decay_min == expected_decay_min
        ));
        // Verify beta permutation maps logical (p=0,h=1) -> stored 3 and (p=1,h=0) -> stored 1.
        let [ImportTransform::PermuteRows { order: beta_order }] = gdp.beta.transforms.as_slice()
        else {
            panic!("expected PermuteRows on mistral5 ssm_beta");
        };
        assert_eq!(beta_order[0], 0);
        assert_eq!(beta_order[1], 3);
        assert_eq!(beta_order[spec.gdp_heads as usize], 1);

        // Verify qkv has [AppendRows, PermuteRows] and conv1d has [PermuteRows].
        assert!(matches!(
            gdp.query_key_value.transforms.as_slice(),
            [ImportTransform::AppendRows { .. }, ImportTransform::PermuteRows { .. }]
        ));
        let [ImportTransform::PermuteRows { order: conv_order }] =
            gdp.convolution.transforms.as_slice()
        else {
            panic!("expected PermuteRows on mistral5 ssm_conv1d");
        };
        let q_rows = (spec.gdp_heads * spec.gdp_dk) as usize;
        assert_eq!(conv_order[0], 0);
        assert_eq!(conv_order[q_rows], q_rows as u64);
        assert_eq!(
            conv_order[q_rows + (spec.gdp_heads * spec.gdp_dk) as usize],
            (q_rows + spec.gdp_dk as usize) as u64
        );

        // Block 2 (*E): MoE shortcut and routed down/up + router bias space.
        let Operator::RoutedFfn(moe) = &def.decoder.blocks[2].sublayers[1].op else {
            panic!("expected RoutedFfn in block 2");
        };
        assert_eq!(moe.latent.as_ref().unwrap().down.name, "blk.2.ffn_routed_down.weight");
        assert_eq!(moe.latent.as_ref().unwrap().up.name, "blk.2.ffn_routed_up.weight");
        let shortcut = moe.routed_input.as_ref().expect("expected MoE shortcut");
        let shortcut_read = shortcut.stream_read.as_ref().unwrap();
        assert_eq!(shortcut_read.name, "blk.2.ffn_shortcut_wide_res_read.weight");
        assert_eq!(
            shortcut_read.transforms,
            [ImportTransform::SigmoidScale { scale: 1.0 }]
        );
        assert!(matches!(
            moe.router.selection,
            ExpertSelection::TopK { bias_space, .. } if bias_space == expected_bias
        ));
    }
}

/// Optional real-header check against live community GGUF headers when
/// `NEMOCHONK_LIVE_HEADERS_DIR` is set. Skips cleanly when unset.
#[test]
fn live_community_gguf_headers_inspect_cleanly() {
    let Some(dir) = std::env::var_os("NEMOCHONK_LIVE_HEADERS_DIR") else {
        return;
    };
    let root = std::path::PathBuf::from(dir);
    let inspect = |name: &str| {
        magnitude_artifacts::gguf::inspect_component_header(
            &root.join(name),
            &magnitude_artifacts::gguf::FileHeaders,
        )
        .unwrap()
        .0
    };

    // 1. ggml-org (4D padded nemochonk + bicubic_opencv mmproj + separate MTP)
    let ggml = inspect("ggml-org-nano.gguf");
    let ggml_proj = inspect("ggml-org-mmproj.gguf");
    let ggml_mtp = inspect("ggml-org-mtp.gguf");
    let ggml_def = inspect_components(&ggml, Some(&ggml_proj), test_identity(20, true)).unwrap();
    assert_eq!(ggml_def.decoder.blocks.len(), 40);
    assert_eq!(
        ggml_def.vision.as_ref().unwrap().preprocessing.resampling,
        VisionResampling::BicubicF32
    );
    inspect_head(&ggml_mtp, &ggml_def).unwrap();

    // 2. loom-fun (4D padded nemochonk)
    let loom = inspect("loom-fun-nano.gguf");
    let loom_def = inspect_components(&loom, None, test_identity(21, false)).unwrap();
    assert_eq!(loom_def.decoder.blocks.len(), 40);

    // 3. foobarbif (2-shard nemochonk)
    let foobar = inspect("foobarbif-nano-00001-of-00002.gguf");
    let foobar_def = inspect_components(&foobar, None, test_identity(22, false)).unwrap();
    assert_eq!(foobar_def.decoder.blocks.len(), 40);

    // 4. mrfakename Nano (2-shard mistral5 + 4D padded)
    let mr_nano = inspect("mrfakename-nano-00001-of-00002.gguf");
    let mr_nano_def = inspect_components(&mr_nano, None, test_identity(23, false)).unwrap();
    assert_eq!(mr_nano_def.decoder.blocks.len(), 40);

    // 5. mrfakename Flash (7-shard mistral5 + 4D padded)
    let mr_flash = inspect("mrfakename-flash-00001-of-00007.gguf");
    let mr_flash_def = inspect_components(&mr_flash, None, test_identity(24, false)).unwrap();
    assert_eq!(mr_flash_def.decoder.blocks.len(), 52);
}
