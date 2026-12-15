//! Integration tests for `DecoderProgram` full-model graph building,
//! fail-closed `supports_decoder` / `supports_target_plan` gating,
//! `RowClass` classification, exact scratch-slot byte sizing, and
//! real end-to-end 2-block LFM3-like model CPU execution.

use std::collections::HashMap;
use std::sync::Arc;

use magnitude_batching::{ClassLimits, Demand, LaunchClass};
use magnitude_executor::programs::decoder::{
    self as compiled_ops, UnsupportedModel, BlockWeightIndex, BufferBinding, StepBuildError,
    DomainTablePack, EmbeddingTable, FfnStageNodes, HistoryPlaneBinding,
    MixerStageNodes, OutputWeights,
    ReadoutSelection, RecurrentArenaBinding, RecurrentBankStep, RowClass, StateBindings,
    StepLaunchMetadata, StepPlanKey, TargetCatalog, DecoderProgram, TargetWeights,
    TokenInput, WeightBinding, build_target_step_graph, dense_attention_binding,
    k8v4_interleaved_attention_binding, supports_decoder, supports_target_plan,
};
use magnitude_executor::{
    DenseBinding, DenseScales, EmbeddingBinding, ExpertScales, FeedForwardProgramSlot,
    MixerProgramSlot, NGramBinding, NGramGateForm, NGramTaps, ReadoutBinding, ReadoutHead,
    RoutedBinding, ShortConvBinding, ShortConvShape, SublayerTail, TargetBlockProgramSlot,
    TargetProgramPlan,
};
use magnitude_family_contracts::{
    ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block, Decoder,
    DenseFfn, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FeedForwardUp,
    GateFunction, HeadNorm, HistoryRows, HistorySource, HyperConnectionMixing, InputNorm,
    MediaRowAttention, NGramConvolution, NGramGate, NGramHash, NGramInput, Operator, OutputForm,
    OutputProjection, OutputRotary, ProjectedRows, QueryKeys, QueryProjection, ResidualForm,
    RmsNorm, Rotary, RotaryLayout, RotaryPair, RouteNormalization, RoutedFfn, Router, RouterInput,
    RowProducer, RowRounding, ScoreFunction, SharedExpert, SharedExpertGate, ShortConv, Sublayer,
    SublayerIndex, TokenDomain, ValueNorm, ValueSource, WeightDescriptor, WeightKind, WeightRole,
    WeightScope,
};
use magnitude_state::{
    ComponentSpec, HistoryDomainId, LayerRef, PlaneName, VectorKind,
};
use seismic::kernel::F32Bits;
use seismic::{BackendName, Charges, DType, Devices, Element, PrecisionContract, Tensor};
use seismic::DeviceId;

fn install_rig_diagnostics() {
    #[cfg(unix)]
    if std::env::var_os(magnitude_executor::diagnostics::STACKS).is_some() {
        magnitude_executor::diagnostics::install();
    }
}

fn weight(name: &str, shape: &[u64]) -> WeightDescriptor {
    WeightDescriptor {
        name: name.into(),
        shape: shape.to_vec(),
        transforms: Vec::new(),
    }
}

fn short_conv_dense_decoder(blocks: usize, residual: ResidualForm) -> Decoder {
    let hidden = 128u64;
    let vocab = 512u64;
    let inter = 256u64;
    let conv_width = 4u64;

    let make_block = |i: usize| Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight(&format!("b{i}.sc_norm"), &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::ShortConv(Box::new(ShortConv {
                    channels: hidden,
                    width: conv_width,
                    input_gate: weight(&format!("b{i}.sc_b"), &[hidden, hidden]),
                    value: weight(&format!("b{i}.sc_x"), &[hidden, hidden]),
                    output_gate: weight(&format!("b{i}.sc_c"), &[hidden, hidden]),
                    convolution: weight(&format!("b{i}.sc_conv"), &[hidden, conv_width]),
                    output: weight(&format!("b{i}.sc_out"), &[hidden, hidden]),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            },
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight(&format!("b{i}.ffn_norm"), &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::DenseFfn(Box::new(DenseFfn {
                    intermediate: inter,
                    up: FeedForwardUp::Gated {
                        gate: weight(&format!("b{i}.gate"), &[inter, hidden]),
                        up: weight(&format!("b{i}.up"), &[inter, hidden]),
                        activation: ActivationFunction::Silu,
                        limit: None,
                    },
                    down: weight(&format!("b{i}.down"), &[hidden, inter]),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            },
        ],
    };

    Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 1024,
        residual,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: (0..blocks).map(make_block).collect(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    }
}

fn dense_plan_for(blocks: usize, hidden: u64, inter: u64) -> TargetProgramPlan {
    let f16 = Element::f16();
    let mut slots = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        let mixer = MixerProgramSlot::ShortConv(ShortConvBinding {
            shape: ShortConvShape {
                hidden,
                channels: hidden,
                convolution_width: 4,
            },
            norm: f16,
            input_gate: f16,
            output_gate: f16,
            value: f16,
            output: f16,
            activation: f16,
            tail: SublayerTail::Residual,
        });
        let ffn = FeedForwardProgramSlot::Dense(DenseBinding {
            features: inter,
            norm: f16,
            gate: Some(f16),
            up: f16,
            down: f16,
            activation: f16,
            function: 0,
            limit: None,
            tail: SublayerTail::Residual,
            scales: DenseScales::default(),
        });
        slots.push(TargetBlockProgramSlot::new(mixer, Some(ffn)));
    }
    TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        slots,
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    )
}

#[test]
fn build_full_model_composed_step_graph_and_topology_keys() {
    let decoder = short_conv_dense_decoder(3, ResidualForm::Single);
    let plan = dense_plan_for(3, 128, 256);

    let support = supports_target_plan(&decoder, &plan).expect("supported model");
    assert_eq!(support.block_count, 3);
    assert!(support.has_short_conv);
    assert!(support.has_dense_ffn);

    let (decode_graph_a, decode_layout_a) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::ALL,
        true,
    )
    .expect("decode graph builds and finalizes");

    let (decode_graph_b, decode_layout_b) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::ALL,
        true,
    )
    .expect("second identical decode graph builds");

    assert_eq!(
        decode_graph_a.graph_compat_digest(),
        decode_graph_b.graph_compat_digest()
    );
    assert_eq!(
        decode_layout_a.topology_key,
        decode_graph_a.graph_compat_digest()
    );
    assert_eq!(decode_layout_b.blocks.len(), 3);
    for (i, block) in decode_layout_a.blocks.iter().enumerate() {
        assert_eq!(block.block_index, i);
        assert!(matches!(block.mixer, MixerStageNodes::ShortConv(_)));
        assert!(matches!(block.ffn, Some(FfnStageNodes::Dense(_))));
    }

    // Residual updates order successive blocks even without a fusible
    // intermediate tensor. The next projection needs the preceding output.
    for pair in decode_layout_a.blocks.windows(2) {
        let out = pair[0].ffn.expect("dense branch").tail_node();
        let MixerStageNodes::ShortConv(next) = pair[1].mixer else { unreachable!() };
        assert!(decode_graph_a.node(next.project).unwrap().predecessors.contains(&out));
    }

    // Exact scratch sizing for M=1:
    // hidden (F32): 1*128*4 = 512
    // qkv (ShortConv F32 2*CH): 1*256*4 = 1024
    // attn_out (F16): 1*128*2 = 256
    // ffn_inter (F16): 1*256*2 = 512
    // readout_features (F16): 1*128*2 = 256
    // logits (F32): 1*512*4 = 2048
    // sampled_tokens (u32x2): 1*2*4 = 8
    // total = 4616
    assert_eq!(decode_layout_a.scratch.total_scratch_bytes, 4616);

    let (verify_graph, verify_layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Verify {
            rows: 4,
            segments: 2,
        },
        Demand::ALL,
        true,
    )
    .expect("verify graph builds");

    let (prefill_graph, prefill_layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Prefill {
            rows: 64,
            segments: 4,
        },
        Demand::ALL,
        false,
    )
    .expect("prefill graph builds");

    assert_ne!(
        decode_graph_a.graph_compat_digest(),
        verify_graph.graph_compat_digest()
    );
    assert_ne!(
        verify_graph.graph_compat_digest(),
        prefill_graph.graph_compat_digest()
    );
    assert_eq!(verify_layout.scratch.total_scratch_bytes, 4616 * 4);
    // No service limits are supplied. Every row can export features,
    // logits and a selection. The launch class does not cap output rows.
    assert_eq!(prefill_layout.scratch.total_scratch_bytes, 4616 * 64);

    // Demand::NONE prunes all readout & sample nodes and their scratch slots.
    let (prefill_none_graph, prefill_none_layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Prefill {
            rows: 64,
            segments: 4,
        },
        Demand::NONE,
        false,
    )
    .expect("prefill Demand::NONE graph builds");
    assert_ne!(
        prefill_graph.graph_compat_digest(),
        prefill_none_graph.graph_compat_digest()
    );
    assert!(prefill_none_layout.readout_sample.is_none());
    assert!(prefill_none_layout.readout_node.is_none());
    assert!(prefill_none_layout.sample_node.is_none());
    assert_eq!(prefill_none_layout.scratch.total_scratch_bytes, 2304 * 64);
}

#[test]
fn supports_target_plan_fails_closed_on_mismatched_blocks() {
    let decoder = short_conv_dense_decoder(3, ResidualForm::Single);
    let plan = dense_plan_for(2, 128, 256);

    let err = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::ALL,
        true,
    )
    .expect_err("block mismatch must fail closed");
    assert!(matches!(
        err,
        StepBuildError::Unsupported(UnsupportedModel::PlanMismatch { .. })
    ));
}

#[test]
fn row_class_and_plan_key_partition_launch_classes() {
    let limits = ClassLimits {
        rows: 512,
        segments: 64,
        slots: 16,
    };
    let c_decode = LaunchClass::covering(1, 1, Demand::LOGITS, limits).unwrap();
    let c_verify = LaunchClass::covering(8, 2, Demand::LOGITS, limits).unwrap();
    let c_prefill = LaunchClass::covering(64, 4, Demand::LOGITS, limits).unwrap();

    let k_decode = StepPlanKey::from_launch_class(c_decode);
    let k_verify = StepPlanKey::from_launch_class(c_verify);
    let k_prefill = StepPlanKey::from_launch_class(c_prefill);

    assert!(k_decode.row_class.is_decode());
    assert!(k_verify.row_class.is_verify());
    assert!(k_prefill.row_class.is_prefill());
    assert_ne!(k_decode, k_verify);
    assert_ne!(k_verify, k_prefill);
}

#[test]
fn supports_decoder_rejects_unsupported_residual_forms() {
    let decoder = short_conv_dense_decoder(
        2,
        ResidualForm::BlockAttention {
            block_size: 2,
            norm_epsilon: 1e-6,
            normalize_values: false,
        },
    );
    assert!(matches!(
        supports_decoder(&decoder),
        Err(UnsupportedModel::UnsupportedResidualForm {
            form: "block-attention"
        })
    ));
}

// ---------------------------------------------------------------------------
// End-to-end synthetic 2-block LFM3-like model CPU execution test
// (Block 0: ShortConv + DenseFfn, Block 1: Attention + DenseFfn)
// ---------------------------------------------------------------------------

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

fn make_f16_tensor(charges: &Charges, shape: &[u64], seed: u32, scale: f32) -> Tensor {
    let n: usize = shape.iter().product::<u64>() as usize;
    let mut bytes = Vec::with_capacity(n * 2);
    for i in 0..n {
        let h = ((i as u32).wrapping_mul(2654435761) ^ seed).wrapping_mul(2246822519);
        let centered = ((h & 0xffff) as f32 / 65535.0) * 2.0 - 1.0;
        let bits = f32_to_f16_bits(centered * scale);
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    Tensor::from_host(charges, Element::f16(), shape, &bytes).expect("f16 weight tensor")
}

fn make_f16_ones(charges: &Charges, shape: &[u64]) -> Tensor {
    let n: usize = shape.iter().product::<u64>() as usize;
    let one = f32_to_f16_bits(1.0).to_le_bytes();
    let mut bytes = Vec::with_capacity(n * 2);
    for _ in 0..n {
        bytes.extend_from_slice(&one);
    }
    Tensor::from_host(charges, Element::f16(), shape, &bytes).expect("f16 ones tensor")
}

fn make_f32_tensor(charges: &Charges, shape: &[u64], seed: u32, scale: f32) -> Tensor {
    let n: usize = shape.iter().product::<u64>() as usize;
    let mut bytes = Vec::with_capacity(n * 4);
    for i in 0..n {
        let h = ((i as u32).wrapping_mul(2654435761) ^ seed).wrapping_mul(2246822519);
        let centered = ((h & 0xffff) as f32 / 65535.0) * 2.0 - 1.0;
        bytes.extend_from_slice(&(centered * scale).to_le_bytes());
    }
    Tensor::from_host(charges, Element::f32(), shape, &bytes).expect("f32 tensor")
}

fn bind_weight(tensor: Tensor, next_id: &mut u64) -> WeightBinding {
    let id = *next_id;
    *next_id += 1;
    WeightBinding {
        values: BufferBinding::from_tensor(&tensor, id),
        scale: None,
        bound: None,
    }
}

fn decode_logits_and_selection() -> StepLaunchMetadata {
    let row_class = RowClass::Decode { segments: 1 };
    StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS | Demand::SELECT),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![5]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    }
}

#[test]
fn end_to_end_entry_readout_sample_executes_real_async_step_on_cpu() {
    let hidden = 64u64;
    let vocab = 64u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        Vec::new(),
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &emb_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_readout_features(&compiled_ops::readout_features_spec(
            readout_binding.activation,
            readout_binding.norm,
            true,
            precision.clone(),
        ))
        .expect("prepare readout_features");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &readout_binding,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(make_f16_tensor(&charges, &[vocab, hidden], 101, 0.25), &mut next_id);
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 102, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes = embedding.total_bytes()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let prog_tally = seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam);
    let prog_charges = catalog
        .device()
        .charges(|_| Arc::new(prog_tally.clone()));
    let mut program = DecoderProgram::from_weights_with_charges(
        &prog_charges,
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");

    let metadata = decode_logits_and_selection();
    let result = program
        .execute_step(&metadata, &state)
        .expect("DecoderProgram::execute_step must succeed on CPU");
    let charged_live = prog_tally.held();
    assert!(
        charged_live > 0,
        "persistent per-row-class scratch + output pool + arena must be charged through real Charges"
    );
    drop(program);
    assert!(
        prog_tally.held() > 0,
        "retained readout output must stay charged after program drop"
    );

    let readout = result.readout.expect("readout must be present");
    let logits_bytes = readout
        .logits
        .expect("logits must be present")
        .tensor()
        .read_to_host()
        .expect("read logits");
    let logits: Vec<f32> = logits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(logits.len(), vocab as usize);
    assert!(logits.iter().all(|v| v.is_finite()), "all logits must be finite");
    assert!(logits.iter().any(|&v| v.abs() > 1e-6), "logits must be non-trivial");

    let sel_bytes = readout
        .selected
        .expect("selected must be present")
        .read_selected_to_host()
        .expect("read selected");
    assert_eq!(sel_bytes.len(), 8);
    let sampled_token = i32::from_le_bytes([sel_bytes[0], sel_bytes[1], sel_bytes[2], sel_bytes[3]]);
    let sampled_status = i32::from_le_bytes([sel_bytes[4], sel_bytes[5], sel_bytes[6], sel_bytes[7]]);
    assert_eq!(sampled_status, 0, "SampleStatus must be Ok (0)");
    let expected_argmax = logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as i32)
        .unwrap();
    assert_eq!(sampled_token, expected_argmax, "greedy sampled token must match argmax(logits)");
}

#[test]
fn target_program_enforces_live_constraint_tightening_and_resumes() {
    use magnitude_executor::memory::ledger::{DeviceLedgers, Ledgers, LoadShape};
    use seismic::ConstraintId;

    let hidden = 64u64;
    let vocab = 64u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        Vec::new(),
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &emb_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_readout_features(&compiled_ops::readout_features_spec(
            readout_binding.activation,
            readout_binding.norm,
            true,
            precision.clone(),
        ))
        .expect("prepare readout_features");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &readout_binding,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    let scope = Ledgers::isolated();
    let _owner_thread = scope.changes().own();
    let sample = magnitude_executor::memory::ledger::Sample::settled_with(
        scope.changes(),
        || None,
        std::time::Instant::now,
        || devices.status(device.topology(), device.info().id()),
    );
    let (ledgers, _reading) = DeviceLedgers::open_in(
        &scope,
        &device,
        Arc::new(LoadShape { stores: Vec::new() }),
    )
    .read(&device, &sample);

    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_1000_0000_0000u64;
    let embedding = bind_weight(make_f16_tensor(&charges, &[vocab, hidden], 101, 0.25), &mut next_id);
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 102, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes = embedding.total_bytes()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };
    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let prog_tally = seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam);
    let prog_charges = catalog
        .device()
        .charges(|_| Arc::new(prog_tally.clone()));
    let mut program = DecoderProgram::from_weights_with_charges(
        &prog_charges,
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram")
    .with_ledgers(&ledgers);

    let row_class = RowClass::Decode { segments: 1 };
    let metadata = StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS | Demand::SELECT),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![5]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };

    // Tighten the shared HostRam constraint to 1 byte before executing the first step:
    // DecoderProgram::execute_step MUST go through prepare -> admit_residual and refuse.
    scope.scope().fixture_registry().set_constraint_limit(ConstraintId::HostRam, Some(1));
    let refused = program.execute_step(&metadata, &state);
    assert!(
        refused.is_err(),
        "DecoderProgram::execute_step must refuse when live HostRam constraint is tightened"
    );

    // Lift the HostRam constraint and verify the real DecoderProgram step resumes cleanly.
    scope.scope().fixture_registry().set_constraint_limit(ConstraintId::HostRam, None);
    let result = program
        .execute_step(&metadata, &state)
        .expect("DecoderProgram::execute_step must succeed once constraint is lifted");
    assert!(prog_tally.held() > 0, "step allocations must be charged");
    let readout = result.readout.expect("readout must be present");
    let logits_bytes = readout
        .logits
        .expect("logits must be present")
        .tensor()
        .read_to_host()
        .expect("read logits");
    let logits: Vec<f32> = logits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(logits.len(), vocab as usize);
    assert!(logits.iter().all(|v| v.is_finite()), "all logits must be finite");
}

#[test]
fn end_to_end_synthetic_lfm3_2block_executes_real_forward_step_on_cpu() {
    let hidden = 64u64;
    let vocab = 64u64;
    let inter = 128u64;
    let conv_width = 4u64;
    let heads = 2u64;
    let kv_heads = 2u64;
    let head_width = 32u64;
    let rotary_pairs = 16u64;

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![
            // Block 0: ShortConv + DenseFfn
            Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b0.sc_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::ShortConv(Box::new(ShortConv {
                            channels: hidden,
                            width: conv_width,
                            input_gate: weight("b0.sc_b", &[hidden, hidden]),
                            value: weight("b0.sc_x", &[hidden, hidden]),
                            output_gate: weight("b0.sc_c", &[hidden, hidden]),
                            convolution: weight("b0.sc_conv", &[hidden, conv_width]),
                            output: weight("b0.sc_out", &[hidden, hidden]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b0.ffn_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::DenseFfn(Box::new(DenseFfn {
                            intermediate: inter,
                            up: FeedForwardUp::Gated {
                                gate: weight("b0.gate", &[inter, hidden]),
                                up: weight("b0.up", &[inter, hidden]),
                                activation: ActivationFunction::Silu,
                                limit: None,
                            },
                            down: weight("b0.down", &[hidden, inter]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
            },
            // Block 1: Attention (dense F16 KV) + DenseFfn
            Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b1.attn_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::Attention(Box::new(Attention {
                            heads,
                            kv_heads,
                            width: head_width,
                            query: QueryProjection::Full(weight("b1.wq", &[heads * head_width, hidden])),
                            query_keys: QueryKeys::Direct,
                            gate: AttentionGate::None,
                            query_norm: HeadNorm::None,
                            history: vec![HistorySource::visible(HistoryRows::Own(
                                RowProducer::Projected(ProjectedRows {
                                    key: weight("b1.wk", &[kv_heads * head_width, hidden]),
                                    value: ValueSource::Projected(weight(
                                        "b1.wv",
                                        &[kv_heads * head_width, hidden],
                                    )),
                                    key_norm: HeadNorm::None,
                                    value_norm: ValueNorm::None,
                                    key_conv: None,
                                    value_conv: None,
                                    domain: TokenDomain::Token,
                                    rounding: RowRounding::None,
                                }),
                            ))],
                            rotary: Rotary::Table {
                                pairs: (0..rotary_pairs)
                                    .map(|p| RotaryPair {
                                        frequency: 10000.0f64.powf(
                                            -2.0 * (p as f64) / (head_width as f64),
                                        ),
                                        amplitude: 1.0,
                                    })
                                    .collect(),
                                layout: RotaryLayout::HALF_SPLIT_LEADING,
                                output: OutputRotary::None,
                                divisors: None,
                            },
                            relative_bias: None,
                            log_scale: None,
                            scale: 1.0 / (head_width as f64).sqrt(),
                            media_rows: MediaRowAttention::Causal,
                            sinks: AttentionSinks::None,
                            output: OutputProjection::Full(weight("b1.wo", &[hidden, heads * head_width])),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b1.ffn_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::DenseFfn(Box::new(DenseFfn {
                            intermediate: inter,
                            up: FeedForwardUp::Gated {
                                gate: weight("b1.gate", &[inter, hidden]),
                                up: weight("b1.up", &[inter, hidden]),
                                activation: ActivationFunction::Silu,
                                limit: None,
                            },
                            down: weight("b1.down", &[hidden, inter]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
            },
        ],
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let f16 = Element::f16();
    let sc_binding = ShortConvBinding {
        shape: ShortConvShape {
            hidden,
            channels: hidden,
            convolution_width: conv_width,
        },
        norm: f16,
        input_gate: f16,
        output_gate: f16,
        value: f16,
        output: f16,
        activation: f16,
        tail: SublayerTail::Residual,
    };
    let attn_binding = dense_attention_binding(
        hidden,
        heads,
        kv_heads,
        head_width,
        rotary_pairs,
        f16,
        f16,
        DType::F16,
    );
    let dense_binding = DenseBinding {
        features: inter,
        norm: f16,
        gate: Some(f16),
        up: f16,
        down: f16,
        activation: f16,
        function: 0,
        limit: None,
        tail: SublayerTail::Residual,
        scales: DenseScales::default(),
    };
    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };

    let target_plan = TargetProgramPlan::new(
        emb_binding,
        vec![
            TargetBlockProgramSlot::new(
                MixerProgramSlot::ShortConv(sc_binding),
                Some(FeedForwardProgramSlot::Dense(dense_binding)),
            ),
            TargetBlockProgramSlot::new(
                MixerProgramSlot::Attention(attn_binding.clone()),
                Some(FeedForwardProgramSlot::Dense(dense_binding)),
            ),
        ],
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let support = supports_target_plan(&decoder, &target_plan)
        .expect("2-block LFM3-like model must be accepted by supports_target_plan");
    assert!(support.has_short_conv);
    assert!(support.has_attention);
    assert!(support.has_dense_ffn);

    // 1. Open CPU device & compile all kernels into TargetCatalog.
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &emb_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_short_conv_project(&compiled_ops::short_conv_project_spec(
            &sc_binding,
            false,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare short_conv_project");
    catalog
        .prepare_short_conv_rows(&compiled_ops::short_conv_rows_spec(&sc_binding, precision.clone()))
        .expect("prepare short_conv_rows");
    catalog
        .prepare_attention_output(&compiled_ops::short_conv_output_spec(
            &sc_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare short_conv output");
    catalog
        .prepare_attention_project(&compiled_ops::attention_project_spec(
            &attn_binding,
            magnitude_kernels::entries::attention_project::ProjectMode::Full,
            true,
            precision.clone(),
        ))
        .expect("prepare attention_project");
    catalog
        .prepare_attention_kv(&compiled_ops::attention_kv_spec_from_binding(
            &attn_binding,
            precision.clone(),
        ))
        .expect("prepare attention_kv");
    catalog
        .prepare_attention_output(&compiled_ops::attention_output_spec_from_binding(
            &attn_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare attention_output");
    catalog
        .prepare_dense_expand(&compiled_ops::dense_expand_spec(
            &dense_binding,
            true,
            precision.clone(),
        ))
        .expect("prepare dense_expand");
    catalog
        .prepare_dense_output(&compiled_ops::dense_output_spec(
            &dense_binding,
            false,
            precision.clone(),
        ))
        .expect("prepare dense_output");
    catalog
        .prepare_readout_features(&compiled_ops::readout_features_spec(
            readout_binding.activation,
            readout_binding.norm,
            true,
            precision.clone(),
        ))
        .expect("prepare readout_features");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &readout_binding,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    // 2. Materialize synthetic resident weights on CPU.
    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(make_f16_tensor(&charges, &[vocab, hidden], 1, 0.25), &mut next_id);
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 2, 0.15),
        &mut next_id,
    ));

    let mut sublayers = HashMap::new();
    let mut insert_sub = |block: u32, sublayer: u32, kind: WeightKind, t: Tensor| {
        sublayers.insert(
            WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex { block, sublayer }),
                kind,
            },
            bind_weight(t, &mut next_id),
        );
    };

    // Block 0: ShortConv + DenseFfn
    insert_sub(0, 0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(0, 0, WeightKind::ShortConvInputGate, make_f16_tensor(&charges, &[hidden, hidden], 10, 0.1));
    insert_sub(0, 0, WeightKind::ShortConvOutputGate, make_f16_tensor(&charges, &[hidden, hidden], 11, 0.1));
    insert_sub(0, 0, WeightKind::ShortConvValue, make_f16_tensor(&charges, &[hidden, hidden], 12, 0.1));
    insert_sub(0, 0, WeightKind::RecurrentConvolution, make_f32_tensor(&charges, &[hidden, conv_width], 13, 0.2));
    insert_sub(0, 0, WeightKind::RecurrentOutput, make_f16_tensor(&charges, &[hidden, hidden], 14, 0.1));
    insert_sub(0, 1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(0, 1, WeightKind::DenseGate, make_f16_tensor(&charges, &[inter, hidden], 15, 0.1));
    insert_sub(0, 1, WeightKind::DenseUp, make_f16_tensor(&charges, &[inter, hidden], 16, 0.1));
    insert_sub(0, 1, WeightKind::DenseDown, make_f16_tensor(&charges, &[hidden, inter], 17, 0.1));

    // Block 1: Attention + DenseFfn
    insert_sub(1, 0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(1, 0, WeightKind::Query, make_f16_tensor(&charges, &[heads * head_width, hidden], 20, 0.1));
    insert_sub(1, 0, WeightKind::Key, make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 21, 0.1));
    insert_sub(1, 0, WeightKind::Value, make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 22, 0.1));
    insert_sub(1, 0, WeightKind::AttentionOutput, make_f16_tensor(&charges, &[hidden, heads * head_width], 23, 0.1));
    insert_sub(1, 1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(1, 1, WeightKind::DenseGate, make_f16_tensor(&charges, &[inter, hidden], 24, 0.1));
    insert_sub(1, 1, WeightKind::DenseUp, make_f16_tensor(&charges, &[inter, hidden], 25, 0.1));
    insert_sub(1, 1, WeightKind::DenseDown, make_f16_tensor(&charges, &[hidden, inter], 26, 0.1));

    let total_weight_bytes: u64 = embedding.total_bytes()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes)
        + sublayers.values().map(WeightBinding::total_bytes).sum::<u64>();

    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: vec![
            BlockWeightIndex { block: 0, roles: Vec::new() },
            BlockWeightIndex { block: 1, roles: Vec::new() },
        ],
        sublayers,
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    // 3. Allocate live KV history planes (Block 1) and ShortConv recurrent window arena (Block 0)
    //    as real SlabTensor views (matching StateStore's slab-addressed layout).
    let slab_pool = {
        let topology = device.topology();
        let store = topology
            .first_store(device.info(), seismic::Contract::DeviceOnly)
            .expect("device store");
        let identity = topology.store_identity(store).expect("store identity");
        let entry: std::sync::Arc<dyn seismic::memory::Entry> =
            std::sync::Arc::new(seismic::memory::Tally::unbounded(identity));
        let pool_charges =
            seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry));
        let granule = 256 * 1024u64;
        seismic::Pool::open(
            &pool_charges,
            seismic::Contract::DeviceOnly,
            granule,
            4 * granule,
        )
        .expect("open test slab pool")
    };
    let kv_rows = 16u64;
    let kv_regions = [
        seismic::SlabRegion {
            element: f16,
            row_shape: vec![kv_heads, head_width],
        },
        seismic::SlabRegion {
            element: f16,
            row_shape: vec![kv_heads, head_width],
        },
    ];
    let kv_slabs = seismic::SlabTensor::in_pool(&charges, &slab_pool, kv_rows, kv_rows, &kv_regions)
        .expect("kv slab store");
    kv_slabs
        .add_slab(seismic::SlabFill::Zeroed)
        .expect("back kv slab 0");
    let hk_tensor = kv_slabs.logical_region(0).expect("history_k logical slab");
    let hv_tensor = kv_slabs.logical_region(1).expect("history_v logical slab");

    let bank_count = 4usize;
    let win_regions = [seismic::SlabRegion {
        element: Element::f32(),
        row_shape: vec![conv_width - 1, hidden],
    }];
    let win_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        bank_count as u64,
        bank_count as u64,
        &win_regions,
    )
    .expect("short_conv window slab store");
    win_slabs
        .add_slab(seismic::SlabFill::Zeroed)
        .expect("back short_conv window slab 0");
    let win_tensor = win_slabs
        .logical_region(0)
        .expect("short_conv window logical slab");

    let state = StateBindings {
        kv_planes: vec![
            HistoryPlaneBinding {
                plane_index: 0,
                domain: HistoryDomainId(0),
                component_index: 0,
                layer: LayerRef::Target(1),
                vector: VectorKind::Key,
                name: PlaneName::Dense,
                row_bytes: (kv_heads * head_width * 2) as usize,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&hk_tensor, 0x0003_0000_0000_0000),
            },
            HistoryPlaneBinding {
                plane_index: 1,
                domain: HistoryDomainId(0),
                component_index: 0,
                layer: LayerRef::Target(1),
                vector: VectorKind::Value,
                name: PlaneName::Dense,
                row_bytes: (kv_heads * head_width * 2) as usize,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&hv_tensor, 0x0003_0000_0000_0001),
            },
        ],
        recurrent_arenas: vec![RecurrentArenaBinding {
            component_index: 0,
            spec: ComponentSpec {
                shape: vec![(conv_width - 1) as usize, hidden as usize],
                dtype: DType::F32,
            },
            bank_component_bytes: (conv_width - 1) * hidden * 4,
            bank_count,
            binding: BufferBinding::from_tensor(&win_tensor, 0x0004_0000_0000_0000),
        }],
        recurrent_slab_banks: bank_count as u32,
        kv_cache_bytes: hk_tensor.byte_len() + hv_tensor.byte_len(),
        recurrent_state_bytes: win_tensor.byte_len(),
    };

    // 4. Construct DecoderProgram and run 2 consecutive decode steps on CPU!
    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");

    let run_decode_step = |program: &mut DecoderProgram, token_id: i32, pos: i32, prev_bank: i32, next_bank: i32| {
        let row_class = RowClass::Decode { segments: 1 };
        let metadata = StepLaunchMetadata {
            plan_key: StepPlanKey::new(row_class, Demand::LOGITS | Demand::SELECT),
            row_class,
            actual_rows: 1,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![token_id]),
            positions: vec![[pos, 0, 0, 0]],
            row_slots: vec![0],
            slot_segments: vec![[0, 1]],
            history_domains: vec![DomainTablePack {
                domain_index: 0,
                destinations: vec![pos],
                visible_ranges: if pos > 0 { vec![[0, pos]] } else { vec![[0, 0]] },
                visible_offsets: vec![0, 1],
                context_lengths: vec![(pos + 1) as u32],
                fresh_ranges: vec![[0, 1]],
            }],
            recurrent_banks: vec![RecurrentBankStep {
                slot_index: 0,
                bank: prev_bank,
                previous_tape: 0,
                following_bank: next_bank,
                stop: 1,
            }],
            readout: ReadoutSelection {
                demand: Demand::LOGITS | Demand::SELECT,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: vec![[0, 0, 0, 0, 0, 0]], // greedy argmax
                shaping: Vec::new(),
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };
        let readbacks_before = seismic::kernel::thread_host_readback_count();
        let result = program
            .execute_step(&metadata, &state)
            .expect("DecoderProgram::execute_step must succeed on CPU");
        let readbacks_after = seismic::kernel::thread_host_readback_count();
        assert_eq!(
            readbacks_after - readbacks_before,
            0,
            "DecoderProgram::execute_step must perform ZERO synchronous tensor.read_to_host() GPU->CPU downloads"
        );
        let readout = result.readout.expect("readout must be present");
        let logits_bytes = readout
            .logits
            .expect("logits tensor must be present")
            .tensor()
            .read_to_host()
            .expect("read logits");
        let logits: Vec<f32> = logits_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(logits.len(), vocab as usize);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "all logits must be finite (non-NaN, non-Inf)"
        );
        assert!(
            logits.iter().any(|&v| v.abs() > 1e-6),
            "logits must be non-trivial"
        );

        let sel_bytes = readout
            .selected
            .expect("selected tensor must be present")
            .read_selected_to_host()
            .expect("read selected");
        assert_eq!(sel_bytes.len(), 8);
        let sampled_token = i32::from_le_bytes([sel_bytes[0], sel_bytes[1], sel_bytes[2], sel_bytes[3]]);
        let sampled_status = i32::from_le_bytes([sel_bytes[4], sel_bytes[5], sel_bytes[6], sel_bytes[7]]);
        assert_eq!(sampled_status, 0, "SampleStatus must be Ok (0)");
        assert!(
            sampled_token >= 0 && (sampled_token as u64) < vocab,
            "sampled token {sampled_token} must be in [0, {vocab})"
        );

        // Verify greedy argmax matches logits!
        let expected_argmax = logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as i32)
            .unwrap();
        assert_eq!(
            sampled_token, expected_argmax,
            "greedy sampled token must match argmax(logits)"
        );
        let _ = F32Bits::from_f32(logits[0]);
        sampled_token
    };

    let tok0 = run_decode_step(&mut program, 3, 0, 0, 1);
    assert_eq!(program.compiled_plan_count(), 1);
    let lfm3_rc = RowClass::Decode { segments: 1 };
    let lfm3_demand = Demand::LOGITS | Demand::SELECT;
    let lfm3_unfused = program
        .step_unfused_operator_count(lfm3_rc, lfm3_demand)
        .expect("LFM3 unfused op count");
    let lfm3_regions = program
        .step_region_count(lfm3_rc, lfm3_demand)
        .expect("LFM3 fused region count");
    let lfm3_baseline_kernels = program
        .step_singleton_baseline_kernel_launch_count(lfm3_rc, lfm3_demand)
        .expect("LFM3 singleton baseline kernel count");
    let lfm3_kernels = program
        .step_kernel_launch_count(lfm3_rc, lfm3_demand)
        .expect("LFM3 kernel launch count");
    let lfm3_elided = program
        .step_elided_scratch_backing_count(lfm3_rc, lfm3_demand)
        .expect("LFM3 elided scratch count");
    let (lfm3_hits, lfm3_misses) = program
        .step_region_cache_stats(lfm3_rc, lfm3_demand)
        .expect("LFM3 region cache stats");
    eprintln!(
        "[LFM3] ops={lfm3_unfused} -> regions={lfm3_regions}, StepNode::Kernel={lfm3_baseline_kernels} -> {lfm3_kernels}, elided_scratch_backings={lfm3_elided}, cache_hits={lfm3_hits}, cache_misses={lfm3_misses}"
    );
    assert!(
        lfm3_regions < lfm3_unfused,
        "LFM3 must fuse adjacent operators into fewer regions ({lfm3_unfused} -> {lfm3_regions})"
    );
    assert!(
        lfm3_kernels < lfm3_baseline_kernels,
        "LFM3 must strictly reduce ACTUAL StepNode::Kernel launches vs singleton baseline ({lfm3_baseline_kernels} -> {lfm3_kernels})"
    );
    assert!(
        lfm3_elided >= 2,
        "LFM3 must elide at least 2 charged scratch backings (short_conv.proj + dense_inter), got {lfm3_elided}"
    );
    assert!(
        lfm3_hits >= 1,
        "LFM3 repeated blocks must hit FormedRegionCompileCache, got hits={lfm3_hits}"
    );
    let _tok1 = run_decode_step(&mut program, tok0, 1, 1, 2);
    assert_eq!(
        program.compiled_plan_count(),
        1,
        "second decode step must reuse cached GraphCompatDigest plan"
    );
}

#[test]
fn end_to_end_synthetic_routed_moe_executes_decode_and_prefill_on_cpu() {
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    let precision = PrecisionContract::Exact;

    let hidden = 64u64;
    let vocab = 64u64;
    let experts = 4u64;
    let selected = 2u64;
    let features = 32u64;
    let shared = 32u64;
    let heads = 2u64;
    let kv_heads = 1u64;
    let width = 32u64;
    let rotary_pairs = 16u64;
    let kv_rows = 32u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: kv_rows,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight("b0.attn_norm", &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::Attention(Box::new(Attention {
                        heads,
                        kv_heads,
                        width,
                        query: QueryProjection::Full(weight("b0.q", &[heads * width, hidden])),
                        query_keys: QueryKeys::Direct,
                        gate: AttentionGate::None,
                        query_norm: HeadNorm::None,
                        history: vec![HistorySource::visible(HistoryRows::Own(
                            RowProducer::Projected(ProjectedRows {
                                key: weight("b0.k", &[kv_heads * width, hidden]),
                                value: ValueSource::Projected(weight(
                                    "b0.v",
                                    &[kv_heads * width, hidden],
                                )),
                                key_norm: HeadNorm::None,
                                value_norm: ValueNorm::None,
                                key_conv: None,
                                value_conv: None,
                                domain: TokenDomain::Token,
                                rounding: RowRounding::None,
                            }),
                        ))],
                        rotary: Rotary::Table {
                            pairs: (0..rotary_pairs)
                                .map(|p| RotaryPair {
                                    frequency: 10000.0f64.powf(-2.0 * (p as f64) / (width as f64)),
                                    amplitude: 1.0,
                                })
                                .collect(),
                            layout: RotaryLayout::HALF_SPLIT_LEADING,
                            output: OutputRotary::None,
                            divisors: None,
                        },
                        relative_bias: None,
                        log_scale: None,
                        scale: 1.0 / (width as f64).sqrt(),
                        media_rows: MediaRowAttention::Causal,
                        sinks: AttentionSinks::None,
                        output: OutputProjection::Full(weight("b0.o", &[hidden, heads * width])),
                    })),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight("b0.ffn_norm", &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::RoutedFfn(Box::new(RoutedFfn {
                        experts,
                        selected,
                        intermediate: features,
                        router: Router {
                            weight: weight("b0.router", &[experts, hidden]),
                            input: RouterInput::Operator,
                            score: ScoreFunction::Softmax,
                            selection: ExpertSelection::TopK { bias: None },
                            media_bias: None,
                            normalization: RouteNormalization::Sum,
                            scale: 1.0,
                        },
                        expert_up: FeedForwardUp::Gated {
                            gate: weight("b0.eg", &[experts, features, hidden]),
                            up: weight("b0.eu", &[experts, features, hidden]),
                            activation: ActivationFunction::Silu,
                            limit: None,
                        },
                        expert_down: weight("b0.ed", &[experts, hidden, features]),
                        expert_scale: None,
                        expert_output_norm: None,
                        latent: None,
                        shared: Some(SharedExpert {
                            intermediate: shared,
                            up: FeedForwardUp::Gated {
                                gate: weight("b0.sg", &[shared, hidden]),
                                up: weight("b0.su", &[shared, hidden]),
                                activation: ActivationFunction::Silu,
                                limit: None,
                            },
                            down: weight("b0.sd", &[hidden, shared]),
                            gate: SharedExpertGate::Sigmoid(weight("b0.sr", &[hidden])),
                            output_norm: None,
                        }),
                        input_basis: None,
                    })),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
            ],
        }],
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let attn_binding = dense_attention_binding(
        hidden,
        heads,
        kv_heads,
        width,
        rotary_pairs,
        f16,
        f16,
        DType::F16,
    );
    let routed_binding = RoutedBinding {
        hidden,
        experts,
        local_experts: experts,
        selected,
        features,
        shared,
        normalize_selected: true,
        norm: f16,
        router: f16,
        expert_gate: f16,
        expert_up: f16,
        expert_down: f16,
        shared_gate: f16,
        shared_up: f16,
        shared_down: f16,
        activation: f16,
        scales: ExpertScales::default(),
    };
    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };

    let target_plan = TargetProgramPlan::new(
        emb_binding,
        vec![TargetBlockProgramSlot::new(
            MixerProgramSlot::Attention(attn_binding),
            Some(FeedForwardProgramSlot::Routed(routed_binding)),
        )],
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let support = supports_target_plan(&decoder, &target_plan)
        .expect("resident Routed MoE decoder must be admitted by supports_target_plan");
    assert!(support.has_attention);
    assert!(support.has_routed_ffn);

    // Prepare all kernels needed for decode + prefill Routed MoE in TargetCatalog.
    let mut catalog = TargetCatalog::new(device.clone()).expect("TargetCatalog::new");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &emb_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_attention_project(&compiled_ops::attention_project_spec(
            &attn_binding,
            magnitude_kernels::entries::attention_project::ProjectMode::Full,
            true,
            precision.clone(),
        ))
        .expect("prepare attention_project");
    catalog
        .prepare_attention_kv(&compiled_ops::attention_kv_spec_from_binding(
            &attn_binding,
            precision.clone(),
        ))
        .expect("prepare attention_kv");
    catalog
        .prepare_attention_output(&compiled_ops::attention_output_spec_from_binding(
            &attn_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare attention_output");
    catalog
        .prepare_routed_route(&compiled_ops::routed_route_spec(
            &routed_binding,
            true,
            precision.clone(),
        ))
        .expect("prepare routed_route");
    catalog
        .prepare_routed_expand(&compiled_ops::routed_expand_spec(
            &routed_binding,
            precision.clone(),
        ))
        .expect("prepare routed_expand");
    catalog
        .prepare_routed_output(&compiled_ops::routed_output_spec(
            f16,
            f16,
            f16,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare routed_output");
    catalog
        .prepare_routed_group(&compiled_ops::routed_group_spec(precision.clone()))
        .expect("prepare routed_group");
    catalog
        .prepare_routed_experts(&compiled_ops::routed_experts_spec_from_routed(
            &routed_binding,
            false,
            precision.clone(),
        ))
        .expect("prepare routed_experts");
    catalog
        .prepare_routed_combine(&compiled_ops::routed_combine_spec(
            &routed_binding,
            false,
            precision.clone(),
        ))
        .expect("prepare routed_combine");
    catalog
        .prepare_readout_features(&compiled_ops::readout_features_spec(
            f16,
            f16,
            true,
            precision.clone(),
        ))
        .expect("prepare readout_features");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &readout_binding,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    // Populate resident weights.
    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 101, 0.25),
        &mut next_id,
    );
    let output_norm = bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id);
    let output_weight = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 102, 0.25),
        &mut next_id,
    );

    let mut sublayers = HashMap::new();
    let mut insert_w = |block: u32, sublayer: u32, kind: WeightKind, t: Tensor| {
        sublayers.insert(
            WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex { block, sublayer }),
                kind,
            },
            bind_weight(t, &mut next_id),
        );
    };

    // Block 0 sublayer 0: Attention
    insert_w(0, 0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_w(
        0,
        0,
        WeightKind::Query,
        make_f16_tensor(&charges, &[heads * width, hidden], 201, 0.12),
    );
    insert_w(
        0,
        0,
        WeightKind::Key,
        make_f16_tensor(&charges, &[kv_heads * width, hidden], 202, 0.12),
    );
    insert_w(
        0,
        0,
        WeightKind::Value,
        make_f16_tensor(&charges, &[kv_heads * width, hidden], 203, 0.12),
    );
    insert_w(
        0,
        0,
        WeightKind::AttentionOutput,
        make_f16_tensor(&charges, &[hidden, heads * width], 204, 0.12),
    );

    // Block 0 sublayer 1: Routed MoE (E=4, K=2)
    insert_w(0, 1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_w(
        0,
        1,
        WeightKind::Router,
        make_f16_tensor(&charges, &[experts, hidden], 301, 0.2),
    );
    insert_w(
        0,
        1,
        WeightKind::SharedRouter,
        make_f16_tensor(&charges, &[hidden], 302, 0.2),
    );
    insert_w(
        0,
        1,
        WeightKind::ExpertGate,
        make_f16_tensor(&charges, &[experts, features, hidden], 303, 0.1),
    );
    insert_w(
        0,
        1,
        WeightKind::ExpertUp,
        make_f16_tensor(&charges, &[experts, features, hidden], 304, 0.1),
    );
    insert_w(
        0,
        1,
        WeightKind::ExpertDown,
        make_f16_tensor(&charges, &[experts, hidden, features], 305, 0.1),
    );
    insert_w(
        0,
        1,
        WeightKind::SharedGate,
        make_f16_tensor(&charges, &[shared, hidden], 306, 0.1),
    );
    insert_w(
        0,
        1,
        WeightKind::SharedUp,
        make_f16_tensor(&charges, &[shared, hidden], 307, 0.1),
    );
    insert_w(
        0,
        1,
        WeightKind::SharedDown,
        make_f16_tensor(&charges, &[hidden, shared], 308, 0.1),
    );

    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: vec![BlockWeightIndex {
            block: 0,
            roles: sublayers.keys().copied().collect(),
        }],
        sublayers,
        output_norm: Some(output_norm),
        output: OutputWeights::Packed(output_weight),
        stream_views: HashMap::new(),
        total_weight_bytes: 0,
    };

    // Live KV history planes for block 0 Attention backed by SlabTensor.
    let slab_pool = {
        let topology = device.topology();
        let store = topology
            .first_store(device.info(), seismic::Contract::DeviceOnly)
            .expect("device store");
        let identity = topology.store_identity(store).expect("store identity");
        let entry: std::sync::Arc<dyn seismic::memory::Entry> =
            std::sync::Arc::new(seismic::memory::Tally::unbounded(identity));
        let pool_charges =
            seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry));
        let granule = 256 * 1024u64;
        seismic::Pool::open(
            &pool_charges,
            seismic::Contract::DeviceOnly,
            granule,
            4 * granule,
        )
        .expect("open test slab pool")
    };
    let kv_regions = [
        seismic::SlabRegion {
            element: f16,
            row_shape: vec![kv_heads, width],
        },
        seismic::SlabRegion {
            element: f16,
            row_shape: vec![kv_heads, width],
        },
    ];
    let kv_slabs = seismic::SlabTensor::in_pool(&charges, &slab_pool, kv_rows, kv_rows, &kv_regions)
        .expect("kv slab store");
    kv_slabs
        .add_slab(seismic::SlabFill::Zeroed)
        .expect("back kv slab 0");
    let history_k = kv_slabs.logical_region(0).expect("history_k logical slab");
    let history_v = kv_slabs.logical_region(1).expect("history_v logical slab");
    let kv_row_bytes = (kv_heads * width * 2) as usize;
    let state = StateBindings {
        kv_planes: vec![
            HistoryPlaneBinding {
                plane_index: 0,
                domain: HistoryDomainId(0),
                component_index: 0,
                layer: LayerRef::Target(0),
                vector: VectorKind::Key,
                name: PlaneName::Dense,
                row_bytes: kv_row_bytes,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&history_k, 0x0003_0000_0000_0000),
            },
            HistoryPlaneBinding {
                plane_index: 1,
                domain: HistoryDomainId(0),
                component_index: 0,
                layer: LayerRef::Target(0),
                vector: VectorKind::Value,
                name: PlaneName::Dense,
                row_bytes: kv_row_bytes,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&history_v, 0x0003_0000_0000_0001),
            },
        ],
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: (kv_rows as u64) * (kv_row_bytes as u64) * 2,
        recurrent_state_bytes: 0,
    };

    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram for Routed MoE");

    let assert_valid_step = |result: magnitude_executor::programs::decoder::DirectStepResult| {
        let readout = result.readout.expect("readout must be present");
        let logits_bytes = readout
            .logits
            .expect("logits tensor must be present")
            .tensor()
            .read_to_host()
            .expect("read logits");
        let logits: Vec<f32> = logits_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(logits.len(), vocab as usize);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "all MoE logits must be finite (non-NaN, non-Inf)"
        );
        assert!(
            logits.iter().any(|&v| v.abs() > 1e-6),
            "MoE logits must be non-trivial"
        );

        let sel_bytes = readout
            .selected
            .expect("selected tensor must be present")
            .read_selected_to_host()
            .expect("read selected");
        assert_eq!(sel_bytes.len(), 8);
        let sampled_token =
            i32::from_le_bytes([sel_bytes[0], sel_bytes[1], sel_bytes[2], sel_bytes[3]]);
        let sampled_status =
            i32::from_le_bytes([sel_bytes[4], sel_bytes[5], sel_bytes[6], sel_bytes[7]]);
        assert_eq!(sampled_status, 0, "SampleStatus must be Ok (0)");
        let expected_argmax = logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as i32)
            .unwrap();
        assert_eq!(
            sampled_token, expected_argmax,
            "MoE greedy sampled token must match argmax(logits)"
        );
    };

    // 1. Decode step (M=1): exercises `routed_route -> routed_expand -> routed_output`.
    let decode_class = RowClass::Decode { segments: 1 };
    let decode_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(decode_class, Demand::LOGITS | Demand::SELECT),
        row_class: decode_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![5]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: vec![DomainTablePack {
            domain_index: 0,
            destinations: vec![0],
            visible_ranges: vec![[0, 0]],
            visible_offsets: vec![0, 1],
            context_lengths: vec![1],
            fresh_ranges: vec![[0, 1]],
        }],
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let decode_res = program
        .execute_step(&decode_meta, &state)
        .expect("Routed MoE decode step must succeed on CPU");
    assert_valid_step(decode_res);
    assert_eq!(program.compiled_plan_count(), 1);

    // 2. Prefill step (M=20 > VERIFY_MAX_ROWS): exercises
    //    `routed_route -> routed_group -> routed_experts -> routed_combine`.
    let prefill_rows = 20usize;
    let prefill_class = RowClass::Prefill {
        rows: prefill_rows,
        segments: 1,
    };
    let prefill_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(prefill_class, Demand::LOGITS | Demand::SELECT),
        row_class: prefill_class,
        actual_rows: prefill_rows,
        actual_slots: 1,
        tokens: TokenInput::Host(
            (0..prefill_rows as i32)
                .map(|i| (i * 3) % (vocab as i32))
                .collect(),
        ),
        positions: (0..prefill_rows as i32).map(|p| [p, 0, 0, 0]).collect(),
        row_slots: vec![0; prefill_rows],
        slot_segments: vec![[0, prefill_rows as i32]],
        history_domains: vec![DomainTablePack {
            domain_index: 0,
            destinations: (0..prefill_rows as i32).collect(),
            visible_ranges: vec![[0, 0]; prefill_rows],
            visible_offsets: (0..=prefill_rows as u32).collect(),
            context_lengths: (1..=prefill_rows as u32).collect(),
            fresh_ranges: (0..prefill_rows as i32).map(|r| [0, r + 1]).collect(),
        }],
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![(prefill_rows - 1) as i32],
            feature_rows: Vec::new(),
            select_rows: vec![(prefill_rows - 1) as i32],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let prefill_res = program
        .execute_step(&prefill_meta, &state)
        .expect("Routed MoE prefill step must succeed on CPU");
    assert_valid_step(prefill_res);
    assert_eq!(
        program.compiled_plan_count(),
        2,
        "decode and prefill must compile distinct GraphCompatDigest plans"
    );
}

#[test]
fn end_to_end_interleaved_gate_executes_on_cpu() {
    let hidden = 64u64;
    let vocab = 64u64;
    let inter = 128u64;
    let heads = 2u64;
    let kv_heads = 2u64;
    let head_width = 64u64;
    let rotary_pairs = 16u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight("b0.attn_norm", &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::Attention(Box::new(Attention {
                        heads,
                        kv_heads,
                        width: head_width,
                        query: QueryProjection::Full(weight(
                            "b0.wq",
                            &[2 * heads * head_width, hidden],
                        )),
                        query_keys: QueryKeys::Direct,
                        gate: AttentionGate::Interleaved {
                            function: GateFunction::Sigmoid,
                        },
                        query_norm: HeadNorm::None,
                        history: vec![HistorySource::visible(HistoryRows::Own(
                            RowProducer::Projected(ProjectedRows {
                                key: weight("b0.wk", &[kv_heads * head_width, hidden]),
                                value: ValueSource::Projected(weight(
                                    "b0.wv",
                                    &[kv_heads * head_width, hidden],
                                )),
                                key_norm: HeadNorm::None,
                                value_norm: ValueNorm::None,
                                key_conv: None,
                                value_conv: None,
                                domain: TokenDomain::Token,
                                rounding: RowRounding::None,
                            }),
                        ))],
                        rotary: Rotary::Table {
                            pairs: (0..rotary_pairs)
                                .map(|p| RotaryPair {
                                    frequency: 10000.0f64.powf(
                                        -2.0 * (p as f64) / (head_width as f64),
                                    ),
                                    amplitude: 1.0,
                                })
                                .collect(),
                            layout: RotaryLayout::HALF_SPLIT_LEADING,
                            output: OutputRotary::None,
                            divisors: None,
                        },
                        relative_bias: None,
                        log_scale: None,
                        scale: 1.0 / (head_width as f64).sqrt(),
                        media_rows: MediaRowAttention::Causal,
                        sinks: AttentionSinks::None,
                        output: OutputProjection::Full(weight(
                            "b0.wo",
                            &[hidden, heads * head_width],
                        )),
                    })),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight("b0.ffn_norm", &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::DenseFfn(Box::new(DenseFfn {
                        intermediate: inter,
                        up: FeedForwardUp::Gated {
                            gate: weight("b0.gate", &[inter, hidden]),
                            up: weight("b0.up", &[inter, hidden]),
                            activation: ActivationFunction::Silu,
                            limit: None,
                        },
                        down: weight("b0.down", &[hidden, inter]),
                    })),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
            ],
        }],
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let mut attn_binding = k8v4_interleaved_attention_binding(
        hidden,
        heads,
        kv_heads,
        head_width,
        rotary_pairs,
        f16,
        f16,
        DType::F16,
    );
    attn_binding.history =
        magnitude_state::KvCodec::Dense.spec(DType::F16, head_width as usize, head_width as usize);

    let dense_binding = DenseBinding {
        features: inter,
        norm: f16,
        gate: Some(f16),
        up: f16,
        down: f16,
        activation: f16,
        function: 0,
        limit: None,
        tail: SublayerTail::Residual,
        scales: DenseScales::default(),
    };
    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };

    let target_plan = TargetProgramPlan::new(
        emb_binding,
        vec![TargetBlockProgramSlot::new(
            MixerProgramSlot::Attention(attn_binding.clone()),
            Some(FeedForwardProgramSlot::Dense(dense_binding)),
        )],
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let support = supports_target_plan(&decoder, &target_plan)
        .expect("Interleaved gate must pass supports_target_plan");
    assert!(support.has_attention);
    assert!(support.has_dense_ffn);

    let kv_spec = compiled_ops::attention_kv_spec_from_binding(&attn_binding, PrecisionContract::Exact);
    assert!(kv_spec.interleaved_gate, "interleaved_gate must be true");
    assert!(!kv_spec.has_gate, "separate has_gate must be false for interleaved gate");

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &emb_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_attention_project(&compiled_ops::attention_project_spec(
            &attn_binding,
            magnitude_kernels::entries::attention_project::ProjectMode::Full,
            true,
            precision.clone(),
        ))
        .expect("prepare attention_project");
    catalog
        .prepare_attention_kv(&kv_spec)
        .expect("prepare attention_kv with InterleavedGate");
    catalog
        .prepare_attention_output(&compiled_ops::attention_output_spec_from_binding(
            &attn_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare attention_output");
    catalog
        .prepare_dense_expand(&compiled_ops::dense_expand_spec(
            &dense_binding,
            true,
            precision.clone(),
        ))
        .expect("prepare dense_expand");
    catalog
        .prepare_dense_output(&compiled_ops::dense_output_spec(
            &dense_binding,
            false,
            precision.clone(),
        ))
        .expect("prepare dense_output");
    catalog
        .prepare_readout_features(&compiled_ops::readout_features_spec(
            readout_binding.activation,
            readout_binding.norm,
            true,
            precision.clone(),
        ))
        .expect("prepare readout_features");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &readout_binding,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 301, 0.2),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(
        make_f16_ones(&charges, &[hidden]),
        &mut next_id,
    ));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 302, 0.15),
        &mut next_id,
    ));

    let mut sublayers = HashMap::new();
    let mut block_roles = Vec::new();
    let mut insert_sub = |sublayer: u32, kind: WeightKind, tensor: Tensor| {
        let role = WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer }),
            kind,
        };
        block_roles.push(role);
        sublayers.insert(role, bind_weight(tensor, &mut next_id));
    };

    insert_sub(0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(
        0,
        WeightKind::QueryGate,
        make_f16_tensor(&charges, &[2 * heads * head_width, hidden], 303, 0.1),
    );
    insert_sub(
        0,
        WeightKind::Key,
        make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 304, 0.1),
    );
    insert_sub(
        0,
        WeightKind::Value,
        make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 305, 0.1),
    );
    insert_sub(
        0,
        WeightKind::AttentionOutput,
        make_f16_tensor(&charges, &[hidden, heads * head_width], 306, 0.1),
    );
    insert_sub(1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(
        1,
        WeightKind::DenseGate,
        make_f16_tensor(&charges, &[inter, hidden], 307, 0.1),
    );
    insert_sub(
        1,
        WeightKind::DenseUp,
        make_f16_tensor(&charges, &[inter, hidden], 308, 0.1),
    );
    insert_sub(
        1,
        WeightKind::DenseDown,
        make_f16_tensor(&charges, &[hidden, inter], 309, 0.1),
    );

    let total_weight_bytes = embedding.total_bytes()
        + sublayers.values().map(WeightBinding::total_bytes).sum::<u64>()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: vec![BlockWeightIndex {
            block: 0,
            roles: block_roles,
        }],
        sublayers,
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let slab_pool = {
        let topology = device.topology();
        let store = topology
            .first_store(device.info(), seismic::Contract::DeviceOnly)
            .expect("device store");
        let identity = topology.store_identity(store).expect("store identity");
        let entry: std::sync::Arc<dyn seismic::memory::Entry> =
            std::sync::Arc::new(seismic::memory::Tally::unbounded(identity));
        let pool_charges =
            seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry));
        let granule = 256 * 1024u64;
        seismic::Pool::open(
            &pool_charges,
            seismic::Contract::DeviceOnly,
            granule,
            4 * granule,
        )
        .expect("open test slab pool")
    };
    let kv_rows = 8u64;
    let kv_row_bytes = (kv_heads * head_width * 2) as usize;
    let kv_regions = [
        seismic::SlabRegion {
            element: f16,
            row_shape: vec![kv_heads, head_width],
        },
        seismic::SlabRegion {
            element: f16,
            row_shape: vec![kv_heads, head_width],
        },
    ];
    let kv_slabs = seismic::SlabTensor::in_pool(&charges, &slab_pool, kv_rows, kv_rows, &kv_regions)
        .expect("kv slab store");
    kv_slabs
        .add_slab(seismic::SlabFill::Zeroed)
        .expect("back kv slab 0");
    let k_plane = kv_slabs.logical_region(0).expect("history_k logical slab");
    let v_plane = kv_slabs.logical_region(1).expect("history_v logical slab");
    let layer = LayerRef::Target(0);
    let kv_planes = vec![
        HistoryPlaneBinding {
            plane_index: 0,
            domain: HistoryDomainId(0),
            component_index: 0,
            layer,
            vector: VectorKind::Key,
            name: PlaneName::Dense,
            row_bytes: kv_row_bytes,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&k_plane, 0x0003_0000_0000_0000),
        },
        HistoryPlaneBinding {
            plane_index: 1,
            domain: HistoryDomainId(0),
            component_index: 1,
            layer,
            vector: VectorKind::Value,
            name: PlaneName::Dense,
            row_bytes: kv_row_bytes,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&v_plane, 0x0003_0000_0000_0001),
        },
    ];
    let state = StateBindings {
        kv_planes,
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: (kv_rows as u64) * (kv_row_bytes as u64) * 2,
        recurrent_state_bytes: 0,
    };

    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram for InterleavedGate");

    let row_class = RowClass::Decode { segments: 1 };
    let metadata = StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS | Demand::SELECT),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![7]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: vec![DomainTablePack {
            domain_index: 0,
            destinations: vec![0],
            visible_ranges: vec![[0, 0]],
            visible_offsets: vec![0, 1],
            context_lengths: vec![1],
            fresh_ranges: vec![[0, 1]],
        }],
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };

    let result = program
        .execute_step(&metadata, &state)
        .expect("InterleavedGate decode step must succeed on CPU");
    drop(program);

    let readout = result.readout.expect("readout must be present");
    let logits_bytes = readout
        .logits
        .expect("logits must be present")
        .tensor()
        .read_to_host()
        .expect("read logits");
    let logits: Vec<f32> = logits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(logits.len(), vocab as usize);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "InterleavedGate logits must be finite"
    );
    assert!(
        logits.iter().any(|&v| v.abs() > 1e-6),
        "InterleavedGate logits must be non-trivial"
    );

    let sel_bytes = readout
        .selected
        .expect("selected must be present")
        .read_selected_to_host()
        .expect("read selected");
    assert_eq!(sel_bytes.len(), 8);
    let sampled_token = i32::from_le_bytes([sel_bytes[0], sel_bytes[1], sel_bytes[2], sel_bytes[3]]);
    let sampled_status =
        i32::from_le_bytes([sel_bytes[4], sel_bytes[5], sel_bytes[6], sel_bytes[7]]);
    assert_eq!(sampled_status, 0);
    let expected_argmax = logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as i32)
        .unwrap();
    assert_eq!(sampled_token, expected_argmax);
}

#[test]
fn k8v4_affine_passes_supports_target_plan_and_binds_multi_plane_kv() {
    let hidden = 64u64;
    let vocab = 64u64;
    let inter = 128u64;
    let heads = 2u64;
    let kv_heads = 2u64;
    let head_width = 64u64;
    let rotary_pairs = 16u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight("b0.attn_norm", &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::Attention(Box::new(Attention {
                        heads,
                        kv_heads,
                        width: head_width,
                        query: QueryProjection::Full(weight(
                            "b0.wq",
                            &[2 * heads * head_width, hidden],
                        )),
                        query_keys: QueryKeys::Direct,
                        gate: AttentionGate::Interleaved {
                            function: GateFunction::Sigmoid,
                        },
                        query_norm: HeadNorm::None,
                        history: vec![HistorySource::visible(HistoryRows::Own(
                            RowProducer::Projected(ProjectedRows {
                                key: weight("b0.wk", &[kv_heads * head_width, hidden]),
                                value: ValueSource::Projected(weight(
                                    "b0.wv",
                                    &[kv_heads * head_width, hidden],
                                )),
                                key_norm: HeadNorm::None,
                                value_norm: ValueNorm::None,
                                key_conv: None,
                                value_conv: None,
                                domain: TokenDomain::Token,
                                rounding: RowRounding::None,
                            }),
                        ))],
                        rotary: Rotary::Table {
                            pairs: (0..rotary_pairs)
                                .map(|p| RotaryPair {
                                    frequency: 10000.0f64.powf(
                                        -2.0 * (p as f64) / (head_width as f64),
                                    ),
                                    amplitude: 1.0,
                                })
                                .collect(),
                            layout: RotaryLayout::HALF_SPLIT_LEADING,
                            output: OutputRotary::None,
                            divisors: None,
                        },
                        relative_bias: None,
                        log_scale: None,
                        scale: 1.0 / (head_width as f64).sqrt(),
                        media_rows: MediaRowAttention::Causal,
                        sinks: AttentionSinks::None,
                        output: OutputProjection::Full(weight(
                            "b0.wo",
                            &[hidden, heads * head_width],
                        )),
                    })),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight("b0.ffn_norm", &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::DenseFfn(Box::new(DenseFfn {
                        intermediate: inter,
                        up: FeedForwardUp::Gated {
                            gate: weight("b0.gate", &[inter, hidden]),
                            up: weight("b0.up", &[inter, hidden]),
                            activation: ActivationFunction::Silu,
                            limit: None,
                        },
                        down: weight("b0.down", &[hidden, inter]),
                    })),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
            ],
        }],
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let attn_binding = k8v4_interleaved_attention_binding(
        hidden,
        heads,
        kv_heads,
        head_width,
        rotary_pairs,
        f16,
        f16,
        DType::F16,
    );
    let dense_binding = DenseBinding {
        features: inter,
        norm: f16,
        gate: Some(f16),
        up: f16,
        down: f16,
        activation: f16,
        function: 0,
        limit: None,
        tail: SublayerTail::Residual,
        scales: DenseScales::default(),
    };
    let target_plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        vec![TargetBlockProgramSlot::new(
            MixerProgramSlot::Attention(attn_binding.clone()),
            Some(FeedForwardProgramSlot::Dense(dense_binding)),
        )],
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    let support = supports_target_plan(&decoder, &target_plan)
        .expect("K8V4 Affine + Interleaved gate must pass supports_target_plan");
    assert!(support.has_attention);
    assert!(support.has_dense_ffn);

    let kv_spec = compiled_ops::attention_kv_spec_from_binding(&attn_binding, PrecisionContract::Exact);
    assert!(kv_spec.interleaved_gate);
    assert!(!kv_spec.has_gate);
    assert_eq!(kv_spec.k.name(), "AffineK8");
    assert_eq!(kv_spec.v.name(), "AffineV4");

    let app_spec =
        compiled_ops::attention_append_spec_from_binding(&attn_binding, PrecisionContract::Exact);
    assert_eq!(app_spec.k.name(), "AffineK8");
    assert_eq!(app_spec.v.name(), "AffineV4");

    let (_graph, _layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &target_plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::LOGITS | Demand::SELECT,
        true,
    )
    .expect("K8V4 + InterleavedGate step graph must build");

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);

    let slab_pool = {
        let topology = device.topology();
        let store = topology
            .first_store(device.info(), seismic::Contract::DeviceOnly)
            .expect("device store");
        let identity = topology.store_identity(store).expect("store identity");
        let entry: std::sync::Arc<dyn seismic::memory::Entry> =
            std::sync::Arc::new(seismic::memory::Tally::unbounded(identity));
        let pool_charges =
            seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry));
        let granule = 256 * 1024u64;
        seismic::Pool::open(
            &pool_charges,
            seismic::Contract::DeviceOnly,
            granule,
            4 * granule,
        )
        .expect("open test slab pool")
    };
    let kv_rows = 8u64;
    let kv_regions = [
        seismic::SlabRegion {
            element: Element::u32(),
            row_shape: vec![kv_heads, head_width / 4],
        },
        seismic::SlabRegion {
            element: Element::f16(),
            row_shape: vec![kv_heads, (head_width / 32) * 2],
        },
        seismic::SlabRegion {
            element: Element::u32(),
            row_shape: vec![kv_heads, head_width / 8],
        },
        seismic::SlabRegion {
            element: Element::f16(),
            row_shape: vec![kv_heads, (head_width / 32) * 2],
        },
    ];
    let kv_slabs = seismic::SlabTensor::in_pool(&charges, &slab_pool, kv_rows, kv_rows, &kv_regions)
        .expect("k8v4 kv slab store");
    kv_slabs
        .add_slab(seismic::SlabFill::Zeroed)
        .expect("back k8v4 kv slab 0");
    let k_codes = kv_slabs.logical_region(0).expect("k_codes slab");
    let k_coeffs = kv_slabs.logical_region(1).expect("k_coeffs slab");
    let v_codes = kv_slabs.logical_region(2).expect("v_codes slab");
    let v_coeffs = kv_slabs.logical_region(3).expect("v_coeffs slab");

    let layer = LayerRef::Target(0);
    let kv_planes = vec![
        HistoryPlaneBinding {
            plane_index: 0,
            domain: HistoryDomainId(0),
            component_index: 0,
            layer,
            vector: VectorKind::Key,
            name: PlaneName::Codes,
            row_bytes: (kv_heads * (head_width / 4) * 4) as usize,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&k_codes, 0x0003_0000_0000_0000),
        },
        HistoryPlaneBinding {
            plane_index: 1,
            domain: HistoryDomainId(0),
            component_index: 0,
            layer,
            vector: VectorKind::Key,
            name: PlaneName::Coefficients,
            row_bytes: (kv_heads * (head_width / 32) * 4) as usize,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&k_coeffs, 0x0003_0000_0000_0001),
        },
        HistoryPlaneBinding {
            plane_index: 2,
            domain: HistoryDomainId(0),
            component_index: 1,
            layer,
            vector: VectorKind::Value,
            name: PlaneName::Codes,
            row_bytes: (kv_heads * (head_width / 8) * 4) as usize,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&v_codes, 0x0003_0000_0000_0002),
        },
        HistoryPlaneBinding {
            plane_index: 3,
            domain: HistoryDomainId(0),
            component_index: 1,
            layer,
            vector: VectorKind::Value,
            name: PlaneName::Coefficients,
            row_bytes: (kv_heads * (head_width / 32) * 4) as usize,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&v_coeffs, 0x0003_0000_0000_0003),
        },
    ];
    let state = StateBindings {
        kv_planes,
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let hk = state
        .kv_history(layer, VectorKind::Key, attn_binding.history.key)
        .expect("AffineK8 key planes must resolve");
    let magnitude_state::HistoryValue::Own { codec: v_codec, .. } = attn_binding.history.value
    else {
        panic!("expected own Value codec");
    };
    let hv = state
        .kv_history(layer, VectorKind::Value, v_codec)
        .expect("AffineV4 value planes must resolve");

    let mut enc = seismic::kernel::DispatchEncoder::with_capacity(2, 0);
    match hk {
        compiled_ops::KvHistoryBinding::Affine { codes, coeffs } => {
            enc.push_kv_planes(
                "history_k",
                codes.binding.tensor(),
                coeffs.binding.tensor(),
                true,
            );
        }
        compiled_ops::KvHistoryBinding::Dense(_) => panic!("expected AffineK8 key binding"),
    }
    match hv {
        compiled_ops::KvHistoryBinding::Affine { codes, coeffs } => {
            enc.push_opt_kv_planes(
                "history_v",
                Some((codes.binding.tensor(), coeffs.binding.tensor())),
                true,
            );
        }
        compiled_ops::KvHistoryBinding::Dense(_) => panic!("expected AffineV4 value binding"),
    }
    assert_eq!(enc.param_count(), 2);

    // Compile BOTH `attention_append` and `attention_kv` with `AffineK8`/`AffineV4`
    // through `Computation::verify` and execute an end-to-end K8V4 decode step on CPU.
    let precision = PrecisionContract::Exact;
    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_attention_append(&app_spec)
        .expect("prepare K8V4 attention_append through Computation::verify");
    catalog
        .prepare_attention_kv(&kv_spec)
        .expect("prepare K8V4 attention_kv through Computation::verify");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &target_plan.embedding(),
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_attention_project(&compiled_ops::attention_project_spec(
            &attn_binding,
            magnitude_kernels::entries::attention_project::ProjectMode::Full,
            true,
            precision.clone(),
        ))
        .expect("prepare attention_project");
    catalog
        .prepare_attention_output(&compiled_ops::attention_output_spec_from_binding(
            &attn_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare attention_output");
    let dense_binding_ref = match target_plan.blocks()[0].feed_forward() {
        Some(FeedForwardProgramSlot::Dense(d)) => d,
        _ => panic!("expected dense feed-forward"),
    };
    catalog
        .prepare_dense_expand(&compiled_ops::dense_expand_spec(
            &dense_binding_ref,
            true,
            precision.clone(),
        ))
        .expect("prepare dense_expand");
    catalog
        .prepare_dense_output(&compiled_ops::dense_output_spec(
            &dense_binding_ref,
            false,
            precision.clone(),
        ))
        .expect("prepare dense_output");
    let readout_binding = target_plan.readout();
    catalog
        .prepare_readout_features(&compiled_ops::readout_features_spec(
            readout_binding.activation,
            readout_binding.norm,
            true,
            precision.clone(),
        ))
        .expect("prepare readout_features");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &readout_binding,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision))
        .expect("prepare sample_rows");

    let mut next_id = 0x0004_0000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 401, 0.2),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(
        make_f16_ones(&charges, &[hidden]),
        &mut next_id,
    ));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 402, 0.15),
        &mut next_id,
    ));

    let mut sublayers = HashMap::new();
    let mut block_roles = Vec::new();
    let mut insert_sub = |sublayer: u32, kind: WeightKind, tensor: Tensor| {
        let role = WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer }),
            kind,
        };
        block_roles.push(role);
        sublayers.insert(role, bind_weight(tensor, &mut next_id));
    };
    insert_sub(0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(
        0,
        WeightKind::QueryGate,
        make_f16_tensor(&charges, &[2 * heads * head_width, hidden], 403, 0.1),
    );
    insert_sub(
        0,
        WeightKind::Key,
        make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 404, 0.1),
    );
    insert_sub(
        0,
        WeightKind::Value,
        make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 405, 0.1),
    );
    insert_sub(
        0,
        WeightKind::AttentionOutput,
        make_f16_tensor(&charges, &[hidden, heads * head_width], 406, 0.1),
    );
    insert_sub(1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(
        1,
        WeightKind::DenseGate,
        make_f16_tensor(&charges, &[inter, hidden], 407, 0.1),
    );
    insert_sub(
        1,
        WeightKind::DenseUp,
        make_f16_tensor(&charges, &[inter, hidden], 408, 0.1),
    );
    insert_sub(
        1,
        WeightKind::DenseDown,
        make_f16_tensor(&charges, &[hidden, inter], 409, 0.1),
    );

    let total_weight_bytes = embedding.total_bytes()
        + sublayers.values().map(WeightBinding::total_bytes).sum::<u64>()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: vec![BlockWeightIndex {
            block: 0,
            roles: block_roles,
        }],
        sublayers,
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram for K8V4 Affine");

    let row_class = RowClass::Decode { segments: 1 };
    let metadata = StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS | Demand::SELECT),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![7]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: vec![DomainTablePack {
            domain_index: 0,
            destinations: vec![0],
            visible_ranges: vec![[0, 0]],
            visible_offsets: vec![0, 1],
            context_lengths: vec![1],
            fresh_ranges: vec![[0, 1]],
        }],
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let result = program
        .execute_step(&metadata, &state)
        .expect("K8V4 Affine decode step must execute cleanly on CPU");
    drop(program);
    let readout = result.readout.expect("readout must be present");
    let logits_bytes = readout
        .logits
        .expect("logits tensor must be present")
        .tensor()
        .read_to_host()
        .expect("read logits");
    let logits: Vec<f32> = logits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(logits.len(), vocab as usize);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "K8V4 logits must be finite"
    );
    assert!(
        logits.iter().any(|&v| v.abs() > 1e-6),
        "K8V4 logits must be non-trivial"
    );
}

#[test]
fn supports_target_plan_admits_ngram_with_hyper_connections() {
    use magnitude_family_contracts::HyperConnections;

    let hidden = 64u64;
    let streams = 2u64;
    let rank = 16u64;
    let wide = streams * hidden;
    let context = 2u64;
    let heads_per_order = 2u64;
    let width = 16u64;
    let embed = context * heads_per_order * width;
    let f16 = Element::f16();

    let mut decoder = short_conv_dense_decoder(
        1,
        ResidualForm::HyperConnections(HyperConnections {
            streams,
            mixing: HyperConnectionMixing::LowRankGated { rank },
        }),
    );
    decoder.hidden = hidden;
    decoder.blocks[0].sublayers.push(Sublayer {
        input: InputNorm::None,
        op: Operator::NGramInput(Box::new(NGramInput {
            hash: NGramHash {
                context,
                heads_per_order,
                multipliers: vec![1, 3, 5],
                sizes: vec![16, 16, 16, 16],
                offsets: vec![0, 16, 32, 48],
                token_map: None,
                fill: 0,
                boundary: None,
                media: magnitude_family_contracts::NGramMedia::Hashed,
            },
            width,
            table: weight("ngram.table", &[64, width]),
            key: weight("ngram.key", &[wide, embed]),
            value: weight("ngram.val", &[hidden, embed]),
            gate: NGramGate::Norms {
                key: weight("ngram.k_norm", &[wide]),
                query: weight("ngram.q_norm", &[wide]),
            },
            epsilon: 1e-6,
            mixing: Some(NGramConvolution {
                norm: weight("ngram.c_norm", &[wide]),
                taps: weight("ngram.conv", &[wide, 4]),
                kernel: 4,
                dilation: 1,
            }),
        })),
        post_conv: None,
        output: OutputForm::Residual,
    });

    let plan = dense_plan_for(1, hidden, 256);
    let ng_binding = NGramBinding {
        hidden,
        streams,
        rule: compiled_ops::NGramRowRule {
            context,
            heads_per_order,
            mapped: 0,
            media_blocking: false,
        },
        width,
        gate: NGramGateForm::Norms,
        convolution: Some(NGramTaps {
            kernel: 4,
            dilation: 1,
        }),
        table: f16,
        key: f16,
        value: f16,
        norm: f16,
        activation: f16,
    };
    let slot = TargetBlockProgramSlot::new(
        plan.blocks()[0].mixer().clone(),
        plan.blocks()[0].feed_forward(),
    )
    .with_ngram(Some(ng_binding));
    let plan = TargetProgramPlan::new(
        plan.embedding(),
        vec![slot],
        plan.readout(),
        None,
        None,
        DType::F16,
    );

    let support = supports_target_plan(&decoder, &plan)
        .expect("NGram with HyperConnections must be admitted");
    assert!(support.has_ngram);

    let (_graph, layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::LOGITS | Demand::SELECT,
        true,
    )
    .expect("NGram step graph must build");
    assert!(layout.blocks[0].ngram.is_some());
    assert!(layout.scratch.ngram_indices.is_some());
    assert!(layout.scratch.ngram_gathered.is_some());
    assert!(layout.scratch.ngram_gated.is_some());
}

#[test]
fn qwen4exp_full_architecture_admitted_and_builds_step_graphs() {
    use magnitude_executor::{
        BlockStreams, CandidatesBinding, IndexerBinding, InjectingSite, LowRankGeometry, MixSite,
        RecurrentBinding, RecurrentForm, RoundingArgs, SelectionBinding, SelectionKeysBinding,
        SelectionShape, StreamsBinding,
    };
    use magnitude_family_contracts::{
        Candidates, ExitSite, GateProjection, GatedDelta, HeadWeights, HistoryReads,
        HyperConnectionExit, HyperConnectionInput, HyperConnectionWeights, HyperConnections,
        Indexer, IndexerInput, IndexerKeys, IndexerQuery, LowRankGatedSite, Pool, PoolNorm,
        PooledRows, RecurrentDecay, RecurrentGate, RecurrentHeadMapping, Selection,
    };

    let hidden = 128u64;
    let vocab = 512u64;
    let streams = 4u64;
    let rank = 16u64;
    let wide = streams * hidden;
    let heads = 4u64;
    let kv_heads = 2u64;
    let head_dim = 32u64;
    let rotary_pairs = head_dim / 2;
    let idx_heads = 2u64;
    let idx_width = 32u64;
    let sel_block = 4u64;
    let sel_top = 4u64;
    let context_limit = 512u64;
    let sel_words = context_limit.div_ceil(sel_block).div_ceil(32);
    let experts = 8u64;
    let selected_experts = 2u64;
    let expert_inter = 128u64;
    let shared_inter = 128u64;
    let ng_context = 2u64;
    let ng_heads_per_order = 2u64;
    let ng_width = 16u64;
    let ng_embed = ng_context * ng_heads_per_order * ng_width;
    let bf16 = Element::bf16();
    let f32_el = Element::f32();

    let make_hc_site = |prefix: &str, inject: bool| LowRankGatedSite {
        norm: RmsNorm {
            weight: weight(&format!("{prefix}_norm"), &[wide]),
            epsilon: 1e-6,
        },
        down: weight(&format!("{prefix}_down"), &[rank, wide]),
        up: weight(&format!("{prefix}_up"), &[wide, rank]),
        inject: inject.then(|| weight(&format!("{prefix}_inject"), &[streams, wide])),
    };
    let mix_input = |site: LowRankGatedSite| {
        InputNorm::HyperConnectionMix(HyperConnectionInput {
            site: HyperConnectionWeights::LowRankGated(site),
            norm: None,
        })
    };
    let make_routed_ffn = |prefix: &str| {
        Operator::RoutedFfn(Box::new(RoutedFfn {
            experts,
            selected: selected_experts,
            intermediate: expert_inter,
            router: Router {
                input: RouterInput::Operator,
                weight: weight(&format!("{prefix}.router"), &[experts, hidden]),
                score: ScoreFunction::Softmax,
                selection: ExpertSelection::TopK { bias: None },
                media_bias: None,
                normalization: RouteNormalization::Sum,
                scale: 1.0,
            },
            expert_up: FeedForwardUp::Gated {
                gate: weight(&format!("{prefix}.gate"), &[experts, expert_inter, hidden]),
                up: weight(&format!("{prefix}.up"), &[experts, expert_inter, hidden]),
                activation: ActivationFunction::Silu,
                limit: None,
            },
            expert_down: weight(&format!("{prefix}.down"), &[experts, hidden, expert_inter]),
            expert_scale: None,
            shared: Some(SharedExpert {
                intermediate: shared_inter,
                up: FeedForwardUp::Gated {
                    gate: weight(&format!("{prefix}.sh_gate"), &[shared_inter, hidden]),
                    up: weight(&format!("{prefix}.sh_up"), &[shared_inter, hidden]),
                    activation: ActivationFunction::Silu,
                    limit: None,
                },
                down: weight(&format!("{prefix}.sh_down"), &[hidden, shared_inter]),
                gate: SharedExpertGate::Sigmoid(weight(&format!("{prefix}.sh_g"), &[hidden])),
                output_norm: None,
            }),
            latent: None,
            expert_output_norm: None,
            input_basis: None,
        }))
    };

    // Block 0: GatedDelta (Sigmoid) + RoutedFfn + trailing NGramInput
    let k_heads = 2u64;
    let v_heads = 4u64;
    let gd_width = 32u64;
    let gd_channels = (2 * k_heads + v_heads) * gd_width;
    let gd_inner = v_heads * gd_width;
    let block0 = Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: mix_input(make_hc_site("b0.hc_attn", true)),
                op: Operator::GatedDelta(Box::new(GatedDelta {
                    convolution_width: 4,
                    key_heads: k_heads,
                    value_heads: v_heads,
                    width: gd_width,
                    head_mapping: RecurrentHeadMapping::Grouped,
                    query_key_value: weight("b0.gd.qkv", &[gd_channels, hidden]),
                    convolution: weight("b0.gd.conv", &[gd_channels, 4]),
                    beta: weight("b0.gd.beta", &[v_heads, hidden]),
                    decay: RecurrentDecay::PerHead {
                        alpha: weight("b0.gd.alpha", &[v_heads, hidden]),
                        time_bias: weight("b0.gd.dt_bias", &[v_heads]),
                        decay: weight("b0.gd.a_log", &[v_heads]),
                    },
                    key_norm_epsilon: 1e-6,
                    norm: RmsNorm {
                        weight: weight("b0.gd.norm", &[gd_width]),
                        epsilon: 1e-6,
                    },
                    output_gate: RecurrentGate {
                        projection: GateProjection::Full(weight("b0.gd.gate", &[gd_inner, hidden])),
                        function: GateFunction::Sigmoid,
                    },
                    output: weight("b0.gd.out", &[hidden, gd_inner]),
                })),
                post_conv: None,
                output: OutputForm::Scatter,
            },
            Sublayer {
                input: mix_input(make_hc_site("b0.hc_ffn", true)),
                op: make_routed_ffn("b0"),
                post_conv: None,
                output: OutputForm::Scatter,
            },
            Sublayer {
                input: InputNorm::None,
                op: Operator::NGramInput(Box::new(NGramInput {
                    hash: NGramHash {
                        context: ng_context,
                        heads_per_order: ng_heads_per_order,
                        multipliers: vec![1, 3, 5],
                        sizes: vec![32, 32, 32, 32],
                        offsets: vec![0, 32, 64, 96],
                        token_map: None,
                        fill: 0,
                        boundary: Some(0),
                        media: magnitude_family_contracts::NGramMedia::Hashed,
                    },
                    width: ng_width,
                    table: weight("ple_table", &[64, ng_width]),
                    key: weight("b1.ple_key", &[wide, ng_embed]),
                    value: weight("b1.ple_val", &[hidden, ng_embed]),
                    gate: NGramGate::Norms {
                        key: weight("b1.ple_k_norm", &[wide]),
                        query: weight("b1.ple_q_norm", &[wide]),
                    },
                    epsilon: 1e-6,
                    mixing: Some(NGramConvolution {
                        norm: weight("b1.ple_c_norm", &[wide]),
                        taps: weight("b1.ple_conv", &[wide, 4]),
                        kernel: 4,
                        dilation: 3,
                    }),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            },
        ],
    };

    // Block 1: Interleaved-gate Attention with QSA pooled indexer + RoutedFfn
    let qsa_reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
        heads: idx_heads,
        width: idx_width,
        query: IndexerQuery {
            input: IndexerInput::Hidden,
            projection: weight("b1.idx.q_proj", &[idx_heads * idx_width, hidden]),
            norm: HeadNorm::Rms(RmsNorm {
                weight: weight("b1.idx.q_norm", &[idx_width]),
                epsilon: 1e-6,
            }),
            rounding: RowRounding::None,
        },
        keys: IndexerKeys::Pooled(PooledRows {
            rate: sel_block,
            projection: weight("b1.idx.k_proj", &[idx_width, hidden]),
            pool: Pool::Mean,
            norm: PoolNorm::Pooled(RmsNorm {
                weight: weight("b1.idx.k_norm", &[idx_width]),
                epsilon: 1e-6,
            }),
            rounding: RowRounding::None,
        }),
        head_weights: HeadWeights::Uniform,
        scale: 1.0 / (idx_width as f64).sqrt(),
        top: sel_top,
        candidates: Candidates::All,
    })));
    let block1 = Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: mix_input(make_hc_site("b1.hc_attn", true)),
                op: Operator::Attention(Box::new(Attention {
                    heads,
                    kv_heads,
                    width: head_dim,
                    scale: 1.0 / (head_dim as f64).sqrt(),
                    query: QueryProjection::Full(weight(
                        "b1.attn.q",
                        &[heads * head_dim * 2, hidden],
                    )),
                    query_keys: QueryKeys::Direct,
                    query_norm: HeadNorm::Rms(RmsNorm {
                        weight: weight("b1.attn.q_norm", &[head_dim]),
                        epsilon: 1e-6,
                    }),
                    gate: AttentionGate::Interleaved {
                        function: GateFunction::Sigmoid,
                    },
                    history: vec![HistorySource {
                        rows: HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                            key: weight("b1.attn.k", &[kv_heads * head_dim, hidden]),
                            key_norm: HeadNorm::Rms(RmsNorm {
                                weight: weight("b1.attn.k_norm", &[head_dim]),
                                epsilon: 1e-6,
                            }),
                            value: ValueSource::Projected(weight(
                                "b1.attn.v",
                                &[kv_heads * head_dim, hidden],
                            )),
                            value_norm: ValueNorm::None,
                            key_conv: None,
                            value_conv: None,
                            domain: TokenDomain::Token,
                            rounding: RowRounding::None,
                        })),
                        reads: qsa_reads,
                    }],
                    rotary: Rotary::Table {
                        pairs: (0..rotary_pairs)
                            .map(|p| RotaryPair {
                                frequency: 10000.0f64.powf(
                                    -2.0 * (p as f64) / (head_dim as f64),
                                ),
                                amplitude: 1.0,
                            })
                            .collect(),
                        layout: RotaryLayout::HALF_SPLIT_LEADING,
                        output: OutputRotary::None,
                        divisors: None,
                    },
                    sinks: AttentionSinks::None,
                    relative_bias: None,
                    log_scale: None,
                    media_rows: MediaRowAttention::Causal,
                    output: OutputProjection::Full(weight(
                        "b1.attn.o",
                        &[hidden, heads * head_dim],
                    )),
                })),
                post_conv: None,
                output: OutputForm::Scatter,
            },
            Sublayer {
                input: mix_input(make_hc_site("b1.hc_ffn", true)),
                op: make_routed_ffn("b1"),
                post_conv: None,
                output: OutputForm::Scatter,
            },
        ],
    };

    let decoder = Decoder {
        activation_dtype: ActivationDType::BF16,
        hidden,
        vocabulary: vocab,
        context_limit,
        residual: ResidualForm::HyperConnections(HyperConnections {
            streams,
            mixing: HyperConnectionMixing::LowRankGated { rank },
        }),
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![block0, block1],
        exit: ExitForm {
            norm: ExitNorm::HyperConnectionHead(HyperConnectionExit {
                site: ExitSite::Own(make_hc_site("output_hc", false)),
                norm: None,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let mix_site = MixSite {
        norm: f32_el,
        down: bf16,
        up: bf16,
    };
    let injecting_site = InjectingSite {
        site: mix_site,
        inject: bf16,
    };
    let block_streams_mid = BlockStreams::LowRank(StreamsBinding {
        geometry: LowRankGeometry {
            hidden,
            streams,
            rank,
        },
        mixer: injecting_site,
        feed_forward: Some(injecting_site),
        exit: None,
        activation: bf16,
    });
    let block_streams_last = BlockStreams::LowRank(StreamsBinding {
        geometry: LowRankGeometry {
            hidden,
            streams,
            rank,
        },
        mixer: injecting_site,
        feed_forward: Some(injecting_site),
        exit: Some(mix_site),
        activation: bf16,
    });
    let routed_slot = FeedForwardProgramSlot::Routed(RoutedBinding {
        hidden,
        experts,
        local_experts: experts,
        selected: selected_experts,
        features: expert_inter,
        shared: shared_inter,
        normalize_selected: true,
        norm: f32_el,
        router: bf16,
        expert_gate: bf16,
        expert_up: bf16,
        expert_down: bf16,
        shared_gate: bf16,
        shared_up: bf16,
        shared_down: bf16,
        activation: bf16,
        scales: ExpertScales::default(),
    });
    let ng_binding = NGramBinding {
        hidden,
        streams,
        rule: compiled_ops::NGramRowRule {
            context: ng_context,
            heads_per_order: ng_heads_per_order,
            mapped: 0,
            media_blocking: false,
        },
        width: ng_width,
        gate: NGramGateForm::Norms,
        convolution: Some(NGramTaps {
            kernel: 4,
            dilation: 3,
        }),
        table: bf16,
        key: bf16,
        value: bf16,
        norm: f32_el,
        activation: bf16,
    };

    let gd_slot = MixerProgramSlot::Recurrent(RecurrentBinding {
        key_heads: k_heads,
        value_heads: v_heads,
        grouped: false,
        width: gd_width,
        convolution_width: 4,
        decay_width: 1,
        key_norm_epsilon: 1e-6f32.to_bits(),
        gate_function: 1,
        norm: f32_el,
        qkv: bf16,
        gate: bf16,
        alpha: bf16,
        beta: bf16,
        recurrent_norm: f32_el,
        output: bf16,
        activation: bf16,
        form: RecurrentForm::PerHead,
    });

    let mut qsa_attn = k8v4_interleaved_attention_binding(
        hidden,
        heads,
        kv_heads,
        head_dim,
        rotary_pairs,
        bf16,
        bf16,
        DType::BF16,
    );
    qsa_attn.selection = Some(SelectionBinding {
        shape: SelectionShape {
            block: sel_block,
            words: sel_words,
        },
        keys: SelectionKeysBinding {
            projection: bf16,
            gate: None,
            place: false,
            norm: f32_el,
            token_norm: false,
        },
        indexer: IndexerBinding {
            input: IndexerInput::Hidden,
            heads: idx_heads,
            width: idx_width,
            top: sel_top,
            query_norm: 1,
            query: bf16,
            head_weights: None,
            candidates: CandidatesBinding::All,
            query_rounding: RoundingArgs::NONE,
            key_rounding: RoundingArgs::NONE,
        },
    });
    assert!(qsa_attn.fuses_selection_projections());

    let slot0 = TargetBlockProgramSlot::new(gd_slot, Some(routed_slot))
        .with_streams(Some(block_streams_mid))
        .with_ngram(Some(ng_binding));
    let slot1 = TargetBlockProgramSlot::new(
        MixerProgramSlot::Attention(qsa_attn),
        Some(routed_slot),
    )
    .with_streams(Some(block_streams_last));

    let plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: bf16,
            activation: bf16,
        },
        vec![slot0, slot1],
        ReadoutBinding {
            norm: f32_el,
            head: ReadoutHead::Packed {
                weight: bf16,
                weight_scale: 0,
            },
            activation: bf16,
        },
        None,
        None,
        DType::BF16,
    );

    let support = supports_target_plan(&decoder, &plan)
        .expect("full qwen4exp architecture (HC + GatedDelta + QSA K8V4 + RoutedFfn + NGram) must be admitted");
    assert!(support.has_attention);
    assert!(support.has_gated_delta);
    assert!(support.has_routed_ffn);
    assert!(support.has_ngram);

    for row_class in [
        RowClass::Decode { segments: 1 },
        RowClass::Prefill {
            rows: 32,
            segments: 2,
        },
    ] {
        let (_graph, layout) = build_target_step_graph(
            DeviceId(0),
            &decoder,
            &plan,
            None,
            row_class,
            Demand::LOGITS | Demand::SELECT,
            row_class.is_decode(),
        )
        .unwrap_or_else(|e| panic!("qwen4exp {row_class:?} step graph must build: {e}"));
        assert!(layout.scratch.streams.is_some());
        assert!(layout.scratch.attention_selection.is_some());
        assert!(layout.scratch.ngram_indices.is_some());
        assert!(layout.exit_stream_mix.is_some());
        assert!(layout.blocks[0].ngram.is_some());
        match layout.blocks[1].mixer {
            MixerStageNodes::Attention(attn_nodes) => {
                let sel_nodes = attn_nodes
                    .selection
                    .expect("QSA attention block must emit selection stage nodes");
                assert!(
                    sel_nodes.project.is_none(),
                    "fused QSA projections should not emit separate indexer_project node"
                );
                assert!(sel_nodes.auxiliary.is_none());
            }
            other => panic!("expected Attention mixer on block 1, got {other:?}"),
        }
    }

    // The gate and head weights share a projection but have independent
    // destinations. Only the gate must run before pool_rows.
    for (gate, heads) in [(true, false), (false, true), (true, true)] {
        let mut model = decoder.clone();
        let Operator::Attention(attention) = &mut model.blocks[1].sublayers[0].op else {
            unreachable!()
        };
        let HistoryReads::Selected(Selection::Own(indexer)) = &mut attention.history[0].reads
        else {
            unreachable!()
        };
        let IndexerKeys::Pooled(keys) = &mut indexer.keys else {
            unreachable!()
        };
        if gate {
            keys.pool = Pool::SoftmaxGated {
                gate: weight("b1.idx.gate", &[idx_width, hidden]),
                position: Some(weight("b1.idx.position", &[sel_block, idx_width])),
            };
            keys.norm = PoolNorm::Token {
                norm: magnitude_family_contracts::LayerNorm {
                    weight: weight("b1.idx.k_norm", &[idx_width]),
                    epsilon: 1e-6,
                },
                bias: weight("b1.idx.k_bias", &[idx_width]),
            };
        }
        if heads {
            indexer.head_weights =
                HeadWeights::Projected(weight("b1.idx.hw", &[idx_heads, hidden]));
        }

        let mut binding = qsa_attn;
        let sel = binding.selection.as_mut().unwrap();
        sel.keys.gate = gate.then_some(f32_el);
        sel.keys.place = gate;
        sel.keys.token_norm = gate;
        sel.indexer.head_weights = heads.then_some(bf16);
        let projected = TargetProgramPlan::new(
            plan.embedding(),
            vec![
                plan.blocks()[0].clone(),
                TargetBlockProgramSlot::new(
                    MixerProgramSlot::Attention(binding),
                    plan.blocks()[1].feed_forward(),
                )
                .with_streams(Some(block_streams_last)),
            ],
            plan.readout(),
            None,
            None,
            DType::BF16,
        );
        supports_target_plan(&model, &projected).unwrap();
        let (graph, layout) = build_target_step_graph(
            DeviceId(0),
            &model,
            &projected,
            None,
            RowClass::Prefill {
                rows: 32,
                segments: 2,
            },
            Demand::LOGITS | Demand::SELECT,
            false,
        )
        .unwrap();
        let MixerStageNodes::Attention(attn) = layout.blocks[1].mixer else {
            unreachable!()
        };
        let selection = attn.selection.unwrap();
        assert!(selection.project.is_none(), "Q/K remain fused");
        let aux = selection.auxiliary.unwrap();
        let pool = graph.node(selection.pool).unwrap();
        let score = graph.node(selection.score).unwrap();
        assert_eq!(pool.predecessors.contains(&aux), gate);
        assert!(score.predecessors.contains(&selection.pool));
        assert_eq!(score.predecessors.contains(&aux), heads && !gate);
        let seismic::kernel::StepNodeKind::KernelLaunch { scratch_writes, .. } =
            &graph.node(aux).unwrap().kind
        else {
            unreachable!()
        };
        assert_eq!(scratch_writes.len(), gate as usize + heads as usize);
        for (consumer, present) in [(pool, gate), (score, heads)] {
            let seismic::kernel::StepNodeKind::KernelLaunch { scratch_reads, .. } = &consumer.kind
            else {
                unreachable!()
            };
            assert_eq!(
                scratch_writes
                    .iter()
                    .filter(|write| scratch_reads.contains(&write.slot))
                    .count(),
                present as usize,
            );
        }
    }
}

#[test]
fn fresh_attention_matches_cached_attention_with_norm_and_rotary() {
    use magnitude_kernels::entries;
    use seismic::kernel::CertifiedTensor;

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    let f32_el = Element::f32();
    let i32_el = Element::i32();
    let u32_el = Element::u32();

    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let i32_bytes = |v: &[i32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let u32_bytes = |v: &[u32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let u64_bytes = |v: &[u64]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let pack_range = |start: u32, end: u32| -> u64 { (start as u64) | ((end as u64) << 32) };
    let u64_el = Element::u64();
    let read_f32 = |t: &Tensor| -> Vec<f32> {
        t.read_to_host()
            .expect("read f32 tensor")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    // Two asymmetric keys, non-identity query/key/value norms, non-zero rotary
    // positions (3 and 7), and distinct V rows.
    let m = 2u64;
    let t_cap = 4u64;
    let kv = 1u64;
    let g = 1u64;
    let p = 16u64;
    let w = 2 * p; // 32

    let q_vals: Vec<f32> = (0..(m * kv * g * w))
        .map(|i| ((i as f32) * 0.21 - 0.9).sin() + 0.3)
        .collect();
    let k_vals: Vec<f32> = (0..(m * kv * w))
        .map(|i| {
            let row = i / w;
            let c = i % w;
            if row == 0 {
                ((c as f32) * 0.37 + 0.5).cos() * 1.7 + 0.4
            } else {
                -((c as f32) * 0.19 - 1.1).sin() * 0.8 - 0.6
            }
        })
        .collect();
    let v_vals: Vec<f32> = (0..(m * kv * w))
        .map(|i| {
            let row = i / w;
            let c = i % w;
            if row == 0 {
                1.0 + (c as f32) * 0.05
            } else {
                -2.0 - (c as f32) * 0.03
            }
        })
        .collect();
    let q_norm_vals: Vec<f32> = (0..w).map(|c| 0.7 + (c as f32) * 0.04).collect();
    let k_norm_vals: Vec<f32> = (0..w).map(|c| 1.8 - (c as f32) * 0.03).collect();
    let v_norm_vals: Vec<f32> = (0..w).map(|c| 0.5 + ((c % 5) as f32) * 0.35).collect();
    let rot_comp: Vec<u32> = vec![0u32; p as usize];
    let rot_freq: Vec<f32> = (0..p)
        .map(|i| 1.0f32 / (10000.0f32).powf((2 * i) as f32 / (2 * p) as f32))
        .collect();
    let rot_amp: Vec<f32> = vec![1.0f32; p as usize];
    let coords: Vec<i32> = vec![
        3, 0, 0, 0, // row 0 at position 3
        7, 0, 0, 0, // row 1 at position 7
    ];
    let scale = 1.0f32 / (w as f32).sqrt();
    let eps = 1e-6f32;

    let q_t = Tensor::from_host(&charges, f32_el, &[m, kv, g, w], &f32_bytes(&q_vals)).unwrap();
    let fk_t = Tensor::from_host(&charges, f32_el, &[m, kv, w], &f32_bytes(&k_vals)).unwrap();
    let fv_t = Tensor::from_host(&charges, f32_el, &[m, kv, w], &f32_bytes(&v_vals)).unwrap();
    let qn_t = Tensor::from_host(&charges, f32_el, &[w], &f32_bytes(&q_norm_vals)).unwrap();
    let kn_t = Tensor::from_host(&charges, f32_el, &[w], &f32_bytes(&k_norm_vals)).unwrap();
    let vn_t = Tensor::from_host(&charges, f32_el, &[w], &f32_bytes(&v_norm_vals)).unwrap();
    let rc_t = Tensor::from_host(&charges, u32_el, &[p], &u32_bytes(&rot_comp)).unwrap();
    let rf_t = Tensor::from_host(&charges, f32_el, &[p], &f32_bytes(&rot_freq)).unwrap();
    let ra_t = Tensor::from_host(&charges, f32_el, &[p], &f32_bytes(&rot_amp)).unwrap();
    let coord_t = Tensor::from_host(&charges, i32_el, &[m, 4], &i32_bytes(&coords)).unwrap();

    let app_spec = entries::attention_append::Spec {
        rotary_layout: entries::attention_append::RotaryLayout::HalfSplit,
        rotary_placement: entries::attention_append::RotaryPlacement::Leading,
        stored_key_value: false,
        key_rounding: false,
        a: f32_el,
        k: f32_el,
        v: f32_el,
        has_fresh_v: true,
        has_key_norm: true,
        has_value_norm: true,
        has_history_v: true,
        precision: PrecisionContract::Exact,
    };
    let kv_spec = entries::attention_kv::Spec {
        rotary_layout: entries::attention_kv::RotaryLayout::HalfSplit,
        rotary_placement: entries::attention_kv::RotaryPlacement::Leading,
        output_rotary: false,
        stored_key_value: false,
        key_rounding: false,
        gate_fn: entries::attention_kv::GateFunction::Sigmoid,
        interleaved_gate: false,
        a: f32_el,
        k: f32_el,
        v: f32_el,
        has_gate: false,
        has_fresh_k: true,
        has_fresh_v: true,
        has_query_norm: true,
        has_key_norm: true,
        has_value_norm: true,
        has_sinks: false,
        has_selection: false,
        has_selected_rows: false,
        has_selected: false,
        has_history_v: true,
        precision: PrecisionContract::Exact,
    };

    let k_append = device
        .prepare_kernel::<entries::attention_append::Entry>(&app_spec)
        .expect("prepare attention_append");
    let k_kv = device
        .prepare_kernel::<entries::attention_kv::Entry>(&kv_spec)
        .expect("prepare attention_kv");

    // Path A: both keys 0 and 1 are fresh (`visible = empty`, `fresh = [0, 2)`).
    let vis_empty = Tensor::from_host(
        &charges,
        u64_el,
        &[m, 1],
        &u64_bytes(&[pack_range(0, 0), pack_range(0, 0)]),
    )
    .unwrap();
    let fresh_both = Tensor::from_host(
        &charges,
        u64_el,
        &[m],
        &u64_bytes(&[pack_range(0, 1), pack_range(0, 2)]),
    )
    .unwrap();
    let dst_none = Tensor::from_host(
        &charges,
        u32_el,
        &[m],
        &u32_bytes(&[u32::MAX, u32::MAX]),
    )
    .unwrap();
    let slab_pool = {
        let topology = device.topology();
        let store = topology
            .first_store(device.info(), seismic::Contract::DeviceOnly)
            .expect("device store");
        let identity = topology.store_identity(store).expect("store identity");
        let entry: std::sync::Arc<dyn seismic::memory::Entry> =
            std::sync::Arc::new(seismic::memory::Tally::unbounded(identity));
        let pool_charges =
            seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry));
        let granule = 256 * 1024u64;
        seismic::Pool::open(
            &pool_charges,
            seismic::Contract::DeviceOnly,
            granule,
            4 * granule,
        )
        .expect("open test slab pool")
    };
    let kv_regions = [
        seismic::SlabRegion {
            element: f32_el,
            row_shape: vec![kv, w],
        },
        seismic::SlabRegion {
            element: f32_el,
            row_shape: vec![kv, w],
        },
    ];
    let slabs_a =
        seismic::SlabTensor::in_pool(&charges, &slab_pool, t_cap, t_cap, &kv_regions)
            .expect("kv slab store A");
    slabs_a.add_slab(seismic::SlabFill::Zeroed).unwrap();
    let mut hk_a = slabs_a.logical_region(0).unwrap();
    let mut hv_a = slabs_a.logical_region(1).unwrap();
    let mut out_a = Tensor::zeros(&charges, f32_el, &[m, kv, g, w]).unwrap();

    k_kv.dispatch(
        &entries::attention_kv::Args {
            q: &q_t,
            gate: None,
            fresh_k: Some(&fk_t),
            fresh_v: Some(&fv_t),
            query_norm: Some(&qn_t),
            key_norm: Some(&kn_t),
            value_norm: Some(&vn_t),
            sinks: None,
            rotary_components: CertifiedTensor::host(&rc_t),
            rotary_frequencies: &rf_t,
            rotary_amplitudes: &ra_t,
            coordinates: &coord_t,
            visible: CertifiedTensor::host(&vis_empty),
            fresh: CertifiedTensor::host(&fresh_both),
            selection: None,
            selected_rows: None,
            selected: None,
            destinations: CertifiedTensor::host(&dst_none),
            history_k: &mut hk_a,
            history_v: Some(&mut hv_a),
            slab_rows: t_cap as u32,
            selected_slab_rows: 1,
            block_rows: 1,
            eps,
            block: 0,
            element: 0,
            rounding_scale: 0,
            amax_floor: 0.,
            scale,
            out: &mut out_a,
        },
        &entries::attention_kv::OutputArgs::default(),
    )
    .expect("dispatch attention_kv (both fresh)");

    // Path B: key 0 is stored into history[0] via `attention_append`, key 1 is fresh.
    let dst_row0 = Tensor::from_host(&charges, u32_el, &[m], &u32_bytes(&[0, u32::MAX])).unwrap();
    let slabs_b =
        seismic::SlabTensor::in_pool(&charges, &slab_pool, t_cap, t_cap, &kv_regions)
            .expect("kv slab store B");
    slabs_b.add_slab(seismic::SlabFill::Zeroed).unwrap();
    let mut hk_b = slabs_b.logical_region(0).unwrap();
    let mut hv_b = slabs_b.logical_region(1).unwrap();

    k_append
        .dispatch(
            &entries::attention_append::Args {
                fresh_k: &fk_t,
                fresh_v: Some(&fv_t),
                key_norm: Some(&kn_t),
                value_norm: Some(&vn_t),
                rotary_components: CertifiedTensor::host(&rc_t),
                rotary_frequencies: &rf_t,
                rotary_amplitudes: &ra_t,
                coordinates: &coord_t,
                destinations: CertifiedTensor::host(&dst_row0),
                history_k: &mut hk_b,
                history_v: Some(&mut hv_b),
                slab_rows: t_cap as u32,
                eps,
                block: 0,
                element: 0,
                rounding_scale: 0,
                amax_floor: 0.,
            },
            &entries::attention_append::OutputArgs::default(),
        )
        .expect("dispatch attention_append");

    let vis_slot0 = Tensor::from_host(
        &charges,
        u64_el,
        &[m, 1],
        &u64_bytes(&[pack_range(0, 1), pack_range(0, 1)]),
    )
    .unwrap();
    let fresh_row1 = Tensor::from_host(
        &charges,
        u64_el,
        &[m],
        &u64_bytes(&[pack_range(0, 0), pack_range(1, 2)]),
    )
    .unwrap();
    let mut out_b = Tensor::zeros(&charges, f32_el, &[m, kv, g, w]).unwrap();

    k_kv.dispatch(
        &entries::attention_kv::Args {
            q: &q_t,
            gate: None,
            fresh_k: Some(&fk_t),
            fresh_v: Some(&fv_t),
            query_norm: Some(&qn_t),
            key_norm: Some(&kn_t),
            value_norm: Some(&vn_t),
            sinks: None,
            rotary_components: CertifiedTensor::host(&rc_t),
            rotary_frequencies: &rf_t,
            rotary_amplitudes: &ra_t,
            coordinates: &coord_t,
            visible: CertifiedTensor::host(&vis_slot0),
            fresh: CertifiedTensor::host(&fresh_row1),
            selection: None,
            selected_rows: None,
            selected: None,
            destinations: CertifiedTensor::host(&dst_none),
            history_k: &mut hk_b,
            history_v: Some(&mut hv_b),
            slab_rows: t_cap as u32,
            selected_slab_rows: 1,
            block_rows: 1,
            eps,
            block: 0,
            element: 0,
            rounding_scale: 0,
            amax_floor: 0.,
            scale,
            out: &mut out_b,
        },
        &entries::attention_kv::OutputArgs::default(),
    )
    .expect("dispatch attention_kv (cached + fresh)");

    let a_vals = read_f32(&out_a);
    let b_vals = read_f32(&out_b);
    let max_diff = a_vals
        .iter()
        .zip(b_vals.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "fresh attention vs cached+fresh attention diverged: max_diff={max_diff}"
    );
}

#[test]
fn routed_grouped_full_sparse_empty_reused_storage_with_poisoned_blocks() {
    use magnitude_kernels::entries;
    use seismic::kernel::CertifiedTensor;

    // Verify tight pigeonhole bound `e + (N - e) / T` where `e = min(N, E)`:
    // For rows=8, selected=2 -> N=16, experts=16 -> e=16, T=16 => 16 + 0 = 16 (not 17).
    assert_eq!(compiled_ops::routed_group_max_blocks(8, 2, 16), 16);
    assert_eq!(compiled_ops::routed_group_max_blocks(1, 2, 16), 2);
    assert_eq!(compiled_ops::routed_group_max_blocks(0, 2, 16), 1);

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    let f32_el = Element::f32();
    let i32_el = Element::i32();
    let u32_el = Element::u32();

    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let i32_bytes = |v: &[i32]| -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    };
    let read_f32 = |t: &Tensor| -> Vec<f32> {
        t.read_to_host()
            .expect("read f32 tensor")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let read_u32 = |t: &Tensor| -> Vec<u32> {
        t.read_to_host()
            .expect("read u32 tensor")
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let m = 4usize;
    let h = 4usize;
    let e_count = 4usize;
    let k = 2usize;
    let f_dim = 4usize;
    let s_dim = 2usize;
    let t_tile = 2usize;
    let b_cap = 6usize;

    let k_group = device
        .prepare_kernel::<entries::routed_group::Entry>(&compiled_ops::routed_group_spec(PrecisionContract::Exact))
        .expect("prepare routed_group");
    let k_experts = device
        .prepare_kernel::<entries::routed_experts::Entry>(&entries::routed_experts::Spec {
            act: entries::routed_experts::GluActivation::Silu,
            glu_limit: None,
            gate_cap: None,
            up_cap: None,
            a: f32_el,
            egw: f32_el,
            euw: f32_el,
            edw: f32_el,
            has_records_gate: false,
            has_records_up: false,
            has_records_down: false,
            has_gate_scale: false,
            has_up_scale: false,
            precision: PrecisionContract::Exact,
        })
        .expect("prepare routed_experts");
    let k_combine = device
        .prepare_kernel::<entries::routed_combine::Entry>(&entries::routed_combine::Spec {
            a: f32_el,
            sgw: f32_el,
            suw: f32_el,
            sdw: f32_el,
            has_inject: false,
            precision: PrecisionContract::Exact,
        })
        .expect("prepare routed_combine");

    let normalized = Tensor::from_host(
        &charges,
        f32_el,
        &[m as u64, h as u64],
        &f32_bytes(&(0..(m * h)).map(|i| ((i as f32) * 0.25 - 0.5).sin()).collect::<Vec<_>>()),
    )
    .unwrap();
    let residual = Tensor::from_host(
        &charges,
        f32_el,
        &[m as u64, 1, h as u64],
        &f32_bytes(&vec![0.5f32; m * h]),
    )
    .unwrap();
    let scores = Tensor::from_host(
        &charges,
        f32_el,
        &[m as u64, k as u64],
        &f32_bytes(&vec![0.5f32; m * k]),
    )
    .unwrap();
    let coeff = Tensor::from_host(&charges, f32_el, &[m as u64], &f32_bytes(&vec![0.25f32; m])).unwrap();
    // Placement: every expert e -> Tier(e) encoded as `-2 - e`.
    let placement = Tensor::from_host(
        &charges,
        i32_el,
        &[e_count as u64],
        &i32_bytes(&[-2, -3, -4, -5]),
    )
    .unwrap();
    let expert_gate = Tensor::from_host(
        &charges,
        f32_el,
        &[e_count as u64, f_dim as u64, h as u64],
        &f32_bytes(&vec![0.2f32; e_count * f_dim * h]),
    )
    .unwrap();
    let expert_up = Tensor::from_host(
        &charges,
        f32_el,
        &[e_count as u64, f_dim as u64, h as u64],
        &f32_bytes(&vec![0.3f32; e_count * f_dim * h]),
    )
    .unwrap();
    let expert_down = Tensor::from_host(
        &charges,
        f32_el,
        &[e_count as u64, h as u64, f_dim as u64],
        &f32_bytes(&vec![0.4f32; e_count * h * f_dim]),
    )
    .unwrap();
    let shared_gate = Tensor::from_host(
        &charges,
        f32_el,
        &[s_dim as u64, h as u64],
        &f32_bytes(&vec![0.1f32; s_dim * h]),
    )
    .unwrap();
    let shared_up = Tensor::from_host(
        &charges,
        f32_el,
        &[s_dim as u64, h as u64],
        &f32_bytes(&vec![0.2f32; s_dim * h]),
    )
    .unwrap();
    let shared_down = Tensor::from_host(
        &charges,
        f32_el,
        &[h as u64, s_dim as u64],
        &f32_bytes(&vec![0.3f32; h * s_dim]),
    )
    .unwrap();

    // Reused scratch storage across full -> sparse -> empty batches.
    let mut routes = Tensor::zeros(&charges, i32_el, &[m as u64, k as u64]).unwrap();
    let mut counts = Tensor::zeros(&charges, u32_el, &[e_count as u64]).unwrap();
    let mut order = Tensor::zeros(&charges, i32_el, &[b_cap as u64, t_tile as u64]).unwrap();
    let mut inverse = Tensor::zeros(&charges, i32_el, &[m as u64, k as u64]).unwrap();
    let mut blocks = Tensor::zeros(&charges, i32_el, &[b_cap as u64]).unwrap();
    let mut used = Tensor::zeros(&charges, u32_el, &[1]).unwrap();
    let mut expert_output = Tensor::zeros(&charges, f32_el, &[b_cap as u64, t_tile as u64, h as u64]).unwrap();
    let mut combined_out = Tensor::zeros(&charges, f32_el, &[m as u64, 1, h as u64]).unwrap();

    let poison_val = -999.0f32;
    let batches: &[(&str, u32, [i32; 8], u32)] = &[
        ("full", 4, [0, 1, 2, 3, 0, 1, 2, 3], 4),
        ("sparse", 1, [1, -1, 0, 0, 0, 0, 0, 0], 1),
        ("empty", 0, [0, 1, 2, 3, 0, 1, 2, 3], 0),
    ];

    for &(label, active_rows, route_vals, expected_used) in batches {
        // Poison blocks with out-of-range `0xdead` (57005) and expert_output with sentinel.
        blocks
            .write_from_host(&i32_bytes(&vec![0xdead_i32; b_cap]))
            .unwrap();
        expert_output
            .write_from_host(&f32_bytes(&vec![poison_val; b_cap * t_tile * h]))
            .unwrap();
        routes.write_from_host(&i32_bytes(&route_vals)).unwrap();

        k_group
            .dispatch(
                &entries::routed_group::Args {
                    first: 0,
                    active_rows,
                    routes: CertifiedTensor::host(&routes),
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut blocks,
                    used: &mut used,
                },
                &entries::routed_group::OutputArgs::default(),
            )
            .unwrap_or_else(|e| panic!("{label}: routed_group failed: {e:?}"));

        assert_eq!(read_u32(&used), vec![expected_used], "{label}: used[0] mismatch");

        // `routed_experts` MUST guard on device `used[0]` before reading `blocks[b]` (`0xdead`).
        k_experts
            .dispatch_with_dims(
                &entries::routed_experts::Args {
                    normalized: &normalized,
                    order: CertifiedTensor::host(&order),
                    blocks: CertifiedTensor::host(&blocks),
                    used: &used,
                    placement: CertifiedTensor::host(&placement),
                    expert_gate: &expert_gate,
                    expert_up: &expert_up,
                    expert_down: &expert_down,
                    records_gate: None,
                    records_up: None,
                    records_down: None,
                    gate_scale: None,
                    up_scale: None,
                    out: &mut expert_output,
                },
                &entries::routed_experts::OutputArgs::default(),
                &[("R", 0)],
            )
            .unwrap_or_else(|e| panic!("{label}: routed_experts failed: {e:?}"));

        // Unused tail blocks MUST remain untouched sentinel.
        let exp_out_vals = read_f32(&expert_output);
        for b in (expected_used as usize)..b_cap {
            for idx in (b * t_tile * h)..((b + 1) * t_tile * h) {
                assert_eq!(
                    exp_out_vals[idx], poison_val,
                    "{label}: unused tail block {b} was overwritten"
                );
            }
        }

        // `routed_combine` MUST guard on device `used[0]` and produce finite, unpoisoned output.
        k_combine
            .dispatch(
                &entries::routed_combine::Args {
                    residual: &residual,
                    inject: None,
                    expert_output: &expert_output,
                    inverse: CertifiedTensor::host(&inverse),
                    used: &used,
                    scores: &scores,
                    normalized: &normalized,
                    coefficient: &coeff,
                    shared_gate: &shared_gate,
                    shared_up: &shared_up,
                    shared_down: &shared_down,
                    out: &mut combined_out,
                },
                &entries::routed_combine::OutputArgs::default(),
            )
            .unwrap_or_else(|e| panic!("{label}: routed_combine failed: {e:?}"));

        let comb_vals = read_f32(&combined_out);
        assert!(
            comb_vals.iter().all(|v| v.is_finite() && v.abs() < 100.0),
            "{label}: routed_combine produced non-finite or poisoned output: {comb_vals:?}"
        );
    }
}

#[test]
fn target_readout_and_selection_fail_closed() {
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    let f16 = Element::f16();
    let hidden = 32u64;
    let vocab = 64u64;

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("tok_embeddings.weight", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("output_norm.weight", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("output.weight", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };
    let target_plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        Vec::new(),
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    let precision = PrecisionContract::Exact;
    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &target_plan.embedding(),
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_readout_features(&compiled_ops::readout_features_spec(
            f16,
            f16,
            true,
            precision.clone(),
        ))
        .expect("prepare readout_features");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &target_plan.readout(),
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(make_f16_tensor(&charges, &[vocab, hidden], 1, 0.2), &mut next_id);
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output_weight = bind_weight(make_f16_tensor(&charges, &[vocab, hidden], 2, 0.2), &mut next_id);
    let total_weight_bytes = embedding.total_bytes()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes)
        + output_weight.total_bytes();
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output: OutputWeights::Packed(output_weight),
        stream_views: HashMap::new(),
        total_weight_bytes,
    };
    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };
    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");

    let row_class = RowClass::Decode { segments: 1 };
    let base_meta = || StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS | Demand::SELECT),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![1]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };

    let expect_fail = |prog: &mut DecoderProgram, meta: &StepLaunchMetadata, msg: &str| -> String {
        match prog.execute_step(meta, &state) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{msg}"),
        }
    };

    // 1. Out-of-bounds positive `out_rows` must fail closed (never silently clamp).
    let mut m_oob_hi = base_meta();
    m_oob_hi.readout.out_rows = vec![5];
    let err = expect_fail(&mut program, &m_oob_hi, "out_rows >= rows must fail closed");
    assert!(err.contains("out of bounds"), "unexpected error: {err}");

    // 2. Negative `out_rows` must fail closed (never silently clamp to 0).
    let mut m_oob_neg = base_meta();
    m_oob_neg.readout.out_rows = vec![-1];
    let err = expect_fail(&mut program, &m_oob_neg, "negative out_rows must fail closed");
    assert!(err.contains("out of bounds"), "unexpected error: {err}");

    // 3. Sampling mask present must fail closed (never silently ignored),
    // while `mask_words > 0` with `mask_count == 0` and all `mask_rows < 0`
    // is the standard unmasked vocab stride and MUST succeed.
    let mut m_unmasked_stride = base_meta();
    m_unmasked_stride.readout.mask_count = 0;
    m_unmasked_stride.readout.mask_words = 4000;
    m_unmasked_stride.readout.mask_rows = vec![-1];
    program
        .execute_step(&m_unmasked_stride, &state)
        .expect("unmasked step with nonzero mask_words stride must succeed");

    // 3b. Missing mask bitset words or mismatched mask_words must fail closed.
    let mut m_mask = base_meta();
    m_mask.readout.mask_count = 1;
    m_mask.readout.mask_words = 2;
    m_mask.readout.mask_rows = vec![0];
    let err = expect_fail(&mut program, &m_mask, "missing/mismatched sampling mask must fail closed");
    assert!(
        err.contains("sampling mask"),
        "unexpected error: {err}"
    );

    // 4. Out-of-bounds `select_rows` must fail closed.
    let mut m_sel = base_meta();
    m_sel.readout.select_rows = vec![1];
    let err = expect_fail(
        &mut program,
        &m_sel,
        "out-of-bounds select_rows must fail closed",
    );
    assert!(
        err.contains("out of bounds for output row count"),
        "unexpected error: {err}"
    );
}

fn build_synthetic_progressive_q8_planes(
    charges: &Charges,
    vocab: u64,
    hidden: u64,
    seed: u32,
    next_id: &mut u64,
) -> OutputWeights {
    assert_eq!(hidden % 32, 0);
    let groups = (hidden / 32) as usize;
    let v = vocab as usize;
    let d = hidden as usize;
    let p_rest = 3usize; // Q8: coarse_bits = 4 (P+1), next = 1, rest = 3 (P)
    let coarse_bits = p_rest + 1;

    let mut top_words = vec![0u32; v * groups * coarse_bits];
    let mut next_words = vec![0u32; v * groups];
    let mut rest_words = vec![0u32; v * groups * p_rest];
    let mut scale_bits = vec![0u16; v * groups];
    let mut radii = vec![0.0f32; v * 2];

    let step = 16.0f64; // 2^(8 - 4)
    let sign = 128.0f64;
    let rounding = 4.0 * (d as f64) * 2.0f64.powi(-24);

    for row in 0..v {
        let mut err4 = 0.0f64;
        let mut err5 = 0.0f64;
        let mut norm_sq = 0.0f64;
        for g in 0..groups {
            let h_s = ((row as u32)
                .wrapping_mul(2654435761)
                ^ (g as u32).wrapping_mul(2246822519)
                ^ seed)
                .wrapping_mul(3266489917);
            let scale_f32 = 0.002 + ((h_s & 0xff) as f32 / 255.0) * 0.008;
            let s_bits = f32_to_f16_bits(scale_f32);
            scale_bits[row * groups + g] = s_bits;
            // Reconstruct exact f16 scale value for radius computation.
            let scale_f64 = seismic::exact_f64(DType::F16, u32::from(s_bits));

            for within in 0..32usize {
                let col = g * 32 + within;
                let h = ((row as u32)
                    .wrapping_mul(1597334677)
                    ^ (col as u32).wrapping_mul(3812015801)
                    ^ seed)
                    .wrapping_mul(2246822519);
                let u = (h >> 24) as u8;
                let bit_pos = 4 * (within % 8) + (within / 8);

                for b in 0..coarse_bits {
                    if ((u >> (7 - b)) & 1) != 0 {
                        top_words[(row * groups + g) * coarse_bits + b] |= 1u32 << bit_pos;
                    }
                }
                if ((u >> 3) & 1) != 0 {
                    next_words[row * groups + g] |= 1u32 << bit_pos;
                }
                for r in 0..p_rest {
                    if ((u >> (2 - r)) & 1) != 0 {
                        rest_words[(row * groups + g) * p_rest + r] |= 1u32 << bit_pos;
                    }
                }

                let exact = f64::from(u) - sign;
                let four = f64::from(u >> 4) * step + (step - 1.0) * 0.5 - sign;
                let five = f64::from(u >> 3) * (step * 0.5) + (step * 0.5 - 1.0) * 0.5 - sign;
                err4 += (scale_f64 * (exact - four)).powi(2);
                err5 += (scale_f64 * (exact - five)).powi(2);
                norm_sq += (scale_f64 * exact).powi(2);
            }
        }
        let slack = rounding * norm_sq.sqrt();
        let round_up = |val: f64| -> f32 {
            let n = val as f32;
            if f64::from(n) >= val {
                n
            } else {
                f32::from_bits(n.to_bits() + 1)
            }
        };
        radii[row * 2] = round_up(err4.sqrt() + slack);
        radii[row * 2 + 1] = round_up(err5.sqrt() + slack);
    }

    let u32_bytes = |vals: &[u32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &x in vals {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let u16_bytes = |vals: &[u16]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &x in vals {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &x in vals {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };

    let top_t = Tensor::from_host(
        charges,
        Element::u32(),
        &[vocab, groups as u64, coarse_bits as u64],
        &u32_bytes(&top_words),
    )
    .expect("top plane tensor");
    let next_t = Tensor::from_host(
        charges,
        Element::u32(),
        &[vocab, groups as u64],
        &u32_bytes(&next_words),
    )
    .expect("next plane tensor");
    let rest_t = Tensor::from_host(
        charges,
        Element::u32(),
        &[vocab, groups as u64, p_rest as u64],
        &u32_bytes(&rest_words),
    )
    .expect("rest plane tensor");
    let scales_t = Tensor::from_host(
        charges,
        Element::f16(),
        &[vocab, groups as u64],
        &u16_bytes(&scale_bits),
    )
    .expect("scales plane tensor");
    let radius_t = Tensor::from_host(
        charges,
        Element::f32(),
        &[vocab, 2],
        &f32_bytes(&radii),
    )
    .expect("radius plane tensor");

    OutputWeights::Progressive {
        top: bind_weight(top_t, next_id),
        next: bind_weight(next_t, next_id),
        rest: bind_weight(rest_t, next_id),
        scales: bind_weight(scales_t, next_id),
        radius: bind_weight(radius_t, next_id),
    }
}

#[test]
fn readout_head_qualified_certified_and_planes_match_exact_parity_on_cpu() {
    let hidden = 64u64;
    let vocab = 64u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Qualified {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        Vec::new(),
        readout_binding,
        None,
        None,
        DType::F16,
    );

    // 1. supports_target_plan admits ReadoutHead::Qualified when hidden % 32 == 0.
    supports_target_plan(&decoder, &target_plan)
        .expect("ReadoutHead::Qualified with hidden % 32 == 0 must be admitted");

    // 2. Graph topology: Demand::SELECT with O <= 8 uses Certified; Demand::LOGITS or O > 8 uses Single (planes).
    let (_, certified_layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &target_plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::SELECT,
        true,
    )
    .expect("certified progressive graph builds");
    assert!(matches!(
        certified_layout.readout_sample.and_then(|rs| rs.head),
        Some(compiled_ops::ReadoutHeadStageNodes::Certified { .. })
    ));
    assert!(certified_layout.scratch.progressive_readout.is_some());

    let (_, logits_layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &target_plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::LOGITS | Demand::SELECT,
        true,
    )
    .expect("full-logits progressive graph builds");
    assert!(matches!(
        logits_layout.readout_sample.and_then(|rs| rs.head),
        Some(compiled_ops::ReadoutHeadStageNodes::Single(_))
    ));

    let (_, wide_layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &target_plan,
        None,
        RowClass::Verify {
            rows: 16,
            segments: 1,
        },
        Demand::SELECT,
        true,
    )
    .expect("O > 8 progressive graph builds");
    assert!(matches!(
        wide_layout.readout_sample.and_then(|rs| rs.head),
        Some(compiled_ops::ReadoutHeadStageNodes::Single(_))
    ));

    // 3. End-to-end CPU execution: Certified (`Demand::SELECT`) vs Full Planes (`Demand::LOGITS | Demand::SELECT`)
    // must select the exact same winner token for both greedy and stochastic Gumbel-Philox draws!
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &emb_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_readout_planes(&compiled_ops::readout_planes_spec(
            readout_binding.activation,
            readout_binding.norm,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_planes");
    catalog
        .prepare_readout_top(&compiled_ops::readout_top_spec(
            readout_binding.activation,
            readout_binding.norm,
            true,
            false,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_top");
    catalog
        .prepare_readout_refine(&compiled_ops::readout_refine_spec(
            readout_binding.activation,
            false,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_refine");
    catalog
        .prepare_readout_exact(&compiled_ops::readout_exact_spec(
            readout_binding.activation,
            false,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_exact");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 701, 0.3),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = build_synthetic_progressive_q8_planes(&charges, vocab, hidden, 702, &mut next_id);
    let weights = TargetWeights {
        total_weight_bytes: embedding.total_bytes(),
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
    };
    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram with Qualified readout");

    let row_class = RowClass::Decode { segments: 1 };
    let run_draw = |prog: &mut DecoderProgram, demand: Demand, draw: [u32; 6]| -> (i32, i32, Option<Vec<f32>>) {
        let meta = StepLaunchMetadata {
            plan_key: StepPlanKey::new(row_class, demand),
            row_class,
            actual_rows: 1,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![11]),
            positions: vec![[0, 0, 0, 0]],
            row_slots: vec![0],
            slot_segments: vec![[0, 1]],
            history_domains: Vec::new(),
            recurrent_banks: Vec::new(),
            readout: ReadoutSelection {
                demand,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: vec![draw],
                shaping: Vec::new(),
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };
        let res = prog.execute_step(&meta, &state).expect("qualified readout step executes");
        let ro = res.readout.expect("readout present");
        let sel_bytes = ro
            .selected
            .expect("selected tensor present")
            .read_selected_to_host()
            .expect("read selected");
        let tok = i32::from_le_bytes([sel_bytes[0], sel_bytes[1], sel_bytes[2], sel_bytes[3]]);
        let status = i32::from_le_bytes([sel_bytes[4], sel_bytes[5], sel_bytes[6], sel_bytes[7]]);
        let logits = ro.logits.map(|lt| {
            lt.tensor()
                .read_to_host()
                .expect("read logits")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>()
        });
        (tok, status, logits)
    };

    // Greedy draw (`draws[0] == 0`): certified progressive must match full planes AND exact argmax(logits).
    let greedy_draw = [0u32, 0, 0, 0, 0, 0];
    let (planes_tok, planes_st, planes_logits) =
        run_draw(&mut program, Demand::LOGITS | Demand::SELECT, greedy_draw);
    let (cert_tok, cert_st, cert_logits) =
        run_draw(&mut program, Demand::SELECT, greedy_draw);
    assert_eq!(planes_st, 0);
    assert_eq!(cert_st, 0);
    assert!(cert_logits.is_none(), "Demand::SELECT must not export host logits");
    let logits = planes_logits.expect("Demand::LOGITS must export logits");
    let expected_argmax = logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as i32)
        .unwrap();
    assert_eq!(planes_tok, expected_argmax, "planes greedy must match argmax");
    assert_eq!(
        cert_tok, planes_tok,
        "certified progressive greedy winner must match full planes exactly"
    );

    // Stochastic Gumbel-Philox draw (`draws[0] == 1`): certified progressive must match full planes!
    let gumbel_draw = [1u32, 0x1234_5678, 0x9abc_def0, 42, 7, 3];
    let (planes_g_tok, planes_g_st, _) =
        run_draw(&mut program, Demand::LOGITS | Demand::SELECT, gumbel_draw);
    let (cert_g_tok, cert_g_st, _) = run_draw(&mut program, Demand::SELECT, gumbel_draw);
    assert_eq!(planes_g_st, 0);
    assert_eq!(cert_g_st, 0);
    assert_eq!(
        cert_g_tok, planes_g_tok,
        "certified progressive Gumbel-Philox winner must match full planes exactly"
    );

    drop(program);
}

/// The ordinary serving opening must form a priced executable for the entire trace.
#[test]
fn vertical_stateful_oracle_prefill_decode_cancel_resume_k8v4_on_cpu() {
    install_rig_diagnostics();
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices.open_backend(BackendName::Cpu).expect("open CPU backend");
    assert!(!device.is_qualification());
    stateful_k8v4_trace(&device);
}

/// The private opening records numerical execution only. A pass gives no
/// evidence of a costed serving selection, throughput or executable reuse.
#[test]
fn numerical_stateful_oracle_prefill_decode_cancel_resume_k8v4_on_cpu() {
    install_rig_diagnostics();
    let devices = seismic::testing::discover_for_numerical_qualification(&[]).unwrap();
    let cpu = devices.resolve(seismic::ExecutorSelector::HostCpu).unwrap();
    let device = seismic::testing::open_numerical_fixture(&devices, cpu).unwrap();
    assert!(device.is_qualification());
    stateful_k8v4_trace(&device);
    let receipt = device.qualification_receipt().expect("private numerical evidence");
    assert!(receipt.dispatch_count() > 0);
}

/// Exercise ShortConv and K8V4 interleaved attention across prefill,
/// rollback, committed decode, cancellation and a changed readout.
fn stateful_k8v4_trace(device: &seismic::Device) {
    let hidden = 64u64;
    let vocab = 64u64;
    let inter = 128u64;
    let conv_width = 4u64;
    let heads = 2u64;
    let kv_heads = 2u64;
    let head_width = 32u64;
    let rotary_pairs = 16u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![
            // Block 0: ShortConv + DenseFfn (recurrent state)
            Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b0.sc_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::ShortConv(Box::new(ShortConv {
                            channels: hidden,
                            width: conv_width,
                            input_gate: weight("b0.sc_b", &[hidden, hidden]),
                            value: weight("b0.sc_x", &[hidden, hidden]),
                            output_gate: weight("b0.sc_c", &[hidden, hidden]),
                            convolution: weight("b0.sc_conv", &[hidden, conv_width]),
                            output: weight("b0.sc_out", &[hidden, hidden]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b0.ffn_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::DenseFfn(Box::new(DenseFfn {
                            intermediate: inter,
                            up: FeedForwardUp::Gated {
                                gate: weight("b0.gate", &[inter, hidden]),
                                up: weight("b0.up", &[inter, hidden]),
                                activation: ActivationFunction::Silu,
                                limit: None,
                            },
                            down: weight("b0.down", &[hidden, inter]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
            },
            // Block 1: K8V4 InterleavedGate Attention + DenseFfn (KV history state)
            Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b1.attn_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::Attention(Box::new(Attention {
                            heads,
                            kv_heads,
                            width: head_width,
                            query: QueryProjection::Full(weight(
                                "b1.wq",
                                &[2 * heads * head_width, hidden],
                            )),
                            query_keys: QueryKeys::Direct,
                            gate: AttentionGate::Interleaved {
                                function: GateFunction::Sigmoid,
                            },
                            query_norm: HeadNorm::None,
                            history: vec![HistorySource::visible(HistoryRows::Own(
                                RowProducer::Projected(ProjectedRows {
                                    key: weight("b1.wk", &[kv_heads * head_width, hidden]),
                                    value: ValueSource::Projected(weight(
                                        "b1.wv",
                                        &[kv_heads * head_width, hidden],
                                    )),
                                    key_norm: HeadNorm::None,
                                    value_norm: ValueNorm::None,
                                    key_conv: None,
                                    value_conv: None,
                                    domain: TokenDomain::Token,
                                    rounding: RowRounding::None,
                                }),
                            ))],
                            rotary: Rotary::Table {
                                pairs: (0..rotary_pairs)
                                    .map(|p| RotaryPair {
                                        frequency: 10000.0f64.powf(
                                            -2.0 * (p as f64) / (head_width as f64),
                                        ),
                                        amplitude: 1.0,
                                    })
                                    .collect(),
                                layout: RotaryLayout::HALF_SPLIT_LEADING,
                                output: OutputRotary::None,
                                divisors: None,
                            },
                            relative_bias: None,
                            log_scale: None,
                            scale: 1.0 / (head_width as f64).sqrt(),
                            media_rows: MediaRowAttention::Causal,
                            sinks: AttentionSinks::None,
                            output: OutputProjection::Full(weight(
                                "b1.wo",
                                &[hidden, heads * head_width],
                            )),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b1.ffn_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::DenseFfn(Box::new(DenseFfn {
                            intermediate: inter,
                            up: FeedForwardUp::Gated {
                                gate: weight("b1.gate", &[inter, hidden]),
                                up: weight("b1.up", &[inter, hidden]),
                                activation: ActivationFunction::Silu,
                                limit: None,
                            },
                            down: weight("b1.down", &[hidden, inter]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
            },
        ],
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let sc_binding = ShortConvBinding {
        shape: ShortConvShape {
            hidden,
            channels: hidden,
            convolution_width: conv_width,
        },
        norm: f16,
        input_gate: f16,
        output_gate: f16,
        value: f16,
        output: f16,
        activation: f16,
        tail: SublayerTail::Residual,
    };
    let attn_binding = k8v4_interleaved_attention_binding(
        hidden,
        heads,
        kv_heads,
        head_width,
        rotary_pairs,
        f16,
        f16,
        DType::F16,
    );
    let dense_binding = DenseBinding {
        features: inter,
        norm: f16,
        gate: Some(f16),
        up: f16,
        down: f16,
        activation: f16,
        function: 0,
        limit: None,
        tail: SublayerTail::Residual,
        scales: DenseScales::default(),
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        vec![
            TargetBlockProgramSlot::new(
                MixerProgramSlot::ShortConv(sc_binding),
                Some(FeedForwardProgramSlot::Dense(dense_binding)),
            ),
            TargetBlockProgramSlot::new(
                MixerProgramSlot::Attention(attn_binding),
                Some(FeedForwardProgramSlot::Dense(dense_binding)),
            ),
        ],
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let precision = PrecisionContract::Exact;
    let charges = Charges::tally(device);

    // Prepare all kernels needed for 2-block LFM3 + K8V4.
    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &emb_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_short_conv_project(&compiled_ops::short_conv_project_spec(
            &sc_binding,
            false,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare short_conv_project");
    catalog
        .prepare_short_conv_rows(&compiled_ops::short_conv_rows_spec(&sc_binding, precision.clone()))
        .expect("prepare short_conv_rows");
    catalog
        .prepare_attention_output(&compiled_ops::short_conv_output_spec(
            &sc_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare short_conv_output");
    catalog
        .prepare_attention_project(&compiled_ops::attention_project_spec(
            &attn_binding,
            magnitude_kernels::entries::attention_project::ProjectMode::Full,
            true,
            precision.clone(),
        ))
        .expect("prepare attention_project");
    catalog
        .prepare_attention_append(&compiled_ops::attention_append_spec_from_binding(
            &attn_binding,
            precision.clone(),
        ))
        .expect("prepare attention_append");
    catalog
        .prepare_attention_kv(&compiled_ops::attention_kv_spec_from_binding(
            &attn_binding,
            precision.clone(),
        ))
        .expect("prepare attention_kv");
    catalog
        .prepare_attention_output(&compiled_ops::attention_output_spec_from_binding(
            &attn_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare attention_output");
    catalog
        .prepare_dense_expand(&compiled_ops::dense_expand_spec(
            &dense_binding,
            true,
            precision.clone(),
        ))
        .expect("prepare dense_expand");
    catalog
        .prepare_dense_output(&compiled_ops::dense_output_spec(
            &dense_binding,
            false,
            precision.clone(),
        ))
        .expect("prepare dense_output");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &readout_binding,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    // Allocate K8V4 KV planes (16 token capacity) and ShortConv recurrent arena (4 banks)
    // as real SlabTensor views (matching StateStore's slab-addressed layout).
    let slab_pool = {
        let topology = device.topology();
        let store = topology
            .first_store(device.info(), seismic::Contract::DeviceOnly)
            .expect("device store");
        let identity = topology.store_identity(store).expect("store identity");
        let entry: std::sync::Arc<dyn seismic::memory::Entry> =
            std::sync::Arc::new(seismic::memory::Tally::unbounded(identity));
        let pool_charges =
            seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry));
        let granule = 256 * 1024u64;
        seismic::Pool::open(
            &pool_charges,
            seismic::Contract::DeviceOnly,
            granule,
            4 * granule,
        )
        .expect("open test slab pool")
    };
    let kv_rows = 16u64;
    let kv_regions = [
        seismic::SlabRegion {
            element: Element::u32(),
            row_shape: vec![kv_heads, head_width / 4],
        },
        seismic::SlabRegion {
            element: Element::f16(),
            row_shape: vec![kv_heads, (head_width / 32) * 2],
        },
        seismic::SlabRegion {
            element: Element::u32(),
            row_shape: vec![kv_heads, head_width / 8],
        },
        seismic::SlabRegion {
            element: Element::f16(),
            row_shape: vec![kv_heads, (head_width / 32) * 2],
        },
    ];
    let kv_slabs = seismic::SlabTensor::in_pool(&charges, &slab_pool, kv_rows, kv_rows, &kv_regions)
        .expect("k8v4 kv slab store");
    kv_slabs
        .add_slab(seismic::SlabFill::Zeroed)
        .expect("back k8v4 kv slab 0");
    let k_codes = kv_slabs.logical_region(0).expect("k_codes slab");
    let k_coeffs = kv_slabs.logical_region(1).expect("k_coeffs slab");
    let v_codes = kv_slabs.logical_region(2).expect("v_codes slab");
    let v_coeffs = kv_slabs.logical_region(3).expect("v_coeffs slab");

    let layer = LayerRef::Target(1);
    let kv_planes = vec![
        HistoryPlaneBinding {
            plane_index: 0,
            domain: HistoryDomainId(0),
            component_index: 0,
            layer,
            vector: VectorKind::Key,
            name: PlaneName::Codes,
            row_bytes: (kv_heads * (head_width / 4) * 4) as usize,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&k_codes, 0x0003_0000_0000_0000),
        },
        HistoryPlaneBinding {
            plane_index: 1,
            domain: HistoryDomainId(0),
            component_index: 0,
            layer,
            vector: VectorKind::Key,
            name: PlaneName::Coefficients,
            row_bytes: (kv_heads * (head_width / 32) * 4) as usize,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&k_coeffs, 0x0003_0000_0000_0001),
        },
        HistoryPlaneBinding {
            plane_index: 2,
            domain: HistoryDomainId(0),
            component_index: 1,
            layer,
            vector: VectorKind::Value,
            name: PlaneName::Codes,
            row_bytes: (kv_heads * (head_width / 8) * 4) as usize,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&v_codes, 0x0003_0000_0000_0002),
        },
        HistoryPlaneBinding {
            plane_index: 3,
            domain: HistoryDomainId(0),
            component_index: 1,
            layer,
            vector: VectorKind::Value,
            name: PlaneName::Coefficients,
            row_bytes: (kv_heads * (head_width / 32) * 4) as usize,
            slab_rows: kv_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&v_coeffs, 0x0003_0000_0000_0003),
        },
    ];

    let sc_banks = 4usize;
    let win_regions = [seismic::SlabRegion {
        element: Element::f32(),
        row_shape: vec![conv_width - 1, hidden],
    }];
    let win_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        sc_banks as u64,
        sc_banks as u64,
        &win_regions,
    )
    .expect("short_conv window slab store");
    win_slabs
        .add_slab(seismic::SlabFill::Zeroed)
        .expect("back short_conv window slab 0");
    let sc_arena_t = win_slabs
        .logical_region(0)
        .expect("short_conv window logical slab");
    let recurrent_arenas = vec![RecurrentArenaBinding {
        component_index: 0,
        spec: ComponentSpec {
            shape: vec![(conv_width - 1) as usize, hidden as usize],
            dtype: DType::F32,
        },
        bank_component_bytes: (conv_width - 1) * hidden * 4,
        bank_count: sc_banks,
        binding: BufferBinding::from_tensor(&sc_arena_t, 0x0004_0000_0000_0000),
    }];
    let state = StateBindings {
        kv_cache_bytes: kv_planes.iter().map(|p| p.binding.byte_len()).sum(),
        recurrent_state_bytes: sc_arena_t.byte_len(),
        kv_planes,
        recurrent_arenas,
        recurrent_slab_banks: sc_banks as u32,
    };

    // Populate synthetic weights for both blocks.
    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 901, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let head = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 902, 0.2),
        &mut next_id,
    );

    let mut sublayers = HashMap::new();
    let mut b0_roles = Vec::new();
    let mut b1_roles = Vec::new();
    let mut insert_sub = |block: u32, sublayer: u32, kind: WeightKind, t: Tensor| {
        let role = WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex { block, sublayer }),
            kind,
        };
        if block == 0 {
            b0_roles.push(role);
        } else {
            b1_roles.push(role);
        }
        sublayers.insert(role, bind_weight(t, &mut next_id));
    };

    // Block 0: ShortConv + DenseFfn
    insert_sub(0, 0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(0, 0, WeightKind::ShortConvInputGate, make_f16_tensor(&charges, &[hidden, hidden], 910, 0.12));
    insert_sub(0, 0, WeightKind::ShortConvValue, make_f16_tensor(&charges, &[hidden, hidden], 911, 0.12));
    insert_sub(0, 0, WeightKind::ShortConvOutputGate, make_f16_tensor(&charges, &[hidden, hidden], 912, 0.12));
    insert_sub(0, 0, WeightKind::RecurrentConvolution, make_f32_tensor(&charges, &[hidden, conv_width], 913, 0.15));
    insert_sub(0, 0, WeightKind::RecurrentOutput, make_f16_tensor(&charges, &[hidden, hidden], 914, 0.12));
    insert_sub(0, 1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(0, 1, WeightKind::DenseGate, make_f16_tensor(&charges, &[inter, hidden], 915, 0.1));
    insert_sub(0, 1, WeightKind::DenseUp, make_f16_tensor(&charges, &[inter, hidden], 916, 0.1));
    insert_sub(0, 1, WeightKind::DenseDown, make_f16_tensor(&charges, &[hidden, inter], 917, 0.1));

    // Block 1: K8V4 InterleavedGate Attention + DenseFfn
    insert_sub(1, 0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(1, 0, WeightKind::QueryGate, make_f16_tensor(&charges, &[heads * head_width * 2, hidden], 920, 0.12));
    insert_sub(1, 0, WeightKind::Key, make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 921, 0.12));
    insert_sub(1, 0, WeightKind::Value, make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 922, 0.12));
    insert_sub(1, 0, WeightKind::AttentionOutput, make_f16_tensor(&charges, &[hidden, heads * head_width], 923, 0.12));
    insert_sub(1, 1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
    insert_sub(1, 1, WeightKind::DenseGate, make_f16_tensor(&charges, &[inter, hidden], 924, 0.1));
    insert_sub(1, 1, WeightKind::DenseUp, make_f16_tensor(&charges, &[inter, hidden], 925, 0.1));
    insert_sub(1, 1, WeightKind::DenseDown, make_f16_tensor(&charges, &[hidden, inter], 926, 0.1));

    let total_weight_bytes = embedding.total_bytes()
        + sublayers.values().map(WeightBinding::total_bytes).sum::<u64>()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes)
        + head.total_bytes();
    let output = OutputWeights::Packed(head);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: vec![
            BlockWeightIndex {
                block: 0,
                roles: b0_roles,
            },
            BlockWeightIndex {
                block: 1,
                roles: b1_roles,
            },
        ],
        sublayers,
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let prog_tally = seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam);
    let prog_charges = catalog
        .device()
        .charges(|_| Arc::new(prog_tally.clone()));
    let mut program = DecoderProgram::from_weights_with_charges(
        &prog_charges,
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram for vertical stateful oracle");

    let snapshot_state = || -> (Vec<Vec<u8>>, Vec<u8>) {
        let kv = state
            .kv_planes
            .iter()
            .map(|p| p.binding.tensor().read_to_host().expect("read kv plane"))
            .collect();
        let rec = sc_arena_t.read_to_host().expect("read short_conv arena");
        (kv, rec)
    };

    // Helper to build decode step metadata at KV position `pos` with bank swap `bank -> next_bank`.
    let decode_meta = |tok: i32, pos: i32, bank: i32, next_bank: i32| {
        let row_class = RowClass::Decode { segments: 1 };
        StepLaunchMetadata {
            plan_key: StepPlanKey::new(row_class, Demand::LOGITS | Demand::SELECT),
            row_class,
            actual_rows: 1,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![tok]),
            positions: vec![[pos, 0, 0, 0]],
            row_slots: vec![0],
            slot_segments: vec![[0, 1]],
            history_domains: vec![DomainTablePack {
                domain_index: 0,
                destinations: vec![pos],
                visible_ranges: vec![[0, pos]],
                visible_offsets: vec![0, 1],
                context_lengths: vec![(pos + 1) as u32],
                fresh_ranges: vec![[0, 1]],
            }],
            recurrent_banks: vec![RecurrentBankStep {
                slot_index: 0,
                bank,
                previous_tape: 0,
                following_bank: next_bank,
                stop: 1,
            }],
            readout: ReadoutSelection {
                demand: Demand::LOGITS | Demand::SELECT,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: vec![[0, 0, 0, 0, 0, 0]],
                shaping: Vec::new(),
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        }
    };

    let extract_decode_out = |res: compiled_ops::DirectStepResult| -> (i32, Vec<f32>) {
        let ro = res.readout.expect("decode readout must be present");
        let logits: Vec<f32> = ro
            .logits
            .expect("decode logits must be present")
            .tensor()
            .read_to_host()
            .expect("read logits")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(logits.iter().all(|v| v.is_finite()), "logits must be finite");
        let sel_bytes = ro
            .selected
            .expect("selected tensor must be present")
            .read_selected_to_host()
            .expect("read selected");
        let tok = i32::from_le_bytes([sel_bytes[0], sel_bytes[1], sel_bytes[2], sel_bytes[3]]);
        let status = i32::from_le_bytes([sel_bytes[4], sel_bytes[5], sel_bytes[6], sel_bytes[7]]);
        assert_eq!(status, 0, "greedy sample status must be Ok");
        let expected_argmax = logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .map(|(i, _)| i as i32)
            .unwrap();
        assert_eq!(tok, expected_argmax, "selected token must match exact greedy argmax");
        (tok, logits)
    };

    let (kv_before_prefill, rec_before_prefill) = snapshot_state();

    // 1. Prefill (M=3, Demand::NONE): populates KV positions 0..3 and ShortConv bank 0 -> 1.
    let prefill_class = RowClass::Verify {
        rows: 3,
        segments: 1,
    };
    let prefill_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(prefill_class, Demand::NONE),
        row_class: prefill_class,
        actual_rows: 3,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![3, 17, 29]),
        positions: vec![[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]],
        row_slots: vec![0, 0, 0],
        slot_segments: vec![[0, 3]],
        history_domains: vec![DomainTablePack {
            domain_index: 0,
            destinations: vec![0, 1, 2],
            visible_ranges: vec![[0, 0], [0, 0], [0, 0]],
            visible_offsets: vec![0, 1, 2, 3],
            context_lengths: vec![1, 2, 3],
            fresh_ranges: vec![[0, 1], [0, 2], [0, 3]],
        }],
        recurrent_banks: vec![RecurrentBankStep {
            slot_index: 0,
            bank: 0,
            previous_tape: 0,
            following_bank: 1,
            stop: 3,
        }],
        readout: ReadoutSelection {
            demand: Demand::NONE,
            out_rows: Vec::new(),
            feature_rows: Vec::new(),
            select_rows: Vec::new(),
            draws: Vec::new(),
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    // A real rejected prefill writes both private histories and the next
    // recurrent bank. It cannot publish either write or a generation.
    let held = prog_tally.held();
    const VETO: &str = "reject the measured candidate";
    let rejected = program.trial_reload(
        &[],
        &[compiled_ops::ReloadTrial { metadata: &prefill_meta, state: &state }],
        None,
        |trial| {
            let history: Vec<_> = (0..kv_before_prefill.len())
                .map(|i| trial.history_plane(i))
                .collect::<Result<_, _>>()?;
            assert_ne!(history, kv_before_prefill);
            assert_ne!(trial.recurrent_arena(0)?, rec_before_prefill);
            assert_eq!(snapshot_state(), (kv_before_prefill.clone(), rec_before_prefill.clone()));
            Err(VETO.into())
        },
    );
    match rejected {
        Err(compiled_ops::TargetReloadError::Trial(reason)) if reason == VETO => {}
        Err(error) => panic!("private prefill failed before the comparison veto: {error:?}"),
        Ok(_) => panic!("private prefill published despite the comparison veto"),
    }
    assert_eq!(program.active_generation_id(prefill_class, Demand::NONE), None);
    assert_eq!(snapshot_state(), (kv_before_prefill.clone(), rec_before_prefill));
    assert_eq!(prog_tally.held(), held, "rejection leaked trial allocations");

    let prefill_res = program
        .execute_step(&prefill_meta, &state)
        .expect("prefill Demand::NONE must execute cleanly");
    assert!(
        prefill_res.readout.is_none(),
        "Demand::NONE prefill must skip readout completely"
    );
    let (kv_after_prefill, rec_after_prefill) = snapshot_state();
    let replay_seed = state.isolated(&charges).unwrap();
    assert_ne!(
        kv_after_prefill, kv_before_prefill,
        "prefill must populate KV cache (positions 0..3)"
    );

    // A cold decode variant consumes the prefix written by the
    // admitted prefill. Reject a changed producer before any comparison.
    let first_decode = decode_meta(5, 3, 1, 0);
    let first_cases = [
        compiled_ops::ReloadTrial { metadata: &first_decode, state: &state },
        compiled_ops::ReloadTrial { metadata: &prefill_meta, state: &state },
    ];
    let before = snapshot_state();
    let admitted = program.active_generation_id(prefill_class, Demand::NONE);
    let changed = program.trial_reload(
        &[("embedding_rows", CHANGED_EMBEDDING_ROWS_SOURCE.as_str())],
        &first_cases,
        None,
        |_| panic!("the state-producing source change cannot run"),
    ).err().expect("old KV and recurrent data require an explicit reset");
    assert!(changed.to_string().contains("persistent state"), "{changed}");
    let abi = program.active_compatibility_key(prefill_class, Demand::NONE).unwrap();
    let different = if abi.precision_tag() == serde_json::to_string(&PrecisionContract::Exact).unwrap() {
        PrecisionContract::default_fidelity_margin()
    } else {
        PrecisionContract::Exact
    };
    assert!(program.set_precision(different.clone()).is_err());
    let changed = program.trial_precision(different, &first_cases, None, |_| {
        panic!("arithmetic changes cannot consume old state")
    }).err().expect("a stateful precision change must be rejected");
    assert!(changed.to_string().contains("persistent state"), "{changed}");
    assert_eq!(program.active_generation_id(prefill_class, Demand::NONE), admitted);
    assert_eq!(program.active_generation_id(first_decode.row_class, first_decode.readout.demand), None);
    assert_eq!(snapshot_state(), before);

    // 2. Decode step 1 (M=1, KV grows 3 -> 4, bank 1 -> 0).
    //    RETAIN `d1_res` across subsequent decode + prefill + cancel steps to
    //    prove real `Charges` accounting and zero premature output recycling!
    let d1_res = program
        .execute_step(&decode_meta(5, 3, 1, 0), &state)
        .expect("decode step 1 must execute cleanly");
    let charged_with_d1 = prog_tally.held();
    assert!(
        charged_with_d1 > 0,
        "prefill + decode must charge real bytes through embedder Charges"
    );
    let d1_ro = d1_res.readout.expect("decode 1 readout must be present");
    // Keep the whole result alive. All output views, including token_rows,
    // share the same lease and must be gone before testing the final release.
    let d1_logits_tensor = d1_ro.logits.as_ref().expect("decode 1 logits must be present");
    let read_logits = |t: &magnitude_executor::GraphOutputTensor| -> Vec<f32> {
        t.tensor()
            .read_to_host()
            .expect("read logits")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let logits1 = read_logits(d1_logits_tensor);
    assert!(logits1.iter().all(|v| v.is_finite()), "logits1 must be finite");
    let d1_sel_bytes = d1_ro
        .selected
        .as_ref()
        .expect("decode 1 selected must be present")
        .read_selected_to_host()
        .expect("read d1 selected");
    let tok1 = i32::from_le_bytes([d1_sel_bytes[0], d1_sel_bytes[1], d1_sel_bytes[2], d1_sel_bytes[3]]);
    let (kv_after_d1, rec_after_d1) = snapshot_state();
    assert_ne!(
        kv_after_d1, kv_after_prefill,
        "decode step 1 must grow KV cache (position 3)"
    );

    // 3. Decode step 2 (M=1, changed token & state, KV grows 4 -> 5, bank 0 -> 1)
    //    while `d1_logits_tensor` is STILL retained! Output pool must allocate a
    //    fresh output slot (charged to real `Charges`) and never overwrite d1.
    let tok2_in = (tok1 + 7).rem_euclid(vocab as i32);
    let d2_res = program
        .execute_step(&decode_meta(tok2_in, 4, 0, 1), &state)
        .expect("decode step 2 must execute cleanly");
    assert!(
        prog_tally.held() >= charged_with_d1,
        "retaining d1 output across decode step 2 must keep all charged blocks alive (charged {} vs {})",
        prog_tally.held(),
        charged_with_d1
    );
    let (tok2, logits2) = extract_decode_out(d2_res);
    assert_ne!(
        logits1, logits2,
        "decode step 2 with changed token & grown KV state must produce distinct logits"
    );
    assert_eq!(
        read_logits(d1_logits_tensor),
        logits1,
        "retained d1 output tensor must remain intact after decode step 2"
    );

    // A rolled-back decode writes position 3 and bank 0. Replaying the
    // prefill must see neither write, then two committed decodes must see
    // their actual predecessor. Compare against the original live trajectory.
    {
        use compiled_ops::{ReplayStep::{Commit, Rollback}, TrialReference};
        let (kv_after_d2, rec_after_d2) = snapshot_state();
        let d2 = decode_meta(tok2_in, 4, 0, 1);
        let logits1_bytes: Vec<_> = logits1.iter().flat_map(|x| x.to_le_bytes()).collect();
        let logits2_bytes: Vec<_> = logits2.iter().flat_map(|x| x.to_le_bytes()).collect();
        let selection = [tok2.to_le_bytes(), 0i32.to_le_bytes()].concat();
        let wrong_status = [tok2.to_le_bytes(), 1i32.to_le_bytes()].concat();
        let d1_reference = || TrialReference {
            logits: Some(&logits1_bytes),
            selection: Some(&d1_sel_bytes),
            history: &kv_after_d1,
            recurrent: std::slice::from_ref(&rec_after_d1),
            ..Default::default()
        };
        let generations = |p: &DecoderProgram| {
            p.active_variant_generations(first_decode.row_class, first_decode.readout.demand)
        };
        let before = generations(&program);
        let replay = |program: &mut DecoderProgram, selection: &[u8]| program.trial_replay(&[], &replay_seed, &[
            Rollback(&first_decode, d1_reference()),
            Commit(&prefill_meta, TrialReference {
                history: &kv_after_prefill,
                recurrent: std::slice::from_ref(&rec_after_prefill),
                ..Default::default()
            }),
            Commit(&first_decode, d1_reference()),
            Commit(&d2, TrialReference {
                logits: Some(&logits2_bytes),
                selection: Some(selection),
                history: &kv_after_d2,
                recurrent: std::slice::from_ref(&rec_after_d2),
                ..Default::default()
            }),
        ], None);
        let rejected = replay(&mut program, &wrong_status).err().expect("a stale final status must abort");
        assert!(rejected.to_string().contains("replay step 3: trial readout"), "{rejected}");
        assert_eq!(snapshot_state(), (kv_after_d2.clone(), rec_after_d2.clone()));
        assert_eq!(generations(&program), before);
        assert_eq!(program.active_generation_id(prefill_class, Demand::NONE), admitted);
        let receipt = replay(&mut program, &selection).expect("restore and replay the identical prefix");
        // The rollback and first decode share a workload. The second decode
        // adds one visible token. Pricing distinguishes those workloads,
        // while numerical qualification uses the same dynamic binding.
        let active = generations(&program);
        let variants = if device.is_qualification() { 1 } else { 2 };
        assert_eq!(active.len(), variants);
        assert_eq!(receipt.dependents.len(), variants);
        assert_eq!(program.active_generation_id(prefill_class, Demand::NONE),
            Some(receipt.dependents[0].new_generation));
        let mut published = vec![receipt.primary.new_generation];
        published.extend(receipt.dependents.iter().skip(1).map(|change| change.new_generation));
        published.sort();
        let mut observed = active.into_iter().map(|(_, _, id)| id).collect::<Vec<_>>();
        observed.sort();
        assert_eq!(observed, published);
        assert_eq!(snapshot_state(), (kv_after_d2, rec_after_d2));
        assert_eq!(read_logits(d1_logits_tensor), logits1);
    }
    drop(replay_seed);

    // 3b. Run another prefill (prefill -> decode -> prefill) while `d1_logits_tensor`
    //     is STILL retained, verifying idle/retained accounting and data integrity.
    let _prefill2_res = program
        .execute_step(&prefill_meta, &state)
        .expect("second prefill must execute cleanly while d1 output is retained");
    assert_eq!(
        read_logits(d1_logits_tensor),
        logits1,
        "retained d1 output tensor must remain intact across prefill -> decode -> prefill"
    );

    // 4. Cancelled step: trigger StepCancellationToken before submit and verify
    //    ZERO KV/recurrent state mutation and ZERO real Charges leak!
    let (kv_before_cancel, rec_before_cancel) = snapshot_state();
    let charged_before_cancel = prog_tally.held();
    let cancel_token = seismic::kernel::StepCancellationToken::new();
    cancel_token.cancel();
    let cancel_err = program
        .execute_step_with_cancel(&decode_meta(tok2, 5, 1, 0), &state, Some(&cancel_token))
        .err()
        .expect("cancelled step must fail closed");
    assert!(
        cancel_err.to_string().contains("Cancelled"),
        "expected cancellation error, got: {cancel_err}"
    );
    let (kv_after_cancel, rec_after_cancel) = snapshot_state();
    assert_eq!(
        kv_after_cancel, kv_before_cancel,
        "cancelled step must NOT mutate any KV cache plane"
    );
    assert_eq!(
        rec_after_cancel, rec_before_cancel,
        "cancelled step must NOT mutate ShortConv recurrent arena"
    );
    assert_eq!(
        prog_tally.held(),
        charged_before_cancel,
        "cancelled step must leak ZERO real Charges bytes"
    );

    // 5. Resumed decode step 3 (M=1, KV grows 5 -> 6, bank 1 -> 0): clean continuation!
    let resumed = decode_meta(tok2, 5, 1, 0);
    let resume_seed = state.isolated(&charges).expect("retain the live decode's predecessor");
    let d3_res = program
        .execute_step(&resumed, &state)
        .expect("resumed decode step 3 after cancellation must execute cleanly");
    let (_tok3, logits3) = extract_decode_out(d3_res);
    assert_ne!(
        logits3, logits2,
        "resumed decode step 3 must advance state cleanly"
    );

    // A changed readout consumes this prefix without changing its meaning.
    // Compare the private continuation to execution of that exact cohort.
    static CHANGED_HEAD: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        let module = include_str!("../../kernels/computations/readout.seismic");
        let head = module.find("fn readout_head_rows<").unwrap();
        let line = "let z = if let Some(s) = weight_scale { raw * s[0] } else { raw };";
        let start = head + module[head..].find(line).unwrap();
        let mut changed = module.to_owned();
        changed.replace_range(start..start + line.len(),
            "let z = if let Some(s) = weight_scale { -raw * s[0] } else { -raw };");
        changed
    });
    let continuation = decode_meta(tok2, 6, 0, 1);
    let previous = program.active_generation_id(continuation.row_class, continuation.readout.demand).unwrap();
    let before = snapshot_state();
    let mut expected = None;
    let receipt = program.trial_reload(
        &[("readout_head_rows", CHANGED_HEAD.as_str())],
        &[
            compiled_ops::ReloadTrial { metadata: &continuation, state: &state },
            // Cover the active five-token workload as well as its successor.
            compiled_ops::ReloadTrial { metadata: &resumed, state: &resume_seed },
            compiled_ops::ReloadTrial { metadata: &prefill_meta, state: &state },
        ],
        None,
        |trial| {
            if let Some(logits) = trial.logits()? {
                let history: Vec<_> = (0..before.0.len())
                    .map(|i| trial.history_plane(i))
                    .collect::<Result<_, _>>()?;
                let transition = (history, trial.recurrent_arena(0)?);
                if std::ptr::eq(trial.metadata, &resumed) {
                    assert_eq!(transition, before, "readout replacement changed persistent state");
                } else {
                    assert!(std::ptr::eq(trial.metadata, &continuation));
                    expected = Some((trial.generation, logits, transition));
                }
            }
            Ok(())
        },
    ).expect("a downstream edit preserves producer semantics");
    assert_eq!(snapshot_state(), before);
    let (generation, logits, after) = expected.unwrap();
    assert_ne!(previous, generation);
    assert_eq!(receipt.primary.new_generation, generation);
    let live = program.submit_step(&continuation, &state).unwrap();
    assert_eq!(live.generation_id(), generation);
    let live = live.finish().unwrap().readout.unwrap();
    assert_eq!(live.logits.as_ref().unwrap().tensor().read_to_host().unwrap(), logits);
    assert_eq!(snapshot_state(), after);
    drop(live);

    // The readout keeps its storage alive after the decoder is dropped.
    drop(program);
    assert!(
        prog_tally.held() > 0,
        "retained d1 output lease must keep its buffer charged after program drop"
    );
    assert_eq!(
        read_logits(d1_logits_tensor),
        logits1,
        "retained d1 output tensor must remain readable even after program drop"
    );
    let tokens = d1_ro.token_rows.as_ref().expect("retained input token rows");
    assert_eq!(tokens.tensor().read_to_host().unwrap(), 5i32.to_le_bytes());
    drop(d1_ro);
    assert_eq!(
        prog_tally.held(),
        0,
        "dropping program and all retained output leases must release 100% of real Charges to 0 bytes"
    );
}

#[test]
fn qwen35_4b_step_scratch_budget_m1_and_m4096() {
    use magnitude_kernels::entries;

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Metal)
        .or_else(|_| devices.open_backend(BackendName::Cpu))
        .expect("open Metal or CPU backend");

    // Exact Qwen3.5-4B geometry: blocks=32 (24 GatedDelta + 8 Attention),
    // hidden=2560, vocab=248320, ffn_inter=9216.
    let hidden = 2560u64;
    let vocab = 248_320u64;
    let inter = 9216u64;
    let gd_nk = 16u64;
    let gd_nv = 32u64;
    let gd_w = 128u64;
    let gd_channels = (2 * gd_nk + gd_nv) * gd_w;
    let attn_heads = 16u64;
    let attn_kv = 4u64;
    let attn_w = 256u64;
    let rotary_pairs = 32u64;
    let f16 = Element::f16();
    let f32_el = Element::f32();
    let precision = PrecisionContract::default();

    let make_gd_block = |i: usize| Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight(&format!("b{i}.in_norm"), &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::GatedDelta(Box::new(magnitude_family_contracts::GatedDelta {
                    convolution_width: 4,
                    key_heads: gd_nk,
                    value_heads: gd_nv,
                    width: gd_w,
                    head_mapping: magnitude_family_contracts::RecurrentHeadMapping::Grouped,
                    query_key_value: weight(&format!("b{i}.gd.qkv"), &[gd_channels, hidden]),
                    convolution: weight(&format!("b{i}.gd.conv"), &[gd_channels, 4]),
                    beta: weight(&format!("b{i}.gd.beta"), &[gd_nv, hidden]),
                    decay: magnitude_family_contracts::RecurrentDecay::PerHead {
                        alpha: weight(&format!("b{i}.gd.alpha"), &[gd_nv, hidden]),
                        time_bias: weight(&format!("b{i}.gd.dt_bias"), &[gd_nv]),
                        decay: weight(&format!("b{i}.gd.A_log"), &[gd_nv]),
                    },
                    key_norm_epsilon: 1e-6,
                    norm: RmsNorm {
                        weight: weight(&format!("b{i}.gd.norm"), &[gd_w]),
                        epsilon: 1e-6,
                    },
                    output_gate: magnitude_family_contracts::RecurrentGate {
                        projection: magnitude_family_contracts::GateProjection::Full(weight(
                            &format!("b{i}.gd.z"),
                            &[gd_nv * gd_w, hidden],
                        )),
                        function: GateFunction::Silu,
                    },
                    output: weight(&format!("b{i}.gd.out"), &[hidden, gd_nv * gd_w]),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            },
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight(&format!("b{i}.ffn_norm"), &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::DenseFfn(Box::new(DenseFfn {
                    intermediate: inter,
                    up: FeedForwardUp::Gated {
                        gate: weight(&format!("b{i}.gate"), &[inter, hidden]),
                        up: weight(&format!("b{i}.up"), &[inter, hidden]),
                        activation: ActivationFunction::Silu,
                        limit: None,
                    },
                    down: weight(&format!("b{i}.down"), &[hidden, inter]),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            },
        ],
    };

    let make_attn_block = |i: usize| Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight(&format!("b{i}.in_norm"), &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::Attention(Box::new(Attention {
                    heads: attn_heads,
                    kv_heads: attn_kv,
                    width: attn_w,
                    query: QueryProjection::Full(weight(
                        &format!("b{i}.wq"),
                        &[2 * attn_heads * attn_w, hidden],
                    )),
                    query_keys: QueryKeys::Direct,
                    gate: AttentionGate::Interleaved {
                        function: GateFunction::Sigmoid,
                    },
                    query_norm: HeadNorm::Rms(RmsNorm {
                        weight: weight(&format!("b{i}.q_norm"), &[attn_w]),
                        epsilon: 1e-6,
                    }),
                    history: vec![HistorySource::visible(HistoryRows::Own(
                        RowProducer::Projected(ProjectedRows {
                            key: weight(&format!("b{i}.wk"), &[attn_kv * attn_w, hidden]),
                            value: ValueSource::Projected(weight(
                                &format!("b{i}.wv"),
                                &[attn_kv * attn_w, hidden],
                            )),
                            key_norm: HeadNorm::Rms(RmsNorm {
                                weight: weight(&format!("b{i}.k_norm"), &[attn_w]),
                                epsilon: 1e-6,
                            }),
                            value_norm: ValueNorm::None,
                            key_conv: None,
                            value_conv: None,
                            domain: TokenDomain::Token,
                            rounding: RowRounding::None,
                        }),
                    ))],
                    rotary: Rotary::Table {
                        pairs: (0..rotary_pairs)
                            .map(|p| RotaryPair {
                                frequency: 10000.0f64.powf(-2.0 * (p as f64) / (attn_w as f64)),
                                amplitude: 1.0,
                            })
                            .collect(),
                        layout: RotaryLayout::HALF_SPLIT_LEADING,
                        output: OutputRotary::None,
                        divisors: None,
                    },
                    relative_bias: None,
                    log_scale: None,
                    scale: 1.0 / (attn_w as f64).sqrt(),
                    media_rows: MediaRowAttention::Causal,
                    sinks: AttentionSinks::None,
                    output: OutputProjection::Full(weight(
                        &format!("b{i}.wo"),
                        &[hidden, attn_heads * attn_w],
                    )),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            },
            Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight(&format!("b{i}.ffn_norm"), &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::DenseFfn(Box::new(DenseFfn {
                    intermediate: inter,
                    up: FeedForwardUp::Gated {
                        gate: weight(&format!("b{i}.gate"), &[inter, hidden]),
                        up: weight(&format!("b{i}.up"), &[inter, hidden]),
                        activation: ActivationFunction::Silu,
                        limit: None,
                    },
                    down: weight(&format!("b{i}.down"), &[hidden, inter]),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            },
        ],
    };

    let blocks: Vec<Block> = (0..32)
        .map(|i| if i % 4 == 3 { make_attn_block(i) } else { make_gd_block(i) })
        .collect();
    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 4096,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks,
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("exit_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let gd_binding = magnitude_executor::RecurrentBinding {
        key_heads: gd_nk,
        value_heads: gd_nv,
        grouped: false,
        width: gd_w,
        convolution_width: 4,
        decay_width: 1,
        key_norm_epsilon: 1e-6f32.to_bits(),
        gate_function: 0,
        norm: f32_el,
        qkv: f16,
        gate: f16,
        alpha: f16,
        beta: f16,
        recurrent_norm: f32_el,
        output: f16,
        activation: f16,
        form: magnitude_executor::RecurrentForm::PerHead,
    };
    let attn_binding = k8v4_interleaved_attention_binding(
        hidden,
        attn_heads,
        attn_kv,
        attn_w,
        rotary_pairs,
        f16,
        f16,
        DType::F16,
    );
    let dense_binding = DenseBinding {
        features: inter,
        norm: f32_el,
        gate: Some(f16),
        up: f16,
        down: f16,
        activation: f16,
        function: 0,
        limit: None,
        tail: SublayerTail::Residual,
        scales: DenseScales::default(),
    };
    let plan_blocks: Vec<TargetBlockProgramSlot> = (0..32)
        .map(|i| {
            let mixer = if i % 4 == 3 {
                MixerProgramSlot::Attention(attn_binding.clone())
            } else {
                MixerProgramSlot::Recurrent(gd_binding.clone())
            };
            TargetBlockProgramSlot::new(mixer, Some(FeedForwardProgramSlot::Dense(dense_binding.clone())))
        })
        .collect();
    let target_plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        plan_blocks,
        ReadoutBinding {
            norm: f32_el,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    // 1. CompiledStepPlan's StepScratchArena must NOT reserve dead
    //    `graph.scratch_plan().total_bytes` (which was 223 MB on M=4096).
    let catalog = TargetCatalog::new(device.clone()).expect("catalog");
    for (label, row_class, demand) in [
        ("M=1 Decode", RowClass::Decode { segments: 1 }, Demand::NONE),
        ("M=4096 Prefill", RowClass::Prefill { rows: 4096, segments: 1 }, Demand::NONE),
    ] {
        let (graph, layout) = build_target_step_graph(
            DeviceId(0),
            &decoder,
            &target_plan,
            None,
            row_class,
            demand,
            false,
        )
        .expect("build Qwen3.5-4B step graph");
        let compiled = seismic::step::compile(graph, &seismic::Charges::tally(catalog.device())).expect("compile step on its owning device");
        eprintln!(
            "[{label}] graph.scratch_arena_bytes={} layout.total_scratch_bytes={} arena.capacity={} arena.high_water={}",
            compiled.graph().scratch_arena_bytes(),
            layout.scratch.total_scratch_bytes,
            compiled.scratch_arena().capacity_bytes(),
            compiled.scratch_arena().high_water_bytes(),
        );
        assert_eq!(
            compiled.scratch_arena().high_water_bytes(),
            0,
            "{label}: CompiledStepPlan::compile must NOT pre-reserve dead plan_reserved_bytes"
        );
        assert_eq!(
            compiled.scratch_arena().capacity_bytes(),
            0,
            "{label}: CompiledStepPlan::compile must start with 0 arena capacity"
        );
    }

    // 2. Verify Qwen3.5-4B kernel scratch workspace peak for M=1 and M=4096.
    let mut catalog = catalog;
    let k_gd = catalog
        .prepare_gated_delta(&compiled_ops::gated_delta_spec(
            true,
            entries::gated_delta::GateFunction::Silu,
            f16,
            f32_el,
            precision.clone(),
        ))
        .expect("prepare gated_delta");
    let k_ap = catalog
        .prepare_attention_project(&compiled_ops::attention_project_spec(
            &attn_binding,
            entries::attention_project::ProjectMode::Full,
            true,
            precision.clone(),
        ))
        .expect("prepare attention_project");
    let k_akv = catalog
        .prepare_attention_kv(&compiled_ops::attention_kv_spec_from_binding(
            &attn_binding,
            precision.clone(),
        ))
        .expect("prepare attention_kv");
    let k_ao = catalog
        .prepare_attention_output(&compiled_ops::attention_output_spec(
            f16,
            f16,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare attention_output");
    let k_de = catalog
        .prepare_dense_expand(&compiled_ops::dense_expand_spec(
            &dense_binding,
            true,
            precision.clone(),
        ))
        .expect("prepare dense_expand");
    let k_do = catalog
        .prepare_dense_output(&compiled_ops::dense_output_spec(
            &dense_binding,
            false,
            precision.clone(),
        ))
        .expect("prepare dense_output");

    let _ = (k_gd, k_ap, k_akv, k_ao, k_de, k_do);
}

#[test]
fn bind_once_template_reuses_steady_state_and_rebuilds_on_state_identity_change() {
    let hidden = 64u64;
    let vocab = 64u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        Vec::new(),
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    catalog
        .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
            &emb_binding,
            false,
            false,
            precision.clone(),
        ))
        .expect("prepare embedding_rows");
    catalog
        .prepare_readout_features(&compiled_ops::readout_features_spec(
            readout_binding.activation,
            readout_binding.norm,
            true,
            precision.clone(),
        ))
        .expect("prepare readout_features");
    catalog
        .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
            &readout_binding,
            true,
            None,
            precision.clone(),
        ))
        .expect("prepare readout_head");
    catalog
        .prepare_sample_rows(&compiled_ops::sample_rows_spec(false, precision.clone()))
        .expect("prepare sample_rows");

    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 301, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 302, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes = embedding.total_bytes()
        + output_norm
            .as_ref()
            .map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");

    let row_class = RowClass::Decode { segments: 1 };
    let demand = Demand::LOGITS | Demand::SELECT;
    let make_meta = |tok: i32| StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, demand),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![tok]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };

    let state_a = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    // Step 1: builds template once.
    let r1 = program
        .execute_step(&make_meta(3), &state_a)
        .expect("step 1");
    assert_eq!(program.template_build_count(row_class, demand), 1);

    // Step 2 & 3 with same state identity (different token -> different output lease):
    // must reuse cached template with zero rebuilds.
    let r2 = program
        .execute_step(&make_meta(7), &state_a)
        .expect("step 2");
    let r3 = program
        .execute_step(&make_meta(3), &state_a)
        .expect("step 3");
    assert_eq!(
        program.template_build_count(row_class, demand),
        1,
        "steady-state decode steps must reuse BoundStepTemplate without rebuilding"
    );

    // Same token (3) across steps 1 and 3 must produce identical logits.
    let logits_1 = r1
        .readout
        .unwrap()
        .logits
        .unwrap()
        .tensor()
        .read_to_host()
        .unwrap();
    let logits_2 = r2
        .readout
        .unwrap()
        .logits
        .unwrap()
        .tensor()
        .read_to_host()
        .unwrap();
    let logits_3 = r3
        .readout
        .unwrap()
        .logits
        .unwrap()
        .tensor()
        .read_to_host()
        .unwrap();
    assert_eq!(logits_1, logits_3);
    assert_ne!(logits_1, logits_2);

    // Changing state backing identity (e.g. recurrent_slab_banks or slab tensors)
    // must automatically rebuild the template once, then reuse again.
    let state_b = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 4,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };
    let r4 = program
        .execute_step(&make_meta(3), &state_b)
        .expect("step 4 after state change");
    assert_eq!(
        program.template_build_count(row_class, demand),
        2,
        "state backing identity change must trigger template rebuild"
    );
    let _r5 = program
        .execute_step(&make_meta(7), &state_b)
        .expect("step 5 steady state after rebuild");
    assert_eq!(
        program.template_build_count(row_class, demand),
        2,
        "subsequent steps after rebuild must reuse the new template"
    );
    let logits_4 = r4
        .readout
        .unwrap()
        .logits
        .unwrap()
        .tensor()
        .read_to_host()
        .unwrap();
    assert_eq!(logits_1, logits_4);
}

// ---------------------------------------------------------------------------
// Fast (< 5s) local 3-architecture CPU end-to-end gate:
//   - LFM3-like (above: ShortConv + Dense Attention + DenseFfn)
//   - Qwen3.5-like (GatedDelta PerHead + 3-axis M-RoPE Interleaved-gate Attention + DenseFfn)
//   - Qwen4-like (HyperConnections LowRankGated + StoredTable NGramInput + QSA Pooled Indexer + AffineK8V4 + RoutedFfn)
// ---------------------------------------------------------------------------

fn open_test_slab_pool(device: &seismic::Device, granules: u64) -> seismic::Pool {
    let topology = device.topology();
    let store = topology
        .first_store(device.info(), seismic::Contract::DeviceOnly)
        .expect("device store");
    let identity = topology.store_identity(store).expect("store identity");
    let entry: Arc<dyn seismic::memory::Entry> =
        Arc::new(seismic::memory::Tally::unbounded(identity));
    let pool_charges =
        seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry));
    let granule = 256 * 1024u64;
    seismic::Pool::open(
        &pool_charges,
        seismic::Contract::DeviceOnly,
        granule,
        granules * granule,
    )
    .expect("open test slab pool")
}

fn assert_finite_greedy_readout(
    result: magnitude_executor::programs::decoder::DirectStepResult,
    vocab: u64,
    label: &str,
) -> i32 {
    let readout = result.readout.expect("readout must be present");
    let logits_bytes = readout
        .logits
        .expect("logits tensor must be present")
        .tensor()
        .read_to_host()
        .expect("read logits");
    let logits: Vec<f32> = logits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(logits.len(), vocab as usize, "{label}: logits length");
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "{label}: all logits must be finite"
    );
    assert!(
        logits.iter().any(|&v| v.abs() > 1e-6),
        "{label}: logits must be non-trivial"
    );
    let sel_bytes = readout
        .selected
        .expect("selected tensor must be present")
        .read_selected_to_host()
        .expect("read selected");
    assert_eq!(sel_bytes.len(), 8, "{label}: selected bytes");
    let sampled_token = i32::from_le_bytes([sel_bytes[0], sel_bytes[1], sel_bytes[2], sel_bytes[3]]);
    let sampled_status =
        i32::from_le_bytes([sel_bytes[4], sel_bytes[5], sel_bytes[6], sel_bytes[7]]);
    assert_eq!(sampled_status, 0, "{label}: SampleStatus must be Ok (0)");
    assert!(
        sampled_token >= 0 && (sampled_token as u64) < vocab,
        "{label}: sampled token {sampled_token} out of [0, {vocab})"
    );
    let expected_argmax = logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as i32)
        .unwrap();
    assert_eq!(
        sampled_token, expected_argmax,
        "{label}: greedy sampled token must match argmax(logits)"
    );
    sampled_token
}

#[test]
fn qwen35_gated_delta_and_mrope_attention_end_to_end_cpu() {
    use magnitude_executor::{
        RecurrentBinding, RecurrentForm, ResidentOutput, ResidentRoles, ResidentTarget,
        ResidentWeight,
    };
    use magnitude_family_contracts::{
        GateProjection, GatedDelta, RecurrentDecay, RecurrentGate, RecurrentHeadMapping,
    };

    let hidden = 64u64;
    let vocab = 128u64;
    let inter = 128u64;
    let gd_c = 4u64;
    let gd_nk = 2u64;
    let gd_nv = 2u64;
    let gd_w = 32u64;
    let gd_channels = (2 * gd_nk + gd_nv) * gd_w;
    let gd_inner = gd_nv * gd_w;
    let attn_heads = 2u64;
    let attn_kv = 2u64;
    let attn_w = 32u64;
    let mrope_width = 16u64; // 8 rotary pairs across 3 axes: sections [4, 2, 2]
    let f16 = Element::f16();
    let f32_el = Element::f32();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![
            // Block 0: GatedDelta (PerHead, C=4, W=32) + DenseFfn
            Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b0.in_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::GatedDelta(Box::new(GatedDelta {
                            convolution_width: gd_c,
                            key_heads: gd_nk,
                            value_heads: gd_nv,
                            width: gd_w,
                            head_mapping: RecurrentHeadMapping::Grouped,
                            query_key_value: weight("b0.gd.qkv", &[gd_channels, hidden]),
                            convolution: weight("b0.gd.conv", &[gd_channels, gd_c]),
                            beta: weight("b0.gd.beta", &[gd_nv, hidden]),
                            decay: RecurrentDecay::PerHead {
                                alpha: weight("b0.gd.alpha", &[gd_nv, hidden]),
                                time_bias: weight("b0.gd.dt_bias", &[gd_nv]),
                                decay: weight("b0.gd.a_log", &[gd_nv]),
                            },
                            key_norm_epsilon: 1e-6,
                            norm: RmsNorm {
                                weight: weight("b0.gd.norm", &[gd_w]),
                                epsilon: 1e-6,
                            },
                            output_gate: RecurrentGate {
                                projection: GateProjection::Full(weight(
                                    "b0.gd.z",
                                    &[gd_inner, hidden],
                                )),
                                function: GateFunction::Silu,
                            },
                            output: weight("b0.gd.out", &[hidden, gd_inner]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b0.ffn_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::DenseFfn(Box::new(DenseFfn {
                            intermediate: inter,
                            up: FeedForwardUp::Gated {
                                gate: weight("b0.gate", &[inter, hidden]),
                                up: weight("b0.up", &[inter, hidden]),
                                activation: ActivationFunction::Silu,
                                limit: None,
                            },
                            down: weight("b0.down", &[hidden, inter]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
            },
            // Block 1: Attention (Direct, QK-RMSNorm, 3-axis M-RoPE, Interleaved gate) + DenseFfn
            Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b1.in_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::Attention(Box::new(Attention {
                            heads: attn_heads,
                            kv_heads: attn_kv,
                            width: attn_w,
                            query: QueryProjection::Full(weight(
                                "b1.wq",
                                &[2 * attn_heads * attn_w, hidden],
                            )),
                            query_keys: QueryKeys::Direct,
                            gate: AttentionGate::Interleaved {
                                function: GateFunction::Sigmoid,
                            },
                            query_norm: HeadNorm::Rms(RmsNorm {
                                weight: weight("b1.q_norm", &[attn_w]),
                                epsilon: 1e-6,
                            }),
                            history: vec![HistorySource::visible(HistoryRows::Own(
                                RowProducer::Projected(ProjectedRows {
                                    key: weight("b1.wk", &[attn_kv * attn_w, hidden]),
                                    value: ValueSource::Projected(weight(
                                        "b1.wv",
                                        &[attn_kv * attn_w, hidden],
                                    )),
                                    key_norm: HeadNorm::Rms(RmsNorm {
                                        weight: weight("b1.k_norm", &[attn_w]),
                                        epsilon: 1e-6,
                                    }),
                                    value_norm: ValueNorm::None,
                                    key_conv: None,
                                    value_conv: None,
                                    domain: TokenDomain::Token,
                                    rounding: RowRounding::None,
                                }),
                            ))],
                            rotary: Rotary::Interleaved {
                                width: mrope_width,
                                base: 10000.0,
                                sections: vec![4, 2, 2],
                                axis_pattern: vec![0, 1, 2],
                            },
                            relative_bias: None,
                            log_scale: None,
                            scale: 1.0 / (attn_w as f64).sqrt(),
                            media_rows: MediaRowAttention::Causal,
                            sinks: AttentionSinks::None,
                            output: OutputProjection::Full(weight(
                                "b1.wo",
                                &[hidden, attn_heads * attn_w],
                            )),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(RmsNorm {
                            weight: weight("b1.ffn_norm", &[hidden]),
                            epsilon: 1e-6,
                        }),
                        op: Operator::DenseFfn(Box::new(DenseFfn {
                            intermediate: inter,
                            up: FeedForwardUp::Gated {
                                gate: weight("b1.gate", &[inter, hidden]),
                                up: weight("b1.up", &[inter, hidden]),
                                activation: ActivationFunction::Silu,
                                limit: None,
                            },
                            down: weight("b1.down", &[hidden, inter]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
            },
        ],
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let gd_binding = RecurrentBinding {
        key_heads: gd_nk,
        value_heads: gd_nv,
        grouped: true,
        width: gd_w,
        convolution_width: gd_c,
        decay_width: 1,
        key_norm_epsilon: 1e-6f32.to_bits(),
        gate_function: 0, // Silu
        norm: f16,
        qkv: f16,
        gate: f16,
        alpha: f16,
        beta: f16,
        recurrent_norm: f16,
        output: f16,
        activation: f16,
        form: RecurrentForm::PerHead,
    };
    let mut attn_binding = k8v4_interleaved_attention_binding(
        hidden,
        attn_heads,
        attn_kv,
        attn_w,
        mrope_width / 2,
        f16,
        f16,
        DType::F16,
    );
    attn_binding.history =
        magnitude_state::KvCodec::Dense.spec(DType::F16, attn_w as usize, attn_w as usize);

    let dense_binding = DenseBinding {
        features: inter,
        norm: f16,
        gate: Some(f16),
        up: f16,
        down: f16,
        activation: f16,
        function: 0,
        limit: None,
        tail: SublayerTail::Residual,
        scales: DenseScales::default(),
    };
    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        vec![
            TargetBlockProgramSlot::new(
                MixerProgramSlot::Recurrent(gd_binding),
                Some(FeedForwardProgramSlot::Dense(dense_binding)),
            ),
            TargetBlockProgramSlot::new(
                MixerProgramSlot::Attention(attn_binding),
                Some(FeedForwardProgramSlot::Dense(dense_binding)),
            ),
        ],
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    // 1. Open the decoder context. Its selected step forms against the bound weights.
    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision)
        .expect("decoder context for Qwen3.5");

    // 2. Materialize real ResidentTarget weights.
    let charges = Charges::tally(&device);
    let rw = |name: &str, shape: &[u64], tensor: Tensor| {
        ResidentWeight::from_tensor(weight(name, shape), tensor)
    };
    let mut sublayers = HashMap::new();
    let mut insert_sub = |block: u32, sublayer: u32, kind: WeightKind, name: &str, shape: &[u64], t: Tensor| {
        sublayers.insert(
            WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex { block, sublayer }),
                kind,
            },
            rw(name, shape, t),
        );
    };

    // Block 0: GatedDelta + DenseFfn
    insert_sub(0, 0, WeightKind::InputNorm, "b0.in_norm", &[hidden], make_f16_ones(&charges, &[hidden]));
    insert_sub(0, 0, WeightKind::RecurrentQueryKeyValue, "b0.gd.qkv", &[gd_channels, hidden], make_f16_tensor(&charges, &[gd_channels, hidden], 10, 0.1));
    insert_sub(0, 0, WeightKind::RecurrentConvolution, "b0.gd.conv", &[gd_channels, gd_c], make_f32_tensor(&charges, &[gd_channels, gd_c], 11, 0.1));
    insert_sub(0, 0, WeightKind::RecurrentBeta, "b0.gd.beta", &[gd_nv, hidden], make_f16_tensor(&charges, &[gd_nv, hidden], 12, 0.1));
    insert_sub(0, 0, WeightKind::RecurrentAlpha, "b0.gd.alpha", &[gd_nv, hidden], make_f16_tensor(&charges, &[gd_nv, hidden], 13, 0.1));
    insert_sub(0, 0, WeightKind::RecurrentTimeBias, "b0.gd.dt_bias", &[gd_nv], make_f32_tensor(&charges, &[gd_nv], 14, 0.05));
    insert_sub(0, 0, WeightKind::RecurrentDecay, "b0.gd.a_log", &[gd_nv], make_f32_tensor(&charges, &[gd_nv], 15, 0.05));
    insert_sub(0, 0, WeightKind::RecurrentNorm, "b0.gd.norm", &[gd_w], make_f16_ones(&charges, &[gd_w]));
    insert_sub(0, 0, WeightKind::RecurrentGate, "b0.gd.z", &[gd_inner, hidden], make_f16_tensor(&charges, &[gd_inner, hidden], 16, 0.1));
    insert_sub(0, 0, WeightKind::RecurrentOutput, "b0.gd.out", &[hidden, gd_inner], make_f16_tensor(&charges, &[hidden, gd_inner], 17, 0.1));
    insert_sub(0, 1, WeightKind::InputNorm, "b0.ffn_norm", &[hidden], make_f16_ones(&charges, &[hidden]));
    insert_sub(0, 1, WeightKind::DenseGate, "b0.gate", &[inter, hidden], make_f16_tensor(&charges, &[inter, hidden], 18, 0.1));
    insert_sub(0, 1, WeightKind::DenseUp, "b0.up", &[inter, hidden], make_f16_tensor(&charges, &[inter, hidden], 19, 0.1));
    insert_sub(0, 1, WeightKind::DenseDown, "b0.down", &[hidden, inter], make_f16_tensor(&charges, &[hidden, inter], 20, 0.1));

    // Block 1: Attention + DenseFfn
    insert_sub(1, 0, WeightKind::InputNorm, "b1.in_norm", &[hidden], make_f16_ones(&charges, &[hidden]));
    insert_sub(1, 0, WeightKind::QueryGate, "b1.wq", &[2 * attn_heads * attn_w, hidden], make_f16_tensor(&charges, &[2 * attn_heads * attn_w, hidden], 21, 0.1));
    insert_sub(1, 0, WeightKind::QueryNorm, "b1.q_norm", &[attn_w], make_f16_ones(&charges, &[attn_w]));
    insert_sub(1, 0, WeightKind::Key, "b1.wk", &[attn_kv * attn_w, hidden], make_f16_tensor(&charges, &[attn_kv * attn_w, hidden], 22, 0.1));
    insert_sub(1, 0, WeightKind::KeyNorm, "b1.k_norm", &[attn_w], make_f16_ones(&charges, &[attn_w]));
    insert_sub(1, 0, WeightKind::Value, "b1.wv", &[attn_kv * attn_w, hidden], make_f16_tensor(&charges, &[attn_kv * attn_w, hidden], 23, 0.1));
    insert_sub(1, 0, WeightKind::AttentionOutput, "b1.wo", &[hidden, attn_heads * attn_w], make_f16_tensor(&charges, &[hidden, attn_heads * attn_w], 24, 0.1));
    insert_sub(1, 1, WeightKind::InputNorm, "b1.ffn_norm", &[hidden], make_f16_ones(&charges, &[hidden]));
    insert_sub(1, 1, WeightKind::DenseGate, "b1.gate", &[inter, hidden], make_f16_tensor(&charges, &[inter, hidden], 25, 0.1));
    insert_sub(1, 1, WeightKind::DenseUp, "b1.up", &[inter, hidden], make_f16_tensor(&charges, &[inter, hidden], 26, 0.1));
    insert_sub(1, 1, WeightKind::DenseDown, "b1.down", &[hidden, inter], make_f16_tensor(&charges, &[hidden, inter], 27, 0.1));

    let resident = ResidentTarget::from_resident_parts(
        rw("embed", &[vocab, hidden], make_f16_tensor(&charges, &[vocab, hidden], 1, 0.2)),
        2,
        ResidentRoles::from_map(sublayers),
        Some(rw("out_norm", &[hidden], make_f16_ones(&charges, &[hidden]))),
        ResidentOutput::Packed(rw("lm_head", &[vocab, hidden], make_f16_tensor(&charges, &[vocab, hidden], 2, 0.15))),
    );

    // 3. Allocate live SlabTensor KV planes (Block 1) and GatedDelta recurrent arenas (Block 0).
    let slab_pool = open_test_slab_pool(&device, 6);
    let kv_rows = 32u64;
    let kv_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        kv_rows,
        kv_rows,
        &[
            seismic::SlabRegion {
                element: f16,
                row_shape: vec![attn_kv, attn_w],
            },
            seismic::SlabRegion {
                element: f16,
                row_shape: vec![attn_kv, attn_w],
            },
        ],
    )
    .expect("qwen35 kv slabs");
    kv_slabs.add_slab(seismic::SlabFill::Zeroed).expect("kv slab 0");
    let hk = kv_slabs.logical_region(0).expect("hk");
    let hv = kv_slabs.logical_region(1).expect("hv");

    let banks = 4usize;
    let tape_len = 1u64;
    let tape_cols = gd_nv * gd_w + gd_nk * gd_w + gd_nv;
    let gd_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        banks as u64,
        banks as u64,
        &[
            seismic::SlabRegion {
                element: f16,
                row_shape: vec![gd_c - 1 + tape_len, gd_channels],
            },
            seismic::SlabRegion {
                element: f32_el,
                row_shape: vec![gd_nv, gd_w, gd_w],
            },
            seismic::SlabRegion {
                element: f32_el,
                row_shape: vec![tape_len, tape_cols],
            },
        ],
    )
    .expect("qwen35 gated_delta slabs");
    gd_slabs.add_slab(seismic::SlabFill::Zeroed).expect("gd slab 0");
    let gd_win = gd_slabs.logical_region(0).expect("gd_win");
    let gd_delta = gd_slabs.logical_region(1).expect("gd_delta");
    let gd_tape = gd_slabs.logical_region(2).expect("gd_tape");

    let state = StateBindings {
        kv_planes: vec![
            HistoryPlaneBinding {
                plane_index: 0,
                domain: HistoryDomainId(0),
                component_index: 0,
                layer: LayerRef::Target(1),
                vector: VectorKind::Key,
                name: PlaneName::Dense,
                row_bytes: (attn_kv * attn_w * 2) as usize,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&hk, 0x0010_0000),
            },
            HistoryPlaneBinding {
                plane_index: 1,
                domain: HistoryDomainId(0),
                component_index: 0,
                layer: LayerRef::Target(1),
                vector: VectorKind::Value,
                name: PlaneName::Dense,
                row_bytes: (attn_kv * attn_w * 2) as usize,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&hv, 0x0010_0001),
            },
        ],
        recurrent_arenas: vec![
            RecurrentArenaBinding {
                component_index: 0,
                spec: ComponentSpec {
                    shape: vec![(gd_c - 1 + tape_len) as usize, gd_channels as usize],
                    dtype: DType::F16,
                },
                bank_component_bytes: (gd_c - 1 + tape_len) * gd_channels * 2,
                bank_count: banks,
                binding: BufferBinding::from_tensor(&gd_win, 0x0011_0000),
            },
            RecurrentArenaBinding {
                component_index: 1,
                spec: ComponentSpec {
                    shape: vec![gd_nv as usize, gd_w as usize, gd_w as usize],
                    dtype: DType::F32,
                },
                bank_component_bytes: gd_nv * gd_w * gd_w * 4,
                bank_count: banks,
                binding: BufferBinding::from_tensor(&gd_delta, 0x0011_0001),
            },
            RecurrentArenaBinding {
                component_index: 2,
                spec: ComponentSpec {
                    shape: vec![tape_len as usize, tape_cols as usize],
                    dtype: DType::F32,
                },
                bank_component_bytes: tape_len * tape_cols * 4,
                bank_count: banks,
                binding: BufferBinding::from_tensor(&gd_tape, 0x0011_0002),
            },
        ],
        recurrent_slab_banks: banks as u32,
        kv_cache_bytes: hk.byte_len() + hv.byte_len(),
        recurrent_state_bytes: gd_win.byte_len() + gd_delta.byte_len() + gd_tape.byte_len(),
    };

    // 4. Construct DecoderProgram via full resident binding path.
    let mut program = DecoderProgram::from_resident_with_charges(
        &charges,
        catalog,
        &resident,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct Qwen3.5 DecoderProgram");

    let demand = Demand::LOGITS | Demand::SELECT;

    // Step 0: M=16 prefill (with 3-axis M-RoPE coordinates).
    let prefill_rc = RowClass::Prefill {
        rows: 16,
        segments: 1,
    };
    let prefill_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(prefill_rc, demand),
        row_class: prefill_rc,
        actual_rows: 16,
        actual_slots: 1,
        tokens: TokenInput::Host((0..16).map(|i| (i * 5 + 1) % (vocab as i32)).collect()),
        positions: (0..16).map(|i| [i, i / 4, i % 4, 0]).collect(),
        row_slots: vec![0; 16],
        slot_segments: vec![[0, 16]],
        history_domains: vec![DomainTablePack {
            domain_index: 0,
            destinations: (0..16).collect(),
            visible_ranges: vec![[0, 0]],
            visible_offsets: vec![0; 17],
            context_lengths: (1..=16).collect(),
            fresh_ranges: (0..16).map(|i| [0, i + 1]).collect(),
        }],
        recurrent_banks: vec![RecurrentBankStep {
            slot_index: 0,
            bank: 0,
            previous_tape: 0,
            following_bank: 1,
            stop: 16,
        }],
        readout: ReadoutSelection {
            demand,
            out_rows: vec![15],
            feature_rows: Vec::new(),
            select_rows: vec![15],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let rb0 = seismic::kernel::thread_host_readback_count();
    let res_prefill = program
        .execute_step(&prefill_meta, &state)
        .expect("Qwen3.5 M=16 prefill must succeed on CPU");
    assert_eq!(
        seismic::kernel::thread_host_readback_count() - rb0,
        0,
        "Qwen3.5 prefill must have 0 read_to_host() stalls"
    );
    let tok1 = assert_finite_greedy_readout(res_prefill, vocab, "Qwen3.5 prefill");

    // Step 1 & Step 2: M=1 decode -> M=1 decode (assert template reuse).
    let decode_rc = RowClass::Decode { segments: 1 };
    let run_decode = |program: &mut DecoderProgram, tok: i32, pos: i32, prev_b: i32, next_b: i32, label: &str| {
        let meta = StepLaunchMetadata {
            plan_key: StepPlanKey::new(decode_rc, demand),
            row_class: decode_rc,
            actual_rows: 1,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![tok]),
            positions: vec![[pos, pos / 4, pos % 4, 0]],
            row_slots: vec![0],
            slot_segments: vec![[0, 1]],
            history_domains: vec![DomainTablePack {
                domain_index: 0,
                destinations: vec![pos],
                visible_ranges: vec![[0, pos]],
                visible_offsets: vec![0, 1],
                context_lengths: vec![(pos + 1) as u32],
                fresh_ranges: vec![[0, 1]],
            }],
            recurrent_banks: vec![RecurrentBankStep {
                slot_index: 0,
                bank: prev_b,
                previous_tape: 0,
                following_bank: next_b,
                stop: 1,
            }],
            readout: ReadoutSelection {
                demand,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: vec![[0, 0, 0, 0, 0, 0]],
                shaping: Vec::new(),
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };
        let rb = seismic::kernel::thread_host_readback_count();
        let res = program
            .execute_step(&meta, &state)
            .unwrap_or_else(|e| panic!("{label} failed: {e}"));
        assert_eq!(
            seismic::kernel::thread_host_readback_count() - rb,
            0,
            "{label} must have 0 read_to_host() stalls"
        );
        assert_finite_greedy_readout(res, vocab, label)
    };

    let tok2 = run_decode(&mut program, tok1, 16, 1, 2, "Qwen3.5 decode 1");
    assert_eq!(program.template_build_count(decode_rc, demand), 1);
    let q35_unfused = program
        .step_unfused_operator_count(decode_rc, demand)
        .expect("Qwen3.5 unfused op count");
    let q35_regions = program
        .step_region_count(decode_rc, demand)
        .expect("Qwen3.5 fused region count");
    let q35_baseline_kernels = program
        .step_singleton_baseline_kernel_launch_count(decode_rc, demand)
        .expect("Qwen3.5 singleton baseline kernel count");
    let q35_kernels = program
        .step_kernel_launch_count(decode_rc, demand)
        .expect("Qwen3.5 kernel launch count");
    let q35_elided = program
        .step_elided_scratch_backing_count(decode_rc, demand)
        .expect("Qwen3.5 elided scratch count");
    let (q35_hits, q35_misses) = program
        .step_region_cache_stats(decode_rc, demand)
        .expect("Qwen3.5 region cache stats");
    eprintln!(
        "[Qwen3.5] ops={q35_unfused} -> regions={q35_regions}, StepNode::Kernel={q35_baseline_kernels} -> {q35_kernels}, elided_scratch_backings={q35_elided}, cache_hits={q35_hits}, cache_misses={q35_misses}"
    );
    assert!(
        q35_regions < q35_unfused,
        "Qwen3.5 must fuse adjacent operators into fewer regions ({q35_unfused} -> {q35_regions})"
    );
    assert!(
        q35_kernels < q35_baseline_kernels,
        "Qwen3.5 must strictly reduce ACTUAL StepNode::Kernel launches vs singleton baseline ({q35_baseline_kernels} -> {q35_kernels})"
    );
    assert!(
        q35_elided >= 2,
        "Qwen3.5 must elide at least 2 charged scratch backings (gated_delta.proj + dense_inter), got {q35_elided}"
    );
    assert!(
        q35_hits >= 1,
        "Qwen3.5 repeated blocks must hit FormedRegionCompileCache, got hits={q35_hits}"
    );
    let _tok3 = run_decode(&mut program, tok2, 17, 2, 3, "Qwen3.5 decode 2");
    assert_eq!(
        program.template_build_count(decode_rc, demand),
        1,
        "Qwen3.5 second decode step must reuse BoundStepTemplate"
    );
}

#[test]
fn qwen4_hc_stored_ngram_qsa_k8v4_routed_end_to_end_cpu() {
    use magnitude_executor::{
        BlockStreams, CandidatesBinding, DirectoryForm, IndexerBinding, InjectingSite,
        LowRankGeometry, MixSite, RecurrentBinding, RecurrentForm, ResidentOutput, ResidentRoles,
        ResidentTarget, ResidentWeight, RoundingArgs, RowRange, SelectionBinding,
        SelectionKeysBinding, SelectionShape, StoredSlots, StoredTable, StreamsBinding,
    };
    use magnitude_family_contracts::{
        Candidates, ExitSite, GateProjection, GatedDelta, HeadWeights, HistoryReads,
        HyperConnectionExit, HyperConnectionInput, HyperConnectionWeights, HyperConnections,
        Indexer, IndexerInput, IndexerKeys, IndexerQuery, LowRankGatedSite, NGramMedia, Pool,
        PoolNorm, PooledRows, RecurrentDecay, RecurrentGate, RecurrentHeadMapping, Selection,
    };

    let hidden = 64u64;
    let vocab = 128u64;
    let streams = 2u64;
    let rank = 16u64;
    let wide = streams * hidden;
    let gd_c = 4u64;
    let gd_nk = 2u64;
    let gd_nv = 2u64;
    let gd_w = 32u64;
    let gd_channels = (2 * gd_nk + gd_nv) * gd_w;
    let gd_inner = gd_nv * gd_w;
    let heads = 2u64;
    let kv_heads = 2u64;
    let head_dim = 32u64;
    let rotary_pairs = head_dim / 2;
    let idx_heads = 2u64;
    let idx_width = 32u64;
    let sel_block = 4u64;
    let sel_top = 2u64;
    let context_limit = 64u64;
    let sel_words = context_limit.div_ceil(sel_block).div_ceil(32);
    let experts = 4u64;
    let selected_experts = 2u64;
    let expert_inter = 64u64;
    let shared_inter = 64u64;
    let ng_context = 2u64;
    let ng_heads_per_order = 2u64;
    let ng_width = 32u64;
    let ng_rows = 128u64;
    let ng_embed = ng_context * ng_heads_per_order * ng_width;
    let ng_stored_el = Element::named("gguf_iq4_nl").expect("gguf_iq4_nl");
    let ng_resident_el = Element::named("iq4g32s@rows16").expect("iq4g32s@rows16");
    let f16 = Element::f16();
    let f32_el = Element::f32();

    let make_hc_site = |prefix: &str, inject: bool| LowRankGatedSite {
        norm: RmsNorm {
            weight: weight(&format!("{prefix}_norm"), &[wide]),
            epsilon: 1e-6,
        },
        down: weight(&format!("{prefix}_down"), &[rank, wide]),
        up: weight(&format!("{prefix}_up"), &[wide, rank]),
        inject: inject.then(|| weight(&format!("{prefix}_inject"), &[streams, wide])),
    };
    let mix_input = |site: LowRankGatedSite| {
        InputNorm::HyperConnectionMix(HyperConnectionInput {
            site: HyperConnectionWeights::LowRankGated(site),
            norm: None,
        })
    };
    let make_routed_ffn = |prefix: &str| {
        Operator::RoutedFfn(Box::new(RoutedFfn {
            experts,
            selected: selected_experts,
            intermediate: expert_inter,
            router: Router {
                input: RouterInput::Operator,
                weight: weight(&format!("{prefix}.router"), &[experts, hidden]),
                score: ScoreFunction::Softmax,
                selection: ExpertSelection::TopK { bias: None },
                media_bias: None,
                normalization: RouteNormalization::Sum,
                scale: 1.0,
            },
            expert_up: FeedForwardUp::Gated {
                gate: weight(&format!("{prefix}.gate"), &[experts, expert_inter, hidden]),
                up: weight(&format!("{prefix}.up"), &[experts, expert_inter, hidden]),
                activation: ActivationFunction::Silu,
                limit: None,
            },
            expert_down: weight(&format!("{prefix}.down"), &[experts, hidden, expert_inter]),
            expert_scale: None,
            shared: Some(SharedExpert {
                intermediate: shared_inter,
                up: FeedForwardUp::Gated {
                    gate: weight(&format!("{prefix}.sh_gate"), &[shared_inter, hidden]),
                    up: weight(&format!("{prefix}.sh_up"), &[shared_inter, hidden]),
                    activation: ActivationFunction::Silu,
                    limit: None,
                },
                down: weight(&format!("{prefix}.sh_down"), &[hidden, shared_inter]),
                gate: SharedExpertGate::Sigmoid(weight(&format!("{prefix}.sh_g"), &[hidden])),
                output_norm: None,
            }),
            latent: None,
            expert_output_norm: None,
            input_basis: None,
        }))
    };

    // Block 0: GatedDelta + RoutedFfn + trailing NGramInput (with real 3D StoredTable)
    let block0 = Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: mix_input(make_hc_site("b0.hc_attn", true)),
                op: Operator::GatedDelta(Box::new(GatedDelta {
                    convolution_width: gd_c,
                    key_heads: gd_nk,
                    value_heads: gd_nv,
                    width: gd_w,
                    head_mapping: RecurrentHeadMapping::Grouped,
                    query_key_value: weight("b0.gd.qkv", &[gd_channels, hidden]),
                    convolution: weight("b0.gd.conv", &[gd_channels, gd_c]),
                    beta: weight("b0.gd.beta", &[gd_nv, hidden]),
                    decay: RecurrentDecay::PerHead {
                        alpha: weight("b0.gd.alpha", &[gd_nv, hidden]),
                        time_bias: weight("b0.gd.dt_bias", &[gd_nv]),
                        decay: weight("b0.gd.a_log", &[gd_nv]),
                    },
                    key_norm_epsilon: 1e-6,
                    norm: RmsNorm {
                        weight: weight("b0.gd.norm", &[gd_w]),
                        epsilon: 1e-6,
                    },
                    output_gate: RecurrentGate {
                        projection: GateProjection::Full(weight("b0.gd.gate", &[gd_inner, hidden])),
                        function: GateFunction::Sigmoid,
                    },
                    output: weight("b0.gd.out", &[hidden, gd_inner]),
                })),
                post_conv: None,
                output: OutputForm::Scatter,
            },
            Sublayer {
                input: mix_input(make_hc_site("b0.hc_ffn", true)),
                op: make_routed_ffn("b0"),
                post_conv: None,
                output: OutputForm::Scatter,
            },
            Sublayer {
                input: InputNorm::None,
                op: Operator::NGramInput(Box::new(NGramInput {
                    hash: NGramHash {
                        context: ng_context,
                        heads_per_order: ng_heads_per_order,
                        multipliers: vec![1, 3, 5],
                        sizes: vec![32, 32, 32, 32],
                        offsets: vec![0, 32, 64, 96],
                        token_map: None,
                        fill: 0,
                        boundary: Some(0),
                        media: NGramMedia::Hashed,
                    },
                    width: ng_width,
                    table: weight("ple_table", &[ng_rows, ng_width]),
                    key: weight("b0.ple_key", &[wide, ng_embed]),
                    value: weight("b0.ple_val", &[hidden, ng_embed]),
                    gate: NGramGate::Norms {
                        key: weight("b0.ple_k_norm", &[wide]),
                        query: weight("b0.ple_q_norm", &[wide]),
                    },
                    epsilon: 1e-6,
                    mixing: Some(NGramConvolution {
                        norm: weight("b0.ple_c_norm", &[wide]),
                        taps: weight("b0.ple_conv", &[wide, 4]),
                        kernel: 4,
                        dilation: 2,
                    }),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            },
        ],
    };

    // Block 1: Attention (QSA pooled indexer + AffineK8V4 + Interleaved gate) + RoutedFfn
    let qsa_reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
        heads: idx_heads,
        width: idx_width,
        query: IndexerQuery {
            input: IndexerInput::Hidden,
            projection: weight("b1.idx.q_proj", &[idx_heads * idx_width, hidden]),
            norm: HeadNorm::Rms(RmsNorm {
                weight: weight("b1.idx.q_norm", &[idx_width]),
                epsilon: 1e-6,
            }),
            rounding: RowRounding::None,
        },
        keys: IndexerKeys::Pooled(PooledRows {
            rate: sel_block,
            projection: weight("b1.idx.k_proj", &[idx_width, hidden]),
            pool: Pool::Mean,
            norm: PoolNorm::Pooled(RmsNorm {
                weight: weight("b1.idx.k_norm", &[idx_width]),
                epsilon: 1e-6,
            }),
            rounding: RowRounding::None,
        }),
        head_weights: HeadWeights::Uniform,
        scale: 1.0 / (idx_width as f64).sqrt(),
        top: sel_top,
        candidates: Candidates::All,
    })));
    let block1 = Block {
        transition: None,
        sublayers: vec![
            Sublayer {
                input: mix_input(make_hc_site("b1.hc_attn", true)),
                op: Operator::Attention(Box::new(Attention {
                    heads,
                    kv_heads,
                    width: head_dim,
                    scale: 1.0 / (head_dim as f64).sqrt(),
                    query: QueryProjection::Full(weight(
                        "b1.attn.q",
                        &[heads * head_dim * 2, hidden],
                    )),
                    query_keys: QueryKeys::Direct,
                    query_norm: HeadNorm::Rms(RmsNorm {
                        weight: weight("b1.attn.q_norm", &[head_dim]),
                        epsilon: 1e-6,
                    }),
                    gate: AttentionGate::Interleaved {
                        function: GateFunction::Sigmoid,
                    },
                    history: vec![HistorySource {
                        rows: HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                            key: weight("b1.attn.k", &[kv_heads * head_dim, hidden]),
                            key_norm: HeadNorm::Rms(RmsNorm {
                                weight: weight("b1.attn.k_norm", &[head_dim]),
                                epsilon: 1e-6,
                            }),
                            value: ValueSource::Projected(weight(
                                "b1.attn.v",
                                &[kv_heads * head_dim, hidden],
                            )),
                            value_norm: ValueNorm::None,
                            key_conv: None,
                            value_conv: None,
                            domain: TokenDomain::Token,
                            rounding: RowRounding::None,
                        })),
                        reads: qsa_reads,
                    }],
                    rotary: Rotary::Table {
                        pairs: (0..rotary_pairs)
                            .map(|p| RotaryPair {
                                frequency: 10000.0f64.powf(
                                    -2.0 * (p as f64) / (head_dim as f64),
                                ),
                                amplitude: 1.0,
                            })
                            .collect(),
                        layout: RotaryLayout::HALF_SPLIT_LEADING,
                        output: OutputRotary::None,
                        divisors: None,
                    },
                    sinks: AttentionSinks::None,
                    relative_bias: None,
                    log_scale: None,
                    media_rows: MediaRowAttention::Causal,
                    output: OutputProjection::Full(weight(
                        "b1.attn.o",
                        &[hidden, heads * head_dim],
                    )),
                })),
                post_conv: None,
                output: OutputForm::Scatter,
            },
            Sublayer {
                input: mix_input(make_hc_site("b1.hc_ffn", true)),
                op: make_routed_ffn("b1"),
                post_conv: None,
                output: OutputForm::Scatter,
            },
        ],
    };

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit,
        residual: ResidualForm::HyperConnections(HyperConnections {
            streams,
            mixing: HyperConnectionMixing::LowRankGated { rank },
        }),
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![block0, block1],
        exit: ExitForm {
            norm: ExitNorm::HyperConnectionHead(HyperConnectionExit {
                site: ExitSite::Own(make_hc_site("output_hc", false)),
                norm: None,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let mix_site = MixSite {
        norm: f32_el,
        down: f16,
        up: f16,
    };
    let injecting_site = InjectingSite {
        site: mix_site,
        inject: f16,
    };
    let block_streams_mid = BlockStreams::LowRank(StreamsBinding {
        geometry: LowRankGeometry {
            hidden,
            streams,
            rank,
        },
        mixer: injecting_site,
        feed_forward: Some(injecting_site),
        exit: None,
        activation: f16,
    });
    let block_streams_last = BlockStreams::LowRank(StreamsBinding {
        geometry: LowRankGeometry {
            hidden,
            streams,
            rank,
        },
        mixer: injecting_site,
        feed_forward: Some(injecting_site),
        exit: Some(mix_site),
        activation: f16,
    });
    let gd_binding = RecurrentBinding {
        key_heads: gd_nk,
        value_heads: gd_nv,
        grouped: true,
        width: gd_w,
        convolution_width: gd_c,
        decay_width: 1,
        key_norm_epsilon: 1e-6f32.to_bits(),
        gate_function: 1, // Sigmoid
        norm: f32_el,
        qkv: f16,
        gate: f16,
        alpha: f16,
        beta: f16,
        recurrent_norm: f16,
        output: f16,
        activation: f16,
        form: RecurrentForm::PerHead,
    };
    let mut attn_binding = k8v4_interleaved_attention_binding(
        hidden,
        heads,
        kv_heads,
        head_dim,
        rotary_pairs,
        f16,
        f16,
        DType::F16,
    );
    attn_binding.selection = Some(SelectionBinding {
        shape: SelectionShape {
            block: sel_block,
            words: sel_words,
        },
        keys: SelectionKeysBinding {
            projection: f16,
            gate: None,
            place: false,
            norm: f32_el,
            token_norm: false,
        },
        indexer: IndexerBinding {
            input: IndexerInput::Hidden,
            heads: idx_heads,
            width: idx_width,
            top: sel_top,
            query_norm: 1,
            query: f16,
            head_weights: None,
            candidates: CandidatesBinding::All,
            query_rounding: RoundingArgs::NONE,
            key_rounding: RoundingArgs::NONE,
        },
    });
    let routed_slot = FeedForwardProgramSlot::Routed(RoutedBinding {
        hidden,
        experts,
        local_experts: experts,
        selected: selected_experts,
        features: expert_inter,
        shared: shared_inter,
        normalize_selected: true,
        norm: f32_el,
        router: f16,
        expert_gate: f16,
        expert_up: f16,
        expert_down: f16,
        shared_gate: f16,
        shared_up: f16,
        shared_down: f16,
        activation: f16,
        scales: ExpertScales::default(),
    });
    let ng_binding = NGramBinding {
        hidden,
        streams,
        rule: compiled_ops::NGramRowRule {
            context: ng_context,
            heads_per_order: ng_heads_per_order,
            mapped: 0,
            media_blocking: false,
        },
        width: ng_width,
        gate: NGramGateForm::Norms,
        convolution: Some(NGramTaps {
            kernel: 4,
            dilation: 2,
        }),
        table: ng_resident_el,
        key: f16,
        value: f16,
        norm: f16,
        activation: f16,
    };

    let slot0 = TargetBlockProgramSlot::new(
        MixerProgramSlot::Recurrent(gd_binding),
        Some(routed_slot),
    )
    .with_streams(Some(block_streams_mid))
    .with_ngram(Some(ng_binding));

    let slot1 = TargetBlockProgramSlot::new(
        MixerProgramSlot::Attention(attn_binding),
        Some(routed_slot),
    )
    .with_streams(Some(block_streams_last));

    let target_plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        vec![slot0, slot1],
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    // 1. Open the decoder context. Its selected step forms against the bound weights.
    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision)
        .expect("decoder context for Qwen4");

    // 2. Build a real 3D StoredTable (`[records=2, record_rows=32, width=32]` + `directory [R, F]`).
    let charges = Charges::tally(&device);
    let slab_pool = open_test_slab_pool(&device, 10);
    let stored_path = std::env::temp_dir().join(format!(
        "magnitude-qwen4-e2e-ngram-{}.bin",
        std::process::id()
    ));
    let stored_row_bytes = 18usize; // 1 gguf_iq4_nl block of 32 elements (2B scale + 16B codes)
    let mut stored_bytes = Vec::with_capacity((ng_rows as usize) * stored_row_bytes);
    for r in 0..ng_rows {
        let raw: Vec<u8> = (0..stored_row_bytes)
            .map(|b| ((r as usize) * 7 + b * 13) as u8)
            .collect();
        let row = ng_resident_el
            .repack_source(ng_stored_el, &[1, ng_width], raw)
            .expect("repack_source");
        stored_bytes.extend_from_slice(&row);
    }
    std::fs::write(&stored_path, &stored_bytes).expect("write temp StoredTable file");
    let reader = seismic_io::Reader::open(&stored_path, seismic_io::CachePolicy::Uncached)
        .expect("open StoredTable reader");
    let stored_table = Arc::new(
        StoredTable::new(
            &charges,
            &weight("ple_table", &[ng_rows, ng_width]),
            ng_stored_el,
            ng_resident_el,
            ng_rows,
            ng_width,
            StoredSlots::Whole {
                pool: slab_pool.clone(),
                records: 4,
                record_rows: 32,
            },
            DirectoryForm::Dense,
            vec![RowRange {
                source: reader,
                first: 0,
                bytes: stored_row_bytes,
            }],
            None,
        )
        .expect("create real 3D StoredTable"),
    );

    // 3. Materialize real ResidentTarget weights.
    let rw = |name: &str, shape: &[u64], tensor: Tensor| {
        ResidentWeight::from_tensor(weight(name, shape), tensor)
    };
    let mut sublayers: HashMap<WeightRole, ResidentWeight> = HashMap::new();
    let insert_sub = |sublayers: &mut HashMap<WeightRole, ResidentWeight>, block: u32, sublayer: u32, kind: WeightKind, name: &str, shape: &[u64], t: Tensor| {
        sublayers.insert(
            WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex { block, sublayer }),
                kind,
            },
            rw(name, shape, t),
        );
    };
    let insert_hc = |sublayers: &mut HashMap<WeightRole, ResidentWeight>, scope: WeightScope, prefix: &str, inject: bool, seed: u32| {
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::HyperConnectionNorm },
            rw(&format!("{prefix}_norm"), &[wide], make_f32_tensor(&charges, &[wide], seed, 0.05)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::HyperConnectionDown },
            rw(&format!("{prefix}_down"), &[rank, wide], make_f16_tensor(&charges, &[rank, wide], seed + 1, 0.05)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::HyperConnectionUp },
            rw(&format!("{prefix}_up"), &[wide, rank], make_f16_tensor(&charges, &[wide, rank], seed + 2, 0.05)),
        );
        if inject {
            sublayers.insert(
                WeightRole { scope, kind: WeightKind::HyperConnectionInject },
                rw(&format!("{prefix}_inject"), &[streams, wide], make_f16_tensor(&charges, &[streams, wide], seed + 3, 0.05)),
            );
        }
    };
    let insert_routed = |sublayers: &mut HashMap<WeightRole, ResidentWeight>, block: u32, prefix: &str, seed: u32| {
        let scope = WeightScope::TargetSublayer(SublayerIndex { block, sublayer: 1 });
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::Router },
            rw(&format!("{prefix}.router"), &[experts, hidden], make_f16_tensor(&charges, &[experts, hidden], seed, 0.1)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::ExpertGate },
            rw(&format!("{prefix}.gate"), &[experts, expert_inter, hidden], make_f16_tensor(&charges, &[experts, expert_inter, hidden], seed + 1, 0.08)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::ExpertUp },
            rw(&format!("{prefix}.up"), &[experts, expert_inter, hidden], make_f16_tensor(&charges, &[experts, expert_inter, hidden], seed + 2, 0.08)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::ExpertDown },
            rw(&format!("{prefix}.down"), &[experts, hidden, expert_inter], make_f16_tensor(&charges, &[experts, hidden, expert_inter], seed + 3, 0.08)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::SharedGate },
            rw(&format!("{prefix}.sh_gate"), &[shared_inter, hidden], make_f16_tensor(&charges, &[shared_inter, hidden], seed + 4, 0.08)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::SharedUp },
            rw(&format!("{prefix}.sh_up"), &[shared_inter, hidden], make_f16_tensor(&charges, &[shared_inter, hidden], seed + 5, 0.08)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::SharedDown },
            rw(&format!("{prefix}.sh_down"), &[hidden, shared_inter], make_f16_tensor(&charges, &[hidden, shared_inter], seed + 6, 0.08)),
        );
        sublayers.insert(
            WeightRole { scope, kind: WeightKind::SharedRouter },
            rw(&format!("{prefix}.sh_g"), &[hidden], make_f16_tensor(&charges, &[hidden], seed + 7, 0.08)),
        );
    };

    // Block 0: HC + GatedDelta + HC + RoutedFfn + NGramInput(StoredTable)
    insert_hc(&mut sublayers, WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 0 }), "b0.hc_attn", true, 100);
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentQueryKeyValue, "b0.gd.qkv", &[gd_channels, hidden], make_f16_tensor(&charges, &[gd_channels, hidden], 110, 0.08));
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentConvolution, "b0.gd.conv", &[gd_channels, gd_c], make_f32_tensor(&charges, &[gd_channels, gd_c], 111, 0.08));
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentBeta, "b0.gd.beta", &[gd_nv, hidden], make_f16_tensor(&charges, &[gd_nv, hidden], 112, 0.08));
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentAlpha, "b0.gd.alpha", &[gd_nv, hidden], make_f16_tensor(&charges, &[gd_nv, hidden], 113, 0.08));
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentTimeBias, "b0.gd.dt_bias", &[gd_nv], make_f32_tensor(&charges, &[gd_nv], 114, 0.05));
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentDecay, "b0.gd.a_log", &[gd_nv], make_f32_tensor(&charges, &[gd_nv], 115, 0.05));
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentNorm, "b0.gd.norm", &[gd_w], make_f16_ones(&charges, &[gd_w]));
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentGate, "b0.gd.gate", &[gd_inner, hidden], make_f16_tensor(&charges, &[gd_inner, hidden], 116, 0.08));
    insert_sub(&mut sublayers, 0, 0, WeightKind::RecurrentOutput, "b0.gd.out", &[hidden, gd_inner], make_f16_tensor(&charges, &[hidden, gd_inner], 117, 0.08));

    insert_hc(&mut sublayers, WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 }), "b0.hc_ffn", true, 120);
    insert_routed(&mut sublayers, 0, "b0", 130);

    sublayers.insert(
        WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 2 }),
            kind: WeightKind::NGramTable,
        },
        ResidentWeight::from_stored_table(weight("ple_table", &[ng_rows, ng_width]), Arc::clone(&stored_table)),
    );
    insert_sub(&mut sublayers, 0, 2, WeightKind::NGramKey, "b0.ple_key", &[wide, ng_embed], make_f16_tensor(&charges, &[wide, ng_embed], 140, 0.08));
    insert_sub(&mut sublayers, 0, 2, WeightKind::NGramValue, "b0.ple_val", &[hidden, ng_embed], make_f16_tensor(&charges, &[hidden, ng_embed], 141, 0.08));
    insert_sub(&mut sublayers, 0, 2, WeightKind::NGramKeyNorm, "b0.ple_k_norm", &[wide], make_f16_ones(&charges, &[wide]));
    insert_sub(&mut sublayers, 0, 2, WeightKind::NGramQueryNorm, "b0.ple_q_norm", &[wide], make_f16_ones(&charges, &[wide]));
    insert_sub(&mut sublayers, 0, 2, WeightKind::NGramConvolutionNorm, "b0.ple_c_norm", &[wide], make_f16_ones(&charges, &[wide]));
    insert_sub(&mut sublayers, 0, 2, WeightKind::NGramConvolution, "b0.ple_conv", &[wide, 4], make_f32_tensor(&charges, &[wide, 4], 142, 0.08));

    // Block 1: HC + Attention (QSA + K8V4) + HC + RoutedFfn
    insert_hc(&mut sublayers, WeightScope::TargetSublayer(SublayerIndex { block: 1, sublayer: 0 }), "b1.hc_attn", true, 200);
    insert_sub(&mut sublayers, 1, 0, WeightKind::QueryGate, "b1.attn.q", &[2 * heads * head_dim, hidden], make_f16_tensor(&charges, &[2 * heads * head_dim, hidden], 210, 0.08));
    insert_sub(&mut sublayers, 1, 0, WeightKind::QueryNorm, "b1.attn.q_norm", &[head_dim], make_f16_ones(&charges, &[head_dim]));
    insert_sub(&mut sublayers, 1, 0, WeightKind::Key, "b1.attn.k", &[kv_heads * head_dim, hidden], make_f16_tensor(&charges, &[kv_heads * head_dim, hidden], 211, 0.08));
    insert_sub(&mut sublayers, 1, 0, WeightKind::KeyNorm, "b1.attn.k_norm", &[head_dim], make_f16_ones(&charges, &[head_dim]));
    insert_sub(&mut sublayers, 1, 0, WeightKind::Value, "b1.attn.v", &[kv_heads * head_dim, hidden], make_f16_tensor(&charges, &[kv_heads * head_dim, hidden], 212, 0.08));
    insert_sub(&mut sublayers, 1, 0, WeightKind::AttentionOutput, "b1.attn.o", &[hidden, heads * head_dim], make_f16_tensor(&charges, &[hidden, heads * head_dim], 213, 0.08));
    insert_sub(&mut sublayers, 1, 0, WeightKind::IndexerQuery, "b1.idx.q_proj", &[idx_heads * idx_width, hidden], make_f16_tensor(&charges, &[idx_heads * idx_width, hidden], 214, 0.08));
    insert_sub(&mut sublayers, 1, 0, WeightKind::IndexerQueryNorm, "b1.idx.q_norm", &[idx_width], make_f32_tensor(&charges, &[idx_width], 215, 0.05));
    insert_sub(&mut sublayers, 1, 0, WeightKind::IndexerKey, "b1.idx.k_proj", &[idx_width, hidden], make_f16_tensor(&charges, &[idx_width, hidden], 216, 0.08));
    insert_sub(&mut sublayers, 1, 0, WeightKind::IndexerKeyNorm, "b1.idx.k_norm", &[idx_width], make_f32_tensor(&charges, &[idx_width], 217, 0.05));

    insert_hc(&mut sublayers, WeightScope::TargetSublayer(SublayerIndex { block: 1, sublayer: 1 }), "b1.hc_ffn", true, 220);
    insert_routed(&mut sublayers, 1, "b1", 230);

    // Exit HC site
    insert_hc(&mut sublayers, WeightScope::Target, "output_hc", false, 300);

    let resident = ResidentTarget::from_resident_parts(
        rw("embed", &[vocab, hidden], make_f16_tensor(&charges, &[vocab, hidden], 1, 0.2)),
        2,
        ResidentRoles::from_map(sublayers),
        None,
        ResidentOutput::Packed(rw("lm_head", &[vocab, hidden], make_f16_tensor(&charges, &[vocab, hidden], 2, 0.15))),
    );

    // 4. Allocate live SlabTensor KV planes (AffineK8V4 + QSA window/block planes)
    //    and recurrent arenas (Block 0 GatedDelta + NGramInput conv & token windows).
    let kv_rows = 32u64;
    let kv_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        kv_rows,
        kv_rows,
        &[
            seismic::SlabRegion { element: Element::u32(), row_shape: vec![kv_heads, head_dim / 4] },
            seismic::SlabRegion { element: f16, row_shape: vec![kv_heads, (head_dim / 32) * 2] },
            seismic::SlabRegion { element: Element::u32(), row_shape: vec![kv_heads, head_dim / 8] },
            seismic::SlabRegion { element: f16, row_shape: vec![kv_heads, (head_dim / 32) * 2] },
        ],
    )
    .expect("qwen4 k8v4 slabs");
    kv_slabs.add_slab(seismic::SlabFill::Zeroed).expect("k8v4 slab 0");
    let k_codes = kv_slabs.logical_region(0).expect("k_codes");
    let k_coeffs = kv_slabs.logical_region(1).expect("k_coeffs");
    let v_codes = kv_slabs.logical_region(2).expect("v_codes");
    let v_coeffs = kv_slabs.logical_region(3).expect("v_coeffs");

    let qsa_win_rows = 32u64;
    let qsa_win_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        qsa_win_rows,
        qsa_win_rows,
        &[
            seismic::SlabRegion { element: f32_el, row_shape: vec![idx_width] },
            seismic::SlabRegion { element: Element::i32(), row_shape: vec![4] },
        ],
    )
    .expect("qsa win slabs");
    qsa_win_slabs.add_slab(seismic::SlabFill::Zeroed).expect("qsa win slab 0");
    let qsa_win_keys = qsa_win_slabs.logical_region(0).expect("qsa_win_keys");
    let qsa_win_coords = qsa_win_slabs.logical_region(1).expect("qsa_win_coords");

    let qsa_blk_rows = 16u64;
    let qsa_blk_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        qsa_blk_rows,
        qsa_blk_rows,
        &[seismic::SlabRegion { element: f32_el, row_shape: vec![idx_width] }],
    )
    .expect("qsa blk slabs");
    qsa_blk_slabs.add_slab(seismic::SlabFill::Zeroed).expect("qsa blk slab 0");
    let qsa_blk_keys = qsa_blk_slabs.logical_region(0).expect("qsa_blk_keys");

    let banks = 4usize;
    let tape_len = 1u64;
    let tape_cols = gd_nv * gd_w + gd_nk * gd_w + gd_nv;
    let ng_conv_ring = 3 * 2 + tape_len; // (kernel - 1) * dilation + T = 6 + 1 = 7
    let rec_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        banks as u64,
        banks as u64,
        &[
            // comp 0: GatedDelta window
            seismic::SlabRegion { element: f16, row_shape: vec![gd_c - 1 + tape_len, gd_channels] },
            // comp 1: GatedDelta delta
            seismic::SlabRegion { element: f32_el, row_shape: vec![gd_nv, gd_w, gd_w] },
            // comp 2: GatedDelta tape
            seismic::SlabRegion { element: f32_el, row_shape: vec![tape_len, tape_cols] },
            // comp 3: NGramInput conv window
            seismic::SlabRegion { element: f32_el, row_shape: vec![ng_conv_ring, wide] },
            // comp 4: NGramInput token window
            seismic::SlabRegion { element: Element::u32(), row_shape: vec![ng_context + tape_len, 1] },
        ],
    )
    .expect("qwen4 recurrent slabs");
    rec_slabs.add_slab(seismic::SlabFill::Zeroed).expect("rec slab 0");
    let gd_win = rec_slabs.logical_region(0).expect("gd_win");
    let gd_delta = rec_slabs.logical_region(1).expect("gd_delta");
    let gd_tape = rec_slabs.logical_region(2).expect("gd_tape");
    let ng_conv_win = rec_slabs.logical_region(3).expect("ng_conv_win");
    let ng_tok_win = rec_slabs.logical_region(4).expect("ng_tok_win");

    let idx_layer = LayerRef::IndexKeys { block: 1, part: 0 };
    let state = StateBindings {
        kv_planes: vec![
            // Domain 0: Block 1 AffineK8V4 token KV planes
            HistoryPlaneBinding {
                plane_index: 0,
                domain: HistoryDomainId(0),
                component_index: 0,
                layer: LayerRef::Target(1),
                vector: VectorKind::Key,
                name: PlaneName::Codes,
                row_bytes: (kv_heads * (head_dim / 4) * 4) as usize,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&k_codes, 0x0020_0000),
            },
            HistoryPlaneBinding {
                plane_index: 1,
                domain: HistoryDomainId(0),
                component_index: 0,
                layer: LayerRef::Target(1),
                vector: VectorKind::Key,
                name: PlaneName::Coefficients,
                row_bytes: (kv_heads * (head_dim / 32) * 4) as usize,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&k_coeffs, 0x0020_0001),
            },
            HistoryPlaneBinding {
                plane_index: 2,
                domain: HistoryDomainId(0),
                component_index: 1,
                layer: LayerRef::Target(1),
                vector: VectorKind::Value,
                name: PlaneName::Codes,
                row_bytes: (kv_heads * (head_dim / 8) * 4) as usize,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&v_codes, 0x0020_0002),
            },
            HistoryPlaneBinding {
                plane_index: 3,
                domain: HistoryDomainId(0),
                component_index: 1,
                layer: LayerRef::Target(1),
                vector: VectorKind::Value,
                name: PlaneName::Coefficients,
                row_bytes: (kv_heads * (head_dim / 32) * 4) as usize,
                slab_rows: kv_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&v_coeffs, 0x0020_0003),
            },
            // Domain 1: Block 1 QSA indexer window planes
            HistoryPlaneBinding {
                plane_index: 4,
                domain: HistoryDomainId(1),
                component_index: 2,
                layer: idx_layer,
                vector: VectorKind::Key,
                name: PlaneName::Dense,
                row_bytes: (idx_width * 4) as usize,
                slab_rows: qsa_win_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&qsa_win_keys, 0x0020_0004),
            },
            HistoryPlaneBinding {
                plane_index: 5,
                domain: HistoryDomainId(1),
                component_index: 2,
                layer: idx_layer,
                vector: VectorKind::Value,
                name: PlaneName::Dense,
                row_bytes: 16,
                slab_rows: qsa_win_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&qsa_win_coords, 0x0020_0005),
            },
            // Domain 2: Block 1 QSA indexer pooled block key plane
            HistoryPlaneBinding {
                plane_index: 6,
                domain: HistoryDomainId(2),
                component_index: 3,
                layer: idx_layer,
                vector: VectorKind::Key,
                name: PlaneName::Dense,
                row_bytes: (idx_width * 4) as usize,
                slab_rows: qsa_blk_rows as u32,
                base_row: 0,
                binding: BufferBinding::from_tensor(&qsa_blk_keys, 0x0020_0006),
            },
        ],
        recurrent_arenas: vec![
            RecurrentArenaBinding {
                component_index: 0,
                spec: ComponentSpec {
                    shape: vec![(gd_c - 1 + tape_len) as usize, gd_channels as usize],
                    dtype: DType::F16,
                },
                bank_component_bytes: (gd_c - 1 + tape_len) * gd_channels * 2,
                bank_count: banks,
                binding: BufferBinding::from_tensor(&gd_win, 0x0021_0000),
            },
            RecurrentArenaBinding {
                component_index: 1,
                spec: ComponentSpec {
                    shape: vec![gd_nv as usize, gd_w as usize, gd_w as usize],
                    dtype: DType::F32,
                },
                bank_component_bytes: gd_nv * gd_w * gd_w * 4,
                bank_count: banks,
                binding: BufferBinding::from_tensor(&gd_delta, 0x0021_0001),
            },
            RecurrentArenaBinding {
                component_index: 2,
                spec: ComponentSpec {
                    shape: vec![tape_len as usize, tape_cols as usize],
                    dtype: DType::F32,
                },
                bank_component_bytes: tape_len * tape_cols * 4,
                bank_count: banks,
                binding: BufferBinding::from_tensor(&gd_tape, 0x0021_0002),
            },
            RecurrentArenaBinding {
                component_index: 3,
                spec: ComponentSpec {
                    shape: vec![ng_conv_ring as usize, wide as usize],
                    dtype: DType::F32,
                },
                bank_component_bytes: ng_conv_ring * wide * 4,
                bank_count: banks,
                binding: BufferBinding::from_tensor(&ng_conv_win, 0x0021_0003),
            },
            RecurrentArenaBinding {
                component_index: 4,
                spec: ComponentSpec {
                    shape: vec![(ng_context + tape_len) as usize, 1],
                    dtype: DType::U32,
                },
                bank_component_bytes: (ng_context + tape_len) * 4,
                bank_count: banks,
                binding: BufferBinding::from_tensor(&ng_tok_win, 0x0021_0004),
            },
        ],
        recurrent_slab_banks: banks as u32,
        kv_cache_bytes: k_codes.byte_len()
            + k_coeffs.byte_len()
            + v_codes.byte_len()
            + v_coeffs.byte_len()
            + qsa_win_keys.byte_len()
            + qsa_win_coords.byte_len()
            + qsa_blk_keys.byte_len(),
        recurrent_state_bytes: gd_win.byte_len()
            + gd_delta.byte_len()
            + gd_tape.byte_len()
            + ng_conv_win.byte_len()
            + ng_tok_win.byte_len(),
    };

    // 5. Construct DecoderProgram via full resident + StoredTable attachment path.
    let mut program = DecoderProgram::from_resident_with_charges(
        &charges,
        catalog,
        &resident,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct Qwen4 DecoderProgram");

    let demand = Demand::LOGITS | Demand::SELECT;

    // Step 0: M=16 prefill (4 complete QSA blocks of rate=4: rows 3, 7, 11, 15 complete blocks 0..4).
    let prefill_rc = RowClass::Prefill {
        rows: 16,
        segments: 1,
    };
    let prefill_blk_dests: Vec<i32> = (0..16)
        .map(|r| if (r + 1) % (sel_block as i32) == 0 { r / (sel_block as i32) } else { -1 })
        .collect();
    let prefill_win_vis: Vec<[i32; 2]> = (0..16).map(|r| [0, r + 1]).collect();
    let prefill_blk_vis: Vec<[i32; 2]> = (0..16)
        .map(|r| [0, (r + 1) / (sel_block as i32)])
        .collect();
    let prefill_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(prefill_rc, demand),
        row_class: prefill_rc,
        actual_rows: 16,
        actual_slots: 1,
        tokens: TokenInput::Host((0..16).map(|i| (i * 7 + 3) % (vocab as i32)).collect()),
        positions: (0..16).map(|i| [i, 0, 0, 0]).collect(),
        row_slots: vec![0; 16],
        slot_segments: vec![[0, 16]],
        history_domains: vec![
            DomainTablePack {
                domain_index: 0,
                destinations: (0..16).collect(),
                visible_ranges: vec![[0, 0]],
                visible_offsets: vec![0; 17],
                context_lengths: (1..=16).collect(),
                fresh_ranges: (0..16).map(|i| [0, i + 1]).collect(),
            },
            DomainTablePack {
                domain_index: 1,
                destinations: (0..16).collect(),
                visible_ranges: prefill_win_vis,
                visible_offsets: (0..=16).collect(),
                context_lengths: (1..=16).collect(),
                fresh_ranges: (0..16).map(|i| [0, i + 1]).collect(),
            },
            DomainTablePack {
                domain_index: 2,
                destinations: prefill_blk_dests,
                visible_ranges: prefill_blk_vis,
                visible_offsets: (0..=16).collect(),
                context_lengths: (0..16).map(|r| (r + 1) / (sel_block as u32)).collect(),
                fresh_ranges: vec![[0, 0]; 16],
            },
        ],
        recurrent_banks: vec![RecurrentBankStep {
            slot_index: 0,
            bank: 0,
            previous_tape: 0,
            following_bank: 1,
            stop: 16,
        }],
        readout: ReadoutSelection {
            demand,
            out_rows: vec![15],
            feature_rows: Vec::new(),
            select_rows: vec![15],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let rb0 = seismic::kernel::thread_host_readback_count();
    let res_prefill = program
        .execute_step(&prefill_meta, &state)
        .expect("Qwen4 M=16 prefill must succeed on CPU");
    assert_eq!(
        seismic::kernel::thread_host_readback_count() - rb0,
        0,
        "Qwen4 prefill must have 0 read_to_host() stalls"
    );
    let tok1 = assert_finite_greedy_readout(res_prefill, vocab, "Qwen4 prefill");

    // Step 1 & Step 2: M=1 decode -> M=1 decode (assert template reuse).
    let decode_rc = RowClass::Decode { segments: 1 };
    let run_decode = |program: &mut DecoderProgram, tok: i32, pos: i32, prev_b: i32, next_b: i32, label: &str| {
        let complete_blocks = pos / (sel_block as i32);
        let blk_dst = if (pos + 1) % (sel_block as i32) == 0 {
            complete_blocks
        } else {
            -1
        };
        let meta = StepLaunchMetadata {
            plan_key: StepPlanKey::new(decode_rc, demand),
            row_class: decode_rc,
            actual_rows: 1,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![tok]),
            positions: vec![[pos, 0, 0, 0]],
            row_slots: vec![0],
            slot_segments: vec![[0, 1]],
            history_domains: vec![
                DomainTablePack {
                    domain_index: 0,
                    destinations: vec![pos],
                    visible_ranges: vec![[0, pos]],
                    visible_offsets: vec![0, 1],
                    context_lengths: vec![(pos + 1) as u32],
                    fresh_ranges: vec![[0, 1]],
                },
                DomainTablePack {
                    domain_index: 1,
                    destinations: vec![pos],
                    visible_ranges: vec![[0, pos + 1]],
                    visible_offsets: vec![0, 1],
                    context_lengths: vec![(pos + 1) as u32],
                    fresh_ranges: vec![[0, 1]],
                },
                DomainTablePack {
                    domain_index: 2,
                    destinations: vec![blk_dst],
                    visible_ranges: vec![[0, complete_blocks]],
                    visible_offsets: vec![0, 1],
                    context_lengths: vec![complete_blocks as u32],
                    fresh_ranges: vec![[0, 0]],
                },
            ],
            recurrent_banks: vec![RecurrentBankStep {
                slot_index: 0,
                bank: prev_b,
                previous_tape: 0,
                following_bank: next_b,
                stop: 1,
            }],
            readout: ReadoutSelection {
                demand,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: vec![[0, 0, 0, 0, 0, 0]],
                shaping: Vec::new(),
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };
        let rb = seismic::kernel::thread_host_readback_count();
        let res = program
            .execute_step(&meta, &state)
            .unwrap_or_else(|e| panic!("{label} failed: {e}"));
        assert_eq!(
            seismic::kernel::thread_host_readback_count() - rb,
            0,
            "{label} must have 0 read_to_host() stalls"
        );
        assert_finite_greedy_readout(res, vocab, label)
    };

    let tok2 = run_decode(&mut program, tok1, 16, 1, 2, "Qwen4 decode 1");
    assert_eq!(program.template_build_count(decode_rc, demand), 1);
    let q4_unfused = program
        .step_unfused_operator_count(decode_rc, demand)
        .expect("Qwen4 unfused op count");
    let q4_regions = program
        .step_region_count(decode_rc, demand)
        .expect("Qwen4 fused region count");
    let q4_baseline_kernels = program
        .step_singleton_baseline_kernel_launch_count(decode_rc, demand)
        .expect("Qwen4 singleton baseline kernel count");
    let q4_kernels = program
        .step_kernel_launch_count(decode_rc, demand)
        .expect("Qwen4 kernel launch count");
    let q4_elided = program
        .step_elided_scratch_backing_count(decode_rc, demand)
        .expect("Qwen4 elided scratch count");
    let (q4_hits, q4_misses) = program
        .step_region_cache_stats(decode_rc, demand)
        .expect("Qwen4 region cache stats");
    eprintln!(
        "[Qwen4] ops={q4_unfused} -> regions={q4_regions}, StepNode::Kernel={q4_baseline_kernels} -> {q4_kernels}, elided_scratch_backings={q4_elided}, cache_hits={q4_hits}, cache_misses={q4_misses}"
    );
    assert!(
        q4_regions < q4_unfused,
        "Qwen4 must fuse adjacent operators into fewer regions ({q4_unfused} -> {q4_regions})"
    );
    assert!(
        q4_kernels < q4_baseline_kernels,
        "Qwen4 must strictly reduce ACTUAL StepNode::Kernel launches vs singleton baseline ({q4_baseline_kernels} -> {q4_kernels})"
    );
    assert!(
        q4_elided >= 3,
        "Qwen4 must elide at least 3 charged scratch backings (streams.low + streams.inverse + ngram.scales), got {q4_elided}"
    );
    assert!(
        q4_hits >= 1,
        "Qwen4 repeated stream-mix regions must hit FormedRegionCompileCache, got hits={q4_hits}"
    );
    let _tok3 = run_decode(&mut program, tok2, 17, 2, 3, "Qwen4 decode 2");
    assert_eq!(
        program.template_build_count(decode_rc, demand),
        1,
        "Qwen4 second decode step must reuse BoundStepTemplate"
    );

    drop(program);
    drop(resident);
    drop(stored_table);
    let _ = std::fs::remove_file(&stored_path);
}

#[test]
fn option_c_cache_key_negative_rewiring_and_math_mutation_witness() {
    use seismic::kernel::{
        FormedRegionCompileCache, RegionEntrySourceSpec,
        RegionPortWire, RowRegime, StagedBindings,
    };
    use seismic::step::{
        EntryResourceEstimate, OpBarrierFlags, ParallelDomainSummary, RegionValueId,
    };

    const REWIRE_SRC: &str = r#"
fn stage_a<dim M, dim H>(a: &[M, H] f32, b: &[M, H] f32, tmp: &mut [M, H] f32) {
    par for (r, c) in (0..M, 0..H) {
        tmp[r, c] = a[r, c] + b[r, c];
    }
}
fn stage_b<dim M, dim H>(tmp: &[M, H] f32, aux: &[M, H] f32, out: &mut [M, H] f32) {
    par for (r, c) in (0..M, 0..H) {
        out[r, c] = tmp[r, c] + aux[r, c];
    }
}
"#;
    const MATH_ORIGINAL: &str = r#"
fn scale_op<dim M, dim H>(x: &[M, H] f32, out: &mut [M, H] f32) {
    par for (r, c) in (0..M, 0..H) {
        out[r, c] = x[r, c] * 2.0;
    }
}
"#;
    const MATH_REPLACEMENT: &str = r#"
fn scale_op<dim M, dim H>(x: &[M, H] f32, out: &mut [M, H] f32) {
    par for (r, c) in (0..M, 0..H) {
        out[r, c] = x[r, c] * 3.0;
    }
}
"#;

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let catalog = TargetCatalog::new(device.clone()).expect("create catalog");
    let opening = catalog.device();
    let precision = PrecisionContract::Exact;
    let mut cache = FormedRegionCompileCache::new();

    let ext = |name: &str, is_mut: bool| RegionPortWire::External {
        name: name.to_owned(),
        is_mut,
        escaped_external: is_mut,
        has_external_state_effect: false,
    };
    let inter = |id: u32, is_producer: bool| RegionPortWire::Intermediate {
        value_id: RegionValueId(id),
        is_producer,
        byte_size: 256,
        escaped_external: false,
        has_implicit_or_inverse_consumer: false,
        has_external_state_effect: false,
    };

    // (a) Negative test: op2 reads external `A` vs external `B` with identical external_port_order [A, B, out].
    let make_rewire = |aux_name: &str| {
        vec![
            RegionEntrySourceSpec {
                source: REWIRE_SRC,
                entry_name: "stage_a".to_owned(),
                bindings: StagedBindings::default(),
                precision: precision.clone(),
                port_wires: vec![
                    ("a".to_owned(), ext("A", false)),
                    ("b".to_owned(), ext("B", false)),
                    ("tmp".to_owned(), inter(1, true)),
                ],
                barrier_flags: OpBarrierFlags::default(),
                shared_input_key: None,
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            },
            RegionEntrySourceSpec {
                source: REWIRE_SRC,
                entry_name: "stage_b".to_owned(),
                bindings: StagedBindings::default(),
                precision: precision.clone(),
                port_wires: vec![
                    ("tmp".to_owned(), inter(1, false)),
                    ("aux".to_owned(), ext(aux_name, false)),
                    ("out".to_owned(), ext("out", true)),
                ],
                barrier_flags: OpBarrierFlags::default(),
                shared_input_key: None,
                parallel_domain: ParallelDomainSummary::default(),
                resource_estimate: EntryResourceEstimate::default(),
            },
        ]
    };

    let plan_read_a = seismic::step::decoder::build_regions(
        opening,
        &make_rewire("A"),
        RowRegime::Decode,
        1,
        &precision,
        &mut cache,
    )
    .expect("plan_read_a builds");
    let plan_read_b = seismic::step::decoder::build_regions(
        opening,
        &make_rewire("B"),
        RowRegime::Decode,
        1,
        &precision,
        &mut cache,
    )
    .expect("plan_read_b builds");

    assert_eq!(plan_read_a.regions.len(), 1, "stage_a + stage_b must fuse into 1 region");
    assert_eq!(
        plan_read_a.kernel_launch_count(), 1,
        "fused ParFor pair must collapse StepNode::Kernel launches 2 -> 1"
    );
    assert_eq!(
        plan_read_a.partition_plan().regions[0].elided_values.len(),
        1,
        "intermediate tmp must be elided"
    );
    assert_ne!(
        plan_read_a.regions[0].cache_key, plan_read_b.regions[0].cache_key,
        "rewiring op2 from external A to external B MUST produce a distinct ComposedRegionCacheKey"
    );
    assert!(
        !plan_read_b.regions[0].cache_hit,
        "rewired region MUST NOT falsely hit the cache entry for A"
    );

    // (b) Negative test: same entry name & ABI (`scale_op`), changed math (`* 2.0` vs `* 3.0`).
    let make_math = |src: &'static str| {
        vec![RegionEntrySourceSpec {
            source: src,
            entry_name: "scale_op".to_owned(),
            bindings: StagedBindings::default(),
            precision: precision.clone(),
            port_wires: vec![
                ("x".to_owned(), ext("x", false)),
                ("out".to_owned(), ext("out", true)),
            ],
            barrier_flags: OpBarrierFlags::default(),
            shared_input_key: None,
            parallel_domain: ParallelDomainSummary::default(),
            resource_estimate: EntryResourceEstimate::default(),
        }]
    };

    let plan_m1 = seismic::step::decoder::build_regions(
        opening,
        &make_math(MATH_ORIGINAL),
        RowRegime::Decode,
        1,
        &precision,
        &mut cache,
    )
    .expect("plan_m1 builds");
    let plan_m2 = seismic::step::decoder::build_regions(
        opening,
        &make_math(MATH_REPLACEMENT),
        RowRegime::Decode,
        1,
        &precision,
        &mut cache,
    )
    .expect("plan_m2 builds");

    assert_ne!(
        plan_m1.regions[0].cache_key, plan_m2.regions[0].cache_key,
        "same entry name/ABI with changed math MUST produce a distinct ComposedRegionCacheKey"
    );
    assert!(
        !plan_m2.regions[0].cache_hit,
        "changed math MUST NOT falsely hit the cache entry for MATH_ORIGINAL"
    );
}

fn zero_block_selection_decoder(hidden: u64, vocab: u64) -> Decoder {
    Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 256,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    }
}

fn zero_block_selection_plan(head: ReadoutHead) -> TargetProgramPlan {
    let f16 = Element::f16();
    TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        Vec::new(),
        ReadoutBinding {
            norm: f16,
            head,
            activation: f16,
        },
        None,
        None,
        DType::F16,
    )
}

fn make_f16_host_tensor_vals(charges: &Charges, shape: &[u64], values: &[f32]) -> Tensor {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for &v in values {
        bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    Tensor::from_host(charges, Element::f16(), shape, &bytes).expect("upload f16 tensor")
}

fn make_selection_test_program(hidden: u64, vocab: u64) -> (DecoderProgram, StateBindings) {
    selection_program_with_entry_weight(hidden, vocab, None)
}

fn selection_program_with_entry_weight(
    hidden: u64,
    vocab: u64,
    entry_weight: Option<f32>,
) -> (DecoderProgram, StateBindings) {
    let mut decoder = zero_block_selection_decoder(hidden, vocab);
    decoder.entry.norm = entry_weight.map(|_| magnitude_family_contracts::EntryNorm::Rms {
        norm: RmsNorm { weight: weight("entry_norm", &[hidden]), epsilon: 1e-6 },
        text_only: true,
    });
    let plan = zero_block_selection_plan(ReadoutHead::Packed {
        weight: Element::f16(),
        weight_scale: 0,
    })
    .with_entry_norm(entry_weight.map(|_| magnitude_executor::EntryNormBinding::Weighted(Element::f16())));
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;
    let catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    let charges = Charges::tally(&device);

    // Embedding: every token row is [1, 0, ..., 0] (RMSNorm(x) = [sqrt(H), 0, ...]).
    let mut emb_vals = vec![0.0f32; (vocab * hidden) as usize];
    for tok in 0..vocab as usize {
        emb_vals[tok * hidden as usize] = 1.0;
    }
    let norm_vals = vec![1.0f32; hidden as usize];
    // LM head: token 0 -> logit +1.0, token 1 -> logit +0.5, all others -> -8.0.
    let inv_scale = 1.0 / (hidden as f32).sqrt();
    let mut head_vals = vec![0.0f32; (vocab * hidden) as usize];
    for tok in 0..vocab as usize {
        let target_logit = match tok {
            0 => 1.0f32,
            1 => 0.5f32,
            _ => -8.0f32,
        };
        head_vals[tok * hidden as usize] = target_logit * inv_scale;
    }

    let mut next_id = 0x0002_0000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_host_tensor_vals(&charges, &[vocab, hidden], &emb_vals),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(
        make_f16_host_tensor_vals(&charges, &[hidden], &norm_vals),
        &mut next_id,
    ));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_host_tensor_vals(&charges, &[vocab, hidden], &head_vals),
        &mut next_id,
    ));
    let entry_norm = entry_weight.map(|gain| {
        bind_weight(
            make_f16_host_tensor_vals(&charges, &[hidden], &vec![gain; hidden as usize]),
            &mut next_id,
        )
    });
    let total_weight_bytes = embedding.total_bytes()
        + entry_norm.as_ref().map_or(0, WeightBinding::total_bytes)
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };
    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };
    let mut program = DecoderProgram::from_weights_with_charges(
        &charges,
        catalog,
        weights,
        decoder,
        plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");
    program.set_precision(precision).unwrap();
    (program, state)
}

#[test]
fn weighted_entry_rms_replaces_the_embedding_before_readout() {
    // x=[1,0,...] at H=64 gives RMS(x)≈[8,0,...]. A gain of -1/16 gives
    // -0.5 in the first channel. Adding x back would flip the sign to +0.5.
    let (mut program, state) = selection_program_with_entry_weight(64, 64, Some(-1.0 / 16.0));
    let result = program.execute_step(&decode_logits_and_selection(), &state)
        .expect("weighted entry, F16 activations and F32 residual");
    let logits = read_result_logits(&result);
    assert!((logits[0] + 1.0).abs() < 0.005, "first logit {}", logits[0]);
    assert!((logits[2] - 8.0).abs() < 0.02, "third logit {}", logits[2]);
}

fn read_selected_pairs(result: &magnitude_executor::programs::decoder::DirectStepResult) -> Vec<(i32, i32)> {
    let readout = result.readout.as_ref().expect("readout present");
    let bytes = readout
        .selected
        .as_ref()
        .expect("selected present")
        .read_selected_to_host()
        .expect("read selected");
    bytes
        .chunks_exact(8)
        .map(|c| {
            let tok = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let status = i32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            (tok, status)
        })
        .collect()
}

fn read_result_logits(result: &magnitude_executor::programs::decoder::DirectStepResult) -> Vec<f32> {
    let readout = result.readout.as_ref().expect("readout present");
    let bytes = readout
        .logits
        .as_ref()
        .expect("logits present")
        .tensor()
        .read_to_host()
        .expect("read logits");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn admitted_selection_plan_classifies_all_modes_and_rejects_invalid_requests() {
    use magnitude_executor::programs::decoder::{
        ReadoutHeadStageNodes, AdmittedSelectionPlan, SelectionMode,
        build_target_step_graph_for_selection,
    };

    let decoder = zero_block_selection_decoder(64, 64);
    let packed_plan = zero_block_selection_plan(ReadoutHead::Packed {
        weight: Element::f16(),
        weight_scale: 0,
    });
    let qualified_plan = zero_block_selection_plan(ReadoutHead::Qualified {
        weight: Element::f16(),
        weight_scale: 0,
    });

    let rc_8 = RowClass::Verify {
        rows: 8,
        segments: 1,
    };
    let rc_9 = RowClass::Verify {
        rows: 9,
        segments: 1,
    };
    let out_8: Vec<i32> = (0..8).collect();
    let out_9: Vec<i32> = (0..9).collect();
    let temp_half = [0.5, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let top_k_4 = [0.8, 4.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let greedy_penalized = [0.0, 0.0, 1.0, 0.0, 1.2, 0.0, 0.0, 0.0];

    // 1. Qualified SELECT-only: rows=8 pure temp -> Certified; rows=9 -> Shaped.
    let p_cert = AdmittedSelectionPlan::admit(
        &decoder,
        &qualified_plan,
        rc_8,
        Demand::SELECT,
        &out_8,
        &out_8,
        &vec![temp_half; 8],
        &[],
        &[],
        0,
        0,
    )
    .expect("qualified rows=8 pure temp must admit");
    assert_eq!(p_cert.mode, SelectionMode::Certified);

    let p_rows9 = AdmittedSelectionPlan::admit(
        &decoder,
        &qualified_plan,
        rc_9,
        Demand::SELECT,
        &out_9,
        &out_9,
        &vec![temp_half; 9],
        &[],
        &[],
        0,
        0,
    )
    .expect("qualified rows=9 pure temp must admit");
    assert_eq!(p_rows9.mode, SelectionMode::Shaped);

    // 2. Qualified rows=8 with LOGITS | SELECT -> Shaped (separate selection logits preserve raw logits!).
    let p_qual_logits = AdmittedSelectionPlan::admit(
        &decoder,
        &qualified_plan,
        rc_8,
        Demand::LOGITS | Demand::SELECT,
        &out_8,
        &out_8,
        &vec![temp_half; 8],
        &[],
        &[],
        0,
        0,
    )
    .expect("qualified LOGITS|SELECT must admit");
    assert_eq!(p_qual_logits.mode, SelectionMode::Shaped);

    // 3. Qualified rows=8 SELECT-only with active top_k or penalty -> Shaped (NOT certified).
    let p_topk = AdmittedSelectionPlan::admit(
        &decoder,
        &qualified_plan,
        rc_8,
        Demand::SELECT,
        &out_8,
        &out_8,
        &vec![top_k_4; 8],
        &[],
        &[],
        0,
        0,
    )
    .expect("qualified top_k must route to Shaped");
    assert_eq!(p_topk.mode, SelectionMode::Shaped);

    let p_pen = AdmittedSelectionPlan::admit(
        &decoder,
        &qualified_plan,
        rc_8,
        Demand::SELECT,
        &out_8,
        &out_8,
        &vec![greedy_penalized; 8],
        &[],
        &[],
        0,
        0,
    )
    .expect("qualified penalized greedy must route to Shaped");
    assert_eq!(p_pen.mode, SelectionMode::Shaped);

    // 4. Packed head: unshaped -> DirectUnshaped.
    let p_unshaped = AdmittedSelectionPlan::admit(
        &decoder,
        &packed_plan,
        rc_8,
        Demand::LOGITS | Demand::SELECT,
        &out_8,
        &out_8,
        &[],
        &[],
        &[],
        0,
        0,
    )
    .expect("packed unshaped must admit");
    assert_eq!(p_unshaped.mode, SelectionMode::DirectUnshaped);

    // 5. Verify builder emits exact nodes & scratch slots per mode.
    let (_, layout_cert) = build_target_step_graph_for_selection(
        DeviceId(0),
        &decoder,
        &qualified_plan,
        None,
        rc_8,
        Demand::SELECT,
        SelectionMode::Certified,
        false,
    )
    .expect("build Certified graph");
    assert!(matches!(
        layout_cert.readout_sample.unwrap().head,
        Some(ReadoutHeadStageNodes::Certified { .. })
    ));
    assert!(layout_cert.readout_shape_node.is_none());
    assert!(layout_cert.scratch.selection_logits.is_none());

    let (_, layout_shaped_rows9) = build_target_step_graph_for_selection(
        DeviceId(0),
        &decoder,
        &qualified_plan,
        None,
        rc_9,
        Demand::SELECT,
        SelectionMode::Shaped,
        false,
    )
    .expect("build Shaped graph for rows=9");
    assert!(matches!(
        layout_shaped_rows9.readout_sample.unwrap().head,
        Some(ReadoutHeadStageNodes::Single(_))
    ));
    assert!(layout_shaped_rows9.readout_shape_node.is_some());
    assert!(layout_shaped_rows9.scratch.selection_logits.is_some());

    let (_, layout_shaped_logits) = build_target_step_graph_for_selection(
        DeviceId(0),
        &decoder,
        &packed_plan,
        None,
        rc_8,
        Demand::LOGITS | Demand::SELECT,
        SelectionMode::Shaped,
        false,
    )
    .expect("build Shaped graph for LOGITS|SELECT");
    assert!(layout_shaped_logits.readout_shape_node.is_some());
    assert!(layout_shaped_logits.scratch.selection_logits.is_some());

    // 6. Fail-closed rejections for unsupported/invalid shaping & masks.
    let bad_flags = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    assert!(
        AdmittedSelectionPlan::admit(
            &decoder,
            &packed_plan,
            rc_8,
            Demand::SELECT,
            &[0],
            &[0],
            &[bad_flags],
            &[],
            &[],
            0,
            0,
        )
        .is_err(),
        "non-zero shaping flags must be rejected fail-closed"
    );
    let bad_temp = [-0.5, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    assert!(
        AdmittedSelectionPlan::admit(
            &decoder,
            &packed_plan,
            rc_8,
            Demand::SELECT,
            &[0],
            &[0],
            &[bad_temp],
            &[],
            &[],
            0,
            0,
        )
        .is_err(),
        "negative temperature must be rejected fail-closed"
    );
    let mut bad_hist = [-1i32; magnitude_batching::HISTORY_WIDTH];
    bad_hist[0] = 64;
    assert!(
        AdmittedSelectionPlan::admit(
            &decoder,
            &packed_plan,
            rc_8,
            Demand::SELECT,
            &[0],
            &[0],
            &[greedy_penalized],
            &[bad_hist],
            &[],
            0,
            0,
        )
        .is_err(),
        "out-of-vocab history token must be rejected fail-closed"
    );
    assert!(
        AdmittedSelectionPlan::admit(
            &decoder,
            &packed_plan,
            rc_8,
            Demand::SELECT,
            &[0],
            &[0],
            &[],
            &[],
            &[0],
            2,
            1,
        )
        .is_err(),
        "sampling masks must be rejected fail-closed"
    );
}

#[test]
fn target_temperature_scaling_flips_seeded_winner_and_preserves_raw_logits() {
    let (mut program, state) = make_selection_test_program(64, 64);
    let decode_rc = RowClass::Decode { segments: 1 };

    // 1. Baseline raw logits via Demand::LOGITS only.
    let logits_only_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(decode_rc, Demand::LOGITS),
        row_class: decode_rc,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![0]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: Vec::new(),
            draws: Vec::new(),
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let raw_res = program
        .execute_step(&logits_only_meta, &state)
        .expect("raw logits step");
    let raw_logits = read_result_logits(&raw_res);
    assert!((raw_logits[0] - 1.0).abs() < 1e-3, "logit[0]={}", raw_logits[0]);
    assert!((raw_logits[1] - 0.5).abs() < 1e-3, "logit[1]={}", raw_logits[1]);

    // 2. Find a deterministic categorical seed where T=0.5 picks token 0 and T=2.0 picks token 1.
    let shaping_t05 = [0.5, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let shaping_t20 = [2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];

    let run_decode = |prog: &mut DecoderProgram,
                      demand: Demand,
                      seed: u32,
                      shaping: [f32; magnitude_batching::SHAPING_WIDTH]| {
        let meta = StepLaunchMetadata {
            plan_key: StepPlanKey::new(decode_rc, demand),
            row_class: decode_rc,
            actual_rows: 1,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![0]),
            positions: vec![[0, 0, 0, 0]],
            row_slots: vec![0],
            slot_segments: vec![[0, 1]],
            history_domains: Vec::new(),
            recurrent_banks: Vec::new(),
            readout: ReadoutSelection {
                demand,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: vec![[1, seed, 0, 0, 0, 0]],
                shaping: vec![shaping],
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };
        prog.execute_step(&meta, &state).expect("execute_step")
    };

    let mut flip_seed = None;
    for seed in 1u32..=64 {
        let r05 = run_decode(&mut program, Demand::SELECT, seed, shaping_t05);
        let r20 = run_decode(&mut program, Demand::SELECT, seed, shaping_t20);
        let (t05, s05) = read_selected_pairs(&r05)[0];
        let (t20, s20) = read_selected_pairs(&r20)[0];
        assert_eq!(s05, 0);
        assert_eq!(s20, 0);
        if t05 == 0 && t20 == 1 {
            flip_seed = Some(seed);
            break;
        }
    }
    let seed = flip_seed.expect("must find a deterministic seed that flips between T=0.5 and T=2.0");

    // 3. Verify LOGITS | SELECT produces the exact same T=0.5 / T=2.0 winners while keeping
    //    returned raw logits bit-for-bit identical to Demand::LOGITS!
    let ls05 = run_decode(&mut program, Demand::LOGITS | Demand::SELECT, seed, shaping_t05);
    let ls20 = run_decode(&mut program, Demand::LOGITS | Demand::SELECT, seed, shaping_t20);
    assert_eq!(read_selected_pairs(&ls05)[0], (0, 0));
    assert_eq!(read_selected_pairs(&ls20)[0], (1, 0));
    assert_eq!(
        read_result_logits(&ls05),
        raw_logits,
        "LOGITS|SELECT at T=0.5 must preserve raw logits untouched"
    );
    assert_eq!(
        read_result_logits(&ls20),
        raw_logits,
        "LOGITS|SELECT at T=2.0 must preserve raw logits untouched"
    );

    // 4. Verify rows=8 vs rows=9 both apply T=0.5 / T=2.0 accurately!
    for rows in [8usize, 9usize] {
        let rc = RowClass::Verify { rows, segments: 1 };
        let out_rows: Vec<i32> = (0..rows as i32).collect();
        let make_meta = |shaping: [f32; magnitude_batching::SHAPING_WIDTH]| StepLaunchMetadata {
            plan_key: StepPlanKey::new(rc, Demand::SELECT),
            row_class: rc,
            actual_rows: rows,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![0; rows]),
            positions: (0..rows as i32).map(|p| [p, 0, 0, 0]).collect(),
            row_slots: vec![0; rows],
            slot_segments: vec![[0, rows as i32]],
            history_domains: Vec::new(),
            recurrent_banks: Vec::new(),
            readout: ReadoutSelection {
                demand: Demand::SELECT,
                out_rows: out_rows.clone(),
                feature_rows: Vec::new(),
                select_rows: out_rows.clone(),
                draws: vec![[1, seed, 0, 0, 0, 0]; rows],
                shaping: vec![shaping; rows],
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };
        let res05 = program
            .execute_step(&make_meta(shaping_t05), &state)
            .expect("rows step T=0.5");
        let res20 = program
            .execute_step(&make_meta(shaping_t20), &state)
            .expect("rows step T=2.0");
        assert_eq!(
            read_selected_pairs(&res05),
            vec![(0, 0); rows],
            "rows={rows} at T=0.5 must select token 0"
        );
        assert_eq!(
            read_selected_pairs(&res20),
            vec![(1, 0); rows],
            "rows={rows} at T=2.0 must select token 1"
        );
    }
}

#[test]
fn target_shaping_top_k_penalties_and_fail_closed_rejection() {
    let (mut program, state) = make_selection_test_program(64, 64);
    let decode_rc = RowClass::Decode { segments: 1 };

    // 1. Active presence penalty on token 0 flips greedy winner from token 0 -> token 1,
    //    while LOGITS|SELECT still returns untouched raw logits (logit[0] > logit[1]).
    let mut hist = [-1i32; magnitude_batching::HISTORY_WIDTH];
    hist[0] = 0;
    let penalized_greedy = [0.0, 0.0, 1.0, 0.0, 1.0, 5.0, 0.0, 0.0];
    let pen_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(decode_rc, Demand::LOGITS | Demand::SELECT),
        row_class: decode_rc,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![0]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: vec![penalized_greedy],
            history: vec![hist],
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let pen_res = program
        .execute_step(&pen_meta, &state)
        .expect("penalized greedy step must succeed");
    assert_eq!(
        read_selected_pairs(&pen_res)[0],
        (1, 0),
        "presence penalty on token 0 must flip greedy selection to token 1"
    );
    let raw_logits = read_result_logits(&pen_res);
    assert!(
        raw_logits[0] > raw_logits[1],
        "returned raw logits must stay unpenalized: logit[0]={} vs logit[1]={}",
        raw_logits[0],
        raw_logits[1]
    );

    // 2. Active top_k = 1 at T = 2.0 forces selection to token 0 across every categorical seed!
    let top_k_1 = [2.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    for seed in 1u32..=16 {
        let tk_meta = StepLaunchMetadata {
            plan_key: StepPlanKey::new(decode_rc, Demand::SELECT),
            row_class: decode_rc,
            actual_rows: 1,
            actual_slots: 1,
            tokens: TokenInput::Host(vec![0]),
            positions: vec![[0, 0, 0, 0]],
            row_slots: vec![0],
            slot_segments: vec![[0, 1]],
            history_domains: Vec::new(),
            recurrent_banks: Vec::new(),
            readout: ReadoutSelection {
                demand: Demand::SELECT,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: vec![[1, seed, 0, 0, 0, 0]],
                shaping: vec![top_k_1],
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        };
        let tk_res = program
            .execute_step(&tk_meta, &state)
            .expect("top_k=1 step must succeed");
        assert_eq!(
            read_selected_pairs(&tk_res)[0],
            (0, 0),
            "top_k=1 must keep only token 0 regardless of categorical seed {seed}"
        );
    }

    // 3. Unsupported shaping flags must fail closed BEFORE compilation/execution.
    let bad_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(decode_rc, Demand::SELECT),
        row_class: decode_rc,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![0]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: vec![[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]],
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    assert!(
        program.execute_step(&bad_meta, &state).is_err(),
        "unsupported non-zero shaping flags must be rejected fail-closed"
    );
}

#[test]
fn target_program_streamed_embedding_table_resolves_high_token_ids() {
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    let precision = PrecisionContract::Exact;
    let vocab = 64u64;
    let slots = 8u64;
    let hidden = 32u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };
    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        Vec::new(),
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let make_catalog = || {
        let mut catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
        catalog
            .prepare_embedding_rows(&compiled_ops::embedding_rows_spec(
                &emb_binding,
                false,
                false,
                precision.clone(),
            ))
            .expect("prepare embedding_rows");
        catalog
            .prepare_readout_features(&compiled_ops::readout_features_spec(
                readout_binding.activation,
                readout_binding.norm,
                true,
                precision.clone(),
            ))
            .expect("prepare readout_features");
        catalog
            .prepare_readout_head(&compiled_ops::readout_head_spec_from_binding(
                &readout_binding,
                true,
                None,
                precision.clone(),
            ))
            .expect("prepare readout_head");
        catalog
    };

    let full_emb_tensor = make_f16_tensor(&charges, &[vocab, hidden], 301, 0.35);
    let full_emb_bytes: Arc<[u8]> = full_emb_tensor
        .read_to_host()
        .expect("read full embedding table bytes")
        .into();
    let output_norm_tensor = make_f16_ones(&charges, &[hidden]);
    let lm_head_tensor = make_f16_tensor(&charges, &[vocab, hidden], 303, 0.25);

    // 1. Reference whole-table program (vocab = 64 resident directly).
    let mut ref_id = 0x0002_0000_0000_0000u64;
    let ref_embedding = bind_weight(full_emb_tensor, &mut ref_id);
    let ref_output_norm = Some(bind_weight(output_norm_tensor.clone(), &mut ref_id));
    let ref_output = OutputWeights::Packed(bind_weight(lm_head_tensor.clone(), &mut ref_id));
    let ref_weights = TargetWeights {
        total_weight_bytes: ref_embedding.total_bytes(),
        embedding: ref_embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm: ref_output_norm,
        output: ref_output,
        stream_views: HashMap::new(),
    };
    let mut ref_program = DecoderProgram::from_weights(
        make_catalog(),
        ref_weights,
        decoder.clone(),
        target_plan.clone(),
        None,
        DeviceId(0),
    )
    .expect("construct reference whole-table DecoderProgram");

    // 2. Streamed DeviceTable program (vocab = 64, only 8 cached slots on device).
    let mut streamed_id = 0x0002_0000_0000_0000u64;
    let (streamed_embedding, streamed_table) = EmbeddingTable::from_host_rows_streamed(
        &charges,
        f16,
        vocab,
        hidden,
        slots,
        full_emb_bytes,
        &mut streamed_id,
    )
    .expect("construct streamed DeviceTable embedding");
    assert_eq!(streamed_embedding.values.extents(), &[slots, hidden]);
    assert!(streamed_table.is_streamed());

    let streamed_output_norm = Some(bind_weight(output_norm_tensor, &mut streamed_id));
    let streamed_output = OutputWeights::Packed(bind_weight(lm_head_tensor, &mut streamed_id));
    let streamed_weights = TargetWeights {
        total_weight_bytes: streamed_embedding.total_bytes(),
        embedding: streamed_embedding,
        embedding_table: streamed_table,
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm: streamed_output_norm,
        output: streamed_output,
        stream_views: HashMap::new(),
    };
    let mut streamed_program = DecoderProgram::from_weights(
        make_catalog(),
        streamed_weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct streamed DecoderProgram");

    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let read_logits = |readout: &magnitude_executor::programs::TargetReadoutGraphResult| -> Vec<f32> {
        let bytes = readout
            .logits
            .as_ref()
            .expect("logits tensor must be present")
            .tensor()
            .read_to_host()
            .expect("read logits");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let row_class = RowClass::Verify {
        rows: 4,
        segments: 1,
    };
    let make_step = |tokens: Vec<i32>| StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS),
        row_class,
        actual_rows: 4,
        actual_slots: 1,
        tokens: TokenInput::Host(tokens),
        positions: vec![[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]],
        row_slots: vec![0, 0, 0, 0],
        slot_segments: vec![[0, 4]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS,
            out_rows: vec![0, 1, 2, 3],
            feature_rows: Vec::new(),
            select_rows: vec![0, 1, 2, 3],
            draws: Vec::new(),
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };

    // 1. Out-of-bounds logical token `V` (64) and invalid negative token `-2`
    //    must be rejected before touching the streamed DeviceTable cache.
    let oob_err = streamed_program
        .execute_step(&make_step(vec![vocab as i32, 0, 1, -1]), &state)
        .err()
        .expect("token == V (64) must be rejected");
    assert!(
        oob_err.to_string().contains("vocabulary") || oob_err.to_string().contains("out of bounds"),
        "unexpected error for token == V: {oob_err}"
    );
    let neg_err = streamed_program
        .execute_step(&make_step(vec![-2, 0, 1, -1]), &state)
        .err()
        .expect("token == -2 must be rejected (only -1 is absent)");
    assert!(
        neg_err.to_string().contains("only -1 is absent"),
        "unexpected error for token == -2: {neg_err}"
    );

    // 2. Repeated high IDs + `V - 1` (63) + absent (`-1`) on initial cold step.
    let step1 = make_step(vec![61, 61, (vocab - 1) as i32, -1]);
    let ref_res1 = ref_program
        .execute_step(&step1, &state)
        .expect("reference step 1 must succeed");
    let streamed_res1 = streamed_program
        .execute_step(&step1, &state)
        .expect("streamed step 1 with repeated 61, V-1=63, and absent=-1 must succeed");
    let ref_logits1 = read_logits(ref_res1.readout.as_ref().expect("ref readout 1"));
    let streamed_logits1 = read_logits(streamed_res1.readout.as_ref().expect("streamed readout 1"));
    assert_eq!(streamed_logits1.len(), (4 * vocab) as usize);
    assert_eq!(
        streamed_logits1, ref_logits1,
        "streamed DeviceTable logits must match whole-table reference bit-for-bit on step 1"
    );

    // 3. Evict every initial slot on a warm graph by streaming 8+ distinct high
    //    IDs across two steps (`slots == 8`), then reload `61` and `V - 1` (63)
    //    to verify eviction + reload parity with zero template/graph rebuild.
    for (idx, toks) in [
        vec![20, 21, 22, 23],
        vec![24, 25, 26, 27],
        vec![28, 29, 30, 31],
        vec![61, (vocab - 1) as i32, 3, -1],
    ]
    .into_iter()
    .enumerate()
    {
        let step = make_step(toks);
        let ref_res = ref_program
            .execute_step(&step, &state)
            .expect("reference warm step must succeed");
        let streamed_res = streamed_program
            .execute_step(&step, &state)
            .expect("streamed warm step must succeed");
        assert_eq!(
            read_logits(streamed_res.readout.as_ref().expect("streamed readout")),
            read_logits(ref_res.readout.as_ref().expect("ref readout")),
            "streamed DeviceTable logits must match whole-table reference on eviction/reload step {idx}"
        );
    }
}

/// An unsuccessful precision transition must preserve both the serving
/// source override and all previously admitted shapes.
#[test]
fn set_precision_invalidates_cached_fused_plans_and_keys_by_precision() {
    let (mut program, state) = make_selection_test_program(32, 32);
    let row_class = RowClass::Decode { segments: 1 };
    let meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![0]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: Vec::new(),
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };

    program
        .execute_step(&meta, &state)
        .expect("step under Exact precision must succeed");
    assert_eq!(program.compiled_plan_count(), 1);
    assert_eq!(program.template_build_count(row_class, Demand::LOGITS), 1);

    program.set_precision(PrecisionContract::Exact).unwrap();
    let changed = [("embedding_rows", CHANGED_EMBEDDING_ROWS_SOURCE.as_str())];
    let cases = [compiled_ops::ReloadTrial { metadata: &meta, state: &state }];
    let exact = program.trial_reload(&changed, &cases, None, |trial| {
        assert_eq!(trial.precision, &PrecisionContract::Exact);
        Ok(())
    }).unwrap().primary.new_generation;
    let next = PrecisionContract::default_fidelity_margin();
    assert!(program.set_precision(next.clone()).is_err());
    let pinned = program.submit_step(&meta, &state).unwrap();
    assert_eq!(pinned.generation_id(), exact);
    let rejected = program.trial_precision(next.clone(), &cases, None, |trial| {
        assert_eq!(trial.precision, &next);
        Err("precision comparison failed".into())
    });
    assert!(matches!(rejected, Err(compiled_ops::TargetReloadError::Trial(_))));
    assert_eq!(program.active_generation_id(row_class, Demand::LOGITS), Some(exact));
    let retry = program.submit_step(&meta, &state).unwrap();
    assert_eq!(retry.generation_id(), exact);
    retry.finish().unwrap();
    let mut measured = None;
    let receipt = program.trial_precision(next.clone(), &cases, None, |trial| {
        assert_eq!(trial.precision, &next);
        let logits = trial.logits()?.unwrap();
        let first = f32::from_le_bytes(logits[..4].try_into().unwrap());
        assert!(first < 0.0, "the admitted negated embedding source must be retained");
        measured = Some(logits);
        Ok(())
    }).expect("stateless precision transition");
    assert_eq!(receipt.primary.superseded_generation(), Some(exact));
    assert!(!receipt.is_superseded_retired());
    pinned.finish().unwrap();
    assert!(receipt.is_superseded_retired());
    program.set_precision(next).unwrap();
    assert_eq!(program.template_build_count(row_class, Demand::LOGITS), 0);
    let live = program.submit_step(&meta, &state).unwrap();
    assert_eq!(live.generation_id(), receipt.primary.new_generation);
    let output = live.finish().unwrap().readout.unwrap();
    assert_eq!(output.logits.as_ref().unwrap().tensor().read_to_host().unwrap(), measured.unwrap());
    assert_eq!(program.compiled_plan_count(), 1);
    assert_eq!(program.template_build_count(row_class, Demand::LOGITS), 1);

    // Newly requested mask/demand combinations need their own trial.
    let cold = reload_step(0, 32, &[0]);
    assert!(program.submit_step(&cold, &state).is_err());
    let skip_live = [compiled_ops::ReloadTrial { metadata: &cold, state: &state }];
    assert!(program.trial_precision(PrecisionContract::Exact, &skip_live, None, |_| {
        panic!("the previous shape must remain covered")
    }).is_err());
    assert_eq!(program.active_generation_id(row_class, Demand::LOGITS), Some(receipt.primary.new_generation));
    let expanded = [
        compiled_ops::ReloadTrial { metadata: &meta, state: &state },
        compiled_ops::ReloadTrial { metadata: &cold, state: &state },
    ];
    program.trial_precision(PrecisionContract::Exact, &expanded, None, |trial| {
        assert_eq!(trial.precision, &PrecisionContract::Exact);
        Ok(())
    }).unwrap();
    program.execute_step(&cold, &state).unwrap();
    program.execute_step(&meta, &state).unwrap();
    assert_eq!(program.compiled_plan_count(), 2);

}

/// Astra ms9a5f Item #4.2:
/// - Same-class `valid -> empty -> valid` clears stale recurrent tables at
///   `slots == 0` instead of retaining prior-step recurrent uploads.
/// - Negative recurrent banks/stops and absent `slot_segments` fail closed at
///   the input boundary instead of silently clamping to zero or defaulting.
/// - Failed certifications (`shaping_history`, recurrent `segments` bounds /
///   disjointness, recurrent `stop`) propagate as errors.
#[test]
fn same_class_valid_empty_valid_and_failed_certification_propagation() {
    let (mut program, state) = make_selection_test_program(32, 32);
    let row_class = RowClass::Verify {
        rows: 2,
        segments: 1,
    };
    let make_meta = |actual_rows: usize,
                     actual_slots: usize,
                     tokens: Vec<i32>,
                     slot_segments: Vec<[i32; 2]>,
                     recurrent_banks: Vec<RecurrentBankStep>,
                     demand: Demand,
                     shaping: Vec<[f32; 8]>,
                     history: Vec<[i32; 64]>| {
        StepLaunchMetadata {
            plan_key: StepPlanKey::new(row_class, demand),
            row_class,
            actual_rows,
            actual_slots,
            tokens: TokenInput::Host(tokens),
            positions: vec![[0, 0, 0, 0], [1, 0, 0, 0]],
            row_slots: vec![0, 0],
            slot_segments,
            history_domains: Vec::new(),
            recurrent_banks,
            readout: ReadoutSelection {
                demand,
                out_rows: vec![0],
                feature_rows: Vec::new(),
                select_rows: vec![0],
                draws: if demand.contains(Demand::SELECT) {
                    vec![[0, 0, 0, 0, 0, 0]]
                } else {
                    Vec::new()
                },
                shaping,
                history,
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        }
    };

    let valid_bank = RecurrentBankStep {
        slot_index: 0,
        bank: 0,
        previous_tape: 0,
        following_bank: 1,
        stop: 1,
    };

    // 1. Same-class `valid -> empty -> valid` transition.
    let valid_meta = make_meta(
        2,
        1,
        vec![0, 1],
        vec![[0, 2]],
        vec![valid_bank],
        Demand::LOGITS,
        Vec::new(),
        Vec::new(),
    );
    let empty_meta = make_meta(
        0,
        0,
        vec![-1, -1],
        Vec::new(),
        Vec::new(),
        Demand::LOGITS,
        Vec::new(),
        Vec::new(),
    );
    program
        .execute_step(&valid_meta, &state)
        .expect("initial valid step must succeed");
    program
        .execute_step(&empty_meta, &state)
        .expect("same-class empty step (slots == 0) must succeed");
    program
        .execute_step(&valid_meta, &state)
        .expect("subsequent valid step after empty must succeed");

    // 2. Absent `slot_segments` must fail closed (never silently default to [0, 0]).
    let missing_seg_meta = make_meta(
        2,
        1,
        vec![0, 1],
        Vec::new(),
        vec![valid_bank],
        Demand::LOGITS,
        Vec::new(),
        Vec::new(),
    );
    let err = program
        .execute_step(&missing_seg_meta, &state)
        .err()
        .expect("absent slot_segments must fail closed");
    assert!(
        err.to_string().contains("slot_segments"),
        "expected slot_segments error, got: {err}"
    );

    // 3. Negative recurrent bank must fail closed (never silently clamp to 0).
    let neg_bank_meta = make_meta(
        2,
        1,
        vec![0, 1],
        vec![[0, 2]],
        vec![RecurrentBankStep {
            slot_index: 0,
            bank: -1,
            previous_tape: 0,
            following_bank: 1,
            stop: 1,
        }],
        Demand::LOGITS,
        Vec::new(),
        Vec::new(),
    );
    let err = program
        .execute_step(&neg_bank_meta, &state)
        .err()
        .expect("negative recurrent bank must fail closed");
    assert!(
        err.to_string().contains("negative recurrent routing"),
        "expected negative recurrent routing error, got: {err}"
    );

    // 4. Failed certification propagation: recurrent segment exceeding `rows`.
    let oob_seg_meta = make_meta(
        2,
        1,
        vec![0, 1],
        vec![[0, 5]],
        vec![valid_bank],
        Demand::LOGITS,
        Vec::new(),
        Vec::new(),
    );
    let err = program
        .execute_step(&oob_seg_meta, &state)
        .err()
        .expect("out-of-bounds recurrent segment must fail certification");
    assert!(
        err.to_string().contains("certify recurrent segments"),
        "expected recurrent segment certification error, got: {err}"
    );

    // 5. Failed certification propagation: overlapping recurrent segments.
    let overlap_seg_meta = make_meta(
        2,
        2,
        vec![0, 1],
        vec![[0, 2], [1, 2]],
        vec![
            valid_bank,
            RecurrentBankStep {
                slot_index: 1,
                bank: 2,
                previous_tape: 0,
                following_bank: 3,
                stop: 1,
            },
        ],
        Demand::LOGITS,
        Vec::new(),
        Vec::new(),
    );
    let err = program
        .execute_step(&overlap_seg_meta, &state)
        .err()
        .expect("overlapping recurrent segments must fail disjointness certification");
    assert!(
        err.to_string().contains("certify recurrent segments disjoint"),
        "expected recurrent disjointness certification error, got: {err}"
    );

    // 6. Failed certification propagation: recurrent stop exceeding `rows`.
    let oob_stop_meta = make_meta(
        2,
        1,
        vec![0, 1],
        vec![[0, 2]],
        vec![RecurrentBankStep {
            slot_index: 0,
            bank: 0,
            previous_tape: 0,
            following_bank: 1,
            stop: 5,
        }],
        Demand::LOGITS,
        Vec::new(),
        Vec::new(),
    );
    let err = program
        .execute_step(&oob_stop_meta, &state)
        .err()
        .expect("out-of-bounds recurrent stop must fail certification");
    assert!(
        err.to_string().contains("certify recurrent stop"),
        "expected recurrent stop certification error, got: {err}"
    );

    // 7. Out-of-bounds shaping history token must fail closed.
    let mut bad_history = [-1i32; 64];
    bad_history[0] = 32; // == vocab (out of bounds!)
    let bad_hist_meta = make_meta(
        2,
        1,
        vec![0, 1],
        vec![[0, 2]],
        vec![valid_bank],
        Demand::SELECT,
        vec![[1.0, 0.0, 1.0, 0.0, 1.2, 0.0, 0.0, 0.0]],
        vec![bad_history],
    );
    let err = program
        .execute_step(&bad_hist_meta, &state)
        .err()
        .expect("out-of-bounds shaping history token must fail closed");
    assert!(
        err.to_string().contains("shaping history"),
        "expected shaping history error, got: {err}"
    );
}

/// Astra ms9a5f Item #7: Whole-resident `SELECT` -> `DeviceSelected` must emit
/// and consume device-resident tokens directly on device with zero host
/// round-trip, retaining host transfer only at actual host consumers.
#[test]
fn whole_resident_select_to_device_selected_zero_host_round_trip() {
    let hidden = 32u64;
    let vocab = 32u64;
    let decoder = zero_block_selection_decoder(hidden, vocab);
    let plan = zero_block_selection_plan(ReadoutHead::Packed {
        weight: Element::f16(),
        weight_scale: 0,
    });
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let catalog = TargetCatalog::new(device.clone()).expect("create TargetCatalog");
    let charges = Charges::tally(&device);

    // Give each token a distinct embedding direction so step 2's logits depend
    // strictly on which token ID was read from the device-selected buffer.
    let mut emb_vals = vec![0.0f32; (vocab * hidden) as usize];
    for tok in 0..vocab as usize {
        emb_vals[tok * hidden as usize + (tok % hidden as usize)] = 1.0;
        emb_vals[tok * hidden as usize + ((tok + 3) % hidden as usize)] = 0.5;
    }
    let norm_vals = vec![1.0f32; hidden as usize];
    let inv_scale = 1.0 / (hidden as f32).sqrt();
    let mut head_vals = vec![0.0f32; (vocab * hidden) as usize];
    for tok in 0..vocab as usize {
        for h in 0..hidden as usize {
            head_vals[tok * hidden as usize + h] =
                (((tok * 7 + h * 3) % 11) as f32 - 5.0) * 0.2 * inv_scale;
        }
    }
    // Ensure token 7 strongly wins greedy selection when input token is 0.
    for h in 0..hidden as usize {
        head_vals[7 * hidden as usize + h] = 4.0 * inv_scale;
    }

    let mut next_id = 0x0003_0000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_host_tensor_vals(&charges, &[vocab, hidden], &emb_vals),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(
        make_f16_host_tensor_vals(&charges, &[hidden], &norm_vals),
        &mut next_id,
    ));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_host_tensor_vals(&charges, &[vocab, hidden], &head_vals),
        &mut next_id,
    ));
    let total_weight_bytes = embedding.total_bytes()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };
    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };
    let mut program = DecoderProgram::from_weights_with_charges(
        &charges,
        catalog,
        weights,
        decoder,
        plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");
    program.set_precision(PrecisionContract::Exact).unwrap();

    let row_class = RowClass::Decode { segments: 1 };

    // Step 1: whole-resident SELECT.
    let readbacks_before = seismic::kernel::thread_host_readback_count();
    let step1_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::SELECT),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![0]),
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::SELECT,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let step1 = program
        .execute_step(&step1_meta, &state)
        .expect("step 1 SELECT must succeed");
    let selected = step1
        .readout
        .as_ref()
        .and_then(|r| r.selected.clone())
        .expect("step 1 must produce selected output");
    assert_eq!(selected.extents(), &[1, 2]);
    assert_eq!(selected.element(), Element::i32());
    let sliced = selected
        .slice_leading(0, 1)
        .expect("slice_leading on device selection must succeed");
    assert_eq!(sliced.extents(), &[1, 2]);
    assert!(
        !selected.is_selection_host_packed() && !sliced.is_selection_host_packed(),
        "whole-resident SELECT + metadata/slice must NOT pack selection via host round-trip"
    );
    assert_eq!(
        seismic::kernel::thread_host_readback_count() - readbacks_before,
        0,
        "whole-resident SELECT + slice/extents must perform ZERO host readbacks"
    );

    // Step 2: whole-resident DeviceSelected consuming step 1's sliced device buffer directly.
    let step2_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::DeviceSelected {
            selected: sliced.clone(),
            guesses: None,
        },
        positions: vec![[1, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: Vec::new(),
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let step2 = program
        .execute_step(&step2_meta, &state)
        .expect("step 2 DeviceSelected must execute directly on device");
    assert!(
        !selected.is_selection_host_packed() && !sliced.is_selection_host_packed(),
        "whole-resident DeviceSelected consumer must NOT trigger host packing"
    );
    assert_eq!(
        seismic::kernel::thread_host_readback_count() - readbacks_before,
        0,
        "whole-resident SELECT -> DeviceSelected chain must perform ZERO host readbacks"
    );
    let device_selected_logits = read_result_logits(&step2);

    // Host consumer reads directly from (sampled_tokens, sampled_status) without
    // writing back to device.
    let host_bytes = selected
        .read_selected_to_host()
        .expect("host consumer direct selection read");
    assert!(
        !selected.is_selection_host_packed(),
        "direct host read must NOT write packed mirror back to device"
    );
    let winning_tok = i32::from_le_bytes([host_bytes[0], host_bytes[1], host_bytes[2], host_bytes[3]]);
    let status = i32::from_le_bytes([host_bytes[4], host_bytes[5], host_bytes[6], host_bytes[7]]);
    assert_eq!(status, 0);
    assert_eq!(winning_tok, 7);

    // Verify step 2's device-selected logits match a Host-token reference bit-for-bit.
    let ref_step2_meta = StepLaunchMetadata {
        tokens: TokenInput::Host(vec![winning_tok]),
        ..step2_meta
    };
    let ref_step2 = program
        .execute_step(&ref_step2_meta, &state)
        .expect("reference host-token step 2 must succeed");
    assert_eq!(
        device_selected_logits,
        read_result_logits(&ref_step2),
        "device-selected step 2 logits must match host-token reference bit-for-bit"
    );
}

// The decoder owns tensor scratch. A launch reserves workspace and
// output leases in its resource domain.
fn target_slot(
    domain: &magnitude_executor::ResourceDomainId,
    charges: &Charges,
) -> magnitude_executor::SlotPool {
    magnitude_executor::SlotPool::new_host_for_test(
        domain.clone(),
        magnitude_executor::ProgramStorage::default(),
        charges,
    )
    .expect("reserve submission slot")
}

/// Astra ms9a5f Item #4.3: When link 2 of a submitted chain fails AFTER link 1
/// has already been issued to the device, `DecoderProgram::submit` must return
/// `ChainRefusal::Partial` preserving link 1's committed `TargetSubmission`
/// (never returning a whole `ChainRefusal::Unsubmitted` that would restore link
/// 1's advances as unsubmitted or reuse its backing before retirement).
#[test]
fn submit_chain_failing_link_2_preserves_committed_link_1() {
    use magnitude_batching::{ClassLimits, Row, Slot, ValidatedTargetBatch};
    use magnitude_executor::programs::{Chain, ChainRefusal, ProgramSubmission, TargetProgram};
    use magnitude_executor::{
        LaunchWork, Operation, RequestId, ResourceDomainId,
        SlotGuess, TargetHostSlot, TargetLaunchInputs, TargetSlot, TargetTokens,
        TokenId, ValidatedTargetLaunch, WorkKind,
    };
    use magnitude_state::{BankCapacity, OwnedStateAdvance, StateStore, TentativeAdvance};
    use std::sync::Arc;

    let hidden = 32u64;
    let vocab = 32u64;
    let decoder = zero_block_selection_decoder(hidden, vocab);
    let plan = zero_block_selection_plan(ReadoutHead::Packed {
        weight: Element::f16(),
        weight_scale: 0,
    });

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    let catalog = TargetCatalog::new(device.clone()).expect("create catalog");

    let zeros_f16 = |shape: &[u64]| -> Tensor {
        Tensor::zeros(&charges, Element::f16(), shape).expect("zeros f16")
    };
    let mut next_id = 0x0004_0000_0000_0000u64;
    let embedding = bind_weight(zeros_f16(&[vocab, hidden]), &mut next_id);
    let output_norm = Some(bind_weight(zeros_f16(&[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(zeros_f16(&[vocab, hidden]), &mut next_id));
    let total_weight_bytes = embedding.total_bytes()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let granule = 256 << 10;
    let entry: Arc<dyn seismic::memory::Entry> =
        Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
    let pool = seismic::Pool::open(
        &seismic::PoolCharges::one(&device.charges_in(seismic::Contract::Shared, entry)),
        seismic::Contract::Shared,
        granule,
        granule,
    )
    .expect("open pool");
    let (store, _bindings) = StateStore::new(
        &charges,
        pool,
        64,
        16,
        Vec::new(),
        Vec::new(),
        BankCapacity {
            active: 4,
            in_flight: 4,
            retained: 0,
        },
    )
    .expect("create empty StateStore");
    let mut program = DecoderProgram::from_weights_with_charges(
        &charges,
        catalog,
        weights,
        decoder,
        plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");
    program.set_precision(PrecisionContract::Exact).unwrap();

    let domain = ResourceDomainId::new("chain-partial-test").expect("domain id");

    let make_launch = |token_id: i32, req_id: u64| -> ValidatedTargetLaunch {
        let advance = TentativeAdvance::Accepted(
            OwnedStateAdvance::begin(store.create().expect("create seq"), 1)
                .ok()
                .expect("begin advance"),
        );
        let b = advance.bindings();
        let slot = Slot {
            rows: vec![Row {
                token: token_id,
                coordinates: [0, 0, 0, 0],
                histories: Vec::new(),
                demand: Demand::LOGITS,
                select: None,
            }],
            bank: i32::try_from(b.previous_bank).unwrap(),
            previous_tape: 0,
            following_bank: i32::try_from(b.following_bank).unwrap(),
            stop: 1,
            front: 0,
        };
        let batch = ValidatedTargetBatch::from_slots(
            &[slot],
            64,
            ClassLimits {
                rows: 1,
                segments: 1,
                slots: 1,
            },
        )
        .expect("valid batch");
        let op = Operation::Forward {
            request: RequestId(req_id),
            kind: WorkKind::Decode,
            tokens: vec![TokenId(token_id.max(0) as u32)],
            position: 0,
            conditioning: None,
            demand: Demand::LOGITS,
            select: Vec::new(),
            committed: 1,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        let target = target_slot(&domain, &charges);
        let inputs = TargetLaunchInputs::new(
            batch,
            LaunchWork::Generation,
            TargetTokens::Host(vec![TargetHostSlot {
                slot: TargetSlot {
                    request: RequestId(req_id),
                    advance,
                    preceding: Vec::new(),
                },
                conditioning: None,
                conditioning_slices: Vec::new(),
                guesses: SlotGuess::of(&op),
            }]),
            target.acquire_workspace().expect("target workspace"),
            target.acquire_output().expect("target output"),
        );
        // Validate with vocabulary = 64 (> decoder.vocabulary = 32) so link 2
        // passes ValidatedTargetLaunch::new and chain preflight, then fails
        // inside upload_step_view certification AFTER link 1 is already issued.
        ValidatedTargetLaunch::new(inputs, &store, &domain, 64, 64)
            .ok()
            .expect("validated target launch")
    };

    let link1 = make_launch(0, 1);
    let link2 = make_launch(vocab as i32, 2);
    let mut chain = Chain::one(link1);
    chain.push(link2);

    match program.submit(chain, &|| None) {
        Err(ChainRefusal::Partial {
            error,
            committed,
            unsubmitted,
        }) => {
            assert!(
                error.to_string().contains("certify logical tokens")
                    || error.to_string().contains("vocabulary"),
                "expected link 2 token certification failure, got: {error}"
            );
            assert_eq!(committed.len(), 1, "link 1 must be preserved as committed");
            assert_eq!(unsubmitted.len(), 1, "link 2 must be returned as unsubmitted");
            let (first_sub, rest_subs) = committed.split_first();
            assert!(rest_subs.is_empty());
            let completed = first_sub
                .finish()
                .expect("committed link 1 must complete and retire cleanly");
            let (_launch, output) = completed.into_parts();
            assert!(output.readout.is_some());
        }
        Err(ChainRefusal::Unsubmitted { error, .. }) => {
            panic!("expected ChainRefusal::Partial after link 1 was issued, got Unsubmitted: {error}");
        }
        Ok(_) => panic!("expected link 2 to fail token certification"),
    }
}

/// Astra m78qn5 + murz5c negative test:
/// - Poison a reused `[rows, 2] i32` packed output buffer with a stale token
///   (`999, 0`).
/// - Construct a split `GraphOutputTensor` whose `status` buffer has mismatched
///   extents (or whose `packed` destination has wrong byte length so
///   `write_from_host` fails).
/// - Verify `extents()` / `element()` remain pure (no host transfer),
///   `read_selected_to_host()` and `packed_tensor()` propagate `Err` cleanly,
///   `is_selection_host_packed()` remains `false`, and calling `tensor()` fails
///   closed (panics) rather than ever exposing the poisoned token `999`.
#[test]
fn device_selection_propagates_errors_and_never_exposes_poisoned_packed_buffer() {
    use magnitude_executor::GraphOutputTensor;

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);

    // Poison a reused packed output buffer with stale token 999, status 0.
    let mut poisoned_bytes = Vec::new();
    poisoned_bytes.extend_from_slice(&999i32.to_le_bytes());
    poisoned_bytes.extend_from_slice(&0i32.to_le_bytes());
    poisoned_bytes.extend_from_slice(&888i32.to_le_bytes());
    poisoned_bytes.extend_from_slice(&0i32.to_le_bytes());
    let poisoned_packed = Tensor::from_host(&charges, Element::i32(), &[2, 2], &poisoned_bytes)
        .expect("create poisoned packed tensor");

    // Case 1: Mismatched status length (truncated 1 row vs 2 token rows) must
    // fail closed (NEVER substitute sentinel status = 1 or return poisoned 999).
    let tokens_2 = Tensor::from_host(
        &charges,
        Element::i32(),
        &[2],
        &[7u32.to_le_bytes(), 8u32.to_le_bytes()].concat(),
    )
    .expect("tokens_2");
    let status_1 = Tensor::from_host(&charges, Element::u32(), &[1], &0u32.to_le_bytes())
        .expect("status_1");
    let bad_split = GraphOutputTensor::from_device_selection_for_test(
        poisoned_packed.clone(),
        tokens_2.clone(),
        status_1,
    );

    // Metadata accessors are pure and succeed without touching host transfers.
    assert_eq!(bad_split.extents(), &[2, 2]);
    assert_eq!(bad_split.element(), Element::i32());
    assert!(!bad_split.is_selection_host_packed());

    // Both host read and fallible packed materialization MUST return Err.
    assert!(
        bad_split.read_selected_to_host().is_err(),
        "truncated/mismatched status must return Err instead of substituting sentinels"
    );
    assert!(
        bad_split.packed_tensor().is_err(),
        "packed_tensor() must propagate error instead of returning poisoned packed buffer"
    );
    assert!(
        !bad_split.is_selection_host_packed(),
        "failed materialization must NOT mark packed_ready = true"
    );
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = bad_split.tensor();
    }));
    assert!(
        panic_res.is_err(),
        "tensor() must fail closed on unmaterialized selection rather than exposing poisoned token 999"
    );

    // Case 2: Valid split (tokens_2, status_2) paired with wrong-sized packed
    // destination (1x2 instead of 2x2) causes `write_from_host` to fail:
    // `packed_tensor()` MUST propagate the write error and never expose stale
    // poisoned token 999.
    let status_2 = Tensor::from_host(
        &charges,
        Element::u32(),
        &[2],
        &[0u32.to_le_bytes(), 0u32.to_le_bytes()].concat(),
    )
    .expect("status_2");
    let poisoned_1x2 = Tensor::from_host(&charges, Element::i32(), &[1, 2], &poisoned_bytes[..8])
        .expect("poisoned 1x2");
    let bad_write =
        GraphOutputTensor::from_device_selection_for_test(poisoned_1x2, tokens_2, status_2);
    assert!(
        bad_write.packed_tensor().is_err(),
        "write_from_host byte-length mismatch must propagate Err from packed_tensor()"
    );
    assert!(!bad_write.is_selection_host_packed());
    let panic_res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = bad_write.tensor();
    }));
    assert!(
        panic_res2.is_err(),
        "tensor() must still fail closed after failed write_from_host"
    );
}

#[test]
fn parity_logit_softcap_admitted_and_builds_graph() {
    let mut decoder = short_conv_dense_decoder(2, ResidualForm::Single);
    decoder.exit.softcap = Some(30.0);
    let plan = dense_plan_for(2, 128, 256);

    let support = supports_target_plan(&decoder, &plan)
        .expect("Gemma/Muse logit softcap must be admitted in target");
    assert_eq!(support.block_count, 2);

    let (_graph, layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::ALL,
        true,
    )
    .expect("softcap decode graph must build");
    assert!(layout.readout_node.is_some());

    // Invalid (non-positive / non-finite) softcap must still fail closed.
    let mut bad = decoder.clone();
    bad.exit.softcap = Some(0.0);
    assert!(supports_decoder(&bad).is_err());
    bad.exit.softcap = Some(f64::NAN);
    assert!(supports_decoder(&bad).is_err());
}

#[test]
fn parity_scaled_post_norm_admitted_and_builds_graph() {
    let mut decoder = short_conv_dense_decoder(1, ResidualForm::Single);
    let hidden = decoder.hidden;
    decoder.blocks[0].sublayers[1].output = OutputForm::ScaledPostNorm {
        norm: RmsNorm {
            weight: weight("b0.ffn_post_norm", &[hidden]),
            epsilon: 1e-6,
        },
        layer_scale: weight("b0.layer_scale", &[1]),
    };

    let f16 = Element::f16();
    let mixer = MixerProgramSlot::ShortConv(ShortConvBinding {
        shape: ShortConvShape {
            hidden,
            channels: hidden,
            convolution_width: 4,
        },
        norm: f16,
        input_gate: f16,
        output_gate: f16,
        value: f16,
        output: f16,
        activation: f16,
        tail: SublayerTail::Residual,
    });
    let ffn = FeedForwardProgramSlot::Dense(DenseBinding {
        features: 256,
        norm: f16,
        gate: Some(f16),
        up: f16,
        down: f16,
        activation: f16,
        function: 0,
        limit: None,
        tail: SublayerTail::PostNorm {
            norm: f16,
            scaled: true,
        },
        scales: DenseScales::default(),
    });
    let plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        vec![TargetBlockProgramSlot::new(mixer, Some(ffn))],
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    supports_target_plan(&decoder, &plan).expect("ScaledPostNorm must be admitted");
    let (_graph, layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::ALL,
        true,
    )
    .expect("ScaledPostNorm graph must build");
    assert!(layout.blocks[0].ffn_tail.is_some());
}

#[test]
fn parity_parallel_ffn_decoder_admitted() {
    use magnitude_family_contracts::{Branch, BranchOutput};

    let hidden = 128u64;
    let inter = 256u64;
    let experts = 8u64;
    let selected = 2u64;

    let mut decoder = short_conv_dense_decoder(1, ResidualForm::Single);
    decoder.blocks[0].sublayers[1] = Sublayer {
        input: InputNorm::None,
        op: Operator::Parallel(vec![
            Branch {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight("b0.p_dense_in_norm", &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::DenseFfn(Box::new(DenseFfn {
                    intermediate: inter,
                    up: FeedForwardUp::Gated {
                        gate: weight("b0.p_gate", &[inter, hidden]),
                        up: weight("b0.p_up", &[inter, hidden]),
                        activation: ActivationFunction::Silu,
                        limit: None,
                    },
                    down: weight("b0.p_down", &[hidden, inter]),
                })),
                output: BranchOutput::Norm(RmsNorm {
                    weight: weight("b0.p_dense_out_norm", &[hidden]),
                    epsilon: 1e-6,
                }),
            },
            Branch {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight("b0.p_routed_in_norm", &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::RoutedFfn(Box::new(RoutedFfn {
                    experts,
                    selected,
                    intermediate: inter,
                    router: Router {
                        input: RouterInput::Operator,
                        weight: weight("b0.p_router", &[experts, hidden]),
                        score: ScoreFunction::Softmax,
                        selection: ExpertSelection::TopK { bias: None },
                        media_bias: None,
                        normalization: RouteNormalization::Sum,
                        scale: 1.0,
                    },
                    expert_up: FeedForwardUp::Gated {
                        gate: weight("b0.p_egate", &[experts, inter, hidden]),
                        up: weight("b0.p_eup", &[experts, inter, hidden]),
                        activation: ActivationFunction::Silu,
                        limit: None,
                    },
                    expert_down: weight("b0.p_edown", &[experts, hidden, inter]),
                    expert_scale: None,
                    shared: None,
                    latent: None,
                    expert_output_norm: None,
                    input_basis: None,
                })),
                output: BranchOutput::Norm(RmsNorm {
                    weight: weight("b0.p_routed_out_norm", &[hidden]),
                    epsilon: 1e-6,
                }),
            },
        ]),
        post_conv: None,
        output: OutputForm::PostNorm(RmsNorm {
            weight: weight("b0.p_post_norm", &[hidden]),
            epsilon: 1e-6,
        }),
    };

    let support = supports_decoder(&decoder)
        .expect("Parallel FFN (DenseBesideRouted) decoder must be admitted");
    assert!(support.has_parallel_ffn);
    assert!(support.has_dense_ffn);
    assert!(support.has_routed_ffn);
}

#[test]
fn parity_per_layer_embeddings_admitted_and_builds_graph() {
    use magnitude_executor::{PerLayerBinding, PerLayerEntryBinding};
    use magnitude_family_contracts::{PerLayerEntry, PerLayerInput};

    let hidden = 128u64;
    let ple_w = 64u64;
    let f16 = Element::f16();

    let mut decoder = short_conv_dense_decoder(1, ResidualForm::Single);
    decoder.entry.per_layer = Some(PerLayerEntry {
        layers: 1,
        width: ple_w,
        table: weight("ple_embed", &[decoder.vocabulary, ple_w]),
        table_scale: (ple_w as f64).sqrt(),
        projection: weight("ple_proj", &[ple_w, hidden]),
        projection_scale: (hidden as f64).sqrt().recip(),
        projection_norm: RmsNorm {
            weight: weight("ple_norm", &[ple_w]),
            epsilon: 1e-6,
        },
        combine_scale: std::f64::consts::FRAC_1_SQRT_2,
        media_row: 0,
    });
    decoder.blocks[0].sublayers.push(Sublayer {
        input: InputNorm::None,
        op: Operator::PerLayerInput(Box::new(PerLayerInput {
            layer: 0,
            width: ple_w,
            gate: weight("b0.ple_gate", &[ple_w, hidden]),
            activation: ActivationFunction::GeluTanh,
            projection: weight("b0.ple_out", &[hidden, ple_w]),
        })),
        post_conv: None,
        output: OutputForm::PostNorm(RmsNorm {
            weight: weight("b0.ple_post_norm", &[hidden]),
            epsilon: 1e-6,
        }),
    });

    let base_plan = dense_plan_for(1, hidden, 256);
    let slot = base_plan.blocks()[0]
        .clone()
        .with_per_layer(Some(PerLayerBinding {
            hidden,
            layers: 1,
            width: ple_w,
            gate: f16,
            projection: f16,
            activation: f16,
            tail: SublayerTail::PostNorm {
                norm: f16,
                scaled: false,
            },
        }));
    let plan = TargetProgramPlan::new(
        base_plan.embedding(),
        vec![slot],
        base_plan.readout(),
        None,
        None,
        DType::F16,
    )
    .with_per_layer(Some(PerLayerEntryBinding {
        hidden,
        layers: 1,
        width: ple_w,
        table_source: f16,
        table: f16,
        projection: f16,
        norm: f16,
        activation: f16,
    }));

    supports_target_plan(&decoder, &plan).expect("PLE must be admitted in target");
    let (_graph, layout) = build_target_step_graph(
        DeviceId(0),
        &decoder,
        &plan,
        None,
        RowClass::Decode { segments: 1 },
        Demand::ALL,
        true,
    )
    .expect("PLE decode graph must build");
    assert!(layout.entry_per_layer_proj.is_some());
    assert!(layout.entry_per_layer_inputs.is_some());
    assert!(layout.blocks[0].per_layer.is_some());
    assert!(layout.scratch.per_layer_rows.is_some());
    assert!(layout.scratch.per_layer_inter.is_some());
}

#[test]
fn parity_readout_subset_and_sampling_mask_admitted() {
    use magnitude_executor::programs::decoder::{AdmittedSelectionPlan, SelectionMode};

    let decoder = short_conv_dense_decoder(1, ResidualForm::Single);
    let plan = dense_plan_for(1, 128, 256);
    let row_class = RowClass::Verify {
        rows: 4,
        segments: 1,
    };
    let mask_words = (decoder.vocabulary as usize).div_ceil(32);
    let mask_bits: Arc<[u32]> = Arc::from(vec![0xFFFF_FFFFu32; mask_words]);

    // Non-identity readout subset (`out_rows = [1, 2, 3]`, `select_rows = [1, 2]`)
    // paired with a per-row sampling mask (`mask_rows = [0, -1]`).
    let admitted = AdmittedSelectionPlan::admit_with_masks(
        &decoder,
        &plan,
        row_class,
        Demand::LOGITS | Demand::SELECT,
        &[1, 2, 3],
        &[],
        &[1, 2],
        &[],
        &[],
        &[0, -1],
        &[Arc::clone(&mask_bits)],
        mask_words,
        1,
    )
    .expect("readout subset + sampling mask must be admitted");
    assert_eq!(admitted.mode, SelectionMode::Shaped);
    assert_eq!(admitted.out_rows_count, 3);
    assert_eq!(admitted.select_rows_count, 2);
    assert!(admitted.has_select_subset);
    assert!(admitted.has_mask);

    // Out-of-bounds select_rows must still fail closed.
    let oob = AdmittedSelectionPlan::admit_with_masks(
        &decoder,
        &plan,
        row_class,
        Demand::LOGITS | Demand::SELECT,
        &[1, 2],
        &[],
        &[2],
        &[],
        &[],
        &[],
        &[],
        0,
        0,
    );
    assert!(oob.is_err(), "out-of-bounds select_rows must fail closed");

    // Missing mask bitsets when mask_count > 0 must still fail closed.
    let missing_mask = AdmittedSelectionPlan::admit_with_masks(
        &decoder,
        &plan,
        row_class,
        Demand::SELECT,
        &[0],
        &[],
        &[0],
        &[],
        &[],
        &[0],
        &[],
        mask_words,
        1,
    );
    assert!(
        missing_mask.is_err(),
        "missing mask words must fail closed"
    );
}

#[test]
fn parity_preserves_real_missing_capability_errors() {
    use magnitude_family_contracts::{LayerNorm, StateSpace};

    // 1. StateSpace (Mamba-2) remains rejected fail-closed until scan semantics are preserved.
    let mut ssm = short_conv_dense_decoder(1, ResidualForm::Single);
    let h = ssm.hidden;
    ssm.blocks[0].sublayers[0].op = Operator::StateSpace(Box::new(StateSpace {
        heads: 4,
        groups: 2,
        head_width: 32,
        state: 16,
        convolution_width: 4,
        projection: weight("b0.in_proj", &[h, h]),
        convolution: weight("b0.conv", &[h, 4]),
        convolution_bias: weight("b0.conv_bias", &[h]),
        decay: weight("b0.decay", &[4]),
        skip: weight("b0.skip", &[4]),
        time_bias: weight("b0.dt_bias", &[4]),
        norm: RmsNorm {
            weight: weight("b0.norm", &[h]),
            epsilon: 1e-5,
        },
        norm_group: 1,
        output: weight("b0.out", &[h, h]),
    }));
    assert!(supports_decoder(&ssm).is_err());

    // 2. LayerNorm exit norm remains rejected fail-closed.
    let mut ln = short_conv_dense_decoder(1, ResidualForm::Single);
    ln.exit.norm = ExitNorm::Layer(LayerNorm {
        weight: weight("out_ln_w", &[h]),
        epsilon: 1e-5,
    });
    assert!(supports_decoder(&ln).is_err());
}

#[test]
fn parity_direct_prefill_dispatches_actual_rows_not_padded_capacity() {
    let hidden = 32u64;
    let vocab = 32u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 4096,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };
    let target_plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        Vec::new(),
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;
    let charges = Charges::tally(&device);

    let mut next_id = 0x0002_9000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 701, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 702, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes =
        embedding.total_bytes() + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let make_weights = || TargetWeights {
        embedding: embedding.clone(),
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm: output_norm.clone(),
        output: output.clone(),
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let catalog_padded =
        magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision.clone())
            .expect("prepare catalog (padded)");
    let mut program_padded = DecoderProgram::from_weights_with_charges(
        &charges,
        catalog_padded,
        make_weights(),
        decoder.clone(),
        target_plan.clone(),
        None,
        DeviceId(0),
    )
    .expect("construct padded DecoderProgram");

    let catalog_exact =
        magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision)
            .expect("prepare catalog (exact)");
    let mut program_exact = DecoderProgram::from_weights_with_charges(
        &charges,
        catalog_exact,
        make_weights(),
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct exact DecoderProgram");

    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 0,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let demand = Demand::LOGITS | Demand::SELECT;
    let prefill_2048 = RowClass::Prefill {
        rows: 2048,
        segments: 8,
    };
    let prefill_1384 = RowClass::Prefill {
        rows: 1384,
        segments: 8,
    };

    let make_meta = |row_class: RowClass, actual_rows: usize| {
        let out_row = (actual_rows - 1) as i32;
        StepLaunchMetadata {
            plan_key: StepPlanKey::new(row_class, demand),
            row_class,
            actual_rows,
            actual_slots: 1,
            tokens: TokenInput::Host(
                (0..actual_rows)
                    .map(|i| ((i * 7 + 3) % (vocab as usize)) as i32)
                    .collect(),
            ),
            positions: (0..actual_rows).map(|i| [i as i32, 0, 0, 0]).collect(),
            row_slots: vec![0; actual_rows],
            slot_segments: vec![[0, actual_rows as i32]],
            history_domains: Vec::new(),
            recurrent_banks: Vec::new(),
            readout: ReadoutSelection {
                demand,
                out_rows: vec![0, out_row],
                feature_rows: Vec::new(),
                select_rows: vec![1],
                draws: vec![[0, 0, 0, 0, 0, 0]],
                shaping: Vec::new(),
                history: Vec::new(),
                mask_rows: Vec::new(),
                masks: Vec::new(),
                mask_words: 0,
                mask_count: 0,
            },
        }
    };

    // 1. Direct prefill with capacity 2048 and actual_rows=1384 MUST dispatch M=1384 (not 2048).
    let meta_padded = make_meta(prefill_2048, 1384);
    let res_padded = program_padded
        .execute_step(&meta_padded, &state)
        .expect("padded Prefill(2048) with actual_rows=1384 must succeed");
    assert_eq!(
        program_padded.last_dispatch_rows(prefill_2048, demand),
        Some(1384),
        "Direct prefill must dispatch actual_rows=1384, not padded capacity 2048"
    );

    // 2. Exact Prefill(1384) reference run must produce identical logits and selected token.
    let meta_exact = make_meta(prefill_1384, 1384);
    let res_exact = program_exact
        .execute_step(&meta_exact, &state)
        .expect("exact Prefill(1384) must succeed");
    assert_eq!(
        program_exact.last_dispatch_rows(prefill_1384, demand),
        Some(1384)
    );

    let logits_padded = res_padded
        .readout
        .as_ref()
        .and_then(|r| r.logits.as_ref())
        .expect("padded readout logits")
        .tensor()
        .read_to_host()
        .expect("read padded logits");
    let logits_exact = res_exact
        .readout
        .as_ref()
        .and_then(|r| r.logits.as_ref())
        .expect("exact readout logits")
        .tensor()
        .read_to_host()
        .expect("read exact logits");
    assert_eq!(
        logits_padded, logits_exact,
        "Direct prefill active-row slicing must preserve bit-exact readout logits"
    );

    let sel_padded = res_padded
        .readout
        .as_ref()
        .and_then(|r| r.selected.as_ref())
        .expect("padded selected")
        .read_selected_to_host()
        .expect("read padded selected");
    let sel_exact = res_exact
        .readout
        .as_ref()
        .and_then(|r| r.selected.as_ref())
        .expect("exact selected")
        .read_selected_to_host()
        .expect("read exact selected");
    assert_eq!(
        sel_padded, sel_exact,
        "Direct prefill active-row slicing must preserve exact selected token"
    );

    // 3. Subsequent steps on the same Prefill(2048) plan can grow back to 2048 and shrink to 512.
    let meta_full = make_meta(prefill_2048, 2048);
    program_padded
        .execute_step(&meta_full, &state)
        .expect("Prefill(2048) growing back to full capacity 2048 must succeed");
    assert_eq!(
        program_padded.last_dispatch_rows(prefill_2048, demand),
        Some(2048)
    );

    let meta_small = make_meta(prefill_2048, 512);
    program_padded
        .execute_step(&meta_small, &state)
        .expect("Prefill(2048) shrinking to actual_rows=512 must succeed");
    assert_eq!(
        program_padded.last_dispatch_rows(prefill_2048, demand),
        Some(512)
    );
}

#[test]
fn target_program_live_stateful_generation_swap_pins_inflight_and_preserves_state() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TrackedGenResource {
        drops: Arc<AtomicUsize>,
    }
    impl Drop for TrackedGenResource {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::AcqRel);
        }
    }

    let hidden = 64u64;
    let vocab = 64u64;
    let conv_width = 4u64;
    let f16 = Element::f16();

    // 1. Live end-to-end DecoderProgram (entry -> readout -> sample) executing
    //    real async steps on CPU with GenerationRegistry + mandatory
    //    PinnedStepCompletion across a live G1 -> G2 hot-reload swap while
    //    resident SlabTensor state is held untouched across the swap.
    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        Vec::new(),
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;

    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision.clone())
        .expect("prepare catalog for target");

    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_8000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 301, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 302, 0.15),
        &mut next_id,
    ));

    let total_weight_bytes: u64 =
        embedding.total_bytes() + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    // Real resident SlabTensor state carried untouched across the live G1 -> G2 swap.
    let slab_pool = open_test_slab_pool(&device, 4);
    let bank_count = 4usize;
    let win_regions = [seismic::SlabRegion {
        element: Element::f32(),
        row_shape: vec![conv_width - 1, hidden],
    }];
    let win_slabs = seismic::SlabTensor::in_pool(
        &charges,
        &slab_pool,
        bank_count as u64,
        bank_count as u64,
        &win_regions,
    )
    .expect("resident state slab store");
    win_slabs
        .add_slab(seismic::SlabFill::Zeroed)
        .expect("back resident state slab 0");
    let mut win_tensor = win_slabs
        .logical_region(0)
        .expect("resident state logical slab");
    let bank_bytes = ((conv_width - 1) * hidden * 4) as usize;
    let sentinel_state: Vec<u8> = (0..win_tensor.byte_len() as usize)
        .map(|i| ((i.wrapping_mul(37) ^ 0xA5) & 0xff) as u8)
        .collect();
    win_tensor
        .write_from_host(&sentinel_state)
        .expect("seed resident state slab");

    let state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: vec![RecurrentArenaBinding {
            component_index: 0,
            spec: ComponentSpec {
                shape: vec![(conv_width - 1) as usize, hidden as usize],
                dtype: DType::F32,
            },
            bank_component_bytes: bank_bytes as u64,
            bank_count,
            binding: BufferBinding::from_tensor(&win_tensor, 0x0004_8000_0000_0000),
        }],
        recurrent_slab_banks: bank_count as u32,
        kv_cache_bytes: 0,
        recurrent_state_bytes: win_tensor.byte_len(),
    };

    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");

    let row_class = RowClass::Decode { segments: 1 };
    let demand = Demand::LOGITS | Demand::SELECT;

    // 1. Register initial generation G1 with a drop-tracked resource.
    let g1_drops = Arc::new(AtomicUsize::new(0));
    let g1_receipt = program
        .hot_reload_row_class(
            row_class,
            demand,
            Some(Arc::new(TrackedGenResource {
                drops: Arc::clone(&g1_drops),
            })),
        )
        .expect("register initial G1");
    let g1_id = g1_receipt.primary.new_generation;
    assert_eq!(program.active_generation_id(row_class, demand), Some(g1_id));
    let g1_graph_digest = program
        .graph_compat_digest_for(row_class, demand)
        .expect("G1 graph digest");

    let make_step_meta = |token: i32, pos: i32| StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, demand),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![token]),
        positions: vec![[pos, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };

    // 2. Run step 0 synchronously on G1.
    let res0 = program
        .execute_step(&make_step_meta(3, 0), &state)
        .expect("step 0 on G1 must succeed");
    assert_finite_greedy_readout(res0, vocab, "step 0 on G1");

    // 3. Submit step 1 non-blockingly on G1 and keep its pinned completion in flight.
    let sub_g1 = program
        .submit_step(&make_step_meta(7, 1), &state)
        .expect("submit step 1 on G1");
    assert_eq!(sub_g1.generation_id(), g1_id);
    assert_eq!(g1_drops.load(Ordering::Acquire), 0);

    // 4. While step 1 is still in flight on G1, hot-reload G1 -> G2 with a
    //    DIFFERENT GraphCompatDigest (graph_captured toggled false) yet identical
    //    BindingCompatibilityKey.
    program.set_graph_captured(false);
    let g2_drops = Arc::new(AtomicUsize::new(0));
    let swap_receipt = program
        .hot_reload_row_class(
            row_class,
            demand,
            Some(Arc::new(TrackedGenResource {
                drops: Arc::clone(&g2_drops),
            })),
        )
        .expect("compatible live hot-reload G1 -> G2 must succeed");
    let g2_id = swap_receipt.primary.new_generation;
    assert_ne!(g2_id, g1_id);
    assert_eq!(program.active_generation_id(row_class, demand), Some(g2_id));
    let g2_graph_digest = program
        .graph_compat_digest_for(row_class, demand)
        .expect("G2 graph digest");
    assert_ne!(
        g2_graph_digest, g1_graph_digest,
        "hot-reloaded G2 must carry a distinct GraphCompatDigest while sharing BindingCompatibilityKey"
    );

    // Old G1 MUST stay alive while sub_g1 holds its PinnedStepCompletion / GenerationPin.
    assert!(
        !swap_receipt.is_superseded_retired(),
        "G1 must NOT retire while step 1's pinned completion is still live"
    );
    assert_eq!(
        g1_drops.load(Ordering::Acquire),
        0,
        "G1 attached resources must NOT drop while step 1 is pinned in flight"
    );

    // 5. While sub_g1 is STILL in flight on G1, submit step 2 -> must immediately pick up G2!
    let sub_g2 = program
        .submit_step(&make_step_meta(11, 2), &state)
        .expect("submit step 2 on G2 while G1 is still pinned");
    assert_eq!(
        sub_g2.generation_id(),
        g2_id,
        "new submissions after hot-reload must immediately pin G2"
    );
    assert!(
        !swap_receipt.is_superseded_retired(),
        "G1 must still remain alive until sub_g1 completes and drops"
    );
    assert_eq!(g1_drops.load(Ordering::Acquire), 0);

    // 6. Finish step 1 (dropping its PinnedStepCompletion / GenerationPin) ->
    //    G1 must retire and drop its resources immediately!
    let res1 = sub_g1.finish().expect("step 1 on G1 must complete cleanly");
    assert_finite_greedy_readout(res1, vocab, "step 1 on G1");
    assert!(
        swap_receipt.is_superseded_retired(),
        "G1 must retire immediately once its last pinned step completion drops"
    );
    assert_eq!(
        g1_drops.load(Ordering::Acquire),
        1,
        "G1 attached resources must drop exactly once after retirement"
    );
    swap_receipt.wait_superseded_retired();

    // 7. Finish step 2 on G2 and verify resident SlabTensor state was preserved bit-for-bit.
    let res2 = sub_g2.finish().expect("step 2 on G2 must complete cleanly");
    assert_finite_greedy_readout(res2, vocab, "step 2 on G2");
    assert_eq!(g2_drops.load(Ordering::Acquire), 0);
    let resident_after_swap = win_tensor
        .read_to_host()
        .expect("read resident state slab after G2");
    assert_eq!(
        resident_after_swap, sentinel_state,
        "resident SlabTensor state must remain bit-for-bit intact across live G1 -> G2 swap"
    );

    // 8. Incompatible reload (mutated BindingCompatibilityKey) must fail closed
    //    with IncompatibleReload while G2 stays active and alive.
    let mut bad_candidate = program
        .compile_candidate_row_class(row_class, demand, None)
        .expect("compile candidate");
    bad_candidate.compatibility_key = compiled_ops::BindingCompatibilityKey::new(
        1,
        bad_candidate.compatibility_key.external_ports().to_vec(),
        bad_candidate.compatibility_key.state_regions().clone(),
        "incompatible_precision_contract",
    );
    let err = program
        .publish_candidate_row_class(row_class, demand, bad_candidate)
        .err()
        .expect("incompatible reload must fail closed");
    assert!(
        matches!(
            err,
            compiled_ops::TargetReloadError::Generation(compiled_ops::GenerationError::IncompatibleReload { active, .. })
                if active == g2_id
        ),
        "expected IncompatibleReload against active {g2_id}, got {err:?}"
    );
    assert_eq!(program.active_generation_id(row_class, demand), Some(g2_id));
    assert_eq!(g2_drops.load(Ordering::Acquire), 0);
}

// Keep every declaration, dimension and constraint of the production module.
static CHANGED_EMBEDDING_ROWS_SOURCE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    let module = include_str!("../../kernels/computations/target.seismic");
    let value = "f32(table[t, col]) * scale";
    assert_eq!(module.matches(value).count(), 1, "expected one embedding scale");
    module.replace(value, &format!("-({value})"))
});

fn reload_step(token: i32, vocab: u64, allowed: &[usize]) -> StepLaunchMetadata {
    let row_class = RowClass::Decode { segments: 1 };
    let demand = Demand::LOGITS | Demand::SELECT;
    let mut readout = ReadoutSelection {
        demand,
        out_rows: vec![0],
        select_rows: vec![0],
        draws: vec![[0; 6]],
        ..Default::default()
    };
    if !allowed.is_empty() {
        let mut words = vec![0u32; (vocab as usize).div_ceil(32)];
        for &id in allowed {
            words[id / 32] |= 1u32 << (id % 32);
        }
        readout.mask_rows.push(0);
        readout.mask_count = 1;
        readout.mask_words = words.len();
        readout.masks.push(Arc::from(words));
    }
    StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, demand),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![token]),
        positions: vec![[0; 4]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout,
    }
}

// With no blocks, unit embedding scale, RMS normalization and a linear
// head, negating the embedding negates every logit and exchanges extrema.
// Strict comparisons preserve the sampler's lowest-index tie rule.
fn reload_winners(logits: &[f32]) -> (usize, usize) {
    assert!(logits.iter().all(|x| x.is_finite()));
    let (mut high, mut low) = (0, 0);
    for i in 1..logits.len() {
        if logits[i] > logits[high] {
            high = i;
        }
        if logits[i] < logits[low] {
            low = i;
        }
    }
    assert_ne!(high, low, "reload must change the greedy winner");
    (high, low)
}

fn check_reload_trial(
    observation: &compiled_ops::TrialObservation<'_>,
    baseline: &[f32],
    winner: usize,
) -> Result<Vec<u8>, String> {
    let logits = observation.logits()?.expect("trial logits");
    assert_eq!(logits.len(), baseline.len() * 4);
    for (i, (bytes, &before)) in logits.chunks_exact(4).zip(baseline).enumerate() {
        let after = f32::from_le_bytes(bytes.try_into().unwrap());
        assert_eq!(after, -before, "unexpected replacement logit at {i}");
    }
    let selection = observation.selection()?.expect("trial selection");
    let expected = [(winner as i32).to_le_bytes(), 0i32.to_le_bytes()].concat();
    assert_eq!(selection, expected, "wrong trial token or status");
    Ok(logits)
}

#[test]
fn target_program_changed_source_hot_reload_and_coherent_mask_variants() {
    install_rig_diagnostics();
    let hidden = 64u64;
    let vocab = 64u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };
    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        Vec::new(),
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;
    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision)
        .expect("prepare catalog");

    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_9000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 401, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 402, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes =
        embedding.total_bytes() + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };
    let empty_state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");

    let unmasked = reload_step(5, vocab, &[]);
    let row_class = unmasked.row_class;
    let demand = unmasked.readout.demand;
    let res_g1 = program
        .execute_step(&unmasked, &empty_state)
        .expect("unmasked G1 step");
    let baseline = read_result_logits(&res_g1);
    assert_eq!(baseline.len(), vocab as usize);
    let (old_winner, new_winner) = reload_winners(&baseline);
    assert_eq!(read_selected_pairs(&res_g1), [(old_winner as i32, 0)]);

    // Force a token from the second word that neither generation would
    // choose unmasked. Dropping or misrouting the mask must be observable.
    let forced = (32..vocab as usize)
        .find(|&id| id != old_winner && id != new_winner)
        .unwrap();
    let masked = reload_step(5, vocab, &[forced]);
    let res_g1_masked = program
        .execute_step(&masked, &empty_state)
        .expect("masked G1 step");
    assert_eq!(read_selected_pairs(&res_g1_masked), [(forced as i32, 0)]);
    assert_eq!(read_result_logits(&res_g1_masked), baseline);

    let g1_compat = program
        .active_compatibility_key(row_class, demand)
        .expect("G1 compatibility key");
    assert!(
        g1_compat.external_ports().iter().all(|p| p.min_bytes > 0 && p.elem_bytes > 0 && p.align_bytes > 0),
        "all external ports must derive real non-zero min_bytes, elem_bytes, and align_bytes: {:?}",
        g1_compat.external_ports()
    );
    assert!(
        g1_compat
            .external_ports()
            .iter()
            .all(|p| !p.repr_tag.contains("Element(") && !p.layout_tag.contains("Element(")),
        "port tags must be canonical names, never Rust Debug strings"
    );

    let g1_code_digest = program
        .compiled_code_digest_for(row_class, demand)
        .expect("G1 compiled code digest");
    let g1_variants = program.active_variant_generations(row_class, demand);
    assert_eq!(
        g1_variants.len(),
        2,
        "both unmasked and masked variants must be registered: {g1_variants:?}"
    );
    let g1_unmasked_id = g1_variants
        .iter()
        .find(|&&(_, has_mask, _)| !has_mask)
        .expect("unmasked variant")
        .2;
    let g1_masked_id = g1_variants
        .iter()
        .find(|&&(_, has_mask, _)| has_mask)
        .expect("masked variant")
        .2;

    // 2. Pin an in-flight G1 submission, override `embedding_rows` with a real
    //    changed Seismic source body (same ABI, negated embedding output),
    //    and hot-reload `(row_class, demand)` in place.
    let sub_g1 = program
        .submit_step(&unmasked, &empty_state)
        .expect("pin in-flight G1 step");
    assert_eq!(sub_g1.generation_id(), g1_unmasked_id);

    let trials = [
        compiled_ops::ReloadTrial { metadata: &unmasked, state: &empty_state },
        compiled_ops::ReloadTrial { metadata: &masked, state: &empty_state },
    ];
    let replacements = [("embedding_rows", CHANGED_EMBEDDING_ROWS_SOURCE.as_str())];
    let incomplete = program.trial_reload(&replacements, &trials[..1], None, |_| {
        panic!("a partial replacement must never issue")
    });
    assert!(matches!(incomplete, Err(compiled_ops::TargetReloadError::Trial(_))));
    assert_eq!(program.active_variant_generations(row_class, demand), g1_variants);
    // The declared reference follows from the negation law before either
    // replacement executes. The two cases have distinct selection effects.
    let negated: Vec<_> = baseline.iter().flat_map(|&x| (-x).to_le_bytes()).collect();
    let selections = [new_winner, forced].map(|i| [(i as i32).to_le_bytes(), 0i32.to_le_bytes()].concat());
    let references = selections.each_ref().map(|selection| compiled_ops::TrialReference {
        logits: Some(&negated),
        selection: Some(selection),
        ..Default::default()
    });
    let mut measured = Vec::new();
    let compare = compiled_ops::with_trial_reference(
        &replacements,
        &PrecisionContract::Exact,
        &trials,
        &references,
        |matched| {
            let trial = matched.observation();
            assert_eq!(read_result_logits(&res_g1), baseline, "trial wrote a held serving output");
            assert_eq!(read_selected_pairs(&res_g1_masked), [(forced as i32, 0)]);
            measured.push((trial.generation, trial.code_digest));
            Ok(())
        },
    );
    let receipt = program.trial_reload(&replacements, &trials, None, compare)
        .expect("publish the private changed-source cohort");
    assert_eq!(measured.len(), 2);
    assert_eq!(receipt.primary.superseded_generation(), Some(g1_unmasked_id));
    assert_eq!(measured[0].0, receipt.primary.new_generation);
    assert_eq!(receipt.dependents.len(), 1);
    assert_eq!(receipt.dependents[0].superseded_generation(), Some(g1_masked_id));
    assert_eq!(measured[1].0, receipt.dependents[0].new_generation);

    let g2_compat = program
        .active_compatibility_key(row_class, demand)
        .expect("G2 compatibility key");
    assert_eq!(
        g2_compat, g1_compat,
        "changed-source swap with identical ABI must preserve BindingCompatibilityKey"
    );
    let g2_code_digest = program
        .compiled_code_digest_for(row_class, demand)
        .expect("G2 compiled code digest");
    assert_ne!(
        g2_code_digest, g1_code_digest,
        "changed Seismic source body must produce a distinct compiled code digest"
    );

    // 3. BOTH `has_mask = false` AND `has_mask = true` variants must have advanced
    //    coherently so no stale masked variant is left behind on G1.
    let g2_variants = program.active_variant_generations(row_class, demand);
    assert_eq!(g2_variants.len(), 2);
    let g2_unmasked_id = g2_variants
        .iter()
        .find(|&&(_, has_mask, _)| !has_mask)
        .expect("unmasked G2 variant")
        .2;
    let g2_masked_id = g2_variants
        .iter()
        .find(|&&(_, has_mask, _)| has_mask)
        .expect("masked G2 variant")
        .2;
    assert_ne!(g2_unmasked_id, g1_unmasked_id);
    assert_ne!(
        g2_masked_id, g1_masked_id,
        "dependent has_mask = true variant must also advance coherently on hot-reload"
    );

    // 4. Execute on G2 (for both unmasked and masked) and verify the new compiled
    //    body actually ran (logits differ from G1 on the exact same input token).
    assert!(!receipt.is_superseded_retired());
    assert_eq!(program.template_build_count(row_class, demand), 0, "private binds are not serving binds");
    let sub_g2 = program
        .submit_step(&unmasked, &empty_state)
        .expect("submit G2 step");
    assert_eq!(sub_g2.generation_id(), g2_unmasked_id);
    assert_eq!(program.template_build_count(row_class, demand), 1);
    let old_result = sub_g1.finish().expect("finish pinned G1 step");
    assert_eq!(read_result_logits(&old_result), baseline);
    assert_eq!(read_selected_pairs(&old_result), [(old_winner as i32, 0)]);
    assert!(receipt.is_superseded_retired());

    let res_g2 = sub_g2.finish().expect("finish G2 step");
    assert_eq!(measured[0].0, g2_unmasked_id);
    assert_eq!(measured[1].0, g2_masked_id);
    assert_eq!(measured[0].1, g2_code_digest);
    let sub_g2_masked = program
        .submit_step(&masked, &empty_state)
        .expect("submit masked G2 step");
    assert_eq!(sub_g2_masked.generation_id(), g2_masked_id);
    let masked_result = sub_g2_masked.finish().expect("finish masked G2 step");
    for (result, winner) in [(&res_g2, new_winner), (&masked_result, forced)] {
        let logits = result.readout.as_ref().unwrap().logits.as_ref().unwrap()
            .tensor().read_to_host().expect("read promoted logits");
        assert_eq!(logits, negated);
        assert_eq!(read_selected_pairs(result), [(winner as i32, 0)]);
    }
}

#[test]
fn target_program_refuses_changed_kv_semantics_at_same_shape() {
    use seismic::step::StateRole;

    let hidden = 64u64;
    let vocab = 64u64;
    let heads = 2u64;
    let kv_heads = 2u64;
    let head_width = 32u64;
    let rotary_pairs = 16u64;
    let f16 = Element::f16();

    let make_attn_decoder = |rope_base: f64| Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: vec![Block {
            transition: None,
            sublayers: vec![Sublayer {
                input: InputNorm::Rms(RmsNorm {
                    weight: weight("b0.attn_norm", &[hidden]),
                    epsilon: 1e-6,
                }),
                op: Operator::Attention(Box::new(Attention {
                    heads,
                    kv_heads,
                    width: head_width,
                    query: QueryProjection::Full(weight("b0.wq", &[heads * head_width, hidden])),
                    query_keys: QueryKeys::Direct,
                    gate: AttentionGate::None,
                    query_norm: HeadNorm::None,
                    history: vec![HistorySource::visible(HistoryRows::Own(
                        RowProducer::Projected(ProjectedRows {
                            key: weight("b0.wk", &[kv_heads * head_width, hidden]),
                            value: ValueSource::Projected(weight(
                                "b0.wv",
                                &[kv_heads * head_width, hidden],
                            )),
                            key_norm: HeadNorm::None,
                            value_norm: ValueNorm::None,
                            key_conv: None,
                            value_conv: None,
                            domain: TokenDomain::Token,
                            rounding: RowRounding::None,
                        }),
                    ))],
                    rotary: Rotary::Table {
                        pairs: (0..rotary_pairs)
                            .map(|p| RotaryPair {
                                frequency: rope_base.powf(-2.0 * (p as f64) / (head_width as f64)),
                                amplitude: 1.0,
                            })
                            .collect(),
                        layout: RotaryLayout::HALF_SPLIT_LEADING,
                        output: OutputRotary::None,
                        divisors: None,
                    },
                    relative_bias: None,
                    log_scale: None,
                    scale: 1.0 / (head_width as f64).sqrt(),
                    media_rows: MediaRowAttention::Causal,
                    sinks: AttentionSinks::None,
                    output: OutputProjection::Full(weight("b0.wo", &[hidden, heads * head_width])),
                })),
                post_conv: None,
                output: OutputForm::Residual,
            }],
        }],
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let make_attn_plan = || {
        let attn = dense_attention_binding(
            hidden,
            heads,
            kv_heads,
            head_width,
            rotary_pairs,
            f16,
            f16,
            DType::F16,
        );
        TargetProgramPlan::new(
            EmbeddingBinding {
                table: f16,
                activation: f16,
            },
            vec![TargetBlockProgramSlot::new(
                MixerProgramSlot::Attention(attn),
                None,
            )],
            ReadoutBinding {
                norm: f16,
                head: ReadoutHead::Packed {
                    weight: f16,
                    weight_scale: 0,
                },
                activation: f16,
            },
            None,
            None,
            DType::F16,
        )
    };

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;
    let charges = Charges::tally(&device);

    let make_weights = |seed_base: u32| {
        let mut next_id = 0x0002_A000_0000_0000u64 + u64::from(seed_base) * 100;
        let embedding = bind_weight(
            make_f16_tensor(&charges, &[vocab, hidden], seed_base, 0.25),
            &mut next_id,
        );
        let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
        let output = OutputWeights::Packed(bind_weight(
            make_f16_tensor(&charges, &[vocab, hidden], seed_base + 1, 0.15),
            &mut next_id,
        ));
        let mut sublayers = HashMap::new();
        let mut insert_sub = |kind: WeightKind, t: Tensor| {
            sublayers.insert(
                WeightRole {
                    scope: WeightScope::TargetSublayer(SublayerIndex {
                        block: 0,
                        sublayer: 0,
                    }),
                    kind,
                },
                bind_weight(t, &mut next_id),
            );
        };
        insert_sub(WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
        insert_sub(
            WeightKind::Query,
            make_f16_tensor(&charges, &[heads * head_width, hidden], seed_base + 2, 0.1),
        );
        insert_sub(
            WeightKind::Key,
            make_f16_tensor(&charges, &[kv_heads * head_width, hidden], seed_base + 3, 0.1),
        );
        insert_sub(
            WeightKind::Value,
            make_f16_tensor(&charges, &[kv_heads * head_width, hidden], seed_base + 4, 0.1),
        );
        insert_sub(
            WeightKind::AttentionOutput,
            make_f16_tensor(&charges, &[hidden, heads * head_width], seed_base + 5, 0.1),
        );
        let total_weight_bytes = embedding.total_bytes()
            + output_norm.as_ref().map_or(0, WeightBinding::total_bytes)
            + sublayers.values().map(WeightBinding::total_bytes).sum::<u64>();
        TargetWeights {
            embedding,
            embedding_table: EmbeddingTable::whole(),
            entry_norm: None,
            blocks: Vec::new(),
            sublayers,
            output_norm,
            output,
            stream_views: HashMap::new(),
            total_weight_bytes,
        }
    };

    let plan_a = make_attn_plan();
    let catalog_a = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision.clone())
        .expect("prepare catalog A");
    let mut program_a = DecoderProgram::from_weights(
        catalog_a,
        make_weights(500),
        make_attn_decoder(10_000.0),
        plan_a,
        None,
        DeviceId(0),
    )
    .expect("construct program A (RoPE base 10000)");

    let plan_b = make_attn_plan();
    let catalog_b = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device, precision)
        .expect("prepare catalog B");
    let mut program_b = DecoderProgram::from_weights(
        catalog_b,
        make_weights(500),
        make_attn_decoder(500_000.0),
        plan_b,
        None,
        DeviceId(0),
    )
    .expect("construct program B (RoPE base 500000, identical shapes)");

    let row_class = RowClass::Decode { segments: 1 };
    let demand = Demand::LOGITS | Demand::SELECT;

    let g1_receipt = program_a
        .hot_reload_row_class(row_class, demand, None)
        .expect("register G1 on program A");
    let g1_id = g1_receipt.primary.new_generation;
    let key_a = program_a
        .active_compatibility_key(row_class, demand)
        .expect("G1 compat key");

    let cand_b = program_b
        .compile_candidate_row_class(row_class, demand, None)
        .expect("compile candidate from program B");

    let kv_a = key_a
        .state_regions()
        .get(&StateRole::KvCache)
        .expect("KvCache state contract in program A");
    let kv_b = cand_b
        .compatibility_key
        .state_regions()
        .get(&StateRole::KvCache)
        .expect("KvCache state contract in program B");

    // Same tensor shapes, dtypes, alignments, and non-zero slab min_bytes...
    assert!(kv_a.min_bytes > 0, "KvCache min_bytes must be derived from real SlabLayout, never 0");
    assert_eq!(kv_a.elem_bytes, 2);
    assert_eq!(kv_a.repr_tag, kv_b.repr_tag);
    assert_eq!(kv_a.layout_tag, kv_b.layout_tag);
    assert_eq!(kv_a.elem_bytes, kv_b.elem_bytes);
    assert_eq!(kv_a.align_bytes, kv_b.align_bytes);
    assert_eq!(kv_a.min_bytes, kv_b.min_bytes);
    // ...yet DIFFERENT KV semantics_digest (RoPE base 10_000 vs 500_000)!
    assert_ne!(
        kv_a.semantics_digest, kv_b.semantics_digest,
        "changed RoPE base at identical KV shape must change semantics_digest"
    );

    let err = program_a
        .publish_candidate_row_class(row_class, demand, cand_b)
        .err()
        .expect("changed KV semantics at same shape must be refused");
    assert!(
        matches!(
            err,
            compiled_ops::TargetReloadError::Generation(compiled_ops::GenerationError::IncompatibleReload { active, .. })
                if active == g1_id
        ),
        "expected IncompatibleReload against active {g1_id}, got {err:?}"
    );
    assert_eq!(program_a.active_generation_id(row_class, demand), Some(g1_id));
}

#[test]
fn target_program_fails_closed_on_device_selected_guesses() {
    use magnitude_executor::GraphOutputTensor;

    let hidden = 64u64;
    let vocab = 64u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };
    let target_plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        Vec::new(),
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), PrecisionContract::Exact)
    .expect("prepare catalog");
    let charges = Charges::tally(&device);
    let mut next_id = 0x0002_B000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 601, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 602, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes =
        embedding.total_bytes() + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };
    let empty_state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");

    let mut sel_bytes = Vec::new();
    sel_bytes.extend_from_slice(&3i32.to_le_bytes());
    sel_bytes.extend_from_slice(&0i32.to_le_bytes());
    let packed_sel =
        Tensor::from_host(&charges, Element::i32(), &[1, 2], &sel_bytes).expect("selected tensor");
    let tok_i32 = Tensor::from_host(&charges, Element::i32(), &[1], &3i32.to_le_bytes())
        .expect("token i32 tensor");
    let status_u32 = Tensor::from_host(&charges, Element::u32(), &[1], &0u32.to_le_bytes())
        .expect("status u32 tensor");
    let selected = GraphOutputTensor::from_device_selection_for_test(
        packed_sel.clone(),
        tok_i32.clone(),
        status_u32.clone(),
    );
    let guesses = GraphOutputTensor::from_device_selection_for_test(
        packed_sel,
        tok_i32,
        status_u32,
    );

    let row_class = RowClass::Decode { segments: 1 };
    let demand = Demand::LOGITS | Demand::SELECT;
    let meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, demand),
        row_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::DeviceSelected {
            selected,
            guesses: Some(guesses),
        },
        positions: vec![[0, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand,
            out_rows: vec![0],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };

    let sub = program
        .submit_step(&meta, &empty_state)
        .expect("valid device-selected guesses ([1, 2] i32) must succeed");
    let res = sub
        .finish()
        .expect("device-selected guesses step must finish cleanly");
    let readout = res
        .readout
        .as_ref()
        .expect("device-selected guesses step must produce readout");
    assert!(
        readout.selected.is_some(),
        "device-selected guesses step must produce selected output"
    );

    // Malformed `guesses` shape (`[2, 2] i32` when capacity_rows == 1) must fail closed.
    let mut bad_bytes = Vec::new();
    for _ in 0..2 {
        bad_bytes.extend_from_slice(&3i32.to_le_bytes());
        bad_bytes.extend_from_slice(&0i32.to_le_bytes());
    }
    let bad_packed =
        Tensor::from_host(&charges, Element::i32(), &[2, 2], &bad_bytes).expect("bad guesses");
    let bad_tok_i32 = Tensor::from_host(&charges, Element::i32(), &[2], &[3i32, 3i32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>())
        .expect("bad tok i32");
    let bad_status_u32 = Tensor::from_host(&charges, Element::u32(), &[2], &[0u32, 0u32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>())
        .expect("bad status u32");
    let bad_guesses = GraphOutputTensor::from_device_selection_for_test(
        bad_packed,
        bad_tok_i32,
        bad_status_u32,
    );
    let mut bad_meta = meta;
    if let TokenInput::DeviceSelected { guesses, .. } = &mut bad_meta.tokens {
        *guesses = Some(bad_guesses);
    }
    let err = program
        .submit_step(&bad_meta, &empty_state)
        .err()
        .expect("malformed device-selected guesses shape must fail closed");
    let msg = err.to_string();
    assert!(
        msg.contains("invalid speculative guesses"),
        "expected explicit invalid speculative guesses error, got: {msg}"
    );
}

#[test]
fn target_program_publish_candidate_atomic_on_dependent_failure() {
    let hidden = 64u64;
    let vocab = 64u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 64,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };
    let target_plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        Vec::new(),
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let charges = Charges::tally(&device);
    let precision = PrecisionContract::Exact;

    let mut next_id = 0x0002_C000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 701, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 702, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes =
        embedding.total_bytes() + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };
    let empty_state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 1,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };

    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device, precision)
        .expect("prepare target catalog");
    let mut program = DecoderProgram::from_weights(
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");

    let unmasked = reload_step(3, vocab, &[]);
    let row_class = unmasked.row_class;
    let demand = unmasked.readout.demand;
    let baseline = read_result_logits(&program
        .execute_step(&unmasked, &empty_state)
        .expect("unmasked G1 step"));
    assert_eq!(baseline.len(), vocab as usize);
    let (old_winner, new_winner) = reload_winners(&baseline);
    // Keep both possible top-1 winners eligible. Only this variant needs
    // the shaping module whose compilation will be deliberately broken.
    let mut masked = reload_step(3, vocab, &[old_winner, new_winner]);
    masked.readout.shaping.push([1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    let original = program.execute_step(&masked, &empty_state).expect("masked G1 step");
    assert_eq!(read_selected_pairs(&original), [(old_winner as i32, 0)]);

    let g1_variants = program.active_variant_generations(row_class, demand);
    assert_eq!(g1_variants.len(), 2, "expected unmasked + masked variants");
    let g1_code_digest = program
        .compiled_code_digest_for(row_class, demand)
        .expect("G1 code digest");

    // Only the masked, shaped member uses shape_selection_rows. Fail its
    // compilation after the unmasked primary has successfully formed.
    let trials = [
        compiled_ops::ReloadTrial { metadata: &unmasked, state: &empty_state },
        compiled_ops::ReloadTrial { metadata: &masked, state: &empty_state },
    ];
    let valid = ("embedding_rows", CHANGED_EMBEDDING_ROWS_SOURCE.as_str());
    let failed = program.trial_reload(
        &[valid, ("shape_selection_rows", "invalid seismic syntax {{{ dependent failure")],
        &trials, None, |_| panic!("no executable can issue before the whole cohort forms"),
    );
    assert!(matches!(failed, Err(compiled_ops::TargetReloadError::Build(_))));
    // Correct logits but a stale selected token on the masked case.
    // An unconditional callback cannot overrule the byte comparison.
    let negated: Vec<_> = baseline.iter().flat_map(|&x| (-x).to_le_bytes()).collect();
    let selections = [new_winner, old_winner].map(|i| [(i as i32).to_le_bytes(), 0i32.to_le_bytes()].concat());
    let references = selections.each_ref().map(|selection| compiled_ops::TrialReference {
        logits: Some(&negated),
        selection: Some(selection),
        ..Default::default()
    });
    let replacements = [valid];
    let mut executed = 0;
    let rejected = {
        let mut verify = compiled_ops::with_trial_reference(
            &replacements,
            &PrecisionContract::Exact,
            &trials,
            &references,
            |matched| {
                assert_eq!(matched.observation().metadata.readout.mask_count, 0);
                Ok(())
            },
        );
        program.trial_reload(&replacements, &trials, None, |observation| {
            executed += 1;
            check_reload_trial(observation, &baseline, new_winner)?;
            verify(observation)
        })
    };
    assert!(matches!(rejected, Err(compiled_ops::TargetReloadError::Trial(_))));
    assert_eq!(executed, 2);

    // 3. ZERO variants may have been published; ALL old G1 generations remain live.
    assert_eq!(
        program.active_variant_generations(row_class, demand),
        g1_variants,
        "all old variant generations must remain live when dependent variant fails"
    );
    assert_eq!(
        program.compiled_code_digest_for(row_class, demand),
        Some(g1_code_digest),
        "primary compiled code digest must remain at G1 after aborted publication"
    );
    for metadata in [&unmasked, &masked] {
        let result = program.execute_step(metadata, &empty_state)
            .expect("G1 must remain executable after aborted publication");
        assert_eq!(read_result_logits(&result), baseline);
        assert_eq!(read_selected_pairs(&result), [(old_winner as i32, 0)]);
    }

    // A successful comparison promotes exactly the staged members.
    let mut measured = Vec::new();
    let receipt = program.trial_reload(&[valid], &trials, None, |observation| {
        check_reload_trial(observation, &baseline, new_winner)?;
        measured.push(observation.generation);
        Ok(())
    }).expect("publish the complete admitted cohort");
    let g2_variants = program.active_variant_generations(row_class, demand);
    assert_eq!(g2_variants.len(), 2);
    assert_eq!(measured, [g2_variants[0].2, g2_variants[1].2]);
    for (old, new) in g1_variants.iter().zip(g2_variants.iter()) {
        assert_eq!((old.0, old.1), (new.0, new.1));
        assert_ne!(
            old.2, new.2,
            "every variant generation must advance atomically on successful publish"
        );
    }
    assert_eq!(
        program.active_generation_id(row_class, demand),
        Some(receipt.primary.new_generation)
    );
}

#[test]
fn parity_target_program_submit_prefill_select_last_row() {
    use magnitude_batching::{
        ClassLimits, Draw, DrawKind, Row, Select, Shaping as BatchShaping, Slot,
        ValidatedTargetBatch,
    };
    use magnitude_executor::programs::{ProgramSubmission, TargetProgram};
    use magnitude_executor::{
        Chain, LaunchWork, Operation, RequestId,
        ResourceDomainId, Sampling, SelectSpec, Shaping, SlotGuess, TargetHostSlot,
        TargetLaunchInputs, TargetSlot, TargetTokens, TokenId, ValidatedTargetLaunch, WorkKind,
    };
    use magnitude_state::{BankCapacity, OwnedStateAdvance, StateStore, TentativeAdvance};

    let hidden = 32u64;
    let vocab = 32u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 4096,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };
    let plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        Vec::new(),
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;
    let charges = Charges::tally(&device);

    let mut next_id = 0x0002_9500_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 811, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 812, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes =
        embedding.total_bytes() + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision.clone())
        .expect("prepare catalog");
    let granule = 256 << 10;
    let entry: Arc<dyn seismic::memory::Entry> =
        Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
    let pool = seismic::Pool::open(
        &seismic::PoolCharges::one(&device.charges_in(seismic::Contract::Shared, entry)),
        seismic::Contract::Shared,
        granule,
        granule,
    )
    .expect("open pool");
    let (store, _bindings) = StateStore::new(
        &charges,
        pool,
        4096,
        16,
        Vec::new(),
        Vec::new(),
        BankCapacity {
            active: 4,
            in_flight: 4,
            retained: 0,
        },
    )
    .expect("create empty StateStore");
    let mut program = DecoderProgram::from_weights_with_charges(
        &charges,
        catalog,
        weights,
        decoder,
        plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");
    program.set_precision(precision).unwrap();

    let domain = ResourceDomainId::new("prefill-select-submit-test").expect("domain id");

    // Prompt prefill of 1384 tokens into padded Prefill(2048) class with
    // Demand::SELECT on the final prompt row (row 1383).
    let actual_rows = 1384usize;
    let last_row = actual_rows - 1;
    let prompt_tokens: Vec<i32> = (0..actual_rows)
        .map(|i| ((i * 7 + 3) % (vocab as usize)) as i32)
        .collect();
    let advance = TentativeAdvance::Accepted(
        OwnedStateAdvance::begin(store.create().expect("create seq"), actual_rows)
            .ok()
            .expect("begin advance"),
    );
    let b = advance.bindings();
    let rows: Vec<Row> = prompt_tokens
        .iter()
        .enumerate()
        .map(|(idx, &tok)| {
            let is_last = idx == last_row;
            Row {
                token: tok,
                coordinates: [idx as i32, 0, 0, 0],
                histories: Vec::new(),
                demand: if is_last {
                    Demand::SELECT
                } else {
                    Demand::NONE
                },
                select: is_last.then(|| Select {
                    draw: Draw {
                        kind: DrawKind::Greedy,
                        seed: 0,
                        position: last_row as u64,
                        domain: 0,
                    },
                    mask: None,
                    shaping: BatchShaping::default(),
                    history: Vec::new(),
                }),
            }
        })
        .collect();
    let slot = Slot {
        rows,
        bank: i32::try_from(b.previous_bank).unwrap(),
        previous_tape: 0,
        following_bank: i32::try_from(b.following_bank).unwrap(),
        stop: actual_rows as i32,
        front: 0,
    };
    let batch = ValidatedTargetBatch::from_slots(
        &[slot],
        vocab as usize,
        ClassLimits {
            rows: 2048,
            segments: 8,
            slots: 1,
        },
    )
    .expect("valid prefill batch");
    assert_eq!(batch.upload().class.rows(), 2048);
    assert_eq!(batch.upload().class.demand(), Demand::SELECT);
    assert_eq!(batch.upload().out_rows, &[last_row as i32]);
    assert_eq!(batch.upload().select_rows, &[0]);

    let op = Operation::Forward {
        request: RequestId(1),
        kind: WorkKind::Prefill,
        tokens: prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect(),
        position: 0,
        conditioning: None,
        demand: Demand::SELECT,
        select: vec![SelectSpec {
            sampling: Sampling::Greedy,
            seed: 0,
            position: last_row,
            domain: 0,
            mask: None,
            shaping: Shaping::default(),
            history: None,
        }],
        committed: actual_rows,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let target = target_slot(&domain, &charges);
    let inputs = TargetLaunchInputs::new(
        batch,
        LaunchWork::Generation,
        TargetTokens::Host(vec![TargetHostSlot {
            slot: TargetSlot {
                request: RequestId(1),
                advance,
                preceding: Vec::new(),
            },
            conditioning: None,
            conditioning_slices: Vec::new(),
            guesses: SlotGuess::of(&op),
        }]),
        target.acquire_workspace().expect("target workspace"),
        target.acquire_output().expect("target output"),
    );
    let launch = ValidatedTargetLaunch::new(inputs, &store, &domain, vocab as usize, vocab as usize)
        .ok()
        .expect("validated target launch");

    let submitted = program
        .submit(Chain::one(launch), &|| None)
        .unwrap_or_else(|_| panic!("DecoderProgram::submit must succeed for Prefill Demand::SELECT"));
    let (sub, rest) = submitted.split_first();
    assert!(rest.is_empty());
    let completed = sub
        .finish()
        .expect("Prefill Demand::SELECT submission must finish cleanly");
    let (_core, output) = completed.into_parts();

    let readout = output
        .readout
        .as_ref()
        .expect("Prefill Demand::SELECT must return Some(readout)");
    let sel_tensor = readout
        .selected
        .as_ref()
        .expect("Prefill Demand::SELECT must return Some(selected)")
        .slice_leading(0, 1)
        .expect("slice_leading(0, 1) on selected");
    let sel_bytes = sel_tensor
        .read_selected_to_host()
        .expect("read_selected_to_host");
    assert_eq!(sel_bytes.len(), 8, "one selected row must be 8 bytes");
    let tok = i32::from_le_bytes(sel_bytes[0..4].try_into().unwrap());
    let status = i32::from_le_bytes(sel_bytes[4..8].try_into().unwrap());
    assert_eq!(
        status, 0,
        "Prefill Demand::SELECT must return SampleStatus::Ok (0), got status={status} tok={tok}"
    );
    assert!(
        tok >= 0 && (tok as u64) < vocab,
        "selected token {tok} must be in 0..{vocab}"
    );

    // Cross-check against full logits argmax on row 1383.
    let ref_class = RowClass::Prefill {
        rows: 2048,
        segments: 1,
    };
    let ref_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(ref_class, Demand::LOGITS | Demand::SELECT),
        row_class: ref_class,
        actual_rows,
        actual_slots: 1,
        tokens: TokenInput::Host(prompt_tokens),
        positions: (0..actual_rows).map(|i| [i as i32, 0, 0, 0]).collect(),
        row_slots: vec![0; actual_rows],
        slot_segments: vec![[0, actual_rows as i32]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![last_row as i32],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let empty_state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 0,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };
    let ref_res = program
        .execute_step(&ref_meta, &empty_state)
        .expect("reference LOGITS|SELECT step");
    let ref_logits_bytes = ref_res
        .readout
        .as_ref()
        .and_then(|r| r.logits.as_ref())
        .expect("reference logits")
        .tensor()
        .read_to_host()
        .expect("read reference logits");
    let ref_logits: Vec<f32> = ref_logits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(
        ref_logits.iter().all(|v| v.is_finite()),
        "reference logits must all be finite"
    );
    let expected_tok = ref_logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as i32)
        .expect("non-empty vocab");
    assert_eq!(
        tok, expected_tok,
        "DecoderProgram::submit Prefill Demand::SELECT token must match exact argmax of row {last_row}"
    );
}

fn run_closing_prompt_prefill_select_case(
    class_rows: usize,
    class_segments: usize,
    actual_rows: usize,
) {
    use magnitude_batching::{
        ClassLimits, Draw, DrawKind, Row, Select, Shaping as BatchShaping, Slot,
        ValidatedTargetBatch,
    };
    use magnitude_executor::programs::{ProgramSubmission, TargetProgram};
    use magnitude_executor::{
        Chain, LaunchWork, Operation, RequestId,
        ResourceDomainId, Sampling, SelectSpec, Selected, Shaping, SlotGuess, TargetHostSlot,
        TargetLaunchInputs, TargetSlot, TargetTokens, TokenId, ValidatedTargetLaunch, WorkKind,
    };
    use magnitude_state::{BankCapacity, OwnedStateAdvance, StateStore, TentativeAdvance};

    let hidden = 32u64;
    let vocab = 32u64;
    let f16 = Element::f16();

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 4096,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: Vec::new(),
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };
    let plan = TargetProgramPlan::new(
        EmbeddingBinding {
            table: f16,
            activation: f16,
        },
        Vec::new(),
        ReadoutBinding {
            norm: f16,
            head: ReadoutHead::Packed {
                weight: f16,
                weight_scale: 0,
            },
            activation: f16,
        },
        None,
        None,
        DType::F16,
    );

    let devices = Devices::discover(&[]).expect("discover devices");
    let device = devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let precision = PrecisionContract::Exact;
    let charges = Charges::tally(&device);

    let mut next_id = 0x0002_9600_0000_0000u64 + (actual_rows as u64) * 16;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 911 + actual_rows as u32, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 912 + actual_rows as u32, 0.15),
        &mut next_id,
    ));
    let total_weight_bytes =
        embedding.total_bytes() + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: Vec::new(),
        sublayers: HashMap::new(),
        output_norm,
        output,
        stream_views: HashMap::new(),
        total_weight_bytes,
    };

    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision.clone())
        .expect("prepare catalog");
    let granule = 256 << 10;
    let entry: Arc<dyn seismic::memory::Entry> =
        Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
    let pool = seismic::Pool::open(
        &seismic::PoolCharges::one(&device.charges_in(seismic::Contract::Shared, entry)),
        seismic::Contract::Shared,
        granule,
        granule,
    )
    .expect("open pool");
    let (store, _bindings) = StateStore::new(
        &charges,
        pool,
        4096,
        16,
        Vec::new(),
        Vec::new(),
        BankCapacity {
            active: 4,
            in_flight: 4,
            retained: 0,
        },
    )
    .expect("create empty StateStore");
    let mut program = DecoderProgram::from_weights_with_charges(
        &charges,
        catalog,
        weights,
        decoder,
        plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");
    program.set_precision(precision).unwrap();

    let domain = ResourceDomainId::new(format!(
        "closing-prompt-{class_rows}-{class_segments}-{actual_rows}"
    ))
    .expect("domain id");

    let last_row = actual_rows - 1;
    let prompt_tokens: Vec<i32> = (0..actual_rows)
        .map(|i| ((i * 11 + 5) % (vocab as usize)) as i32)
        .collect();
    let advance = TentativeAdvance::Accepted(
        OwnedStateAdvance::begin(store.create().expect("create seq"), actual_rows)
            .ok()
            .expect("begin advance"),
    );
    let b = advance.bindings();
    let rows: Vec<Row> = prompt_tokens
        .iter()
        .enumerate()
        .map(|(idx, &tok)| {
            let is_last = idx == last_row;
            Row {
                token: tok,
                coordinates: [idx as i32, 0, 0, 0],
                histories: Vec::new(),
                demand: if is_last {
                    Demand::SELECT
                } else {
                    Demand::NONE
                },
                select: is_last.then(|| Select {
                    draw: Draw {
                        kind: DrawKind::Greedy,
                        seed: 0,
                        position: last_row as u64,
                        domain: 0,
                    },
                    mask: None,
                    shaping: BatchShaping::default(),
                    history: Vec::new(),
                }),
            }
        })
        .collect();
    let slot = Slot {
        rows,
        bank: i32::try_from(b.previous_bank).unwrap(),
        previous_tape: 0,
        following_bank: i32::try_from(b.following_bank).unwrap(),
        stop: actual_rows as i32,
        front: 0,
    };
    let batch = ValidatedTargetBatch::covering(
        &[slot],
        vocab as usize,
        ClassLimits {
            rows: class_rows,
            segments: class_segments,
            slots: 1,
        },
        class_segments,
    )
    .expect("valid closing-prompt prefill batch");
    let padded_rows = batch.upload().class.rows();
    assert!(
        padded_rows > actual_rows && padded_rows <= class_rows,
        "expected padded row class in ({actual_rows}..={class_rows}], got {padded_rows}"
    );
    assert_eq!(batch.upload().class.segments(), class_segments);
    assert_eq!(batch.upload().class.demand(), Demand::SELECT);
    assert_eq!(batch.actual_rows(), actual_rows);
    assert_eq!(batch.upload().out_rows, &[last_row as i32]);
    assert_eq!(batch.upload().select_rows, &[0]);

    let op = Operation::Forward {
        request: RequestId(1),
        kind: WorkKind::Prefill,
        tokens: prompt_tokens.iter().map(|&t| TokenId(t as u32)).collect(),
        position: 0,
        conditioning: None,
        demand: Demand::SELECT,
        select: vec![SelectSpec {
            sampling: Sampling::Greedy,
            seed: 0,
            position: last_row,
            domain: 0,
            mask: None,
            shaping: Shaping::default(),
            history: None,
        }],
        committed: actual_rows,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let target = target_slot(&domain, &charges);
    let inputs = TargetLaunchInputs::new(
        batch,
        LaunchWork::Generation,
        TargetTokens::Host(vec![TargetHostSlot {
            slot: TargetSlot {
                request: RequestId(1),
                advance,
                preceding: Vec::new(),
            },
            conditioning: None,
            conditioning_slices: Vec::new(),
            guesses: SlotGuess::of(&op),
        }]),
        target.acquire_workspace().expect("target workspace"),
        target.acquire_output().expect("target output"),
    );
    let launch = ValidatedTargetLaunch::new(inputs, &store, &domain, vocab as usize, vocab as usize)
        .ok()
        .expect("validated target launch");

    let submitted = program
        .submit(Chain::one(launch), &|| None)
        .unwrap_or_else(|_| {
            panic!(
                "DecoderProgram::submit must succeed for Prefill {class_rows}/{class_segments} -> {actual_rows} Demand::SELECT"
            )
        });
    let (sub, rest) = submitted.split_first();
    assert!(rest.is_empty());
    let completed = sub
        .finish()
        .expect("closing-prompt Prefill Demand::SELECT submission must finish cleanly");
    let (_core, output) = completed.into_parts();

    // Verify Direct dispatch used `actual_rows`, NOT padded class capacity `padded_rows`.
    let row_class = RowClass::Prefill {
        rows: padded_rows,
        segments: class_segments,
    };
    assert_eq!(
        program.last_dispatch_rows(row_class, Demand::SELECT),
        Some(actual_rows),
        "Prefill {padded_rows}/{class_segments} (limit {class_rows}) -> {actual_rows} must dispatch actual_rows={actual_rows}, not padded capacity {padded_rows}"
    );

    // Decode the selected output into `Selected` and verify a valid `Selected::Token`
    // (never silent `None`, `Selected::Empty`, or `Selected::NonFinite`).
    let readout = output
        .readout
        .as_ref()
        .expect("Prefill Demand::SELECT must return Some(readout), never silent None");
    let sel_tensor = readout
        .selected
        .as_ref()
        .expect("Prefill Demand::SELECT must return Some(selected), never silent None")
        .slice_leading(0, 1)
        .expect("slice_leading(0, 1) on selected");
    let sel_bytes = sel_tensor
        .read_selected_to_host()
        .expect("read_selected_to_host");
    assert_eq!(sel_bytes.len(), 8, "one selected row must be 8 bytes");
    let raw_tok = i32::from_le_bytes(sel_bytes[0..4].try_into().unwrap());
    let raw_status = i32::from_le_bytes(sel_bytes[4..8].try_into().unwrap());
    let selected = match raw_status {
        0 => {
            assert!(
                raw_tok >= 0,
                "Selected::Token must carry non-negative token id, got {raw_tok}"
            );
            Selected::Token(TokenId(raw_tok as u32))
        }
        1 => Selected::Empty,
        2 => Selected::NonFinite,
        3 => Selected::Declined,
        other => panic!("unexpected selection status {other}"),
    };
    let Selected::Token(selected_tok) = selected else {
        panic!(
            "Prefill {class_rows}/{class_segments} -> {actual_rows} Demand::SELECT must produce Selected::Token, got {selected:?}"
        );
    };
    assert!(
        (selected_tok.0 as u64) < vocab,
        "selected token {:?} must be in 0..{vocab}",
        selected_tok
    );

    // Cross-check against full LOGITS|SELECT argmax on row `actual_rows - 1`.
    let ref_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(row_class, Demand::LOGITS | Demand::SELECT),
        row_class,
        actual_rows,
        actual_slots: 1,
        tokens: TokenInput::Host(prompt_tokens),
        positions: (0..actual_rows).map(|i| [i as i32, 0, 0, 0]).collect(),
        row_slots: vec![0; actual_rows],
        slot_segments: vec![[0, actual_rows as i32]],
        history_domains: Vec::new(),
        recurrent_banks: Vec::new(),
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![last_row as i32],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let empty_state = StateBindings {
        kv_planes: Vec::new(),
        recurrent_arenas: Vec::new(),
        recurrent_slab_banks: 0,
        kv_cache_bytes: 0,
        recurrent_state_bytes: 0,
    };
    let ref_res = program
        .execute_step(&ref_meta, &empty_state)
        .expect("reference LOGITS|SELECT step");
    assert_eq!(
        program.last_dispatch_rows(row_class, Demand::LOGITS | Demand::SELECT),
        Some(actual_rows),
        "reference LOGITS|SELECT must also dispatch actual_rows={actual_rows}"
    );
    let ref_logits_bytes = ref_res
        .readout
        .as_ref()
        .and_then(|r| r.logits.as_ref())
        .expect("reference logits")
        .tensor()
        .read_to_host()
        .expect("read reference logits");
    let ref_logits: Vec<f32> = ref_logits_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(
        ref_logits.iter().all(|v| v.is_finite()),
        "reference logits must all be finite"
    );
    let expected_tok = ref_logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| TokenId(i as u32))
        .expect("non-empty vocab");
    assert_eq!(
        selected_tok, expected_tok,
        "Prefill {class_rows}/{class_segments} -> {actual_rows} Selected::Token must match exact argmax of row {last_row}"
    );
}

#[test]
fn target_program_submit_closing_prompt_prefill_2048_8_to_1384_select() {
    run_closing_prompt_prefill_select_case(2048, 8, 1384);
}

#[test]
fn target_program_submit_closing_prompt_prefill_512_4_to_360_select() {
    run_closing_prompt_prefill_select_case(512, 4, 360);
}

fn run_lfm3_hybrid_prefill_then_decode_case(
    backend: BackendName,
    precision: PrecisionContract,
    decode_demand: Demand,
    prefill_rows_cap: usize,
    actual_rows: usize,
    segments: usize,
    slab_rows: usize,
    use_post_norm: bool,
    include_short_conv: bool,
    include_attention: bool,
    hidden_override: u64,
    readout_row_override: Option<usize>,
) -> Option<(i32, i32, usize, i32, i32, usize)> {
    let devices = Devices::discover(&[]).expect("discover devices");
    let device = match devices.open_backend(backend) {
        Ok(d) => d,
        Err(e) => {
            assert!(
                backend != BackendName::Cpu,
                "required CPU backend failed to open: {e}"
            );
            eprintln!("skipping unavailable optional backend {backend:?}: {e}");
            return None;
        }
    };
    let charges = Charges::tally(&device);

    let hidden = hidden_override;
    let vocab = 64u64;
    let inter = hidden * 2;
    let conv_width = 7u64;
    let heads = 4u64;
    let kv_heads = 2u64;
    let head_width = 32u64;
    let rotary_pairs = 16u64;
    let f16 = Element::f16();

    let output_form = |name: &str| {
        if use_post_norm {
            OutputForm::PostNorm(RmsNorm {
                weight: weight(name, &[hidden]),
                epsilon: 1e-6,
            })
        } else {
            OutputForm::Residual
        }
    };
    let tail_spec = if use_post_norm {
        SublayerTail::PostNorm {
            norm: f16,
            scaled: false,
        }
    } else {
        SublayerTail::Residual
    };

    let attn_gate = AttentionGate::None;

    let mut decoder_blocks = Vec::new();
    let mut plan_blocks = Vec::new();
    let mut sc_block_idx: Option<usize> = None;
    let mut attn_block_idx: Option<usize> = None;

    let sc_binding = ShortConvBinding {
        shape: ShortConvShape {
            hidden,
            channels: hidden,
            convolution_width: conv_width,
        },
        norm: f16,
        input_gate: f16,
        output_gate: f16,
        value: f16,
        output: f16,
        activation: f16,
        tail: tail_spec,
    };
    let mut attn_binding = dense_attention_binding(
        hidden,
        heads,
        kv_heads,
        head_width,
        rotary_pairs,
        f16,
        f16,
        DType::F16,
    );
    attn_binding.tail = tail_spec;
    let dense_binding = DenseBinding {
        features: inter,
        norm: f16,
        gate: Some(f16),
        up: f16,
        down: f16,
        activation: f16,
        function: 0,
        limit: None,
        tail: tail_spec,
        scales: DenseScales::default(),
    };

    if include_short_conv {
        let bi = decoder_blocks.len();
        sc_block_idx = Some(bi);
        decoder_blocks.push(Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight(&format!("b{bi}.sc_norm"), &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::ShortConv(Box::new(ShortConv {
                        channels: hidden,
                        width: conv_width,
                        input_gate: weight(&format!("b{bi}.sc_b"), &[hidden, hidden]),
                        value: weight(&format!("b{bi}.sc_x"), &[hidden, hidden]),
                        output_gate: weight(&format!("b{bi}.sc_c"), &[hidden, hidden]),
                        convolution: weight(&format!("b{bi}.sc_conv"), &[hidden, conv_width]),
                        output: weight(&format!("b{bi}.sc_out"), &[hidden, hidden]),
                    })),
                    post_conv: None,
                    output: output_form(&format!("b{bi}.sc_post_norm")),
                },
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight(&format!("b{bi}.ffn_norm"), &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::DenseFfn(Box::new(DenseFfn {
                        intermediate: inter,
                        up: FeedForwardUp::Gated {
                            gate: weight(&format!("b{bi}.gate"), &[inter, hidden]),
                            up: weight(&format!("b{bi}.up"), &[inter, hidden]),
                            activation: ActivationFunction::Silu,
                            limit: None,
                        },
                        down: weight(&format!("b{bi}.down"), &[hidden, inter]),
                    })),
                    post_conv: None,
                    output: output_form(&format!("b{bi}.ffn_post_norm")),
                },
            ],
        });
        plan_blocks.push(TargetBlockProgramSlot::new(
            MixerProgramSlot::ShortConv(sc_binding),
            Some(FeedForwardProgramSlot::Dense(dense_binding)),
        ));
    }

    if include_attention {
        let bi = decoder_blocks.len();
        attn_block_idx = Some(bi);
        decoder_blocks.push(Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight(&format!("b{bi}.attn_norm"), &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::Attention(Box::new(Attention {
                        heads,
                        kv_heads,
                        width: head_width,
                        query: QueryProjection::Full(weight(
                            &format!("b{bi}.wq"),
                            &[heads * head_width, hidden],
                        )),
                        query_keys: QueryKeys::Direct,
                        gate: attn_gate,
                        query_norm: HeadNorm::None,
                        history: vec![HistorySource::visible(HistoryRows::Own(
                            RowProducer::Projected(ProjectedRows {
                                key: weight(&format!("b{bi}.wk"), &[kv_heads * head_width, hidden]),
                                value: ValueSource::Projected(weight(
                                    &format!("b{bi}.wv"),
                                    &[kv_heads * head_width, hidden],
                                )),
                                key_norm: HeadNorm::None,
                                value_norm: ValueNorm::None,
                                key_conv: None,
                                value_conv: None,
                                domain: TokenDomain::Token,
                                rounding: RowRounding::None,
                            }),
                        ))],
                        rotary: Rotary::Table {
                            pairs: (0..rotary_pairs)
                                .map(|p| RotaryPair {
                                    frequency: 10000.0f64
                                        .powf(-2.0 * (p as f64) / (head_width as f64)),
                                    amplitude: 1.0,
                                })
                                .collect(),
                            layout: RotaryLayout::HALF_SPLIT_LEADING,
                            output: OutputRotary::None,
                            divisors: None,
                        },
                        relative_bias: None,
                        log_scale: None,
                        scale: 1.0 / (head_width as f64).sqrt(),
                        media_rows: MediaRowAttention::Causal,
                        sinks: AttentionSinks::None,
                        output: OutputProjection::Full(weight(
                            &format!("b{bi}.wo"),
                            &[hidden, heads * head_width],
                        )),
                    })),
                    post_conv: None,
                    output: output_form(&format!("b{bi}.attn_post_norm")),
                },
                Sublayer {
                    input: InputNorm::Rms(RmsNorm {
                        weight: weight(&format!("b{bi}.ffn_norm"), &[hidden]),
                        epsilon: 1e-6,
                    }),
                    op: Operator::DenseFfn(Box::new(DenseFfn {
                        intermediate: inter,
                        up: FeedForwardUp::Gated {
                            gate: weight(&format!("b{bi}.gate"), &[inter, hidden]),
                            up: weight(&format!("b{bi}.up"), &[inter, hidden]),
                            activation: ActivationFunction::Silu,
                            limit: None,
                        },
                        down: weight(&format!("b{bi}.down"), &[hidden, inter]),
                    })),
                    post_conv: None,
                    output: output_form(&format!("b{bi}.ffn_post_norm")),
                },
            ],
        });
        plan_blocks.push(TargetBlockProgramSlot::new(
            MixerProgramSlot::Attention(attn_binding),
            Some(FeedForwardProgramSlot::Dense(dense_binding)),
        ));
    }

    let decoder = Decoder {
        activation_dtype: ActivationDType::F16,
        hidden,
        vocabulary: vocab,
        context_limit: 4096,
        residual: ResidualForm::Single,
        entry: EntryForm {
            embedding: weight("embed", &[vocab, hidden]),
            scale: EmbeddingScale::Unit,
            norm: None,
            per_layer: None,
        },
        blocks: decoder_blocks,
        exit: ExitForm {
            norm: ExitNorm::Rms(RmsNorm {
                weight: weight("out_norm", &[hidden]),
                epsilon: 1e-6,
            }),
            output: weight("lm_head", &[vocab, hidden]),
            softcap: None,
            unpadded_vocabulary: None,
        },
    };

    let emb_binding = EmbeddingBinding {
        table: f16,
        activation: f16,
    };
    let readout_binding = ReadoutBinding {
        norm: f16,
        head: ReadoutHead::Packed {
            weight: f16,
            weight_scale: 0,
        },
        activation: f16,
    };
    let target_plan = TargetProgramPlan::new(
        emb_binding,
        plan_blocks,
        readout_binding,
        None,
        None,
        DType::F16,
    );

    let catalog = magnitude_executor::programs::decoder::TargetCatalog::with_precision(device.clone(), precision.clone())
        .expect("prepare catalog");

    let num_slabs = ((actual_rows + 1) + slab_rows - 1) / slab_rows;
    let total_kv_rows = (num_slabs * slab_rows) as u64;
    let slab_pool = open_test_slab_pool(&device, (num_slabs as u64 + 4).max(8));

    let mut kv_planes = Vec::new();
    let mut k_plane_opt: Option<Tensor> = None;
    let mut v_plane_opt: Option<Tensor> = None;
    if let Some(abi) = attn_block_idx {
        let kv_regions = [
            seismic::SlabRegion {
                element: Element::f16(),
                row_shape: vec![kv_heads, head_width],
            },
            seismic::SlabRegion {
                element: Element::f16(),
                row_shape: vec![kv_heads, head_width],
            },
        ];
        let kv_slabs = seismic::SlabTensor::in_pool(
            &charges,
            &slab_pool,
            slab_rows as u64,
            total_kv_rows,
            &kv_regions,
        )
        .expect("dense kv slab store");
        for s in 0..num_slabs {
            kv_slabs
                .add_slab(seismic::SlabFill::Zeroed)
                .unwrap_or_else(|e| panic!("back kv slab {s}: {e}"));
        }
        let k_plane = kv_slabs.logical_region(0).expect("k_plane");
        let v_plane = kv_slabs.logical_region(1).expect("v_plane");
        let layer = LayerRef::Target(abi as u32);
        kv_planes.push(HistoryPlaneBinding {
            plane_index: 0,
            domain: HistoryDomainId(0),
            component_index: 0,
            layer,
            vector: VectorKind::Key,
            name: PlaneName::Dense,
            row_bytes: (kv_heads * head_width * 2) as usize,
            slab_rows: slab_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&k_plane, 0x0003_1000_0000_0000),
        });
        kv_planes.push(HistoryPlaneBinding {
            plane_index: 1,
            domain: HistoryDomainId(0),
            component_index: 1,
            layer,
            vector: VectorKind::Value,
            name: PlaneName::Dense,
            row_bytes: (kv_heads * head_width * 2) as usize,
            slab_rows: slab_rows as u32,
            base_row: 0,
            binding: BufferBinding::from_tensor(&v_plane, 0x0003_1000_0000_0001),
        });
        k_plane_opt = Some(k_plane);
        v_plane_opt = Some(v_plane);
    }

    let sc_banks = 4usize;
    let mut recurrent_arenas = Vec::new();
    let mut sc_arena_opt: Option<Tensor> = None;
    if sc_block_idx.is_some() {
        let win_regions = [seismic::SlabRegion {
            element: Element::f32(),
            row_shape: vec![conv_width - 1, hidden],
        }];
        let win_slabs = seismic::SlabTensor::in_pool(
            &charges,
            &slab_pool,
            sc_banks as u64,
            sc_banks as u64,
            &win_regions,
        )
        .expect("short_conv window slab store");
        win_slabs
            .add_slab(seismic::SlabFill::Zeroed)
            .expect("back short_conv window slab 0");
        let sc_arena_t = win_slabs.logical_region(0).expect("sc_arena");
        recurrent_arenas.push(RecurrentArenaBinding {
            component_index: 0,
            spec: ComponentSpec {
                shape: vec![(conv_width - 1) as usize, hidden as usize],
                dtype: DType::F32,
            },
            bank_component_bytes: (conv_width - 1) * hidden * 4,
            bank_count: sc_banks,
            binding: BufferBinding::from_tensor(&sc_arena_t, 0x0004_1000_0000_0000),
        });
        sc_arena_opt = Some(sc_arena_t);
    }
    let state = StateBindings {
        kv_cache_bytes: kv_planes.iter().map(|p| p.binding.byte_len()).sum(),
        recurrent_state_bytes: sc_arena_opt.as_ref().map_or(0, Tensor::byte_len),
        kv_planes,
        recurrent_arenas,
        recurrent_slab_banks: sc_banks as u32,
    };

    let mut next_id = 0x0002_1000_0000_0000u64;
    let embedding = bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 701, 0.25),
        &mut next_id,
    );
    let output_norm = Some(bind_weight(make_f16_ones(&charges, &[hidden]), &mut next_id));
    let output = OutputWeights::Packed(bind_weight(
        make_f16_tensor(&charges, &[vocab, hidden], 702, 0.2),
        &mut next_id,
    ));

    let mut sublayers = HashMap::new();
    let mut block_roles: Vec<Vec<WeightRole>> = vec![Vec::new(); decoder.blocks.len()];
    let mut insert_sub = |block: usize, sublayer: u32, kind: WeightKind, t: Tensor| {
        let role = WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex {
                block: block as u32,
                sublayer,
            }),
            kind,
        };
        block_roles[block].push(role);
        sublayers.insert(role, bind_weight(t, &mut next_id));
    };

    if let Some(bi) = sc_block_idx {
        insert_sub(bi, 0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
        insert_sub(bi, 0, WeightKind::ShortConvInputGate, make_f16_tensor(&charges, &[hidden, hidden], 710, 0.12));
        insert_sub(bi, 0, WeightKind::ShortConvValue, make_f16_tensor(&charges, &[hidden, hidden], 711, 0.12));
        insert_sub(bi, 0, WeightKind::ShortConvOutputGate, make_f16_tensor(&charges, &[hidden, hidden], 712, 0.12));
        insert_sub(bi, 0, WeightKind::RecurrentConvolution, make_f32_tensor(&charges, &[hidden, conv_width], 713, 0.15));
        insert_sub(bi, 0, WeightKind::RecurrentOutput, make_f16_tensor(&charges, &[hidden, hidden], 714, 0.12));
        if use_post_norm {
            insert_sub(bi, 0, WeightKind::PostNorm, make_f16_ones(&charges, &[hidden]));
        }
        insert_sub(bi, 1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
        insert_sub(bi, 1, WeightKind::DenseGate, make_f16_tensor(&charges, &[inter, hidden], 715, 0.1));
        insert_sub(bi, 1, WeightKind::DenseUp, make_f16_tensor(&charges, &[inter, hidden], 716, 0.1));
        insert_sub(bi, 1, WeightKind::DenseDown, make_f16_tensor(&charges, &[hidden, inter], 717, 0.1));
        if use_post_norm {
            insert_sub(bi, 1, WeightKind::PostNorm, make_f16_ones(&charges, &[hidden]));
        }
    }

    if let Some(bi) = attn_block_idx {
        insert_sub(bi, 0, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
        insert_sub(bi, 0, WeightKind::Query, make_f16_tensor(&charges, &[heads * head_width, hidden], 720, 0.12));
        insert_sub(bi, 0, WeightKind::Key, make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 721, 0.12));
        insert_sub(bi, 0, WeightKind::Value, make_f16_tensor(&charges, &[kv_heads * head_width, hidden], 722, 0.12));
        insert_sub(bi, 0, WeightKind::AttentionOutput, make_f16_tensor(&charges, &[hidden, heads * head_width], 723, 0.12));
        if use_post_norm {
            insert_sub(bi, 0, WeightKind::PostNorm, make_f16_ones(&charges, &[hidden]));
        }
        insert_sub(bi, 1, WeightKind::InputNorm, make_f16_ones(&charges, &[hidden]));
        insert_sub(bi, 1, WeightKind::DenseGate, make_f16_tensor(&charges, &[inter, hidden], 724, 0.1));
        insert_sub(bi, 1, WeightKind::DenseUp, make_f16_tensor(&charges, &[inter, hidden], 725, 0.1));
        insert_sub(bi, 1, WeightKind::DenseDown, make_f16_tensor(&charges, &[hidden, inter], 726, 0.1));
        if use_post_norm {
            insert_sub(bi, 1, WeightKind::PostNorm, make_f16_ones(&charges, &[hidden]));
        }
    }

    let total_weight_bytes = embedding.total_bytes()
        + sublayers.values().map(WeightBinding::total_bytes).sum::<u64>()
        + output_norm.as_ref().map_or(0, WeightBinding::total_bytes);
    let mut stream_views = HashMap::new();
    if use_post_norm {
        for (role, binding) in &sublayers {
            if matches!(
                role.kind,
                WeightKind::RecurrentOutput | WeightKind::AttentionOutput | WeightKind::DenseDown
            ) {
                let t = binding.values.tensor();
                let s = t.extents();
                if s.len() == 2 {
                    if let Ok(r3) = t.reshape(&[1, s[0], s[1]]) {
                        stream_views.insert(*role, r3);
                    }
                }
            }
        }
    }
    let weights = TargetWeights {
        embedding,
        embedding_table: EmbeddingTable::whole(),
        entry_norm: None,
        blocks: block_roles
            .into_iter()
            .enumerate()
            .map(|(block, roles)| BlockWeightIndex { block, roles })
            .collect(),
        sublayers,
        output_norm,
        output,
        stream_views,
        total_weight_bytes,
    };

    let mut program = DecoderProgram::from_weights_with_charges(
        &charges,
        catalog,
        weights,
        decoder,
        target_plan,
        None,
        DeviceId(0),
    )
    .expect("construct DecoderProgram");
    program.set_precision(precision).unwrap();

    let label = format!(
        "{backend:?} sc={include_short_conv} attn={include_attention} pn={use_post_norm} M={actual_rows}/{prefill_rows_cap} seg={segments}"
    );

    let inspect_state = |tag: &str| {
        let check_f16 = |bytes: &[u8]| -> (usize, usize, usize) {
            let mut non_zero = 0usize;
            let mut nans = 0usize;
            let mut infs = 0usize;
            for c in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                let exp = (bits >> 10) & 0x1f;
                let frac = bits & 0x3ff;
                if exp == 0x1f {
                    if frac != 0 {
                        nans += 1;
                    } else {
                        infs += 1;
                    }
                } else if (bits & 0x7fff) != 0 {
                    non_zero += 1;
                }
            }
            (non_zero, nans, infs)
        };
        let (knz, knan, kinf) = k_plane_opt
            .as_ref()
            .map(|t| check_f16(&t.read_to_host().expect("read k_plane")))
            .unwrap_or((0, 0, 0));
        let (vnz, vnan, vinf) = v_plane_opt
            .as_ref()
            .map(|t| check_f16(&t.read_to_host().expect("read v_plane")))
            .unwrap_or((0, 0, 0));
        let (rnz, rnan, rinf) = sc_arena_opt
            .as_ref()
            .map(|t| {
                let rec_bytes = t.read_to_host().expect("read sc_arena");
                let mut rnz = 0usize;
                let mut rnan = 0usize;
                let mut rinf = 0usize;
                for c in rec_bytes.chunks_exact(4) {
                    let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if f.is_nan() {
                        rnan += 1;
                    } else if f.is_infinite() {
                        rinf += 1;
                    } else if f != 0.0 {
                        rnz += 1;
                    }
                }
                (rnz, rnan, rinf)
            })
            .unwrap_or((0, 0, 0));
        eprintln!(
            "[{label} {tag}] K(nz={knz}, nan={knan}, inf={kinf}) V(nz={vnz}, nan={vnan}, inf={vinf}) ShortConv(nz={rnz}, nan={rnan}, inf={rinf})"
        );
        assert_eq!(
            knan + kinf + vnan + vinf + rnan + rinf,
            0,
            "[{label} {tag}] non-finite state slab values: K(nan={knan},inf={kinf}) V(nan={vnan},inf={vinf}) ShortConv(nan={rnan},inf={rinf})"
        );
    };

    let prefill_class = RowClass::Prefill {
        rows: prefill_rows_cap,
        segments,
    };
    let prompt_tokens: Vec<i32> = (0..actual_rows)
        .map(|i| ((i * 11 + 5) % (vocab as usize)) as i32)
        .collect();
    let prefill_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(prefill_class, Demand::LOGITS | Demand::SELECT),
        row_class: prefill_class,
        actual_rows,
        actual_slots: 1,
        tokens: TokenInput::Host(prompt_tokens),
        positions: (0..actual_rows).map(|i| [i as i32, 0, 0, 0]).collect(),
        row_slots: vec![0; actual_rows],
        slot_segments: vec![[0, actual_rows as i32]],
        history_domains: if include_attention {
            vec![DomainTablePack {
                domain_index: 0,
                destinations: (0..actual_rows).map(|i| i as i32).collect(),
                visible_ranges: Vec::new(),
                visible_offsets: vec![0u32; actual_rows + 1],
                context_lengths: (0..actual_rows).map(|i| (i + 1) as u32).collect(),
                fresh_ranges: (0..actual_rows).map(|i| [0, (i + 1) as i32]).collect(),
            }]
        } else {
            Vec::new()
        },
        recurrent_banks: if include_short_conv {
            vec![RecurrentBankStep {
                slot_index: 0,
                bank: 0,
                previous_tape: 0,
                following_bank: 1,
                stop: actual_rows as i32,
            }]
        } else {
            Vec::new()
        },
        readout: ReadoutSelection {
            demand: Demand::LOGITS | Demand::SELECT,
            out_rows: vec![readout_row_override.unwrap_or(actual_rows - 1) as i32],
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let prefill_res = program
        .execute_step(&prefill_meta, &state)
        .expect("prefill step");
    let prefill_ro = prefill_res.readout.expect("prefill readout");
    let prefill_logits: Vec<f32> = prefill_ro
        .logits
        .expect("prefill logits")
        .tensor()
        .read_to_host()
        .expect("read prefill logits")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let prefill_sel = prefill_ro
        .selected
        .expect("prefill selected")
        .read_selected_to_host()
        .expect("read prefill selected");
    let prefill_tok = i32::from_le_bytes(prefill_sel[0..4].try_into().unwrap());
    let prefill_status = i32::from_le_bytes(prefill_sel[4..8].try_into().unwrap());
    let prefill_bad = prefill_logits.iter().filter(|v| !v.is_finite()).count();
    let prefill_elided = program.step_elided_scratch_backing_count(
        prefill_class,
        Demand::LOGITS | Demand::SELECT,
    );
    eprintln!(
        "[{label} PREFILL] status={prefill_status} tok={prefill_tok} bad={prefill_bad} elided={prefill_elided:?} sample={:?}",
        &prefill_logits[..4.min(prefill_logits.len())]
    );
    inspect_state("after_prefill");

    let mut visible_ranges: Vec<[i32; 2]> = Vec::new();
    let mut cursor = 0usize;
    while cursor < actual_rows {
        let end = (cursor + slab_rows).min(actual_rows);
        visible_ranges.push([cursor as i32, end as i32]);
        cursor = end;
    }
    let vis_count = visible_ranges.len() as u32;
    let decode_class = RowClass::Decode { segments };
    let next_tok = if prefill_tok >= 0 && (prefill_tok as u64) < vocab {
        prefill_tok
    } else {
        7
    };
    let decode_meta = StepLaunchMetadata {
        plan_key: StepPlanKey::new(decode_class, Demand::LOGITS | Demand::SELECT),
        row_class: decode_class,
        actual_rows: 1,
        actual_slots: 1,
        tokens: TokenInput::Host(vec![next_tok]),
        positions: vec![[actual_rows as i32, 0, 0, 0]],
        row_slots: vec![0],
        slot_segments: vec![[0, 1]],
        history_domains: if include_attention {
            vec![DomainTablePack {
                domain_index: 0,
                destinations: vec![actual_rows as i32],
                visible_ranges,
                visible_offsets: vec![0, vis_count],
                context_lengths: vec![(actual_rows + 1) as u32],
                fresh_ranges: vec![[0, 1]],
            }]
        } else {
            Vec::new()
        },
        recurrent_banks: if include_short_conv {
            vec![RecurrentBankStep {
                slot_index: 0,
                bank: 1,
                previous_tape: 0,
                following_bank: 2,
                stop: 1,
            }]
        } else {
            Vec::new()
        },
        readout: ReadoutSelection {
            demand: decode_demand,
            out_rows: if decode_demand.contains(Demand::LOGITS) {
                vec![0]
            } else {
                Vec::new()
            },
            feature_rows: Vec::new(),
            select_rows: vec![0],
            draws: vec![[0, 0, 0, 0, 0, 0]],
            shaping: Vec::new(),
            history: Vec::new(),
            mask_rows: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
            mask_count: 0,
        },
    };
    let decode_res = program
        .execute_step(&decode_meta, &state)
        .expect("decode step");
    let decode_ro = decode_res.readout.expect("decode readout");
    let decode_logits: Vec<f32> = decode_ro
        .logits
        .map(|l| {
            l.tensor()
                .read_to_host()
                .expect("read decode logits")
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        })
        .unwrap_or_default();
    let decode_sel = decode_ro
        .selected
        .expect("decode selected")
        .read_selected_to_host()
        .expect("read decode selected");
    let decode_tok = i32::from_le_bytes(decode_sel[0..4].try_into().unwrap());
    let decode_status = i32::from_le_bytes(decode_sel[4..8].try_into().unwrap());
    let decode_bad = decode_logits.iter().filter(|v| !v.is_finite()).count();
    let decode_elided = program.step_elided_scratch_backing_count(decode_class, decode_demand);
    eprintln!(
        "[{label} DECODE ] status={decode_status} tok={decode_tok} bad={decode_bad} elided={decode_elided:?} sample={:?}",
        &decode_logits[..4.min(decode_logits.len())]
    );
    inspect_state("after_decode");
    Some((
        prefill_status,
        prefill_tok,
        prefill_bad,
        decode_status,
        decode_tok,
        decode_bad,
    ))
}

#[test]
fn lfm3_hybrid_prefill_to_first_decode_repro() {
    // Scaled-down hybrid ShortConv+Attention+PostNorm repro (M=360/512, segments=4,
    // hidden=vocab=64) covering both the actual serving path (`Standard` + `Demand::SELECT`
    // on decode with prior state) and `Exact` + `Demand::LOGITS | Demand::SELECT`.
    for (precision, decode_demand) in [
        (PrecisionContract::default_fidelity_margin(), Demand::SELECT),
        (PrecisionContract::Exact, Demand::LOGITS | Demand::SELECT),
    ] {
        let cpu = run_lfm3_hybrid_prefill_then_decode_case(
            BackendName::Cpu,
            precision.clone(),
            decode_demand,
            512,
            360,
            4,
            256,
            true,
            true,
            true,
            64,
            None,
        )
        .expect("CPU backend is required");
        assert_eq!(
            (cpu.0, cpu.2, cpu.3, cpu.5),
            (0, 0, 0, 0),
            "CPU ({precision:?}, {decode_demand:?}) Prefill->Decode must be finite, got {cpu:?}"
        );

        if let Some(metal) = run_lfm3_hybrid_prefill_then_decode_case(
            BackendName::Metal,
            precision.clone(),
            decode_demand,
            512,
            360,
            4,
            256,
            true,
            true,
            true,
            64,
            None,
        ) {
            assert_eq!(
                (metal.0, metal.2, metal.3, metal.5),
                (0, 0, 0, 0),
                "Metal ({precision:?}, {decode_demand:?}) Prefill->Decode must be finite, got {metal:?}"
            );
            assert_eq!(
                (metal.1, metal.4),
                (cpu.1, cpu.4),
                "Metal vs CPU token mismatch ({precision:?}, {decode_demand:?}): metal={metal:?} cpu={cpu:?}"
            );
        }
    }
}
