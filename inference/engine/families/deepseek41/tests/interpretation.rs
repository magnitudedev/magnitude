//! Slice A (layer 0 of DeepSeek V4.1 Flash with its embedding and head, the
//! converter's `--part text --layers 0`) and slice B (`--layers 0,1`, layer
//! 1 an Engram layer) interpreted from their real headers
//! (`engine/fixtures/assessment/headers`), each bound form checked against
//! the header's own metadata and tensor directory.

use magnitude_artifacts::{
    gguf::{self, Array, Directory, Elements, Scalar, Value},
    ArtifactIdentity, PackageIdentity,
};
use magnitude_family_common::Metadata;
use magnitude_family_contracts::{
    Attention, BlockElement, BlockRounding, BlockScale, ExitNorm, ExitSite, ExpertSelection, FeedForwardUp, GluLimit, HeadNorm,
    HistoryReads, HistoryRows, HistorySource, HyperConnectionMixing, HyperConnectionWeights,
    InputNorm, ProjectedRows, RowProducer, RowRounding, TokenDomain,
    ImportTransform, ModelDefinition, ModelFamily, NGramGate, NGramHash, NGramInput, NGramMedia,
    Operator, OutputForm, RowRange, ScaleCodes, ScaledActivations, OutputProjection, OutputRotary,
    QueryProjection, ResidualForm, Rotary, RouteNormalization, RoutedFfn, ScoreFunction,
    SharedExpertGate, ValueNorm, ValueSource,
};
use magnitude_family_deepseek41::{rotary, DeepSeek41Family, FAMILY_ID, ROTARY_LAYOUT};
use std::io::Read;

const SLICE_A: &[u8] =
    include_bytes!("../../../fixtures/assessment/headers/DeepSeek-V4.1-Flash-1017-slice-A.gguf.gz");
const SLICE_B: &[u8] =
    include_bytes!("../../../fixtures/assessment/headers/DeepSeek-V4.1-Flash-1017-slice-B.gguf.gz");

fn slice() -> Directory {
    header(SLICE_A)
}

/// A gzipped header fixture's directory.
fn header(compressed: &[u8]) -> Directory {
    let mut header = Vec::new();
    flate2::read::GzDecoder::new(compressed)
        .read_to_end(&mut header)
        .unwrap();
    gguf::read_header(header).unwrap()
}

fn identity() -> PackageIdentity {
    PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: None,
    }
}

fn inspect(
    directory: &Directory,
) -> Result<ModelDefinition, magnitude_family_contracts::FamilyError> {
    DeepSeek41Family.inspect(directory, None, identity())
}

/// `deepseek41.<key>`, as the header states it.
fn value<'a>(directory: &'a Directory, key: &str) -> &'a Value {
    directory
        .value(&format!("{FAMILY_ID}.{key}"))
        .unwrap_or_else(|| panic!("the slice states {key}"))
}

fn integer(directory: &Directory, key: &str) -> u64 {
    value(directory, key).unsigned().unwrap()
}

fn number(directory: &Directory, key: &str) -> f64 {
    match value(directory, key) {
        Value::Scalar(Scalar::Float(value)) => *value,
        other => panic!("{key} is {other:?}"),
    }
}

fn numbers(directory: &Directory, key: &str) -> Vec<f64> {
    match value(directory, key) {
        Value::Array(array) => match array.elements() {
            Ok(Elements::Float(values)) => values.clone(),
            other => panic!("{key} holds {other:?}"),
        },
        other => panic!("{key} is {other:?}"),
    }
}

/// The stored shape (outermost first) of `name`.
fn shape(directory: &Directory, name: &str) -> Vec<u64> {
    directory.tensor(name).unwrap().shape.clone()
}

#[test]
fn slice_a_binds_every_layer_zero_form_from_its_header() {
    let directory = slice();
    let definition = inspect(&directory).unwrap();
    assert_eq!(definition.deferred_forms(), []);
    let decoder = &definition.decoder;
    let (hidden, heads, width) = (
        integer(&directory, "embedding_length"),
        integer(&directory, "attention.head_count"),
        integer(&directory, "attention.key_length"),
    );
    let epsilon = number(&directory, "attention.layer_norm_rms_epsilon");
    let streams = integer(&directory, "hyper_connection.count");
    assert_eq!(decoder.hidden, hidden);
    assert_eq!(
        decoder.vocabulary,
        shape(&directory, "token_embd.weight")[0]
    );
    assert_eq!(decoder.context_limit, integer(&directory, "context_length"));
    assert_eq!(
        decoder.residual,
        ResidualForm::HyperConnections(magnitude_family_contracts::HyperConnections {
            streams,
            mixing: HyperConnectionMixing::Sinkhorn {
                iterations: integer(&directory, "hyper_connection.sinkhorn_iterations"),
                epsilon: number(&directory, "hyper_connection.epsilon"),
                norm_epsilon: epsilon,
                input: magnitude_family_contracts::SinkhornInput::PreviousSite,
            },
        })
    );
    assert_eq!(
        decoder.blocks.len() as u64,
        integer(&directory, "block_count")
    );
    let ExitNorm::HyperConnectionHead(exit) = &decoder.exit.norm else {
        panic!("the exit collapses the streams");
    };
    assert_eq!(exit.site, ExitSite::PreviousSite);
    assert_eq!(
        exit.norm.as_ref().unwrap().weight.name,
        "output_norm.weight"
    );
    assert_eq!(decoder.exit.output.name, "output.weight");

    let [attention, feed_forward] = &decoder.blocks[0].sublayers[..] else {
        panic!("a block is attention then its feed-forward");
    };
    for (sublayer, site, norm) in [
        (attention, "blk.0.hc_attn", "blk.0.attn_norm.weight"),
        (feed_forward, "blk.0.hc_ffn", "blk.0.ffn_norm.weight"),
    ] {
        let InputNorm::HyperConnectionMix(input) = &sublayer.input else {
            panic!("{site} mixes the streams");
        };
        let HyperConnectionWeights::Sinkhorn(weights) = &input.site else {
            panic!("{site} is a Sinkhorn site");
        };
        let mixes = (2 + streams) * streams;
        assert_eq!(weights.function.shape, [mixes, streams * hidden]);
        assert_eq!(
            weights.function.shape,
            shape(&directory, &format!("{site}_fn.weight"))
        );
        assert_eq!(weights.base.shape, [mixes]);
        assert_eq!(weights.scale.shape, [3]);
        let input_norm = input.norm.as_ref().unwrap();
        assert_eq!(
            (input_norm.weight.name.as_str(), input_norm.epsilon),
            (norm, epsilon)
        );
        assert_eq!(sublayer.output, OutputForm::Scatter);
    }

    let Operator::Attention(attention) = &attention.op else {
        panic!("the mixer is attention");
    };
    check_attention(&directory, attention, heads, width, epsilon);
    let Operator::RoutedFfn(routed) = &feed_forward.op else {
        panic!("the feed-forward is routed");
    };
    check_routed(&directory, routed, hidden);
}

fn check_attention(
    directory: &Directory,
    attention: &Attention,
    heads: u64,
    width: u64,
    epsilon: f64,
) {
    let rank = integer(directory, "attention.q_lora_rank");
    let (groups, output_rank) = (
        integer(directory, "attention.output_group_count"),
        integer(directory, "attention.output_lora_rank"),
    );
    assert_eq!(
        (attention.heads, attention.kv_heads, attention.width),
        (heads, 1, width)
    );
    let QueryProjection::LowRank { down, norm, up } = &attention.query else {
        panic!("the query is low-rank");
    };
    assert_eq!(down.shape[0], rank);
    assert_eq!(
        (norm.weight.shape.as_slice(), norm.epsilon),
        (&[rank][..], epsilon)
    );
    assert_eq!(up.shape, [heads * width, rank]);
    // The FP8 projections bind with their grids.
    assert!(!up.transforms.is_empty(), "{up:?}");
    assert_eq!(attention.query_norm, HeadNorm::None);
    let [HistorySource {
        rows:
            HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                key,
                value,
                key_conv: None,
                value_conv: None,
                key_norm,
                value_norm,
                domain,
                rounding,
            })),
        reads: HistoryReads::Visible,
    }] = &attention.history[..]
    else {
        panic!("layer 0 owns its history");
    };
    // The window's rows: E4M3 per 32 values under a UE8M0 scale.
    assert_eq!(
        *rounding,
        RowRounding::Block(BlockRounding {
            element: BlockElement::E4M3,
            block: 32,
            scale: BlockScale::Ue8m0,
            amax_floor: 1e-4,
        })
    );
    assert_eq!(key.shape, shape(directory, "blk.0.attn_kv.weight"));
    assert_eq!(*value, ValueSource::StoredKey);
    let HeadNorm::Rms(key_norm) = key_norm else {
        panic!("the key is normalized");
    };
    assert_eq!(key_norm.weight.name, "blk.0.attn_kv_a_norm.weight");
    assert_eq!(*value_norm, ValueNorm::None);
    assert_eq!(
        *domain,
        TokenDomain::Window {
            tokens: integer(directory, "attention.sliding_window")
        }
    );
    let Rotary::Table {
        pairs,
        layout,
        divisors,
        output,
    } = &attention.rotary
    else {
        panic!("a rotary table");
    };
    let rotated = integer(directory, "rope.dimension_count");
    let base = number(directory, "rope.freq_base");
    assert_eq!(
        (*layout, divisors, *output),
        (ROTARY_LAYOUT, &None, OutputRotary::Inverse)
    );
    assert_eq!(pairs.len() as u64, rotated / 2);
    for (pair, rotation) in pairs.iter().enumerate() {
        assert_eq!(
            rotation.frequency,
            base.powf(-2.0 * pair as f64 / rotated as f64)
        );
        assert_eq!(rotation.amplitude, 1.0);
    }
    assert_eq!(attention.scale, (width as f64).powf(-0.5));
    assert!(matches!(
        &attention.sinks,
        magnitude_family_contracts::AttentionSinks::Static(sinks) if sinks.shape == [heads]
    ));
    let OutputProjection::GroupedLowRank {
        groups: g,
        rank: r,
        a,
        b,
    } = &attention.output
    else {
        panic!("the output is grouped low-rank");
    };
    assert_eq!((*g, *r), (groups, output_rank));
    assert_eq!(a.shape, [groups * output_rank, heads * width / groups]);
    assert_eq!(a.shape, shape(directory, "blk.0.attn_output_a.weight"));
    assert_eq!(b.shape, shape(directory, "blk.0.attn_output_b.weight"));
}

fn check_routed(directory: &Directory, routed: &RoutedFfn, hidden: u64) {
    let (experts, selected, intermediate) = (
        integer(directory, "expert_count"),
        integer(directory, "expert_used_count"),
        integer(directory, "expert_feed_forward_length"),
    );
    assert_eq!(
        (routed.experts, routed.selected, routed.intermediate),
        (experts, selected, intermediate)
    );
    let router = &routed.router;
    assert_eq!(router.weight.shape, [experts, hidden]);
    assert_eq!(router.score, ScoreFunction::SqrtSoftplus);
    let ExpertSelection::TopK { bias: Some(bias), .. } = &router.selection else {
        panic!("selection ranks on a bias");
    };
    assert_eq!(bias.name, "blk.0.exp_probs_b.bias");
    assert_eq!(
        router.media_bias.as_ref().unwrap().name,
        "blk.0.exp_probs_b_vl.bias"
    );
    assert_eq!(
        router.normalization,
        RouteNormalization::SumPlusEpsilon(1e-20)
    );
    assert_eq!(router.scale, number(directory, "expert_weights_scale"));
    let limit = |key| GluLimit::new(numbers(directory, key)[0]).unwrap();
    let FeedForwardUp::Gated {
        limit: routed_limit,
        gate,
        ..
    } = &routed.expert_up
    else {
        panic!("the experts are gated");
    };
    assert_eq!(*routed_limit, Some(limit("swiglu_clamp_exp")));
    assert_eq!(gate.shape, [experts, intermediate, hidden]);
    assert_eq!(routed.expert_down.shape, [experts, hidden, intermediate]);
    let shared = routed.shared.as_ref().unwrap();
    assert_eq!(
        shared.intermediate,
        intermediate * integer(directory, "expert_shared_count")
    );
    assert_eq!(shared.up.limit(), Some(limit("swiglu_clamp_shexp")));
    assert_eq!(shared.gate, SharedExpertGate::None);
}

/// V4.1's compressed layers' rotary (θ `compress_rope_freq_base`, YaRN ×16
/// over 65536) is YaRN at unit amplitude: its frequencies are YaRN's
/// interpolated inverse frequencies, computed in F32 at the slice's
/// constants, and its amplitude is 1 (no mscale).
#[test]
fn the_compressed_layers_rotary_is_yarn_at_unit_amplitude() {
    const INVERSE_FREQUENCIES: [f32; 32] = [
        1.000000000e+00,
        6.876560450e-01,
        4.728707969e-01,
        3.251724541e-01,
        2.236067951e-01,
        1.537645608e-01,
        1.057371199e-01,
        7.271077484e-02,
        5.000000075e-02,
        3.438280150e-02,
        2.364354022e-02,
        1.625862345e-02,
        1.118034031e-02,
        7.688228041e-03,
        5.286856554e-03,
        3.635538509e-03,
        2.265624935e-03,
        1.396801323e-03,
        8.496897062e-04,
        5.080819828e-04,
        2.969777852e-04,
        1.681799768e-04,
        9.086784121e-05,
        4.544423064e-05,
        1.953125320e-05,
        5.372312444e-06,
        3.694303359e-06,
        2.540409696e-06,
        1.746928206e-06,
        1.201285613e-06,
        8.260713003e-07,
        5.680529398e-07,
    ];
    let directory = slice();
    let m = Metadata::new(&directory, FAMILY_ID);
    let Rotary::Table {
        pairs,
        layout,
        output,
        ..
    } = rotary(&m, 2, 512).unwrap()
    else {
        panic!("a rotary table");
    };
    assert_eq!((layout, output), (ROTARY_LAYOUT, OutputRotary::Inverse));
    assert_eq!(pairs.len(), INVERSE_FREQUENCIES.len());
    for (pair, (rotation, expected)) in pairs.iter().zip(INVERSE_FREQUENCIES).enumerate() {
        // The expected values are computed in F32: within two of its units
        // in the last place.
        let ours = rotation.frequency as f32;
        assert!(
            (ours.to_bits() as i64 - expected.to_bits() as i64).abs() <= 2,
            "pair {pair}: {ours:e} against the expected {expected:e}"
        );
        assert_eq!(rotation.amplitude, 1.0, "pair {pair}");
    }
}

/// The published model (the catalog's target, every shard) binds its
/// layers from 20 by their header's source lists: 20 pools at ratio 1
/// (Identity) and produces the candidate pool, 21 reuses its picks, 24
/// indexes its rows and keys (Reindex) restricted to its pool, and 25 reads
/// 20's rows through 24's picks.
#[test]
fn the_full_model_binds_its_reindex_layers_and_candidate_pool() {
    use magnitude_family_contracts::{Candidates, IndexerKeys, Pool, Selection, SublayerIndex};
    let directory = magnitude_family_common::headers::target("deepseek-v4.1-flash:gguf:mxfp4");
    let definition = inspect(&directory).unwrap();
    let layer = |block: u32| SublayerIndex { block, sublayer: 0 };
    let second = |block: u32| match &definition.decoder.blocks[block as usize].sublayers[0].op {
        Operator::Attention(attention) => attention.history[1].clone(),
        _ => panic!("layer {block}'s first sublayer attends"),
    };
    let own = |source: &HistorySource| match &source.reads {
        HistoryReads::Selected(Selection::Own(indexer)) => indexer.as_ref().clone(),
        reads => panic!("an own indexer, not {reads:?}"),
    };
    let producer = second(20);
    let HistoryRows::Own(RowProducer::Pooled(rows)) = &producer.rows else {
        panic!("layer 20 pools its own rows");
    };
    assert_eq!((rows.rate, &rows.pool), (1, &Pool::Identity));
    let produced = own(&producer);
    assert!(matches!(produced.keys, IndexerKeys::Latent { .. }));
    assert_eq!(
        produced.candidates,
        Candidates::Produce {
            blocks: integer(&directory, "attention.indexer.candidate_top_k_blocks"),
            block_units: integer(&directory, "attention.indexer.candidate_block_size"),
        }
    );
    let shared = HistoryRows::Shared { source: layer(20), part: 1 };
    let reuse = |picks: u32| HistorySource {
        rows: shared.clone(),
        reads: HistoryReads::Selected(Selection::Reuse { source: layer(picks), part: 1 }),
    };
    assert_eq!(second(21), reuse(20));
    let reindex = second(24);
    assert_eq!(reindex.rows, shared);
    let restricted = own(&reindex);
    assert_eq!(restricted.keys, IndexerKeys::Shared { source: layer(20), part: 1 });
    assert_eq!(restricted.candidates, Candidates::Restrict { source: layer(20), part: 1 });
    assert_eq!(second(25), reuse(24));
}

/// A compressed layer reads the latest kv and index source at or before
/// it: one with none is invalid.
#[test]
fn a_compressed_layer_without_a_source_is_invalid() {
    let mut directory = slice();
    let ratios = format!("{FAMILY_ID}.attention.compress_ratios");
    set(
        &mut directory,
        &ratios,
        Value::Array(Array::from(vec![2_u64, 0, 0, 0])),
    );
    let error = inspect(&directory).unwrap_err();
    assert!(
        error.to_string().contains("compressed layer 0 follows no kv and index source"),
        "{error}"
    );
}

/// `deepseek41.<key>`'s nonnegative integers, of whichever integer type the
/// header stores them in.
fn counts(directory: &Directory, key: &str) -> Vec<u64> {
    let Value::Array(array) = value(directory, key) else {
        panic!("{key} is no integer array");
    };
    match array.elements() {
        Ok(Elements::Unsigned(values)) => values.clone(),
        Ok(Elements::Signed(values)) => values
            .iter()
            .map(|value| u64::try_from(*value).unwrap_or_else(|_| panic!("{key} holds {value}")))
            .collect(),
        _ => panic!("{key} is no integer array"),
    }
}

/// Slice B's Engram layer 1 is the trailing n-gram input of block 0, every
/// constant its header's: the compressed token map and pad, layer 1's
/// multipliers, sizes and offsets,
/// the gridded table, the fused projection's two row ranges and the
/// product gate.
#[test]
fn slice_b_binds_its_engram_layer_from_its_header() {
    let directory = header(SLICE_B);
    let definition = inspect(&directory).unwrap();
    assert_eq!(definition.deferred_forms(), []);
    let decoder = &definition.decoder;
    let (streams, hidden) = (integer(&directory, "hyper_connection.count"), decoder.hidden);
    assert_eq!(decoder.blocks.len(), 2);
    assert_eq!(decoder.blocks[1].sublayers.len(), 2);
    let [_, _, sublayer] = &decoder.blocks[0].sublayers[..] else {
        panic!("block 0 ends with the n-gram input");
    };
    assert_eq!(
        (&sublayer.input, &sublayer.output),
        (&InputNorm::None, &OutputForm::Residual)
    );
    let Operator::NGramInput(input) = &sublayer.op else {
        panic!("an n-gram input");
    };
    let NGramInput {
        hash,
        width,
        table,
        key,
        value: projected,
        gate,
        epsilon,
        mixing,
    } = &**input;
    assert_eq!(counts(&directory, "ple.layers"), [1]);
    let map = counts(&directory, "engram.token_map");
    assert_eq!(map.len(), 129_280);
    assert_eq!(map.len() as u64, decoder.vocabulary);
    let distinct = map.iter().collect::<std::collections::HashSet<_>>().len();
    assert_eq!(distinct, 99_092);
    let pad = integer(&directory, "engram.pad_token_id");
    let ngram = integer(&directory, "ple.ngram_size");
    let NGramHash {
        context,
        heads_per_order,
        multipliers,
        sizes,
        offsets,
        token_map,
        fill,
        boundary,
        media,
    } = hash;
    assert_eq!(*context, ngram - 1);
    assert_eq!(*heads_per_order, integer(&directory, "ple.heads_per_ngram"));
    assert_eq!(*multipliers, counts(&directory, "ple.layer_multipliers"));
    assert_eq!(multipliers.len(), 4);
    assert_eq!(*sizes, counts(&directory, "ple.head_vocab_sizes"));
    assert_eq!(*offsets, counts(&directory, "ple.head_offsets"));
    assert_eq!((sizes.len(), offsets[0]), (24, 0));
    assert_eq!(
        token_map.as_ref().unwrap().iter().map(|id| u64::from(*id)).collect::<Vec<_>>(),
        map
    );
    assert_eq!(hash.hashed_vocabulary(decoder.vocabulary), distinct as u64);
    assert_eq!((*fill, *boundary, *media), (map[pad as usize], None, NGramMedia::Blocking));
    assert_eq!(*width, integer(&directory, "embedding_length_per_layer_input"));
    let rows = sizes.iter().sum::<u64>();
    assert_eq!(rows, 384_006_168);
    assert_eq!(table.name, "per_layer_token_embd.weight");
    assert_eq!(table.shape, [rows, 256]);
    assert_eq!(shape(&directory, "per_layer_token_embd.scale"), [rows, 8]);
    assert_eq!(
        table.transforms,
        [ImportTransform::ScaleBlocks {
            tensor: "per_layer_token_embd.scale".into(),
            tile: [1, 32],
            codes: ScaleCodes::Ue8m0,
            activations: ScaledActivations::Rounded,
        }]
    );
    let wide = streams * hidden;
    let fused = "blk.1.engram_kv.weight";
    assert_eq!(shape(&directory, fused), [wide + hidden, 24 * 256]);
    assert_eq!(shape(&directory, "blk.1.engram_kv.scale"), [(wide + hidden) / 32, 24 * 256 / 32]);
    for (weight, start, count) in [(key, 0, wide), (projected, wide, hidden)] {
        assert_eq!(weight.name, fused);
        assert_eq!(weight.shape, [count, 24 * 256]);
        assert_eq!(
            weight.transforms,
            [
                ImportTransform::ScaleBlocks {
                    tensor: "blk.1.engram_kv.scale".into(),
                    tile: [32, 32],
                    codes: ScaleCodes::Ue8m0,
                    activations: ScaledActivations::Rounded,
                },
                ImportTransform::Rows(RowRange { start, rows: count }),
            ]
        );
    }
    let NGramGate::Product(gate) = gate else {
        panic!("the stored product gate");
    };
    assert_eq!(shape(&directory, "blk.1.engram_gate.weight"), [streams, hidden]);
    assert_eq!(
        (gate.name.as_str(), &gate.shape[..], &gate.transforms[..]),
        ("blk.1.engram_gate.weight", &[wide][..], &[ImportTransform::Flatten][..])
    );
    assert_eq!(*epsilon, number(&directory, "attention.layer_norm_rms_epsilon"));
    assert_eq!(*mixing, None);
}

/// The host row rule over slice B's bound constants equals the reference's
/// `ngram_rows` (`families/deepseek41.py`) on the R1 fixtures' rendered
/// tokens, row for row: the fixture holds the reference's rows' digest.
#[test]
fn slice_b_rows_equal_the_reference_rows_of_the_r1_fixtures() {
    use sha2::{Digest, Sha256};
    let definition = inspect(&header(SLICE_B)).unwrap();
    let Operator::NGramInput(input) = &definition.decoder.blocks[0].sublayers[2].op else {
        panic!("an n-gram input");
    };
    let fixtures: serde_json::Value = serde_json::from_str(include_str!("fixtures/engram_rows.json")).unwrap();
    let fixtures = fixtures["fixtures"].as_array().unwrap();
    assert_eq!(fixtures.len(), 2);
    for fixture in fixtures {
        let tokens = fixture["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|token| token.as_u64().unwrap())
            .collect::<Vec<_>>();
        let rows = input.hash.rows(&[], &tokens);
        assert_eq!(rows.len() as u64, fixture["rows"].as_u64().unwrap());
        let digest = Sha256::digest(rows.iter().flat_map(|row| row.to_le_bytes()).collect::<Vec<_>>());
        let hex = digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        assert_eq!(hex, fixture["sha256"].as_str().unwrap(), "{}", fixture["id"]);
        // A chunk boundary inside the prompt reads the tokens before it.
        let split = tokens.len() / 2;
        let mut chunked = input.hash.rows(&[], &tokens[..split]);
        chunked.extend(input.hash.rows(&tokens[..split], &tokens[split..]));
        assert_eq!(chunked, rows);
    }
}

#[test]
fn admits_output_embedding_width_engram_provenance_and_dspark_sibling_metadata() {
    let baseline = header(SLICE_B);
    let hidden = baseline
        .value(&format!("{FAMILY_ID}.embedding_length"))
        .and_then(Value::unsigned)
        .unwrap();
    let streams = baseline
        .value(&format!("{FAMILY_ID}.hyper_connection.count"))
        .and_then(Value::unsigned)
        .unwrap();
    let mut extended = baseline.clone();
    set(
        &mut extended,
        &format!("{FAMILY_ID}.embedding_length_out"),
        Value::Scalar(Scalar::Unsigned(hidden * streams)),
    );
    set(
        &mut extended,
        &format!("{FAMILY_ID}.engram.vocab_size"),
        Value::Scalar(Scalar::Unsigned(129_280)),
    );
    set(
        &mut extended,
        &format!("{FAMILY_ID}.engram.compressed_vocab_size"),
        Value::Scalar(Scalar::Unsigned(65_536)),
    );
    for (suffix, value) in [
        ("dspark.block_size", Value::Scalar(Scalar::Unsigned(16))),
        ("dspark.noise_token_id", Value::Scalar(Scalar::Unsigned(0))),
        ("dspark.markov_rank", Value::Scalar(Scalar::Unsigned(64))),
        ("dspark.expert_count", Value::Scalar(Scalar::Unsigned(16))),
        ("dspark.expert_used_count", Value::Scalar(Scalar::Unsigned(2))),
    ] {
        set(&mut extended, &format!("{FAMILY_ID}.{suffix}"), value);
    }
    assert_eq!(inspect(&extended).unwrap(), inspect(&baseline).unwrap());

    let mut wrong_out = baseline.clone();
    set(
        &mut wrong_out,
        &format!("{FAMILY_ID}.embedding_length_out"),
        Value::Scalar(Scalar::Unsigned(hidden * streams + 1)),
    );
    let err = inspect(&wrong_out).unwrap_err().to_string();
    assert!(err.contains("deepseek41.embedding_length_out"), "{err}");

    let mut unknown = baseline;
    set(
        &mut unknown,
        &format!("{FAMILY_ID}.unknown_switch"),
        Value::Scalar(Scalar::Bool(true)),
    );
    let err = inspect(&unknown).unwrap_err().to_string();
    assert!(err.contains("deepseek41.unknown_switch"), "{err}");
}

fn set(directory: &mut Directory, name: &str, value: Value) {
    directory.metadata.retain(|entry| entry.name != name);
    directory.metadata.push(gguf::Metadata {
        name: name.into(),
        value,
    });
}

/// Synthetic `deepseek41v` mmproj GGUF directory matching the live
/// `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` metadata and 298-tensor layout.
fn deepseek41v_projector(target_hidden: u64) -> Directory {
    use magnitude_artifacts::gguf::{ByteOrder, Encoding, TensorDescriptor};
    let hidden = 1024u64;
    let intermediate = 2816u64;
    let depth = 32u64;
    let heads = 16u64;
    let patch = 14u64;
    let merge = 3u64;
    let mut tensors = Vec::new();
    let mut push = |name: String, shape: Vec<u64>, encoding: Encoding| {
        tensors.push(TensorDescriptor {
            name,
            shape,
            encoding,
            offset: 0,
            nbytes: 0,
        });
    };
    push("v.patch_embd.weight".into(), vec![hidden, 3, patch, patch], Encoding::F32);
    push("v.patch_embd.bias".into(), vec![hidden], Encoding::F32);
    for i in 0..depth {
        let p = format!("v.blk.{i}.");
        push(format!("{p}ln1.weight"), vec![hidden], Encoding::F32);
        push(format!("{p}attn_qkv.weight"), vec![3 * hidden, hidden], Encoding::BF16);
        push(format!("{p}attn_qkv.bias"), vec![3 * hidden], Encoding::F32);
        push(format!("{p}attn_out.weight"), vec![hidden, hidden], Encoding::BF16);
        push(format!("{p}attn_out.bias"), vec![hidden], Encoding::F32);
        push(format!("{p}ln2.weight"), vec![hidden], Encoding::F32);
        push(format!("{p}ffn_gate.weight"), vec![intermediate, hidden], Encoding::BF16);
        push(format!("{p}ffn_up.weight"), vec![intermediate, hidden], Encoding::BF16);
        push(format!("{p}ffn_down.weight"), vec![hidden, intermediate], Encoding::BF16);
    }
    push("v.post_ln.weight".into(), vec![hidden], Encoding::F32);
    push("mm.1.weight".into(), vec![target_hidden, hidden * merge * merge], Encoding::BF16);
    push("mm.1.bias".into(), vec![target_hidden], Encoding::F32);
    push("mm.2.weight".into(), vec![target_hidden, target_hidden], Encoding::BF16);
    push("mm.2.bias".into(), vec![target_hidden], Encoding::F32);
    push("v.token_embd.img_start".into(), vec![target_hidden], Encoding::F32);
    push("v.image_newline".into(), vec![target_hidden], Encoding::F32);
    push("v.token_embd.img_end".into(), vec![target_hidden], Encoding::F32);
    assert_eq!(tensors.len(), 298);

    Directory {
        version: 3,
        byte_order: ByteOrder::Little,
        alignment: 32,
        data_offset: 0,
        metadata: vec![
            gguf::Metadata {
                name: "general.architecture".into(),
                value: Value::Scalar(Scalar::String("clip".into())),
            },
            gguf::Metadata {
                name: "general.type".into(),
                value: Value::Scalar(Scalar::String("mmproj".into())),
            },
            gguf::Metadata {
                name: "clip.has_vision_encoder".into(),
                value: Value::Scalar(Scalar::Bool(true)),
            },
            gguf::Metadata {
                name: "clip.projector_type".into(),
                value: Value::Scalar(Scalar::String("deepseek41v".into())),
            },
            gguf::Metadata {
                name: "clip.vision.projection_dim".into(),
                value: Value::Scalar(Scalar::Unsigned(target_hidden)),
            },
            gguf::Metadata {
                name: "clip.vision.image_size".into(),
                value: Value::Scalar(Scalar::Unsigned(672)),
            },
            gguf::Metadata {
                name: "clip.vision.patch_size".into(),
                value: Value::Scalar(Scalar::Unsigned(patch)),
            },
            gguf::Metadata {
                name: "clip.vision.embedding_length".into(),
                value: Value::Scalar(Scalar::Unsigned(hidden)),
            },
            gguf::Metadata {
                name: "clip.vision.feed_forward_length".into(),
                value: Value::Scalar(Scalar::Unsigned(intermediate)),
            },
            gguf::Metadata {
                name: "clip.vision.block_count".into(),
                value: Value::Scalar(Scalar::Unsigned(depth)),
            },
            gguf::Metadata {
                name: "clip.vision.attention.head_count".into(),
                value: Value::Scalar(Scalar::Unsigned(heads)),
            },
            gguf::Metadata {
                name: "clip.vision.image_mean".into(),
                value: Value::Array(Array::from(vec![0.5f64, 0.5, 0.5])),
            },
            gguf::Metadata {
                name: "clip.vision.image_std".into(),
                value: Value::Array(Array::from(vec![0.5f64, 0.5, 0.5])),
            },
            gguf::Metadata {
                name: "clip.vision.attention.layer_norm_epsilon".into(),
                value: Value::Scalar(Scalar::Float(1e-6)),
            },
            gguf::Metadata {
                name: "clip.use_silu".into(),
                value: Value::Scalar(Scalar::Bool(true)),
            },
            gguf::Metadata {
                name: "clip.vision.projector.scale_factor".into(),
                value: Value::Scalar(Scalar::Unsigned(merge)),
            },
            gguf::Metadata {
                name: "clip.vision.image_min_pixels".into(),
                value: Value::Scalar(Scalar::Unsigned(295_936)),
            },
        ],
        tensors,
    }
}

/// Encode an RGB8 image (`pixels`: `height * width * 3` bytes) into a valid PNG.
fn encode_rgb_png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;
    assert_eq!(pixels.len(), (width * height * 3) as usize);
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }
    let mut out = Vec::from(*b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit truecolor RGB
    push_chunk(&mut out, b"IHDR", &ihdr);
    let mut raw = Vec::with_capacity((height as usize) * (1 + width as usize * 3));
    for y in 0..height as usize {
        raw.push(0); // filter type None
        let row_start = y * width as usize * 3;
        raw.extend_from_slice(&pixels[row_start..row_start + width as usize * 3]);
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(&raw).unwrap();
    let idat = encoder.finish().unwrap();
    push_chunk(&mut out, b"IDAT", &idat);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn deepseek41v_projector_binds_all_298_tensors_and_validates_strictly() {
    use magnitude_family_contracts::{
        ActivationDType, CellGridPadding, CellReduction, FEATURE_LAYOUT_END,
        FEATURE_LAYOUT_ROW_END, FEATURE_LAYOUT_START, VisionActivation, VisionAttentionScale,
        VisionAttentionSpan, VisionNorm, VisionOperator, VisionResampling, VisionResize,
        VisionStem, VisionUp,
    };
    let target = slice();
    let target_hidden = integer(&target, "embedding_length");
    let proj = deepseek41v_projector(target_hidden);
    let mut id = identity();
    id.projector = Some(ArtifactIdentity([9; 32]));

    let definition = DeepSeek41Family
        .inspect(&target, Some(&proj), id.clone())
        .unwrap();
    assert_eq!(
        DeepSeek41Family.media_placeholder(&definition),
        Some(magnitude_family_deepseek41::IMAGE_PLACEHOLDER)
    );
    assert_eq!(DeepSeek41Family.media_placeholder(&inspect(&target).unwrap()), None);

    let vision = definition.vision.as_ref().expect("vision bound");
    assert_eq!(vision.activation_dtype, ActivationDType::BF16);
    assert_eq!(vision.hidden, 1024);
    assert_eq!(vision.output_hidden, target_hidden);
    assert_eq!(vision.preprocessing.patch, 14);
    assert_eq!(vision.preprocessing.merge, 3);
    assert_eq!(vision.preprocessing.resampling, VisionResampling::Bicubic);
    assert_eq!(
        vision.preprocessing.resize,
        VisionResize::FramedTokenBudget {
            min_pixels: 295_936,
            max_tokens: 1024,
        }
    );
    assert_eq!(vision.max_cells().unwrap(), 1021);
    assert_eq!(vision.max_output_rows().unwrap(), 1024);
    assert_eq!(vision.blocks.len(), 32);
    assert!(matches!(
        &vision.stem,
        VisionStem::Patch {
            frames,
            bias: Some(_),
            positions: None,
            norm: None,
            registers: None,
            register_positions: None,
        } if frames.len() == 1
    ));
    let VisionOperator::Attention(attn) = &vision.blocks[0].operator else {
        panic!("expected attention");
    };
    assert_eq!((attn.heads, attn.kv_heads, attn.width), (16, 16, 64));
    assert_eq!(attn.rotary.map(|r| r.base), Some(10_000.0));
    assert_eq!(attn.scale, VisionAttentionScale::InverseSqrtWidth);
    assert_eq!(attn.span, VisionAttentionSpan::Full);
    assert!(attn.query_norm.is_none() && attn.key_norm.is_none() && attn.value_norm.is_none());
    assert!(attn.query.bias.is_some() && attn.key.bias.is_some() && attn.value.bias.is_some());
    assert!(attn.output.bias.is_some());
    assert!(matches!(
        &vision.blocks[0].feedforward.up,
        VisionUp::Gated { gate, up, limit: None } if gate.bias.is_none() && up.bias.is_none()
    ));
    assert_eq!(vision.blocks[0].feedforward.activation, VisionActivation::Silu);
    assert!(vision.blocks[0].feedforward.down.bias.is_none());
    assert_eq!(vision.merger.reduction, CellReduction::Interleave);
    assert_eq!(vision.merger.padding, CellGridPadding::ZeroPad);
    assert!(matches!(
        &vision.merger.norm,
        Some(VisionNorm::Rms { weight: Some(w), epsilon }) if w.name == "v.post_ln.weight" && (*epsilon - 1e-6).abs() < 1e-12
    ));
    assert_eq!(vision.merger.stages.len(), 2);
    assert_eq!(vision.merger.stages[0].activation, Some(VisionActivation::GeluErf));
    assert_eq!(vision.merger.stages[1].activation, None);
    let framing = vision.merger.framing.as_ref().expect("learned framing bound");
    assert_eq!(framing.start.as_ref().unwrap().name, "v.token_embd.img_start");
    assert_eq!(framing.row_end.as_ref().unwrap().name, "v.image_newline");
    assert_eq!(framing.end.as_ref().unwrap().name, "v.token_embd.img_end");

    // Verify single-owner framing & asymmetric geometry law:
    // 1. Nominal 672x672 -> [1, 48, 48] patches -> [16, 16] cells -> 16*17 + 2 = 274 rows.
    assert_eq!(vision.cell_grid([1, 48, 48]).unwrap(), [16, 16]);
    assert_eq!(vision.output_rows([1, 48, 48]).unwrap(), 274);
    // 2. Transposed cell grids: 2x6 cells (12 cells -> 16 rows) vs 6x2 cells (12 cells -> 20 rows).
    assert_eq!(vision.cell_count([1, 6, 18]).unwrap(), 12);
    assert_eq!(vision.cell_count([1, 18, 6]).unwrap(), 12);
    assert_eq!(vision.output_rows([1, 6, 18]).unwrap(), 16);
    assert_eq!(vision.output_rows([1, 18, 6]).unwrap(), 20);
    // 3. Exact layout sequence for a 2x3 cell grid (e.g. [1, 4, 7] non-multiple-of-3 patches):
    //    [START, 0, 1, 2, ROW_END, 3, 4, 5, ROW_END, END]
    assert_eq!(
        vision.feature_layout([1, 4, 7]).unwrap().unwrap(),
        vec![
            FEATURE_LAYOUT_START,
            0, 1, 2, FEATURE_LAYOUT_ROW_END,
            3, 4, 5, FEATURE_LAYOUT_ROW_END,
            FEATURE_LAYOUT_END,
        ]
    );
    // 4. Asymmetric non-multiple-of-3 merge_order on [1, 4, 5] patches -> 2x2 cells:
    //    cell (0,0) reads rows 0..3, cols 0..3 -> 9 real patches
    //    cell (0,1) reads rows 0..3, cols 3..5 -> 6 real + 3 right zero-pads (-1)
    //    cell (1,0) reads row 3, cols 0..3 -> 3 real + 6 bottom zero-pads (-1)
    //    cell (1,1) reads row 3, cols 3..5 -> 2 real + 7 zero-pads (-1)
    let order = vision.merge_order([1, 4, 5], &(0..20).collect::<Vec<_>>(), 4).unwrap();
    assert_eq!(order.len(), 36);
    assert_eq!(&order[0..9], &[0, 1, 2, 5, 6, 7, 10, 11, 12]);
    assert_eq!(&order[9..18], &[3, 4, -1, 8, 9, -1, 13, 14, -1]);
    assert_eq!(&order[18..27], &[15, 16, 17, -1, -1, -1, -1, -1, -1]);
    assert_eq!(&order[27..36], &[18, 19, -1, -1, -1, -1, -1, -1, -1]);

    // 5. CPU cell bound (`bound_cells(256)`): max_tokens drops to 259, class_output_rows(256) == 259.
    let mut cpu_bounded = vision.clone();
    cpu_bounded.bound_cells(256).unwrap();
    assert_eq!(cpu_bounded.max_cells().unwrap(), 256);
    assert_eq!(cpu_bounded.max_output_rows().unwrap(), 259);
    assert_eq!(cpu_bounded.class_output_rows(256).unwrap(), 259);

    // 6. Strict metadata & tensor rejection:
    let mut unknown_key = proj.clone();
    set(
        &mut unknown_key,
        "clip.vision.unknown_flag",
        Value::Scalar(Scalar::Bool(true)),
    );
    assert!(DeepSeek41Family.inspect(&target, Some(&unknown_key), id.clone()).is_err());

    let mut wrong_silu = proj.clone();
    set(&mut wrong_silu, "clip.use_silu", Value::Scalar(Scalar::Bool(false)));
    assert!(DeepSeek41Family.inspect(&target, Some(&wrong_silu), id.clone()).is_err());

    let mut foreign = proj.clone();
    set(
        &mut foreign,
        "clip.projector_type",
        Value::Scalar(Scalar::String("glm5v".into())),
    );
    assert!(DeepSeek41Family.inspect(&target, Some(&foreign), id.clone()).is_err());

    let mut wrong_width = proj.clone();
    set(
        &mut wrong_width,
        "clip.vision.projection_dim",
        Value::Scalar(Scalar::Unsigned(target_hidden + 64)),
    );
    assert!(DeepSeek41Family.inspect(&target, Some(&wrong_width), id.clone()).is_err());

    let mut missing_sentinel = proj.clone();
    missing_sentinel.tensors.retain(|t| t.name != "v.image_newline");
    assert!(DeepSeek41Family.inspect(&target, Some(&missing_sentinel), id).is_err());
}

#[test]
fn deepseek41v_input_adapter_handles_interleaved_repeated_transposed_and_text_only() {
    use magnitude_artifacts::{BoundaryRule, ImageProcessor, InputLayout, TokenId};
    use magnitude_family_contracts::{MarkerTokens, TokenPlan};

    struct Markers;
    impl MarkerTokens for Markers {
        fn marker(&self, text: &str) -> Result<TokenId, magnitude_family_contracts::FamilyError> {
            assert_eq!(text, magnitude_family_deepseek41::IMAGE_PLACEHOLDER);
            Ok(TokenId(129_264))
        }
    }

    let target = slice();
    let target_hidden = integer(&target, "embedding_length");
    let proj = deepseek41v_projector(target_hidden);
    let mut id = identity();
    id.projector = Some(ArtifactIdentity([11; 32]));
    let definition = DeepSeek41Family.inspect(&target, Some(&proj), id).unwrap();
    let vision = definition.vision.as_ref().unwrap();
    let adapter = DeepSeek41Family.input_adapter(&definition, &Markers).unwrap();
    let processor = ImageProcessor::new(vision.image_processor_config().unwrap()).unwrap();

    // 1. Text-only control with projector attached: unchanged absolute positions, zero spans/vision.
    let text_tokens = vec![TokenId(10), TokenId(20), TokenId(30)];
    let text_plan = TokenPlan::new(
        text_tokens.clone(),
        InputLayout::new(text_tokens.len(), Vec::new()).unwrap(),
    )
    .unwrap();
    let prepared_text = adapter.prepare(&definition, text_plan, &[]).unwrap();
    assert_eq!(prepared_text.tokens(), &text_tokens);
    assert!(prepared_text.layout().spans().is_empty());
    assert!(prepared_text.vision().is_empty());
    assert_eq!(prepared_text.coordinates(), &[[0, 0, 0], [1, 1, 1], [2, 2, 2]]);

    // 2. Transposed pair + repeated image interleaved with text: [img_wide, text, img_tall, text, img_wide].
    //    img_wide = 840x420 -> 60x30 patches -> 20x10 cells (200 cells -> 10*(20+1)+2 = 212 rows)
    //    img_tall = 420x840 -> 30x60 patches -> 10x20 cells (200 cells -> 20*(10+1)+2 = 222 rows)
    let wide_pixels = vec![200u8; 840 * 420 * 3];
    let tall_pixels = vec![50u8; 420 * 840 * 3];
    let wide_png = encode_rgb_png(840, 420, &wide_pixels);
    let tall_png = encode_rgb_png(420, 840, &tall_pixels);

    let media = processor
        .prepare(&[wide_png.clone(), tall_png, wide_png])
        .unwrap();
    let img_tok = TokenId(129_264);
    let prompt = vec![
        TokenId(1),
        img_tok, // slot 0: wide (212 rows)
        TokenId(2),
        img_tok, // slot 1: tall (222 rows)
        TokenId(3),
        img_tok, // slot 2: wide again (212 rows, shared identity!)
        TokenId(4),
    ];
    let plan = TokenPlan::with_media_slots(
        prompt.clone(),
        InputLayout::new(prompt.len(), Vec::new()).unwrap(),
        vec![1..2, 3..4, 5..6],
    )
    .unwrap();
    let prepared = adapter.prepare(&definition, plan, &[media]).unwrap();

    // Cached feature reuse: only 2 distinct vision inputs for 3 occurrences!
    assert_eq!(prepared.vision().len(), 2);
    let spans = prepared.layout().spans();
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0].identity, spans[2].identity);
    assert_ne!(spans[0].identity, spans[1].identity);
    // Exact asymmetric span lengths: wide=212, tall=222, wide=212.
    assert_eq!(spans[0].start..spans[0].end, 1..213);
    assert_eq!(spans[1].start..spans[1].end, 214..436);
    assert_eq!(spans[2].start..spans[2].end, 437..649);
    assert!(spans.iter().all(|s| s.boundaries == BoundaryRule::Causal));
    // Total expanded tokens: 4 text tokens + 212 + 222 + 212 = 650.
    assert_eq!(prepared.tokens().len(), 650);
    assert_eq!(prepared.continuation(), 650);
    // Repeated image occurrences receive distinct sequential decoder coordinates (never reused!).
    assert_eq!(prepared.coordinates()[spans[0].start], [1, 1, 1]);
    assert_eq!(prepared.coordinates()[spans[2].start], [437, 437, 437]);
    // Every position inside each image span carries <｜deepseek_image｜>.
    for span in spans {
        assert!(prepared.tokens()[span.start..span.end].iter().all(|&t| t == img_tok));
    }
    // Prompt position mapping aligns every original token boundary accurately.
    assert_eq!(prepared.prompt_position_row(0), Some(0));
    assert_eq!(prepared.prompt_position_row(1), Some(1));
    assert_eq!(prepared.prompt_position_row(2), Some(213));
    assert_eq!(prepared.prompt_position_row(3), Some(214));
    assert_eq!(prepared.prompt_position_row(4), Some(436));
    assert_eq!(prepared.prompt_position_row(5), Some(437));
    assert_eq!(prepared.prompt_position_row(6), Some(649));
    assert_eq!(prepared.prompt_position_row(7), Some(650));

    // Verify patch raster rotary coordinates [row, col] on the wide image [1, 30, 60].
    let wide_vision = &prepared.vision()[&spans[0].identity];
    assert_eq!(wide_vision.grid(), [1, 30, 60]);
    let coords = wide_vision.spatial().attention_coordinates();
    assert_eq!(coords.len(), 30 * 60);
    assert_eq!(coords[0], [0, 0]);
    assert_eq!(coords[1], [0, 1]);
    assert_eq!(coords[59], [0, 59]);
    assert_eq!(coords[60], [1, 0]);
    assert_eq!(coords[30 * 60 - 1], [29, 59]);
}
