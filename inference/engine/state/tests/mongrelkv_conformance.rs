//! End-to-end conformance, KV hydration, RoPE rebasing, empty-SWA compaction,
//! hybrid (`MHSP`/`CHSP`) state injection, and `spec/SECURITY.md` adversarial
//! tests for Magnitude's [`magnitude_state::mongrelkv`] integration.
//!
//! Resolves the official `mongrelkv/conformance/` suite via `MONGRELKV_CONFORMANCE_DIR`
//! or the sibling workspace relative path `../../../../mongrelkv/conformance` (zero
//! hardcoded local paths).

use magnitude_state::mongrelkv::{
    FORMAT_TAG_MKKV, HydrationTargetContract, LayerRopeContract, MongrelKvConfig, MongrelKvError,
    PageLoadRequest, PageSourceInput, VerifiedMongrelKvPayload, decode_affine_kv_planes,
    encode_affine_kv_planes, load_and_verify_page, sanitize_standard_cache_salt,
};
use magnitude_state::{
    BankCapacity, BankComponent, CodecSpec, ComponentDescriptor, HistoryDomainId,
    HistoryDomainLayout, HistoryDomainPlan, KvCodec, LayerRef, OwnedAdvanceResolution,
    OwnedStateAdvance, StateStore, StoreBindings,
};
use mongrelkv::{
    BOLT_GLOBAL_HEAD_DIM, BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, BOLT_KV_HEADS,
    BOLT_LOCAL_HEAD_DIM, BOLT_SLIDING_WINDOW_TOKENS, CascadeStatePage, KvQuantKind,
    MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MongrelKvScope, PageFormat, PageSecurityPolicy,
    Qwen4StatePage, RopeStyle, crc32_ieee, decode_mkkv_with_options, dequantize_hybrid_kv_to_f32,
    dequantize_mkkv_page_to_f32, rebase_rope_keys_f32, sha256_hex,
};
use seismic::{BackendName, Charges, Contract, DType, Device, Devices, Pool, PoolCharges};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

const GRANULE: u64 = 64 << 20;

fn conformance_dir() -> PathBuf {
    if let Some(env_dir) = std::env::var_os("MONGRELKV_CONFORMANCE_DIR") {
        let path = PathBuf::from(env_dir);
        if path.join("vectors.json").is_file() {
            return std::fs::canonicalize(path).expect("canonicalize MONGRELKV_CONFORMANCE_DIR");
        }
    }
    let rel = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../mongrelkv/conformance");
    if rel.join("vectors.json").is_file() {
        return std::fs::canonicalize(rel).expect("canonicalize conformance dir");
    }
    let cargo_home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")));
    if let Some(home) = cargo_home {
        let checkouts = home.join("git/checkouts");
        if let Ok(repos) = std::fs::read_dir(&checkouts) {
            for repo in repos.flatten() {
                let name = repo.file_name();
                if !name.to_string_lossy().starts_with("mongrelkv-") {
                    continue;
                }
                if let Ok(revs) = std::fs::read_dir(repo.path()) {
                    for rev in revs.flatten() {
                        let cand = rev.path().join("conformance");
                        if cand.join("vectors.json").is_file() {
                            return std::fs::canonicalize(cand)
                                .expect("canonicalize cargo checkout conformance dir");
                        }
                    }
                }
            }
        }
    }
    panic!(
        "MongrelKV conformance suite not found at {} or Cargo git checkouts (set MONGRELKV_CONFORMANCE_DIR)",
        rel.display()
    );
}

fn load_vectors(dir: &Path) -> Value {
    let raw = std::fs::read_to_string(dir.join("vectors.json")).expect("read vectors.json");
    serde_json::from_str(&raw).expect("parse vectors.json")
}

fn open_cpu_store(
    context: usize,
    max_advance: usize,
    domains: Vec<HistoryDomainPlan>,
    bank_components: &[BankComponent],
) -> (Rc<StateStore>, StoreBindings) {
    let catalog = Devices::discover(&[]).expect("discover CPU device");
    let device: Device = catalog
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend");
    let topology = device.topology();
    let store_id = topology
        .first_store(device.info(), Contract::DeviceOnly)
        .expect("CPU device store");
    let identity = topology.store_identity(store_id).expect("store identity");
    let entry: Arc<dyn seismic::memory::Entry> =
        Arc::new(seismic::memory::Tally::unbounded(identity));
    let pool_charges = PoolCharges::one(&device.charges_in(Contract::DeviceOnly, entry));
    let pool =
        Pool::open(&pool_charges, Contract::DeviceOnly, GRANULE, GRANULE).expect("open pool");
    let charges = Charges::tally(&device);
    let specs: Vec<_> = bank_components
        .iter()
        .map(|c| c.spec(1).expect("bank spec"))
        .collect();
    let banks = BankCapacity {
        active: 4,
        in_flight: 4,
        retained: 4,
    };
    StateStore::new(&charges, pool, context, max_advance, domains, specs, banks)
        .expect("create StateStore")
}

fn bolt_e4b_store(
    codec: KvCodec,
    dense_dtype: DType,
    include_local_22_only: bool,
) -> (Rc<StateStore>, StoreBindings, HydrationTargetContract) {
    let global_layers = [5u32, 11, 17, 23];
    let local_layers: Vec<u32> = if include_local_22_only {
        vec![22]
    } else {
        (0u32..24).filter(|l| !global_layers.contains(l)).collect()
    };

    let global_components: Vec<ComponentDescriptor> = global_layers
        .iter()
        .map(|&l| {
            ComponentDescriptor::new(
                LayerRef::Target(l),
                codec.spec(
                    dense_dtype,
                    BOLT_GLOBAL_HEAD_DIM as usize,
                    BOLT_GLOBAL_HEAD_DIM as usize,
                ),
                BOLT_KV_HEADS as usize,
            )
            .unwrap()
        })
        .collect();
    let local_components: Vec<ComponentDescriptor> = local_layers
        .iter()
        .map(|&l| {
            ComponentDescriptor::new(
                LayerRef::Target(l),
                codec.spec(
                    dense_dtype,
                    BOLT_LOCAL_HEAD_DIM as usize,
                    BOLT_LOCAL_HEAD_DIM as usize,
                ),
                BOLT_KV_HEADS as usize,
            )
            .unwrap()
        })
        .collect();

    let context = 1024;
    let max_advance = 64;
    let domains = vec![
        HistoryDomainPlan {
            layout: HistoryDomainLayout::Token {
                components: global_components,
            },
            logical_rows: context,
        },
        HistoryDomainPlan {
            layout: HistoryDomainLayout::Window {
                rows: BOLT_SLIDING_WINDOW_TOKENS,
                components: local_components,
            },
            logical_rows: BOLT_SLIDING_WINDOW_TOKENS + max_advance,
        },
    ];

    let mut layer_rope = BTreeMap::new();
    for &l in &global_layers {
        layer_rope.insert(l, LayerRopeContract::gemma4_global());
    }
    for &l in &local_layers {
        layer_rope.insert(
            l,
            LayerRopeContract {
                rope_dim: BOLT_LOCAL_HEAD_DIM as usize,
                rope_base: 10_000.0,
                style: RopeStyle::NeoX,
                freq_scale: 1.0,
                freq_factors: None,
                has_k_norm_after_rope: false,
                ext_factor: 0.0,
            },
        );
    }

    let (store, bindings) = open_cpu_store(context, max_advance, domains, &[]);
    let contract = HydrationTargetContract {
        layer_rope,
        bank_components: Vec::new(),
        supports_mhsp: false,
        supports_chsp: false,
    };
    (store, bindings, contract)
}

fn f32_slice_le_sha256(vals: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn read_f32_le_file(path: &Path) -> Vec<f32> {
    let raw = std::fs::read(path).expect("read f32 file");
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn make_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "magnitude_mongrelkv_test_{label}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn conformance_all_11_positive_fixtures_hydrate_into_live_state_stores() {
    let dir = conformance_dir();
    let vectors = load_vectors(&dir);
    let positives = vectors["positive"].as_array().expect("positive array");
    assert_eq!(
        positives.len(),
        11,
        "expected 11 official positive fixtures"
    );

    let mut cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs = vec![dir.clone()];

    for entry in positives {
        let id = entry["id"].as_str().unwrap();
        let format = entry["format"].as_str().unwrap();
        let rel_path = entry["path"].as_str().unwrap();
        let expected_crc = entry["crc32"].as_u64().unwrap() as u32;
        let expected_sha = entry["sha256"].as_str().unwrap();
        let full_path = dir.join(rel_path);

        let payload = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &full_path,
                    manifest_path: None,
                    raw_path: None,
                },
                tenant_id: "conformance-tenant",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: Some(expected_crc),
                expected_sha256: Some(expected_sha),
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap_or_else(|e| panic!("positive fixture {id} failed load_and_verify_page: {e}"));

        assert_eq!(payload.pinned_crc32, expected_crc, "{id}");
        assert_eq!(payload.pinned_sha256, expected_sha, "{id}");
        assert!(payload.isolation_salt.starts_with("mongrelkv:"), "{id}");

        match format {
            "MKKV" => {
                assert_eq!(payload.format().unwrap(), PageFormat::Mkkv);
                let scope = entry["scope"].as_str().unwrap();
                let include_local_22 = scope == "fa_plus_22";
                let (store, mut bindings, contract) =
                    bolt_e4b_store(KvCodec::Dense, DType::F32, include_local_22);
                let fresh = store.create().unwrap();
                let hydrated = store
                    .hydrate_mongrelkv(&mut bindings, fresh, &payload, &contract)
                    .unwrap_or_else(|e| panic!("MKKV fixture {id} failed hydration: {e}"));
                let n_tokens = entry["n_tokens"].as_u64().unwrap() as usize;
                assert_eq!(hydrated.state.position(), n_tokens, "{id}");

                if scope == "fa_5_11_17_23" {
                    // Sparse global-only: SWA Window domain MUST be empty & start at n_tokens!
                    assert_eq!(
                        hydrated.report.skipped_swa_domains,
                        vec![HistoryDomainId(1)]
                    );
                    assert_eq!(hydrated.state.history_start(HistoryDomainId(1)), n_tokens);
                    assert!(hydrated.state.history_ranges(HistoryDomainId(1)).is_empty());
                    assert!(
                        hydrated
                            .state
                            .visible_ranges(HistoryDomainId(1), 0)
                            .is_empty(),
                        "SWA visible_ranges must be empty with zero phantom zero-key slots"
                    );
                } else {
                    assert!(hydrated.report.skipped_swa_domains.is_empty());
                    assert_eq!(hydrated.state.history_start(HistoryDomainId(1)), 0);
                }

                // Read back hydrated F32 K/V directly from the live SlabTensor planes and verify
                // bit-exact match with conformance `dequant_f32_le_sha256`!
                let page = decode_mkkv_with_options(&payload.page_bytes, false).unwrap();
                let (ref_k, ref_v) = dequantize_mkkv_page_to_f32(&page).unwrap();
                let mut all_f32 = Vec::new();
                let planes = store.history_planes().unwrap();
                for (layer_idx, layer) in page.layers.iter().enumerate() {
                    let dom_id = if layer.is_global {
                        HistoryDomainId(0)
                    } else {
                        HistoryDomainId(1)
                    };
                    let layer_ref = LayerRef::Target(u32::from(layer.layer_id));
                    let k_plane = planes
                        .iter()
                        .find(|p| {
                            p.layer == layer_ref && p.vector == magnitude_state::VectorKind::Key
                        })
                        .unwrap();
                    let v_plane = planes
                        .iter()
                        .find(|p| {
                            p.layer == layer_ref && p.vector == magnitude_state::VectorKind::Value
                        })
                        .unwrap();
                    let ranges = hydrated.state.history_ranges(dom_id);
                    assert_eq!(ranges.len(), 1);
                    let (start, count) = ranges[0];
                    assert_eq!(count, n_tokens);
                    let k_raw = k_plane
                        .buffer
                        .slice_leading(start as u64, (start + count) as u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap();
                    let v_raw = v_plane
                        .buffer
                        .slice_leading(start as u64, (start + count) as u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap();
                    let k_vals: Vec<f32> = k_raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let v_vals: Vec<f32> = v_raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    assert_eq!(
                        k_vals, ref_k[layer_idx],
                        "K mismatch on {id} layer {}",
                        layer.layer_id
                    );
                    assert_eq!(
                        v_vals, ref_v[layer_idx],
                        "V mismatch on {id} layer {}",
                        layer.layer_id
                    );
                    all_f32.extend_from_slice(&k_vals);
                    all_f32.extend_from_slice(&v_vals);
                }
                assert_eq!(
                    f32_slice_le_sha256(&all_f32),
                    entry["dequant_f32_le_sha256"].as_str().unwrap(),
                    "live StateStore dequant digest mismatch for {id}"
                );
            }
            "MHSP" => {
                assert_eq!(payload.format().unwrap(), PageFormat::Mhsp);
                let page = Qwen4StatePage::decode(&payload.page_bytes).unwrap();
                let mut qsa_components = Vec::new();
                let mut idx_block_components = Vec::new();
                let mut idx_win_components = Vec::new();
                let mut idx_stride = 1usize;
                let mut layer_rope = BTreeMap::new();
                let mut bank_components = Vec::new();

                for l in &page.layers {
                    match l.row.layer_type {
                        MHSP_LAYER_TYPE_QSA => {
                            let lid = u32::from(l.row.layer_id);
                            qsa_components.push(
                                ComponentDescriptor::new(
                                    LayerRef::Target(lid),
                                    CodecSpec::dense(
                                        DType::F32,
                                        page.header.head_dim as usize,
                                        page.header.head_dim as usize,
                                    ),
                                    page.header.n_kv_heads as usize,
                                )
                                .unwrap(),
                            );
                            layer_rope.insert(lid, LayerRopeContract::pure_nope());
                            if l.indexer.is_some() {
                                idx_stride = l.row.pool_stride as usize;
                                let idx_ref = LayerRef::IndexKeys {
                                    block: lid,
                                    part: 0,
                                };
                                idx_block_components.push(
                                    ComponentDescriptor::produced(
                                        idx_ref,
                                        DType::F32,
                                        page.header.idx_hd as usize,
                                        false,
                                    )
                                    .unwrap(),
                                );
                                if idx_stride > 1 {
                                    idx_win_components.push(
                                        ComponentDescriptor::produced(
                                            idx_ref,
                                            DType::F32,
                                            page.header.idx_hd as usize,
                                            true,
                                        )
                                        .unwrap(),
                                    );
                                }
                            }
                        }
                        MHSP_LAYER_TYPE_GDN => {
                            let gdn_c = page.header.gdn_c().unwrap() as usize;
                            bank_components.push(BankComponent::ConvWindow {
                                width: page.header.gdn_dconv as usize,
                                channels: gdn_c,
                                dtype: DType::F32,
                            });
                            bank_components.push(BankComponent::DeltaState {
                                heads: page.header.gdn_nv as usize,
                                value_width: page.header.gdn_dv as usize,
                                width: page.header.gdn_dk as usize,
                            });
                            bank_components.push(BankComponent::DeltaTape {
                                value_heads: page.header.gdn_nv as usize,
                                key_heads: page.header.gdn_nk as usize,
                                width: page.header.gdn_dk as usize,
                                value_width: page.header.gdn_dv as usize,
                                decay_width: 1,
                                householder_steps: 1,
                            });
                        }
                        _ => {}
                    }
                }
                if !page.ple_conv.is_empty() {
                    let ple_rows = ((page.header.ple_conv_k - 1) * page.header.ple_ngram) as usize;
                    bank_components.push(BankComponent::ConvWindow {
                        width: ple_rows + 1,
                        channels: (page.header.hc * page.header.hidden) as usize,
                        dtype: DType::F32,
                    });
                    bank_components.push(BankComponent::ConvWindow {
                        width: page.header.ple_ngram as usize,
                        channels: 1,
                        dtype: DType::U32,
                    });
                }

                let mut domains = vec![HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token {
                        components: qsa_components,
                    },
                    logical_rows: 256,
                }];
                if !idx_win_components.is_empty() {
                    domains.push(HistoryDomainPlan {
                        layout: HistoryDomainLayout::Window {
                            rows: idx_stride - 1,
                            components: idx_win_components,
                        },
                        logical_rows: 256,
                    });
                }
                if !idx_block_components.is_empty() {
                    domains.push(HistoryDomainPlan {
                        layout: HistoryDomainLayout::Block {
                            rate: idx_stride,
                            components: idx_block_components,
                        },
                        logical_rows: 256,
                    });
                }

                let (store, mut bindings) = open_cpu_store(256, 32, domains, &bank_components);
                let contract = HydrationTargetContract {
                    layer_rope,
                    bank_components: bank_components.clone(),
                    supports_mhsp: true,
                    supports_chsp: false,
                };
                let fresh = store.create().unwrap();
                let hydrated = store
                    .hydrate_mongrelkv(&mut bindings, fresh, &payload, &contract)
                    .unwrap_or_else(|e| panic!("MHSP fixture {id} failed hydration: {e}"));
                assert_eq!(
                    hydrated.state.position(),
                    page.envelope.n_pos as usize,
                    "{id}"
                );
                let bank_idx = hydrated.report.hydrated_recurrent_bank.expect("GDN bank");
                assert_eq!(hydrated.state.bank_index(), bank_idx);

                // Verify live DeltaState FP32 digest matches conformance vector bit-for-bit!
                let delta_bytes = store.read_recurrent_component_bytes(bank_idx, 1).unwrap();
                assert_eq!(
                    sha256_hex(&delta_bytes),
                    entry["decoded_state_f32_le_sha256"].as_str().unwrap(),
                    "live GDN DeltaState FP32 digest mismatch for {id}"
                );
                // Verify PLE conv window matches conformance vector!
                let ple_bytes = store.read_recurrent_component_bytes(bank_idx, 3).unwrap();
                let ple_prefix_bytes = page.ple_conv.len() * 4;
                assert_eq!(
                    sha256_hex(&ple_bytes[..ple_prefix_bytes]),
                    entry["ple_conv_f32_le_sha256"].as_str().unwrap(),
                    "live PLE conv digest mismatch for {id}"
                );
                // Verify QSA KV matches conformance vector!
                let planes = store.history_planes().unwrap();
                let k_raw = planes[0]
                    .buffer
                    .slice_leading(0, page.envelope.n_pos as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                let v_raw = planes[1]
                    .buffer
                    .slice_leading(0, page.envelope.n_pos as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                let mut kv_bytes = Vec::new();
                kv_bytes.extend_from_slice(&k_raw);
                kv_bytes.extend_from_slice(&v_raw);
                assert_eq!(
                    sha256_hex(&kv_bytes),
                    entry["decoded_kv_f32_le_sha256"].as_str().unwrap(),
                    "live QSA KV digest mismatch for {id}"
                );
            }
            "CHSP" => {
                assert_eq!(payload.format().unwrap(), PageFormat::Chsp);
                let page = CascadeStatePage::decode(&payload.page_bytes).unwrap();
                assert_eq!(
                    page.header.rope_dim, 0,
                    "Cascade 3 pure-NoPE rope_dim=0 must be preserved"
                );
                let mut attn_components = Vec::new();
                let mut layer_rope = BTreeMap::new();
                for a in 0..page.header.n_attn {
                    attn_components.push(
                        ComponentDescriptor::new(
                            LayerRef::Target(a),
                            CodecSpec::dense(
                                DType::F32,
                                page.header.head_dim as usize,
                                page.header.head_dim as usize,
                            ),
                            page.header.n_kv_heads as usize,
                        )
                        .unwrap(),
                    );
                    layer_rope.insert(a, LayerRopeContract::pure_nope());
                }
                let conv_dim = page.header.conv_dim().unwrap() as usize;
                let mut bank_components = Vec::new();
                for _ in 0..page.header.n_mamba {
                    bank_components.push(BankComponent::ConvWindow {
                        width: page.header.ssm_conv_kernel as usize,
                        channels: conv_dim,
                        dtype: DType::F32,
                    });
                    bank_components.push(BankComponent::SsmState {
                        heads: page.header.ssm_n_heads as usize,
                        head_width: page.header.ssm_head_dim as usize,
                        state_width: page.header.ssm_state_size as usize,
                    });
                    bank_components.push(BankComponent::SsmTape {
                        heads: page.header.ssm_n_heads as usize,
                        head_width: page.header.ssm_head_dim as usize,
                        groups: page.header.ssm_n_groups as usize,
                        state_width: page.header.ssm_state_size as usize,
                    });
                }
                let domains = vec![HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token {
                        components: attn_components,
                    },
                    logical_rows: 256,
                }];
                let (store, mut bindings) = open_cpu_store(256, 32, domains, &bank_components);
                let contract = HydrationTargetContract {
                    layer_rope,
                    bank_components: bank_components.clone(),
                    supports_mhsp: false,
                    supports_chsp: true,
                };
                let fresh = store.create().unwrap();
                let hydrated = store
                    .hydrate_mongrelkv(&mut bindings, fresh, &payload, &contract)
                    .unwrap_or_else(|e| panic!("CHSP fixture {id} failed hydration: {e}"));
                assert_eq!(
                    hydrated.state.position(),
                    page.envelope.n_pos as usize,
                    "{id}"
                );
                let bank_idx = hydrated
                    .report
                    .hydrated_recurrent_bank
                    .expect("Mamba-2 bank");

                // Verify live SSM state FP32 digest across all Mamba layers!
                let mut all_ssm = Vec::new();
                for m in 0..(page.header.n_mamba as usize) {
                    let ssm_bytes = store
                        .read_recurrent_component_bytes(bank_idx, m * 3 + 1)
                        .unwrap();
                    all_ssm.extend_from_slice(&ssm_bytes);
                }
                assert_eq!(
                    sha256_hex(&all_ssm),
                    entry["decoded_ssm_f32_le_sha256"].as_str().unwrap(),
                    "live Mamba-2 SsmState FP32 digest mismatch for {id}"
                );

                // Verify live attention KV digest!
                let planes = store.history_planes().unwrap();
                let k_raw = planes[0]
                    .buffer
                    .slice_leading(0, page.envelope.n_pos as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                let v_raw = planes[1]
                    .buffer
                    .slice_leading(0, page.envelope.n_pos as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                let mut kv_bytes = Vec::new();
                kv_bytes.extend_from_slice(&k_raw);
                kv_bytes.extend_from_slice(&v_raw);
                assert_eq!(
                    sha256_hex(&kv_bytes),
                    entry["decoded_kv_f32_le_sha256"].as_str().unwrap(),
                    "live CHSP attention KV digest mismatch for {id}"
                );

                // Also cross-check direct dequant parity from mongrelkv.
                let ref_k = dequantize_hybrid_kv_to_f32(
                    &page.attn_layers[0].k_bytes,
                    page.header.kv_type.is_q8_0(),
                    page.envelope.n_pos,
                    page.header.n_kv_heads,
                    page.header.head_dim,
                    "chsp_ref_k",
                )
                .unwrap();
                assert_eq!(k_raw.len(), ref_k.len() * 4);
            }
            other => panic!("unexpected format {other}"),
        }
    }
}

#[test]
fn conformance_all_adversarial_negative_fixtures_fail_closed() {
    let dir = conformance_dir();
    let vectors = load_vectors(&dir);
    let negatives = vectors["negative"].as_array().expect("negative array");
    assert!(
        negatives.len() >= 33,
        "expected >= 33 adversarial negative fixtures, got {}",
        negatives.len()
    );

    let mut cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs = vec![dir.clone()];

    for entry in negatives {
        let id = entry["id"].as_str().unwrap();
        let path = dir.join(entry["path"].as_str().unwrap());
        let res = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &path,
                    manifest_path: None,
                    raw_path: None,
                },
                tenant_id: "neg-test",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        );
        assert!(
            res.is_err(),
            "negative fixture {id} MUST fail closed, but unexpectedly succeeded"
        );
    }
}

#[test]
fn conformance_security_hmac_bound_bundle_and_negative_cases() {
    let dir = conformance_dir();
    let vectors = load_vectors(&dir);
    let sec = &vectors["security"];

    // 1. Frozen HMAC-SHA256 golden manifest (compact AND pretty-printed whitespace-independent).
    let golden_path = dir.join(sec["hmac_golden"]["manifest_path"].as_str().unwrap());
    let golden = mongrelkv::parse_manifest_json(&std::fs::read(&golden_path).unwrap()).unwrap();
    let golden_key = sec["hmac_golden"]["hmac_key_utf8"]
        .as_str()
        .unwrap()
        .as_bytes();
    golden
        .verify_hmac(golden_key)
        .expect("golden HMAC verifies");
    assert_eq!(
        golden.manifest_hmac_hex.as_deref(),
        sec["hmac_golden"]["expected_hmac_hex"].as_str()
    );
    if let Some(pretty_rel) = sec["hmac_golden"]["pretty_manifest_path"].as_str() {
        let pretty = mongrelkv::parse_manifest_json(&std::fs::read(dir.join(pretty_rel)).unwrap())
            .expect("pretty-printed golden manifest parses");
        pretty
            .verify_hmac(golden_key)
            .expect("pretty-printed golden HMAC verifies identically");
    }
    assert!(golden.verify_hmac(b"wrong-hmac-key").is_err());

    // 1b. Cross-language binary cache-salt golden vector.
    if let Some(salt_vec) = sec.get("cache_salt_golden") {
        let shas: Vec<&str> = salt_vec["page_sha256s"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let computed = mongrelkv::compute_prefix_cache_isolation_salt(
            salt_vec["tenant_id"].as_str().unwrap(),
            &shas,
            salt_vec["system_prompt_sha256"].as_str(),
            salt_vec["base_fingerprint"].as_str(),
            salt_vec["pos_offset"].as_u64().unwrap() as u32,
        );
        assert_eq!(computed, salt_vec["expected_salt"].as_str().unwrap());
    }

    // 2. Complete bound bundle (.mkkv + .raw + .manifest.json + mindfall_base_fingerprint.json).
    let bundle = &sec["bound_bundle"];
    let page_path = dir.join(bundle["page_path"].as_str().unwrap());
    let manifest_path = dir.join(bundle["manifest_path"].as_str().unwrap());
    let raw_path = dir.join(bundle["raw_path"].as_str().unwrap());
    let bfp_path = dir.join(bundle["base_fingerprint_path"].as_str().unwrap());
    let hmac_key = bundle["hmac_key_utf8"]
        .as_str()
        .unwrap()
        .as_bytes()
        .to_vec();
    let exp_sys = bundle["expected_system_prompt_sha256"].as_str().unwrap();
    let exp_vo = bundle["expected_vo_basis_sha256"].as_str().unwrap();

    let mut cfg = MongrelKvConfig::disabled()
        .with_base_fingerprint_file(&bfp_path)
        .expect("load mindfall_base_fingerprint.json");
    cfg.allowed_page_dirs = vec![dir.clone()];
    cfg.security_policy.manifest_hmac_key = Some(hmac_key.clone());
    cfg.security_policy.expected_system_prompt_sha256 = Some(exp_sys.to_owned());
    cfg.security_policy.require_system_prompt_sha256 = true;
    cfg.security_policy.require_manifest = true;
    cfg.security_policy.require_checksum = true;

    let verified = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &page_path,
                manifest_path: Some(&manifest_path),
                raw_path: Some(&raw_path),
            },
            tenant_id: "tenant-alpha",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: Some(bundle["expected_crc32"].as_u64().unwrap() as u32),
            expected_sha256: Some(bundle["expected_page_sha256"].as_str().unwrap()),
            request_system_prompt_sha256: Some(exp_sys),
            request_base_fingerprint: Some(exp_vo),
            enable_thinking: false,
        },
    )
    .expect("complete bound bundle must verify");
    assert_eq!(
        verified.pinned_sha256,
        bundle["expected_page_sha256"].as_str().unwrap()
    );

    // 3. All negative_security cases MUST fail closed!
    let neg_sec = vectors["negative_security"].as_array().unwrap();
    assert!(
        neg_sec.len() >= 8,
        "expected >= 8 negative_security cases, got {}",
        neg_sec.len()
    );

    // 3a. Corrupt CRC32
    let corrupt_path = dir.join(neg_sec[0]["page_path"].as_str().unwrap());
    let exp_crc = neg_sec[0]["expected_crc32"].as_u64().unwrap() as u32;
    let mut crc_cfg = MongrelKvConfig::disabled();
    crc_cfg.allowed_page_dirs = vec![dir.clone()];
    assert!(matches!(
        load_and_verify_page(
            &crc_cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &corrupt_path,
                    manifest_path: None,
                    raw_path: None,
                },
                tenant_id: "t",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: Some(exp_crc),
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            }
        ),
        Err(MongrelKvError::Security(_))
    ));

    // 3b. Wrong system_prompt_sha256
    assert!(matches!(
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &page_path,
                    manifest_path: Some(&manifest_path),
                    raw_path: Some(&raw_path),
                },
                tenant_id: "t",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: Some(
                    neg_sec[2]["wrong_system_prompt_sha256"].as_str().unwrap()
                ),
                request_base_fingerprint: Some(exp_vo),
                enable_thinking: false,
            }
        ),
        Err(MongrelKvError::Security(_))
    ));

    // 3c. Wrong base_fingerprint / vo_basis_sha256
    assert!(matches!(
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &page_path,
                    manifest_path: Some(&manifest_path),
                    raw_path: Some(&raw_path),
                },
                tenant_id: "t",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: Some(exp_sys),
                request_base_fingerprint: Some(
                    neg_sec[3]["wrong_vo_basis_sha256"].as_str().unwrap()
                ),
                enable_thinking: false,
            }
        ),
        Err(MongrelKvError::Security(_))
    ));

    // 3d. Manifest-less provenance bypass MUST fail closed even when caller echoes expected digests!
    let tmp = make_temp_dir("manifestless");
    let bare_page = tmp.join("bare.mkkv");
    std::fs::copy(&page_path, &bare_page).unwrap();
    let mut bypass_cfg = MongrelKvConfig::disabled();
    bypass_cfg.allowed_page_dirs = vec![tmp.clone()];
    bypass_cfg.security_policy = PageSecurityPolicy {
        expected_system_prompt_sha256: Some(exp_sys.to_owned()),
        expected_base_fingerprint: Some(exp_vo.to_owned()),
        require_system_prompt_sha256: true,
        require_base_fingerprint: true,
        ..Default::default()
    };
    assert!(matches!(
        load_and_verify_page(
            &bypass_cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &bare_page,
                    manifest_path: None,
                    raw_path: None,
                },
                tenant_id: "attacker",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: Some(exp_sys),
                request_base_fingerprint: Some(exp_vo),
                enable_thinking: false,
            }
        ),
        Err(MongrelKvError::Security(_))
    ));

    // 3e. Unbound HMAC manifest (empty checksum), unknown manifest field, and duplicate JSON key
    //     MUST all fail closed!
    for case in neg_sec.iter().skip(5) {
        let id = case["id"].as_str().unwrap();
        let m_path = dir.join(case["manifest_path"].as_str().unwrap());
        if let Some(p_rel) = case.get("page_path").and_then(|v| v.as_str()) {
            let mut unbound_cfg = MongrelKvConfig::disabled();
            unbound_cfg.allowed_page_dirs = vec![dir.clone()];
            unbound_cfg.security_policy.manifest_hmac_key =
                Some(case["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec());
            let r_path = case
                .get("raw_path")
                .and_then(|v| v.as_str())
                .map(|r| dir.join(r));
            let res = load_and_verify_page(
                &unbound_cfg,
                &PageLoadRequest {
                    source: PageSourceInput::DiskPath {
                        page_path: &dir.join(p_rel),
                        manifest_path: Some(&m_path),
                        raw_path: r_path.as_deref(),
                    },
                    tenant_id: "t",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            );
            assert!(
                matches!(res, Err(MongrelKvError::Security(_))),
                "negative_security case {id} must fail closed with Security error, got {res:?}"
            );
        } else {
            let raw = std::fs::read(&m_path).unwrap();
            assert!(
                mongrelkv::parse_manifest_json(&raw).is_err(),
                "negative_security manifest {id} must fail closed on strict parse"
            );
        }
    }

    // 3e. enable_thinking=true MUST fail closed!
    assert!(matches!(
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &page_path,
                    manifest_path: Some(&manifest_path),
                    raw_path: Some(&raw_path),
                },
                tenant_id: "t",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: Some(exp_sys),
                request_base_fingerprint: Some(exp_vo),
                enable_thinking: true,
            }
        ),
        Err(MongrelKvError::Security(_))
    ));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn conformance_all_3_rope_rebasing_vectors_and_fail_closed_guards() {
    let dir = conformance_dir();
    let vectors = load_vectors(&dir);
    let ropes = vectors["rope"].as_array().expect("rope array");
    assert_eq!(ropes.len(), 3);

    for entry in ropes {
        let id = entry["id"].as_str().unwrap();
        let head_dim = entry["head_dim"].as_u64().unwrap() as usize;
        let rope_dim = entry["rope_dim"].as_u64().unwrap() as usize;
        let delta_pos = entry["delta_pos"].as_i64().unwrap() as i128;
        let rope_base = entry["rope_base"].as_f64().unwrap();
        let freq_scale = entry["freq_scale"].as_f64().unwrap();
        let max_tol = entry["max_abs_tol"].as_f64().unwrap() as f32;
        let style = match entry["style"].as_str().unwrap() {
            "gemma4_proportional" => RopeStyle::Gemma4Proportional,
            "neox" => RopeStyle::NeoX,
            "norm" => RopeStyle::Norm,
            other => panic!("unknown style {other}"),
        };
        let input = read_f32_le_file(&dir.join(entry["input_f32_path"].as_str().unwrap()));
        let expected = read_f32_le_file(&dir.join(entry["expected_f32_path"].as_str().unwrap()));

        let actual = rebase_rope_keys_f32(
            &input, head_dim, delta_pos, rope_dim, rope_base, style, freq_scale, None, false, 0.0,
        )
        .expect("rebase_rope_keys_f32");

        for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (a - e).abs() <= max_tol,
                "RoPE {id} mismatch at index {i}: actual={a}, expected={e}"
            );
        }
        // Unrotated coordinates MUST be bit-for-bit identical!
        let unrotated = entry["unrotated_exact_ranges"].as_array().unwrap();
        let n_vectors = entry["n_vectors"].as_u64().unwrap() as usize;
        for v in 0..n_vectors {
            for r in unrotated {
                let start = r[0].as_u64().unwrap() as usize;
                let end = r[1].as_u64().unwrap() as usize;
                for d in start..end {
                    let idx = v * head_dim + d;
                    assert_eq!(
                        actual[idx].to_bits(),
                        input[idx].to_bits(),
                        "RoPE {id} unrotated dim {d} mutated!"
                    );
                }
            }
        }
    }

    // Fail-closed: non-zero delta with post-RoPE K-norm or YaRN ext_factor != 0 or local SWA.
    let v2_path = dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    let local_path = dir.join("positive/mkkv_v1_fa_plus_22_int4.mkkv");
    let mut cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs = vec![dir.clone()];

    // Inject sparse MKKV v2 at pos_offset=64 onto a 64-token warmed prefix -> RoPE delta=+64!
    let payload_64 = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &v2_path,
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "rope-test",
            pos_offset: 64,
            captured_token_origin: Some(0),
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();

    // Verify k_norm_after_rope=true fails closed on delta=+64!
    let (store, mut bindings, mut bad_knorm) = bolt_e4b_store(KvCodec::Dense, DType::F32, false);
    bad_knorm
        .layer_rope
        .get_mut(&5)
        .unwrap()
        .has_k_norm_after_rope = true;
    let mut prefix = store.create().unwrap();
    let adv = OwnedStateAdvance::begin(prefix, 64).ok().unwrap();
    let OwnedAdvanceResolution::Committed(s) = adv.commit_all().ok().unwrap() else {
        panic!("commit");
    };
    prefix = s;
    assert!(matches!(
        store.hydrate_mongrelkv(&mut bindings, prefix, &payload_64, &bad_knorm),
        Err(MongrelKvError::Validation(_))
    ));

    // Verify YaRN ext_factor != 0 fails closed on delta=+64!
    let (store2, mut bindings2, mut bad_yarn) = bolt_e4b_store(KvCodec::Dense, DType::F32, false);
    bad_yarn.layer_rope.get_mut(&5).unwrap().ext_factor = 0.5;
    let adv2 = OwnedStateAdvance::begin(store2.create().unwrap(), 64)
        .ok()
        .unwrap();
    let OwnedAdvanceResolution::Committed(prefix2) = adv2.commit_all().ok().unwrap() else {
        panic!("commit");
    };
    assert!(matches!(
        store2.hydrate_mongrelkv(&mut bindings2, prefix2, &payload_64, &bad_yarn),
        Err(MongrelKvError::Validation(_))
    ));

    // Verify local SWA layer in page (`fa_plus_22`) fails closed on delta=+64!
    let payload_local_64 = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &local_path,
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "rope-test",
            pos_offset: 64,
            captured_token_origin: Some(0),
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();
    let (store3, mut bindings3, contract3) = bolt_e4b_store(KvCodec::Dense, DType::F32, true);
    let adv3 = OwnedStateAdvance::begin(store3.create().unwrap(), 64)
        .ok()
        .unwrap();
    let OwnedAdvanceResolution::Committed(prefix3) = adv3.commit_all().ok().unwrap() else {
        panic!("commit");
    };
    assert!(matches!(
        store3.hydrate_mongrelkv(&mut bindings3, prefix3, &payload_local_64, &contract3),
        Err(MongrelKvError::Validation(_))
    ));

    // Now verify VALID sparse MKKV v2 injection at pos_offset=64 onto a 64-token warmed prefix:
    // global layers [64..68) are RoPE-rebased by +64 and SWA window is compacted/emptied at 68!
    let (store4, mut bindings4, contract4) = bolt_e4b_store(KvCodec::Dense, DType::F32, false);
    let adv4 = OwnedStateAdvance::begin(store4.create().unwrap(), 64)
        .ok()
        .unwrap();
    let OwnedAdvanceResolution::Committed(prefix4) = adv4.commit_all().ok().unwrap() else {
        panic!("commit");
    };
    let hydrated = store4
        .hydrate_mongrelkv(&mut bindings4, prefix4, &payload_64, &contract4)
        .expect("valid sparse MKKV v2 at pos_offset=64 must succeed");
    assert_eq!(hydrated.state.position(), 68);
    assert_eq!(hydrated.state.history_start(HistoryDomainId(1)), 68);
    assert!(hydrated.state.history_ranges(HistoryDomainId(1)).is_empty());

    // Verify subsequent continuation tokens advance cleanly with ZERO phantom SWA rows!
    let adv_next = OwnedStateAdvance::begin(hydrated.state, 3).ok().unwrap();
    let OwnedAdvanceResolution::Committed(after_cont) = adv_next.commit_all().ok().unwrap() else {
        panic!("continuation commit");
    };
    assert_eq!(after_cont.position(), 71);
    assert_eq!(after_cont.history_start(HistoryDomainId(1)), 68);
    let swa_rows: usize = after_cont
        .history_ranges(HistoryDomainId(1))
        .iter()
        .map(|&(_, c)| c)
        .sum();
    assert_eq!(
        swa_rows, 3,
        "only the 3 real continuation rows exist in SWA"
    );

    // Verify layer 5 rebased K at positions [64..68) matches direct mongrelkv::rebase_rope_keys_f32!
    let page = decode_mkkv_with_options(&payload_64.page_bytes, false).unwrap();
    let (raw_k, _) = dequantize_mkkv_page_to_f32(&page).unwrap();
    let expected_k5 = rebase_rope_keys_f32(
        &raw_k[0],
        BOLT_GLOBAL_HEAD_DIM as usize,
        64,
        BOLT_GLOBAL_ROPE_DIM,
        BOLT_GLOBAL_ROPE_BASE,
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        false,
        0.0,
    )
    .unwrap();
    let planes = store4.history_planes().unwrap();
    let k5_plane = planes
        .iter()
        .find(|p| p.layer == LayerRef::Target(5) && p.vector == magnitude_state::VectorKind::Key)
        .unwrap();
    let k5_raw = k5_plane
        .buffer
        .slice_leading(64, 68)
        .unwrap()
        .read_to_host()
        .unwrap();
    let k5_actual: Vec<f32> = k5_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(k5_actual, expected_k5);
}

#[test]
fn affine_k8v4_hydration_and_mkkv_tiering_export_roundtrip() {
    // Verify bit-exact encode/decode helper first.
    let mut sample = Vec::with_capacity(2 * 2 * 64);
    for i in 0..(2 * 2 * 64) {
        sample.push(((i as f32) * 0.125) - 16.0);
    }
    let (k_codes, k_coeffs) = encode_affine_kv_planes(&sample, 2, 2, 64, 8, 32).unwrap();
    let k_dec = decode_affine_kv_planes(&k_codes, &k_coeffs, 2, 2, 64, 8, 32).unwrap();
    for (&orig, &dec) in sample.iter().zip(&k_dec) {
        assert!(
            (orig - dec).abs() < 0.05,
            "K8 error too large: {orig} vs {dec}"
        );
    }

    // Hydrate official MKKV v2 mixed page into an AffineK8V4 StateStore (Magnitude's default serving codec!).
    let dir = conformance_dir();
    let v2_path = dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    let mut cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs = vec![dir];
    let payload = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &v2_path,
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "affine-tiering",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();

    let (store, mut bindings, contract) = bolt_e4b_store(KvCodec::AffineK8V4, DType::BF16, false);
    let hydrated = store
        .hydrate_mongrelkv(&mut bindings, store.create().unwrap(), &payload, &contract)
        .expect("MKKV v2 hydration into AffineK8V4 StateStore must succeed");
    assert_eq!(hydrated.state.position(), 4);
    assert_eq!(
        hydrated.report.skipped_swa_domains,
        vec![HistoryDomainId(1)]
    );

    // Export back out to an MKKV v2 mixed (`l23q8_restq4`) binary page for RAM/SSD tiering!
    let mut per_layer_quant = BTreeMap::new();
    per_layer_quant.insert(5, KvQuantKind::Int4Group32);
    per_layer_quant.insert(11, KvQuantKind::Int4Group32);
    per_layer_quant.insert(17, KvQuantKind::Int4Group32);
    per_layer_quant.insert(23, KvQuantKind::Int8Group32);
    let exported = store
        .export_mkkv_page(
            &hydrated.state,
            MongrelKvScope::Fa5To23GlobalOnly,
            &per_layer_quant,
            None,
        )
        .expect("export_mkkv_page from AffineK8V4 StateStore");
    let redecoded = decode_mkkv_with_options(&exported, true).expect("exported MKKV v2 decodes");
    assert!(redecoded.is_mixed_v2);
    assert_eq!(redecoded.n_tokens, 4);
    assert_eq!(redecoded.layers.len(), 4);
}

#[test]
fn unsupported_architecture_and_toctou_fail_closed_atomically() {
    let dir = conformance_dir();
    let mut cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs = vec![dir.clone()];

    // 1. MHSP submitted to Bolt E4B (Gemma 4) store MUST fail closed with UnsupportedArchitecture!
    let mhsp_payload = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &dir.join("positive/mhsp_v2_int8_g32.mhsp"),
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "arch-test",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();
    let (store, mut bindings, contract) = bolt_e4b_store(KvCodec::Dense, DType::F32, false);
    assert!(matches!(
        store.hydrate_mongrelkv(
            &mut bindings,
            store.create().unwrap(),
            &mhsp_payload,
            &contract
        ),
        Err(MongrelKvError::UnsupportedArchitecture(_))
    ));
    assert_eq!(store.occupied_rows(HistoryDomainId(0)), 0);

    // 2. CHSP submitted to Bolt E4B store MUST fail closed with UnsupportedArchitecture!
    let chsp_payload = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &dir.join("positive/chsp_v2_int8_g32.chsp"),
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "arch-test",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();
    assert!(matches!(
        store.hydrate_mongrelkv(
            &mut bindings,
            store.create().unwrap(),
            &chsp_payload,
            &contract
        ),
        Err(MongrelKvError::UnsupportedArchitecture(_))
    ));

    // 3. TOCTOU byte tamper after host verification MUST fail closed before mutating StateStore!
    let mut tampered = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv"),
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "toctou-test",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();
    let mut tampered_bytes = tampered.page_bytes.as_slice().to_vec();
    let last = tampered_bytes.len() - 1;
    tampered_bytes[last] ^= 0xFF;
    tampered.page_bytes = magnitude_state::mongrelkv::SharedPageBytes::from(tampered_bytes);
    assert!(matches!(
        store.hydrate_mongrelkv(&mut bindings, store.create().unwrap(), &tampered, &contract),
        Err(MongrelKvError::Security(_))
    ));
    assert_eq!(
        store.occupied_rows(HistoryDomainId(0)),
        0,
        "TOCTOU failure must leave StateStore completely unmutated"
    );
}

#[test]
fn security_filesystem_confinement_symlinks_fifo_and_cache_salt_isolation() {
    let dir = conformance_dir();
    let valid_src = dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    let root = make_temp_dir("fs_security");
    let allowed = root.join("allowed");
    let outside = root.join("outside");
    let sub = allowed.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    let allowed_page = allowed.join("ok.mkkv");
    let outside_page = outside.join("secret.mkkv");
    std::fs::copy(&valid_src, &allowed_page).unwrap();
    std::fs::copy(&valid_src, &outside_page).unwrap();

    // 1. Disabled by default fails closed!
    let disabled = MongrelKvConfig::disabled();
    assert!(!disabled.is_enabled());
    assert!(matches!(
        load_and_verify_page(
            &disabled,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &allowed_page,
                    manifest_path: None,
                    raw_path: None,
                },
                tenant_id: "t",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            }
        ),
        Err(MongrelKvError::Disabled(_))
    ));

    let mut cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs = vec![allowed.clone()];

    // 2. Path outside allowed_page_dirs fails closed!
    assert!(matches!(
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &outside_page,
                    manifest_path: None,
                    raw_path: None,
                },
                tenant_id: "t",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            }
        ),
        Err(MongrelKvError::Security(_))
    ));

    // 3. Parent traversal `..` fails closed!
    let traversal = allowed.join("../outside/secret.mkkv");
    assert!(matches!(
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::DiskPath {
                    page_path: &traversal,
                    manifest_path: None,
                    raw_path: None,
                },
                tenant_id: "t",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            }
        ),
        Err(MongrelKvError::Security(_))
    ));

    // 4. Symlinks (leaf escape, intra-dir symlink, intermediate dir symlink, symlinked manifest)
    //    and POSIX FIFO (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`) ALL fail closed without hanging!
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let leaf_escape = allowed.join("leaf_escape.mkkv");
        symlink(&outside_page, &leaf_escape).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::DiskPath {
                        page_path: &leaf_escape,
                        manifest_path: None,
                        raw_path: None,
                    },
                    tenant_id: "t",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                }
            ),
            Err(MongrelKvError::Security(_))
        ));

        let intra_symlink = allowed.join("intra.mkkv");
        symlink(&allowed_page, &intra_symlink).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::DiskPath {
                        page_path: &intra_symlink,
                        manifest_path: None,
                        raw_path: None,
                    },
                    tenant_id: "t",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                }
            ),
            Err(MongrelKvError::Security(_))
        ));

        let dir_symlink = allowed.join("dir_link");
        symlink(&outside, &dir_symlink).unwrap();
        let via_dir_symlink = dir_symlink.join("secret.mkkv");
        assert!(matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::DiskPath {
                        page_path: &via_dir_symlink,
                        manifest_path: None,
                        raw_path: None,
                    },
                    tenant_id: "t",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                }
            ),
            Err(MongrelKvError::Security(_))
        ));

        // Symlinked sidecar manifest beside an otherwise regular page MUST fail closed!
        let target_manifest = outside.join("fake.manifest.json");
        std::fs::write(&target_manifest, b"{}").unwrap();
        let sidecar_page = sub.join("with_link.mkkv");
        std::fs::copy(&valid_src, &sidecar_page).unwrap();
        symlink(&target_manifest, sub.join("with_link.manifest.json")).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::DiskPath {
                        page_path: &sidecar_page,
                        manifest_path: None,
                        raw_path: None,
                    },
                    tenant_id: "t",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                }
            ),
            Err(MongrelKvError::Security(_))
        ));

        // POSIX FIFO inside allowed dir MUST fail closed immediately without blocking!
        let fifo_path = allowed.join("hang.mkkv");
        let c_fifo = std::ffi::CString::new(fifo_path.to_str().unwrap()).unwrap();
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");
        assert!(matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::DiskPath {
                        page_path: &fifo_path,
                        manifest_path: None,
                        raw_path: None,
                    },
                    tenant_id: "t",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                }
            ),
            Err(MongrelKvError::Security(_))
        ));
    }

    // 5. Prefix-cache isolation salt escaping & tenant/page/offset separation.
    assert_eq!(
        sanitize_standard_cache_salt(Some("mongrelkv:deadbeef".to_owned())).as_deref(),
        Some("standard:mongrelkv:deadbeef")
    );
    assert_eq!(
        sanitize_standard_cache_salt(Some("normal-salt".to_owned())).as_deref(),
        Some("normal-salt")
    );
    assert_eq!(sanitize_standard_cache_salt(None), None);

    let p_a = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &allowed_page,
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "tenant-a",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();
    let p_b = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &allowed_page,
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "tenant-b",
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();
    let p_a_off = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: &allowed_page,
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: "tenant-a",
            pos_offset: 64,
            captured_token_origin: Some(0),
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();
    assert_ne!(p_a.isolation_salt, p_b.isolation_salt);
    assert_ne!(p_a.isolation_salt, p_a_off.isolation_salt);
    assert_eq!(p_a.pinned_crc32, crc32_ieee(&p_a.page_bytes));

    // Embedded NUL bytes in salt inputs must fail closed (never panic).
    assert!(
        matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::DiskPath {
                        page_path: &allowed_page,
                        manifest_path: None,
                        raw_path: None,
                    },
                    tenant_id: "tenant\0spoof",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            ),
            Err(MongrelKvError::Security(_))
        ),
        "embedded NUL in tenant_id must fail closed"
    );
    assert!(
        matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::DiskPath {
                        page_path: &allowed_page,
                        manifest_path: None,
                        raw_path: None,
                    },
                    tenant_id: "tenant-a",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: Some("fp\0spoof"),
                    enable_thinking: false,
                },
            ),
            Err(MongrelKvError::Security(_))
        ),
        "embedded NUL in request_base_fingerprint must fail closed"
    );

    // 6. [P1-3] Hardened `--mongrel-kv-hmac-key-file` permissions/symlink & startup policy gating.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let key_file = root.join("hmac.key");
        std::fs::write(&key_file, b"super-secret-hmac-key\n").unwrap();
        std::fs::set_permissions(&key_file, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(
            matches!(
                MongrelKvConfig::read_hmac_key_file(&key_file),
                Err(MongrelKvError::Security(_))
            ),
            "group/world-readable HMAC key file (0644) must fail closed"
        );
        std::fs::set_permissions(&key_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            MongrelKvConfig::read_hmac_key_file(&key_file).unwrap(),
            b"super-secret-hmac-key"
        );
        let key_link = root.join("hmac_link.key");
        std::os::unix::fs::symlink(&key_file, &key_link).unwrap();
        assert!(
            matches!(
                MongrelKvConfig::read_hmac_key_file(&key_link),
                Err(MongrelKvError::Security(_))
            ),
            "symlink HMAC key file must fail closed under O_NOFOLLOW"
        );
    }
    let mut orphan_cfg = MongrelKvConfig::disabled();
    orphan_cfg.security_policy.require_manifest = true;
    assert!(
        matches!(
            orphan_cfg.validate_startup_policy(),
            Err(MongrelKvError::Disabled(_))
        ),
        "policy flags without --enable-mongrel-kv-dir or --allow-mongrel-kv-inline must fail closed"
    );

    #[cfg(unix)]
    {
        let dir_link = root.join("allowed_dir_link");
        std::os::unix::fs::symlink(&allowed, &dir_link).unwrap();
        let mut sym_cfg = MongrelKvConfig::disabled();
        sym_cfg.allowed_page_dirs.push(dir_link);
        assert!(
            matches!(
                sym_cfg.validate_startup_policy(),
                Err(MongrelKvError::Security(_))
            ),
            "symlink --enable-mongrel-kv-dir root must fail closed at startup"
        );
    }

    // MHSP binary header enable_thinking != 0 must fail closed.
    {
        let mut mhsp_bytes = std::fs::read(dir.join("positive/mhsp_v1.mhsp")).unwrap();
        mhsp_bytes[226] = 1;
        let mut inline_cfg = MongrelKvConfig::disabled();
        inline_cfg.allow_inline_pages = true;
        let res = load_and_verify_page(
            &inline_cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &mhsp_bytes,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "mhsp-think",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        );
        assert!(
            matches!(
                res,
                Err(MongrelKvError::Security(_) | MongrelKvError::Validation(_))
            ),
            "MHSP header enable_thinking=1 must fail closed, got {res:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn gemma4_shared_domains_and_mhsp_ring_gdn_tok_hist_regressions() {
    let dir = conformance_dir();

    // 1. [P0-4] Gemma 4 E4B/E2B `HistoryDomainLayout::Shared { source, layers }` domains hydrate
    //    cleanly when referencing covered global Token layers or skipped SWA Window layers,
    //    keeping `Shared` domain row counts at 0.
    {
        let page_bytes =
            std::fs::read(dir.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv")).unwrap();
        let mut cfg = MongrelKvConfig::disabled();
        cfg.allow_inline_pages = true;
        let payload = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &page_bytes,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "gemma4-shared",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap();

        let global_components: Vec<ComponentDescriptor> = [5u32, 11, 17, 23]
            .into_iter()
            .map(|lid| {
                ComponentDescriptor::new(
                    LayerRef::Target(lid),
                    CodecSpec::dense(DType::F32, 512, 512),
                    2,
                )
                .unwrap()
            })
            .collect();
        let swa_components = vec![
            ComponentDescriptor::new(
                LayerRef::Target(22),
                CodecSpec::dense(DType::F32, 256, 256),
                2,
            )
            .unwrap(),
        ];
        let domains = vec![
            HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: global_components,
                },
                logical_rows: 64,
            },
            HistoryDomainPlan {
                layout: HistoryDomainLayout::Window {
                    rows: 16,
                    components: swa_components,
                },
                logical_rows: 32,
            },
            HistoryDomainPlan {
                layout: HistoryDomainLayout::Shared {
                    source: LayerRef::Target(23),
                    layers: vec![LayerRef::Target(24)],
                },
                logical_rows: 0,
            },
            HistoryDomainPlan {
                layout: HistoryDomainLayout::Shared {
                    source: LayerRef::Target(22),
                    layers: vec![LayerRef::Target(25)],
                },
                logical_rows: 0,
            },
        ];
        let (store, mut bindings) = open_cpu_store(64, 16, domains, &[]);
        let mut layer_rope = BTreeMap::new();
        for lid in [5u32, 11, 17, 23] {
            layer_rope.insert(lid, LayerRopeContract::gemma4_global());
        }
        layer_rope.insert(
            22,
            LayerRopeContract {
                rope_dim: 256,
                rope_base: 10_000.0,
                style: RopeStyle::NeoX,
                freq_scale: 1.0,
                freq_factors: None,
                has_k_norm_after_rope: false,
                ext_factor: 0.0,
            },
        );
        let contract = HydrationTargetContract {
            layer_rope,
            bank_components: Vec::new(),
            supports_mhsp: false,
            supports_chsp: false,
        };
        let fresh = store.create().unwrap();
        let hydrated = store
            .hydrate_mongrelkv(&mut bindings, fresh, &payload, &contract)
            .expect("Gemma 4 Shared domains must hydrate cleanly");
        assert_eq!(hydrated.state.position(), 4);
        assert_eq!(
            hydrated.report.skipped_swa_domains,
            vec![HistoryDomainId(1)]
        );
    }

    // 2. [P0-3] & [P1-1] MHSP circular `indexer.ring` extraction (`n_pos=4/6/66`, `stride=4`,
    //    non-F32 `DType::BF16`!), reversed GDN wire order, and out-of-vocab `tok_hist`!
    {
        let base_bytes = std::fs::read(dir.join("positive/mhsp_v1.mhsp")).unwrap();
        let base_page = Qwen4StatePage::decode(&base_bytes).unwrap();
        let hd = base_page.header.idx_hd as usize;
        let stride = 4usize;

        let run_ring_case = |n_pos: u32, dtype: DType| {
            let mut page = base_page.clone();
            page.header.idx_kpool = stride as u32;
            page.envelope.n_pos = n_pos;
            page.envelope.tmax = n_pos.max(128);
            page.tok_hist = (0..n_pos as i32).map(|i| (i % 100) + 1).collect();
            let mut tok_bytes = Vec::with_capacity(page.tok_hist.len() * 4);
            for &t in &page.tok_hist {
                tok_bytes.extend_from_slice(&t.to_le_bytes());
            }
            let sha_hex = sha256_hex(&tok_bytes);
            let mut sha_arr = [0u8; 32];
            for i in 0..32 {
                sha_arr[i] = u8::from_str_radix(&sha_hex[2 * i..2 * i + 2], 16).unwrap();
            }
            page.envelope.prefix_token_sha256 = sha_arr;

            let n_kv_el = (n_pos as usize)
                * (page.header.n_kv_heads as usize)
                * (page.header.head_dim as usize);
            let kv_zeros = vec![0u8; n_kv_el * 2];
            let n_pool = (n_pos as usize) / stride;
            for l in &mut page.layers {
                if l.row.layer_type == MHSP_LAYER_TYPE_QSA {
                    l.k_bytes = Some(kv_zeros.clone());
                    l.v_bytes = Some(kv_zeros.clone());
                    l.row.presence |= mongrelkv::MHSP_PRESENCE_INDEXER;
                    l.row.pool_stride = stride as u32;
                    l.row.n_pool = n_pool as u32;
                    let mut ring = vec![0.0f32; 64 * hd];
                    for slot in 0..64usize {
                        let val = (slot as f32) + 10.0;
                        for c in 0..hd {
                            ring[slot * hd + c] = val;
                        }
                    }
                    l.indexer = Some(mongrelkv::Qwen4IndexerState {
                        ring,
                        pooled_keys: vec![0.5f32; n_pool * hd],
                    });
                } else if l.row.layer_type == mongrelkv::MHSP_LAYER_TYPE_MTP {
                    if l.k_bytes.is_some() {
                        l.k_bytes = Some(kv_zeros.clone());
                    }
                    if l.v_bytes.is_some() {
                        l.v_bytes = Some(kv_zeros.clone());
                    }
                    if let Some(ref mut idx) = l.indexer {
                        let s = l.row.pool_stride.max(1) as usize;
                        let np = (n_pos as usize) / s;
                        l.row.n_pool = np as u32;
                        idx.pooled_keys = vec![0.5f32; np * hd];
                    } else if l.row.pool_stride > 0 {
                        l.row.n_pool = n_pos / l.row.pool_stride;
                    }
                } else {
                    l.row.n_pool = n_pos / l.row.pool_stride.max(1);
                }
            }
            let encoded = page.encode().expect("re-encode synthetic MHSP page");
            let mut cfg = MongrelKvConfig::disabled();
            cfg.allow_inline_pages = true;
            let payload = load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::InlineBytes {
                        page_bytes: &encoded,
                        manifest_json: None,
                        raw_bytes: None,
                    },
                    tenant_id: "mhsp-ring",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            )
            .unwrap();

            let qsa_lid = u32::from(
                page.layers
                    .iter()
                    .find(|l| l.row.layer_type == MHSP_LAYER_TYPE_QSA)
                    .unwrap()
                    .row
                    .layer_id,
            );
            let idx_ref = LayerRef::IndexKeys {
                block: qsa_lid,
                part: 0,
            };
            let gdn_c = page.header.gdn_c().unwrap() as usize;
            let mut bank_components = vec![
                BankComponent::ConvWindow {
                    width: page.header.gdn_dconv as usize,
                    channels: gdn_c,
                    dtype: DType::F32,
                },
                BankComponent::DeltaState {
                    heads: page.header.gdn_nv as usize,
                    value_width: page.header.gdn_dv as usize,
                    width: page.header.gdn_dk as usize,
                },
                BankComponent::DeltaTape {
                    value_heads: page.header.gdn_nv as usize,
                    key_heads: page.header.gdn_nk as usize,
                    width: page.header.gdn_dk as usize,
                    value_width: page.header.gdn_dv as usize,
                    decay_width: 1,
                    householder_steps: 1,
                },
            ];
            if !page.ple_conv.is_empty() {
                let ple_rows = ((page.header.ple_conv_k - 1) * page.header.ple_ngram) as usize;
                bank_components.push(BankComponent::ConvWindow {
                    width: ple_rows + 1,
                    channels: (page.header.hc * page.header.hidden) as usize,
                    dtype: DType::F32,
                });
                bank_components.push(BankComponent::ConvWindow {
                    width: page.header.ple_ngram as usize,
                    channels: 1,
                    dtype: DType::U32,
                });
            }
            let domains = vec![
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token {
                        components: vec![
                            ComponentDescriptor::new(
                                LayerRef::Target(qsa_lid),
                                CodecSpec::dense(
                                    DType::F32,
                                    page.header.head_dim as usize,
                                    page.header.head_dim as usize,
                                ),
                                page.header.n_kv_heads as usize,
                            )
                            .unwrap(),
                        ],
                    },
                    logical_rows: 128,
                },
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Block {
                        rate: stride,
                        components: vec![
                            ComponentDescriptor::produced(idx_ref, dtype, hd, false).unwrap(),
                        ],
                    },
                    logical_rows: 64,
                },
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Window {
                        rows: stride - 1,
                        components: vec![
                            ComponentDescriptor::produced(idx_ref, dtype, hd, true).unwrap(),
                        ],
                    },
                    logical_rows: 32,
                },
            ];
            let (store, mut bindings) = open_cpu_store(128, 16, domains, &bank_components);
            let mut layer_rope = BTreeMap::new();
            layer_rope.insert(qsa_lid, LayerRopeContract::pure_nope());
            let contract = HydrationTargetContract {
                layer_rope,
                bank_components,
                supports_mhsp: true,
                supports_chsp: false,
            };
            let fresh = store.create().unwrap();
            let hydrated = store
                .hydrate_mongrelkv(&mut bindings, fresh, &payload, &contract)
                .unwrap_or_else(|e| panic!("MHSP ring n_pos={n_pos} failed: {e}"));

            let rem = (n_pos as usize) % stride;
            let win_ranges = hydrated.state.history_ranges(HistoryDomainId(2));
            let win_rows: usize = win_ranges.iter().map(|&(_, c)| c).sum();
            assert_eq!(
                win_rows, rem,
                "n_pos={n_pos} must hydrate exact rem={rem} pending ring rows"
            );

            if rem > 0 {
                let planes = store.history_planes().unwrap();
                let win_planes: Vec<_> = planes
                    .iter()
                    .filter(|p| p.layer == idx_ref && p.domain == HistoryDomainId(2))
                    .collect();
                assert!(win_planes.len() >= 2, "expected key + coord planes");
                let key_plane = win_planes[0];
                let coord_plane = win_planes[1];
                let (start, count) = win_ranges[0];
                let raw_k = key_plane
                    .buffer
                    .slice_leading(start as u64, (start + count) as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                let raw_c = coord_plane
                    .buffer
                    .slice_leading(start as u64, (start + count) as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                let first_pos = (n_pos as usize) - rem;
                for m in 0..rem {
                    let pos = first_pos + m;
                    let expected_val = ((pos & 63) as f32) + 10.0;
                    let got_val = match dtype {
                        DType::BF16 => {
                            let off = m * hd * 2;
                            mongrelkv::bf16_to_f32(u16::from_le_bytes([raw_k[off], raw_k[off + 1]]))
                        }
                        DType::F32 => {
                            let off = m * hd * 4;
                            f32::from_le_bytes([
                                raw_k[off],
                                raw_k[off + 1],
                                raw_k[off + 2],
                                raw_k[off + 3],
                            ])
                        }
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        got_val,
                        expected_val,
                        "n_pos={n_pos} row {m} must read circular ring[{}]",
                        pos & 63
                    );
                    let coff = m * 16;
                    let got_pos = i32::from_le_bytes([
                        raw_c[coff],
                        raw_c[coff + 1],
                        raw_c[coff + 2],
                        raw_c[coff + 3],
                    ]);
                    assert_eq!(got_pos, pos as i32, "n_pos={n_pos} coord mismatch");
                }
            }
        };

        run_ring_case(4, DType::BF16);
        run_ring_case(6, DType::BF16);
        run_ring_case(66, DType::BF16);

        // Out-of-vocab `tok_hist` MUST fail closed (both in canonical codec and hydration)!
        {
            // Patch `tok_hist[0]` directly in the binary MHSP payload to `vocab` (updating
            // `prefix_token_sha256` and CRC32 so only the out-of-vocab token id is invalid).
            let mut raw = base_bytes.clone();
            let vocab = base_page.header.vocab;
            let n_pos = base_page.envelope.n_pos as usize;
            let tok_bytes_len = n_pos * 4;
            let mut old_tok_bytes = Vec::with_capacity(tok_bytes_len);
            for &t in &base_page.tok_hist {
                old_tok_bytes.extend_from_slice(&t.to_le_bytes());
            }
            let tok_off = raw
                .windows(tok_bytes_len)
                .position(|w| w == old_tok_bytes.as_slice())
                .expect("locate tok_hist slice in MHSP fixture");
            raw[tok_off..tok_off + 4].copy_from_slice(&(vocab as i32).to_le_bytes());
            let new_sha_hex = sha256_hex(&raw[tok_off..tok_off + tok_bytes_len]);
            let mut new_sha = [0u8; 32];
            for i in 0..32 {
                new_sha[i] = u8::from_str_radix(&new_sha_hex[2 * i..2 * i + 2], 16).unwrap();
            }
            // HybridEnvelope `prefix_token_sha256` lives at bytes [84..116] of the 128-byte envelope.
            raw[84..116].copy_from_slice(&new_sha);
            let crc_off = raw.len() - 4;
            let new_crc = crc32_ieee(&raw[..crc_off]);
            raw[crc_off..].copy_from_slice(&new_crc.to_le_bytes());

            let mut cfg = MongrelKvConfig::disabled();
            cfg.allow_inline_pages = true;
            assert!(
                matches!(
                    load_and_verify_page(
                        &cfg,
                        &PageLoadRequest {
                            source: PageSourceInput::InlineBytes {
                                page_bytes: &raw,
                                manifest_json: None,
                                raw_bytes: None,
                            },
                            tenant_id: "bad-tok",
                            pos_offset: 0,
                            captured_token_origin: None,
                            expected_crc32: None,
                            expected_sha256: None,
                            request_system_prompt_sha256: None,
                            request_base_fingerprint: None,
                            enable_thinking: false,
                        },
                    ),
                    Err(MongrelKvError::Validation(_))
                ),
                "tok_hist token >= vocab must fail closed"
            );
        }

        // Reversed GDN wire order (layer 1 before layer 0) MUST hydrate banks by ascending
        // `row.layer_id` rather than wire appearance order!
        {
            let mut rev = base_page.clone();
            let gdn0 = rev
                .layers
                .iter()
                .find(|l| l.row.layer_type == MHSP_LAYER_TYPE_GDN)
                .unwrap()
                .clone();
            let qsa = rev
                .layers
                .iter()
                .find(|l| l.row.layer_type == MHSP_LAYER_TYPE_QSA)
                .unwrap()
                .clone();
            let mut gdn_a = gdn0.clone();
            gdn_a.row.layer_id = 0;
            gdn_a
                .gdn
                .as_mut()
                .unwrap()
                .state
                .as_mut()
                .unwrap()
                .fill(1.25f32);
            let mut gdn_b = gdn0;
            gdn_b.row.layer_id = 1;
            gdn_b
                .gdn
                .as_mut()
                .unwrap()
                .state
                .as_mut()
                .unwrap()
                .fill(7.5f32);
            let mut qsa_c = qsa;
            qsa_c.row.layer_id = 2;
            rev.header.n_layers = 3;
            rev.header.n_gdn = 2;
            rev.header.n_qsa = 1;
            rev.layers = vec![gdn_b, gdn_a, qsa_c];
            let encoded = rev.encode().unwrap();
            let mut cfg = MongrelKvConfig::disabled();
            cfg.allow_inline_pages = true;
            let payload = load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::InlineBytes {
                        page_bytes: &encoded,
                        manifest_json: None,
                        raw_bytes: None,
                    },
                    tenant_id: "gdn-order",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            )
            .unwrap();
            let gdn_c = rev.header.gdn_c().unwrap() as usize;
            let mut bank_components = Vec::new();
            for _ in 0..2 {
                bank_components.push(BankComponent::ConvWindow {
                    width: rev.header.gdn_dconv as usize,
                    channels: gdn_c,
                    dtype: DType::F32,
                });
                bank_components.push(BankComponent::DeltaState {
                    heads: rev.header.gdn_nv as usize,
                    value_width: rev.header.gdn_dv as usize,
                    width: rev.header.gdn_dk as usize,
                });
                bank_components.push(BankComponent::DeltaTape {
                    value_heads: rev.header.gdn_nv as usize,
                    key_heads: rev.header.gdn_nk as usize,
                    width: rev.header.gdn_dk as usize,
                    value_width: rev.header.gdn_dv as usize,
                    decay_width: 1,
                    householder_steps: 1,
                });
            }
            if !rev.ple_conv.is_empty() {
                let ple_rows = ((rev.header.ple_conv_k - 1) * rev.header.ple_ngram) as usize;
                bank_components.push(BankComponent::ConvWindow {
                    width: ple_rows + 1,
                    channels: (rev.header.hc * rev.header.hidden) as usize,
                    dtype: DType::F32,
                });
                bank_components.push(BankComponent::ConvWindow {
                    width: rev.header.ple_ngram as usize,
                    channels: 1,
                    dtype: DType::U32,
                });
            }
            let domains = vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: vec![
                        ComponentDescriptor::new(
                            LayerRef::Target(2),
                            CodecSpec::dense(
                                DType::F32,
                                rev.header.head_dim as usize,
                                rev.header.head_dim as usize,
                            ),
                            rev.header.n_kv_heads as usize,
                        )
                        .unwrap(),
                    ],
                },
                logical_rows: 64,
            }];
            let (store, mut bindings) = open_cpu_store(64, 16, domains, &bank_components);
            let mut layer_rope = BTreeMap::new();
            layer_rope.insert(2, LayerRopeContract::pure_nope());
            let contract = HydrationTargetContract {
                layer_rope,
                bank_components,
                supports_mhsp: true,
                supports_chsp: false,
            };
            let fresh = store.create().unwrap();
            let hydrated = store
                .hydrate_mongrelkv(&mut bindings, fresh, &payload, &contract)
                .unwrap();
            let bank_idx = hydrated.report.hydrated_recurrent_bank.unwrap();
            let s0_bytes = store.read_recurrent_component_bytes(bank_idx, 1).unwrap();
            let s1_bytes = store.read_recurrent_component_bytes(bank_idx, 4).unwrap();
            let s0 = f32::from_le_bytes([s0_bytes[0], s0_bytes[1], s0_bytes[2], s0_bytes[3]]);
            let s1 = f32::from_le_bytes([s1_bytes[0], s1_bytes[1], s1_bytes[2], s1_bytes[3]]);
            assert_eq!(s0, 1.25f32, "bank slot 0 must receive layer_id=0 state");
            assert_eq!(s1, 7.5f32, "bank slot 1 must receive layer_id=1 state");
        }
    }
}

fn synth_f32_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let bits = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as u32;
        let u = (bits as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn bolt_e4b_store_sized(
    codec: KvCodec,
    dense_dtype: DType,
    context: usize,
) -> (Rc<StateStore>, StoreBindings, HydrationTargetContract) {
    let global_layers = [5u32, 11, 17, 23];
    let local_layers: Vec<u32> = (0u32..24).filter(|l| !global_layers.contains(l)).collect();
    let global_components: Vec<ComponentDescriptor> = global_layers
        .iter()
        .map(|&l| {
            ComponentDescriptor::new(
                LayerRef::Target(l),
                codec.spec(
                    dense_dtype,
                    BOLT_GLOBAL_HEAD_DIM as usize,
                    BOLT_GLOBAL_HEAD_DIM as usize,
                ),
                BOLT_KV_HEADS as usize,
            )
            .unwrap()
        })
        .collect();
    let local_components: Vec<ComponentDescriptor> = local_layers
        .iter()
        .map(|&l| {
            ComponentDescriptor::new(
                LayerRef::Target(l),
                codec.spec(
                    dense_dtype,
                    BOLT_LOCAL_HEAD_DIM as usize,
                    BOLT_LOCAL_HEAD_DIM as usize,
                ),
                BOLT_KV_HEADS as usize,
            )
            .unwrap()
        })
        .collect();
    let max_advance = 64;
    let domains = vec![
        HistoryDomainPlan {
            layout: HistoryDomainLayout::Token {
                components: global_components,
            },
            logical_rows: context,
        },
        HistoryDomainPlan {
            layout: HistoryDomainLayout::Window {
                rows: BOLT_SLIDING_WINDOW_TOKENS,
                components: local_components,
            },
            logical_rows: BOLT_SLIDING_WINDOW_TOKENS + max_advance,
        },
    ];
    let mut layer_rope = BTreeMap::new();
    for &l in &global_layers {
        layer_rope.insert(l, LayerRopeContract::gemma4_global());
    }
    for &l in &local_layers {
        layer_rope.insert(
            l,
            LayerRopeContract {
                rope_dim: BOLT_LOCAL_HEAD_DIM as usize,
                rope_base: 10_000.0,
                style: RopeStyle::NeoX,
                freq_scale: 1.0,
                freq_factors: None,
                has_k_norm_after_rope: false,
                ext_factor: 0.0,
            },
        );
    }
    let (store, bindings) = open_cpu_store(context, max_advance, domains, &[]);
    let contract = HydrationTargetContract {
        layer_rope,
        bank_components: Vec::new(),
        supports_mhsp: false,
        supports_chsp: false,
    };
    (store, bindings, contract)
}

fn ref_encode_dense_bytes(vals: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::BF16 => vals
            .iter()
            .flat_map(|&v| mongrelkv::f32_to_bf16(v).to_le_bytes())
            .collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|&v| mongrelkv::f32_to_f16(v).to_le_bytes())
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn build_synthetic_mkkv(
    quants: &[KvQuantKind; 4],
    mixed_v2: bool,
    n_tokens: u32,
    scale: f32,
) -> Vec<u8> {
    let ids = [5u16, 11, 17, 23];
    let elems = (n_tokens as usize) * (BOLT_KV_HEADS as usize) * (BOLT_GLOBAL_HEAD_DIM as usize);
    let mut layers = Vec::with_capacity(4);
    for (i, (&lid, &q)) in ids.iter().zip(quants.iter()).enumerate() {
        let k_src = synth_f32_vec(100 + i as u64 * 19, elems, scale);
        let v_src = synth_f32_vec(200 + i as u64 * 23, elems, scale);
        let (kd, ks) = mongrelkv::quantize_mkkv_tensor(&k_src, q).unwrap();
        let (vd, vs) = mongrelkv::quantize_mkkv_tensor(&v_src, q).unwrap();
        layers.push(mongrelkv::MkkvLayer {
            layer_id: lid,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            is_global: true,
            quant: if mixed_v2 { Some(q) } else { None },
            k_data: kd,
            v_data: vd,
            k_scales_f16: ks,
            v_scales_f16: vs,
        });
    }
    let page = mongrelkv::MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: quants[0],
        group_size: if mixed_v2 { 0 } else { quants[0].group_size() },
        n_tokens,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2: mixed_v2,
        layers,
    };
    if mixed_v2 {
        mongrelkv::encode_mkkv_v2(&page).unwrap()
    } else {
        mongrelkv::encode_mkkv_v1(&page).unwrap()
    }
}

#[test]
fn bit_exact_direct_and_fused_staging_parity_and_negatives() {
    // 1. Exhaustive 65,536-value BF16 and F16 roundtrip identity proof.
    for bits in 0u16..=u16::MAX {
        if !mongrelkv::bf16_is_non_finite(bits) {
            assert_eq!(
                mongrelkv::f32_to_bf16(mongrelkv::bf16_to_f32(bits)),
                bits,
                "BF16 direct-copy identity failed for 0x{bits:04x}"
            );
        }
        if !mongrelkv::f16_is_non_finite(bits) {
            assert_eq!(
                mongrelkv::f32_to_f16(mongrelkv::f16_to_f32(bits)),
                bits,
                "F16 direct-copy identity failed for 0x{bits:04x}"
            );
        }
    }

    // 2. Bit-exact MKKV parity across all 4 quant modes x Dense(F32/BF16/F16) & AffineK8V4 x delta={0, 16}.
    let mut cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;
    let n_tokens = 24u32;
    let quant_cases: [(&str, [KvQuantKind; 4], bool); 4] = [
        ("bf16", [KvQuantKind::Bf16; 4], false),
        ("int8_g32", [KvQuantKind::Int8Group32; 4], false),
        ("int4_g32", [KvQuantKind::Int4Group32; 4], false),
        (
            "mixed_v2",
            [
                KvQuantKind::Int4Group32,
                KvQuantKind::Bf16,
                KvQuantKind::Int4Group32,
                KvQuantKind::Int8Group32,
            ],
            true,
        ),
    ];

    for (qname, quants, mixed_v2) in quant_cases {
        let blob = build_synthetic_mkkv(&quants, mixed_v2, n_tokens, 4.0);
        let page = decode_mkkv_with_options(&blob, true).unwrap();
        let (ref_k, ref_v) = dequantize_mkkv_page_to_f32(&page).unwrap();

        for (pos_offset, captured_origin) in [(0u32, 0u32), (16u32, 0u32)] {
            let payload = load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::InlineBytes {
                        page_bytes: &blob,
                        manifest_json: None,
                        raw_bytes: None,
                    },
                    tenant_id: "parity-tenant",
                    pos_offset,
                    captured_token_origin: Some(captured_origin),
                    expected_crc32: Some(crc32_ieee(&blob)),
                    expected_sha256: Some(&sha256_hex(&blob)),
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            )
            .unwrap();
            let delta = i128::from(pos_offset) - i128::from(captured_origin);

            // Dense F32, BF16, F16
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let (store, mut bindings, contract) =
                    bolt_e4b_store_sized(KvCodec::Dense, dtype, 128);
                let mut base = store.create().unwrap();
                if pos_offset > 0 {
                    let adv = OwnedStateAdvance::begin(base, pos_offset as usize)
                        .ok()
                        .unwrap();
                    let OwnedAdvanceResolution::Committed(s) = adv.commit_all().ok().unwrap()
                    else {
                        panic!("expected committed advance");
                    };
                    base = s;
                }
                let hydrated = store
                    .hydrate_mongrelkv(&mut bindings, base, &payload, &contract)
                    .unwrap();
                let planes = store.history_planes().unwrap();
                let ranges = hydrated.state.history_ranges(HistoryDomainId(0));
                for (li, layer) in page.layers.iter().enumerate() {
                    let layer_ref = LayerRef::Target(u32::from(layer.layer_id));
                    let k_plane = planes
                        .iter()
                        .find(|p| {
                            p.layer == layer_ref && p.vector == magnitude_state::VectorKind::Key
                        })
                        .unwrap();
                    let v_plane = planes
                        .iter()
                        .find(|p| {
                            p.layer == layer_ref && p.vector == magnitude_state::VectorKind::Value
                        })
                        .unwrap();
                    let read_slice = |plane: &magnitude_state::PlaneBuffer| -> Vec<u8> {
                        let mut all = Vec::new();
                        for &(s, c) in &ranges {
                            all.extend_from_slice(
                                &plane
                                    .buffer
                                    .slice_leading(s as u64, (s + c) as u64)
                                    .unwrap()
                                    .read_to_host()
                                    .unwrap(),
                            );
                        }
                        let row_bytes = plane.row_bytes;
                        all[(pos_offset as usize) * row_bytes..].to_vec()
                    };
                    let k_got = read_slice(k_plane);
                    let v_got = read_slice(v_plane);
                    let k_expected_f32 = if delta != 0 {
                        rebase_rope_keys_f32(
                            &ref_k[li],
                            BOLT_GLOBAL_HEAD_DIM as usize,
                            delta,
                            BOLT_GLOBAL_ROPE_DIM,
                            BOLT_GLOBAL_ROPE_BASE,
                            RopeStyle::Gemma4Proportional,
                            1.0,
                            None,
                            false,
                            0.0,
                        )
                        .unwrap()
                    } else {
                        ref_k[li].clone()
                    };
                    assert_eq!(
                        k_got,
                        ref_encode_dense_bytes(&k_expected_f32, dtype),
                        "Dense K mismatch q={qname} dtype={dtype:?} delta={delta} layer={}",
                        layer.layer_id
                    );
                    assert_eq!(
                        v_got,
                        ref_encode_dense_bytes(&ref_v[li], dtype),
                        "Dense V mismatch q={qname} dtype={dtype:?} delta={delta} layer={}",
                        layer.layer_id
                    );
                }
            }

            // AffineK8V4
            {
                let (store, mut bindings, contract) =
                    bolt_e4b_store_sized(KvCodec::AffineK8V4, DType::BF16, 128);
                let mut base = store.create().unwrap();
                if pos_offset > 0 {
                    let adv = OwnedStateAdvance::begin(base, pos_offset as usize)
                        .ok()
                        .unwrap();
                    let OwnedAdvanceResolution::Committed(s) = adv.commit_all().ok().unwrap()
                    else {
                        panic!("expected committed advance");
                    };
                    base = s;
                }
                let hydrated = store
                    .hydrate_mongrelkv(&mut bindings, base, &payload, &contract)
                    .unwrap();
                let planes = store.history_planes().unwrap();
                let ranges = hydrated.state.history_ranges(HistoryDomainId(0));
                for (li, layer) in page.layers.iter().enumerate() {
                    let layer_ref = LayerRef::Target(u32::from(layer.layer_id));
                    let k_expected_f32 = if delta != 0 {
                        rebase_rope_keys_f32(
                            &ref_k[li],
                            BOLT_GLOBAL_HEAD_DIM as usize,
                            delta,
                            BOLT_GLOBAL_ROPE_DIM,
                            BOLT_GLOBAL_ROPE_BASE,
                            RopeStyle::Gemma4Proportional,
                            1.0,
                            None,
                            false,
                            0.0,
                        )
                        .unwrap()
                    } else {
                        ref_k[li].clone()
                    };
                    let (want_kc, want_kk) = encode_affine_kv_planes(
                        &k_expected_f32,
                        n_tokens as usize,
                        BOLT_KV_HEADS as usize,
                        BOLT_GLOBAL_HEAD_DIM as usize,
                        8,
                        magnitude_state::AFFINE_GROUP,
                    )
                    .unwrap();
                    let (want_vc, want_vk) = encode_affine_kv_planes(
                        &ref_v[li],
                        n_tokens as usize,
                        BOLT_KV_HEADS as usize,
                        BOLT_GLOBAL_HEAD_DIM as usize,
                        4,
                        magnitude_state::AFFINE_GROUP,
                    )
                    .unwrap();
                    let read_plane = |vec_kind, name| -> Vec<u8> {
                        let p = planes
                            .iter()
                            .find(|p| {
                                p.layer == layer_ref && p.vector == vec_kind && p.name == name
                            })
                            .unwrap();
                        let mut all = Vec::new();
                        for &(s, c) in &ranges {
                            all.extend_from_slice(
                                &p.buffer
                                    .slice_leading(s as u64, (s + c) as u64)
                                    .unwrap()
                                    .read_to_host()
                                    .unwrap(),
                            );
                        }
                        all[(pos_offset as usize) * p.row_bytes..].to_vec()
                    };
                    assert_eq!(
                        read_plane(
                            magnitude_state::VectorKind::Key,
                            magnitude_state::PlaneName::Codes
                        ),
                        want_kc,
                        "Affine K codes mismatch q={qname} delta={delta} layer={}",
                        layer.layer_id
                    );
                    assert_eq!(
                        read_plane(
                            magnitude_state::VectorKind::Key,
                            magnitude_state::PlaneName::Coefficients
                        ),
                        want_kk,
                        "Affine K coeffs mismatch q={qname} delta={delta} layer={}",
                        layer.layer_id
                    );
                    assert_eq!(
                        read_plane(
                            magnitude_state::VectorKind::Value,
                            magnitude_state::PlaneName::Codes
                        ),
                        want_vc,
                        "Affine V codes mismatch q={qname} delta={delta} layer={}",
                        layer.layer_id
                    );
                    assert_eq!(
                        read_plane(
                            magnitude_state::VectorKind::Value,
                            magnitude_state::PlaneName::Coefficients
                        ),
                        want_vk,
                        "Affine V coeffs mismatch q={qname} delta={delta} layer={}",
                        layer.layer_id
                    );
                }
            }
        }
    }

    // 3. Negative: BF16 value > 65504.0 hydrated into Dense F16 store MUST fail closed on FP16 overflow!
    {
        let overflow_blob = build_synthetic_mkkv(&[KvQuantKind::Bf16; 4], false, 2, 100_000.0);
        let payload = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &overflow_blob,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "fp16-overflow",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap();
        let (store, mut bindings, contract) = bolt_e4b_store_sized(KvCodec::Dense, DType::F16, 64);
        assert!(
            matches!(
                store.hydrate_mongrelkv(
                    &mut bindings,
                    store.create().unwrap(),
                    &payload,
                    &contract
                ),
                Err(MongrelKvError::Validation(_))
            ),
            "BF16 > 65504.0 MUST fail closed when encoding into Dense F16 store"
        );
        assert_eq!(store.occupied_rows(HistoryDomainId(0)), 0);
    }

    // 4. Negative: bad CRC32 or bad SHA-256 in load_and_verify_page MUST fail closed with Security.
    {
        let blob = build_synthetic_mkkv(&[KvQuantKind::Bf16; 4], false, 2, 1.0);
        assert!(matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::InlineBytes {
                        page_bytes: &blob,
                        manifest_json: None,
                        raw_bytes: None,
                    },
                    tenant_id: "bad-crc",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: Some(crc32_ieee(&blob) ^ 1),
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            ),
            Err(MongrelKvError::Security(_))
        ));
        assert!(matches!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::InlineBytes {
                        page_bytes: &blob,
                        manifest_json: None,
                        raw_bytes: None,
                    },
                    tenant_id: "bad-sha",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: Some(crc32_ieee(&blob)),
                    expected_sha256: Some(&"0".repeat(64)),
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            ),
            Err(MongrelKvError::Security(_))
        ));
    }

    // 5. Bit-exact MHSP & CHSP parity across Dense(F16/BF16/F32) and AffineK8V4 on conformance pages!
    let dir = conformance_dir();
    for rel in [
        "positive/mhsp_v1.mhsp",
        "positive/mhsp_v2_int8_g32.mhsp",
        "positive/mhsp_v2_bf16.mhsp",
    ] {
        let bytes = std::fs::read(dir.join(rel)).unwrap();
        let page = Qwen4StatePage::decode(&bytes).unwrap();
        let payload = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &bytes,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "mhsp-parity",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: Some(crc32_ieee(&bytes)),
                expected_sha256: Some(&sha256_hex(&bytes)),
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap();

        for (codec, dtype) in [
            (KvCodec::Dense, DType::F16),
            (KvCodec::Dense, DType::BF16),
            (KvCodec::AffineK8V4, DType::BF16),
        ] {
            let mut qsa_components = Vec::new();
            let mut layer_rope = BTreeMap::new();
            let mut bank_components = Vec::new();
            for l in &page.layers {
                match l.row.layer_type {
                    MHSP_LAYER_TYPE_QSA => {
                        let lid = u32::from(l.row.layer_id);
                        qsa_components.push(
                            ComponentDescriptor::new(
                                LayerRef::Target(lid),
                                codec.spec(
                                    dtype,
                                    page.header.head_dim as usize,
                                    page.header.head_dim as usize,
                                ),
                                page.header.n_kv_heads as usize,
                            )
                            .unwrap(),
                        );
                        layer_rope.insert(lid, LayerRopeContract::pure_nope());
                    }
                    MHSP_LAYER_TYPE_GDN => {
                        let gdn_c = page.header.gdn_c().unwrap() as usize;
                        bank_components.push(BankComponent::ConvWindow {
                            width: page.header.gdn_dconv as usize,
                            channels: gdn_c,
                            dtype: DType::F32,
                        });
                        bank_components.push(BankComponent::DeltaState {
                            heads: page.header.gdn_nv as usize,
                            value_width: page.header.gdn_dv as usize,
                            width: page.header.gdn_dk as usize,
                        });
                        bank_components.push(BankComponent::DeltaTape {
                            value_heads: page.header.gdn_nv as usize,
                            key_heads: page.header.gdn_nk as usize,
                            width: page.header.gdn_dk as usize,
                            value_width: page.header.gdn_dv as usize,
                            decay_width: 1,
                            householder_steps: 1,
                        });
                    }
                    _ => {}
                }
            }
            if !page.ple_conv.is_empty() {
                let ple_rows = ((page.header.ple_conv_k - 1) * page.header.ple_ngram) as usize;
                bank_components.push(BankComponent::ConvWindow {
                    width: ple_rows + 1,
                    channels: (page.header.hc * page.header.hidden) as usize,
                    dtype: DType::F32,
                });
                bank_components.push(BankComponent::ConvWindow {
                    width: page.header.ple_ngram as usize,
                    channels: 1,
                    dtype: DType::U32,
                });
            }
            let domains = vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: qsa_components,
                },
                logical_rows: 128,
            }];
            let (store, mut bindings) = open_cpu_store(128, 32, domains, &bank_components);
            let contract = HydrationTargetContract {
                layer_rope,
                bank_components,
                supports_mhsp: true,
                supports_chsp: false,
            };
            let hydrated = store
                .hydrate_mongrelkv(&mut bindings, store.create().unwrap(), &payload, &contract)
                .unwrap();
            let qsa_layer = page
                .layers
                .iter()
                .find(|l| l.row.layer_type == MHSP_LAYER_TYPE_QSA)
                .unwrap();
            let k_ref = dequantize_hybrid_kv_to_f32(
                qsa_layer.k_bytes.as_deref().unwrap(),
                page.header.kv_type.is_q8_0(),
                page.envelope.n_pos,
                page.header.n_kv_heads,
                page.header.head_dim,
                "k",
            )
            .unwrap();
            let v_ref = dequantize_hybrid_kv_to_f32(
                qsa_layer.v_bytes.as_deref().unwrap(),
                page.header.kv_type.is_q8_0(),
                page.envelope.n_pos,
                page.header.n_kv_heads,
                page.header.head_dim,
                "v",
            )
            .unwrap();
            let planes = store.history_planes().unwrap();
            let n_pos = page.envelope.n_pos as u64;
            if codec == KvCodec::Dense {
                let k_got = planes[0]
                    .buffer
                    .slice_leading(0, n_pos)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                let v_got = planes[1]
                    .buffer
                    .slice_leading(0, n_pos)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                assert_eq!(
                    k_got,
                    ref_encode_dense_bytes(&k_ref, dtype),
                    "{rel} K {dtype:?}"
                );
                assert_eq!(
                    v_got,
                    ref_encode_dense_bytes(&v_ref, dtype),
                    "{rel} V {dtype:?}"
                );
            } else {
                let (want_kc, want_kk) = encode_affine_kv_planes(
                    &k_ref,
                    page.envelope.n_pos as usize,
                    page.header.n_kv_heads as usize,
                    page.header.head_dim as usize,
                    8,
                    magnitude_state::AFFINE_GROUP,
                )
                .unwrap();
                let (want_vc, want_vk) = encode_affine_kv_planes(
                    &v_ref,
                    page.envelope.n_pos as usize,
                    page.header.n_kv_heads as usize,
                    page.header.head_dim as usize,
                    4,
                    magnitude_state::AFFINE_GROUP,
                )
                .unwrap();
                assert_eq!(
                    planes[0]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_kc,
                    "{rel} affine K codes"
                );
                assert_eq!(
                    planes[1]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_kk,
                    "{rel} affine K coeffs"
                );
                assert_eq!(
                    planes[2]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_vc,
                    "{rel} affine V codes"
                );
                assert_eq!(
                    planes[3]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_vk,
                    "{rel} affine V coeffs"
                );
            }
            let bank_idx = hydrated.report.hydrated_recurrent_bank.unwrap();
            let gdn_layer = page
                .layers
                .iter()
                .find(|l| l.row.layer_type == MHSP_LAYER_TYPE_GDN)
                .unwrap();
            let want_gdn = ref_encode_dense_bytes(
                gdn_layer.gdn.as_ref().unwrap().state.as_deref().unwrap(),
                DType::F32,
            );
            assert_eq!(
                store.read_recurrent_component_bytes(bank_idx, 1).unwrap(),
                want_gdn,
                "{rel} GDN state"
            );
        }
    }

    for rel in [
        "positive/chsp_v1.chsp",
        "positive/chsp_v2_int8_g32.chsp",
        "positive/chsp_v2_bf16.chsp",
    ] {
        let bytes = std::fs::read(dir.join(rel)).unwrap();
        let page = CascadeStatePage::decode(&bytes).unwrap();
        let payload = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &bytes,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "chsp-parity",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: Some(crc32_ieee(&bytes)),
                expected_sha256: Some(&sha256_hex(&bytes)),
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap();
        for (codec, dtype) in [
            (KvCodec::Dense, DType::F16),
            (KvCodec::Dense, DType::BF16),
            (KvCodec::AffineK8V4, DType::BF16),
        ] {
            let mut attn_components = Vec::new();
            let mut layer_rope = BTreeMap::new();
            for a in 0..page.header.n_attn {
                attn_components.push(
                    ComponentDescriptor::new(
                        LayerRef::Target(a),
                        codec.spec(
                            dtype,
                            page.header.head_dim as usize,
                            page.header.head_dim as usize,
                        ),
                        page.header.n_kv_heads as usize,
                    )
                    .unwrap(),
                );
                layer_rope.insert(a, LayerRopeContract::pure_nope());
            }
            let conv_dim = page.header.conv_dim().unwrap() as usize;
            let mut bank_components = Vec::new();
            for _ in 0..page.header.n_mamba {
                bank_components.push(BankComponent::ConvWindow {
                    width: page.header.ssm_conv_kernel as usize,
                    channels: conv_dim,
                    dtype: DType::F32,
                });
                bank_components.push(BankComponent::SsmState {
                    heads: page.header.ssm_n_heads as usize,
                    head_width: page.header.ssm_head_dim as usize,
                    state_width: page.header.ssm_state_size as usize,
                });
                bank_components.push(BankComponent::SsmTape {
                    heads: page.header.ssm_n_heads as usize,
                    head_width: page.header.ssm_head_dim as usize,
                    groups: page.header.ssm_n_groups as usize,
                    state_width: page.header.ssm_state_size as usize,
                });
            }
            let domains = vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: attn_components,
                },
                logical_rows: 128,
            }];
            let (store, mut bindings) = open_cpu_store(128, 32, domains, &bank_components);
            let contract = HydrationTargetContract {
                layer_rope,
                bank_components,
                supports_mhsp: false,
                supports_chsp: true,
            };
            let hydrated = store
                .hydrate_mongrelkv(&mut bindings, store.create().unwrap(), &payload, &contract)
                .unwrap();
            let k_ref = dequantize_hybrid_kv_to_f32(
                &page.attn_layers[0].k_bytes,
                page.header.kv_type.is_q8_0(),
                page.envelope.n_pos,
                page.header.n_kv_heads,
                page.header.head_dim,
                "k",
            )
            .unwrap();
            let v_ref = dequantize_hybrid_kv_to_f32(
                &page.attn_layers[0].v_bytes,
                page.header.kv_type.is_q8_0(),
                page.envelope.n_pos,
                page.header.n_kv_heads,
                page.header.head_dim,
                "v",
            )
            .unwrap();
            let planes = store.history_planes().unwrap();
            let n_pos = page.envelope.n_pos as u64;
            if codec == KvCodec::Dense {
                assert_eq!(
                    planes[0]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    ref_encode_dense_bytes(&k_ref, dtype),
                    "{rel} K {dtype:?}"
                );
                assert_eq!(
                    planes[1]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    ref_encode_dense_bytes(&v_ref, dtype),
                    "{rel} V {dtype:?}"
                );
            } else {
                let (want_kc, want_kk) = encode_affine_kv_planes(
                    &k_ref,
                    page.envelope.n_pos as usize,
                    page.header.n_kv_heads as usize,
                    page.header.head_dim as usize,
                    8,
                    magnitude_state::AFFINE_GROUP,
                )
                .unwrap();
                let (want_vc, want_vk) = encode_affine_kv_planes(
                    &v_ref,
                    page.envelope.n_pos as usize,
                    page.header.n_kv_heads as usize,
                    page.header.head_dim as usize,
                    4,
                    magnitude_state::AFFINE_GROUP,
                )
                .unwrap();
                assert_eq!(
                    planes[0]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_kc,
                    "{rel} affine K codes"
                );
                assert_eq!(
                    planes[1]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_kk,
                    "{rel} affine K coeffs"
                );
                assert_eq!(
                    planes[2]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_vc,
                    "{rel} affine V codes"
                );
                assert_eq!(
                    planes[3]
                        .buffer
                        .slice_leading(0, n_pos)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_vk,
                    "{rel} affine V coeffs"
                );
            }
            let bank_idx = hydrated.report.hydrated_recurrent_bank.unwrap();
            let want_ssm = ref_encode_dense_bytes(&page.mamba_layers[0].ssm_state, DType::F32);
            assert_eq!(
                store.read_recurrent_component_bytes(bank_idx, 1).unwrap(),
                want_ssm,
                "{rel} SSM state"
            );
        }
    }

    // 5. Synthetic Q8_0 MHSP & Q8_0 CHSP bit-exact parity across Dense (F32/BF16/F16) & AffineK8V4.
    {
        let n_pos = 16u32;
        let kv_heads = 2u32;
        let hd = 64u32;
        let kv_el = (n_pos * kv_heads * hd) as usize;
        let k_q8 =
            mongrelkv::quantize_f32_to_q8_0_bytes(&synth_f32_vec(910, kv_el, 2.5), "k").unwrap();
        let v_q8 =
            mongrelkv::quantize_f32_to_q8_0_bytes(&synth_f32_vec(911, kv_el, 2.5), "v").unwrap();
        let k_ref = dequantize_hybrid_kv_to_f32(&k_q8, true, n_pos, kv_heads, hd, "k").unwrap();
        let v_ref = dequantize_hybrid_kv_to_f32(&v_q8, true, n_pos, kv_heads, hd, "v").unwrap();

        // Synthetic Q8_0 CHSP v2 (Int8Group32 recurrent)
        let (m_heads, m_hd, m_groups, m_ss, m_ck) = (2u32, 32u32, 1u32, 16u32, 4u32);
        let m_conv_dim = m_heads * m_hd + 2 * m_groups * m_ss;
        let chsp_q8 = CascadeStatePage {
            envelope: mongrelkv::HybridEnvelope::new_with_quant(
                mongrelkv::HybridFamily::Cascade,
                n_pos,
                64,
                [1; 32],
                [2; 32],
                [3; 32],
                [4; 32],
                mongrelkv::HybridRecurrentQuant::Int8Group32,
            ),
            header: mongrelkv::CascadeHeader {
                hidden: 64,
                n_mamba: 1,
                n_attn: 1,
                n_heads: 2,
                n_kv_heads: kv_heads,
                head_dim: hd,
                rope_dim: 0,
                ssm_conv_kernel: m_ck,
                ssm_inner_size: m_heads * m_hd,
                ssm_n_groups: m_groups,
                ssm_state_size: m_ss,
                ssm_n_heads: m_heads,
                ssm_head_dim: m_hd,
                kv_type: mongrelkv::CascadeKvType::Q8_0,
                last_hidden_valid: 1,
                position_contract: b"nope_mamba2".to_vec(),
                layer_pattern: b"M*".to_vec(),
            },
            mamba_layers: vec![mongrelkv::CascadeMambaLayer {
                conv_state: synth_f32_vec(912, ((m_ck - 1) * m_conv_dim) as usize, 1.5),
                ssm_state: synth_f32_vec(913, (m_heads * m_hd * m_ss) as usize, 1.5),
            }],
            attn_layers: vec![mongrelkv::CascadeAttnLayer {
                k_bytes: k_q8.clone(),
                v_bytes: v_q8.clone(),
            }],
            last_hidden: synth_f32_vec(914, 64, 1.0),
        };
        let chsp_blob = chsp_q8
            .encode_with_quant(mongrelkv::HybridRecurrentQuant::Int8Group32)
            .unwrap();
        let chsp_ref = CascadeStatePage::decode(&chsp_blob).unwrap();
        let chsp_payload = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &chsp_blob,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "q8-chsp",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap();

        for (codec, dtype) in [
            (KvCodec::Dense, DType::F32),
            (KvCodec::Dense, DType::BF16),
            (KvCodec::Dense, DType::F16),
            (KvCodec::AffineK8V4, DType::F16),
        ] {
            let attn = vec![
                ComponentDescriptor::new(
                    LayerRef::Target(0),
                    codec.spec(dtype, hd as usize, hd as usize),
                    kv_heads as usize,
                )
                .unwrap(),
            ];
            let banks = vec![
                BankComponent::ConvWindow {
                    width: m_ck as usize,
                    channels: m_conv_dim as usize,
                    dtype: DType::F32,
                },
                BankComponent::SsmState {
                    heads: m_heads as usize,
                    head_width: m_hd as usize,
                    state_width: m_ss as usize,
                },
                BankComponent::SsmTape {
                    heads: m_heads as usize,
                    head_width: m_hd as usize,
                    groups: m_groups as usize,
                    state_width: m_ss as usize,
                },
            ];
            let (store, mut bindings) = open_cpu_store(
                64,
                32,
                vec![HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token { components: attn },
                    logical_rows: 64,
                }],
                &banks,
            );
            let contract = HydrationTargetContract {
                layer_rope: BTreeMap::from([(0, LayerRopeContract::pure_nope())]),
                bank_components: banks,
                supports_mhsp: false,
                supports_chsp: true,
            };
            let hydrated = store
                .hydrate_mongrelkv(
                    &mut bindings,
                    store.create().unwrap(),
                    &chsp_payload,
                    &contract,
                )
                .unwrap();
            let planes = store.history_planes().unwrap();
            let n_pos_u64 = n_pos as u64;
            if codec == KvCodec::Dense {
                assert_eq!(
                    planes[0]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    ref_encode_dense_bytes(&k_ref, dtype),
                    "Q8_0 CHSP K {dtype:?}"
                );
                assert_eq!(
                    planes[1]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    ref_encode_dense_bytes(&v_ref, dtype),
                    "Q8_0 CHSP V {dtype:?}"
                );
            } else {
                let (want_kc, want_kk) = encode_affine_kv_planes(
                    &k_ref,
                    n_pos as usize,
                    kv_heads as usize,
                    hd as usize,
                    8,
                    magnitude_state::AFFINE_GROUP,
                )
                .unwrap();
                let (want_vc, want_vk) = encode_affine_kv_planes(
                    &v_ref,
                    n_pos as usize,
                    kv_heads as usize,
                    hd as usize,
                    4,
                    magnitude_state::AFFINE_GROUP,
                )
                .unwrap();
                assert_eq!(
                    planes[0]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_kc
                );
                assert_eq!(
                    planes[1]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_kk
                );
                assert_eq!(
                    planes[2]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_vc
                );
                assert_eq!(
                    planes[3]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_vk
                );
            }
            let bank_idx = hydrated.report.hydrated_recurrent_bank.unwrap();
            assert_eq!(
                store.read_recurrent_component_bytes(bank_idx, 1).unwrap(),
                ref_encode_dense_bytes(&chsp_ref.mamba_layers[0].ssm_state, DType::F32),
                "Q8_0 CHSP v2 SSM state"
            );
        }

        // Synthetic Q8_0 MHSP v2 (BF16 recurrent)
        let (g_nk, g_nv, g_dk, g_dv, g_dc) = (2u32, 2u32, 32u32, 32u32, 4u32);
        let g_c = 2 * g_nk * g_dk + g_nv * g_dv;
        let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
        let tok_sha = mongrelkv::sha256_bytes(
            &tok_hist
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let mhsp_q8 = Qwen4StatePage {
            envelope: mongrelkv::HybridEnvelope::new_with_quant(
                mongrelkv::HybridFamily::Qwen4,
                n_pos,
                64,
                [1; 32],
                [2; 32],
                [3; 32],
                tok_sha,
                mongrelkv::HybridRecurrentQuant::Bf16,
            ),
            header: mongrelkv::Qwen4Header {
                hidden: 64,
                n_layers: 2,
                n_qsa: 1,
                n_gdn: 1,
                n_kv_heads: kv_heads,
                head_dim: hd,
                idx_hd: 0,
                idx_kpool: 0,
                ple_index: 0,
                hc: 0,
                gdn_nk: g_nk,
                gdn_nv: g_nv,
                gdn_dk: g_dk,
                gdn_dv: g_dv,
                gdn_dconv: g_dc,
                ple_conv_k: 1,
                ple_ngram: 1,
                vocab: 128,
                kv_type: mongrelkv::Qwen4KvType::Q8_0,
                has_mtp: 0,
                enable_thinking: 0,
                reserved: 0,
            },
            layers: vec![
                mongrelkv::Qwen4LayerState {
                    row: mongrelkv::Qwen4LayerRow {
                        layer_id: 0,
                        layer_type: MHSP_LAYER_TYPE_GDN,
                        presence: mongrelkv::MHSP_PRESENCE_CONV | mongrelkv::MHSP_PRESENCE_GDN,
                        pool_stride: 1,
                        n_pool: n_pos,
                        reserved: 0,
                    },
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(mongrelkv::Qwen4GdnState {
                        conv_state: Some(synth_f32_vec(920, ((g_dc - 1) * g_c) as usize, 1.5)),
                        state: Some(synth_f32_vec(921, (g_nv * g_dv * g_dk) as usize, 1.5)),
                    }),
                },
                mongrelkv::Qwen4LayerState {
                    row: mongrelkv::Qwen4LayerRow {
                        layer_id: 1,
                        layer_type: MHSP_LAYER_TYPE_QSA,
                        presence: mongrelkv::MHSP_PRESENCE_KV,
                        pool_stride: 1,
                        n_pool: n_pos,
                        reserved: 0,
                    },
                    k_bytes: Some(k_q8),
                    v_bytes: Some(v_q8),
                    indexer: None,
                    gdn: None,
                },
            ],
            ple_conv: Vec::new(),
            tok_hist,
            last_h_nextn: Vec::new(),
        };
        let mhsp_blob = mhsp_q8
            .encode_with_quant(mongrelkv::HybridRecurrentQuant::Bf16)
            .unwrap();
        let mhsp_ref = Qwen4StatePage::decode(&mhsp_blob).unwrap();
        let mhsp_payload = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &mhsp_blob,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "q8-mhsp",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap();
        for (codec, dtype) in [
            (KvCodec::Dense, DType::BF16),
            (KvCodec::Dense, DType::F16),
            (KvCodec::AffineK8V4, DType::BF16),
        ] {
            let qsa = vec![
                ComponentDescriptor::new(
                    LayerRef::Target(1),
                    codec.spec(dtype, hd as usize, hd as usize),
                    kv_heads as usize,
                )
                .unwrap(),
            ];
            let banks = vec![
                BankComponent::ConvWindow {
                    width: g_dc as usize,
                    channels: g_c as usize,
                    dtype: DType::F32,
                },
                BankComponent::DeltaState {
                    heads: g_nv as usize,
                    value_width: g_dv as usize,
                    width: g_dk as usize,
                },
                BankComponent::DeltaTape {
                    value_heads: g_nv as usize,
                    key_heads: g_nk as usize,
                    width: g_dk as usize,
                    value_width: g_dv as usize,
                    decay_width: 1,
                    householder_steps: 1,
                },
            ];
            let (store, mut bindings) = open_cpu_store(
                64,
                32,
                vec![HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token { components: qsa },
                    logical_rows: 64,
                }],
                &banks,
            );
            let contract = HydrationTargetContract {
                layer_rope: BTreeMap::from([(1, LayerRopeContract::pure_nope())]),
                bank_components: banks,
                supports_mhsp: true,
                supports_chsp: false,
            };
            let hydrated = store
                .hydrate_mongrelkv(
                    &mut bindings,
                    store.create().unwrap(),
                    &mhsp_payload,
                    &contract,
                )
                .unwrap();
            let planes = store.history_planes().unwrap();
            let n_pos_u64 = n_pos as u64;
            if codec == KvCodec::Dense {
                assert_eq!(
                    planes[0]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    ref_encode_dense_bytes(&k_ref, dtype),
                    "Q8_0 MHSP K {dtype:?}"
                );
                assert_eq!(
                    planes[1]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    ref_encode_dense_bytes(&v_ref, dtype),
                    "Q8_0 MHSP V {dtype:?}"
                );
            } else {
                let (want_kc, want_kk) = encode_affine_kv_planes(
                    &k_ref,
                    n_pos as usize,
                    kv_heads as usize,
                    hd as usize,
                    8,
                    magnitude_state::AFFINE_GROUP,
                )
                .unwrap();
                let (want_vc, want_vk) = encode_affine_kv_planes(
                    &v_ref,
                    n_pos as usize,
                    kv_heads as usize,
                    hd as usize,
                    4,
                    magnitude_state::AFFINE_GROUP,
                )
                .unwrap();
                assert_eq!(
                    planes[0]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_kc
                );
                assert_eq!(
                    planes[1]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_kk
                );
                assert_eq!(
                    planes[2]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_vc
                );
                assert_eq!(
                    planes[3]
                        .buffer
                        .slice_leading(0, n_pos_u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                    want_vk
                );
            }
            let bank_idx = hydrated.report.hydrated_recurrent_bank.unwrap();
            assert_eq!(
                store.read_recurrent_component_bytes(bank_idx, 1).unwrap(),
                ref_encode_dense_bytes(
                    mhsp_ref.layers[0]
                        .gdn
                        .as_ref()
                        .unwrap()
                        .state
                        .as_deref()
                        .unwrap(),
                    DType::F32
                ),
                "Q8_0 MHSP v2 GDN state"
            );
        }
    }

    // 6. Forged `VerifiedMongrelKvPayload` (bypassing `load_and_verify_page`) with non-finite
    //    BF16 / Int8 -128 sentinel / tampered `pinned_sha256` MUST fail closed atomically.
    {
        let mut good_bf16 = build_synthetic_mkkv(&[KvQuantKind::Bf16; 4], false, 8, 2.0);
        // Corrupt the first BF16 element in the first layer's K data to qNaN (0x7FC0).
        let payload_offset = mongrelkv::MKKV_HEADER_BYTES + 4 * mongrelkv::MKKV_V1_LAYER_DESC_BYTES;
        good_bf16[payload_offset..payload_offset + 2].copy_from_slice(&0x7FC0u16.to_le_bytes());

        let forged_nan = VerifiedMongrelKvPayload {
            format_tag: FORMAT_TAG_MKKV,
            page_bytes: good_bf16.clone().into(),
            n_tokens: 8,
            pos_offset: 0,
            captured_token_origin: 0,
            pinned_crc32: crc32_ieee(&good_bf16),
            pinned_sha256: sha256_hex(&good_bf16),
            isolation_salt: "mongrelkv:forged".into(),
            allow_sparse_swa_compaction: true,
        };
        let (store, mut bindings, contract) = bolt_e4b_store_sized(KvCodec::Dense, DType::BF16, 64);
        assert!(
            matches!(
                store.hydrate_mongrelkv(
                    &mut bindings,
                    store.create().unwrap(),
                    &forged_nan,
                    &contract
                ),
                Err(MongrelKvError::Validation(_))
            ),
            "forged payload with NaN BF16 must fail closed during direct staging"
        );

        // Same forged payload with wrong `pinned_sha256` (simulating CRC32 collision) MUST return
        // `MongrelKvError::Security` (not `Validation`) even on structurally valid or invalid blobs.
        let mut sha_tamper_valid = forged_nan.clone();
        sha_tamper_valid.pinned_sha256 = "0".repeat(64);
        assert!(
            matches!(
                store.hydrate_mongrelkv(
                    &mut bindings,
                    store.create().unwrap(),
                    &sha_tamper_valid,
                    &contract
                ),
                Err(MongrelKvError::Security(_))
            ),
            "SHA-256 mismatch with matching CRC32 must return Security"
        );
        let bad_bytes = b"MKKV\xFF\xFF\xFF\xFFcorrupt".to_vec();
        let sha_tamper_corrupt = VerifiedMongrelKvPayload {
            format_tag: FORMAT_TAG_MKKV,
            pinned_crc32: crc32_ieee(&bad_bytes),
            pinned_sha256: "f".repeat(64),
            page_bytes: bad_bytes.into(),
            n_tokens: 8,
            pos_offset: 0,
            captured_token_origin: 0,
            isolation_salt: "mongrelkv:forged".into(),
            allow_sparse_swa_compaction: true,
        };
        assert!(
            matches!(
                store.hydrate_mongrelkv(
                    &mut bindings,
                    store.create().unwrap(),
                    &sha_tamper_corrupt,
                    &contract
                ),
                Err(MongrelKvError::Security(_))
            ),
            "SHA-256 mismatch on corrupt payload with matching CRC32 must still return Security"
        );

        // Forged Int8Group32 `-128` sentinel must also fail closed in `hydrate_mongrelkv`.
        let mut bad_i8 = build_synthetic_mkkv(&[KvQuantKind::Int8Group32; 4], true, 8, 2.0);
        let v2_off = mongrelkv::MKKV_HEADER_BYTES + 4 * mongrelkv::MKKV_V2_LAYER_DESC_BYTES;
        bad_i8[v2_off] = 0x80u8; // -128i8 reserved sentinel
        let forged_i8 = VerifiedMongrelKvPayload {
            format_tag: FORMAT_TAG_MKKV,
            pinned_crc32: crc32_ieee(&bad_i8),
            pinned_sha256: sha256_hex(&bad_i8),
            page_bytes: bad_i8.into(),
            n_tokens: 8,
            pos_offset: 0,
            captured_token_origin: 0,
            isolation_salt: "mongrelkv:forged-i8".into(),
            allow_sparse_swa_compaction: true,
        };
        assert!(
            matches!(
                store.hydrate_mongrelkv(
                    &mut bindings,
                    store.create().unwrap(),
                    &forged_i8,
                    &contract
                ),
                Err(MongrelKvError::Validation(_))
            ),
            "forged payload with Int8 -128 sentinel must fail closed during direct staging"
        );
    }
}

#[test]
#[ignore = "timing benchmark; run explicitly with --ignored --nocapture"]
fn bench_magnitude_mongrelkv_load_and_hydrate_timing() {
    use std::time::Instant;

    let mut cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;

    let n_tokens = 2048u32;
    let context = (n_tokens as usize) + 64;
    let blob_bf16 = build_synthetic_mkkv(&[KvQuantKind::Bf16; 4], false, n_tokens, 3.0);
    let blob_mixed = build_synthetic_mkkv(
        &[
            KvQuantKind::Int4Group32,
            KvQuantKind::Int4Group32,
            KvQuantKind::Int4Group32,
            KvQuantKind::Int8Group32,
        ],
        true,
        n_tokens,
        3.0,
    );
    let crc_bf16 = crc32_ieee(&blob_bf16);
    let sha_bf16 = sha256_hex(&blob_bf16);
    let crc_mixed = crc32_ieee(&blob_mixed);
    let sha_mixed = sha256_hex(&blob_mixed);

    let (store_bf16, mut bind_bf16, contract) =
        bolt_e4b_store_sized(KvCodec::Dense, DType::BF16, context);
    let (store_aff, mut bind_aff, contract_aff) =
        bolt_e4b_store_sized(KvCodec::AffineK8V4, DType::BF16, context);

    let load_bf16 = || {
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &blob_bf16,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "bench",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: Some(crc_bf16),
                expected_sha256: Some(&sha_bf16),
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap()
    };
    let load_mixed = |pos_offset| {
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &blob_mixed,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "bench",
                pos_offset,
                captured_token_origin: Some(0),
                expected_crc32: Some(crc_mixed),
                expected_sha256: Some(&sha_mixed),
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap()
    };

    // Warmup
    let p_bf16 = load_bf16();
    let p_mixed = load_mixed(0);
    let p_rebase = load_mixed(64);
    let _ = store_bf16
        .hydrate_mongrelkv(
            &mut bind_bf16,
            store_bf16.create().unwrap(),
            &p_bf16,
            &contract,
        )
        .unwrap();
    let _ = store_aff
        .hydrate_mongrelkv(
            &mut bind_aff,
            store_aff.create().unwrap(),
            &p_mixed,
            &contract_aff,
        )
        .unwrap();

    let iters = 3usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = load_bf16();
    }
    let load_bf16_ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        let _ = load_mixed(0);
    }
    let load_mixed_ms = t1.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t2 = Instant::now();
    for _ in 0..iters {
        let _ = store_bf16
            .hydrate_mongrelkv(
                &mut bind_bf16,
                store_bf16.create().unwrap(),
                &p_bf16,
                &contract,
            )
            .unwrap();
    }
    let hydrate_bf16_ms = t2.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t3 = Instant::now();
    for _ in 0..iters {
        let _ = store_bf16
            .hydrate_mongrelkv(
                &mut bind_bf16,
                store_bf16.create().unwrap(),
                &p_mixed,
                &contract,
            )
            .unwrap();
    }
    let hydrate_mixed_bf16_ms = t3.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let t4 = Instant::now();
    for _ in 0..iters {
        let _ = store_aff
            .hydrate_mongrelkv(
                &mut bind_aff,
                store_aff.create().unwrap(),
                &p_mixed,
                &contract_aff,
            )
            .unwrap();
    }
    let hydrate_mixed_affine_ms = t4.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    // Prepare 64-token base state for RoPE rebase timing.
    let mut rebase_ms_total = 0.0f64;
    for _ in 0..iters {
        let base = store_aff.create().unwrap();
        let adv = OwnedStateAdvance::begin(base, 64).ok().unwrap();
        let OwnedAdvanceResolution::Committed(base) = adv.commit_all().ok().unwrap() else {
            panic!("expected committed");
        };
        let ts = Instant::now();
        let _ = store_aff
            .hydrate_mongrelkv(&mut bind_aff, base, &p_rebase, &contract_aff)
            .unwrap();
        rebase_ms_total += ts.elapsed().as_secs_f64() * 1e3;
    }
    let hydrate_mixed_rebase_affine_ms = rebase_ms_total / (iters as f64);

    eprintln!(
        "[MAGNITUDE TIMING 2048tok 4L] load_bf16={load_bf16_ms:.2}ms load_mixed={load_mixed_ms:.2}ms hydrate_bf16->bf16={hydrate_bf16_ms:.2}ms hydrate_mixed->bf16={hydrate_mixed_bf16_ms:.2}ms hydrate_mixed->affine={hydrate_mixed_affine_ms:.2}ms hydrate_mixed_rebase->affine={hydrate_mixed_rebase_affine_ms:.2}ms"
    );

    // Hybrid CHSP v1 (8 Mamba + 4 Attn @ 512 tok, F16 KV -> Dense F16 + F32 SSM) &
    // MHSP v2 (8 GDN + 4 QSA @ 512 tok, Q8_0 KV -> AffineK8V4 + F32 GDN).
    let n_pos = 512u32;
    let h_kv_heads = 2u32;
    let h_head_dim = 128u32;
    let kv_el = (n_pos * h_kv_heads * h_head_dim) as usize;
    let k_f16 = mongrelkv::quantize_f32_to_f16_bytes(&synth_f32_vec(501, kv_el, 2.0), "k").unwrap();
    let v_f16 = mongrelkv::quantize_f32_to_f16_bytes(&synth_f32_vec(502, kv_el, 2.0), "v").unwrap();
    let k_q8 = mongrelkv::quantize_f32_to_q8_0_bytes(&synth_f32_vec(503, kv_el, 2.0), "k").unwrap();
    let v_q8 = mongrelkv::quantize_f32_to_q8_0_bytes(&synth_f32_vec(504, kv_el, 2.0), "v").unwrap();

    // CHSP v1 (8 Mamba, 4 Attn)
    let (m_heads, m_hd, m_groups, m_ss, m_ck) = (16u32, 64u32, 4u32, 64u32, 4u32);
    let m_conv_dim = m_heads * m_hd + 2 * m_groups * m_ss;
    let chsp_page = CascadeStatePage {
        envelope: mongrelkv::HybridEnvelope::new_with_quant(
            mongrelkv::HybridFamily::Cascade,
            n_pos,
            1024,
            [1; 32],
            [2; 32],
            [3; 32],
            [4; 32],
            mongrelkv::HybridRecurrentQuant::Fp32,
        ),
        header: mongrelkv::CascadeHeader {
            hidden: 256,
            n_mamba: 8,
            n_attn: 4,
            n_heads: 4,
            n_kv_heads: h_kv_heads,
            head_dim: h_head_dim,
            rope_dim: 0,
            ssm_conv_kernel: m_ck,
            ssm_inner_size: m_heads * m_hd,
            ssm_n_groups: m_groups,
            ssm_state_size: m_ss,
            ssm_n_heads: m_heads,
            ssm_head_dim: m_hd,
            kv_type: mongrelkv::CascadeKvType::F16,
            last_hidden_valid: 1,
            position_contract: b"nope_mamba2".to_vec(),
            layer_pattern: b"MMMMMMMM****".to_vec(),
        },
        mamba_layers: (0..8)
            .map(|i| mongrelkv::CascadeMambaLayer {
                conv_state: synth_f32_vec(600 + i, ((m_ck - 1) * m_conv_dim) as usize, 1.0),
                ssm_state: synth_f32_vec(700 + i, (m_heads * m_hd * m_ss) as usize, 1.0),
            })
            .collect(),
        attn_layers: (0..4)
            .map(|_| mongrelkv::CascadeAttnLayer {
                k_bytes: k_f16.clone(),
                v_bytes: v_f16.clone(),
            })
            .collect(),
        last_hidden: vec![0.0; 256],
    };
    let chsp_blob = chsp_page.encode().unwrap();
    let chsp_crc = crc32_ieee(&chsp_blob);
    let chsp_sha = sha256_hex(&chsp_blob);
    let chsp_attn: Vec<_> = (0..4u32)
        .map(|a| {
            ComponentDescriptor::new(
                LayerRef::Target(a),
                CodecSpec::dense(DType::F16, h_head_dim as usize, h_head_dim as usize),
                h_kv_heads as usize,
            )
            .unwrap()
        })
        .collect();
    let mut chsp_banks = Vec::new();
    for _ in 0..8 {
        chsp_banks.push(BankComponent::ConvWindow {
            width: m_ck as usize,
            channels: m_conv_dim as usize,
            dtype: DType::F32,
        });
        chsp_banks.push(BankComponent::SsmState {
            heads: m_heads as usize,
            head_width: m_hd as usize,
            state_width: m_ss as usize,
        });
        chsp_banks.push(BankComponent::SsmTape {
            heads: m_heads as usize,
            head_width: m_hd as usize,
            groups: m_groups as usize,
            state_width: m_ss as usize,
        });
    }
    let (chsp_store, mut chsp_bind) = open_cpu_store(
        1024,
        64,
        vec![HistoryDomainPlan {
            layout: HistoryDomainLayout::Token {
                components: chsp_attn,
            },
            logical_rows: 1024,
        }],
        &chsp_banks,
    );
    let chsp_contract = HydrationTargetContract {
        layer_rope: (0..4u32)
            .map(|a| (a, LayerRopeContract::pure_nope()))
            .collect(),
        bank_components: chsp_banks,
        supports_mhsp: false,
        supports_chsp: true,
    };
    let load_chsp = || {
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &chsp_blob,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "bench-chsp",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: Some(chsp_crc),
                expected_sha256: Some(&chsp_sha),
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap()
    };
    let p_chsp = load_chsp();
    let _ = chsp_store
        .hydrate_mongrelkv(
            &mut chsp_bind,
            chsp_store.create().unwrap(),
            &p_chsp,
            &chsp_contract,
        )
        .unwrap();

    let tc0 = Instant::now();
    for _ in 0..iters {
        let _ = load_chsp();
    }
    let load_chsp_ms = tc0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let tc1 = Instant::now();
    for _ in 0..iters {
        let _ = chsp_store
            .hydrate_mongrelkv(
                &mut chsp_bind,
                chsp_store.create().unwrap(),
                &p_chsp,
                &chsp_contract,
            )
            .unwrap();
    }
    let hydrate_chsp_ms = tc1.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    // MHSP v2 Int8Group32 (8 GDN, 4 QSA, Q8_0 KV -> AffineK8V4)
    let (g_nk, g_nv, g_dk, g_dv, g_dc) = (4u32, 8u32, 64u32, 64u32, 4u32);
    let g_c = 2 * g_nk * g_dk + g_nv * g_dv;
    let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
    let tok_sha = mongrelkv::sha256_bytes(
        &tok_hist
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let mut mhsp_layers = Vec::new();
    for i in 0..8u16 {
        mhsp_layers.push(mongrelkv::Qwen4LayerState {
            row: mongrelkv::Qwen4LayerRow {
                layer_id: i,
                layer_type: MHSP_LAYER_TYPE_GDN,
                presence: mongrelkv::MHSP_PRESENCE_CONV | mongrelkv::MHSP_PRESENCE_GDN,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            },
            k_bytes: None,
            v_bytes: None,
            indexer: None,
            gdn: Some(mongrelkv::Qwen4GdnState {
                conv_state: Some(synth_f32_vec(
                    800 + i as u64,
                    ((g_dc - 1) * g_c) as usize,
                    1.0,
                )),
                state: Some(synth_f32_vec(
                    900 + i as u64,
                    (g_nv * g_dv * g_dk) as usize,
                    1.0,
                )),
            }),
        });
    }
    for i in 0..4u16 {
        mhsp_layers.push(mongrelkv::Qwen4LayerState {
            row: mongrelkv::Qwen4LayerRow {
                layer_id: 8 + i,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: mongrelkv::MHSP_PRESENCE_KV,
                pool_stride: 1,
                n_pool: n_pos,
                reserved: 0,
            },
            k_bytes: Some(k_q8.clone()),
            v_bytes: Some(v_q8.clone()),
            indexer: None,
            gdn: None,
        });
    }
    let mhsp_page = Qwen4StatePage {
        envelope: mongrelkv::HybridEnvelope::new_with_quant(
            mongrelkv::HybridFamily::Qwen4,
            n_pos,
            1024,
            [1; 32],
            [2; 32],
            [3; 32],
            tok_sha,
            mongrelkv::HybridRecurrentQuant::Int8Group32,
        ),
        header: mongrelkv::Qwen4Header {
            hidden: 256,
            n_layers: 12,
            n_qsa: 4,
            n_gdn: 8,
            n_kv_heads: h_kv_heads,
            head_dim: h_head_dim,
            idx_hd: 0,
            idx_kpool: 0,
            ple_index: 0,
            hc: 0,
            gdn_nk: g_nk,
            gdn_nv: g_nv,
            gdn_dk: g_dk,
            gdn_dv: g_dv,
            gdn_dconv: g_dc,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 2048,
            kv_type: mongrelkv::Qwen4KvType::Q8_0,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        },
        layers: mhsp_layers,
        ple_conv: Vec::new(),
        tok_hist,
        last_h_nextn: Vec::new(),
    };
    let mhsp_blob = mhsp_page
        .encode_with_quant(mongrelkv::HybridRecurrentQuant::Int8Group32)
        .unwrap();
    let mhsp_crc = crc32_ieee(&mhsp_blob);
    let mhsp_sha = sha256_hex(&mhsp_blob);
    let mhsp_qsa: Vec<_> = (8..12u32)
        .map(|lid| {
            ComponentDescriptor::new(
                LayerRef::Target(lid),
                KvCodec::AffineK8V4.spec(DType::BF16, h_head_dim as usize, h_head_dim as usize),
                h_kv_heads as usize,
            )
            .unwrap()
        })
        .collect();
    let mut mhsp_banks = Vec::new();
    for _ in 0..8 {
        mhsp_banks.push(BankComponent::ConvWindow {
            width: g_dc as usize,
            channels: g_c as usize,
            dtype: DType::F32,
        });
        mhsp_banks.push(BankComponent::DeltaState {
            heads: g_nv as usize,
            value_width: g_dv as usize,
            width: g_dk as usize,
        });
        mhsp_banks.push(BankComponent::DeltaTape {
            value_heads: g_nv as usize,
            key_heads: g_nk as usize,
            width: g_dk as usize,
            value_width: g_dv as usize,
            decay_width: 1,
            householder_steps: 1,
        });
    }
    let (mhsp_store, mut mhsp_bind) = open_cpu_store(
        1024,
        64,
        vec![HistoryDomainPlan {
            layout: HistoryDomainLayout::Token {
                components: mhsp_qsa,
            },
            logical_rows: 1024,
        }],
        &mhsp_banks,
    );
    let mhsp_contract = HydrationTargetContract {
        layer_rope: (8..12u32)
            .map(|lid| (lid, LayerRopeContract::pure_nope()))
            .collect(),
        bank_components: mhsp_banks,
        supports_mhsp: true,
        supports_chsp: false,
    };
    let load_mhsp = || {
        load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &mhsp_blob,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "bench-mhsp",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: Some(mhsp_crc),
                expected_sha256: Some(&mhsp_sha),
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .unwrap()
    };
    let p_mhsp = load_mhsp();
    let _ = mhsp_store
        .hydrate_mongrelkv(
            &mut mhsp_bind,
            mhsp_store.create().unwrap(),
            &p_mhsp,
            &mhsp_contract,
        )
        .unwrap();

    let tm0 = Instant::now();
    for _ in 0..iters {
        let _ = load_mhsp();
    }
    let load_mhsp_ms = tm0.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    let tm1 = Instant::now();
    for _ in 0..iters {
        let _ = mhsp_store
            .hydrate_mongrelkv(
                &mut mhsp_bind,
                mhsp_store.create().unwrap(),
                &p_mhsp,
                &mhsp_contract,
            )
            .unwrap();
    }
    let hydrate_mhsp_ms = tm1.elapsed().as_secs_f64() * 1e3 / (iters as f64);

    eprintln!(
        "[MAGNITUDE TIMING HYBRID 512tok 8R+4A] load_chsp_v1={load_chsp_ms:.2}ms hydrate_chsp_v1->f16={hydrate_chsp_ms:.2}ms load_mhsp_v2={load_mhsp_ms:.2}ms hydrate_mhsp_v2->affine={hydrate_mhsp_ms:.2}ms"
    );
}

#[test]
fn gemma4_30l_60l_e2b_scope8_generic_global_and_fail_closed() {
    fn build_scope8_bf16(
        ver: u16,
        nkv: u16,
        ntok: u32,
        lids: &[u16],
        hd: u16,
        v1_is_glob: u8,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MKKV");
        out.extend_from_slice(&ver.to_le_bytes());
        out.push(8u8);
        out.push(if ver == 1 { 0u8 } else { 0xFFu8 });
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&nkv.to_le_bytes());
        out.extend_from_slice(&ntok.to_le_bytes());
        out.extend_from_slice(&(lids.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let dlen = ntok * u32::from(nkv) * u32::from(hd) * 2;
        for &lid in lids {
            out.extend_from_slice(&lid.to_le_bytes());
            out.extend_from_slice(&hd.to_le_bytes());
            if ver == 1 {
                out.push(v1_is_glob);
                out.push(0u8);
            } else {
                out.push(1u8);
                out.push(0u8);
                out.push(0u8);
                out.push(0u8);
            }
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for _ in 0..(dlen) {
                out.extend_from_slice(&0x3F80u16.to_le_bytes());
            }
        }
        out
    }

    let mut cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;

    // 1. Positive wire parsing + hydration for Gemma 4 30L (2 global / 8 SWA), 60L (4/16), E2B (1/4)
    for (n_layers, global_lids, global_nkv, swa_nkv, ver) in [
        (30u16, vec![5u16, 11, 17, 23, 29], 2usize, 8usize, 2u16),
        (
            60u16,
            vec![5u16, 11, 17, 23, 29, 35, 41, 47, 53, 59],
            4usize,
            16usize,
            1u16,
        ),
        (15u16, vec![4u16, 9, 14], 1usize, 4usize, 2u16),
    ] {
        let wire = build_scope8_bf16(ver, global_nkv as u16, 4, &global_lids, 512, 1);
        let verified = load_and_verify_page(
            &cfg,
            &PageLoadRequest {
                source: PageSourceInput::InlineBytes {
                    page_bytes: &wire,
                    manifest_json: None,
                    raw_bytes: None,
                },
                tenant_id: "g4-scope8",
                pos_offset: 0,
                captured_token_origin: None,
                expected_crc32: None,
                expected_sha256: None,
                request_system_prompt_sha256: None,
                request_base_fingerprint: None,
                enable_thinking: false,
            },
        )
        .expect("valid scope_id=8 page must verify");
        assert_eq!(verified.n_tokens, 4);

        let mut global_comps = Vec::new();
        let mut swa_comps = Vec::new();
        let mut layer_rope = BTreeMap::new();
        for lid in 0..n_layers {
            if global_lids.contains(&lid) {
                global_comps.push(
                    ComponentDescriptor::new(
                        LayerRef::Target(u32::from(lid)),
                        KvCodec::Dense.spec(DType::BF16, 512, 512),
                        global_nkv,
                    )
                    .unwrap(),
                );
                layer_rope.insert(u32::from(lid), LayerRopeContract::gemma4_global());
            } else {
                swa_comps.push(
                    ComponentDescriptor::new(
                        LayerRef::Target(u32::from(lid)),
                        KvCodec::Dense.spec(DType::BF16, 64, 64),
                        swa_nkv,
                    )
                    .unwrap(),
                );
                layer_rope.insert(u32::from(lid), LayerRopeContract::pure_nope());
            }
        }
        let (store, mut bindings) = open_cpu_store(
            128,
            16,
            vec![
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Token {
                        components: global_comps,
                    },
                    logical_rows: 128,
                },
                HistoryDomainPlan {
                    layout: HistoryDomainLayout::Window {
                        components: swa_comps,
                        rows: 32,
                    },
                    logical_rows: 128,
                },
            ],
            &[],
        );
        let contract = HydrationTargetContract {
            layer_rope,
            bank_components: Vec::new(),
            supports_mhsp: false,
            supports_chsp: false,
        };
        let seq = store.create().unwrap();
        let hydrated = store
            .hydrate_mongrelkv(&mut bindings, seq, &verified, &contract)
            .expect("scope_id=8 hydration must succeed on Gemma 4 target");
        assert_eq!(hydrated.report.hydrated_layers, global_lids);
        assert_eq!(hydrated.report.new_position, 4);

        // 24L fa_5_11_17_23 page MUST fail closed on 30L and 60L!
        if n_layers >= 30 {
            let mut l24 = Vec::new();
            for lid in [5u16, 11, 17, 23] {
                let data = vec![0x80u8, 0x3Fu8].repeat(4 * global_nkv * 512);
                l24.push(mongrelkv::MkkvLayer {
                    layer_id: lid,
                    head_dim: 512,
                    is_global: true,
                    quant: None,
                    k_data: data.clone(),
                    v_data: data,
                    k_scales_f16: Vec::new(),
                    v_scales_f16: Vec::new(),
                });
            }
            let p24 = mongrelkv::MkkvPage {
                scope: MongrelKvScope::Fa5To23GlobalOnly,
                quant: KvQuantKind::Bf16,
                group_size: 0,
                n_tokens: 4,
                n_kv_heads: global_nkv as u16,
                is_mixed_v2: false,
                layers: l24,
            };
            let w24 = mongrelkv::encode_mkkv_v1_with_options(&p24, false).unwrap();
            let v24 = load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::InlineBytes {
                        page_bytes: &w24,
                        manifest_json: None,
                        raw_bytes: None,
                    },
                    tenant_id: "g4-24l",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            )
            .unwrap();
            let seq2 = store.create().unwrap();
            let err = store.hydrate_mongrelkv(&mut bindings, seq2, &v24, &contract);
            assert!(
                matches!(err, Err(MongrelKvError::UnsupportedArchitecture(_))),
                "24L page must fail closed on {n_layers}L Gemma 4"
            );
        }
    }

    // 2. Negative wire cases for scope_id=8
    for bad in [
        build_scope8_bf16(2, 2, 1, &[11, 5], 64, 1),
        build_scope8_bf16(2, 2, 1, &[5, 5], 64, 1),
        build_scope8_bf16(1, 2, 1, &[5, 11], 64, 0),
        build_scope8_bf16(2, 2, 1, &[], 64, 1),
        build_scope8_bf16(2, 1, 1, &(0u16..65).collect::<Vec<_>>(), 32, 1),
    ] {
        assert!(
            load_and_verify_page(
                &cfg,
                &PageLoadRequest {
                    source: PageSourceInput::InlineBytes {
                        page_bytes: &bad,
                        manifest_json: None,
                        raw_bytes: None,
                    },
                    tenant_id: "g4-bad",
                    pos_offset: 0,
                    captured_token_origin: None,
                    expected_crc32: None,
                    expected_sha256: None,
                    request_system_prompt_sha256: None,
                    request_base_fingerprint: None,
                    enable_thinking: false,
                },
            )
            .is_err(),
            "malformed scope_id=8 wire must fail closed"
        );
    }
}

fn build_scope8_bf16_with_fn<F: Fn(usize, usize, usize, usize) -> (f32, f32)>(
    ver: u16,
    nkv: u16,
    ntok: u32,
    lids: &[u16],
    hd: u16,
    val_fn: F,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"MKKV");
    out.extend_from_slice(&ver.to_le_bytes());
    out.push(8u8);
    out.push(if ver == 1 { 0u8 } else { 0xFFu8 });
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&nkv.to_le_bytes());
    out.extend_from_slice(&ntok.to_le_bytes());
    out.extend_from_slice(&(lids.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    let dlen = ntok * u32::from(nkv) * u32::from(hd) * 2;
    for &lid in lids {
        out.extend_from_slice(&lid.to_le_bytes());
        out.extend_from_slice(&hd.to_le_bytes());
        if ver == 1 {
            out.push(1u8);
            out.push(0u8);
        } else {
            out.push(1u8);
            out.push(0u8);
            out.push(0u8);
            out.push(0u8);
        }
        out.extend_from_slice(&dlen.to_le_bytes());
        out.extend_from_slice(&dlen.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut k_buf = Vec::with_capacity(dlen as usize);
        let mut v_buf = Vec::with_capacity(dlen as usize);
        for t in 0..(ntok as usize) {
            for h in 0..(nkv as usize) {
                for d in 0..(hd as usize) {
                    let (kf, vf) = val_fn(lid as usize, t, h, d);
                    k_buf.extend_from_slice(&((kf.to_bits() >> 16) as u16).to_le_bytes());
                    v_buf.extend_from_slice(&((vf.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
        }
        out.extend_from_slice(&k_buf);
        out.extend_from_slice(&v_buf);
    }
    out
}

#[test]
fn wave2_i4_partial_overlap_slice_injection_preserves_rope_delta_pos_and_fails_closed() {
    let n_layers = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let n_tokens = 8usize;
    let pos_offset = 4u32;
    let captured_origin = 0u32; // delta_pos = +4

    let mut comps = Vec::new();
    let mut layer_rope = BTreeMap::new();
    for lid in 0..n_layers {
        comps.push(
            ComponentDescriptor::new(
                LayerRef::Target(lid as u32),
                KvCodec::Dense.spec(DType::BF16, head_dim, head_dim),
                n_kv_heads,
            )
            .unwrap(),
        );
        layer_rope.insert(
            lid as u32,
            LayerRopeContract {
                style: RopeStyle::NeoX,
                rope_dim: head_dim,
                rope_base: 1_000_000.0,
                freq_scale: 1.0,
                freq_factors: None,
                has_k_norm_after_rope: false,
                ext_factor: 0.0,
            },
        );
    }
    let (store, mut bindings) = open_cpu_store(
        64,
        16,
        vec![HistoryDomainPlan {
            layout: HistoryDomainLayout::Token { components: comps },
            logical_rows: 512,
        }],
        &[],
    );
    let contract = HydrationTargetContract {
        layer_rope,
        bank_components: Vec::new(),
        supports_mhsp: false,
        supports_chsp: false,
    };

    let page_bytes = build_scope8_bf16_with_fn(
        1,
        n_kv_heads as u16,
        n_tokens as u32,
        &[0, 1, 2, 3],
        head_dim as u16,
        |layer_id, t, h, d| {
            let kf = ((layer_id + 1) as f32 * 0.1)
                + ((t + 1) as f32 * 0.05)
                + ((h + 1) as f32 * 0.01)
                + ((d % 7) as f32 * 0.002);
            (kf, -kf * 0.5)
        },
    );
    let mut cfg = MongrelKvConfig::disabled();
    cfg.allow_inline_pages = true;
    let payload = load_and_verify_page(
        &cfg,
        &PageLoadRequest {
            source: PageSourceInput::InlineBytes {
                page_bytes: &page_bytes,
                manifest_json: None,
                raw_bytes: None,
            },
            tenant_id: "i4-partial",
            pos_offset,
            captured_token_origin: Some(captured_origin),
            expected_crc32: None,
            expected_sha256: None,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        },
    )
    .unwrap();

    // Helper to read all committed rows of a given plane for a sequence state.
    let read_plane_bytes = |store: &StateStore, seq: &magnitude_state::SequenceState, layer_id: u32, is_v: bool| {
        let dom = HistoryDomainId(0);
        let planes = store.history_planes().unwrap();
        let target_vec = if is_v {
            magnitude_state::VectorKind::Value
        } else {
            magnitude_state::VectorKind::Key
        };
        let plane = planes
            .iter()
            .find(|p| p.layer == LayerRef::Target(layer_id) && p.vector == target_vec)
            .expect("plane exists");
        let mut out = Vec::new();
        for (start, count) in seq.history_ranges(dom) {
            let chunk = plane
                .buffer
                .slice_leading(start as u64, (start + count) as u64)
                .unwrap()
                .read_to_host()
                .unwrap();
            out.extend_from_slice(&chunk);
        }
        out
    };

    // Reference full hydration starting at base_position = pos_offset (4) -> end = 12.
    let full_base = {
        let adv = OwnedStateAdvance::begin(store.create().unwrap(), pos_offset as usize)
            .ok()
            .unwrap();
        let OwnedAdvanceResolution::Committed(s) = adv.commit_all().ok().unwrap() else {
            panic!("commit prefix");
        };
        s
    };
    let full = store
        .hydrate_mongrelkv(&mut bindings, full_base, &payload, &contract)
        .unwrap();
    assert_eq!(full.state.position(), (pos_offset as usize) + n_tokens);
    assert_eq!(full.report.hydrated_tokens, n_tokens);

    // Partial-overlap hydration: fork full state at interior position 7 (overlaps 3 tokens of the
    // 8-token page!), then slice-inject ONLY the remaining 5 tokens [3..8) with the SAME delta_pos = +4!
    let cp_full = full.state.checkpoint();
    let partial_base = cp_full.fork_at(7).unwrap();
    let partial = store
        .hydrate_mongrelkv(&mut bindings, partial_base, &payload, &contract)
        .unwrap();
    assert_eq!(partial.state.position(), (pos_offset as usize) + n_tokens);
    assert_eq!(
        partial.report.hydrated_tokens,
        n_tokens - 3,
        "partial-overlap slice-injection must write only the remaining 5 tokens"
    );

    // Verify every layer's K & V rows [0..12) are bit-exact between full and partial-overlap!
    for layer_id in 0..n_layers {
        let full_k = read_plane_bytes(&store, &full.state, layer_id as u32, false);
        let part_k = read_plane_bytes(&store, &partial.state, layer_id as u32, false);
        let full_v = read_plane_bytes(&store, &full.state, layer_id as u32, true);
        let part_v = read_plane_bytes(&store, &partial.state, layer_id as u32, true);
        assert_eq!(
            full_k, part_k,
            "layer {layer_id} K mismatch after partial-overlap RoPE slice"
        );
        assert_eq!(
            full_v, part_v,
            "layer {layer_id} V mismatch after partial-overlap RoPE slice"
        );
    }

    // Full-overlap (base_position == pos_offset + n_tokens) succeeds as a 0-token no-op.
    let exact_base = cp_full.fork();
    let noop = store
        .hydrate_mongrelkv(&mut bindings, exact_base, &payload, &contract)
        .unwrap();
    assert_eq!(noop.state.position(), (pos_offset as usize) + n_tokens);
    assert_eq!(noop.report.hydrated_tokens, 0);

    // Out-of-slice NaN inside [0..3) MUST still fail closed even when slicing [3..8)!
    let mut bad_bytes = page_bytes.clone();
    // In build_scope8_bf16_with_fn (ver=1), layer 0 K payload starts immediately after header (20 B) + layer 0 desc (22 B) = 42 B.
    let first_k_off = mongrelkv::MKKV_HEADER_BYTES + mongrelkv::MKKV_V1_LAYER_DESC_BYTES;
    bad_bytes[first_k_off..first_k_off + 2].copy_from_slice(&0x7FC0u16.to_le_bytes());
    let forged_nan = VerifiedMongrelKvPayload {
        format_tag: FORMAT_TAG_MKKV,
        pinned_crc32: crc32_ieee(&bad_bytes),
        pinned_sha256: sha256_hex(&bad_bytes),
        page_bytes: bad_bytes.into(),
        n_tokens: n_tokens as u32,
        pos_offset,
        captured_token_origin: captured_origin,
        isolation_salt: "mongrelkv:nan-outside-slice".into(),
        allow_sparse_swa_compaction: false,
    };
    let err = store.hydrate_mongrelkv(
        &mut bindings,
        cp_full.fork_at(7).unwrap(),
        &forged_nan,
        &contract,
    );
    assert!(
        matches!(err, Err(MongrelKvError::Validation(_))),
        "NaN outside partial slice must still fail closed"
    );

    // Missing left gap (base_position < pos_offset) must fail closed.
    let short_base = cp_full.fork_at(2).unwrap();
    assert!(
        matches!(
            store.hydrate_mongrelkv(&mut bindings, short_base, &payload, &contract),
            Err(MongrelKvError::Validation(_))
        ),
        "base_position < pos_offset must fail closed"
    );
}

#[test]
fn wave2_i6_i7_digest_immutable_caches_batched_transfer_device_cache_and_none_alias() {
    let n_layers = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let n_tokens = 4usize;
    let mut comps = Vec::new();
    let mut layer_rope = BTreeMap::new();
    for lid in 0..n_layers {
        comps.push(
            ComponentDescriptor::new(
                LayerRef::Target(lid as u32),
                KvCodec::Dense.spec(DType::BF16, head_dim, head_dim),
                n_kv_heads,
            )
            .unwrap(),
        );
        layer_rope.insert(lid as u32, LayerRopeContract::pure_nope());
    }
    let (store, mut bindings) = open_cpu_store(
        64,
        16,
        vec![HistoryDomainPlan {
            layout: HistoryDomainLayout::Token { components: comps },
            logical_rows: 512,
        }],
        &[],
    );
    let contract = HydrationTargetContract {
        layer_rope,
        bank_components: Vec::new(),
        supports_mhsp: false,
        supports_chsp: false,
    };

    // Build a scope_id=8 BF16 page + companion manifest using `"quant": "none"` alias!
    let page_bytes = build_scope8_bf16_with_fn(
        1,
        n_kv_heads as u16,
        n_tokens as u32,
        &[0, 1, 2, 3],
        head_dim as u16,
        |_, _, _, _| (1.0, 1.0),
    );
    let page_sha = sha256_hex(&page_bytes);
    let page_crc = crc32_ieee(&page_bytes);
    let root = make_temp_dir("wave2_caches");
    let page_path = root.join("scope8_none.mkkv");
    let manifest_path = root.join("scope8_none.manifest.json");
    std::fs::write(&page_path, &page_bytes).unwrap();
    let dir = conformance_dir();
    let mut manifest_val: Value = serde_json::from_slice(
        &std::fs::read(dir.join("security/golden_manifest.json")).unwrap(),
    )
    .unwrap();
    let mobj = manifest_val.as_object_mut().unwrap();
    mobj.insert("representation_kind".into(), serde_json::json!("mongrel_kv"));
    mobj.insert("dtype".into(), serde_json::json!("bf16"));
    mobj.insert("quantization".into(), serde_json::json!("none"));
    mobj.insert("layer_set".into(), serde_json::json!([0, 1, 2, 3]));
    mobj.insert("shape".into(), serde_json::json!([n_tokens, n_kv_heads, head_dim]));
    mobj.insert("checksum".into(), serde_json::json!(""));
    mobj.insert("content_hash".into(), serde_json::json!(""));
    mobj.insert("payload_reference".into(), serde_json::json!("scope8_none.mkkv"));
    mobj.insert("manifest_hmac_hex".into(), Value::Null);
    mobj.insert("valid_from_ts".into(), serde_json::json!(0));
    mobj.insert("valid_to_ts".into(), serde_json::json!(i64::MAX));
    mobj.insert("system_prompt_sha256".into(), Value::Null);
    mobj.insert("base_fingerprint".into(), Value::Null);
    let manifest_json = serde_json::to_string_pretty(&manifest_val).unwrap();
    std::fs::write(&manifest_path, &manifest_json).unwrap();

    // 1. Default config (`immutable_page_cache == false`): TOCTOU-safe digest cache hits on repeat,
    //    `Arc<[u8]>` avoids copying on hit, and in-place overwrite immediately misses & detects corruption!
    let mut cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs = vec![root.clone()];
    cfg.security_policy.require_manifest = true;
    assert!(
        !cfg.immutable_page_cache,
        "immutable_page_cache must default to false"
    );

    let make_req = |tenant_id: &'static str, expected_crc32: Option<u32>| PageLoadRequest {
        source: PageSourceInput::DiskPath {
            page_path: &page_path,
            manifest_path: Some(&manifest_path),
            raw_path: None,
        },
        tenant_id,
        pos_offset: 0,
        captured_token_origin: None,
        expected_crc32,
        expected_sha256: Some(&page_sha),
        request_system_prompt_sha256: None,
        request_base_fingerprint: None,
        enable_thinking: false,
    };
    let req = make_req("tenant-w2", Some(page_crc));
    let p1 = load_and_verify_page(&cfg, &req)
        .expect("scope_id=8 quant='none' manifest must succeed");
    let s1 = cfg.cache_stats();
    assert_eq!(s1.digest_misses, 1);
    assert_eq!(s1.digest_hits, 0);

    let p2 = load_and_verify_page(&cfg, &req).unwrap();
    let s2 = cfg.cache_stats();
    assert_eq!(
        s2.digest_hits, 1,
        "second verified read must hit TOCTOU-safe digest cache"
    );
    assert!(
        std::sync::Arc::ptr_eq(&p1.page_bytes.0, &p2.page_bytes.0),
        "digest cache hit must share Arc<[u8]> with zero 50 MB buffer clone"
    );

    // Tamper file on disk in place -> TOCTOU-safe digest cache MUST re-read, miss, and fail closed!
    let mut corrupted = page_bytes.clone();
    *corrupted.last_mut().unwrap() ^= 0x5A;
    std::fs::write(&page_path, &corrupted).unwrap();
    assert!(
        load_and_verify_page(&cfg, &req).is_err(),
        "default TOCTOU-safe cache must catch in-place disk tamper"
    );
    std::fs::write(&page_path, &page_bytes).unwrap();

    // 2. Opt-in `immutable_page_cache = true`: zero disk read on hit even after unlink,
    //    while STILL re-enforcing per-request expected_crc32/expected_sha256 and tenant salt!
    let mut imm_cfg = MongrelKvConfig::disabled();
    imm_cfg.allowed_page_dirs = vec![root.clone()];
    imm_cfg.security_policy.require_manifest = true;
    imm_cfg.immutable_page_cache = true;
    let p_imm1 = load_and_verify_page(&imm_cfg, &req).unwrap();
    assert_eq!(imm_cfg.cache_stats().immutable_path_misses, 1);
    // Remove files from disk to prove second call performs zero disk I/O.
    std::fs::remove_file(&page_path).unwrap();
    std::fs::remove_file(&manifest_path).unwrap();
    let p_imm2 = load_and_verify_page(&imm_cfg, &req).unwrap();
    assert_eq!(imm_cfg.cache_stats().immutable_path_hits, 1);
    assert!(std::sync::Arc::ptr_eq(
        &p_imm1.page_bytes.0,
        &p_imm2.page_bytes.0
    ));
    // Different tenant still gets distinct isolation_salt.
    let req_other_tenant = make_req("tenant-other", Some(page_crc));
    let p_other = load_and_verify_page(&imm_cfg, &req_other_tenant).unwrap();
    assert_ne!(p_imm2.isolation_salt, p_other.isolation_salt);
    // Wrong expected_crc32 still fails closed on immutable cache hit!
    let req_bad_crc = make_req("tenant-w2", Some(page_crc ^ 1));
    assert!(matches!(
        load_and_verify_page(&imm_cfg, &req_bad_crc),
        Err(MongrelKvError::Security(_))
    ));
    // Explicit invalidation clears immutable cache -> deleted file now fails closed.
    imm_cfg.invalidate_immutable_page_cache();
    assert!(load_and_verify_page(&imm_cfg, &req).is_err());

    // 3. Issue 11 warmup + I7 batched pinned transfer + bounded device hydrated cache!
    store.warmup_mongrelkv();
    assert!(
        store.mongrelkv_device_cache_stats().warmed_up,
        "warmup_mongrelkv must initialize transfer runtime"
    );

    let h1 = store
        .hydrate_mongrelkv_preverified(&mut bindings, store.create().unwrap(), &p1, &contract)
        .unwrap();
    let d1 = store.mongrelkv_device_cache_stats();
    assert_eq!(d1.device_cache_misses, 1);
    assert_eq!(d1.device_cache_entries, 1);
    assert!(
        d1.batched_transfer_batches >= 1 || d1.batched_transfer_runs >= 8,
        "expected batched transfer on 4L K+V planes, got {d1:?}"
    );

    // Reloading same page into a fresh sequence hits bounded device hydrated cache!
    let h2 = store
        .hydrate_mongrelkv_preverified(&mut bindings, store.create().unwrap(), &p1, &contract)
        .unwrap();
    let d2 = store.mongrelkv_device_cache_stats();
    assert_eq!(
        d2.device_cache_hits, 1,
        "second hydration must hit bounded device hydrated cache"
    );

    let dom = HistoryDomainId(0);
    let planes = store.history_planes().unwrap();
    for (p_idx, plane) in planes.iter().enumerate() {
        let mut b1 = Vec::new();
        for (start, count) in h1.state.history_ranges(dom) {
            b1.extend_from_slice(
                &plane
                    .buffer
                    .slice_leading(start as u64, (start + count) as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap(),
            );
        }
        let mut b2 = Vec::new();
        for (start, count) in h2.state.history_ranges(dom) {
            b2.extend_from_slice(
                &plane
                    .buffer
                    .slice_leading(start as u64, (start + count) as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap(),
            );
        }
        assert_eq!(b1, b2, "cached hydration plane {p_idx} bytes mismatch");
    }

    store.invalidate_mongrelkv_device_cache();
    assert_eq!(store.mongrelkv_device_cache_stats().device_cache_entries, 0);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn fix2_stat_verified_hydrated_first_fast_path_and_toctou_guards() {
    use magnitude_state::mongrelkv::DEFAULT_PATH_META_CACHE_MAX_ENTRIES;

    assert_eq!(DEFAULT_PATH_META_CACHE_MAX_ENTRIES, 1024);

    let n_layers = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let n_tokens = 4usize;
    let mut comps = Vec::new();
    let mut layer_rope = BTreeMap::new();
    for lid in 0..n_layers {
        comps.push(
            ComponentDescriptor::new(
                LayerRef::Target(lid as u32),
                KvCodec::Dense.spec(DType::BF16, head_dim, head_dim),
                n_kv_heads,
            )
            .unwrap(),
        );
        layer_rope.insert(lid as u32, LayerRopeContract::pure_nope());
    }
    let (store, mut bindings) = open_cpu_store(
        64,
        16,
        vec![HistoryDomainPlan {
            layout: HistoryDomainLayout::Token { components: comps },
            logical_rows: 512,
        }],
        &[],
    );
    let contract = HydrationTargetContract {
        layer_rope,
        bank_components: Vec::new(),
        supports_mhsp: false,
        supports_chsp: false,
    };

    let page_bytes = build_scope8_bf16_with_fn(
        1,
        n_kv_heads as u16,
        n_tokens as u32,
        &[0, 1, 2, 3],
        head_dim as u16,
        |layer_id, t, h, d| {
            let v = ((layer_id + 1) as f32 * 0.25)
                + ((t + 1) as f32 * 0.125)
                + ((h + 1) as f32 * 0.0625)
                + ((d % 5) as f32 * 0.015625);
            (v, -v * 0.5)
        },
    );
    let page_sha = sha256_hex(&page_bytes);
    let page_crc = crc32_ieee(&page_bytes);

    let root = make_temp_dir("fix2_stat_fast_path");
    let page_path = root.join("warm_page.mkkv");
    std::fs::write(&page_path, &page_bytes).unwrap();

    let mut cfg = MongrelKvConfig::disabled();
    cfg.allowed_page_dirs = vec![root.clone()];
    assert!(!cfg.immutable_page_cache);
    assert!(!cfg.strict_disk_reverify);

    fn make_req<'a>(
        path: &'a Path,
        tenant: &'a str,
        crc: Option<u32>,
        sha: Option<&'a str>,
    ) -> PageLoadRequest<'a> {
        PageLoadRequest {
            source: PageSourceInput::DiskPath {
                page_path: path,
                manifest_path: None,
                raw_path: None,
            },
            tenant_id: tenant,
            pos_offset: 0,
            captured_token_origin: None,
            expected_crc32: crc,
            expected_sha256: sha,
            request_system_prompt_sha256: None,
            request_base_fingerprint: None,
            enable_thinking: false,
        }
    }

    let read_all_planes = |store: &StateStore, seq: &magnitude_state::SequenceState| {
        let dom = HistoryDomainId(0);
        let planes = store.history_planes().unwrap();
        let mut out = Vec::new();
        for plane in planes {
            for (start, count) in seq.history_ranges(dom) {
                out.extend_from_slice(
                    &plane
                        .buffer
                        .slice_leading(start as u64, (start + count) as u64)
                        .unwrap()
                        .read_to_host()
                        .unwrap(),
                );
            }
        }
        out
    };

    // 1. Cold load + hydrate under default `immutable_page_cache=false`.
    let req_good = PageLoadRequest {
        source: PageSourceInput::DiskPath {
            page_path: &page_path,
            manifest_path: None,
            raw_path: None,
        },
        tenant_id: "tenant-a",
        pos_offset: 0,
        captured_token_origin: None,
        expected_crc32: Some(page_crc),
        expected_sha256: Some(&page_sha),
        request_system_prompt_sha256: None,
        request_base_fingerprint: None,
        enable_thinking: false,
    };
    let h1 = store
        .hydrate_mongrelkv_from_path(&cfg, &mut bindings, store.create().unwrap(), &req_good, &contract)
        .expect("cold hydrate_mongrelkv_from_path");
    let c1 = cfg.cache_stats();
    let d1 = store.mongrelkv_device_cache_stats();
    assert_eq!(c1.disk_reads, 1);
    assert_eq!(c1.path_meta_entries, 1);
    assert_eq!(c1.stat_path_hits, 0);
    assert_eq!(d1.device_cache_misses, 1);
    assert!(store.contains_hydrated_mongrelkv(
        &page_sha,
        page_crc,
        FORMAT_TAG_MKKV,
        0,
        cfg.allow_sparse_swa_compaction,
    ));

    // Evict ALL raw page bytes from the host digest cache so we prove `path_meta` retains
    // ZERO raw blobs and `hydrate_mongrelkv_from_path` hits the device hydrated cache directly!
    cfg.invalidate_digest_cache();
    assert_eq!(cfg.cache_stats().digest_entries, 0);

    let h2 = store
        .hydrate_mongrelkv_from_path(&cfg, &mut bindings, store.create().unwrap(), &req_good, &contract)
        .expect("warm stat-verified hydrated-first hit");
    let c2 = cfg.cache_stats();
    let d2 = store.mongrelkv_device_cache_stats();
    assert_eq!(
        c2.disk_reads, 1,
        "warm hydrated hit under default immutable_page_cache=false must perform zero blob reads"
    );
    assert_eq!(c2.stat_path_hits, 1);
    assert_eq!(d2.device_cache_hits, 1);
    assert_eq!(
        read_all_planes(&store, &h1.state),
        read_all_planes(&store, &h2.state),
        "warm stat-verified hydrated hit must return exact hydrated KV state"
    );
    drop(h1);
    drop(h2);

    // 2. Fail-closed digest-pin mismatch rejection on a warm stat-verified hit (zero disk read!).
    let wrong_sha = format!(
        "{}{}",
        if page_sha.starts_with('0') { "1" } else { "0" },
        &page_sha[1..]
    );
    let req_bad_sha = PageLoadRequest {
        expected_sha256: Some(&wrong_sha),
        ..req_good.clone()
    };
    assert!(matches!(
        store.hydrate_mongrelkv_from_path(
            &cfg,
            &mut bindings,
            store.create().unwrap(),
            &req_bad_sha,
            &contract
        ),
        Err(MongrelKvError::Security(_))
    ));
    let req_bad_crc = PageLoadRequest {
        expected_crc32: Some(page_crc ^ 1),
        ..req_good.clone()
    };
    assert!(matches!(
        store.hydrate_mongrelkv_from_path(
            &cfg,
            &mut bindings,
            store.create().unwrap(),
            &req_bad_crc,
            &contract
        ),
        Err(MongrelKvError::Security(_))
    ));
    assert_eq!(
        cfg.cache_stats().disk_reads,
        1,
        "pin mismatch on warm stat-verified hit must reject before reading blob"
    );

    // 3. Opt-in `strict_disk_reverify=true` forces full disk re-read on every hit.
    let mut strict_cfg = MongrelKvConfig::disabled();
    strict_cfg.allowed_page_dirs = vec![root.clone()];
    strict_cfg.strict_disk_reverify = true;
    let _ = store
        .hydrate_mongrelkv_from_path(
            &strict_cfg,
            &mut bindings,
            store.create().unwrap(),
            &req_good,
            &contract,
        )
        .unwrap();
    let _ = store
        .hydrate_mongrelkv_from_path(
            &strict_cfg,
            &mut bindings,
            store.create().unwrap(),
            &req_good,
            &contract,
        )
        .unwrap();
    let strict_stats = strict_cfg.cache_stats();
    assert_eq!(
        strict_stats.disk_reads, 2,
        "strict_disk_reverify=true must force full disk re-read on every hit"
    );
    assert_eq!(strict_stats.stat_path_hits, 0);
    assert_eq!(strict_stats.path_meta_entries, 0);

    // 4. Symlink rejection (`O_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`) on leaf AND directory component.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym_page = root.join("sym_page.mkkv");
        symlink(&page_path, &sym_page).unwrap();
        let req_sym = make_req(&sym_page, "tenant-a", None, None);
        assert!(matches!(
            store.hydrate_mongrelkv_from_path(
                &cfg,
                &mut bindings,
                store.create().unwrap(),
                &req_sym,
                &contract
            ),
            Err(MongrelKvError::Security(_))
        ));

        let real_sub = root.join("real_sub");
        std::fs::create_dir(&real_sub).unwrap();
        std::fs::write(real_sub.join("inner.mkkv"), &page_bytes).unwrap();
        let sym_dir = root.join("sym_sub");
        symlink(&real_sub, &sym_dir).unwrap();
        let sym_dir_page = sym_dir.join("inner.mkkv");
        let req_sym_dir = make_req(&sym_dir_page, "tenant-a", None, None);
        assert!(matches!(
            store.hydrate_mongrelkv_from_path(
                &cfg,
                &mut bindings,
                store.create().unwrap(),
                &req_sym_dir,
                &contract
            ),
            Err(MongrelKvError::Security(_))
        ));
    }

    // 5. Per-tenant invalidation evicts only target tenant while keeping sibling tenant warm.
    let req_tenant_b = PageLoadRequest {
        tenant_id: "tenant-b",
        ..req_good.clone()
    };
    let _ = store
        .hydrate_mongrelkv_from_path(
            &cfg,
            &mut bindings,
            store.create().unwrap(),
            &req_tenant_b,
            &contract,
        )
        .unwrap();
    let reads_after_b = cfg.cache_stats().disk_reads;
    assert_eq!(reads_after_b, 2);
    cfg.invalidate_path_meta_for_tenant("tenant-b");
    // `tenant-a` MUST stay warm with zero disk reads!
    let _ = store
        .hydrate_mongrelkv_from_path(
            &cfg,
            &mut bindings,
            store.create().unwrap(),
            &req_good,
            &contract,
        )
        .unwrap();
    assert_eq!(
        cfg.cache_stats().disk_reads,
        reads_after_b,
        "invalidating tenant-b must keep tenant-a stat-verified path warm"
    );

    // 6. Same-size in-place `O_WRONLY` overwrite + `mtime` restore (`utimensat`) changing `ctime`
    //    MUST detect corrupted bytes fail-closed!
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::io::Write as _;
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::OpenOptionsExt as _;

        let c_path = CString::new(page_path.as_os_str().as_bytes()).unwrap();
        let mut st_before: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::stat(c_path.as_ptr(), &mut st_before) }, 0);

        // Sleep briefly so coarse kernel clocks are guaranteed to advance `ctime`.
        std::thread::sleep(std::time::Duration::from_millis(20));

        // Corrupt last BF16 payload byte in place (exact same size & inode, no O_TRUNC).
        let mut tampered = page_bytes.clone();
        *tampered.last_mut().unwrap() ^= 0x01;
        {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&page_path)
                .unwrap();
            f.write_all(&tampered).unwrap();
            f.sync_all().unwrap();
        }
        // Restore exact original atime + mtime via `utimensat` (which still updates `ctime`).
        let times = [
            libc::timespec {
                tv_sec: st_before.st_atime,
                tv_nsec: st_before.st_atime_nsec,
            },
            libc::timespec {
                tv_sec: st_before.st_mtime,
                tv_nsec: st_before.st_mtime_nsec,
            },
        ];
        assert_eq!(
            unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), 0) },
            0
        );

        let mut st_after: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::stat(c_path.as_ptr(), &mut st_after) }, 0);
        assert_eq!(st_before.st_dev, st_after.st_dev);
        assert_eq!(st_before.st_ino, st_after.st_ino);
        assert_eq!(st_before.st_size, st_after.st_size);
        assert_eq!(st_before.st_mtime, st_after.st_mtime);
        assert_eq!(st_before.st_mtime_nsec, st_after.st_mtime_nsec);
        assert!(
            st_before.st_ctime != st_after.st_ctime
                || st_before.st_ctime_nsec != st_after.st_ctime_nsec,
            "ctime must advance after in-place overwrite + utimensat mtime restore"
        );

        let reads_before_tamper = cfg.cache_stats().disk_reads;
        let stale_before = cfg.cache_stats().stat_path_stale_evictions;
        let res = store.hydrate_mongrelkv_from_path(
            &cfg,
            &mut bindings,
            store.create().unwrap(),
            &req_good,
            &contract,
        );
        assert!(
            matches!(res, Err(MongrelKvError::Security(_))),
            "same-size in-place overwrite with restored mtime MUST fail closed via ctime check (is_ok={}, err={:?})",
            res.is_ok(),
            res.err()
        );
        let after_tamper = cfg.cache_stats();
        assert!(
            after_tamper.stat_path_stale_evictions > stale_before,
            "stale stat metadata must be evicted fail-closed"
        );
        assert!(
            after_tamper.disk_reads > reads_before_tamper,
            "ctime change must force full disk re-read + digest verification"
        );
    }

    // 7. Path invalidation removes matching entries.
    std::fs::write(&page_path, &page_bytes).unwrap();
    let _ = store
        .hydrate_mongrelkv_from_path(&cfg, &mut bindings, store.create().unwrap(), &req_good, &contract)
        .unwrap();
    assert!(cfg.cache_stats().path_meta_entries >= 1);
    cfg.invalidate_path_meta_for_path(&page_path);
    assert_eq!(cfg.cache_stats().path_meta_entries, 0);

    let _ = std::fs::remove_dir_all(&root);
}
