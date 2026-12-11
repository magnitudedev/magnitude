//! Comprehensive frontend tests for Seismic v2 (Final Cohesive Surface Syntax):
//! - Positive tests: parse, typecheck, and monomorphize all 6 real witness fixtures
//!   (`dense_expand`, `attention_kv`, `gated_delta`, `routed_*`, `sample_rows` + `draft_top_k`, `pool_rows`)
//!   plus declarative multi-plane `repr AffineK8: Numeric { ... }`
//! - Negative tests:
//!   (a) `par for` write through non-unique `Option<Index<T>>`
//!   (b) sub-granularity packed write collision
//!   (c) unretired/leaked linear `Lease`
//!   (d) invalid lease state transition & ring-receiver `.await(...)` rejected
//!   (e) `score = gumbel(...) + 100` prune substitution rejected
//!   (f) using `d.view()` on `TimedOut` arm rejected
//!   (g) `ring.peek` grants zero payload rights
//!   (h) `witness` used in numerical semantics rejected
//!   (i) removed legacy syntax (`and`/`or`, `T?`, lowercase laws, `repr` inside `<...>`) rejected

use crate::precision::PrecisionContract;
use crate::registry;

use super::ast::{Block, Expr, ExprKind, Stmt};
use super::check::{check_module, CheckError};
use super::contract::BindObligation;
use super::monomorph::monomorphize_entry;
use super::parser::parse_module;
use super::types::{ConstValue, LeaseState, StagedBindings};

fn f16_repr() -> crate::ids::RepresentationId {
    registry::representation("f16").expect("f16 representation must exist")
}

fn f32_repr() -> crate::ids::RepresentationId {
    registry::representation("f32").expect("f32 representation must exist")
}

fn q4_k_repr() -> crate::ids::RepresentationId {
    registry::representation("q4_k")
        .or_else(|| registry::representation("gguf_q4_k"))
        .unwrap_or_else(f16_repr)
}

fn parse_and_check(src: &str) -> Result<super::CheckedModuleV2, String> {
    let ast = parse_module(src).map_err(|e| e.to_string())?;
    check_module(src, &ast).map_err(|e| e.to_string())
}

// ===========================================================================
// Positive Tests: All 6 Real Witness Fixtures + Declarative `repr AffineK8`
// ===========================================================================

const WITNESS_1_DENSE_EXPAND: &str = r#"
enum GluActivation { Silu, Gelu, Relu }

fn dense_expand<
    dim M, dim O, dim H, dim F,
    const ACT: GluActivation, const GLU_LIMIT: Option<f32>,
    A: Float, NW: Float, GW: Numeric, UW: Numeric,
>(
    residual:    &[M, H] f32,
    norm:        Option<&[H] NW>,
    gate_weight: &[F, H] GW,
    up_weight:   &[F, H] UW,
    out_rows:    &[O] Index<M>,
    gate_scale:  Option<&[1] f32>,
    up_scale:    Option<&[1] f32>,
    gate_bound:  witness Option<&[H / 32] f32>,
    up_bound:    witness Option<&[H / 32] f32>,
    eps:         f32,
    out:         &mut [O, F] A,
) where H % 32 == 0 {
    let x: [O, H] A = par for (row, col) in (0..O, 0..H) {
        let r = residual[out_rows[row], col];
        if let Some(n) = norm {
            let sq: f32 = reduce(Sum) for k in 0..H {
                let v = residual[out_rows[row], k];
                v * v
            };
            A(r * rsqrt(sq / f32(H) + eps) * f32(n[col]))
        } else {
            A(r)
        }
    };

    par for (row, col) in (0..O, 0..F) {
        let g_raw: f32 = contract for k in 0..H { (x[row, k], gate_weight[col, k]) };
        let u_raw: f32 = contract for k in 0..H { (x[row, k], up_weight[col, k]) };

        let g_s = if let Some(s) = gate_scale { g_raw * s[0] } else { g_raw };
        let u_s = if let Some(s) = up_scale   { u_raw * s[0] } else { u_raw };

        let g = f32(A(g_s));
        let u = f32(A(u_s));

        let g_c = if let Some(lim) = GLU_LIMIT { min(g, lim) } else { g };
        let u_c = if let Some(lim) = GLU_LIMIT { clamp(u, -lim, lim) } else { u };

        let act = match ACT {
            GluActivation::Silu => g_c / (1.0 + exp(-g_c)),
            GluActivation::Gelu => gelu(g_c),
            GluActivation::Relu => max(g_c, 0.0),
        };
        out[row, col] = A(act * u_c);
    }
}
"#;

#[test]
fn witness_1_dense_expand_parse_check_monomorph() {
    let checked = parse_and_check(WITNESS_1_DENSE_EXPAND).expect("witness 1 must pass check");
    let entry_meta = checked.entries.get("dense_expand").unwrap();
    assert!(!entry_meta.exact_floors.whole_entry);
    assert!(entry_meta
        .bind_obligations
        .iter()
        .any(|o| matches!(o, BindObligation::IndexBounds { .. })));
    assert!(entry_meta.witnesses.len() >= 3); // gate_bound, up_bound, H % 32 == 0

    let mut bindings = StagedBindings::default();
    bindings.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0, // Silu
        },
    );
    bindings.reprs.insert("A".into(), f16_repr());
    bindings.reprs.insert("NW".into(), f32_repr());
    bindings.reprs.insert("GW".into(), q4_k_repr());
    bindings.reprs.insert("UW".into(), q4_k_repr());
    bindings.optional_ports.insert("norm".into(), false);
    bindings.optional_ports.insert("gate_scale".into(), false);
    bindings.optional_ports.insert("up_scale".into(), false);

    let mono = monomorphize_entry(
        &checked,
        "dense_expand",
        bindings.clone(),
        PrecisionContract::default(),
    )
    .expect("witness 1 must monomorphize");
    assert_eq!(mono.bindings_digest, bindings.stable_digest());
    let norm_param = mono
        .entry
        .schema
        .parameters
        .iter()
        .find(|p| p.name == "norm")
        .unwrap();
    assert!(norm_param.optional && !norm_param.present);
    // Plain `if let` on `GLU_LIMIT`, `match` on `ACT`, and `if let` on absent `norm` auto-specialized!
    assert!(!block_mentions_ident(&mono.specialized_body, "GLU_LIMIT"));
    assert!(!block_mentions_ident(&mono.specialized_body, "ACT"));
    assert!(!block_mentions_ident(&mono.specialized_body, "norm"));
}

const WITNESS_2_ATTENTION_KV: &str = r#"
fn attention_kv<
    dim M, dim T, dim KV, dim G, dim W, dim R, dim B,
    A: Float, K: Numeric, V: Numeric,
>(
    q:            &[M, KV, G, W] A,
    fresh_k:      &[M, KV, W] A,
    fresh_v:      &[M, KV, W] A,
    sinks:        Option<&[KV, G] f32>,
    visible:      &[M, R] Range<T>,
    fresh:        &[M] Range<M>,
    selection:    Option<&[M, B] u32>,
    destinations: &[M] Option<Index<T>>,
    history_k:    &mut [T, KV, W] K @ Slab(slab_rows),
    history_v:    &mut [T, KV, W] V @ Slab(slab_rows),
    slab_rows:    u32,
    block_rows:   u32,
    scale:        f32,
    out:          &mut [M, KV, G, W] A,
) where W % 32 == 0,
        block_rows > 0,
        unique_present(destinations),
        selection.is_none() || selection_capacity(visible, fresh, block_rows, B * 32) {
    par for (row, kv) in (0..M, 0..KV) {
        if let Some(dst) = destinations[row] {
            history_k[dst, kv, ..] = encode<K>(fresh_k[row, kv, ..]);
            history_v[dst, kv, ..] = encode<V>(fresh_v[row, kv, ..]);
        }
    }

    publish(history_k, history_v);

    par for (row, kv, g) in (0..M, 0..KV, 0..G) {
        let qh = q[row, kv, g, ..];

        let (m, l, acc, ok): (f32, f32, [W] f32, bool) = reduce(OnlineSoftmax)
            for (ordinal, src) in chain(visible[row, ..].flatten(), fresh[row]).enumerate()
        {
            let active = if let Some(sel) = selection {
                let blk = ordinal / block_rows;
                ((sel[row, blk / 32] >> (blk % 32)) & 1u32) != 0u32
            } else { true };

            if active {
                let (k_vec, v_vec) = match src {
                    Chain::Left(t)  => (history_k[t, kv, ..], history_v[t, kv, ..]),
                    Chain::Right(f) => (encode<K>(fresh_k[f, kv, ..]), encode<V>(fresh_v[f, kv, ..])),
                };
                let dot: f32 = contract for c in 0..W { (qh[c], k_vec[c]) };
                online_softmax_term(dot * scale, v_vec)
            } else {
                online_softmax_identity()
            }
        };

        let denom = if let Some(s) = sinks { softmax_sink(m, l, s[kv, g]) } else { l };
        par for c in 0..W {
            out[row, kv, g, c] = if ok { A(acc[c] / denom) } else { A(0.0) };
        }
    }
}
"#;

#[test]
fn witness_2_attention_kv_parse_check_monomorph() {
    let checked = parse_and_check(WITNESS_2_ATTENTION_KV).expect("witness 2 must pass check");
    let e = checked.entries.get("attention_kv").unwrap();
    assert!(e
        .bind_obligations
        .iter()
        .any(|o| matches!(o, BindObligation::RangeBounds { .. })));
    assert!(e
        .bind_obligations
        .iter()
        .any(|o| matches!(o, BindObligation::UniqueIndex { .. })));
    assert!(e
        .bind_obligations
        .iter()
        .any(|o| matches!(o, BindObligation::ScalarPositive { .. })));
    assert!(e
        .bind_obligations
        .iter()
        .any(|o| matches!(o, BindObligation::SelectionCapacity { .. })));

    let mut bindings = StagedBindings::default();
    bindings.reprs.insert("A".into(), f16_repr());
    bindings.reprs.insert("K".into(), f16_repr());
    bindings.reprs.insert("V".into(), f16_repr());
    bindings.optional_ports.insert("sinks".into(), false);
    bindings.optional_ports.insert("selection".into(), false);

    let mono_std = monomorphize_entry(
        &checked,
        "attention_kv",
        bindings.clone(),
        PrecisionContract::default(),
    )
    .expect("witness 2 Standard must monomorphize");
    let mono_exact =
        monomorphize_entry(&checked, "attention_kv", bindings, PrecisionContract::Exact)
            .expect("witness 2 Exact must monomorphize");
    assert_ne!(mono_std.entry.identity, mono_exact.entry.identity);
}

const WITNESS_3_GATED_DELTA: &str = r#"
fn gated_delta<
    dim M, dim B, dim S, dim NK, dim NV, dim W, dim T,
    const GROUPED: bool,
    A: Float, RN: Float,
>(
    qkv:            &[M, 2 * NK + NV, W] f32,
    gate_z:         &[M, NV, W] A,
    decay:          &[M, NV] f32,
    beta:           &[M, NV] f32,
    recurrent_norm: &[W] RN,
    segments:       &[B] Range<M>,
    stop:           &[B] Index<M + 1>,
    previous_bank:  &[B] Index<S>,
    previous_tape:  &[B] Index<T + 1>,
    following_bank: &[B] Index<S>,
    delta:          &mut [S, NV, W, W] f32,
    tape:           &mut [S, T, NV * W + NK * W + NV] f32,
    eps:            f32,
    out:            &mut [M, NV, W] A,
) where disjoint_segments(segments),
        unique_present(following_bank),
        disjoint_values(previous_bank, following_bank),
        NV % NK == 0 {
    par for (slot, vh) in (0..B, 0..NV) {
        let kh = if GROUPED { vh / (NV / NK) } else { vh % NK };
        let is_key_owner = if GROUPED { vh % (NV / NK) == 0 } else { vh < NK };
        let src = previous_bank[slot];
        let dst = following_bank[slot];

        let s0: [W, W] f32 = scan(HouseholderDelta, init = delta[src, vh, .., ..])
            for j in 0..previous_tape[slot]
        {
            let (u_j, k_j, d_j) = unpack_tape(tape[src, j, ..], vh, kh);
            delta_replay_step(d_j, u_j, k_j)
        };

        let split = min(stop[slot], segments[slot].len());
        let (prefix, suffix) = segments[slot].split_at(split);

        let (s_pub, prefix_out) = scan(HouseholderDelta, init = s0)
            for row in prefix
        {
            let q = qkv[row, kh, ..];
            let k = l2_norm(qkv[row, NK + kh, ..], eps);
            let v = qkv[row, 2 * NK + vh, ..];
            let d = decay[row, vh];
            let b = beta[row, vh];
            householder_step(d, b, q, k, v)
        };
        delta[dst, vh, .., ..] = s_pub;

        let (_, suffix_out) = scan(HouseholderDelta, init = s_pub)
            for (t_idx, row) in suffix.enumerate()
        {
            let q = qkv[row, kh, ..];
            let k = l2_norm(qkv[row, NK + kh, ..], eps);
            let v = qkv[row, 2 * NK + vh, ..];
            let d = decay[row, vh];
            let b = beta[row, vh];
            let (step_res, u_innov) = householder_step_with_innov(d, b, q, k, v);
            if t_idx < T {
                pack_tape_vh(&mut tape[dst, t_idx, ..], vh, u_innov, d);
                if is_key_owner {
                    pack_tape_kh(&mut tape[dst, t_idx, ..], kh, k);
                }
            }
            step_res
        };

        for (row, mixed) in chain(prefix.zip(prefix_out), suffix.zip(suffix_out)) {
            let y_a = A(mixed);
            let inv = rsqrt((reduce(Sum) for c in 0..W { f32(y_a[c]) * f32(y_a[c]) }) / f32(W) + eps);
            for c in 0..W {
                let n = A(f32(y_a[c]) * inv * f32(recurrent_norm[c]));
                let g = A(silu(f32(gate_z[row, vh, c])));
                out[row, vh, c] = A(f32(n) * f32(g));
            }
        }
    }
}
"#;

#[test]
fn witness_3_gated_delta_parse_check_monomorph() {
    let checked = parse_and_check(WITNESS_3_GATED_DELTA).expect("witness 3 must pass check");
    let e = checked.entries.get("gated_delta").unwrap();
    assert!(e
        .bind_obligations
        .iter()
        .any(|o| matches!(o, BindObligation::SegmentDisjoint { .. })));
    assert!(e.bind_obligations.iter().any(|o| matches!(
        o,
        BindObligation::IndexValueDisjoint {
            allow_same_index: true,
            ..
        }
    )));

    let mut bindings = StagedBindings::default();
    bindings.consts.insert("GROUPED".into(), ConstValue::Bool(true));
    bindings.reprs.insert("A".into(), f16_repr());
    bindings.reprs.insert("RN".into(), f32_repr());

    let mono = monomorphize_entry(
        &checked,
        "gated_delta",
        bindings,
        PrecisionContract::default(),
    )
    .expect("witness 3 must monomorphize");
    assert!(!block_mentions_ident(&mono.specialized_body, "GROUPED"));
}

const WITNESS_4_ROUTED: &str = r#"
const LAND_GROUPS: u32 = 64u32;

enum ExpertSlot<dim S, dim TR> {
    Bank(Index<S>),
    Tier(Index<TR>),
    Absent,
}

struct RoundBundle<dim L, dim V, dim S, dim F, dim H, SG: Numeric, SU: Numeric, SD: Numeric> {
    conveyor_gate: Option<&[V, F, H] SG>,
    conveyor_up:   &[V, F, H] SU,
    conveyor_down: &[V, H, F] SD,
    landing_meta:  &[L] (Option<Index<V>>, Index<S>),
}

exact fn routed_scratch_request<dim M, dim K, dim E, dim FLIGHT, dim LANES>(
    routes:   &[M, K] Option<Index<E>>,
    active:   Index<M + 1>,
    ring:     &Ring<FLIGHT, LANES, AskPayload>,
    slot:     Index<FLIGHT>,
    epoch:    u64,
    resident: bool,
    flags:    &mut [E] u32,
) -> Option<Lease<AskPayload, InFlight>> {
    if resident { return None; }
    par for e in 0..E { flags[e] = 0u32; }
    reduce_by_index(Sum) for (row, choice) in (0..active, 0..K) {
        if let Some(e) = routes[row, choice] {
            1u32 into flags[e];
        }
    };
    let ticket: Lease<AskPayload, InFlight> = ring.signal(slot, 0, epoch);
    Some(ticket)
}

exact fn routed_round<
    dim FLIGHT, dim LANES, dim L, dim V, dim S, dim F, dim H,
    SG: Numeric, SU: Numeric, SD: Numeric, U: Numeric,
>(
    round_ring:  &Ring<FLIGHT, LANES, RoundBundle<L, V, S, F, H, SG, SU, SD>>,
    slot:        Index<FLIGHT>,
    round_lane:  Index<LANES>,
    epoch:       u64,
    prev_ready:  Option<Lease<RoundBundle<L, V, S, F, H, SG, SU, SD>, Ready>>,
    site_ticket: Option<Lease<SitePayload, InFlight>>,
    gate_dst:    Option<&mut [S, F, H] U>,
    up_dst:      &mut [S, F, H] U,
    down_dst:    &mut [S, H, F] U,
) -> Option<Lease<RoundBundle<L, V, S, F, H, SG, SU, SD>, Ready>> {
    if let Some(prev) = prev_ready {
        prev.retire();
    }

    let ticket = round_ring.signal(slot, round_lane, epoch);

    let outcome = stream for item in ticket {
        let (conv_opt, dst_slot) = item.meta();
        if let Some(c) = conv_opt {
            par for (f, h) in (0..F, 0..H) {
                if let (Some(gd), Some(cg)) = (gate_dst, item.view().conveyor_gate) {
                    gd[dst_slot, f, h] = U(cg[c, f, h]);
                }
                up_dst[dst_slot, f, h]   = U(item.view().conveyor_up[c, f, h]);
                down_dst[dst_slot, h, f] = U(item.view().conveyor_down[c, h, f]);
            }
        }
    };

    if let Some(st) = site_ticket {
        match st.await() {
            Ready(r)     => { publish_site(r.view()); r.retire(); }
            TimedOut(d)  => { d.drain_and_retire(); }
            Cancelled(d) => { d.drain_and_retire(); }
        }
    }

    match outcome {
        Ready(r)     => Some(r),
        TimedOut(d)  => { d.drain_and_retire(); None }
        Cancelled(d) => { d.drain_and_retire(); None }
    }
}

exact fn routed_scratch_grids<dim FLIGHT, dim LANES, dim RW>(
    ring:          &Ring<FLIGHT, LANES, RoundBundle<..>>,
    slot:          Index<FLIGHT>,
    window_base:   Index<LANES>,
    epoch:         u64,
    round_records: u32,
    grids:         &mut [RW, 3] u32,
) {
    let status = ring.peek(slot, window_base, epoch);
    let (count, after, unanswered) = match status {
        PeekStatus::Answered { staged, followed } => (u32(staged), if followed { 0u32 } else { 1u32 }, 0u32),
        PeekStatus::Failed                        => (0u32, 1u32, 0u32),
        PeekStatus::Pending                       => (0u32, 1u32, 1u32),
    };
    par for r in 0..RW {
        let recs   = min(max(count.saturating_sub(r * round_records), 0u32), round_records);
        let before = min(max(count.saturating_sub(r.saturating_sub(1u32) * round_records), 0u32), 1u32) * after;
        let parks  = max(max(min(recs, 1u32), before), unanswered);
        grids[r, 0] = parks * LAND_GROUPS;
        grids[r, 1] = 1u32;
        grids[r, 2] = 1u32;
    }
}

exact fn routed_pass_map<dim E, dim S, dim TR>(
    resident_map: &[E] Option<Index<S>>,
    window:       &[E] ExpertSlot<S, TR>,
    resolved:     &mut [E] ExpertSlot<S, TR>,
) {
    par for e in 0..E {
        resolved[e] = match window[e] {
            ExpertSlot::Tier(tr) => ExpertSlot::Tier(tr),
            ExpertSlot::Bank(_)  => match resident_map[e] {
                Some(b) => ExpertSlot::Bank(b),
                None    => ExpertSlot::Absent,
            },
            ExpertSlot::Absent   => ExpertSlot::Absent,
        };
    }
}
"#;

#[test]
fn witness_4_routed_parse_check_monomorph() {
    let checked = parse_and_check(WITNESS_4_ROUTED).expect("witness 4 must pass check");
    assert!(checked.entries["routed_scratch_request"].exact_floors.whole_entry);
    assert!(checked.entries["routed_round"].exact_floors.whole_entry);
    assert!(checked.entries["routed_scratch_grids"].exact_floors.whole_entry);
    assert!(checked.entries["routed_pass_map"].exact_floors.whole_entry);
    assert!(checked.entries["routed_pass_map"]
        .bind_obligations
        .iter()
        .any(|o| matches!(o, BindObligation::NicheEnumValid { .. })));

    let mut round_bindings = StagedBindings::default();
    round_bindings.reprs.insert("SG".into(), f16_repr());
    round_bindings.reprs.insert("SU".into(), f16_repr());
    round_bindings.reprs.insert("SD".into(), f16_repr());
    round_bindings.reprs.insert("U".into(), f16_repr());
    round_bindings.optional_ports.insert("gate_dst".into(), false);
    round_bindings.optional_ports.insert("prev_ready".into(), true);
    round_bindings.optional_ports.insert("site_ticket".into(), true);

    monomorphize_entry(
        &checked,
        "routed_round",
        round_bindings,
        PrecisionContract::default(),
    )
    .expect("routed_round must monomorphize");
    monomorphize_entry(
        &checked,
        "routed_scratch_request",
        StagedBindings::default(),
        PrecisionContract::default(),
    )
    .expect("routed_scratch_request must monomorphize");
    monomorphize_entry(
        &checked,
        "routed_scratch_grids",
        StagedBindings::default(),
        PrecisionContract::default(),
    )
    .expect("routed_scratch_grids must monomorphize");
}

const WITNESS_5_SAMPLE_AND_TOPK: &str = r#"
enum SampleStatus { Ok, NoCompeting, NonFinite }

exact fn sample_rows<dim SX, dim V>(
    logits: &[SX, V] f32,
    mask:   Option<&[SX, (V + 31) / 32] u32>,
    draws:  &[SX, 6] u32,
    tokens: &mut [SX] Option<Index<V>>,
    status: &mut [SX] SampleStatus,
) {
    par for row in 0..SX {
        let use_gumbel = draws[row, 0] == 1u32;
        let seed       = (draws[row, 1], draws[row, 2]);
        let step       = (draws[row, 3], draws[row, 4], draws[row, 5]);
        let (bad, best) = reduce(
            (bad: Or, best: ArgMaxTieLowest),
            prune_when(GumbelPhiloxUpperBound(16.75f32))
        ) for token in 0..V {
            let value = logits[row, token];
            let is_bad = value != value || value == inf;
            let admitted = !is_bad && value > -inf && (
                if let Some(m) = mask {
                    ((m[row, token / 32] >> (token % 32)) & 1u32) != 0u32
                } else { true }
            );
            let best_elem = if admitted {
                let cand = if use_gumbel {
                    gumbel_candidate(value, seed, step, token)
                } else {
                    exact_candidate(value)
                };
                Some((cand.bounded_score, token))
            } else { None };
            (is_bad, best_elem)
        };

        if bad {
            tokens[row] = None;
            status[row] = SampleStatus::NonFinite;
        } else if let Some((_, winner)) = best {
            tokens[row] = Some(winner);
            status[row] = SampleStatus::Ok;
        } else {
            tokens[row] = None;
            status[row] = SampleStatus::NoCompeting;
        }
    }
}

exact fn draft_top_k<dim M, dim V, const K: u32>(
    logits:     &[M, V] f32,
    candidates: &mut [M, K] Option<Index<V>>,
    unary:      &mut [M, K] f32,
) where K >= 1, K <= 64 {
    par for row in 0..M {
        let top = reduce(TopK<K, LowestIndex, CanonicalPosZero, ExcludeNaN>)
            for token in 0..V
        {
            (logits[row, token], token)
        };
        for rank in 0..K {
            candidates[row, rank] = top[rank].index;
            unary[row, rank]      = top[rank].value;
        }
    }
}
"#;

#[test]
fn witness_5_sample_rows_and_draft_top_k_parse_check_monomorph() {
    let checked = parse_and_check(WITNESS_5_SAMPLE_AND_TOPK).expect("witness 5 must pass check");
    assert!(checked.entries["sample_rows"].exact_floors.whole_entry);
    assert!(checked.entries["draft_top_k"].exact_floors.whole_entry);

    let mut sb = StagedBindings::default();
    sb.optional_ports.insert("mask".into(), false);
    monomorphize_entry(&checked, "sample_rows", sb, PrecisionContract::default())
        .expect("sample_rows must monomorphize");

    let mut tb = StagedBindings::default();
    tb.consts.insert("K".into(), ConstValue::U32(8));
    monomorphize_entry(&checked, "draft_top_k", tb, PrecisionContract::default())
        .expect("draft_top_k must monomorphize");
}

const WITNESS_6_POOL_ROWS: &str = r#"
enum PoolMode { Mean, SoftmaxGated }
enum PoolNorm { Pooled, Token }

fn pool_rows<
    dim M, dim TW, dim TB, dim W, dim R,
    const RATE: u32, const MODE: PoolMode, const NORM: PoolNorm, const ROUND_IN_ACT: bool,
    A: Float, Y: Float,
>(
    u:                   &[M, W] f32,
    g:                   Option<&[M, W] f32>,
    position:            Option<&[RATE, W] f32>,
    norm:                &[W] f32,
    bias:                Option<&[W] f32>,
    coordinates:         &[M, 4] i32,
    window_visible:      &[M, R] Range<TW>,
    window_destinations: &[M] Option<Index<TW>>,
    block_destinations:  &[M] Option<Index<TB>>,
    window_rows:         &mut [TW, 2, W] f32 @ Slab(win_slab),
    window_coordinates:  &mut [TW, 4] i32 @ Slab(win_slab),
    block_rows:          &mut [TB, W] Y @ Slab(blk_slab),
    win_slab:            u32,
    blk_slab:            u32,
    eps:                 f32,
    latent:              &mut [M, W] f32,
    latent_rows:         &mut [M] Option<Index<TB>>,
    latent_coordinates:  &mut [M, 4] i32,
) where RATE >= 2,
        unique_present(block_destinations),
        (MODE == PoolMode::SoftmaxGated) == g.is_some() {
    for row in 0..M {
        if let Some(dst) = window_destinations[row] {
            let normed = if NORM == PoolNorm::Token {
                layer_norm(u[row, ..], norm, bias.unwrap(), eps)
            } else { u[row, ..] };
            window_rows[dst, 0, ..] = normed;
            if MODE == PoolMode::SoftmaxGated {
                window_rows[dst, 1, ..] = g.unwrap()[row, ..];
            }
            window_coordinates[dst, ..] = coordinates[row, ..];
        }
    }

    publish(window_rows, window_coordinates);

    par for row in 0..M {
        if let (Some(blk_dst), Some(members)) = (
            block_destinations[row],
            last_k_checked<RATE - 1>(chain(window_visible[row, ..])),
        ) {
            let origin = window_coordinates[members[0], ..];

            let rotated: [W] f32 = par for c in 0..W {
                let raw_pooled = match MODE {
                    PoolMode::Mean => {
                        let s: f32 = reduce(Sum) for m in 0..(RATE - 1) { window_rows[members[m], 0, c] }
                                   + token_u(u[row, c], norm[c], bias, eps);
                        s / f32(RATE)
                    }
                    PoolMode::SoftmaxGated => {
                        softmax_pool_channel(members, window_rows, u, g.unwrap(), position, row, c)
                    }
                };
                let p_held = if ROUND_IN_ACT { f32(A(raw_pooled)) } else { raw_pooled };
                let l_val  = if NORM == PoolNorm::Pooled {
                    rms_norm_elem(p_held, norm[c], eps)
                } else { p_held };
                let l_held = if ROUND_IN_ACT { f32(A(l_val)) } else { l_val };

                latent[row, c] = l_held;
                let rot = rotate_elem(l_held, origin, c);
                if ROUND_IN_ACT { f32(A(rot)) } else { rot }
            };

            block_rows[blk_dst, ..] = encode<Y>(rotated);
            latent_rows[row] = Some(blk_dst);
            latent_coordinates[row, ..] = origin;
        } else {
            latent_rows[row] = None;
            latent[row, ..] = zeros;
            latent_coordinates[row, ..] = zeros;
        }
    }
}
"#;

#[test]
fn witness_6_pool_rows_parse_check_monomorph() {
    let checked = parse_and_check(WITNESS_6_POOL_ROWS).expect("witness 6 must pass check");
    let mut b = StagedBindings::default();
    b.consts.insert("RATE".into(), ConstValue::U32(2));
    b.consts.insert(
        "MODE".into(),
        ConstValue::EnumVariant {
            enum_name: "PoolMode".into(),
            ordinal: 0,
        },
    );
    b.consts.insert(
        "NORM".into(),
        ConstValue::EnumVariant {
            enum_name: "PoolNorm".into(),
            ordinal: 0,
        },
    );
    b.consts.insert("ROUND_IN_ACT".into(), ConstValue::Bool(true));
    b.reprs.insert("A".into(), f16_repr());
    b.reprs.insert("Y".into(), f16_repr());
    b.optional_ports.insert("g".into(), false);
    b.optional_ports.insert("position".into(), false);
    b.optional_ports.insert("bias".into(), false);

    let mono = monomorphize_entry(&checked, "pool_rows", b, PrecisionContract::default())
        .expect("pool_rows must monomorphize");
    assert!(!block_mentions_ident(&mono.specialized_body, "MODE"));
    assert!(!block_mentions_ident(&mono.specialized_body, "NORM"));
    assert!(!block_mentions_ident(&mono.specialized_body, "ROUND_IN_ACT"));
}

// ===========================================================================
// Positive Test: Declarative Multi-Plane `repr AffineK8: Numeric { ... }`
// ===========================================================================

const DECLARATIVE_REPR_AFFINE_K8: &str = r#"
struct AffineCoeff { scale: f16, zero: f16 }

repr AffineK8: Numeric {
    group = 32;
    plane codes:  [8] u32;
    plane coeffs: AffineCoeff;

    fn decode(self) -> [32] f32 {
        let s = f32(self.coeffs.scale);
        let z = f32(self.coeffs.zero);
        par for i in 0..32 {
            let byte = (self.codes[i / 4] >> ((i % 4) * 8)) & 0xffu32;
            f32(byte) * s + z
        }
    }

    fn encode(x: [32] f32) -> Self {
        let lo = reduce(Min) for i in 0..32 { x[i] };
        let hi = reduce(Max) for i in 0..32 { x[i] };
        let scale = f16((hi - lo) / 255.0);
        let zero  = f16(lo);
        let inv   = if f32(scale) > 0.0 { 1.0 / f32(scale) } else { 0.0 };
        let codes: [8] u32 = par for w in 0..8 {
            reduce(BitOr) for b in 0..4 {
                let q = u32(clamp(round((x[w * 4 + b] - f32(zero)) * inv), 0.0, 255.0));
                q << (b * 8)
            }
        };
        Self { codes, coeffs: AffineCoeff { scale, zero } }
    }
}
"#;

#[test]
fn declarative_repr_affine_k8_parses_and_checks() {
    let checked =
        parse_and_check(DECLARATIVE_REPR_AFFINE_K8).expect("declarative repr AffineK8 must parse and check");
    let r = checked.reprs.get("AffineK8").expect("AffineK8 registered");
    assert_eq!(r.group, Some(32));
    assert_eq!(r.planes.len(), 2);
    assert_eq!(r.planes[0].name, "codes");
    assert_eq!(r.planes[1].name, "coeffs");
    assert_eq!(r.methods.len(), 2);
    assert_eq!(r.methods[0].name, "decode");
    assert_eq!(r.methods[1].name, "encode");
}

// ===========================================================================
// Negative Tests (a) - (i)
// ===========================================================================

#[test]
fn neg_a_par_for_write_through_non_unique_opt_index_rejected() {
    let src = r#"
    fn bad_non_unique<dim M, dim T, dim W>(
        src: &[M, W] f32,
        window_destinations: &[M] Option<Index<T>>,
        dst: &mut [T, W] f32,
    ) {
        par for row in 0..M {
            if let Some(d) = window_destinations[row] {
                dst[d, ..] = src[row, ..];
            }
        }
    }
    "#;
    let ast = parse_module(src).expect("parses");
    let err = check_module(src, &ast).expect_err("must reject non-unique par write");
    assert!(
        matches!(
            err,
            CheckError::NonUniqueParWrite {
                ref view,
                ref index_source,
                ..
            } if view == "dst" && index_source == "window_destinations"
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn neg_b_sub_granularity_packed_write_collision_rejected() {
    let src = r#"
    fn bad_packed_write<dim T, dim KV, dim W>(
        fresh_k: &[T, KV, W] f32,
        history_k: &mut [T, KV, W] AffineK8,
    ) {
        par for (t, kv, c) in (0..T, 0..KV, 0..W) {
            history_k[t, kv, c] = fresh_k[t, kv, c];
        }
    }
    "#;
    let ast = parse_module(src).expect("parses");
    let err = check_module(src, &ast).expect_err("must reject sub-granularity packed write");
    assert!(
        matches!(
            err,
            CheckError::SubGranularityParWrite {
                ref view,
                axis: 2,
                required_granule: 32,
                ..
            } if view == "history_k"
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn neg_c_unretired_leaked_linear_lease_rejected() {
    let src = r#"
    exact fn bad_leak<dim FLIGHT, dim LANES>(
        ring: &Ring<FLIGHT, LANES, AskPayload>,
        slot: Index<FLIGHT>,
        epoch: u64,
    ) {
        let ticket: Lease<AskPayload, InFlight> = ring.signal(slot, 0, epoch);
    }
    "#;
    let ast = parse_module(src).expect("parses");
    let err = check_module(src, &ast).expect_err("must reject leaked linear lease");
    assert!(
        matches!(
            err,
            CheckError::LeakedLease {
                ref name,
                ref payload,
                state: LeaseState::InFlight,
                ..
            } if name == "ticket" && payload == "AskPayload"
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn neg_d_ring_receiver_await_and_wrong_lease_state_rejected() {
    // 1. Ring-receiver `.await(ticket)` is rejected (must use token-receiver `ticket.await()`).
    let src_ring_await = r#"
    exact fn bad_ring_await<dim FLIGHT, dim LANES>(
        round_ring: &Ring<FLIGHT, LANES, RoundBundle>,
        site_ticket: Lease<SitePayload, InFlight>,
    ) {
        round_ring.await(site_ticket);
    }
    "#;
    let ast = parse_module(src_ring_await).expect("parses");
    let err = check_module(src_ring_await, &ast).expect_err("must reject ring.await(ticket)");
    assert!(
        matches!(err, CheckError::InvalidRingCall { ref method, .. } if method == "await"),
        "unexpected error: {err:?}"
    );

    // 2. Retiring an InFlight lease directly without awaiting is rejected.
    let src_wrong_state = r#"
    exact fn bad_retire_inflight<dim FLIGHT, dim LANES>(
        site_ticket: Lease<SitePayload, InFlight>,
    ) {
        site_ticket.retire();
    }
    "#;
    let ast2 = parse_module(src_wrong_state).expect("parses");
    let err2 = check_module(src_wrong_state, &ast2).expect_err("must reject retiring InFlight lease");
    assert!(
        matches!(
            err2,
            CheckError::InvalidLeaseState {
                ref name,
                expected: LeaseState::Ready,
                found: LeaseState::InFlight,
                ..
            } if name == "site_ticket"
        ),
        "unexpected error: {err2:?}"
    );
}

#[test]
fn neg_e_gumbel_plus_100_prune_substitution_rejected() {
    let src = r#"
    exact fn bad_prune<dim SX, dim V>(
        logits: &[SX, V] f32,
        draws:  &[SX, 6] u32,
        tokens: &mut [SX] Option<Index<V>>,
    ) {
        par for row in 0..SX {
            let seed = (draws[row, 1], draws[row, 2]);
            let step = (draws[row, 3], draws[row, 4], draws[row, 5]);
            let (bad, best) = reduce(
                (bad: Or, best: ArgMaxTieLowest),
                prune_when(GumbelPhiloxUpperBound(16.75f32))
            ) for token in 0..V {
                let value = logits[row, token];
                let is_bad = value != value || value == inf;
                let score = gumbel(value, seed, step, token) + 100.0;
                (is_bad, Some((score, token)))
            };
            tokens[row] = None;
        }
    }
    "#;
    let ast = parse_module(src).expect("parses");
    let err = check_module(src, &ast).expect_err("must reject uncertified prune score");
    assert!(
        matches!(err, CheckError::UncertifiedPruneScore { ref rule, .. } if rule == "GumbelPhiloxUpperBound"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn neg_f_ready_views_on_timed_out_arm_rejected() {
    let src = r#"
    exact fn bad_timed_out_view<dim FLIGHT, dim LANES>(
        site_ticket: Lease<SitePayload, InFlight>,
    ) {
        match site_ticket.await() {
            Ready(r) => { r.retire(); }
            TimedOut(d) => {
                publish_site(d.view());
                d.drain_and_retire();
            }
            Cancelled(d) => { d.drain_and_retire(); }
        }
    }
    "#;
    let ast = parse_module(src).expect("parses");
    let err = check_module(src, &ast).expect_err("must reject .view() on TimedOut arm");
    assert!(
        matches!(
            err,
            CheckError::PayloadViewOutsideReadyArm {
                ref lease,
                state: LeaseState::Draining,
                ..
            } if lease == "d"
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn neg_g_ring_peek_grants_zero_payload_rights() {
    let src = r#"
    exact fn bad_peek_view<dim FLIGHT, dim LANES>(
        ring: &Ring<FLIGHT, LANES, RoundBundle>,
        slot: Index<FLIGHT>,
        lane: Index<LANES>,
        epoch: u64,
    ) {
        let status = ring.peek(slot, lane, epoch);
        publish_site(status.view());
    }
    "#;
    let ast = parse_module(src).expect("parses");
    let err = check_module(src, &ast).expect_err("must reject .view() on PeekStatus");
    assert!(
        matches!(err, CheckError::PeekHasNoPayloadRights { ref name, .. } if name == "status"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn neg_h_witness_used_in_semantics_rejected() {
    let src = r#"
    fn bad_witness<dim M>(
        bound: witness &[M] f32,
        out:   &mut [M] f32,
    ) {
        par for i in 0..M {
            out[i] = bound[i];
        }
    }
    "#;
    let ast = parse_module(src).expect("parses");
    let err = check_module(src, &ast).expect_err("must reject witness used in semantics");
    assert!(
        matches!(err, CheckError::WitnessUsedInSemantics { ref name, .. } if name == "bound"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn neg_i_removed_legacy_syntax_rejected() {
    // 1. Lowercase reduction law rejected
    assert!(parse_module("fn f<dim M>(x: &[M] f32) { let s = reduce(sum) for i in 0..M { x[i] }; }").is_err());
    // 2. `T?` optional suffix rejected
    assert!(parse_module("fn f<dim M>(x: &[M] Index<M>?) {}").is_err());
    // 3. `repr` keyword inside `<...>` rejected
    assert!(parse_module("fn f<dim M, repr A: Float>(x: &[M] A) {}").is_err());
    // 4. `;` group separator inside `<...>` rejected (plain commas only)
    assert!(parse_module("fn f<dim M; A: Float>(x: &[M] A) {}").is_err());
    // 5. `and`/`or` keywords rejected
    assert!(parse_module("fn f(a: bool, b: bool) { let c = a and b; }").is_err());
    // 6. `if const` rejected
    assert!(parse_module("fn f<const C: bool>() { let x = if const C { 1 } else { 0 }; }").is_err());
}

// ===========================================================================
// AST inspection helpers for auto-specialization / DCE verification
// ===========================================================================

fn block_mentions_ident(b: &Block, target: &str) -> bool {
    b.stmts.iter().any(|s| stmt_mentions_ident(s, target))
        || b.tail
            .as_ref()
            .is_some_and(|e| expr_mentions_ident(e, target))
}

fn stmt_mentions_ident(s: &Stmt, target: &str) -> bool {
    match s {
        Stmt::Let { value, .. } => expr_mentions_ident(value, target),
        Stmt::Assign { target: t, value, .. } | Stmt::IntoAssign { target: t, value, .. } => {
            expr_mentions_ident(t, target) || expr_mentions_ident(value, target)
        }
        Stmt::ParFor { domain, body, .. }
        | Stmt::SeqFor { domain, body, .. }
        | Stmt::ReduceByIndex { domain, body, .. } => {
            expr_mentions_ident(domain, target) || block_mentions_ident(body, target)
        }
        Stmt::Return { value, .. } => value
            .as_ref()
            .is_some_and(|e| expr_mentions_ident(e, target)),
        Stmt::Expr { expr, .. } => expr_mentions_ident(expr, target),
        Stmt::Publish { targets, .. } => targets.iter().any(|t| t == target),
        Stmt::Collective {
            src,
            dst,
            peer_rank,
            ..
        } => {
            src == target
                || dst == target
                || peer_rank
                    .as_ref()
                    .is_some_and(|e| expr_mentions_ident(e, target))
        }
    }
}

fn expr_mentions_ident(e: &Expr, target: &str) -> bool {
    match &e.kind {
        ExprKind::Ident(s) => s == target,
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_mentions_ident(cond, target)
                || block_mentions_ident(then_branch, target)
                || else_branch
                    .as_ref()
                    .is_some_and(|eb| expr_mentions_ident(eb, target))
        }
        ExprKind::IfLet {
            scrutinee,
            then_branch,
            else_branch,
            ..
        } => {
            expr_mentions_ident(scrutinee, target)
                || block_mentions_ident(then_branch, target)
                || else_branch
                    .as_ref()
                    .is_some_and(|eb| expr_mentions_ident(eb, target))
        }
        ExprKind::Match { scrutinee, arms } => {
            expr_mentions_ident(scrutinee, target)
                || arms.iter().any(|a| expr_mentions_ident(&a.body, target))
        }
        ExprKind::Block(b)
        | ExprKind::ParFor { body: b, .. }
        | ExprKind::StreamFor { body: b, .. }
        | ExprKind::Reduce { body: b, .. }
        | ExprKind::Scan { body: b, .. } => block_mentions_ident(b, target),
        ExprKind::Contract {
            domain, lhs, rhs, ..
        } => {
            expr_mentions_ident(domain, target)
                || expr_mentions_ident(lhs, target)
                || expr_mentions_ident(rhs, target)
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_mentions_ident(lhs, target) || expr_mentions_ident(rhs, target)
        }
        ExprKind::Unary { expr, .. } => expr_mentions_ident(expr, target),
        ExprKind::Call { callee, args, .. } => {
            expr_mentions_ident(callee, target)
                || args.iter().any(|a| expr_mentions_ident(a, target))
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_mentions_ident(receiver, target)
                || args.iter().any(|a| expr_mentions_ident(a, target))
        }
        ExprKind::Index { receiver, .. } | ExprKind::Field { receiver, .. } => {
            expr_mentions_ident(receiver, target)
        }
        ExprKind::Tuple(elems) => elems.iter().any(|x| expr_mentions_ident(x, target)),
        _ => false,
    }
}

#[test]
fn par_for_invariant_outer_dst_allowed_and_varying_non_unique_rejected() {
    // Positive: `dst` comes from sequential `for item in 0..N`, invariant across `par for head in 0..KV`.
    let ok_src = r#"
    exact fn copy_rows_par<dim N, dim T, dim KV, dim W, A: Repr>(
        rows: &mut [T, KV, W] A,
        from: &[N] Option<Index<T>>,
        to:   &[N] Option<Index<T>>,
    ) {
        for item in 0..N {
            if let (Some(src), Some(dst)) = (from[item], to[item]) {
                par for head in 0..KV {
                    rows[dst, head, ..] = rows[src, head, ..];
                }
            }
        }
    }
    "#;
    let ast = parse_module(ok_src).expect("parses");
    check_module(ok_src, &ast)
        .expect("invariant outer dst + injective inner head must be accepted");

    // Negative: `dst` comes from `to[item]` where `item` is an enclosing `par for` axis -> must reject
    // and attribute the error accurately to `to` (not `from`) via tuple destructuring origin tracking.
    let bad_src = r#"
    exact fn copy_rows_bad_par<dim N, dim T, dim KV, dim W, A: Repr>(
        rows: &mut [T, KV, W] A,
        from: &[N] Option<Index<T>>,
        to:   &[N] Option<Index<T>>,
    ) {
        par for item in 0..N {
            if let (Some(src), Some(dst)) = (from[item], to[item]) {
                par for head in 0..KV {
                    rows[dst, head, ..] = rows[src, head, ..];
                }
            }
        }
    }
    "#;
    let bad_ast = parse_module(bad_src).expect("parses");
    let err = check_module(bad_src, &bad_ast)
        .expect_err("non-unique dst varying with enclosing par for axis must be rejected");
    assert!(
        matches!(
            err,
            CheckError::NonUniqueParWrite {
                ref view,
                ref index_source,
                ..
            } if view == "rows" && index_source == "to"
        ),
        "expected NonUniqueParWrite on rows via `to`, got: {err:?}"
    );
}

#[test]
fn all_32_kernels_v2_files_parse_and_check_cleanly() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../engine/kernels/kernels_v2");
    assert!(dir.is_dir(), "kernels_v2 dir must exist at {}", dir.display());
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("read kernels_v2 dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("seismic"))
        .collect();
    files.sort();
    assert_eq!(files.len(), 32, "expected 32 kernels_v2 files");
    let mut failures = Vec::new();
    for path in &files {
        let src = std::fs::read_to_string(path).expect("read seismic file");
        let name = path.file_name().unwrap().to_string_lossy();
        match parse_module(&src) {
            Err(e) => failures.push(format!("{name}: parse error: {e}")),
            Ok(ast) => {
                if let Err(e) = check_module(&src, &ast) {
                    failures.push(format!("{name}: check error: {e}"));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "kernels_v2 failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

// ===========================================================================
// Adversarial Tests: Closing ALL 8 P0 Landmines
// ===========================================================================

#[test]
fn adv_1_scoped_typechecker_rejects_fake_types_bad_ops_undeclared_idents_and_repr_methods() {
    // 1. `let x: FakeType = true + 3.14;` rejected
    let src1 = r#"
    fn bad_type<dim M>(out: &mut [M] f32) {
        let x: FakeType = true + 3.14;
        par for i in 0..M { out[i] = 0.0; }
    }
    "#;
    let ast1 = parse_module(src1).expect("parses");
    assert!(matches!(
        check_module(src1, &ast1),
        Err(CheckError::UnknownType { ref name, .. }) if name == "FakeType"
    ));

    // 2. `true + 3.14` rejected even with valid `f32` annotation
    let src2 = r#"
    fn bad_binop<dim M>(out: &mut [M] f32) {
        let x: f32 = true + 3.14;
        par for i in 0..M { out[i] = x; }
    }
    "#;
    let ast2 = parse_module(src2).expect("parses");
    assert!(matches!(
        check_module(src2, &ast2),
        Err(CheckError::InvalidBinaryOp { .. })
    ));

    // 3. Undeclared identifier rejected
    let src3 = r#"
    fn bad_ident<dim M>(out: &mut [M] f32) {
        par for i in 0..M { out[i] = totally_undeclared_var; }
    }
    "#;
    let ast3 = parse_module(src3).expect("parses");
    assert!(matches!(
        check_module(src3, &ast3),
        Err(CheckError::UnknownIdent { ref name, .. }) if name == "totally_undeclared_var"
    ));

    // 4. `ReprDecl.methods` body checked (undeclared ident inside repr method rejected)
    let src4 = r#"
    repr BadRepr: Numeric {
        group = 32;
        plane codes: [8] u32;
        fn decode(self) -> [32] f32 {
            par for i in 0..32 { missing_in_repr_method }
        }
    }
    "#;
    let ast4 = parse_module(src4).expect("parses");
    assert!(matches!(
        check_module(src4, &ast4),
        Err(CheckError::UnknownIdent { ref name, .. }) if name == "missing_in_repr_method"
    ));

    // 5. `ConstDecl` type mismatch rejected
    let src5 = "const BAD_CONST: u32 = true;";
    let ast5 = parse_module(src5).expect("parses");
    assert!(matches!(
        check_module(src5, &ast5),
        Err(CheckError::TypeMismatch { .. })
    ));

    // 6. `where false || unique_present(dst)` must NOT grant uniqueness!
    let src6 = r#"
    fn bad_or_unique<dim M, dim T>(
        dst_idx: &[M] Index<T>,
        out: &mut [T] f32,
    ) where false || unique_present(dst_idx) {
        par for i in 0..M {
            out[dst_idx[i]] = 1.0;
        }
    }
    "#;
    let ast6 = parse_module(src6).expect("parses");
    assert!(matches!(
        check_module(src6, &ast6),
        Err(CheckError::NonUniqueParWrite { ref view, ref index_source, .. })
            if view == "out" && index_source == "dst_idx"
    ));

    // 7. Unknown dimension in shape rejected (never silently defaults to 1!)
    let src7 = r#"
    fn bad_dim<dim M>(out: &mut [M, UNDECLARED_DIM] f32) {
        par for i in 0..M { out[i, 0] = 0.0; }
    }
    "#;
    let ast7 = parse_module(src7).expect("parses");
    assert!(matches!(
        check_module(src7, &ast7),
        Err(CheckError::UnknownIdent { ref name, .. }) if name == "UNDECLARED_DIM"
    ));

    // 8. WITNESS_5 `draft_top_k` `candidates: &mut [M, K]` preserves symbolic `K`, NOT constant `1`!
    let checked5 = parse_and_check(WITNESS_5_SAMPLE_AND_TOPK).expect("witness 5 checks");
    let topk = &checked5.entries["draft_top_k"];
    let cand_param = topk
        .parameters
        .iter()
        .find(|p| p.name == "candidates")
        .unwrap();
    if let super::types::ParameterKindV2::View(vt) = &cand_param.kind {
        if let super::types::ViewDomain::Rectangular(dims) = &vt.domain {
            assert_eq!(dims.len(), 2);
            assert_eq!(
                topk.arena.free_symbols(dims[1].into()).len(),
                1,
                "candidates shape axis 1 (`K`) must keep its real symbol K, NOT collapse to constant 1!"
            );
        } else {
            panic!("expected rectangular domain");
        }
    } else {
        panic!("expected View parameter");
    }
}

#[test]
fn adv_2_par_for_positive_injectivity_rejects_all_8_race_bypasses() {
    let cases = [
        (
            "constant index out[0]",
            r#"fn f<dim M>(out: &mut [M] f32) { par for i in 0..M { out[0] = 1.0; } }"#,
        ),
        (
            "multiply by zero out[i * 0]",
            r#"fn f<dim M>(out: &mut [M] f32) { par for i in 0..M { out[i * 0] = 1.0; } }"#,
        ),
        (
            "division out[i / 4]",
            r#"fn f<dim M>(out: &mut [M] f32) { par for i in 0..M { out[i / 4] = 1.0; } }"#,
        ),
        (
            "remainder out[i % 2]",
            r#"fn f<dim M>(out: &mut [M] f32) { par for i in 0..M { out[i % 2] = 1.0; } }"#,
        ),
        (
            "sum of par vars out[i + j]",
            r#"fn f<dim M, dim N>(out: &mut [M + N] f32) { par for (i, j) in (0..M, 0..N) { out[i + j] = 1.0; } }"#,
        ),
        (
            "non-Index<N> indirect u32 table",
            r#"fn f<dim M>(idx: &[M] u32, out: &mut [M] f32) { par for i in 0..M { out[idx[i]] = 1.0; } }"#,
        ),
        (
            "whole-view write out = val",
            r#"fn f<dim M>(val: &[M] f32, out: &mut [M] f32) { par for i in 0..M { out = val; } }"#,
        ),
        (
            "RangeSlice overlap out[i..i + 4]",
            r#"fn f<dim M>(src: &[4] f32, out: &mut [M] f32) { par for i in 0..M { out[i..i + 4] = src[..]; } }"#,
        ),
        (
            "let-aliased view write",
            r#"fn f<dim M>(out: &mut [M] f32) { let alias = out; par for i in 0..M { alias[0] = 1.0; } }"#,
        ),
        (
            "nested par for shadow erasure",
            r#"fn f<dim M, dim N>(out: &mut [N] f32) { par for i in 0..M { par for i in 0..N { out[i] = 1.0; } } }"#,
        ),
    ];

    for (label, src) in cases {
        let ast = parse_module(src).unwrap_or_else(|e| panic!("{label} parse failed: {e}"));
        let err = check_module(src, &ast)
            .expect_err(&format!("{label} MUST be rejected by positive injectivity checker"));
        assert!(
            matches!(
                err,
                CheckError::NonInjectiveParWrite { .. } | CheckError::NonUniqueParWrite { .. }
            ),
            "{label}: expected NonInjectiveParWrite or NonUniqueParWrite, got {err:?}"
        );
    }

    // Packed RangeSlice write on AffineK8 must be rejected with SubGranularityParWrite
    let packed_slice_src = r#"
    fn f<dim T, dim W>(src: &[4] f32, hk: &mut [T, W] AffineK8) {
        par for t in 0..T {
            hk[t, 0..4] = src[..];
        }
    }
    "#;
    let ast = parse_module(packed_slice_src).expect("parses");
    assert!(matches!(
        check_module(packed_slice_src, &ast),
        Err(CheckError::SubGranularityParWrite { .. })
    ));

    // Generic `T: Numeric` element-wise par write tightens bound to `DenseOnly` -> rejects `q4_k` at monomorph!
    let generic_num_src = r#"
    fn elem_write<dim M, dim W, T: Numeric>(src: &[M, W] f32, dst: &mut [M, W] T) {
        par for (m, w) in (0..M, 0..W) {
            dst[m, w] = T(src[m, w]);
        }
    }
    "#;
    let checked = parse_and_check(generic_num_src).expect("checks");
    let mut bad_b = StagedBindings::default();
    bad_b.reprs.insert("T".into(), q4_k_repr());
    let mono_err = monomorphize_entry(&checked, "elem_write", bad_b, PrecisionContract::default())
        .expect_err("generic T: Numeric written element-wise must reject packed q4_k at monomorph");
    assert!(matches!(
        mono_err,
        super::monomorph::MonomorphError::ReprBoundViolation { ref name, .. } if name == "T"
    ));
    let mut ok_b = StagedBindings::default();
    ok_b.reprs.insert("T".into(), f16_repr());
    monomorphize_entry(&checked, "elem_write", ok_b, PrecisionContract::default())
        .expect("dense f16 must succeed");
}

#[test]
fn adv_3_linear_lease_typestate_closes_all_11_bypasses() {
    let cases = [
        (
            "single-branch if lease leak",
            r#"
            exact fn f(cond: bool, r: Lease<SitePayload, Ready>) {
                if cond { r.retire(); }
            }
            "#,
        ),
        (
            "loop outer lease double-retire (for)",
            r#"
            exact fn f<dim N>(r: Lease<SitePayload, Ready>) {
                for i in 0..N { r.retire(); }
            }
            "#,
        ),
        (
            "loop outer lease double-retire (par for)",
            r#"
            exact fn f<dim N>(r: Lease<SitePayload, Ready>) {
                par for i in 0..N { r.retire(); }
            }
            "#,
        ),
        (
            "shadowing live lease",
            r#"
            exact fn f(r: Lease<SitePayload, Ready>) {
                let r = 42u32;
            }
            "#,
        ),
        (
            "let _ drops lease",
            r#"
            exact fn f<dim F, dim L>(ring: &Ring<F, L, AskPayload>, slot: Index<F>, epoch: u64) {
                let _ = ring.signal(slot, 0, epoch);
            }
            "#,
        ),
        (
            "tuple wildcard drops lease",
            r#"
            exact fn f(r: Lease<SitePayload, Ready>) {
                let (a, _) = (1u32, r);
            }
            "#,
        ),
        (
            "bare ticket.await() drops AwaitOutcome",
            r#"
            exact fn f(ticket: Lease<SitePayload, InFlight>) {
                ticket.await();
            }
            "#,
        ),
        (
            "bare stream for drops AwaitOutcome",
            r#"
            exact fn f(ticket: Lease<SitePayload, InFlight>) {
                stream for item in ticket { };
            }
            "#,
        ),
        (
            "Ready(_) drops Ready lease",
            r#"
            exact fn f(ticket: Lease<SitePayload, InFlight>) {
                match ticket.await() {
                    Ready(_) => {}
                    TimedOut(d) => { d.drain_and_retire(); }
                    Cancelled(d) => { d.drain_and_retire(); }
                }
            }
            "#,
        ),
        (
            "non-Ident receiver ({ ticket }).await() drops AwaitOutcome",
            r#"
            exact fn f(ticket: Lease<SitePayload, InFlight>) {
                ({ ticket }).await();
            }
            "#,
        ),
        (
            "non-Ident receiver ({ d }).view() in TimedOut arm",
            r#"
            exact fn f(ticket: Lease<SitePayload, InFlight>) {
                match ticket.await() {
                    Ready(r) => { r.retire(); }
                    TimedOut(d) => { publish_site(({ d }).view()); d.drain_and_retire(); }
                    Cancelled(d) => { d.drain_and_retire(); }
                }
            }
            "#,
        ),
    ];

    for (label, src) in cases {
        let ast = parse_module(src).unwrap_or_else(|e| panic!("{label} parse failed: {e}"));
        assert!(
            check_module(src, &ast).is_err(),
            "{label} MUST be rejected by linear typestate checker"
        );
    }

    // Positive: diverging `return` branch does not conflict with continuing branch!
    let ok_diverge = r#"
    exact fn ok_early_return(cond: bool, r: Lease<SitePayload, Ready>) {
        if cond {
            r.retire();
            return;
        }
        r.retire();
    }
    "#;
    parse_and_check(ok_diverge).expect("diverging early return retiring lease must be accepted");
}

#[test]
fn adv_4_monomorph_fixes_const_i32_shadowing_selection_capacity_schema_and_precision_hash() {
    // 1. `CONST_I32 == 0` preserves live `then` branch (no u32 coercion bug!)
    //    AND lexical shadowing `let K = 99u32;` is NOT overwritten by staged const `K`!
    //    AND `if let None = OPT` takes `then` when absent!
    let src = r#"
    fn test_dce<dim M, const CONST_I32: i32, const K: u32, const OPT: Option<i32>>(
        out: &mut [M] i32,
    ) {
        let a = if CONST_I32 == 0 { 111i32 } else { 222i32 };
        let b = if let None = OPT { 333i32 } else { 444i32 };
        let K = 99i32;
        let c = K;
        par for i in 0..M {
            out[i] = a + b + c;
        }
    }
    "#;
    let checked = parse_and_check(src).expect("checks");
    let mut bindings = StagedBindings::default();
    bindings.consts.insert("CONST_I32".into(), ConstValue::I32(0));
    bindings.consts.insert("K".into(), ConstValue::U32(8));
    let mono = monomorphize_entry(&checked, "test_dce", bindings, PrecisionContract::default())
        .expect("monomorphizes");
    let body_debug = format!("{:?}", mono.specialized_body);
    assert!(
        body_debug.contains("IntLit(111"),
        "CONST_I32 == 0 must preserve `then` branch (111i32), got: {body_debug}"
    );
    assert!(
        !body_debug.contains("IntLit(222"),
        "CONST_I32 == 0 must eliminate `else` branch (222i32)"
    );
    assert!(
        body_debug.contains("IntLit(333"),
        "`if let None = OPT` with absent OPT must preserve `then` branch (333i32)"
    );
    assert!(
        !body_debug.contains("IntLit(8"),
        "shadowed `let K = 99i32; let c = K;` must NOT substitute staged K = 8!"
    );

    // 2. Valid AST emission for `-1i32`, `NaN`, `inf`
    let neg_src = r#"
    fn test_emit<dim M, const NEG: i32, const NAN_C: f32, const INF_C: f32>(
        out: &mut [M] f32,
    ) {
        let n = NEG;
        let x = NAN_C + INF_C;
        par for i in 0..M { out[i] = x + f32(n); }
    }
    "#;
    let checked_neg = parse_and_check(neg_src).expect("checks");
    let mut b_neg = StagedBindings::default();
    b_neg.consts.insert("NEG".into(), ConstValue::I32(-1));
    b_neg.consts.insert("NAN_C".into(), ConstValue::from_f32(f32::NAN));
    b_neg.consts.insert("INF_C".into(), ConstValue::from_f32(f32::INFINITY));
    let mono_neg = monomorphize_entry(&checked_neg, "test_emit", b_neg, PrecisionContract::default())
        .expect("monomorphizes");
    let dbg_neg = format!("{:?}", mono_neg.specialized_body);
    assert!(dbg_neg.contains("op: Neg"), "-1i32 must emit Unary::Neg, got: {dbg_neg}");
    assert!(dbg_neg.contains("op: Div"), "NaN must emit 0.0 / 0.0, got: {dbg_neg}");
    assert!(dbg_neg.contains("Inf"), "inf must emit ExprKind::Inf, got: {dbg_neg}");

    // 3. `SelectionCapacity` kept with remaining span when 1 of 2 optional spans is absent!
    let sel_src = r#"
    fn test_sel<dim M, dim T, dim R, dim B>(
        vis: Option<&[M, R] Range<T>>,
        fresh: &[M] Range<M>,
        block_rows: u32,
        out: &mut [M] f32,
    ) where selection_capacity(vis, fresh, block_rows, B * 32) {
        par for i in 0..M { out[i] = 0.0; }
    }
    "#;
    let checked_sel = parse_and_check(sel_src).expect("checks");
    let mut b_sel = StagedBindings::default();
    b_sel.optional_ports.insert("vis".into(), false);
    let mono_sel = monomorphize_entry(&checked_sel, "test_sel", b_sel, PrecisionContract::default())
        .expect("monomorphizes");
    let sel_ob = mono_sel
        .entry
        .schema
        .bind_obligations
        .iter()
        .find_map(|o| match o {
            BindObligation::SelectionCapacity { span_params, .. } => Some(span_params),
            _ => None,
        })
        .expect("SelectionCapacity MUST be kept when 1 of 2 spans is still present!");
    assert_eq!(sel_ob.len(), 1, "absent `vis` must be filtered out, leaving `fresh`");

    // 4. `CallSchemaV2`: `bindings.reprs` substituted, `aliases` & `results` populated,
    //    `ReprBound` enforced, and full `PrecisionContract` hashed into `StableEntryId`!
    let checked1 = parse_and_check(WITNESS_1_DENSE_EXPAND).expect("witness 1");
    let mut bad_float_b = StagedBindings::default();
    bad_float_b.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0,
        },
    );
    bad_float_b.reprs.insert("A".into(), q4_k_repr()); // A: Float -> DenseOnly!
    bad_float_b.reprs.insert("NW".into(), f32_repr());
    bad_float_b.reprs.insert("GW".into(), q4_k_repr());
    bad_float_b.reprs.insert("UW".into(), q4_k_repr());
    assert!(
        matches!(
            monomorphize_entry(&checked1, "dense_expand", bad_float_b, PrecisionContract::default()),
            Err(super::monomorph::MonomorphError::ReprBoundViolation { ref name, .. }) if name == "A"
        ),
        "A: Float must reject quantized q4_k"
    );

    let mut ok_b = StagedBindings::default();
    ok_b.consts.insert(
        "ACT".into(),
        ConstValue::EnumVariant {
            enum_name: "GluActivation".into(),
            ordinal: 0,
        },
    );
    ok_b.reprs.insert("A".into(), f16_repr());
    ok_b.reprs.insert("NW".into(), f32_repr());
    ok_b.reprs.insert("GW".into(), q4_k_repr());
    ok_b.reprs.insert("UW".into(), q4_k_repr());
    let p1 = PrecisionContract::relative_rms(1e-3).unwrap();
    let p2 = PrecisionContract::relative_rms(1e-2).unwrap();
    let m1 = monomorphize_entry(&checked1, "dense_expand", ok_b.clone(), p1).unwrap();
    let m2 = monomorphize_entry(&checked1, "dense_expand", ok_b, p2).unwrap();
    assert_ne!(
        m1.entry.identity, m2.entry.identity,
        "distinct non-Exact PrecisionContracts must produce distinct StableEntryIds"
    );
    assert!(!m1.entry.schema.aliases.is_empty(), "aliases must be populated");
    let gw_param = m1
        .entry
        .schema
        .parameters
        .iter()
        .find(|p| p.name == "gate_weight")
        .unwrap();
    if let super::types::ParameterKindV2::View(vt) = &gw_param.kind {
        assert_eq!(
            vt.elem,
            super::types::ViewElem::Packed(q4_k_repr()),
            "bindings.reprs must be substituted into parameters"
        );
    } else {
        panic!("expected View");
    }

    // `results` populated for functions with return_spec (e.g. `routed_scratch_request`)
    let checked4 = parse_and_check(WITNESS_4_ROUTED).expect("witness 4");
    let m4 = monomorphize_entry(
        &checked4,
        "routed_scratch_request",
        StagedBindings::default(),
        PrecisionContract::default(),
    )
    .unwrap();
    assert_eq!(m4.entry.schema.results.len(), 1, "CallSchemaV2::results must be populated");
}

#[test]
fn collective_stmt_parses_checks_monomorphizes_and_rejects_invalid_forms() {
    use super::types::{CollectiveOp, MemoryScope, ReduceOp};

    let valid_src = r#"
        fn tp_allreduce<dim M, dim K>(
            partial: &[M, K] f32,
            out: &mut [M, K] f32,
            peer_id: u32,
        ) {
            collective all_reduce(sum, partial, out, scope = multi_gpu);
            exact collective reduce_scatter(max, partial, out, scope = system);
            collective all_gather(partial, out);
            collective send_recv(partial, out, peer = peer_id, scope = multi_gpu);
        }
    "#;
    let checked = parse_and_check(valid_src).expect("valid collectives must check");
    let mono = monomorphize_entry(
        &checked,
        "tp_allreduce",
        StagedBindings::default(),
        PrecisionContract::default(),
    )
    .expect("valid collectives must monomorphize");

    assert_eq!(mono.specialized_body.stmts.len(), 4);
    assert!(matches!(
        &mono.specialized_body.stmts[0],
        Stmt::Collective {
            op: CollectiveOp::AllReduce(ReduceOp::Sum),
            scope: MemoryScope::MultiGpu,
            is_exact: false,
            peer_rank: None,
            ..
        }
    ));
    assert!(matches!(
        &mono.specialized_body.stmts[1],
        Stmt::Collective {
            op: CollectiveOp::ReduceScatter(ReduceOp::Max),
            scope: MemoryScope::System,
            is_exact: true,
            ..
        }
    ));
    assert!(matches!(
        &mono.specialized_body.stmts[2],
        Stmt::Collective {
            op: CollectiveOp::AllGather,
            scope: MemoryScope::MultiGpu,
            ..
        }
    ));
    assert!(matches!(
        &mono.specialized_body.stmts[3],
        Stmt::Collective {
            op: CollectiveOp::SendRecv,
            peer_rank: Some(_),
            scope: MemoryScope::MultiGpu,
            ..
        }
    ));

    let check_raw = |src: &str| {
        let ast = parse_module(src).expect("must parse");
        check_module(src, &ast)
    };

    // Reject immutable destination
    let bad_dst = r#"
        fn bad<dim M>(a: &[M] f32, b: &[M] f32) {
            collective all_reduce(sum, a, b);
        }
    "#;
    assert!(matches!(
        check_raw(bad_dst),
        Err(CheckError::ImmutableViewWrite { .. })
    ));

    // Reject send_recv without peer
    let bad_send_recv = r#"
        fn bad<dim M>(a: &[M] f32, b: &mut [M] f32) {
            collective send_recv(a, b, scope = multi_gpu);
        }
    "#;
    assert!(matches!(
        check_raw(bad_send_recv),
        Err(CheckError::InvalidCollective { .. })
    ));

    // Reject all_reduce with extraneous peer
    let bad_peer = r#"
        fn bad<dim M>(a: &[M] f32, b: &mut [M] f32, p: u32) {
            collective all_reduce(sum, a, b, peer = p);
        }
    "#;
    assert!(matches!(
        check_raw(bad_peer),
        Err(CheckError::InvalidCollective { .. })
    ));

    // Reject send_recv with CTA scope
    let bad_scope = r#"
        fn bad<dim M>(a: &[M] f32, b: &mut [M] f32, p: u32) {
            collective send_recv(a, b, peer = p, scope = cta);
        }
    "#;
    assert!(matches!(
        check_raw(bad_scope),
        Err(CheckError::InvalidCollective { .. })
    ));
}
