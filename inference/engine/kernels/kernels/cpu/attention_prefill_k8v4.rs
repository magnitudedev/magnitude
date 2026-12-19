// attention_prefill_k8v4 on CPU (contract and portable body in
// attention.seismic): `attention_prefill`'s launches over affine K8/V4
// history. `prepare` appends the row's prepared key and value encoded, then
// leaves them in the fresh rows' scratch as history will hold them (encoded
// and decoded back), so a row's result does not depend on how many rows share
// the launch; `attend`, per (block of rows, kv head) as the dense entry's,
// decodes each history key and value (code * scale + zero, F32) as it
// absorbs them. Head widths are whole affine groups
// (the declaration's `where`), so every vector has at least one group.

use lib::attention::attention::{self, Form, Layout, Online, BLOCK, KEY_BITS, VALUE_BITS};
use lib::core::spans;
use seismic::cpu::slab::SlabTensor;

#[inline(always)]
fn form<E: Elements>(cx: &Context<'_, E>) -> Form {
    Form::new(
        cx.dim_kv(),
        cx.dim_g(),
        cx.dim_p(),
        cx.dim_s(),
        cx.dim_i(),
        cx.dim_u(),
        cx.dim_f(),
        cx.dim_nq(),
        cx.dim_n(),
        cx.dim_nv(),
        Layout::new(cx.dim_ra(), cx.dim_rt()),
        cx.dim_ro(),
        cx.dim_vk(),
    )
    .affine()
}

#[inline(always)]
fn attention_prefill_k8v4_prepare<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    let row = group[0] as usize;
    let form = form(cx);
    let (g, w, kv, m) = (form.heads.g, form.heads.w, form.heads.kv, cx.dim_m() as usize);
    let angles = seismic::cpu::tensor::floats(shared, 2 * form.heads.p);
    let (cosines, sines) = angles.split_at_mut(form.heads.p);
    attention::scaled_angles(
        cx.arg_coordinates().row([row, 0]),
        cx.arg_rotary_components().row([0]),
        cx.arg_rotary_frequencies().row([0]),
        cx.arg_rotary_amplitudes().row([0]),
        cosines,
        sines,
    );
    let (query_norm, key_norm, value_norm) = (cx.arg_query_norm(), cx.arg_key_norm(), cx.arg_value_norm());
    let (query, query_norm) = (cx.arg_query(), form.query_norm.then(|| query_norm.row([0, 0])));
    for kv_head in 0..kv {
        // SAFETY: each work item writes its own row of each kv head's queries.
        let queries = unsafe { cx.scratch_queries().slice_mut::<f32>(4 * (kv_head * m + row) * g * w, g * w) };
        attention::prepare_queries::<E::A>(
            form,
            kv_head * g,
            g,
            |head| query.row([row, head, 0]),
            query_norm,
            cosines,
            sines,
            cx.arg_epsilon(),
            queries,
        );
    }
    if !form.fresh {
        return;
    }
    let mut keys_tmp = [0.0f32; 4096];
    let mut values_tmp = [0.0f32; 4096];
    let mut keys_vec;
    let mut values_vec;
    let (keys, values): (&mut [f32], &mut [f32]) = if kv * w <= keys_tmp.len() {
        (&mut keys_tmp[..kv * w], &mut values_tmp[..kv * w])
    } else {
        keys_vec = vec![0.0f32; kv * w];
        values_vec = vec![0.0f32; kv * w];
        (&mut keys_vec, &mut values_vec)
    };
    let norms = (form.key_norm.then(|| key_norm.row([0, 0])), form.value_norm.then(|| value_norm.row([0, 0])));
    let (key, value) = (cx.arg_key(), cx.arg_value());
    attention::prepare_form_row::<E::A>(
        form,
        key.row([0, row, 0]),
        value.row([0, row, 0]),
        norms,
        cosines,
        sines,
        cx.arg_epsilon(),
        keys,
        values,
    );
    let destination = cx.arg_destinations().get([row]);
    if destination >= 0 {
        let destination = destination as usize;
        let slab_rows = cx.arg_slab_rows() as usize;
        let (key_codes, key_coefficients) = (
            SlabTensor::from_scalars(cx.arg_history_key_codes(), slab_rows),
            SlabTensor::from_bound(cx.arg_history_key_coefficients(), slab_rows),
        );
        let (value_codes, value_coefficients) = (
            SlabTensor::from_scalars(cx.arg_history_value_codes(), slab_rows),
            SlabTensor::from_bound(cx.arg_history_value_coefficients(), slab_rows),
        );
        for head in 0..kv {
            // SAFETY: destinations are distinct, freshly reserved history rows
            // no row of the call reads.
            unsafe {
                attention::store_affine_head(
                    &keys[head * w..][..w],
                    &values[head * w..][..w],
                    (&key_codes, &key_coefficients),
                    (&value_codes, &value_coefficients),
                    destination,
                    head,
                );
            }
        }
    }
    // The row's keys and values as the history row it becomes reads: each
    // encoded as its append encodes it, decoded back, stored contiguously
    // per KV head `[KV, M, W]` so `attend` reads fresh key/value blocks with
    // zero copy.
    for head in 0..kv {
        attention::affine_round_trip(&mut keys[head * w..][..w], KEY_BITS);
        attention::affine_round_trip(&mut values[head * w..][..w], VALUE_BITS);
        // SAFETY: each work item writes its own row of each kv head's scratch.
        unsafe {
            cx.scratch_keys()
                .slice_mut::<f32>(4 * (head * m + row) * w, w)
                .copy_from_slice(&keys[head * w..][..w]);
            cx.scratch_values()
                .slice_mut::<f32>(4 * (head * m + row) * w, w)
                .copy_from_slice(&values[head * w..][..w]);
        }
    }
}

/// Eligibility predicate governing BF16 tiled prefill attention and cached-causal
/// history folding (`kv_meta` destination-range tail) in both `pack_kv` and `attend`
/// (matches `attention.seismic`'s `when` guard `F == 1 and BF16_TILES == 1 and
/// dense_bytes(A) == 2` and `attention::attend_rows_inner`'s `amx::available()`).
#[inline(always)]
fn bf16_tiles_eligible<E: Elements>(form: Form) -> bool {
    form.fresh
        && <E::A as seismic::cpu::Element>::NAME == seismic::cpu::Bf16::NAME
        && seismic::cpu::amx::available()
}

/// Eligibility predicate governing hardware Intel AMX-BF16 pre-packed K/V panels
/// (`k_panels`/`v_panels`/`v_finite`), consumed exclusively by `Bf16TileSession`.
#[inline(always)]
fn prepack_kv_eligible<E: Elements>(form: Form) -> bool {
    bf16_tiles_eligible::<E>(form) && seismic::cpu::amx::amx_bf16_available()
}

#[inline(always)]
fn attention_prefill_k8v4_pack_kv<L: Isa, E: Elements>(_l: L, cx: &Context<'_, E>, group: [u64; 3], _shared: &mut [u8]) {
    let form = form(cx);
    if !bf16_tiles_eligible::<E>(form) {
        return;
    }
    const AMX_BLOCK: usize = 128;
    let (k_blk, kv_head) = (group[0] as usize, group[1] as usize);
    let (w, m) = (form.heads.w, cx.dim_m() as usize);
    let pos = k_blk * AMX_BLOCK;
    if pos >= m {
        return;
    }
    let k_blocks = m.div_ceil(AMX_BLOCK);
    if seismic::cpu::amx::amx_bf16_available() {
        let blk = (m - pos).min(AMX_BLOCK);
        let block_bytes = 256 * w;
        let panel_off = (kv_head * k_blocks + k_blk) * block_bytes;
        // SAFETY: prepare wrote all `[KV, M, W]` keys/values; each work item owns
        // its distinct `(kv_head, k_blk)` slice of `k_panels`, `v_panels`, `kv_meta`.
        let (k_src, v_src) = unsafe {
            (
                cx.scratch_keys().slice::<f32>(4 * (kv_head * m + pos) * w, blk * w),
                cx.scratch_values().slice::<f32>(4 * (kv_head * m + pos) * w, blk * w),
            )
        };
        let k_dst = unsafe { cx.scratch_k_panels().slice_mut::<u8>(panel_off, block_bytes) };
        let v_dst = unsafe { cx.scratch_v_panels().slice_mut::<u8>(panel_off, block_bytes) };
        let v_finite = v_src.iter().all(|v| v.is_finite());
        seismic::cpu::amx::pack_b_nt_bf16_block(k_src, blk, w, w, k_dst);
        if v_finite {
            seismic::cpu::amx::pack_b_nn_bf16_block(v_src, blk, w, w, AMX_BLOCK / 32, v_dst);
        }
        unsafe {
            cx.scratch_kv_meta().slice_mut::<u8>(kv_head * k_blocks + k_blk, 1)[0] = u8::from(v_finite);
        }
    }
    // Compute the contiguous destination range `[d0, d0 + dest_len)` ONCE
    // per launch (work item `(0, 0)`) and stash `[d0, dest_len]` as 8 LE
    // bytes at the tail of `kv_meta` so `attend` work items read it in O(1)
    // on both Intel AMX-BF16 and AMD Zen 4 AVX-512 BF16.
    if k_blk == 0 && kv_head == 0 {
        let (d0, dest_len) = if cx.dim_r() > 0 && m > 0 {
            let destinations = cx.arg_destinations();
            let d0 = destinations.get([0]);
            if d0 >= 0 {
                let mut len = 1usize;
                while len < m
                    && d0.checked_add(len as i32).is_some_and(|expected| destinations.get([len]) == expected)
                {
                    len += 1;
                }
                if d0.checked_add(len as i32).is_some() {
                    (d0, len as i32)
                } else {
                    (-1, 0)
                }
            } else {
                (-1, 0)
            }
        } else {
            (-1, 0)
        };
        unsafe {
            let tail = cx.scratch_kv_meta().slice_mut::<u8>(form.heads.kv * k_blocks, 8);
            tail[0..4].copy_from_slice(&d0.to_le_bytes());
            tail[4..8].copy_from_slice(&dest_len.to_le_bytes());
        }
    }
}

#[inline(always)]
fn attention_prefill_k8v4_attend<L: Isa, E: Elements>(l: L, cx: &Context<'_, E>, group: [u64; 3], shared: &mut [u8]) {
    // Schedule heaviest causal row blocks first (LPT) so the longest-context
    // blocks never land at the tail of the worker pool queue.
    let num_blocks = cx.groups()[0] as usize;
    let (block, kv_head) = ((num_blocks - 1) - group[0] as usize, group[1] as usize);
    let form = form(cx);
    let (g, w) = (form.heads.g, form.heads.w);
    let (m, r) = (cx.dim_m() as usize, cx.dim_r() as usize);
    let size = m.div_ceil(cx.groups()[0] as usize);
    let first = block * size;
    assert!(first < m, "row block {block} of {} past the {m} rows", cx.groups()[0]);
    let count = size.min(m - first);
    let (visible, fresh, selection) = (cx.arg_visible(), cx.arg_fresh(), cx.arg_selection());
    // Read the contiguous destination range `[d0, d0 + dest_len)` computed once
    // per launch by `pack_kv` whenever BF16 tiled attention is active (Intel
    // AMX-BF16 or AMD Zen 4 AVX-512 BF16) and history spans exist. Any trailing
    // `visible` span ending at `d0 + f_lo` inside `[d0, d0 + dest_len)` reads
    // the exact same affine-round-tripped keys/values staged in `scratch_keys`/
    // `scratch_values` (and pre-packed in `k_panels`/`v_panels` on AMX-BF16),
    // so folding that suffix into `fresh` unifies cached-causal sequences into
    // nested fresh prefixes with bit-identical BF16 reduction boundaries.
    let batch_dest = if r > 0 && m > 0 && bf16_tiles_eligible::<E>(form) {
        let k_blocks = m.div_ceil(128);
        // SAFETY: `pack_kv` work item `(0, 0)` wrote these 8 bytes before `attend`.
        let tail = unsafe { cx.scratch_kv_meta().slice::<u8>(form.heads.kv * k_blocks, 8) };
        let d0 = i32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        let dest_len = i32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
        if d0 >= 0 && dest_len > 0 {
            d0.checked_add(dest_len).map(|d1| (d0, d1, dest_len))
        } else {
            None
        }
    } else {
        None
    };
    // Row `local` of the block's key sequence: its spans, its fresh span (none
    // for a layer without fresh rows, the portable `for layer in 0..F`) and
    // its WorkList bitmap (none in the Visible form).
    let sequence = |local: usize| {
        let row = first + local;
        let (mut f_lo, f_hi) = if form.fresh { (fresh.get([row, 0]), fresh.get([row, 1])) } else { (0, 0) };
        let mut trim_span = r;
        let mut trim_hi = 0i32;
        if let Some((d0, d1, dest_len)) = batch_dest {
            if f_hi > f_lo && f_lo > 0 && f_hi <= dest_len {
                let mut s = r;
                while s > 0 {
                    s -= 1;
                    let sp = spans::span(visible.get([row, s, 0]), visible.get([row, s, 1]));
                    if sp.is_empty() {
                        continue;
                    }
                    if let Some(expected_hi) = d0.checked_add(f_lo) {
                        if sp.end == expected_hi && sp.end <= d1 && sp.end > d0 {
                            let fold_lo = sp.start.max(d0);
                            f_lo = fold_lo - d0;
                            trim_span = s;
                            trim_hi = fold_lo;
                            if fold_lo > d0 && f_lo > 0 {
                                continue;
                            }
                        }
                    }
                    break;
                }
            }
        }
        let spans = (0..r)
            .map(move |span| {
                if span > trim_span {
                    0..0
                } else {
                    let sp = spans::span(visible.get([row, span, 0]), visible.get([row, span, 1]));
                    if span == trim_span {
                        sp.start..trim_hi.max(sp.start)
                    } else {
                        sp
                    }
                }
            })
            .filter(|rows| !rows.is_empty())
            .map(|rows| (rows.start, rows.end));
        let bitmap: &[u32] = if cx.dim_b() == 0 { &[] } else { selection.row([row, 0]) };
        (spans, (f_lo, f_hi), bitmap)
    };
    let turning = 2 * form.heads.p * usize::from(form.output_rotary);
    let heads = count * g;
    let work = seismic::cpu::tensor::floats(shared, heads * (2 + w + BLOCK) + attention::work(w, true) + turning);
    let (maximum, work) = work.split_at_mut(heads);
    let (denominator, work) = work.split_at_mut(heads);
    let (accumulator, work) = work.split_at_mut(heads * w);
    let (scores, work) = work.split_at_mut(heads * BLOCK);
    let (work, angles) = work.split_at_mut(attention::work(w, true));
    let mut state = Online { maximum, denominator, accumulator };
    state.reset();
    // SAFETY: the prepare launch wrote every row before this launch.
    let (queries, keys, values) = unsafe {
        (
            cx.scratch_queries().slice::<f32>(4 * (kv_head * m + first) * g * w, heads * w),
            cx.scratch_keys().slice::<f32>(4 * kv_head * m * w, m * w),
            cx.scratch_values().slice::<f32>(4 * kv_head * m * w, m * w),
        )
    };
    let slab_rows = cx.arg_slab_rows() as usize;
    let (key_codes, key_coefficients) = (
        SlabTensor::from_scalars(cx.arg_history_key_codes(), slab_rows),
        SlabTensor::from_bound(cx.arg_history_key_coefficients(), slab_rows),
    );
    let (value_codes, value_coefficients) = (
        SlabTensor::from_scalars(cx.arg_history_value_codes(), slab_rows),
        SlabTensor::from_bound(cx.arg_history_value_coefficients(), slab_rows),
    );
    let history = (
        attention::affine_rows::<KEY_BITS, _>(&key_codes, &key_coefficients, kv_head),
        attention::affine_rows::<VALUE_BITS, _>(&value_codes, &value_coefficients, kv_head),
    );
    let batch = (attention::contiguous_batch_rows(keys, w), attention::contiguous_batch_rows(values, w));
    if <E::A as seismic::cpu::Element>::NAME == seismic::cpu::Bf16::NAME {
        let prepacked = prepack_kv_eligible::<E>(form).then(|| {
            let k_blocks = m.div_ceil(128);
            let block_bytes = 256 * w;
            let head_bytes = k_blocks * block_bytes;
            // SAFETY: pack_kv wrote all `(kv_head, k_blk)` slices before attend.
            unsafe {
                attention::PrepackedKv {
                    k_panels: cx.scratch_k_panels().slice::<u8>(kv_head * head_bytes, head_bytes),
                    v_panels: cx.scratch_v_panels().slice::<u8>(kv_head * head_bytes, head_bytes),
                    v_finite: cx.scratch_kv_meta().slice::<u8>(kv_head * k_blocks, k_blocks),
                    block_bytes,
                }
            }
        });
        attention::attend_rows_bf16_prepacked(
            l,
            &mut state,
            queries,
            cx.arg_scale(),
            scores,
            work,
            count,
            sequence,
            cx.dim_br() as i32,
            (&history.0, &history.1),
            (&batch.0, &batch.1),
            prepacked,
        );
    } else {
        attention::attend_rows(
            l,
            &mut state,
            queries,
            cx.arg_scale(),
            scores,
            work,
            count,
            sequence,
            cx.dim_br() as i32,
            (&history.0, &history.1),
            (&batch.0, &batch.1),
        );
    }
    let (query, gate, result, sinks) = (cx.arg_query(), cx.arg_gate(), cx.result_0(), cx.arg_sinks());
    let softplus = cx.arg_gate_function() != 0;
    for local in 0..count {
        let row = first + local;
        let state = state.heads(local * g, g);
        let turned = attention::output_angles(
            form,
            cx.arg_coordinates().row([row, 0]),
            cx.arg_rotary_components().row([0]),
            cx.arg_rotary_frequencies().row([0]),
            cx.arg_rotary_amplitudes().row([0]),
            angles,
        );
        for head in 0..g {
            let column = kv_head * g + head;
            let gates = if form.interleaved > 0 {
                query.span([row, column, w], form.interleaved)
            } else {
                gate.row([row, column, 0])
            };
            let mut denominator = state.denominator[head];
            if cx.dim_sk() == 1 {
                denominator += attention::sink_weight(sinks.get([0, column]), state.maximum[head]);
            }
            // SAFETY: each work item writes its own query heads of its rows.
            let mut out = unsafe { result.row_mut([row, column, 0]) };
            attention::gate_row::<E::A>(&state.accumulator[head * w..][..w], denominator, gates, softplus, &mut out);
            if let Some((cosines, sines)) = turned {
                attention::output_rotary::<E::A>(&mut out, form.layout, cosines, sines);
            }
        }
    }
}
