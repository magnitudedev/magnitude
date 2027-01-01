//! The hyper-connection streams' entries (`stream_mix_down`, its exit form,
//! `stream_mix_up`, `repeat_rows`) and the n-gram input's (`ngram_rows`,
//! `stored_rows`, its key and value projections, `ngram_gate`, and
//! `ngram_add` or `ngram_inject`), each run once at the model's geometry on one row with
//! weights chosen so the result is known.

use super::super::*;
use super::*;
use crate::operators::streams::{
    BlockStreams, MixDownBinding, MixUpBinding, SinkhornBinding, StaticBinding, StreamsBinding,
};
use magnitude_family_contracts::{NGramHash, Operator, SublayerIndex, TokenMap, WeightKind, WeightScope};
use magnitude_kernels::{
    block_fwht_256, ngram_add, ngram_gate, ngram_inject, ngram_rows, project_rows, repeat_rows,
    stored_rows, stream_collapse, stream_group_rms, stream_join, stream_mix_activate,
    stream_mix_down, stream_mix_sinkhorn, stream_mix_up, stream_mix_up_collapse,
};

/// Values agree with an expectation within this relative error: an entry
/// whose result passes through `exp` or `rsqrt` is not exact.
const TOLERANCE: f32 = 1.0e-3;

/// `tensor`'s F32 values within [`TOLERANCE`] of `expected`.
fn require_f32_near(
    tensor: &Tensor,
    expected: &[f32],
    entry: &'static str,
    bindings: &str,
) -> Result<(), CatalogFailure> {
    let bytes = tensor
        .read_to_host()
        .map_err(|error| qualification_dynamic(entry, bindings, error))?;
    let actual = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four-byte chunk")))
        .collect::<Vec<_>>();
    let near = actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| (actual - expected).abs() <= TOLERANCE * expected.abs());
    if !near {
        return Err(qualification_dynamic(
            entry,
            bindings,
            "semantic fixture result mismatch",
        ));
    }
    Ok(())
}

fn u64_tensor(
    charges: &seismic::Charges,
    values: &[u64],
    entry: &'static str,
    bindings: &str,
) -> Result<Tensor, CatalogFailure> {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(charges, Element::u64(), &[values.len() as u64], &bytes)
        .map_err(|error| qualification_dynamic(entry, bindings, error))
}

fn u32_tensor(
    charges: &seismic::Charges,
    values: &[u32],
    entry: &'static str,
    bindings: &str,
) -> Result<Tensor, CatalogFailure> {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_host(charges, Element::u32(), &[values.len() as u64], &bytes)
        .map_err(|error| qualification_dynamic(entry, bindings, error))
}

fn view(
    tensor: &Tensor,
    extents: &[u64],
    entry: &'static str,
    bindings: &str,
) -> Result<Tensor, CatalogFailure> {
    tensor
        .reshape(extents)
        .map_err(|error| qualification_dynamic(entry, bindings, error))
}

/// The recurrent controls of one slot of one row over a two-bank arena:
/// bank 0 is the zero seed the row reads, bank 1 its successor.
struct SlotControls {
    segments: Tensor,
    stop: Tensor,
    previous_bank: Tensor,
    previous_tape: Tensor,
    following_bank: Tensor,
}

impl SlotControls {
    fn new(charges: &seismic::Charges, entry: &'static str, label: &str) -> Result<Self, CatalogFailure> {
        let i32s =
            |extents: &[u64], values: &[i32]| semantic_i32(charges, extents, values, entry, label);
        Ok(Self {
            segments: i32s(&[2, 2], &[0, 1, 1, 1])?,
            stop: i32s(&[1], &[1])?,
            previous_bank: i32s(&[1], &[0])?,
            previous_tape: i32s(&[1], &[0])?,
            following_bank: i32s(&[1], &[1])?,
        })
    }
}

impl<'a> QualificationView<'a> {
    /// The streams' entries of each mix site, once per entry binding: over
    /// one row of ones under a norm of ones and zero projections, a site's
    /// low-rank row is 0, its inject values `2 sigmoid(0) = 1`, each
    /// stream's inverse `rsqrt(1 + epsilon)`, and its partials
    /// `sigmoid(0) · inverse / S`; the widening copies its row into each
    /// stream.
    pub(super) fn qualify_streams(&self, charges: &seismic::Charges) -> Result<(), CatalogFailure> {
        let mut qualified = QualifiedSites::default();
        let mut sinkhorn = std::collections::HashSet::new();
        let mut static_streams = std::collections::HashSet::new();
        let mut widened = false;
        for (binding, kernels) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
            .filter_map(|(slot, block)| slot.block_streams().zip(block.streams.as_ref()))
        {
            let (hidden, streams) = match binding {
                BlockStreams::LowRank(binding) => {
                    qualify_stream_binding(charges, binding, kernels, &mut qualified)?;
                    (binding.geometry.hidden, binding.geometry.streams)
                }
                BlockStreams::Sinkhorn(binding) => {
                    if sinkhorn.insert(binding) {
                        qualify_sinkhorn_binding(charges, binding, kernels)?;
                    }
                    (binding.hidden, binding.streams)
                }
                BlockStreams::Static(binding) => {
                    if static_streams.insert(binding) {
                        qualify_static_binding(charges, binding, kernels)?;
                    }
                    (binding.hidden, binding.streams)
                }
            };
            if !widened {
                qualify_widening(charges, hidden, streams, kernels, &format!("{binding:?}"))?;
                widened = true;
            }
        }
        if let Some(AttestedDrafter::Head(head)) = &self.programs.drafter {
            for block in &head.blocks {
                if let Some((binding, kernels)) = block.binding.streams.zip(block.streams.as_ref()) {
                    qualify_stream_binding(charges, binding, kernels, &mut QualifiedSites::default())?;
                    let label = format!("{binding:?}");
                    qualify_widening(charges, binding.geometry.hidden, binding.geometry.streams, kernels, &label)?;
                }
            }
        }
        Ok(())
    }

    /// Each n-gram input's entries, once per binding, on one row of a fresh
    /// sequence over a two-bank arena: `ngram_rows` forms the rows the
    /// host's rule (`NGramHash::rows`) names; `stored_rows` decodes a zero
    /// slot to zeros, which project to zero keys and values; the gate of a
    /// zero key is `sigmoid(0) = 1/2` with a zero value's inverse
    /// `rsqrt(epsilon)`; and `ngram_add` of a zero value, or `ngram_inject`
    /// of one through zero taps, leaves the streams unchanged.
    pub(super) fn qualify_ngram(&self, charges: &seismic::Charges) -> Result<(), CatalogFailure> {
        let mut qualified = std::collections::HashSet::new();
        for ((index, slot), (attested, block)) in
            self.plan.target().blocks().iter().enumerate().zip(
                self.programs
                    .target
                    .blocks
                    .iter()
                    .zip(&self.geometry.blocks),
            )
        {
            let (Some(binding), Some(kernels)) = (slot.ngram(), attested.ngram.as_ref()) else {
                continue;
            };
            let label = format!("{binding:?}");
            let Some((sublayer, hash)) =
                block
                    .sublayers
                    .iter()
                    .enumerate()
                    .find_map(|(sublayer, value)| match &value.op {
                        Operator::NGramInput(input) => Some((sublayer, &input.hash)),
                        _ => None,
                    })
            else {
                return Err(qualification_dynamic(
                    "target_ngram",
                    &label,
                    "an n-gram binding without its sublayer",
                ));
            };
            if !qualified.insert(binding) {
                continue;
            }
            let scope = WeightScope::TargetSublayer(SublayerIndex {
                block: u32::try_from(index)
                    .map_err(|_| qualification_dynamic("target_ngram", &label, "block index"))?,
                sublayer: u32::try_from(sublayer)
                    .map_err(|_| qualification_dynamic("target_ngram", &label, "sublayer index"))?,
            });
            self.qualify_ngram_input(charges, binding, kernels, hash, scope, &label)?;
        }
        Ok(())
    }

    fn qualify_ngram_input(
        &self,
        charges: &seismic::Charges,
        binding: crate::NGramBinding,
        kernels: &NGramKernels,
        hash: &NGramHash,
        scope: WeightScope,
        label: &str,
    ) -> Result<(), CatalogFailure> {
        let entry = "target_ngram";
        const EPSILON: f32 = 1.0e-5;
        let (s, h) = (binding.streams, binding.hidden);
        let heads = binding.heads();
        let zeros =
            |element, extents: &[u64]| semantic_zeros(charges, element, extents, entry, label);
        let controls = SlotControls::new(charges, entry, label)?;
        // One tape row, the least a bank holds, in each window: a
        // convolution's window, then the token window.
        let window_region = binding.convolution.map(|taps| seismic::SlabRegion {
            element: Element::f32(),
            row_shape: vec![taps.reach() + 1, s * h],
        });
        let regions = window_region
            .into_iter()
            .chain([seismic::SlabRegion {
                element: Element::u32(),
                row_shape: vec![binding.rule.context + 1, 1],
            }])
            .collect::<Vec<_>>();
        let token_region = regions.len() - 1;
        let banks = crate::experts::pooled_slabs(charges, seismic::Contract::DeviceOnly, 2, 2, &regions, 1)
            .map_err(|error| qualification_dynamic(entry, label, error))?;
        banks
            .add_slab(seismic::SlabFill::Zeroed)
            .map_err(|error| qualification_dynamic(entry, label, error))?;
        let region = |index| {
            banks
                .logical_region(index)
                .map_err(|error| qualification_dynamic(entry, label, error))
        };
        let mut token_window = region(token_region)?;
        let mut window = binding.convolution.map(|_| region(0)).transpose()?;

        // A fresh sequence's first token: every predecessor reads as the
        // fill.
        const TOKEN: i32 = 5;
        let tokens = semantic_i32(charges, &[1, 2], &[TOKEN, 0], "ngram_rows", label)?;
        let word = |value: u64, what: &str| {
            i32::try_from(value)
                .map_err(|_| qualification_dynamic("ngram_rows", label, format!("{what} exceeds i32")))
        };
        let fill = word(hash.fill, "the fill")?;
        let boundary = hash
            .boundary
            .map(|boundary| word(boundary, "the boundary"))
            .transpose()?
            .into_iter()
            .collect::<Vec<_>>();
        let map = hash.token_map.iter().flat_map(TokenMap::ids).collect::<Vec<_>>();
        let media_mask = zeros(Element::i32(), &[binding.rule.media_blocking])?;
        let rows = kernels
            .rows
            .call(charges, ngram_rows::Args {
                tokens: &tokens,
                media_mask: &media_mask,
                multipliers: &u64_tensor(charges, &hash.multipliers, "ngram_rows", label)?,
                sizes: &u64_tensor(charges, &hash.sizes, "ngram_rows", label)?,
                offsets: &u64_tensor(charges, &hash.offsets, "ngram_rows", label)?,
                map: &u32_tensor(charges, &map, "ngram_rows", label)?,
                boundary: &semantic_i32(charges, &[boundary.len() as u64], &boundary, "ngram_rows", label)?,
                segments: &controls.segments,
                stop: &controls.stop,
                previous_bank: &controls.previous_bank,
                previous_tape: &controls.previous_tape,
                following_bank: &controls.following_bank,
                window: &mut token_window,
                fill,
                slab_banks: 2,
            })
            .map_err(|error| qualification_dynamic("ngram_rows", label, error))?
            .value;
        let expected = hash
            .rows(&[], &[TOKEN as u64])
            .into_iter()
            .flat_map(|row| [row as i32, 0])
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        if rows
            .read_to_host()
            .map_err(|error| qualification_dynamic("ngram_rows", label, error))?
            != expected
        {
            return Err(qualification_dynamic(
                "ngram_rows",
                label,
                "table rows differ from the host's row rule",
            ));
        }

        // Every head reads slot 0 of a one-slot table held in slots.
        let slots = zeros(binding.table, &[1, 1, binding.width])?;
        let decoded = kernels
            .stored
            .call(charges, stored_rows::Args {
                slots: &slots,
                tokens: &zeros(Element::i32(), &[heads, 2])?,
                directory: &zeros(Element::i32(), &[0, 1])?,
            })
            .map_err(|error| qualification_dynamic("stored_rows", label, error))?
            .value;
        // A block of a zero scale decodes to signed zeros.
        if read_dense_values(&decoded, "stored_rows", label)?
            .iter()
            .any(|value| *value != 0.0)
        {
            return Err(qualification_dynamic(
                "stored_rows",
                label,
                "a zero-scale slot decoded to nonzero values",
            ));
        }
        let decoded = view(&decoded, &[1, binding.embedding()], "stored_rows", label)?;
        let project = |kernel: &NativeKernel<project_rows::Entry>,
                       kind: WeightKind,
                       element: Element,
                       outputs: u64| {
            let weight_plan = self
                .load
                .weights()
                .find(|weight| weight.role.scope == scope && weight.role.kind == kind)
                .ok_or_else(|| {
                    qualification_dynamic("project_rows", label, format!("no {kind:?} weight"))
                })?;
            let extent = weight_plan.scale_extent();
            let result = kernel
                .call(charges, project_rows::Args {
                    source: &decoded,
                    weight_bound: &semantic_ones(
                        charges,
                        Element::f32(),
                        &[weight_plan.bound],
                        "project_rows",
                        label,
                    )?,
                    weight: &zeros(element, &[outputs, binding.embedding()])?,
                    weight_scale: &semantic_ones(
                        charges,
                        Element::f32(),
                        &[extent],
                        "project_rows",
                        label,
                    )?,
                    rht: &rht_mode_tag(charges, kernel, "RHT", "project_rows", label)?,
                })
                .map_err(|error| qualification_dynamic("project_rows", label, error))?
                .value;
            require_zero_result(&result, "project_rows", label)?;
            Ok::<_, CatalogFailure>(result)
        };
        let key = project(kernels.key.first(), WeightKind::NGramKey, binding.key, s * h)?;
        let value = project(kernels.value.first(), WeightKind::NGramValue, binding.value, h)?;

        let streams_values = vec![1.0_f32; (s * h) as usize];
        let streams = semantic_f32(charges, &[1, s * h], &streams_values, entry, label)?;
        let norm = semantic_ones(charges, binding.norm, &[s, h], entry, label)?;
        let product = binding.gate.product();
        let scales = kernels
            .gate
            .call(charges, ngram_gate::Args {
                hidden: &view(&streams, &[1, s, h], "ngram_gate", label)?,
                key: &view(&key, &[1, s, h], "ngram_gate", label)?,
                value: &value,
                key_norm: &norm,
                query_norm: &zeros(binding.norm, &[s * (1 - product), h])?,
                form: &zeros(Element::i32(), &[0, product])?,
                media_mask: &media_mask,
                epsilon: EPSILON,
            })
            .map_err(|error| qualification_dynamic("ngram_gate", label, error))?
            .value;
        let gates = std::iter::repeat_n(0.5, s as usize)
            .chain(std::iter::repeat_n(1.0 / EPSILON.sqrt(), s as usize))
            .collect::<Vec<_>>();
        require_f32_near(&scales, &gates, "ngram_gate", label)?;
        // A zero value adds nothing, through zero taps under a convolution.
        let (injected, name) = match (&kernels.output, binding.convolution, window.as_mut()) {
            (NGramOutputKernel::Add(kernel), None, None) => (
                kernel
                    .call(charges, ngram_add::Args {
                        hidden: &streams,
                        scales: &scales,
                        value: &value,
                    })
                    .map_err(|error| qualification_dynamic("ngram_add", label, error))?
                    .value,
                "ngram_add",
            ),
            (NGramOutputKernel::Inject(kernel), Some(taps), Some(window)) => (
                kernel
                    .call(charges, ngram_inject::Args {
                        hidden: &streams,
                        scales: &scales,
                        value: &value,
                        norm: &norm,
                        convolution: &zeros(Element::f32(), &[s * h, taps.kernel])?,
                        segments: &controls.segments,
                        stop: &controls.stop,
                        previous_bank: &controls.previous_bank,
                        previous_tape: &controls.previous_tape,
                        following_bank: &controls.following_bank,
                        window,
                        dilation: i32::try_from(taps.dilation).map_err(|_| {
                            qualification_dynamic("ngram_inject", label, "dilation exceeds i32")
                        })?,
                        slab_banks: 2,
                    })
                    .map_err(|error| qualification_dynamic("ngram_inject", label, error))?
                    .value,
                "ngram_inject",
            ),
            (_, convolution, window) => unreachable!(
                "preparation gives the n-gram row op of the binding's convolution, and the \
                 qualification its window: {convolution:?} with window {}",
                window.is_some()
            ),
        };
        require_f32_values(&injected, &streams_values, name, label)?;
        Ok(())
    }
}

/// The streams entry bindings already qualified.
#[derive(Default)]
struct QualifiedSites {
    down: std::collections::HashSet<MixDownBinding>,
    up: std::collections::HashSet<MixUpBinding>,
}

/// The entries of `binding`'s low-rank sites that `qualified` lacks.
fn qualify_stream_binding(
    charges: &seismic::Charges,
    binding: StreamsBinding,
    kernels: &StreamsKernels,
    qualified: &mut QualifiedSites,
) -> Result<(), CatalogFailure> {
    let MixingKernels::LowRank(sites) = &kernels.mixing else {
        unreachable!("preparation gives low-rank sites their entries: {binding:?}")
    };
    let label = format!("{binding:?}");
    let geometry = binding.geometry;
    let (h, s, r) = (geometry.hidden, geometry.streams, geometry.rank);
    let entry = "target_streams";
    const EPSILON: f32 = 1.0e-5;
    let streams = semantic_ones(charges, Element::f32(), &[1, s * h], entry, &label)?;
    let hidden = view(&streams, &[1, s, h], entry, &label)?;
    let inverse = 1.0 / (1.0 + EPSILON).sqrt();
    let inverses = vec![inverse; s as usize];
    for (site, kernels) in binding
        .entries()
        .present()
        .zip(sites.as_ref().present())
    {
        let up_pending = qualified.up.insert(site.up);
        if !qualified.down.insert(site.down) && !up_pending {
            continue;
        }
        let norm = semantic_ones(charges, site.down.norm, &[s, h], entry, &label)?;
        let down = semantic_zeros(charges, site.down.down, &[r, s * h], entry, &label)?;
        // An exit site injects into nothing: its inject weights are a
        // zero-row view of its down weights.
        let inject = match site.down.inject {
            Some(element) => semantic_zeros(charges, element, &[s, s * h], entry, &label)?,
            None => down
                .slice_leading(0, 0)
                .map_err(|error| qualification_dynamic("stream_mix_down", &label, error))?,
        };
        let (low_tensor, inject_tensor, inverse_tensor) = match &kernels.down {
            MixDownKernel::Fused {
                kernel: down_ranged,
                rht_mode,
            } => {
                let down_kernel = down_ranged.first();
                let down_scale = unit_scale(charges, down_kernel, "DS", "stream_mix_down", &label)?;
                let inject_scale = unit_scale(charges, down_kernel, "IS", "stream_mix_down", &label)?;
                let rht = semantic_zeros(charges, Element::i32(), &[0, *rht_mode], "stream_mix_down", &label)?;
                let mixed = down_kernel
                    .call(charges, stream_mix_down::Args {
                        hidden: &hidden,
                        norm: &norm,
                        down_weight: &down,
                        inject_weight: &inject,
                        down_scale: &down_scale,
                        inject_scale: &inject_scale,
                        rht: &rht,
                        epsilon: EPSILON,
                    })
                    .map_err(|error| qualification_dynamic("stream_mix_down", &label, error))?;
                (mixed.r0, mixed.r1, mixed.r2)
            }
            MixDownKernel::Rotated {
                basis,
                rms,
                rht,
                down: down_ranged,
                inject: inject_ranged,
                activate,
                ..
            } => {
                let grouped = rms
                    .call(charges, stream_group_rms::Args {
                        hidden: &hidden,
                        norm: &norm,
                        epsilon: EPSILON,
                    })
                    .map_err(|error| qualification_dynamic("stream_group_rms", &label, error))?;
                let (seed, layer, role) = basis.dense_fwht_args();
                let mut rotated = semantic_zeros(charges, site.down.activation, &[1, s * h], "block_fwht_256", &label)?;
                rht.call(charges, block_fwht_256::Args {
                    input: &grouped.r0,
                    seed,
                    layer,
                    role,
                    block_offset: 0,
                    result: &mut rotated,
                })
                .map_err(|error| qualification_dynamic("block_fwht_256", &label, error))?;
                let down_kernel = down_ranged.first();
                let down_scale = unit_scale(charges, down_kernel, "WS", "project_rows", &label)?;
                let down_bound = unit_scale(charges, down_kernel, "WB", "project_rows", &label)?;
                let low_sum = down_kernel
                    .call(charges, project_rows::Args {
                        source: &rotated,
                        weight: &down,
                        weight_scale: &down_scale,
                        weight_bound: &down_bound,
                        rht: &rht_mode_tag(charges, down_kernel, "RHT", "project_rows", &label)?,
                    })
                    .map_err(|error| qualification_dynamic("project_rows", &label, error))?
                    .value;
                let inject_sum = match inject_ranged {
                    Some(inj_ranged) => {
                        let inj_kernel = inj_ranged.first();
                        let inj_scale = unit_scale(charges, inj_kernel, "WS", "project_rows", &label)?;
                        let inj_bound = unit_scale(charges, inj_kernel, "WB", "project_rows", &label)?;
                        inj_kernel
                            .call(charges, project_rows::Args {
                                source: &rotated,
                                weight: &inject,
                                weight_scale: &inj_scale,
                                weight_bound: &inj_bound,
                                rht: &rht_mode_tag(charges, inj_kernel, "RHT", "project_rows", &label)?,
                            })
                            .map_err(|error| qualification_dynamic("project_rows", &label, error))?
                            .value
                    }
                    None => semantic_zeros(charges, Element::f32(), &[1, 0], "stream_mix_activate", &label)?,
                };
                let act = activate
                    .call(charges, stream_mix_activate::Args {
                        low_sum: &low_sum,
                        inject_sum: &inject_sum,
                        streams: s as f32,
                    })
                    .map_err(|error| qualification_dynamic("stream_mix_activate", &label, error))?;
                (act.r0, act.r1, grouped.r1)
            }
        };
        require_zero_result(&low_tensor, "stream_mix_down", &label)?;
        if site.down.injected() {
            require_f32_near(&inject_tensor, &vec![1.0; s as usize], "stream_mix_down", &label)?;
        }
        require_f32_near(&inverse_tensor, &inverses, "stream_mix_down", &label)?;
        if !up_pending {
            continue;
        }
        let up = semantic_zeros(charges, site.up.up, &[s * h, r], entry, &label)?;
        let collapsed = match &kernels.up {
            MixUpKernel::Fused {
                kernel: up_ranged,
                rht_mode,
            } => {
                let up_kernel = up_ranged.first();
                let up_scale = unit_scale(charges, up_kernel, "US", "stream_mix_up", &label)?;
                let rht = semantic_zeros(charges, Element::i32(), &[0, *rht_mode], "stream_mix_up", &label)?;
                up_kernel
                    .call(charges, stream_mix_up::Args {
                        low: &low_tensor,
                        up_weight: &up,
                        hidden: &hidden,
                        inverse: &inverse_tensor,
                        norm: &norm,
                        up_scale: &up_scale,
                        rht: &rht,
                    })
                    .map_err(|error| qualification_dynamic("stream_mix_up", &label, error))?
                    .value
            }
            MixUpKernel::Rotated {
                basis,
                rht,
                up: up_ranged,
                collapse,
            } => {
                let (seed, layer, role) = basis.dense_fwht_args();
                let mut rotated_low = semantic_zeros(
                    charges,
                    site.up.activation,
                    &[1, r],
                    "block_fwht_256",
                    &label,
                )?;
                rht.call(charges, block_fwht_256::Args {
                    input: &low_tensor,
                    seed,
                    layer,
                    role,
                    block_offset: 0,
                    result: &mut rotated_low,
                })
                .map_err(|error| qualification_dynamic("block_fwht_256", &label, error))?;
                let up_kernel = up_ranged.first();
                let up_scale = unit_scale(charges, up_kernel, "WS", "project_rows", &label)?;
                let up_bound = unit_scale(charges, up_kernel, "WB", "project_rows", &label)?;
                let gate_sum = up_kernel
                    .call(charges, project_rows::Args {
                        source: &rotated_low,
                        weight: &up,
                        weight_scale: &up_scale,
                        weight_bound: &up_bound,
                        rht: &rht_mode_tag(charges, up_kernel, "RHT", "project_rows", &label)?,
                    })
                    .map_err(|error| qualification_dynamic("project_rows", &label, error))?
                    .value;
                collapse
                    .call(charges, stream_mix_up_collapse::Args {
                        gate_sum: &gate_sum,
                        hidden: &hidden,
                        inverse: &inverse_tensor,
                        norm: &norm,
                    })
                    .map_err(|error| qualification_dynamic("stream_mix_up_collapse", &label, error))?
                    .value
            }
        };
        require_f32_near(
            &collapsed,
            &vec![0.5 * inverse; h as usize],
            "stream_mix_up",
            &label,
        )?;
    }
    let ones = |extents: &[u64]| semantic_ones(charges, Element::f32(), extents, entry, &label);
    let one_hot: Vec<f32> = (0..s).map(|at| if at == 0 { 1.0 } else { 0.0 }).collect();
    let extracted = kernels
        .extract
        .call(charges, stream_collapse::Args {
            hidden: &hidden,
            pre: &semantic_f32(charges, &[1, s], &one_hot, entry, &label)?,
        })
        .map_err(|error| qualification_dynamic("stream_collapse", &label, error))?
        .value;
    require_f32_near(&extracted, &vec![1.0; h as usize], "stream_collapse", &label)?;
    let joined = kernels
        .join
        .call(charges, stream_join::Args {
            residual: &streams,
            y: &ones(&[1, h])?,
            inject: &ones(&[1, s])?,
        })
        .map_err(|error| qualification_dynamic("stream_join", &label, error))?
        .value;
    require_f32_near(&joined, &vec![2.0; (s * h) as usize], "stream_join", &label)
}

/// A Sinkhorn binding's entries, on one row of ones streams `[S, H]` with
/// zero function and base weights and unit scales: every mix is 0, so the
/// site's pre is `sigmoid(0) + epsilon` (published when its mixing carries
/// it), its input the first stream's row of ones by the one-hot previous pre
/// or `S (0.5 + epsilon)` by its own, its post `2 sigmoid(0) = 1`, and its
/// comb the
/// uniform softmax rows `1/S + epsilon` under the binding's normalizations,
/// each entry `c / (S c + epsilon)` of the uniform `c` before it. The
/// collapse of ones streams by unit pre is `S` and their mean 1, and the
/// join of ones streams and output with unit post and comb `S + 1`.
fn qualify_sinkhorn_binding(
    charges: &seismic::Charges,
    binding: SinkhornBinding,
    kernels: &StreamsKernels,
) -> Result<(), CatalogFailure> {
    let label = format!("{binding:?}");
    let entry = "target_streams";
    let MixingKernels::Sinkhorn(sinkhorn) = &kernels.mixing else {
        unreachable!("preparation gives Sinkhorn streams their entries: {label}")
    };
    let SinkhornBinding { hidden: h, streams: s, mixing, .. } = binding;
    let ones = |extents: &[u64]| semantic_ones(charges, Element::f32(), extents, entry, &label);
    let zeros = |extents: &[u64]| semantic_zeros(charges, Element::f32(), extents, entry, &label);
    let streams = ones(&[1, s * h])?;
    let carried = binding.carried();
    let one_hot = (0..carried * s).map(|at| if at == 0 { 1.0 } else { 0.0 }).collect::<Vec<_>>();
    let site = sinkhorn
        .site
        .call(charges, stream_mix_sinkhorn::Args {
            hidden: &view(&streams, &[1, s, h], entry, &label)?,
            previous: &semantic_f32(charges, &[1, carried * s], &one_hot, entry, &label)?,
            function: &zeros(&[(2 + s) * s, s * h])?,
            base: &zeros(&[(2 + s) * s])?,
            scale: &ones(&[3])?,
            epsilon: mixing.epsilon,
            norm_epsilon: mixing.norm_epsilon,
            iterations: mixing.iterations,
        })
        .map_err(|error| qualification_dynamic("stream_mix_sinkhorn", &label, error))?;
    let normalize = |comb: f32| comb / (s as f32 * comb + mixing.epsilon);
    let mut comb = 1.0 / s as f32 + mixing.epsilon;
    for sweep in 0..mixing.iterations {
        if sweep > 0 {
            comb = normalize(comb);
        }
        comb = normalize(comb);
    }
    let join = (0..s + s * s).map(|at| if at < s { 1.0 } else { comb }).collect::<Vec<_>>();
    let pre = 0.5 + mixing.epsilon;
    let input = if carried > 0 { 1.0 } else { s as f32 * pre };
    require_f32_near(&site.r0, &vec![input; h as usize], "stream_mix_sinkhorn", &label)?;
    require_f32_near(&site.r1, &vec![pre; (carried * s) as usize], "stream_mix_sinkhorn", &label)?;
    require_f32_near(&site.r2, &join, "stream_mix_sinkhorn", &label)?;
    let previous = binding.exit.previous();
    let collapsed = sinkhorn
        .collapse
        .call(charges, stream_collapse::Args {
            hidden: &view(&streams, &[1, s, h], entry, &label)?,
            pre: &ones(&[1, previous * s])?,
        })
        .map_err(|error| qualification_dynamic("stream_collapse", &label, error))?
        .value;
    let collapse = if previous > 0 { s as f32 } else { 1.0 };
    require_f32_near(&collapsed, &vec![collapse; h as usize], "stream_collapse", &label)?;
    let joined = sinkhorn
        .join
        .call(charges, stream_join::Args {
            residual: &streams,
            y: &ones(&[1, h])?,
            inject: &ones(&[1, s + s * s])?,
        })
        .map_err(|error| qualification_dynamic("stream_join", &label, error))?
        .value;
    require_f32_near(&joined, &vec![s as f32 + 1.0; (s * h) as usize], "stream_join", &label)?;
    if previous == 0 {
        let one_hot: Vec<f32> = (0..s).map(|at| if at == 0 { 1.0 } else { 0.0 }).collect();
        let extracted = kernels
            .extract
            .call(charges, stream_collapse::Args {
                hidden: &view(&streams, &[1, s, h], entry, &label)?,
                pre: &semantic_f32(charges, &[1, s], &one_hot, entry, &label)?,
            })
            .map_err(|error| qualification_dynamic("stream_collapse", &label, error))?
            .value;
        require_f32_near(&extracted, &vec![1.0; h as usize], "stream_collapse", &label)?;
    }
    Ok(())
}

/// Static wide-residual streams (`stream_read_static` at `W = 1` and `W = 0`,
/// and `stream_join`) on ones streams and ones weights.
fn qualify_static_binding(
    charges: &seismic::Charges,
    binding: StaticBinding,
    kernels: &StreamsKernels,
) -> Result<(), CatalogFailure> {
    let label = format!("{binding:?}");
    let entry = "target_streams";
    let MixingKernels::Static(static_k) = &kernels.mixing else {
        unreachable!("preparation gives static streams their entries: {label}")
    };
    let StaticBinding { hidden: h, streams: s } = binding;
    let ones = |extents: &[u64]| semantic_ones(charges, Element::f32(), extents, entry, &label);
    let streams = ones(&[1, s * h])?;
    let read = ones(&[s])?;
    let write = ones(&[s])?;
    let mix = ones(&[s, s])?;
    let empty_read2 = ones(&[0])?;
    let site = static_k
        .read_site
        .call(
            charges,
            magnitude_kernels::stream_read_static::Args {
                hidden: &view(&streams, &[1, s, h], entry, &label)?,
                read: &read,
                read2: &empty_read2,
                write: &write,
                mix: &mix,
            },
        )
        .map_err(|error| qualification_dynamic("stream_read_static", &label, error))?;
    require_f32_near(&site.r0, &vec![s as f32; h as usize], "stream_read_static", &label)?;
    require_f32_near(&site.r1, &vec![1.0; (s + s * s) as usize], "stream_read_static", &label)?;
    let read2_vals: Vec<f32> = (1..=s).map(|i| i as f32).collect();
    let read2 = semantic_f32(charges, &[s], &read2_vals, entry, &label)?;
    let read2_sum: f32 = read2_vals.iter().sum();
    let dual = static_k
        .read_dual
        .call(
            charges,
            magnitude_kernels::stream_read_static::Args {
                hidden: &view(&streams, &[1, s, h], entry, &label)?,
                read: &read,
                read2: &read2,
                write: &write,
                mix: &mix,
            },
        )
        .map_err(|error| qualification_dynamic("stream_read_static", &label, error))?;
    require_f32_near(&dual.r0, &vec![s as f32; h as usize], "stream_read_static", &label)?;
    require_f32_near(&dual.r1, &vec![1.0; (s + s * s) as usize], "stream_read_static", &label)?;
    require_f32_near(&dual.r2, &vec![read2_sum; h as usize], "stream_read_static", &label)?;
    let empty_write = ones(&[0])?;
    let empty_mix = ones(&[0, s])?;
    let read_only = static_k
        .read_only
        .call(
            charges,
            magnitude_kernels::stream_read_static::Args {
                hidden: &view(&streams, &[1, s, h], entry, &label)?,
                read: &read,
                read2: &empty_read2,
                write: &empty_write,
                mix: &empty_mix,
            },
        )
        .map_err(|error| qualification_dynamic("stream_read_static", &label, error))?;
    require_f32_near(&read_only.r0, &vec![s as f32; h as usize], "stream_read_static", &label)?;
    let joined = static_k
        .join
        .call(
            charges,
            stream_join::Args {
                residual: &streams,
                y: &ones(&[1, h])?,
                inject: &ones(&[1, s + s * s])?,
            },
        )
        .map_err(|error| qualification_dynamic("stream_join", &label, error))?
        .value;
    require_f32_near(&joined, &vec![s as f32 + 1.0; (s * h) as usize], "stream_join", &label)?;
    Ok(())
}

/// The widening of embedded rows into `streams` streams of `hidden`.
fn qualify_widening(
    charges: &seismic::Charges,
    h: u64,
    s: u64,
    kernels: &StreamsKernels,
    label: &str,
) -> Result<(), CatalogFailure> {
    let row_values = (0..h)
        .map(|index| (index % 7) as f32 - 3.0)
        .collect::<Vec<_>>();
    let row = semantic_f32(charges, &[1, h], &row_values, "repeat_rows", &label)?;
    let widened = kernels
        .repeat
        .call(charges, repeat_rows::Args {
            rows: &row,
            scales: &semantic_ones(charges, Element::f32(), &[s], "repeat_rows", &label)?,
        })
        .map_err(|error| qualification_dynamic("repeat_rows", &label, error))?
        .value;
    let copies = (0..s)
        .flat_map(|_| row_values.iter().copied())
        .collect::<Vec<_>>();
    require_f32_values(&widened, &copies, "repeat_rows", &label)
}
