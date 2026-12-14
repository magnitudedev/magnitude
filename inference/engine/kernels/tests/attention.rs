// `attention_decode` and `attention_prefill` in Qwen's form against their
// portable body (the reference interpreter, small shapes) and against a host
// model of that body (Qwen3.5-4B geometry, long contexts), on the local GPU
// (Metal, or Vulkan elsewhere) and the CPU.

mod common;
mod declared;

use magnitude_kernels::{attention_append_dense, attention_decode, attention_prefill};
use seismic::{
    BackendName, Device, Element, NativeSpecialization, SlabRegion, SlabTensor,
    Tensor,
};

include!("attention_common/fixtures.rs");

/// Device tensors of one case, in the family's Qwen form (see
/// `attention_k8v4.rs`).
struct Bound {
    query: Tensor,
    gate: Tensor,
    key: Tensor,
    value: Tensor,
    query_norm: Tensor,
    key_norm: Tensor,
    value_norm: Tensor,
    /// No sinks (`[0, heads]`).
    sinks: Tensor,
    components: Tensor,
    frequencies: Tensor,
    amplitudes: Tensor,
    coordinates: Tensor,
    visible: Tensor,
    fresh: Tensor,
    destinations: Tensor,
    selection: Tensor,
    block_slots: Tensor,
    /// No index-list source (`KS` = 0, `TS` = 0).
    selected_rows: Tensor,
    selected: Tensor,
    rotary_layout: Tensor,
    append_layout: Tensor,
    _history_key_slabs: SlabTensor,
    _history_value_slabs: SlabTensor,
    history_key: Tensor,
    history_value: Tensor,
    slab_rows: u32,
    /// What the case's kernel calls allocate through.
    charges: seismic::Charges,
}

/// Slab-stored key and value history. The two tensors' slabs are allocated
/// alternately, so a slab's successor in one tensor never follows it in
/// memory (a read running past a slab's rows lands in the other tensor).
fn history_slabs(
    device: &Device,
    case: &Case,
    slab_rows: u32,
    reuse_middle: bool,
    element: Element,
) -> [(SlabTensor, Tensor); 2] {
    let (rows, kv, width) = (case.history_rows, case.geometry.kv, case.geometry.w());
    let slab_rows = u64::from(slab_rows);
    let row_bytes = kv * width * stored_bytes(element, &[0.0]).len();
    let mut tensors = [&case.history_key, &case.history_value].map(|values| {
        let slabs = crate::common::slab_tensor(
            device,
            slab_rows,
            rows as u64,
            &vec![SlabRegion {
                element,
                row_shape: vec![kv as u64, width as u64],
            }]);
        let bytes = stored_bytes(element, values);
        (slabs, bytes)
    });
    for index in 0..(rows as u64).div_ceil(slab_rows) {
        for (slabs, bytes) in &mut tensors {
            slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
            let start = index * slab_rows;
            let count = slab_rows.min(rows as u64 - start);
            slabs
                .region_rows(0, start, count)
                .unwrap()
                .write_from_host(
                    &bytes[start as usize * row_bytes..(start + count) as usize * row_bytes],
                )
                .unwrap();
        }
    }
    if reuse_middle {
        assert!(rows as u64 > 2 * slab_rows);
        for (slabs, bytes) in &mut tensors {
            slabs.free_slab(1).unwrap();
            assert_eq!(slabs.add_slab(seismic::SlabFill::Zeroed).unwrap(), 1);
            let start = slab_rows as usize;
            slabs
                .region_rows(0, slab_rows, slab_rows)
                .unwrap()
                .write_from_host(
                    &bytes[start * row_bytes..(start + slab_rows as usize) * row_bytes],
                )
                .unwrap();
        }
    }
    tensors.map(|(slabs, _)| {
        let logical = slabs.logical_region(0).unwrap();
        (slabs, logical)
    })
}

impl Bound {
    fn new(device: &Device, case: &Case) -> Self {
        Self::new_with_slab_rows(device, case, case.history_rows as u32)
    }

    fn new_with_slab_rows(device: &Device, case: &Case, slab_rows: u32) -> Self {
        Self::new_with_options(device, case, slab_rows, false, Element::bf16())
    }

    fn new_with_reused_slab_rows(device: &Device, case: &Case, slab_rows: u32) -> Self {
        Self::new_with_options(device, case, slab_rows, true, Element::bf16())
    }

    /// The case's tensors with its activations and history stored in
    /// `element`.
    fn new_with_options(device: &Device, case: &Case, slab_rows: u32, reuse_middle: bool, element: Element) -> Self {
        let charges = seismic::Charges::tally(device);
        let Geometry { kv, g, p, .. } = case.geometry;
        let (m, w) = (case.rows, case.geometry.w());
        let [
            (history_key_slabs, history_key),
            (history_value_slabs, history_value),
        ] = history_slabs(device, case, slab_rows, reuse_middle, element);
        let (selected_rows, _) = no_picks(device, m, kv, w);
        let stored = |shape: &[usize], values: &[f32]| {
            let shape = shape.iter().map(|x| *x as u64).collect::<Vec<_>>();
            Tensor::from_host(&charges, element, &shape, &stored_bytes(element, values)).unwrap()
        };
        let selected = stored(&[0, kv, w], &[]);
        Self {
            query: stored(&[m, kv * g, 2 * w], &case.query_gate),
            gate: stored(&[m, kv * g, 0], &[]),
            key: stored(&[1, m, kv * w], &case.key),
            value: stored(&[1, m, kv * w], &case.value),
            query_norm: f32_tensor(device, &[1, w], &case.query_norm),
            key_norm: f32_tensor(device, &[1, w], &case.key_norm),
            value_norm: f32_tensor(device, &[0, w], &[]),
            sinks: f32_tensor(device, &[0, kv * g], &[]),
            components: i32_tensor(device, &[p], &case.components),
            frequencies: f32_tensor(device, &[p], &case.frequencies),
            amplitudes: f32_tensor(device, &[p], &vec![1.0; p]),
            coordinates: i32_tensor(device, &[m, 4], &case.coordinates),
            visible: i32_tensor(device, &[m, case.spans, 2], &case.visible),
            fresh: i32_tensor(device, &[m, 2], &case.fresh),
            destinations: i32_tensor(device, &[m], &case.destinations),
            selection: no_selection(device, m),
            block_slots: block_slots(device, 1),
            selected_rows,
            selected,
            rotary_layout: dense_layout(device),
            append_layout: dense_append_layout(device),
            _history_key_slabs: history_key_slabs,
            _history_value_slabs: history_value_slabs,
            history_key,
            history_value,
            slab_rows,
            charges,
        }
    }
}

/// `values` as `element` (BF16, F16 or F32) stores them, little-endian.
fn stored_bytes(element: Element, values: &[f32]) -> Vec<u8> {
    use seismic_lang::{registry::f16_bits, types::DType};
    match element.dtype() {
        Some(DType::BF16) => values.iter().flat_map(|value| bf16_bits(*value).to_le_bytes()).collect(),
        Some(DType::F16) => values.iter().flat_map(|value| f16_bits(*value).to_le_bytes()).collect(),
        Some(DType::F32) => values.iter().flat_map(|value| value.to_le_bytes()).collect(),
        other => panic!("no dense test storage for {other:?}"),
    }
}

/// The decode specializations to run on `device`, labelled: on the GPU the
/// statics with each (SPAN, PARTS, SIMDS) of `configs`; on CPU (no statics)
/// its one form, partitioned by the pool (`device.units`).
fn decode_specializations_on(
    device: &Device,
    geometry: Geometry,
    configs: &[(u64, u64, u64)],
) -> Vec<(String, NativeSpecialization)> {
    if is_cpu(device) {
        return vec![("Cpu".to_owned(), cpu_statics(geometry))];
    }
    configs
        .iter()
        .flat_map(|&(span, parts, simds)| {
            let base = qwen_form(statics(geometry), geometry)
                .with_param("SPAN", span)
                .with_param("PARTS", parts)
                .with_param("SIMDS", simds)
                .with_param("MATRIX", 0);
            // Metal's vector form also names its (unused) matrix key tile.
            let base = if device.backend() == BackendName::Metal {
                base.with_param("KEYS", 16).with_param("TOKENS", 1)
            } else {
                base
            };
            let label = format!(
                "{:?} (SPAN, PARTS, SIMDS) {:?}",
                device.backend(),
                (span, parts, simds)
            );
            // The query group also splits across simdgroups/subgroups: every
            // admissible slicing.
            decode_slices(geometry, simds)
                .map(|slices| {
                    (
                        format!("{label} SLICES {slices}"),
                        base.clone().with_param("SLICES", slices),
                    )
                })
                .collect::<Vec<_>>()
        })
        .chain(vulkan_matrix_specialization(device, geometry, configs[0].1))
        .chain(metal_matrix_specializations(device, geometry, configs[0].1))
        .collect()
}

/// Metal's grouped-query matrix decode form at `geometry` over `parts`
/// partitions, one row and four rows per threadgroup where admissible: a
/// simdgroup's outputs cover at most 128 columns of every 8-row block, one
/// team of the column slices (four simdgroups for one slice), 16-key tiles.
fn metal_matrix_specializations(
    device: &Device,
    geometry: Geometry,
    parts: u64,
) -> Vec<(String, NativeSpecialization)> {
    if device.backend() != BackendName::Metal {
        return Vec::new();
    }
    let (w, keys) = (geometry.w() as u64, 16u64);
    [1u64, 4]
        .into_iter()
        .filter_map(|tokens| {
            let rows = (tokens * geometry.g as u64).div_ceil(8) * 8;
            let cols = (rows / 8 * w / 128).max(1);
            let simds = if cols > 1 { cols } else { 4 };
            let exchange = if cols > 1 {
                2 * simds * rows * keys * 4
            } else {
                0
            };
            let bytes = rows * w * 2
                + (simds * keys * (w / cols + 8) * 2 + exchange).max(rows * w * 4)
                + simds / cols * rows * 8;
            (w % cols == 0 && (w / cols) % 32 == 0 && bytes <= 32768).then(|| {
                (
                    format!(
                        "Metal matrix (PARTS, SIMDS, TOKENS) {:?}",
                        (parts, simds, tokens)
                    ),
                    qwen_form(statics(geometry), geometry)
                        .with_param("SPAN", 32)
                        .with_param("PARTS", parts)
                        .with_param("SIMDS", simds)
                        .with_param("SLICES", 1)
                        .with_param("MATRIX", 1)
                        .with_param("KEYS", keys)
                        .with_param("TOKENS", tokens),
                )
            })
        })
        .collect()
}

/// Vulkan's grouped-query matrix decode form at `geometry` over `parts`
/// partitions: the fewest subgroups, two at least, whose 16-row blocks hold
/// the query group within the declaration's shared bytes (the K/V tile and
/// the subgroup scratch, and the query tile and its rows' factors unless
/// the queries stage in scratch); none where no count fits.
fn vulkan_matrix_specialization(
    device: &Device,
    geometry: Geometry,
    parts: u64,
) -> Option<(String, NativeSpecialization)> {
    if device.backend() != BackendName::Vulkan {
        return None;
    }
    let (g, w) = (geometry.g as u64, geometry.w() as u64);
    let simds = [2u64, 4, 8].into_iter().find(|simds| {
        let tiles = 64 * (w.min(256) + 8) + simds * 2048;
        g <= simds * 16
            && tiles <= 32768
            && (g * w * 2 > 32768 || tiles + simds * 16 * ((w + 8) * 2 + 4) <= 32768)
    })?;
    Some((
        format!("Vulkan matrix (PARTS, SIMDS) {:?}", (parts, simds)),
        qwen_form(statics(geometry), geometry)
            .with_param("SPAN", 32)
            .with_param("PARTS", parts)
            .with_param("SIMDS", simds)
            .with_param("SLICES", 1)
            .with_param("MATRIX", 1),
    ))
}

/// The CPU forms' statics: the head width and Qwen's form.
fn cpu_statics(geometry: Geometry) -> NativeSpecialization {
    qwen_form(
        NativeSpecialization::new()
            .with_static("P", geometry.p as u64)
            .with_static("S", geometry.s as u64),
        geometry,
    )
}

/// The prefill specializations to run on `device`, labelled: on the GPU the
/// statics with each (QT, SPLIT_GROUPS) of `configs`; on CPU its statics
/// alone, every parameter at its declared default.
fn prefill_specializations_on(
    device: &Device,
    geometry: Geometry,
    configs: &[(u64, u64)],
) -> Vec<(String, NativeSpecialization)> {
    if is_cpu(device) {
        return vec![("Cpu".to_owned(), cpu_statics(geometry))];
    }
    // Metal runs every configuration with staged K/V tiles, and query tiles
    // of whole 16-row simdgroups in the direct form too.
    let metal = device.backend() == BackendName::Metal;
    configs
        .iter()
        .flat_map(|&(query_tile, split_groups)| {
            let direct = metal && query_tile >= 16;
            [0, 1]
                .into_iter()
                .take(1 + usize::from(direct))
                .map(move |direct| ((query_tile, split_groups), direct))
        })
        .map(|((query_tile, split_groups), direct)| {
            // Vulkan's matrix form tiles ROWS = 64 matrix rows (query tile x
            // query heads), the one tile admissible at every tested
            // geometry, whatever QT asks for.
            let params = if device.backend() == BackendName::Vulkan {
                vulkan_prefill_matrix(64, if split_groups == 1 { 128 } else { split_groups })
            } else {
                vec![("QT", query_tile), ("SPLIT_GROUPS", split_groups)]
            };
            let specialization = params
                .into_iter()
                .fold(qwen_form(statics(geometry), geometry), |s, (name, value)| s.with_param(name, value));
            (
                format!(
                    "{:?} (QT, SPLIT_GROUPS, DIRECT) {:?}",
                    device.backend(),
                    (query_tile, split_groups, direct)
                ),
                // Metal splits a kv head's query heads into groups of HEADS:
                // here one group, the smallest declared value holding them.
                if device.backend() == BackendName::Metal {
                    specialization
                        .with_param("HEADS", (geometry.g.next_power_of_two() as u64).min(16))
                        .with_param("DIRECT", direct)
                        .with_param("KEYS", 8)
                } else {
                    specialization
                },
            )
        })
        .collect()
}

fn decode_kernel(
    device: &Device,
    specialization: &NativeSpecialization,
) -> seismic::NativeKernel<attention_decode::Entry> {
    decode_kernel_in(device, specialization, Element::bf16())
}

/// [`decode_kernel`] with activations and history in `element`.
fn decode_kernel_in(
    device: &Device,
    specialization: &NativeSpecialization,
    element: Element,
) -> seismic::NativeKernel<attention_decode::Entry> {
    // Without sinks (`attention_family.rs` covers them); every parameter a
    // case leaves unpinned at its declared default.
    let entry = attention_decode::native_entry_with(attention_decode::Elements { A: element });
    let specialization = declared::declared_at(
        device,
        &entry,
        &dense_statics(specialization.clone().with_static("SK", 0)),
    )
    .unwrap();
    entry.prepare(device, &specialization).unwrap()
}

fn prefill_kernel(
    device: &Device,
    specialization: &NativeSpecialization,
) -> seismic::NativeKernel<attention_prefill::Entry> {
    let entry = attention_prefill::native_entry_with(attention_prefill::Elements { A: Element::bf16() });
    let specialization = declared::declared_at(
        device,
        &entry,
        &visible_prefill(device, dense_statics(specialization.clone().with_static("SK", 0))),
    )
    .unwrap();
    entry.prepare(device, &specialization).unwrap()
}

/// The family entries' arguments of a bound case.
macro_rules! args {
    (attention_append_dense, $bound:expr, $case:expr) => {
        attention_append_dense::Args {
            key: &$bound.key,
            value: &$bound.value,
            key_norm: &$bound.key_norm,
            value_norm: &$bound.value_norm,
            rotary_components: &$bound.components,
            rotary_frequencies: &$bound.frequencies,
            rotary_amplitudes: &$bound.amplitudes,
            coordinates: &$bound.coordinates,
            destinations: &$bound.destinations,
            history_key: &mut $bound.history_key,
            history_value: &mut $bound.history_value,
            form: &$bound.append_layout,
            epsilon: $case.epsilon,
            slab_rows: $bound.slab_rows,
            key_block: 0,
            key_element: 0,
            key_scale: 0,
            key_amax_floor: 0.0,
        }
    };
    (attention_prefill, $bound:expr, $case:expr) => {
        attention_prefill::Args {
            query: &$bound.query,
            gate: &$bound.gate,
            key: &$bound.key,
            value: &$bound.value,
            query_norm: &$bound.query_norm,
            key_norm: &$bound.key_norm,
            value_norm: &$bound.value_norm,
            sinks: &$bound.sinks,
            rotary_components: &$bound.components,
            rotary_frequencies: &$bound.frequencies,
            rotary_amplitudes: &$bound.amplitudes,
            coordinates: &$bound.coordinates,
            visible: &$bound.visible,
            fresh: &$bound.fresh,
            destinations: &$bound.destinations,
            selection: &$bound.selection,
            block_slots: &$bound.block_slots,
            selected_rows: &$bound.selected_rows,
            selected: &$bound.selected,
            history_key: &mut $bound.history_key,
            history_value: &mut $bound.history_value,
            form: &$bound.rotary_layout,
            epsilon: $case.epsilon,
            scale: $case.scale,
            gate_function: 0,
            slab_rows: $bound.slab_rows,
            selected_slab_rows: 1,
            key_block: 0,
            key_element: 0,
            key_scale: 0,
            key_amax_floor: 0.0,
        }
    };
    ($module:ident, $bound:expr, $case:expr) => {
        $module::Args {
            query: &$bound.query,
            gate: &$bound.gate,
            key: &$bound.key,
            value: &$bound.value,
            query_norm: &$bound.query_norm,
            key_norm: &$bound.key_norm,
            value_norm: &$bound.value_norm,
            sinks: &$bound.sinks,
            rotary_components: &$bound.components,
            rotary_frequencies: &$bound.frequencies,
            rotary_amplitudes: &$bound.amplitudes,
            coordinates: &$bound.coordinates,
            visible: &$bound.visible,
            fresh: &$bound.fresh,
            destinations: &$bound.destinations,
            selected_rows: &$bound.selected_rows,
            selected: &$bound.selected,
            history_key: &mut $bound.history_key,
            history_value: &mut $bound.history_value,
            form: &$bound.rotary_layout,
            epsilon: $case.epsilon,
            scale: $case.scale,
            gate_function: 0,
            slab_rows: $bound.slab_rows,
            selected_slab_rows: 1,
            key_block: 0,
            key_element: 0,
            key_scale: 0,
            key_amax_floor: 0.0,
        }
    };
}

fn run_decode(
    kernel: &seismic::NativeKernel<attention_decode::Entry>,
    bound: &mut Bound,
    case: &Case,
) -> Tensor {
    kernel
        .call(&bound.charges, args!(attention_decode, bound, case))
        .unwrap()
        .value
}

fn run_prefill(
    kernel: &seismic::NativeKernel<attention_prefill::Entry>,
    bound: &mut Bound,
    case: &Case,
) -> Tensor {
    kernel
        .call(&bound.charges, args!(attention_prefill, bound, case))
        .unwrap()
        .value
}

/// Gated outputs agree within bf16 publication plus reduced-precision query
/// staging; histories agree exactly except for keys, which may differ by one
/// bf16 step from transcendental rounding.
fn check(
    label: &str,
    case: &Case,
    gated: &Tensor,
    bound: &Bound,
    expected: &(Vec<f32>, Vec<f32>, Vec<f32>),
) {
    let actual = bf16_values(gated);
    assert_eq!(actual.len(), expected.0.len(), "{label}: gated shape");
    let mut worst = 0.0f32;
    for (index, (a, e)) in actual.iter().zip(&expected.0).enumerate() {
        let error = (a - e).abs();
        worst = worst.max(error);
        assert!(
            error <= 4.0e-3 + 1.6e-2 * e.abs(),
            "{label}: gated[{index}] (row {}, head {}, column {}) device {a} expected {e}",
            index / (case.geometry.kv * case.geometry.g * case.geometry.w()),
            index / case.geometry.w() % (case.geometry.kv * case.geometry.g),
            index % case.geometry.w()
        );
    }
    let key = bf16_values(&bound.history_key);
    for (index, (a, e)) in key.iter().zip(&expected.1).enumerate() {
        assert!(
            (a - e).abs() <= 8.0e-3 * e.abs().max(1.0),
            "{label}: history_key[{index}] device {a} expected {e}"
        );
    }
    assert_eq!(
        bf16_values(&bound.history_value),
        expected.2,
        "{label}: history_value"
    );
    eprintln!("{label}: max |gated error| {worst:.2e}");
}

/// The portable body (reference interpreter) agrees with the host model of
/// it, so the host model stands for the body at shapes the interpreter cannot
/// reach.
fn check_host_model_against_portable_body(entry: &str, case: &Case) {
    use seismic_lang::{
        entry::ElementBindings,
        failure::SourceTermination,
        interp::{Arg, Interpreter, OutcomeValue, TensorData},
        reference_math::ReferenceScalar,
        registry,
        types::DType,
    };
    let module = crate::common::kernels();
    let logical = module
        .entry(
            module.entry_named(entry).unwrap(),
            &ElementBindings::new().bind("A", registry::dense(DType::BF16)),
        )
        .unwrap();
    let Geometry { kv, g, p, .. } = case.geometry;
    let (m, w, t) = (case.rows, case.geometry.w(), case.history_rows);
    let mut interpreter = Interpreter::new(&logical);
    let mut tensor = |dtype, shape: Vec<usize>, values: Vec<f64>| {
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(dtype, shape, values)))
    };
    let floats = |values: &[f32]| values.iter().map(|x| f64::from(*x)).collect::<Vec<_>>();
    let ints = |values: &[i32]| values.iter().map(|x| f64::from(*x)).collect::<Vec<_>>();
    let mut args = vec![
        tensor(
            DType::BF16,
            vec![m, kv * g, 2 * w],
            floats(&case.query_gate),
        ),
        tensor(DType::BF16, vec![m, kv * g, 0], Vec::new()),
        tensor(DType::BF16, vec![1, m, kv * w], floats(&case.key)),
        tensor(DType::BF16, vec![1, m, kv * w], floats(&case.value)),
        tensor(DType::F32, vec![1, w], floats(&case.query_norm)),
        tensor(DType::F32, vec![1, w], floats(&case.key_norm)),
        tensor(DType::F32, vec![0, w], Vec::new()),
        // No sinks.
        tensor(DType::F32, vec![0, kv * g], Vec::new()),
        tensor(DType::I32, vec![p], ints(&case.components)),
        tensor(DType::F32, vec![p], floats(&case.frequencies)),
        tensor(DType::F32, vec![p], vec![1.0; p]),
        tensor(DType::I32, vec![m, 4], ints(&case.coordinates)),
        tensor(DType::I32, vec![m, case.spans, 2], ints(&case.visible)),
        tensor(DType::I32, vec![m, 2], ints(&case.fresh)),
        tensor(DType::I32, vec![m], ints(&case.destinations)),
        // No index-list source (KS = 0, TS = 0).
        tensor(DType::I32, vec![m, 0], Vec::new()),
        tensor(DType::BF16, vec![0, kv, w], Vec::new()),
        tensor(DType::BF16, vec![t, kv, w], floats(&case.history_key)),
        tensor(DType::BF16, vec![t, kv, w], floats(&case.history_value)),
        // Half-split leading rotary pairs, no output rotary, own values, no
        // key rounding.
        tensor(DType::I32, vec![0, 0, 0, 0, 0, 0, 0], Vec::new()),
        Arg::Scalar(ReferenceScalar::F32(case.epsilon.to_bits())),
        Arg::Scalar(ReferenceScalar::F32(case.scale.to_bits())),
        Arg::Scalar(ReferenceScalar::I32(0)),
        Arg::Scalar(ReferenceScalar::U32(t as u32)),
        Arg::Scalar(ReferenceScalar::U32(1)),
        Arg::Scalar(ReferenceScalar::I32(0)),
        Arg::Scalar(ReferenceScalar::I32(0)),
        Arg::Scalar(ReferenceScalar::I32(0)),
        Arg::Scalar(ReferenceScalar::F32(0.0f32.to_bits())),
    ];
    // The prefill takes its WorkList bitmap (none: B = 0) and block keys
    // (BR = 1) after the destinations.
    let prefill = entry == "attention_prefill";
    if prefill {
        args.insert(15, tensor(DType::I32, vec![0, 1], Vec::new()));
        args.insert(15, tensor(DType::U32, vec![m, 0], Vec::new()));
    }
    // The history planes' parameter ordinals.
    let planes = if prefill { 19 } else { 17 };
    let outcome = interpreter.run(&args).unwrap();
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("{entry} portable body failed: {failure}");
    }
    let expected = case.expected();
    let result = outcome.results().next().unwrap();
    let OutcomeValue::Tensor(gated) = result.value() else {
        panic!("{entry} returns a tensor")
    };
    for (index, e) in expected.0.iter().enumerate() {
        let a = gated.read(index).unwrap() as f32;
        assert!(
            (a - e).abs() <= 1.0e-3 + 8.0e-3 * e.abs(),
            "{entry} portable gated[{index}] {a}, host model {e}"
        );
    }
    let inputs = outcome.inputs().collect::<Vec<_>>();
    for (ordinal, expected, name) in [
        (planes, &expected.1, "history_key"),
        (planes + 1, &expected.2, "history_value"),
    ] {
        let input = inputs
            .iter()
            .find(|input| input.ordinal() == ordinal)
            .unwrap();
        let tensor = input.tensor();
        for (index, e) in expected.iter().enumerate() {
            let a = tensor.read(index).unwrap() as f32;
            assert!(
                (a - e).abs() <= 8.0e-3 * e.abs().max(1.0),
                "{entry} portable {name}[{index}] {a}, host model {e}"
            );
        }
    }
}

#[test]
fn decode_matches_portable_body() {
    let case = Case::new(SMALL, 64, 2, &decode_rows(5), 11);
    check_host_model_against_portable_body("attention_decode", &case);
    for device in devices() {
        decode_matches_portable_body_on(&device, &case);
    }
}

fn decode_matches_portable_body_on(device: &Device, case: &Case) {
    let expected = case.expected();
    for (config, specialization) in
        decode_specializations_on(device, SMALL, &[(64, 32, 8), (32, 16, 4), (256, 8, 8)])
    {
        let kernel = decode_kernel(device, &specialization);
        let mut bound = Bound::new(device, case);
        let gated = run_decode(&kernel, &mut bound, case);
        check(
            &format!("small decode {config}"),
            case,
            &gated,
            &bound,
            &expected,
        );
    }
}

// 300 history rows are 10 key tiles: SPLIT_GROUPS 1 keeps one key partition
// per query tile; 256 splits the first sequence's history spans over two
// partitions and merges them, while its short second sequence stays unsplit.
fn prefill_case() -> Case {
    Case::new(SMALL, 400, 2, &prefill_rows(20, 300), 23)
}

#[test]
fn prefill_host_model_matches_portable_body() {
    check_host_model_against_portable_body("attention_prefill", &prefill_case());
}

#[test]
fn prefill_natives_match_host_model() {
    let case = prefill_case();
    for device in devices() {
        seismic_native_tests::progress(format_args!("prefill on {:?}", device.backend()));
        prefill_matches_portable_body_on(&device, &case);
    }
}

/// A 192-column head: each lane holds six columns, a count no staged uvec4
/// divides, so the matrix form gathers each uvec4 of a staged row from the
/// lanes holding its columns.
#[test]
fn prefill_with_six_columns_a_lane_matches_host_model() {
    let case = Case::new(Geometry { kv: 1, g: 2, p: 48, s: 96 }, 400, 2, &prefill_rows(20, 300), 29);
    for device in devices() {
        seismic_native_tests::progress(format_args!("six-column prefill on {:?}", device.backend()));
        prefill_matches_portable_body_on(&device, &case);
    }
}

fn prefill_matches_portable_body_on(device: &Device, case: &Case) {
    let expected = case.expected();
    for (config, specialization) in
        prefill_specializations_on(device, case.geometry, &[(16, 1), (8, 1), (16, 256), (8, 256)])
    {
        seismic_native_tests::progress(format_args!("small prefill {config}"));
        let kernel = prefill_kernel(device, &specialization);
        let mut bound = Bound::new(device, case);
        let gated = run_prefill(&kernel, &mut bound, case);
        check(
            &format!("small prefill {config}"),
            case,
            &gated,
            &bound,
            &expected,
        );
    }
}

#[test]
fn attention_reads_and_writes_across_history_slabs() {
    let rows = [
        Row {
            spans: vec![(0, 16)],
            fresh: (0, 1),
            destination: 49,
            position: 16,
        },
        Row {
            spans: vec![(32, 48)],
            fresh: (1, 2),
            destination: 50,
            position: 16,
        },
    ];
    let case = Case::new(SMALL, 64, 1, &rows, 41);
    check_attention_slab_case(&case, false);
}

/// Visible spans crossing slab edges (one span over the whole synthetic
/// history, several slabs deep): the entries walk each slab's part of a
/// span.
#[test]
fn attention_reads_spans_crossing_history_slabs() {
    let rows = [
        Row {
            spans: vec![(0, 200)],
            fresh: (0, 1),
            destination: 200,
            position: 200,
        },
        Row {
            spans: vec![(7, 150), (170, 199)],
            fresh: (1, 2),
            destination: 201,
            position: 199,
        },
    ];
    let case = Case::new(SMALL, 224, 2, &rows, 43);
    // A reused middle slab puts consecutive slabs at unrelated addresses.
    check_attention_slab_case(&case, false);
    check_attention_slab_case(&case, true);
    // Every decode configuration's walk.
    let expected = case.expected();
    for device in devices() {
        for (config, specialization) in
            decode_specializations_on(&device, SMALL, &[(32, 16, 4), (64, 8, 8), (128, 32, 4)])
        {
            for reused in [false, true] {
                let mut bound = Bound::new_with_options(&device, &case, 32, reused, Element::bf16());
                let gated = run_decode(&decode_kernel(&device, &specialization), &mut bound, &case);
                check(
                    &format!("crossing-span decode {config} reused={reused}"),
                    &case,
                    &gated,
                    &bound,
                    &expected,
                );
            }
        }
    }
}

#[test]
fn attention_reads_and_writes_after_reusing_an_interior_slab() {
    let rows = [
        Row {
            spans: vec![(0, 16)],
            fresh: (0, 1),
            destination: 81,
            position: 16,
        },
        Row {
            spans: vec![(32, 48)],
            fresh: (1, 2),
            destination: 82,
            position: 16,
        },
    ];
    let case = Case::new(SMALL, 96, 1, &rows, 41);
    check_attention_slab_case(&case, true);
}

fn check_attention_slab_case(case: &Case, reused: bool) {
    let expected = case.expected();
    for device in seismic_native_tests::devices(&[BackendName::Cpu, BackendName::Metal, BackendName::Cuda, BackendName::Vulkan]) {
        let backend = device.backend();
        // CUDA: the vector and the grouped-query matrix forms.
        let decode_specs = if backend == BackendName::Cuda {
            [(4, 0, 2, 1), (1, 1, 3, 2)]
                .into_iter()
                .map(|(warps, matrix, stages, columns)| {
                    qwen_form(statics(SMALL), SMALL)
                        .with_param("PARTS", 12)
                        .with_param("WARPS", warps)
                        .with_param("SLICES", 1)
                        .with_param("MATRIX", matrix)
                        .with_param("STAGES", stages)
                        .with_param("COLUMNS", columns)
                        .with_param("QREG", 0)
                })
                .collect::<Vec<_>>()
        } else {
            vec![
                decode_specializations_on(&device, SMALL, &[(32, 16, 4)])
                    .into_iter()
                    .next()
                    .unwrap()
                    .1,
            ]
        };
        for decode_spec in &decode_specs {
            let mut bound = if reused {
                Bound::new_with_reused_slab_rows(&device, case, 32)
            } else {
                Bound::new_with_slab_rows(&device, case, 32)
            };
            let gated = run_decode(&decode_kernel(&device, decode_spec), &mut bound, case);
            check(
                &format!("{backend:?} slab decode {decode_spec:?}"),
                case,
                &gated,
                &bound,
                &expected,
            );
        }

        let prefill_spec = if backend == BackendName::Cuda {
            qwen_form(statics(SMALL), SMALL)
                .with_param("WARPS", 4)
                .with_param("SPLIT_GROUPS", 1)
                .with_param("STAGES", 3)
                .with_param("COLUMNS", 2)
                .with_param("QREG", 1)
        } else {
            prefill_specializations_on(&device, SMALL, &[(8, 1)])
                .into_iter()
                .next()
                .unwrap()
                .1
        };
        let mut bound = if reused {
            Bound::new_with_reused_slab_rows(&device, case, 32)
        } else {
            Bound::new_with_slab_rows(&device, case, 32)
        };
        let gated = run_prefill(&prefill_kernel(&device, &prefill_spec), &mut bound, case);
        check(
            &format!("{backend:?} slab prefill"),
            case,
            &gated,
            &bound,
            &expected,
        );
    }
}

/// Qwen3.5-35B-A3B: two key/value heads of eight query heads each. The
/// target stores its history in k8v4; the draft head's dense history is the
/// only dense attention at this group size.
const QWEN35B: Geometry = Geometry {
    kv: 2,
    g: 8,
    p: 32,
    s: 192,
};

#[test]
fn eight_query_group_decode_matches_host_model() {
    let case = Case::new(QWEN35B, 128, 2, &decode_rows(40), 13);
    let expected = case.expected();
    for device in devices() {
        for (config, specialization) in decode_specializations_on(
            &device,
            QWEN35B,
            &[(32, 16, 4), (64, 8, 8), (128, 16, 4), (32, 16, 8)],
        ) {
            let kernel = decode_kernel(&device, &specialization);
            let mut bound = Bound::new(&device, &case);
            let gated = run_decode(&kernel, &mut bound, &case);
            check(
                &format!("group-8 decode {config}"),
                &case,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

#[test]
fn eight_query_group_prefill_matches_host_model() {
    let case = Case::new(QWEN35B, 400, 2, &prefill_rows(20, 300), 29);
    let expected = case.expected();
    for device in devices() {
        for (config, specialization) in
            prefill_specializations_on(&device, QWEN35B, &[(16, 1), (8, 256), (16, 256)])
        {
            let kernel = prefill_kernel(&device, &specialization);
            let mut bound = Bound::new(&device, &case);
            let gated = run_prefill(&kernel, &mut bound, &case);
            check(
                &format!("group-8 prefill {config}"),
                &case,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

#[test]
fn qwen_geometry_speculative_decode_matches_host_model() {
    for device in devices() {
        qwen_geometry_speculative_decode_matches_host_model_on(&device);
    }
}

/// Register-held queries reuse the operand stage region only after every
/// query fragment is captured. Exercise empty partitions, padded query rows,
/// and the long-history verification shape against the dense host model.
#[test]
#[ignore = "bounded CUDA register-query decode qualification"]
fn cuda_register_query_decode_matches_host_model() {
    let device = seismic::Devices::discover(&[])
        .unwrap()
        .open_backend(BackendName::Cuda)
        .expect("CUDA qualification requires CUDA");
    let geometry = Geometry {
        kv: 4,
        g: 6,
        p: 32,
        s: 192,
    };
    let specialization = qwen_form(statics(geometry), geometry)
        .with_param("PARTS", 12)
        .with_param("WARPS", 4)
        .with_param("SLICES", 1)
        .with_param("MATRIX", 1)
        .with_param("STAGES", 2)
        .with_param("COLUMNS", 1)
        .with_param("QREG", 1);
    let kernel = decode_kernel(&device, &specialization);
    for (rows, context) in [(1, 1), (8, 1), (8, 65536)] {
        let case = Case::new(
            geometry,
            context as usize + rows,
            1,
            &speculative_rows(rows, context),
            13,
        );
        let expected = case.expected();
        let mut bound = Bound::new(&device, &case);
        let gated = run_decode(&kernel, &mut bound, &case);
        check(
            &format!("CUDA register-query decode {rows} rows context {context}"),
            &case,
            &gated,
            &bound,
            &expected,
        );
    }
}

fn qwen_geometry_speculative_decode_matches_host_model_on(device: &Device) {
    for context in [256, 4096, 16384] {
        for rows in [1, 8] {
            let case = Case::new(
                QWEN,
                context as usize + rows,
                1,
                &speculative_rows(rows, context),
                13,
            );
            let expected = case.expected();
            let configs = [
                (32, 16, 4),
                (32, 16, 8),
                (64, 32, 8),
                (128, 8, 8),
                (256, 32, 4),
            ];
            for (config, specialization) in decode_specializations_on(device, QWEN, &configs) {
                let kernel = decode_kernel(device, &specialization);
                let mut bound = Bound::new(device, &case);
                let gated = run_decode(&kernel, &mut bound, &case);
                check(
                    &format!("speculative decode {rows} rows context {context} {config}"),
                    &case,
                    &gated,
                    &bound,
                    &expected,
                );
            }
        }
    }
}

#[test]
fn qwen_geometry_decode_and_prefill_match_host_model() {
    for device in devices() {
        qwen_geometry_decode_and_prefill_match_host_model_on(&device);
    }
}

fn qwen_geometry_decode_and_prefill_match_host_model_on(device: &Device) {
    for (context, configs) in [
        (256, vec![(64, 32, 8), (32, 16, 4)]),
        (4096, vec![(64, 32, 8), (256, 16, 4)]),
        (16384, vec![(64, 32, 8), (32, 8, 4), (256, 16, 8)]),
    ] {
        let case = Case::new(QWEN, context + 128, 2, &decode_rows(context as i32 - 40), 5);
        let expected = case.expected();
        for (config, specialization) in decode_specializations_on(device, QWEN, &configs) {
            let kernel = decode_kernel(device, &specialization);
            let mut bound = Bound::new(device, &case);
            let gated = run_decode(&kernel, &mut bound, &case);
            check(
                &format!("decode context {context} {config}"),
                &case,
                &gated,
                &bound,
                &expected,
            );
        }
    }
    for (rows, history, configs) in [
        (40, 300, vec![(16, 1), (8, 256)]),
        (128, 1000, vec![(16, 256), (8, 128)]),
        (64, 4096, vec![(16, 256), (8, 512)]),
        (48, 16384, vec![(16, 256), (8, 128)]),
    ] {
        let case = Case::new(
            QWEN,
            history as usize + 256,
            2,
            &prefill_rows(rows, history),
            7,
        );
        let expected = case.expected();
        for (config, specialization) in prefill_specializations_on(device, QWEN, &configs) {
            let kernel = prefill_kernel(device, &specialization);
            let mut bound = Bound::new(device, &case);
            let gated = run_prefill(&kernel, &mut bound, &case);
            check(
                &format!("prefill {rows} rows after {history} {config}"),
                &case,
                &gated,
                &bound,
                &expected,
            );
        }
    }
}

/// State-only priming must publish the same K/V as ordinary attention,
/// including slab boundaries and ignored destinations, without an output.
#[test]
fn dense_append_publishes_only_the_same_history_as_prefill() {
    let rows = [
        Row {
            spans: vec![(0, 16)],
            fresh: (0, 1),
            destination: 31,
            position: 16,
        },
        Row {
            spans: vec![(0, 16)],
            fresh: (1, 2),
            destination: 32,
            position: 17,
        },
        Row {
            spans: vec![(0, 16)],
            fresh: (2, 3),
            destination: -1,
            position: 18,
        },
    ];
    let case = Case::new(SMALL, 64, 1, &rows, 97);
    let expected = case.expected();
    for device in seismic_native_tests::devices(&[BackendName::Cpu, BackendName::Metal]) {
        let backend = device.backend();
        let specialization = if is_cpu(&device) {
            cpu_statics(SMALL)
        } else {
            qwen_form(statics(SMALL), SMALL)
        };
        let append = declared::prepared(
            &device,
            &attention_append_dense::native_entry_with(attention_append_dense::Elements { A: Element::bf16() }),
            &append_specialization(&specialization),
        )
        .unwrap();
        let mut appended = Bound::new_with_slab_rows(&device, &case, 32);
        append
            .call(&appended.charges, args!(attention_append_dense, appended, case))
            .unwrap();
        let mut full = Bound::new_with_slab_rows(&device, &case, 32);
        let prefill = prefill_specializations_on(&device, SMALL, &[(16, 1)])
            .remove(0)
            .1;
        let _ = run_prefill(&prefill_kernel(&device, &prefill), &mut full, &case);
        let actual_key = bf16_values(&appended.history_key);
        assert_eq!(
            actual_key,
            bf16_values(&full.history_key),
            "{backend:?}: keys"
        );
        assert_eq!(
            bf16_values(&appended.history_value),
            bf16_values(&full.history_value),
            "{backend:?}: values"
        );
        for (a, e) in actual_key.iter().zip(&expected.1) {
            assert!(
                (a - e).abs() <= 8.0e-3 * e.abs().max(1.0),
                "{backend:?}: host key {a} != {e}"
            );
        }
        assert_eq!(
            bf16_values(&appended.history_value),
            expected.2,
            "{backend:?}: host values"
        );
        eprintln!("{backend:?}: dense append exact prefill state; host reference agrees");
    }
}

fn append_specialization(specialization: &NativeSpecialization) -> NativeSpecialization {
    specialization
        .statics()
        .iter()
        .filter(|(name, _)| !matches!(name.as_str(), "G" | "I" | "U" | "NQ" | "RO" | "AB"))
        .fold(NativeSpecialization::new(), |spec, (name, value)| {
            spec.with_static(name, *value)
        })
        // No key rounding.
        .with_static("KR", 0)
}

/// One kv head of twelve query heads (a tile of eight, then four).
const WIDE_GROUP: Geometry = Geometry { kv: 1, g: 12, p: 16, s: 32 };
/// LFM2.5-2.6B's attention: eight kv heads of four query heads, 64 columns.
const LFM: Geometry = Geometry { kv: 8, g: 4, p: 32, s: 0 };

/// The CPU's vector tier against its portable tier, bit for bit: x86-64-v2
/// runs the portable body (over rows widened into scratch,
/// the body every x86 tier ran before the vector body), the detected tier
/// the vector body. Dense decode at each activation element over the pool's
/// partitions, histories of 17, 77 and 1000 keys (none a whole number of
/// 32-key blocks), and query groups of 2, 4 and 12.
#[test]
#[cfg(target_arch = "x86_64")]
fn cpu_vector_tier_matches_portable_tier() {
    let Some(device) = seismic_native_tests::devices(&[BackendName::Cpu]).into_iter().next() else {
        return;
    };
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    for (geometry, base) in [(SMALL, 5), (WIDE_GROUP, 65), (LFM, 988)] {
        let case = Case::new(geometry, base as usize + 64, 2, &decode_rows(base), 31);
        for element in [Element::bf16(), Element::f16(), Element::f32()] {
            let run = |tier: u64| {
                let specialization = cpu_statics(geometry).with_param("cpu.tier", tier);
                let kernel = decode_kernel_in(&device, &specialization, element);
                let mut bound = Bound::new_with_options(&device, &case, 48, false, element);
                run_decode(&kernel, &mut bound, &case).read_to_host().unwrap()
            };
            // Tier 0 is the detected tier; 1 names x86-64-v2.
            assert!(
                run(0) == run(1),
                "KV {} G {} W {} {element:?}: the vector tier differs from the portable tier",
                geometry.kv,
                geometry.g,
                geometry.w()
            );
        }
    }
}

/// On the CPU, each (kv head, row) splits its keys into one partition per
/// pool participant (`device.units`), max(128, ceil(keys / units)) keys
/// each. Histories set against the pool fill one partition and leave the
/// rest empty (one partition's merge), fill about half of them, and fill
/// every one with more than 128 keys; each matches the host model, beside a
/// row that sees nothing (every partition empty).
#[test]
fn cpu_decode_matches_host_model_at_every_partition_fill() {
    use seismic::device::DeviceValues;
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cpu) else { return };
    let units = device.properties().value("units") as i32;
    for base in [5, 64 * units, 128 * units + 65] {
        let case = Case::new(SMALL, base as usize + 64, 2, &decode_rows(base), 43);
        let expected = case.expected();
        let kernel = decode_kernel(&device, &cpu_statics(SMALL));
        let mut bound = Bound::new(&device, &case);
        let gated = run_decode(&kernel, &mut bound, &case);
        check(
            &format!("Cpu decode over {} history keys on {units} participants", base + 12),
            &case,
            &gated,
            &bound,
            &expected,
        );
    }
}

/// Qwen3-8B's attention: eight kv heads of four query heads, 128 columns.
const QWEN3_8B: Geometry = Geometry { kv: 8, g: 4, p: 64, s: 0 };

/// The CPU prefill's row blocks never change result bits: every declared
/// ROWS gives the same bits over rows of two sequences (blocks whose rows
/// share their keys, blocks across the boundary, padding rows), and they
/// match the host model.
#[test]
fn cpu_prefill_row_blocks_keep_result_bits() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cpu) else { return };
    let case = Case::new(QWEN35B, 448, 2, &prefill_rows(70, 300), 61);
    let expected = case.expected();
    let mut first = None;
    for rows in [16, 8, 32, 4] {
        let kernel = prefill_kernel(&device, &cpu_statics(QWEN35B).with_param("ROWS", rows));
        let mut bound = Bound::new(&device, &case);
        let gated = run_prefill(&kernel, &mut bound, &case);
        check(&format!("Cpu prefill ROWS {rows}"), &case, &gated, &bound, &expected);
        let bits = gated.read_to_host().unwrap();
        assert!(first.get_or_insert_with(|| bits.clone()) == &bits, "ROWS {rows} changes the result bits");
    }
}

/// The CPU prefill's shared key blocks give the bits each row's own walk
/// gives: rows of two sequences (runs sharing their keys' whole blocks)
/// against the same rows with a WorkList bitmap that reads every key, whose
/// rows share none and each walk their keys alone.
#[test]
fn cpu_prefill_shared_blocks_match_each_row_alone() {
    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cpu) else { return };
    let rows = 70;
    let case = Case::new(QWEN35B, 448, 2, &prefill_rows(rows, 300), 67);
    let kernel = prefill_kernel(&device, &cpu_statics(QWEN35B));
    let mut shared = Bound::new(&device, &case);
    let mut alone = Bound::new(&device, &case);
    // Sixteen words a row: 512 one-key blocks, past every row's keys.
    let every = vec![u32::MAX; rows * 16].iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
    alone.selection = Tensor::from_host(&alone.charges, Element::u32(), &[rows as u64, 16], &every).unwrap();
    let shared = run_prefill(&kernel, &mut shared, &case).read_to_host().unwrap();
    let alone = run_prefill(&kernel, &mut alone, &case).read_to_host().unwrap();
    assert!(shared == alone, "shared key blocks change the result bits");
}

/// This process's CPU seconds (user and system, every thread): the work a
/// call does, which a shared host's other load does not stretch as it
/// stretches the call's wall time.
#[cfg(unix)]
fn cpu_seconds() -> f64 {
    // `struct rusage`: user and system `timeval`s, then fourteen longs.
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    let mut usage = [0i64; 18];
    // SAFETY: RUSAGE_SELF (0) into a buffer of the struct's 144 bytes.
    assert_eq!(unsafe { getrusage(0, &mut usage) }, 0);
    let seconds = |at: usize| usage[at] as f64 + (usage[at + 1] & 0xffff_ffff) as f64 * 1e-6;
    seconds(0) + seconds(2)
}

/// CPU prefill attention at a long prompt's last 512-row chunk (after 24,576
/// and 39,424 history rows: a 25k and a 40k prompt), Qwen3-8B's geometry, at
/// each declared ROWS: the median wall and CPU seconds of five calls after
/// one warm call, per call and layer, and a hash of the result.
#[test]
#[cfg(unix)]
#[ignore = "timing at shape; run alone on a quiet host"]
fn cpu_prefill_timing_at_shape() {
    let device = seismic::Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
    for history in [24_576, 39_424] {
        let case = Case::new(QWEN3_8B, history as usize + 512, 1, &speculative_rows(512, history), 53);
        for rows in [16, 8, 32, 4] {
            let kernel = prefill_kernel(&device, &cpu_statics(QWEN3_8B).with_param("ROWS", rows));
            let mut bound = Bound::new(&device, &case);
            let bits = run_prefill(&kernel, &mut bound, &case).read_to_host().unwrap();
            let hash = bits.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3));
            let (mut wall, mut cpu): (Vec<f64>, Vec<f64>) = (0..5)
                .map(|_| {
                    let (started, used) = (std::time::Instant::now(), cpu_seconds());
                    run_prefill(&kernel, &mut bound, &case).read_to_host().unwrap();
                    (started.elapsed().as_secs_f64(), cpu_seconds() - used)
                })
                .unzip();
            wall.sort_by(f64::total_cmp);
            cpu.sort_by(f64::total_cmp);
            eprintln!(
                "cpu prefill: 512 rows after {history} history rows, ROWS {rows}: wall {:.1} ms, cpu {:.2} s, result hash {hash:016x}",
                1e3 * wall[2],
                cpu[2]
            );
        }
    }
}

/// CUDA `attention_rel_bias_prefill_tc128` (`attention_rel_bias#3`) isolated
/// timing benchmark at real Inkling 2 Mini `code:4k` chunked prefill shapes:
/// `M=2048, past=0` and `M=2048, past=2048`, `KV=8, G=3 (H_q=24), W=128,
/// DR=16, RE=1024, U=128, SK=M`, real causal masks, real strides, real softmax,
/// for both `ACC_F16=0` and `ACC_F16=1`.
#[test]
#[ignore = "CUDA timing at Inkling 2 Mini prefill shape; run on quiet GPU"]
fn attention_rel_bias_prefill_tc128_bench() {
    use magnitude_kernels::attention_rel_bias;
    use seismic::measure::{Pending, Work};

    let device = seismic::Devices::discover(&[])
        .unwrap()
        .open_backend(BackendName::Cuda)
        .unwrap();
    let charges = seismic::Charges::tally(&device);
    let entry = attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
        A: Element::bf16(),
    });

    let kv = 8u64;
    let g = 3u64;
    let h = kv * g;
    let w = 128u64;
    let dr = 16u64;
    let re = 1024u64;
    let u = w;
    let m = 2048u64;
    let slab_rows = 256u64;
    let scale = 1.0f32 / (w as f32).sqrt();

    let fill_bf16 = |len: usize, seed: u32, amp: f32| -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            out.extend_from_slice(&bf16_bits(v).to_le_bytes());
        }
        out
    };
    let fill_f32 = |len: usize, seed: u32, amp: f32| -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let q_t = Tensor::from_host(&charges, Element::bf16(), &[m, h, w], &fill_bf16((m * h * w) as usize, 11, 0.7)).unwrap();
    let g_t = Tensor::from_host(&charges, Element::bf16(), &[m, h, u], &fill_bf16((m * h * u) as usize, 13, 1.0)).unwrap();
    let k_t = Tensor::from_host(&charges, Element::bf16(), &[m, kv, w], &fill_bf16((m * kv * w) as usize, 17, 0.7)).unwrap();
    let v_t = Tensor::from_host(&charges, Element::bf16(), &[m, kv, w], &fill_bf16((m * kv * w) as usize, 19, 0.7)).unwrap();
    let rb_t = Tensor::zeros(&charges, Element::f32(), &[m, h, 0]).unwrap();
    let rq_t = Tensor::from_host(&charges, Element::bf16(), &[m, h, dr], &fill_bf16((m * h * dr) as usize, 23, 0.5)).unwrap();
    let rp_t = Tensor::from_host(&charges, Element::bf16(), &[re, dr], &fill_bf16((re * dr) as usize, 29, 0.4)).unwrap();
    let sk_t = Tensor::from_host(&charges, Element::f32(), &[m, h], &fill_f32((m * h) as usize, 31, 0.5)).unwrap();

    for acc_f16 in [0u64, 1u64] {
        let spec = declared::declared_at(
            &device,
            &entry,
            &NativeSpecialization::new().with_param("ACC_F16", acc_f16),
        )
        .unwrap();
        let kernel = entry.prepare(&device, &spec).unwrap();
        let lp3 = &kernel.launch_programs()[3];
        eprintln!("attention_rel_bias#3 (ACC_F16={acc_f16}) launch_programs[3]: {lp3:?}");

        let mut chunk_us = [0.0f64; 2];
        for (ci, &past) in [0u64, 2048u64].iter().enumerate() {
            let t_cap = (past + m).next_multiple_of(slab_rows);
            let mut vis_bytes = Vec::with_capacity((m * 2 * 4) as usize);
            let mut fr_bytes = Vec::with_capacity((m * 2 * 4) as usize);
            let mut dst_bytes = Vec::with_capacity((m * 4) as usize);
            for r in 0..m as i32 {
                vis_bytes.extend_from_slice(&0i32.to_le_bytes());
                vis_bytes.extend_from_slice(&(past as i32).to_le_bytes());
                fr_bytes.extend_from_slice(&0i32.to_le_bytes());
                fr_bytes.extend_from_slice(&(r + 1).to_le_bytes());
                dst_bytes.extend_from_slice(&(past as i32 + r).to_le_bytes());
            }
            let vis_t = Tensor::from_host(&charges, Element::i32(), &[m, 1, 2], &vis_bytes).unwrap();
            let fr_t = Tensor::from_host(&charges, Element::i32(), &[m, 2], &fr_bytes).unwrap();
            let dst_t = Tensor::from_host(&charges, Element::i32(), &[m], &dst_bytes).unwrap();

            let hk_slabs = crate::common::slab_tensor(
                &device,
                slab_rows,
                t_cap,
                &[SlabRegion { element: Element::bf16(), row_shape: vec![kv, w] }],
            );
            let hv_slabs = crate::common::slab_tensor(
                &device,
                slab_rows,
                t_cap,
                &[SlabRegion { element: Element::bf16(), row_shape: vec![kv, w] }],
            );
            for s in 0..(t_cap / slab_rows) {
                hk_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
                hv_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
                if s * slab_rows < past {
                    let n = slab_rows.min(past - s * slab_rows);
                    let hk_data = fill_bf16((n * kv * w) as usize, 41 + s as u32, 0.7);
                    let hv_data = fill_bf16((n * kv * w) as usize, 71 + s as u32, 0.7);
                    hk_slabs.region_rows(0, s * slab_rows, n).unwrap().write_from_host(&hk_data).unwrap();
                    hv_slabs.region_rows(0, s * slab_rows, n).unwrap().write_from_host(&hv_data).unwrap();
                }
            }
            let mut hk_t = hk_slabs.logical_region(0).unwrap();
            let mut hv_t = hv_slabs.logical_region(0).unwrap();

            let point = kernel
                .point(
                    &charges,
                    vec![attention_rel_bias::Args {
                        query: &q_t,
                        gate: &g_t,
                        key: &k_t,
                        value: &v_t,
                        rel_bias: &rb_t,
                        rel_query: &rq_t,
                        rel_proj: &rp_t,
                        sinks: &sk_t,
                        visible: &vis_t,
                        fresh: &fr_t,
                        destinations: &dst_t,
                        history_key: &mut hk_t,
                        history_value: &mut hv_t,
                        scale,
                        gate_function: 0,
                        slab_rows: slab_rows as u32,
                    }],
                )
                .unwrap();

            const CALLS: usize = 20;
            point.submit(5).unwrap().wait().unwrap();
            let mut samples = (0..7)
                .map(|_| point.submit(CALLS).unwrap().seconds().unwrap() * 1e6 / (CALLS as f64))
                .collect::<Vec<_>>();
            samples.sort_by(f64::total_cmp);
            chunk_us[ci] = samples[3];
            eprintln!(
                "ACC_F16={acc_f16} M={m} past={past} (KV={kv}, G={g}, W={w}, DR={dr}, RE={re}): median={:.1} us (min={:.1}, max={:.1})",
                samples[3], samples[0], samples[6]
            );
        }
        let sum_us = chunk_us[0] + chunk_us[1];
        eprintln!(
            "ACC_F16={acc_f16} 2-chunk sum={:.1} us, 24-layer (48 calls) projected={:.2} ms",
            sum_us,
            sum_us * 24.0 / 1000.0
        );
    }
}

/// Metal kernel discriminator for Inkling-2-Mini NVFP4 `code:64k` (`L = 64,931` = 15×4096 + 3491)
/// on `attention_rel_bias_prefill` (`KV=8, G=3 (H_q=24), W=128, DR=16, RE=1024, U=128, SK=M`).
/// Measures:
/// 1. Full-attention chunks at `M=4096` (`past=0, 2048, 32768, 49152`) and `M=3491` (`past=61440`).
/// 2. `DR=0, RE=0` ablation at `M=4096` (`past=0, 32768`) to isolate `QK+PV` vs `rel_bias`.
/// 3. SWA (`window=1024`) at `M=4096` (`past=1024`) with `DR=16, RE=1024` and `DR=0, RE=0`.
#[test]
#[ignore = "Metal timing at Inkling-2-Mini 64k prefill geometry; run on quiet Apple GPU"]
fn attention_rel_bias_prefill_inkling_64k_metal_discriminator() {
    use magnitude_kernels::attention_rel_bias;
    use seismic::measure::{Pending, Work};

    let device = seismic::Devices::discover(&[])
        .unwrap()
        .open_backend(BackendName::Metal)
        .unwrap();
    let charges = seismic::Charges::tally(&device);
    let entry = attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
        A: Element::bf16(),
    });
    let spec = declared::declared_at(&device, &entry, &NativeSpecialization::new()).unwrap();
    let kernel = entry.prepare(&device, &spec).unwrap();
    eprintln!(
        "attention_rel_bias#3 (Metal) launch_programs[3]: {:?}",
        &kernel.launch_programs()[3]
    );

    let kv = 8u64;
    let g = 3u64;
    let h = kv * g;
    let w = 128u64;
    let u = w;
    let slab_rows = 256u64;
    let scale = 1.0f32 / (w as f32).sqrt();

    let fill_bf16 = |len: usize, seed: u32, amp: f32| -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            out.extend_from_slice(&bf16_bits(v).to_le_bytes());
        }
        out
    };
    let fill_f32 = |len: usize, seed: u32, amp: f32| -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    // Allocate one reusable 64k+ history slab pool (max past=61440 + M=3491 = 64931).
    let max_cap = 65536u64;
    let hk_slabs = crate::common::slab_tensor(
        &device,
        slab_rows,
        max_cap,
        &[SlabRegion { element: Element::bf16(), row_shape: vec![kv, w] }],
    );
    let hv_slabs = crate::common::slab_tensor(
        &device,
        slab_rows,
        max_cap,
        &[SlabRegion { element: Element::bf16(), row_shape: vec![kv, w] }],
    );
    let slab_k_data = fill_bf16((slab_rows * kv * w) as usize, 41, 0.7);
    let slab_v_data = fill_bf16((slab_rows * kv * w) as usize, 71, 0.7);
    for s in 0..(max_cap / slab_rows) {
        hk_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        hv_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        hk_slabs.region_rows(0, s * slab_rows, slab_rows).unwrap().write_from_host(&slab_k_data).unwrap();
        hv_slabs.region_rows(0, s * slab_rows, slab_rows).unwrap().write_from_host(&slab_v_data).unwrap();
    }
    let mut hk_t = hk_slabs.logical_region(0).unwrap();
    let mut hv_t = hv_slabs.logical_region(0).unwrap();

    struct Case {
        label: &'static str,
        m: u64,
        past: u64,
        window: Option<u64>,
        dr: u64,
        re: u64,
        calls: usize,
    }
    let cases = [
        Case { label: "full_c0",       m: 4096, past: 0,     window: None,       dr: 16, re: 1024, calls: 6 },
        Case { label: "full_c0_no_rb", m: 4096, past: 0,     window: None,       dr: 0,  re: 0,    calls: 6 },
        Case { label: "full_c2048",    m: 4096, past: 2048,  window: None,       dr: 16, re: 1024, calls: 6 },
        Case { label: "full_c32768",   m: 4096, past: 32768, window: None,       dr: 16, re: 1024, calls: 3 },
        Case { label: "full_c32768_no_rb", m: 4096, past: 32768, window: None,   dr: 0,  re: 0,    calls: 3 },
        Case { label: "full_c49152",   m: 4096, past: 49152, window: None,       dr: 16, re: 1024, calls: 3 },
        Case { label: "full_c61440_tail", m: 3491, past: 61440, window: None,    dr: 16, re: 1024, calls: 3 },
        Case { label: "swa_c1024",     m: 4096, past: 1024,  window: Some(1024), dr: 16, re: 1024, calls: 6 },
        Case { label: "swa_c1024_no_rb", m: 4096, past: 1024, window: Some(1024), dr: 0, re: 0,    calls: 6 },
    ];

    let mut full_c0_ms = 0.0f64;
    let mut full_c32768_ms = 0.0f64;
    let mut full_c49152_ms = 0.0f64;
    let mut full_tail_ms = 0.0f64;
    let mut swa_ms = 0.0f64;

    for c in &cases {
        let m = c.m;
        let q_t = Tensor::from_host(&charges, Element::bf16(), &[m, h, w], &fill_bf16((m * h * w) as usize, 11, 0.7)).unwrap();
        let g_t = Tensor::from_host(&charges, Element::bf16(), &[m, h, u], &fill_bf16((m * h * u) as usize, 13, 1.0)).unwrap();
        let k_t = Tensor::from_host(&charges, Element::bf16(), &[m, kv, w], &fill_bf16((m * kv * w) as usize, 17, 0.7)).unwrap();
        let v_t = Tensor::from_host(&charges, Element::bf16(), &[m, kv, w], &fill_bf16((m * kv * w) as usize, 19, 0.7)).unwrap();
        let rb_t = Tensor::zeros(&charges, Element::f32(), &[m, h, 0]).unwrap();
        let rq_t = Tensor::from_host(&charges, Element::bf16(), &[m, h, c.dr], &fill_bf16((m * h * c.dr) as usize, 23, 0.5)).unwrap();
        let rp_t = Tensor::from_host(&charges, Element::bf16(), &[c.re, c.dr], &fill_bf16((c.re * c.dr) as usize, 29, 0.4)).unwrap();
        let sk_t = Tensor::from_host(&charges, Element::f32(), &[m, h], &fill_f32((m * h) as usize, 31, 0.5)).unwrap();

        let mut vis_bytes = Vec::with_capacity((m * 2 * 4) as usize);
        let mut fr_bytes = Vec::with_capacity((m * 2 * 4) as usize);
        let mut dst_bytes = Vec::with_capacity((m * 4) as usize);
        for r in 0..m as i32 {
            let abs_pos = c.past as i32 + r;
            let win_lo = match c.window {
                Some(win) => (abs_pos - win as i32 + 1).max(0),
                None => 0,
            };
            let hist_lo = win_lo.min(c.past as i32);
            let hist_hi = c.past as i32;
            let fr_lo = (win_lo - c.past as i32).max(0);
            let fr_hi = r + 1;
            vis_bytes.extend_from_slice(&hist_lo.to_le_bytes());
            vis_bytes.extend_from_slice(&hist_hi.to_le_bytes());
            fr_bytes.extend_from_slice(&fr_lo.to_le_bytes());
            fr_bytes.extend_from_slice(&fr_hi.to_le_bytes());
            // Use -1 so repeated timing calls do not mutate history slabs.
            dst_bytes.extend_from_slice(&(-1i32).to_le_bytes());
        }
        let vis_t = Tensor::from_host(&charges, Element::i32(), &[m, 1, 2], &vis_bytes).unwrap();
        let fr_t = Tensor::from_host(&charges, Element::i32(), &[m, 2], &fr_bytes).unwrap();
        let dst_t = Tensor::from_host(&charges, Element::i32(), &[m], &dst_bytes).unwrap();

        let point = kernel
            .point(
                &charges,
                vec![attention_rel_bias::Args {
                    query: &q_t,
                    gate: &g_t,
                    key: &k_t,
                    value: &v_t,
                    rel_bias: &rb_t,
                    rel_query: &rq_t,
                    rel_proj: &rp_t,
                    sinks: &sk_t,
                    visible: &vis_t,
                    fresh: &fr_t,
                    destinations: &dst_t,
                    history_key: &mut hk_t,
                    history_value: &mut hv_t,
                    scale,
                    gate_function: 0,
                    slab_rows: slab_rows as u32,
                }],
            )
            .unwrap();

        point.submit(2).unwrap().wait().unwrap();
        let mut samples = (0..5)
            .map(|_| point.submit(c.calls).unwrap().seconds().unwrap() * 1e3 / (c.calls as f64))
            .collect::<Vec<_>>();
        samples.sort_by(f64::total_cmp);
        let med = samples[2];
        eprintln!(
            "DISC {:<18} M={:<4} past={:<5} DR={:<2} RE={:<4}: median={:.3} ms (min={:.3}, max={:.3})",
            c.label, c.m, c.past, c.dr, c.re, med, samples[0], samples[4]
        );
        match c.label {
            "full_c0" => full_c0_ms = med,
            "full_c32768" => full_c32768_ms = med,
            "full_c49152" => full_c49152_ms = med,
            "full_c61440_tail" => full_tail_ms = med,
            "swa_c1024" => swa_ms = med,
            _ => {}
        }
    }

    // Linear fit for full-attention M=4096 chunks k=0..15 (past = 4096*k) using c=0 and c=49152 (k=12),
    // plus measured tail chunk k=15 (M=3491, past=61440).
    let slope_per_4096 = (full_c49152_ms - full_c0_ms) / 12.0;
    let pred_c32768 = full_c0_ms + 8.0 * slope_per_4096;
    let sum_15_full_ms: f64 = (0..15).map(|k| full_c0_ms + (k as f64) * slope_per_4096).sum();
    let per_full_layer_s = (sum_15_full_ms + full_tail_ms) / 1000.0;
    let all_8_full_s = per_full_layer_s * 8.0;
    // 40 SWA layers x 16 chunks (15 full + 1 tail ~ 3491/4096)
    let all_40_swa_s = (swa_ms * (15.0 + 3491.0 / 4096.0) * 40.0) / 1000.0;
    eprintln!(
        "RECON full_c32768 measured={:.3} ms vs linear_pred={:.3} ms | 1_full_layer={:.3} s | 8_full_layers={:.3} s | 40_swa_layers={:.3} s | total_48_layers={:.3} s",
        full_c32768_ms, pred_c32768, per_full_layer_s, all_8_full_s, all_40_swa_s, all_8_full_s + all_40_swa_s
    );
}

/// Adversarial CUDA parity test for tiled Tensor-Core relative-position bias in
/// `attention_rel_bias_prefill_tc128`: covers contiguous causal (`past=0`),
/// history + fresh (`past > 0` across slab boundaries), out-of-range `d >= RE`
/// and `d < 0`, ragged `M` (partial last warp), SWA windowing, non-contiguous
/// varying per-row spans (scalar fallback), and both `ACC_F16=0` & `ACC_F16=1`.
#[test]
fn attention_rel_bias_prefill_tc128_adversarial_parity() {
    use magnitude_kernels::attention_rel_bias;

    let Some(device) = seismic_native_tests::fresh_device(BackendName::Cuda) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let entry = attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
        A: Element::bf16(),
    });

    let kv = 2usize;
    let g = 3usize;
    let h = kv * g;
    let w = 128usize;
    let dr = 16usize;
    let slab_rows = 32u64;
    let scale = 1.0f32 / (w as f32).sqrt();

    let gen_bf16 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            let bits = bf16_bits(v);
            vals.push(f32::from_bits(u32::from(bits) << 16));
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        (vals, bytes)
    };
    let gen_f32 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            vals.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        (vals, bytes)
    };

    // (label, m, past, re, swa_win, non_contig_vis)
    let cases: &[(&str, usize, usize, usize, usize, bool)] = &[
        ("causal_past0_ragged", 131, 0, 64, 0, false),
        ("causal_past73_ragged", 131, 73, 64, 0, false),
        ("swa48_past64_ragged", 129, 64, 48, 48, false),
        ("non_contig_fallback", 70, 96, 64, 0, true),
    ];

    for acc_f16 in [0u64, 1u64] {
        let spec = declared::declared_at(
            &device,
            &entry,
            &NativeSpecialization::new().with_param("ACC_F16", acc_f16),
        )
        .unwrap();
        let kernel = entry.prepare(&device, &spec).unwrap();
        let lps = kernel.launch_programs();
        let lp3 = lps[3].as_ref().expect("tc128 launch formed");
        let local_bytes = lp3
            .statistics
            .iter()
            .find(|s| s.name == "local bytes")
            .and_then(|s| match s.value {
                seismic::StatisticValue::Uint(v) => Some(v),
                _ => None,
            })
            .unwrap();
        assert_eq!(local_bytes, 0, "ACC_F16={acc_f16} spilled {local_bytes} B to local memory");

        for &(label, m, past, re, swa_win, non_contig) in cases {
            let t_cap = (past + m).next_multiple_of(slab_rows as usize);
            let (q_v, q_b) = gen_bf16(m * h * w, 101, 0.7);
            let (g_v, g_b) = gen_bf16(m * h * w, 103, 1.0);
            let (k_v, k_b) = gen_bf16(m * kv * w, 107, 0.7);
            let (v_v, v_b) = gen_bf16(m * kv * w, 109, 0.7);
            let (rq_v, rq_b) = gen_bf16(m * h * dr, 113, 0.6);
            let (rp_v, rp_b) = gen_bf16(re * dr, 127, 0.5);
            let (sk_v, sk_b) = gen_f32(m * h, 131, 0.5);
            let (hk_v, hk_b) = gen_bf16(past * kv * w, 137, 0.7);
            let (hv_v, hv_b) = gen_bf16(past * kv * w, 139, 0.7);

            let mut vis = vec![0i32; m * 2];
            let mut fr = vec![0i32; m * 2];
            let mut dst = vec![0i32; m];
            for r in 0..m {
                if non_contig {
                    // Vary per-row visible start/end so warp_contig_d is false.
                    let v_lo = (r * 7) % (past / 2 + 1);
                    let v_hi = past - ((r * 3) % (past / 4 + 1));
                    vis[r * 2] = v_lo as i32;
                    vis[r * 2 + 1] = v_hi.max(v_lo) as i32;
                    fr[r * 2] = 0;
                    fr[r * 2 + 1] = (r + 1) as i32;
                } else {
                    let abs_pos = past + r;
                    let win_start = if swa_win > 0 {
                        abs_pos.saturating_sub(swa_win - 1)
                    } else {
                        0
                    };
                    if win_start < past {
                        vis[r * 2] = win_start as i32;
                        vis[r * 2 + 1] = past as i32;
                    }
                    fr[r * 2] = win_start.saturating_sub(past) as i32;
                    fr[r * 2 + 1] = (r + 1) as i32;
                }
                dst[r] = (past + r) as i32;
            }

            // Exact F64 reference.
            let mut expected = vec![0.0f32; m * h * w];
            for row in 0..m {
                let v_lo = vis[row * 2] as usize;
                let v_hi = vis[row * 2 + 1] as usize;
                let f_lo = fr[row * 2] as usize;
                let f_hi = fr[row * 2 + 1] as usize;
                let h_cnt = v_hi.saturating_sub(v_lo);
                let f_cnt = f_hi.saturating_sub(f_lo);
                let total_keys = h_cnt + f_cnt;
                for kvh in 0..kv {
                    for head in 0..g {
                        let qh = kvh * g + head;
                        let q_s = &q_v[(row * h + qh) * w..(row * h + qh + 1) * w];
                        let rq_s = &rq_v[(row * h + qh) * dr..(row * h + qh + 1) * dr];
                        let mut scores = Vec::with_capacity(total_keys);
                        let mut max_s = f64::NEG_INFINITY;
                        for o in 0..total_keys {
                            let ks = if o < h_cnt {
                                let tok = v_lo + o;
                                &hk_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                            } else {
                                let tok = f_lo + (o - h_cnt);
                                &k_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                            };
                            let dot: f64 = q_s.iter().zip(ks).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                            let mut s = dot * f64::from(scale);
                            let d = (total_keys - 1) - o;
                            if d < re {
                                let rb: f64 = rq_s
                                    .iter()
                                    .zip(&rp_v[d * dr..(d + 1) * dr])
                                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                    .sum();
                                s += rb;
                            }
                            max_s = max_s.max(s);
                            scores.push(s);
                        }
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                        let sink = f64::from(sk_v[row * h + qh]);
                        let denom = exps.iter().sum::<f64>() + (sink - max_s).exp();
                        let inv = 1.0 / denom.max(1e-30);
                        for c in 0..w {
                            let mut acc = 0.0f64;
                            for o in 0..total_keys {
                                let vv = if o < h_cnt {
                                    let tok = v_lo + o;
                                    hv_v[(tok * kv + kvh) * w + c]
                                } else {
                                    let tok = f_lo + (o - h_cnt);
                                    v_v[(tok * kv + kvh) * w + c]
                                };
                                acc += exps[o] * f64::from(vv);
                            }
                            let gv = f64::from(g_v[(row * h + qh) * w + c]);
                            let out_v = (acc * inv) / (1.0 + (-gv).exp());
                            expected[(row * h + qh) * w + c] = out_v as f32;
                        }
                    }
                }
            }

            let q_t = Tensor::from_host(&charges, Element::bf16(), &[m as u64, h as u64, w as u64], &q_b).unwrap();
            let g_t = Tensor::from_host(&charges, Element::bf16(), &[m as u64, h as u64, w as u64], &g_b).unwrap();
            let k_t = Tensor::from_host(&charges, Element::bf16(), &[m as u64, kv as u64, w as u64], &k_b).unwrap();
            let v_t = Tensor::from_host(&charges, Element::bf16(), &[m as u64, kv as u64, w as u64], &v_b).unwrap();
            let rb_t = Tensor::zeros(&charges, Element::f32(), &[m as u64, h as u64, 0]).unwrap();
            let rq_t = Tensor::from_host(&charges, Element::bf16(), &[m as u64, h as u64, dr as u64], &rq_b).unwrap();
            let rp_t = Tensor::from_host(&charges, Element::bf16(), &[re as u64, dr as u64], &rp_b).unwrap();
            let sk_t = Tensor::from_host(&charges, Element::f32(), &[m as u64, h as u64], &sk_b).unwrap();
            let vis_b: Vec<u8> = vis.iter().flat_map(|v| v.to_le_bytes()).collect();
            let fr_b: Vec<u8> = fr.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dst_b: Vec<u8> = dst.iter().flat_map(|v| v.to_le_bytes()).collect();
            let vis_t = Tensor::from_host(&charges, Element::i32(), &[m as u64, 1, 2], &vis_b).unwrap();
            let fr_t = Tensor::from_host(&charges, Element::i32(), &[m as u64, 2], &fr_b).unwrap();
            let dst_t = Tensor::from_host(&charges, Element::i32(), &[m as u64], &dst_b).unwrap();

            let hk_slabs = crate::common::slab_tensor(
                &device,
                slab_rows,
                t_cap as u64,
                &[SlabRegion { element: Element::bf16(), row_shape: vec![kv as u64, w as u64] }],
            );
            let hv_slabs = crate::common::slab_tensor(
                &device,
                slab_rows,
                t_cap as u64,
                &[SlabRegion { element: Element::bf16(), row_shape: vec![kv as u64, w as u64] }],
            );
            let row_bytes = kv * w * 2;
            for s in 0..(t_cap as u64 / slab_rows) {
                hk_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
                hv_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
                let start = (s * slab_rows) as usize;
                if start < past {
                    let count = (slab_rows as usize).min(past - start);
                    hk_slabs
                        .region_rows(0, start as u64, count as u64)
                        .unwrap()
                        .write_from_host(&hk_b[start * row_bytes..(start + count) * row_bytes])
                        .unwrap();
                    hv_slabs
                        .region_rows(0, start as u64, count as u64)
                        .unwrap()
                        .write_from_host(&hv_b[start * row_bytes..(start + count) * row_bytes])
                        .unwrap();
                }
            }
            let mut hk_t = hk_slabs.logical_region(0).unwrap();
            let mut hv_t = hv_slabs.logical_region(0).unwrap();

            let out = kernel
                .call(
                    &charges,
                    attention_rel_bias::Args {
                        query: &q_t,
                        gate: &g_t,
                        key: &k_t,
                        value: &v_t,
                        rel_bias: &rb_t,
                        rel_query: &rq_t,
                        rel_proj: &rp_t,
                        sinks: &sk_t,
                        visible: &vis_t,
                        fresh: &fr_t,
                        destinations: &dst_t,
                        history_key: &mut hk_t,
                        history_value: &mut hv_t,
                        scale,
                        gate_function: 0,
                        slab_rows: slab_rows as u32,
                    },
                )
                .unwrap()
                .value;

            let raw = out.read_to_host().unwrap();
            let got: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                .collect();
            assert_eq!(got.len(), expected.len());
            let mut non_finite = 0usize;
            let mut max_abs = 0.0f64;
            let mut err_pow = 0.0f64;
            let mut step_pow = 0.0f64;
            for (&g_val, &e_val) in got.iter().zip(&expected) {
                if !g_val.is_finite() {
                    non_finite += 1;
                }
                let diff = (f64::from(g_val) - f64::from(e_val)).abs();
                max_abs = max_abs.max(diff);
                err_pow += diff * diff;
                let ulp = f64::from(e_val.abs()).max(1e-6) * (1.0 / 128.0);
                step_pow += ulp * ulp;
            }
            let rms_ratio = (err_pow / step_pow.max(1e-30)).sqrt();
            eprintln!(
                "parity ACC_F16={acc_f16} {label}: non_finite={non_finite}, max_abs={max_abs:.6}, rms_over_bf16_step={rms_ratio:.3}"
            );
            assert_eq!(non_finite, 0, "ACC_F16={acc_f16} {label} produced non-finite output");
            assert!(
                max_abs < 0.015,
                "ACC_F16={acc_f16} {label} max_abs={max_abs:.6} exceeds 0.015"
            );
            assert!(
                rms_ratio < 2.5,
                "ACC_F16={acc_f16} {label} rms_over_bf16_step={rms_ratio:.3} exceeds 2.5"
            );
        }
    }
}

/// Adversarial Metal 4 parity test for `attention_rel_bias_prefill_m4`:
/// covers straddling tiles (`d < RE`, `d == RE - 1`, `d == RE`, `d > RE` inside
/// the same 32-key tile) with ragged multi-span history + fresh, odd `G = 3`
/// distinct query-head outputs, partial tail `M % 32 != 0`, SWA, `DR = 0`,
/// precomputed `EXT > 0`, `G = 5` (multi-group single-tile), and `G = 1`.
#[test]
fn attention_rel_bias_prefill_m4_adversarial_parity() {
    use magnitude_kernels::attention_rel_bias;

    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let entry = attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
        A: Element::bf16(),
    });
    let spec = declared::declared_at(&device, &entry, &NativeSpecialization::new()).unwrap();
    let kernel = entry.prepare(&device, &spec).unwrap();
    eprintln!(
        "attention_rel_bias Metal launch_programs[3..5]: {:?}",
        &kernel.launch_programs()[3..]
    );

    let w = 128usize;
    let scale = 1.0f32 / (w as f32).sqrt();

    let gen_bf16 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            let bits = bf16_bits(v);
            vals.push(f32::from_bits(u32::from(bits) << 16));
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        (vals, bytes)
    };
    let gen_f32 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            vals.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        (vals, bytes)
    };

    struct ParityCase {
        label: &'static str,
        kv: usize,
        g: usize,
        m: usize,
        past: usize,
        r_spans: usize,
        dr: usize,
        re: usize,
        ext: usize,
        swa_win: usize,
        ragged: bool,
        slab_rows: u64,
        rb_half_overflow: bool,
    }
    let cases = [
        ParityCase { label: "straddling_ragged_g3", kv: 2, g: 3, m: 64, past: 80, r_spans: 2, dr: 16, re: 48, ext: 0, swa_win: 0, ragged: true, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "nonbias_to_bias_tail_g3", kv: 2, g: 3, m: 71, past: 160, r_spans: 1, dr: 16, re: 64, ext: 0, swa_win: 0, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "swa_g3", kv: 2, g: 3, m: 64, past: 64, r_spans: 1, dr: 16, re: 64, ext: 0, swa_win: 64, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "swa_rb_op_clamped_re128", kv: 2, g: 3, m: 96, past: 128, r_spans: 1, dr: 16, re: 128, ext: 0, swa_win: 128, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "rb_op_re32_boundary", kv: 2, g: 3, m: 64, past: 96, r_spans: 1, dr: 16, re: 32, ext: 0, swa_win: 64, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "rb_op_f32_overflow65536", kv: 2, g: 3, m: 32, past: 32, r_spans: 1, dr: 16, re: 64, ext: 0, swa_win: 0, ragged: false, slab_rows: 32, rb_half_overflow: true },
        ParityCase { label: "no_rb_g3", kv: 2, g: 3, m: 64, past: 96, r_spans: 1, dr: 0, re: 0, ext: 0, swa_win: 0, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "no_rb_second_tile_g1", kv: 2, g: 1, m: 64, past: 128, r_spans: 1, dr: 0, re: 0, ext: 0, swa_win: 0, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "precomputed_ext_g3", kv: 2, g: 3, m: 64, past: 80, r_spans: 1, dr: 0, re: 0, ext: 48, swa_win: 0, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "large_g5_single_tile", kv: 1, g: 5, m: 64, past: 96, r_spans: 1, dr: 16, re: 48, ext: 0, swa_win: 0, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "g1_dual_tile", kv: 2, g: 1, m: 64, past: 96, r_spans: 1, dr: 16, re: 48, ext: 0, swa_win: 0, ragged: false, slab_rows: 32, rb_half_overflow: false },
        ParityCase { label: "slab16_boundary_g3", kv: 2, g: 3, m: 64, past: 80, r_spans: 2, dr: 16, re: 128, ext: 0, swa_win: 0, ragged: true, slab_rows: 16, rb_half_overflow: false },
        ParityCase { label: "fallback_slab8_g3", kv: 2, g: 3, m: 64, past: 80, r_spans: 2, dr: 16, re: 128, ext: 0, swa_win: 0, ragged: true, slab_rows: 8, rb_half_overflow: false },
    ];

    for c in &cases {
        let h = c.kv * c.g;
        let slab_rows = c.slab_rows;
        let t_cap = (c.past + c.m).next_multiple_of(slab_rows as usize);
        let fill_bf16 = |len: usize, val: f32| -> (Vec<f32>, Vec<u8>) {
            let bits = bf16_bits(val);
            let fval = f32::from_bits(u32::from(bits) << 16);
            (vec![fval; len], bits.to_le_bytes().repeat(len))
        };
        let (q_v, q_b) = if c.rb_half_overflow { fill_bf16(c.m * h * w, 0.0) } else { gen_bf16(c.m * h * w, 201, 0.7) };
        let (g_v, g_b) = gen_bf16(c.m * h * w, 203, 1.0);
        let (k_v, k_b) = if c.rb_half_overflow { fill_bf16(c.m * c.kv * w, 0.0) } else { gen_bf16(c.m * c.kv * w, 207, 0.7) };
        let (v_v, v_b) = gen_bf16(c.m * c.kv * w, 209, 0.7);
        let (rb_v, rb_b) = gen_f32(c.m * h * c.ext, 211, 0.4);
        let (rq_v, rq_b) = if c.rb_half_overflow { fill_bf16(c.m * h * c.dr, 64.0) } else { gen_bf16(c.m * h * c.dr, 213, 0.6) };
        let (rp_v, rp_b) = if c.rb_half_overflow { fill_bf16(c.re * c.dr, 64.0) } else { gen_bf16(c.re * c.dr, 227, 0.5) };
        let (sk_v, sk_b) = gen_f32(c.m * h, 231, 0.5);
        let (hk_v, hk_b) = if c.rb_half_overflow { fill_bf16(c.past * c.kv * w, 0.0) } else { gen_bf16(c.past * c.kv * w, 237, 0.7) };
        let (hv_v, hv_b) = gen_bf16(c.past * c.kv * w, 239, 0.7);

        let mut vis = vec![0i32; c.m * c.r_spans * 2];
        let mut fr = vec![0i32; c.m * 2];
        let mut dst = vec![0i32; c.m];
        for r in 0..c.m {
            if c.ragged {
                // Two disjoint ragged history spans so the same 32-key tile straddles RE=48.
                let s0_lo = (r * 3) % 13;
                let s0_hi = 28 + (r % 9);
                let s1_lo = 42 + (r % 7);
                let s1_hi = c.past - (r % 11);
                vis[(r * c.r_spans + 0) * 2] = s0_lo as i32;
                vis[(r * c.r_spans + 0) * 2 + 1] = s0_hi as i32;
                vis[(r * c.r_spans + 1) * 2] = s1_lo as i32;
                vis[(r * c.r_spans + 1) * 2 + 1] = s1_hi as i32;
                fr[r * 2] = 0;
                fr[r * 2 + 1] = (r + 1) as i32;
            } else {
                let abs_pos = c.past + r;
                let win_lo = if c.swa_win > 0 {
                    abs_pos.saturating_sub(c.swa_win - 1)
                } else {
                    0
                };
                vis[r * 2] = win_lo.min(c.past) as i32;
                vis[r * 2 + 1] = c.past as i32;
                fr[r * 2] = win_lo.saturating_sub(c.past) as i32;
                fr[r * 2 + 1] = (r + 1) as i32;
            }
            dst[r] = (c.past + r) as i32;
        }

        // Exact F32 host reference matching attention.seismic contract.
        let mut expected = vec![0.0f32; c.m * h * w];
        for r in 0..c.m {
            let mut keys_list: Vec<(bool, usize)> = Vec::new();
            for sp in 0..c.r_spans {
                let lo = vis[(r * c.r_spans + sp) * 2];
                let hi = vis[(r * c.r_spans + sp) * 2 + 1];
                if hi > lo && lo >= 0 {
                    for tok in lo..hi {
                        keys_list.push((false, tok as usize));
                    }
                }
            }
            let flo = fr[r * 2];
            let fhi = fr[r * 2 + 1].min(c.m as i32);
            if fhi > flo && flo >= 0 {
                for tok in flo..fhi {
                    keys_list.push((true, tok as usize));
                }
            }
            let total_keys = keys_list.len();
            for qh in 0..h {
                let kvh = qh / c.g;
                let q_off = (r * h + qh) * w;
                let mut scores = Vec::with_capacity(total_keys);
                let mut max_s = f32::NEG_INFINITY;
                for (ord, &(is_fresh, tok)) in keys_list.iter().enumerate() {
                    let k_slice = if is_fresh {
                        &k_v[(tok * c.kv + kvh) * w..(tok * c.kv + kvh + 1) * w]
                    } else {
                        &hk_v[(tok * c.kv + kvh) * w..(tok * c.kv + kvh + 1) * w]
                    };
                    let mut dot = 0.0f32;
                    for d_i in 0..w {
                        dot += q_v[q_off + d_i] * k_slice[d_i];
                    }
                    let mut s = dot * scale;
                    let dist = total_keys - 1 - ord;
                    if c.dr > 0 && dist < c.re {
                        let rq_off = (r * h + qh) * c.dr;
                        let rp_off = dist * c.dr;
                        let mut rb = 0.0f32;
                        for k_i in 0..c.dr {
                            rb = rq_v[rq_off + k_i].mul_add(rp_v[rp_off + k_i], rb);
                        }
                        s += rb;
                    } else if c.ext > 0 && dist < c.ext {
                        s += rb_v[(r * h + qh) * c.ext + dist];
                    }
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                let mut acc = vec![0.0f32; w];
                for (ord, &(is_fresh, tok)) in keys_list.iter().enumerate() {
                    let p = (scores[ord] - max_s).exp();
                    denom += p;
                    let v_slice = if is_fresh {
                        &v_v[(tok * c.kv + kvh) * w..(tok * c.kv + kvh + 1) * w]
                    } else {
                        &hv_v[(tok * c.kv + kvh) * w..(tok * c.kv + kvh + 1) * w]
                    };
                    for d_i in 0..w {
                        acc[d_i] += p * v_slice[d_i];
                    }
                }
                let sink = sk_v[r * h + qh];
                let total = denom + (sink - max_s).exp();
                let inv = 1.0 / total.max(1e-30);
                for d_i in 0..w {
                    let gv = g_v[q_off + d_i];
                    let sig = 1.0 / (1.0 + (-gv).exp());
                    expected[q_off + d_i] = acc[d_i] * inv * sig;
                }
            }
        }

        let q_t = Tensor::from_host(&charges, Element::bf16(), &[c.m as u64, h as u64, w as u64], &q_b).unwrap();
        let g_t = Tensor::from_host(&charges, Element::bf16(), &[c.m as u64, h as u64, w as u64], &g_b).unwrap();
        let k_t = Tensor::from_host(&charges, Element::bf16(), &[c.m as u64, c.kv as u64, w as u64], &k_b).unwrap();
        let v_t = Tensor::from_host(&charges, Element::bf16(), &[c.m as u64, c.kv as u64, w as u64], &v_b).unwrap();
        let rb_t = Tensor::from_host(&charges, Element::f32(), &[c.m as u64, h as u64, c.ext as u64], &rb_b).unwrap();
        let rq_t = Tensor::from_host(&charges, Element::bf16(), &[c.m as u64, h as u64, c.dr as u64], &rq_b).unwrap();
        let rp_t = Tensor::from_host(&charges, Element::bf16(), &[c.re as u64, c.dr as u64], &rp_b).unwrap();
        let sk_t = Tensor::from_host(&charges, Element::f32(), &[c.m as u64, h as u64], &sk_b).unwrap();
        let vis_bytes: Vec<u8> = vis.iter().flat_map(|x| x.to_le_bytes()).collect();
        let fr_bytes: Vec<u8> = fr.iter().flat_map(|x| x.to_le_bytes()).collect();
        let dst_bytes: Vec<u8> = dst.iter().flat_map(|x| x.to_le_bytes()).collect();
        let vis_t = Tensor::from_host(&charges, Element::i32(), &[c.m as u64, c.r_spans as u64, 2], &vis_bytes).unwrap();
        let fr_t = Tensor::from_host(&charges, Element::i32(), &[c.m as u64, 2], &fr_bytes).unwrap();
        let dst_t = Tensor::from_host(&charges, Element::i32(), &[c.m as u64], &dst_bytes).unwrap();

        let hk_slabs = crate::common::slab_tensor(
            &device,
            slab_rows,
            t_cap as u64,
            &[SlabRegion { element: Element::bf16(), row_shape: vec![c.kv as u64, w as u64] }],
        );
        let hv_slabs = crate::common::slab_tensor(
            &device,
            slab_rows,
            t_cap as u64,
            &[SlabRegion { element: Element::bf16(), row_shape: vec![c.kv as u64, w as u64] }],
        );
        let row_bytes = c.kv * w * 2;
        for s in 0..(t_cap as u64 / slab_rows) {
            hk_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
            hv_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
            let start = (s * slab_rows) as usize;
            if start < c.past {
                let count = (slab_rows as usize).min(c.past - start);
                hk_slabs.region_rows(0, s * slab_rows, count as u64).unwrap()
                    .write_from_host(&hk_b[start * row_bytes..(start + count) * row_bytes]).unwrap();
                hv_slabs.region_rows(0, s * slab_rows, count as u64).unwrap()
                    .write_from_host(&hv_b[start * row_bytes..(start + count) * row_bytes]).unwrap();
            }
        }
        let mut hk_t = hk_slabs.logical_region(0).unwrap();
        let mut hv_t = hv_slabs.logical_region(0).unwrap();

        let out = kernel
            .call(
                &charges,
                attention_rel_bias::Args {
                    query: &q_t,
                    gate: &g_t,
                    key: &k_t,
                    value: &v_t,
                    rel_bias: &rb_t,
                    rel_query: &rq_t,
                    rel_proj: &rp_t,
                    sinks: &sk_t,
                    visible: &vis_t,
                    fresh: &fr_t,
                    destinations: &dst_t,
                    history_key: &mut hk_t,
                    history_value: &mut hv_t,
                    scale,
                    gate_function: 0,
                    slab_rows: slab_rows as u32,
                },
            )
            .unwrap()
            .value;

        let raw = out.read_to_host().unwrap();
        let got: Vec<f32> = raw
            .chunks_exact(2)
            .map(|ch| f32::from_bits(u32::from(u16::from_le_bytes([ch[0], ch[1]])) << 16))
            .collect();
        assert_eq!(got.len(), expected.len());
        let mut non_finite = 0usize;
        let mut max_abs = 0.0f64;
        let mut err_pow = 0.0f64;
        let mut step_pow = 0.0f64;
        for (&g_val, &e_val) in got.iter().zip(&expected) {
            if !g_val.is_finite() {
                non_finite += 1;
            }
            let diff = (f64::from(g_val) - f64::from(e_val)).abs();
            max_abs = max_abs.max(diff);
            err_pow += diff * diff;
            let ulp = f64::from(e_val.abs()).max(1e-6) * (1.0 / 128.0);
            step_pow += ulp * ulp;
        }
        let rms_ratio = (err_pow / step_pow.max(1e-30)).sqrt();
        eprintln!(
            "M4 parity {:<24}: non_finite={non_finite}, max_abs={max_abs:.6}, rms_over_bf16_step={rms_ratio:.3}",
            c.label
        );
        assert_eq!(non_finite, 0, "{} produced non-finite output", c.label);
        assert!(max_abs < 0.015, "{} max_abs={max_abs:.6} exceeds 0.015", c.label);
        assert!(rms_ratio < 2.5, "{} rms_over_bf16_step={rms_ratio:.3} exceeds 2.5", c.label);

        // Verify GQA query heads within each KV group produce distinct outputs.
        if c.g >= 3 {
            let h0 = &got[0..w];
            let h1 = &got[w..2 * w];
            let h2 = &got[2 * w..3 * w];
            let d01: f32 = h0.iter().zip(h1).map(|(a, b)| (a - b).abs()).sum();
            let d12: f32 = h1.iter().zip(h2).map(|(a, b)| (a - b).abs()).sum();
            assert!(
                d01 > 0.05 && d12 > 0.05,
                "{} G=3 heads unexpectedly identical (d01={d01:.4}, d12={d12:.4})",
                c.label
            );
        }

        // Verify history append wrote fresh K/V into destinations.
        let last_row = c.past + c.m - 1;
        let last_slab = (last_row as u64) / slab_rows;
        let last_off = (last_row as u64) % slab_rows;
        let appended_k = hk_slabs.region_rows(0, last_slab * slab_rows + last_off, 1).unwrap().read_to_host().unwrap();
        let expected_k = &k_b[(c.m - 1) * row_bytes..c.m * row_bytes];
        assert_eq!(appended_k, expected_k, "{} history_key append mismatch", c.label);
    }
}

/// F16 straddling-tile + sliced-query parity witness for `attention_rel_bias_prefill_m4`
/// (since the Metal 4 launch admits both BF16 and F16 activations).
#[test]
fn attention_rel_bias_prefill_m4_f16_straddling_parity() {
    use magnitude_kernels::attention_rel_bias;

    let Some(device) = seismic_native_tests::fresh_device(BackendName::Metal) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let entry = attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
        A: Element::f16(),
    });
    let spec = declared::declared_at(&device, &entry, &NativeSpecialization::new()).unwrap();
    let kernel = entry.prepare(&device, &spec).unwrap();

    // IEEE-754 F32 <-> F16 (normal/zero values in [-2, 2]).
    let f32_to_f16 = |v: f32| -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127;
        let mant = bits & 0x7fffff;
        if exp < -14 {
            return sign;
        }
        let h_exp = ((exp + 15) as u16) << 10;
        let h_mant = ((mant + 0x1000) >> 13) as u16;
        sign | h_exp.wrapping_add(h_mant)
    };
    let f16_to_f32 = |h: u16| -> f32 {
        let sign = (u32::from(h & 0x8000)) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let f_exp = ((e + 127) as u32) << 23;
            return f32::from_bits(sign | f_exp | ((m & 0x03ff) << 13));
        }
        let f_exp = (u32::from(exp) + 112) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    };
    let gen_f16 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            let h = f32_to_f16(v);
            vals.push(f16_to_f32(h));
            bytes.extend_from_slice(&h.to_le_bytes());
        }
        (vals, bytes)
    };
    let gen_f32 = |len: usize, seed: u32, amp: f32| -> (Vec<f32>, Vec<u8>) {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut vals = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len * 4);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((s >> 16) as i16) as f32 / 32768.0) * amp;
            vals.push(v);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        (vals, bytes)
    };

    let (kv, g, w, m, past, r_spans, dr, re) = (2usize, 3usize, 128usize, 64usize, 80usize, 2usize, 16usize, 48usize);
    let h = kv * g;
    let slab_rows = 32u64;
    let scale = 1.0f32 / (w as f32).sqrt();
    let t_cap = (past + m).next_multiple_of(slab_rows as usize);

    // Allocate Q with 8 leading padding rows and slice_leading(8, 8 + m) to test non-zero byte offset.
    let pad_rows = 8usize;
    let (q_all_v, q_all_b) = gen_f16((pad_rows + m) * h * w, 301, 0.7);
    let q_v = &q_all_v[pad_rows * h * w..];
    let (g_v, g_b) = gen_f16(m * h * w, 303, 1.0);
    let (k_v, k_b) = gen_f16(m * kv * w, 307, 0.7);
    let (v_v, v_b) = gen_f16(m * kv * w, 309, 0.7);
    let (rq_v, rq_b) = gen_f16(m * h * dr, 313, 0.6);
    let (rp_v, rp_b) = gen_f16(re * dr, 327, 0.5);
    let (sk_v, sk_b) = gen_f32(m * h, 331, 0.5);
    let (hk_v, hk_b) = gen_f16(past * kv * w, 337, 0.7);
    let (hv_v, hv_b) = gen_f16(past * kv * w, 339, 0.7);

    let mut vis = vec![0i32; m * r_spans * 2];
    let mut fr = vec![0i32; m * 2];
    let mut dst = vec![0i32; m];
    for r in 0..m {
        vis[(r * r_spans + 0) * 2] = ((r * 3) % 13) as i32;
        vis[(r * r_spans + 0) * 2 + 1] = (28 + (r % 9)) as i32;
        vis[(r * r_spans + 1) * 2] = (42 + (r % 7)) as i32;
        vis[(r * r_spans + 1) * 2 + 1] = (past - (r % 11)) as i32;
        fr[r * 2] = 0;
        fr[r * 2 + 1] = (r + 1) as i32;
        dst[r] = (past + r) as i32;
    }

    let mut expected = vec![0.0f32; m * h * w];
    for r in 0..m {
        let mut keys_list: Vec<(bool, usize)> = Vec::new();
        for sp in 0..r_spans {
            let lo = vis[(r * r_spans + sp) * 2];
            let hi = vis[(r * r_spans + sp) * 2 + 1];
            for tok in lo..hi {
                keys_list.push((false, tok as usize));
            }
        }
        for tok in fr[r * 2]..fr[r * 2 + 1] {
            keys_list.push((true, tok as usize));
        }
        let total_keys = keys_list.len();
        for qh in 0..h {
            let kvh = qh / g;
            let q_off = (r * h + qh) * w;
            let mut scores = Vec::with_capacity(total_keys);
            let mut max_s = f32::NEG_INFINITY;
            for (ord, &(is_fresh, tok)) in keys_list.iter().enumerate() {
                let k_slice = if is_fresh {
                    &k_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                } else {
                    &hk_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                };
                let mut dot = 0.0f32;
                for d_i in 0..w {
                    dot += q_v[q_off + d_i] * k_slice[d_i];
                }
                let mut s = dot * scale;
                let dist = total_keys - 1 - ord;
                if dist < re {
                    let rq_off = (r * h + qh) * dr;
                    let rp_off = dist * dr;
                    let mut rb = 0.0f32;
                    for k_i in 0..dr {
                        rb = rq_v[rq_off + k_i].mul_add(rp_v[rp_off + k_i], rb);
                    }
                    s += rb;
                }
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut denom = 0.0f32;
            let mut acc = vec![0.0f32; w];
            for (ord, &(is_fresh, tok)) in keys_list.iter().enumerate() {
                let p = (scores[ord] - max_s).exp();
                denom += p;
                let v_slice = if is_fresh {
                    &v_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                } else {
                    &hv_v[(tok * kv + kvh) * w..(tok * kv + kvh + 1) * w]
                };
                for d_i in 0..w {
                    acc[d_i] += p * v_slice[d_i];
                }
            }
            let total = denom + (sk_v[r * h + qh] - max_s).exp();
            let inv = 1.0 / total.max(1e-30);
            for d_i in 0..w {
                let gv = g_v[q_off + d_i];
                expected[q_off + d_i] = acc[d_i] * inv / (1.0 + (-gv).exp());
            }
        }
    }

    let q_full = Tensor::from_host(&charges, Element::f16(), &[(pad_rows + m) as u64, h as u64, w as u64], &q_all_b).unwrap();
    let q_t = q_full.slice_leading(pad_rows as u64, (pad_rows + m) as u64).unwrap();
    let g_t = Tensor::from_host(&charges, Element::f16(), &[m as u64, h as u64, w as u64], &g_b).unwrap();
    let k_t = Tensor::from_host(&charges, Element::f16(), &[m as u64, kv as u64, w as u64], &k_b).unwrap();
    let v_t = Tensor::from_host(&charges, Element::f16(), &[m as u64, kv as u64, w as u64], &v_b).unwrap();
    let rb_t = Tensor::zeros(&charges, Element::f32(), &[m as u64, h as u64, 0]).unwrap();
    let rq_t = Tensor::from_host(&charges, Element::f16(), &[m as u64, h as u64, dr as u64], &rq_b).unwrap();
    let rp_t = Tensor::from_host(&charges, Element::f16(), &[re as u64, dr as u64], &rp_b).unwrap();
    let sk_t = Tensor::from_host(&charges, Element::f32(), &[m as u64, h as u64], &sk_b).unwrap();
    let vis_bytes: Vec<u8> = vis.iter().flat_map(|x| x.to_le_bytes()).collect();
    let fr_bytes: Vec<u8> = fr.iter().flat_map(|x| x.to_le_bytes()).collect();
    let dst_bytes: Vec<u8> = dst.iter().flat_map(|x| x.to_le_bytes()).collect();
    let vis_t = Tensor::from_host(&charges, Element::i32(), &[m as u64, r_spans as u64, 2], &vis_bytes).unwrap();
    let fr_t = Tensor::from_host(&charges, Element::i32(), &[m as u64, 2], &fr_bytes).unwrap();
    let dst_t = Tensor::from_host(&charges, Element::i32(), &[m as u64], &dst_bytes).unwrap();

    let hk_slabs = crate::common::slab_tensor(
        &device, slab_rows, t_cap as u64,
        &[SlabRegion { element: Element::f16(), row_shape: vec![kv as u64, w as u64] }],
    );
    let hv_slabs = crate::common::slab_tensor(
        &device, slab_rows, t_cap as u64,
        &[SlabRegion { element: Element::f16(), row_shape: vec![kv as u64, w as u64] }],
    );
    let row_bytes = kv * w * 2;
    for s in 0..(t_cap as u64 / slab_rows) {
        hk_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        hv_slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        let start = (s * slab_rows) as usize;
        if start < past {
            let count = (slab_rows as usize).min(past - start);
            hk_slabs.region_rows(0, s * slab_rows, count as u64).unwrap()
                .write_from_host(&hk_b[start * row_bytes..(start + count) * row_bytes]).unwrap();
            hv_slabs.region_rows(0, s * slab_rows, count as u64).unwrap()
                .write_from_host(&hv_b[start * row_bytes..(start + count) * row_bytes]).unwrap();
        }
    }
    let mut hk_t = hk_slabs.logical_region(0).unwrap();
    let mut hv_t = hv_slabs.logical_region(0).unwrap();

    let out = kernel
        .call(
            &charges,
            attention_rel_bias::Args {
                query: &q_t, gate: &g_t, key: &k_t, value: &v_t,
                rel_bias: &rb_t, rel_query: &rq_t, rel_proj: &rp_t, sinks: &sk_t,
                visible: &vis_t, fresh: &fr_t, destinations: &dst_t,
                history_key: &mut hk_t, history_value: &mut hv_t,
                scale, gate_function: 0, slab_rows: slab_rows as u32,
            },
        )
        .unwrap()
        .value;

    let raw = out.read_to_host().unwrap();
    let got: Vec<f32> = raw
        .chunks_exact(2)
        .map(|ch| f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])))
        .collect();
    let mut non_finite = 0usize;
    let mut max_abs = 0.0f64;
    let mut err_pow = 0.0f64;
    let mut step_pow = 0.0f64;
    for (&g_val, &e_val) in got.iter().zip(&expected) {
        if !g_val.is_finite() {
            non_finite += 1;
        }
        let diff = (f64::from(g_val) - f64::from(e_val)).abs();
        max_abs = max_abs.max(diff);
        err_pow += diff * diff;
        let ulp = f64::from(e_val.abs()).max(1e-6) * (1.0 / 1024.0);
        step_pow += ulp * ulp;
    }
    let rms_ratio = (err_pow / step_pow.max(1e-30)).sqrt();
    eprintln!(
        "M4 F16 parity straddling_ragged_g3: non_finite={non_finite}, max_abs={max_abs:.6}, rms_over_f16_step={rms_ratio:.3}"
    );
    assert_eq!(non_finite, 0, "F16 straddling_ragged_g3 produced non-finite output");
    assert!(max_abs < 0.004, "F16 straddling_ragged_g3 max_abs={max_abs:.6} exceeds 0.004");
    assert!(rms_ratio < 3.0, "F16 straddling_ragged_g3 rms_over_f16_step={rms_ratio:.3} exceeds 3.0");
}

/// Regression: Metal `attention_decode` with W = 256, KEYS = 32, MATRIX = 1,
/// TOKENS = 1 is admitted for `attention_decode_partial`, while the multi-row
/// launch `attention_decode_partial_multi` is statically excluded by shared
/// memory (`32 * 256 * 4 + 64 > 32768`). Compiling the specialization must not
/// instantiate `decode_matrix` inside the unreachable `partial_multi` kernel.
#[test]
fn metal_wide_head_keys32_matrix_decode_matches_host_model() {
    let Some(device) = devices()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let case = Case::new(QWEN, 160, 2, &decode_rows(96), 19);
    let expected = case.expected();
    let specialization = qwen_form(statics(QWEN), QWEN)
        .with_param("SPAN", 32)
        .with_param("PARTS", 16)
        .with_param("SIMDS", 2)
        .with_param("SLICES", 1)
        .with_param("MATRIX", 1)
        .with_param("KEYS", 32)
        .with_param("TOKENS", 1);
    let kernel = decode_kernel(&device, &specialization);
    let mut bound = Bound::new(&device, &case);
    let gated = run_decode(&kernel, &mut bound, &case);
    check("Metal wide-head KEYS=32 matrix decode", &case, &gated, &bound, &expected);
}
