#![allow(clippy::large_stack_frames)]
//! CUDA K1 / K2 / K5 entries (`kernels/cuda_{dense,target,sampling}.seismic`)
//! against host models, over mma16 weights produced by the registry's host
//! conversion from random GGUF blocks. The dense host model is pinned to the
//! portable body by the reference interpreter. Tests return early without a
//! CUDA device.

mod common;
mod declared;

use magnitude_kernels::{
    attention_project, dense_expand, dense_output, dense_up, embedding_rows, gated_delta_project,
    project_rows, readout_features_rows, readout_head_rows, readout_project_rows,
    readout_selected_rows, sample_rows, shape_rows, short_conv_project,
};
mod cuda_common;

use cuda_common::*;
use seismic::{BackendName, Device, Element, Layout, NativeSpecialization, OperandRecipe, Tensor};
use seismic_lang::registry::bf16_round;

/// O output rows gathered through `out_rows` from M = O + 2 residual rows.
struct DenseCase {
    o: usize,
    m: usize,
    h: usize,
    f: usize,
    out_rows: Vec<i32>,
    residual: Vec<f32>,
    norm: Vec<f32>,
}

impl DenseCase {
    fn new(o: usize, h: usize, f: usize, rng: &mut Rng) -> Self {
        let m = o + 2;
        let out_rows = (0..o).map(|i| ((i * 5 + 3) % m) as i32).collect::<Vec<_>>();
        let residual = (0..m * h).map(|_| rng.uniform(-3.0, 3.0)).collect();
        let norm = (0..h).map(|_| rng.uniform(0.25, 1.25)).collect();
        Self {
            o,
            m,
            h,
            f,
            out_rows,
            residual,
            norm,
        }
    }
    /// The residual rows the entry reads, in output-row order.
    fn selected(&self) -> Vec<f32> {
        self.out_rows
            .iter()
            .flat_map(|row| {
                self.residual[*row as usize * self.h..(*row as usize + 1) * self.h]
                    .iter()
                    .copied()
            })
            .collect()
    }
    /// Expected SiLU(gate) * up on `mapping`'s operand path and the
    /// per-element tolerance.
    fn expand(
        &self,
        gate: &Weight,
        up: &Weight,
        format: Option<Format>,
        mapping: Mapping,
    ) -> (Vec<f64>, Vec<f64>) {
        let (normed, flips) = normalized(&self.selected(), &self.norm, self.o, self.h);
        let (x, operand) = operand_rows(&normed, self.h, mapping, format);
        expansion_bound(&x, &flips, &operand, gate, up, self.o, self.f, self.h, mapping)
    }
}

/// `dense_output` of [f]-wide products through a `down` weight of `h` rows.
fn output_projection(
    down: Element,
    h: usize,
    f: usize,
) -> Mapped<dense_output::Entry, impl Fn(&Device, Mapping) -> NativeSpecialization> {
    Mapped::new(
        dense_output::native_entry_with(dense_output::Elements {
            DW: down,
            A: Element::bf16(),
        }),
        move |_: &Device, mapping: Mapping| {
            mapping.dense_pair_params(
                NativeSpecialization::new()
                    .with_static("H", h as u64)
                    .with_static("SN", 1)
                    .with_static("IN", 0)
                    .with_static("F", f as u64)
                    .with_static("DS", 0),
            )
        },
    )
}

// GEMV (1..8), two-block GEMV (12, 16), GEMM (17 and beyond).
const ROWS: [usize; 10] = [1, 2, 3, 8, 12, 16, 17, 40, 64, 128];

fn dense_expand_matches_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(7);
    // 17 row tiles: a GEMV group tail and a GEMM block-column tail.
    let (h, f) = (512, 272);
    let gate = weight(&device, format, f, h, &mut rng);
    let up = weight(&device, format, f, h, &mut rng);
    let expand = expansion(format.resident(), format.resident(), h, f);
    for o in ROWS {
        let case = DenseCase::new(o, h, f, &mut rng);
        let residual = f32_tensor(&device, &[case.m as u64, h as u64], &case.residual);
        let norm = f32_tensor(&device, &[h as u64], &case.norm);
        let out_rows = i32_tensor(&device, &[o as u64], &case.out_rows);
        for mapping in mappings("dense_expand", o, |mapping| expand.admits(&device, mapping)) {
            let (expected, tolerance) = case.expand(&gate, &up, Some(format), mapping);
            let product = expand
                .kernel(&device, mapping)
                .call(&charges, dense_expand::Args {
                    residual: &residual,
                    norm: &norm,
                    gate_weight: &gate.tensor,
                    up_weight: &up.tensor,
                    out_rows: &out_rows,
                    eps: EPSILON,
                    activation: 0,
                    glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                    gate_scale: &f32_tensor(&device, &[0], &[]),
                    up_scale: &f32_tensor(&device, &[0], &[]),
                    gate_bound: &f32_tensor(&device, &[0], &[]),
                    up_bound: &f32_tensor(&device, &[0], &[]),
                    rht: &i32_tensor(&device, &[0, 0], &[]),
                })
                .unwrap()
                .value;
            assert_within(
                &format!("expand {format:?} O={o} {mapping:?}"),
                &read_bf16(&product),
                &expected,
                &tolerance,
            );
        }
    }
}

fn dense_output_matches_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    dense_output_cases(&device, format, 272, 512, &mut Rng(11));
}

/// Rows whose K is not a multiple of 256 (a partial last 256-value block),
/// at each model width whole blocks of the format fill.
fn dense_output_at_partial_block_widths(format: Format) {
    let Some(device) = cuda() else { return };
    let mut rng = Rng(13);
    for f in format.partial_block_widths() {
        dense_output_cases(&device, format, 48, f, &mut rng);
    }
}

fn dense_output_cases(device: &Device, format: Format, h: usize, f: usize, rng: &mut Rng) {
    let device = device.clone();
    let charges = seismic::Charges::tally(&device);
    let down = weight(&device, format, h, f, rng);
    let output = output_projection(format.resident(), h, f);
    for o in ROWS {
        let m = o + 2;
        let out_rows_values: Vec<i32> = (0..o).map(|i| ((i * 5 + 3) % m) as i32).collect();
        let product_values: Vec<f32> = (0..o * f)
            .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
            .collect();
        let residual_values: Vec<f32> = (0..m * h).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let product = bf16_tensor(&device, &[o as u64, f as u64], &product_values);
        let residual = f32_tensor(&device, &[m as u64, h as u64], &residual_values);
        let out_rows = i32_tensor(&device, &[o as u64], &out_rows_values);
        for mapping in mappings("dense_output", o, |mapping| output.admits(&device, mapping)) {
            // The product is exact input, so the INT8 emulation is exact too.
            let (x, _) = operand_rows(&product_values, f, mapping, Some(format));
            let (projected, sums) = project(&x, &down.values, format.resident(), o, h, f, mapping);
            let (expected, tolerance): (Vec<f64>, Vec<f64>) = (0..o * h)
                .map(|i| {
                    let row = out_rows_values[i / h] as usize;
                    let residual = f64::from(residual_values[row * h + i % h]);
                    (residual + projected[i], residual_bound(residual, projected[i], sums[i]))
                })
                .unzip();
            let result = output
                .kernel(&device, mapping)
                .call(&charges, dense_output::Args {
                    residual: &residual,
                    inject: &f32_tensor(&device, &[o as u64, 0], &[]),
                    product: &product,
                    down_weight: &down.tensor,
                    out_rows: &out_rows,
                    down_scale: &f32_tensor(&device, &[0], &[]),
                    down_bound: &f32_tensor(&device, &[0], &[]),
                })
                .unwrap()
                .value;
            assert_within(
                &format!("output {format:?} O={o} {mapping:?}"),
                &read_f32(&result),
                &expected,
                &tolerance,
            );
        }
    }
}

/// A grouped `project_rows` (three groups of 48 weight rows over 512
/// columns each: a GEMV tile-group tail and a GEMM block-column tail per
/// group) at every row class: output column g * N + j of a row is its run g
/// projected through weight row g * N + j. The staged operand paths (INT8,
/// NVFP4 operand rows) run one group only and are refused.
fn grouped_project_rows_match_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(29);
    let (groups, n, k) = (3usize, 48usize, 512usize);
    let weight = weight(&device, format, groups * n, k, &mut rng);
    let entry = project_rows::native_entry_with(project_rows::Elements {
        A: Element::bf16(),
        W: format.resident(),
        Y: Element::f32(),
    });
    let entry_for_params = entry.clone();
    let projection = Mapped::new(
        entry,
        move |device: &Device, mapping: Mapping| {
            mapping.single_params_for(
                device,
                &entry_for_params,
                NativeSpecialization::new()
                    .with_static("G", groups as u64)
                    .with_static("K", k as u64)
                    .with_static("N", n as u64)
                    .with_static("WS", 0)
                    .with_static("RHT", 0),
            )
        },
    );
    for o in ROWS {
        if format.operands != OperandRecipe::Rounded {
            assert!(
                candidates(o)
                    .iter()
                    .all(|&mapping| !projection.admits(&device, mapping)),
                "{format:?} O={o}: a grouped non-rounded-operand projection is refused"
            );
            continue;
        }
        let source: Vec<f32> = (0..o * groups * k)
            .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
            .collect();
        let source_tensor = bf16_tensor(&device, &[o as u64, (groups * k) as u64], &source);
        for mapping in mappings("project_rows", o, |mapping| projection.admits(&device, mapping)) {
            let mut expected = vec![0.0; o * groups * n];
            let mut tolerance = vec![0.0; o * groups * n];
            for group in 0..groups {
                let run: Vec<f32> = (0..o * k)
                    .map(|i| source[i / k * groups * k + group * k + i % k])
                    .collect();
                let rows = &weight.values[group * n * k..(group + 1) * n * k];
                let (projected, sums) = project(&run, rows, format.resident(), o, n, k, mapping);
                for i in 0..o * n {
                    let at = i / n * groups * n + group * n + i % n;
                    expected[at] = projected[i];
                    tolerance[at] = sums[i];
                }
            }
            let result = projection
                .kernel(&device, mapping)
                .call(&charges, project_rows::Args {
                    source: &source_tensor,
                    weight: &weight.tensor,
                    weight_scale: &f32_tensor(&device, &[0], &[]),
                    weight_bound: &f32_tensor(&device, &[0], &[]),
                    rht: &i32_tensor(&device, &[0, 0], &[]),
                })
                .unwrap()
                .value;
            assert_within(
                &format!("grouped project_rows {format:?} O={o} {mapping:?}"),
                &read_f32(&result),
                &expected,
                &tolerance,
            );
        }
    }
}

/// CUDA's INT8 staging (`stage_row_s8`) codes every activation group by the
/// CPU's rule: weights that read one column each (`int8_rule::probe_blocks`)
/// make each output its column's `d * code`, which matches the CPU's on
/// ties, their BF16 neighbours, subnormal scales, zero groups and groups
/// with a NaN or ±Inf (every output NaN).
#[test]
fn cuda_int8_activations_follow_the_cpu_rule() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let (n, k) = (64usize, 512usize);
    let format = Format::Q8;
    let shape = [n as u64, k as u64];
    let resident = format.resident();
    let bytes = resident
        .repack_host(format.source(), &shape, &int8_rule::probe_blocks(n, k))
        .expect("registered GGUF -> mma16 conversion");
    let weight = Tensor::from_host(&charges, resident, &shape, &bytes).unwrap();
    let projection = Mapped::new(
        project_rows::native_entry_with(project_rows::Elements {
            A: Element::bf16(),
            W: resident,
            Y: Element::f32(),
        }),
        move |_: &Device, mapping: Mapping| {
            mapping.projection_params(
                NativeSpecialization::new()
                    .with_static("G", 1)
                    .with_static("K", k as u64)
                    .with_static("N", n as u64)
                    .with_static("WS", 0)
                    .with_static("RHT", 0),
            )
        },
    );
    // INT8 on the small-band GEMM (17 to 64 rows).
    let mapping = GEMM_MAPPINGS[1];
    assert!(mapping.quantizes() && projection.admits(&device, mapping));
    for (at, groups) in int8_rule::blocks().chunks(SMALL_GEMM_ROWS).enumerate() {
        let rows = groups.len().max(bound::gemv_rows(BackendName::Cuda) + 1);
        let mut source = vec![0.0f32; rows * k];
        for (row, group) in groups.iter().enumerate() {
            source[row * k..row * k + int8_rule::GROUP].copy_from_slice(group);
        }
        let result = projection
            .kernel(&device, mapping)
            .call(&charges, project_rows::Args {
                source: &bf16_tensor(&device, &[rows as u64, k as u64], &source),
                weight: &weight,
                weight_scale: &f32_tensor(&device, &[0], &[]),
                weight_bound: &f32_tensor(&device, &[0], &[]),
                rht: &i32_tensor(&device, &[0, 0], &[]),
            })
            .unwrap()
            .value;
        int8_rule::assert_codes(
            &format!("CUDA INT8 groups {at}"),
            groups,
            &read_f32(&result)[..groups.len() * n],
            n,
            int8_rule::Grid::F32,
            1e-6,
        );
    }
}

/// FNV-1a of an output's bytes: GEMM restructurings that keep the arithmetic
/// print the same digests (compared across builds).
fn digest(tensor: &Tensor) -> u64 {
    tensor
        .read_to_host()
        .unwrap()
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
        })
}

/// The large GEMM over several row bands (ordered block walk, a partial last
/// band) and, for the output, a K with a partial last superblock, under every
/// loader rotation: each result matches the host model, the rotations agree
/// bit for bit, and each result's digest is printed (to compare across
/// builds).
fn gemm_row_bands_match_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(23);
    let (h, f) = (512, 272);
    let rotations = [2, 1, 4].map(|rotate| Mapping {
        rotate,
        ..GEMM_MAPPINGS[0]
    });
    let mapping = rotations[0];
    // The output projects K codes onto f rows: a K with a partial last
    // superblock where the format's blocks allow one, else 1280 (five).
    let k = format
        .partial_block_widths()
        .first()
        .copied()
        .unwrap_or(1280);
    let gate = weight(&device, format, f, h, &mut rng);
    let up = weight(&device, format, f, h, &mut rng);
    let down = weight(&device, format, f, k, &mut rng);
    let expand = expansion(format.resident(), format.resident(), h, f);
    let output = output_projection(format.resident(), f, k);
    // 100: one band, the output split over K; 300 and 1100: several
    // bands, the last partial.
    for o in [100usize, 300, 1100] {
        let case = DenseCase::new(o, h, f, &mut rng);
        let residual = f32_tensor(&device, &[case.m as u64, h as u64], &case.residual);
        let norm = f32_tensor(&device, &[h as u64], &case.norm);
        let out_rows = i32_tensor(&device, &[o as u64], &case.out_rows);
        let (expected, tolerance) = case.expand(&gate, &up, Some(format), mapping);
        let label = format!("expand {format:?} O={o}");
        let digests = rotations.map(|rotation| {
            let product = expand
                .kernel(&device, rotation)
                .call(&charges, dense_expand::Args {
                    residual: &residual,
                    norm: &norm,
                    gate_weight: &gate.tensor,
                    up_weight: &up.tensor,
                    out_rows: &out_rows,
                    eps: EPSILON,
                    activation: 0,
                    glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                    gate_scale: &f32_tensor(&device, &[0], &[]),
                    up_scale: &f32_tensor(&device, &[0], &[]),
                    gate_bound: &f32_tensor(&device, &[0], &[]),
                    up_bound: &f32_tensor(&device, &[0], &[]),
                    rht: &i32_tensor(&device, &[0, 0], &[]),
                })
                .unwrap()
                .value;
            assert_within(&label, &read_bf16(&product), &expected, &tolerance);
            digest(&product)
        });
        assert!(
            digests.iter().all(|value| *value == digests[0]),
            "{label}: rotations differ {digests:x?}"
        );
        println!("BITS {label} {:016x}", digests[0]);

        let m = o + 2;
        let rows: Vec<i32> = (0..o).map(|i| ((i * 5 + 3) % m) as i32).collect();
        let values: Vec<f32> = (0..o * k)
            .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
            .collect();
        let base: Vec<f32> = (0..m * f).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let (x, _) = operand_rows(&values, k, mapping, Some(format));
        let (projected, sums) = project(&x, &down.values, format.resident(), o, f, k, mapping);
        let (expected, tolerance): (Vec<f64>, Vec<f64>) = (0..o * f)
            .map(|i| {
                let residual = f64::from(base[rows[i / f] as usize * f + i % f]);
                (residual + projected[i], residual_bound(residual, projected[i], sums[i]))
            })
            .unzip();
        let residual = f32_tensor(&device, &[m as u64, f as u64], &base);
        let product = bf16_tensor(&device, &[o as u64, k as u64], &values);
        let out_rows = i32_tensor(&device, &[o as u64], &rows);
        let label = format!("output {format:?} O={o}");
        let digests = rotations.map(|rotation| {
            let result = output
                .kernel(&device, rotation)
                .call(&charges, dense_output::Args {
                    residual: &residual,
                    inject: &f32_tensor(&device, &[o as u64, 0], &[]),
                    product: &product,
                    down_weight: &down.tensor,
                    out_rows: &out_rows,
                    down_scale: &f32_tensor(&device, &[0], &[]),
                    down_bound: &f32_tensor(&device, &[0], &[]),
                })
                .unwrap()
                .value;
            assert_within(&label, &read_f32(&result), &expected, &tolerance);
            digest(&result)
        });
        assert!(
            digests.iter().all(|value| *value == digests[0]),
            "{label}: rotations differ {digests:x?}"
        );
        println!("BITS {label} {:016x}", digests[0]);
    }
}

/// What these tests hold a tuned configuration to against its default: 8
/// rounding steps of the `bf16` activations, the engine's standard α.
fn tuning_requirement() -> seismic::NumericalRequirement {
    seismic::NumericalRequirement::FidelityMargin {
        margin_bits: seismic::MARGIN_BITS,
        activation: Some(seismic::DType::BF16),
        weight_noise: None,
    }
}

#[test]
#[ignore]
fn cuda_dense_expand_scoped_tuning_is_factored() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let absent_scale = f32_tensor(&device, &[0], &[]);
    let no_limit = i32_tensor(&device, &[0, 0], &[]);
    let mut rng = Rng(731);
    let (h, f) = (512usize, 272usize);
    let gate = weight(&device, Format::Q4K, f, h, &mut rng);
    let up = weight(&device, Format::Q4K, f, h, &mut rng);
    let norm_values = (0..h).map(|_| rng.uniform(0.25, 1.25)).collect::<Vec<_>>();
    let norm = f32_tensor(&device, &[h as u64], &norm_values);
    let rows = [1usize, 12, 32, 128];
    let inputs = rows
        .iter()
        .map(|&o| {
            let case = DenseCase::new(o, h, f, &mut rng);
            (
                f32_tensor(&device, &[case.m as u64, h as u64], &case.residual),
                i32_tensor(&device, &[o as u64], &case.out_rows),
            )
        })
        .collect::<Vec<_>>();
    let points: Vec<_> = rows
        .iter()
        .zip(&inputs)
        .map(|(rows, (residual, out_rows))| seismic::TuningPoint {
            label: format!("rows{rows}"),
            weight: 1.0,
            class: None,
            cost: 1.0,
            workload: seismic::WorkloadRotation::All,
            rotation: vec![dense_expand::Args {
                residual,
                norm: &norm,
                gate_weight: &gate.tensor,
                up_weight: &up.tensor,
                out_rows,
                eps: EPSILON,
                activation: 0,
                glu_limit: &no_limit,
                gate_scale: &absent_scale,
                up_scale: &absent_scale,
                gate_bound: &absent_scale,
                up_bound: &absent_scale,
                rht: &no_limit,
            }],
            initialize: None,
            written: Default::default(),
        })
        .collect();
    let search = seismic::Strategy::Search(seismic::SearchPlan {
        allowance: std::time::Duration::from_secs(600),

        settings: seismic::SearchSettings { error_rate: 0.05 },
        min_sample_seconds: 0.001,
        start: Vec::new(),
    });
    let statics = NativeSpecialization::new()
        .with_static("H", h as u64)
        .with_static("PT", 1)
        .with_static("NM", h as u64)
        .with_static("F", f as u64)
        .with_static("GS", 0)
        .with_static("US", 0)
        .with_static("LB", 0)
        .with_static("RHT", 0);
    let result = dense_expand::native_tune_with(
        &charges,
        dense_expand::Elements {
            NW: Element::f32(),
            GW: Format::Q4K.resident(),
            UW: Format::Q4K.resident(),
            A: Element::bf16(),
        },
        &statics,
        points,
        tuning_requirement(),
        search,
    )
    .unwrap();
    assert!(matches!(
        result.method,
        seismic::TuningMethod::Search { complete: true, .. }
    ));
    assert_eq!(result.rejections().count(), 0);
    println!(
        "dense_expand CUDA BF16: choice {:?}, method {:?}, time {:?}, records {}",
        result.overall.launches,
        result.method,
        result.time,
        result.configurations.len()
    );
}

#[test]
#[ignore]
fn cuda_dense_output_scoped_tuning_is_factored() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let absent_scale = f32_tensor(&device, &[0], &[]);
    let mut rng = Rng(741);
    let (h, f) = (272usize, 512usize);
    let down = weight(&device, Format::Q5K, h, f, &mut rng);
    let rows = [1usize, 12, 32, 128];
    let inputs = rows
        .iter()
        .map(|&m| {
            let product = (0..m * f)
                .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
                .collect::<Vec<_>>();
            let residual = (0..m * h)
                .map(|_| rng.uniform(-2.0, 2.0))
                .collect::<Vec<_>>();
            (
                f32_tensor(&device, &[m as u64, h as u64], &residual),
                f32_tensor(&device, &[m as u64, 0], &[]),
                bf16_tensor(&device, &[m as u64, f as u64], &product),
                i32_tensor(&device, &[m as u64], &(0..m as i32).collect::<Vec<_>>()),
            )
        })
        .collect::<Vec<_>>();
    let points: Vec<_> = rows
        .iter()
        .zip(&inputs)
        .map(
            |(rows, (residual, inject, product, out_rows))| seismic::TuningPoint {
                label: format!("rows{rows}"),
                weight: 1.0,
                class: None,
                cost: 1.0,
                workload: seismic::WorkloadRotation::All,
                rotation: vec![dense_output::Args {
                    residual,
                    inject,
                    product,
                    down_weight: &down.tensor,
                    out_rows,
                    down_scale: &absent_scale,
                    down_bound: &absent_scale,
                }],
                initialize: None,
                written: Default::default(),
            },
        )
        .collect();
    let search = seismic::Strategy::Search(seismic::SearchPlan {
        allowance: std::time::Duration::from_secs(600),

        settings: seismic::SearchSettings { error_rate: 0.05 },
        min_sample_seconds: 0.001,
        start: Vec::new(),
    });
    let statics = NativeSpecialization::new()
        .with_static("H", h as u64)
        .with_static("SN", 1)
        .with_static("IN", 0)
        .with_static("F", f as u64)
        .with_static("DS", 0);
    let result = dense_output::native_tune_with(
        &charges,
        dense_output::Elements {
            DW: Format::Q5K.resident(),
            A: Element::bf16(),
        },
        &statics,
        points,
        tuning_requirement(),
        search,
    )
    .unwrap();
    assert!(matches!(
        result.method,
        seismic::TuningMethod::Search { complete: true, .. }
    ));
    assert_eq!(result.rejections().count(), 0);
    println!(
        "dense_output CUDA BF16: choice {:?}, method {:?}, time {:?}, records {}",
        result.overall.launches,
        result.method,
        result.time,
        result.configurations.len()
    );
}

/// Dense bf16 weights (row-major, unpadded) bind like packed ones on every
/// path; INT8 has no effect with them (the INT8 GEMM needs packed weights).
#[test]
fn cuda_dense_weights_match_host_model() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(23);
    let (h, f) = (512, 320);
    let gate = dense_weight(&device, f, h, &mut rng);
    let up = dense_weight(&device, f, h, &mut rng);
    let down = dense_weight(&device, h, f, &mut rng);
    let bf16 = Element::bf16();
    let expand = expansion(bf16, bf16, h, f);
    let output = output_projection(bf16, h, f);
    for o in ROWS {
        let case = DenseCase::new(o, h, f, &mut rng);
        let residual = f32_tensor(&device, &[case.m as u64, h as u64], &case.residual);
        let norm = f32_tensor(&device, &[h as u64], &case.norm);
        let out_rows = i32_tensor(&device, &[o as u64], &case.out_rows);
        for mapping in mappings("dense_expand + dense_output", o, |mapping| {
            expand.admits(&device, mapping) && output.admits(&device, mapping)
        }) {
            let (expected, tolerance) = case.expand(&gate, &up, None, mapping);
            let product = expand
                .kernel(&device, mapping)
                .call(&charges, dense_expand::Args {
                    residual: &residual,
                    norm: &norm,
                    gate_weight: &gate.tensor,
                    up_weight: &up.tensor,
                    out_rows: &out_rows,
                    eps: EPSILON,
                    activation: 0,
                    glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                    gate_scale: &f32_tensor(&device, &[0], &[]),
                    up_scale: &f32_tensor(&device, &[0], &[]),
                    gate_bound: &f32_tensor(&device, &[0], &[]),
                    up_bound: &f32_tensor(&device, &[0], &[]),
                    rht: &i32_tensor(&device, &[0, 0], &[]),
                })
                .unwrap()
                .value;
            assert_within(
                &format!("dense expand O={o} {mapping:?}"),
                &read_bf16(&product),
                &expected,
                &tolerance,
            );

            let product_values: Vec<f32> = (0..o * f)
                .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
                .collect();
            let product = bf16_tensor(&device, &[o as u64, f as u64], &product_values);
            let (projected, sums) =
                project(&product_values, &down.values, Element::bf16(), o, h, f, mapping);
            let (expected, tolerance): (Vec<f64>, Vec<f64>) = (0..o * h)
                .map(|i| {
                    let row = case.out_rows[i / h] as usize;
                    let residual = f64::from(case.residual[row * h + i % h]);
                    (residual + projected[i], residual_bound(residual, projected[i], sums[i]))
                })
                .unzip();
            let result = output
                .kernel(&device, mapping)
                .call(&charges, dense_output::Args {
                    residual: &residual,
                    inject: &f32_tensor(&device, &[o as u64, 0], &[]),
                    product: &product,
                    down_weight: &down.tensor,
                    out_rows: &out_rows,
                    down_scale: &f32_tensor(&device, &[0], &[]),
                    down_bound: &f32_tensor(&device, &[0], &[]),
                })
                .unwrap()
                .value;
            assert_within(
                &format!("dense output O={o} {mapping:?}"),
                &read_f32(&result),
                &expected,
                &tolerance,
            );
        }
    }
}

/// Expected head logits of a case (features of the `out_rows` rows against
/// every vocabulary row) and their tolerance: the F32 logits' form bound
/// on `mapping`, plus the prologue's flips and the operand path's slack
/// through the weight.
fn head_expected(
    case: &DenseCase,
    weight: &Weight,
    v: usize,
    format: Option<Format>,
    mapping: Mapping,
) -> (Vec<f64>, Vec<f64>) {
    let (normed, flips) = normalized(&case.selected(), &case.norm, case.o, case.h);
    let (x, operand) = operand_rows(&normed, case.h, mapping, format);
    let slack = sum_slack(&flips, &operand);
    project_with_slack(&x, &slack, weight, case.o, v, case.h, mapping)
}

fn head_rows_match_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(13);
    let (d, v) = (512, 272);
    let head = weight(&device, format, v, d, &mut rng);
    let readout = Mapped::new(
        readout_head_rows::native_entry_with(readout_head_rows::Elements {
            NW: Element::f32(),
            OW: format.resident(),
            A: Element::bf16(),
        }),
        |_: &Device, mapping: Mapping| {
            mapping.head_params(
                NativeSpecialization::new()
                    .with_static("V", v as u64)
                    .with_static("D", d as u64)
                    .with_static("PT", 1)
                    .with_static("NM", d as u64)
                    .with_static("WS", 0)
                    .with_static("RHT", 0),
            )
        },
    );
    for o in ROWS {
        let case = DenseCase::new(o, d, v, &mut rng);
        let hidden = f32_tensor(&device, &[case.m as u64, d as u64], &case.residual);
        let norm = f32_tensor(&device, &[d as u64], &case.norm);
        let out_rows = i32_tensor(&device, &[o as u64], &case.out_rows);
        for mapping in mappings("readout_head_rows", o, |mapping| readout.admits(&device, mapping)) {
            let (expected, tolerance) = head_expected(&case, &head, v, Some(format), mapping);
            let logits = readout
                .kernel(&device, mapping)
                .call(&charges, readout_head_rows::Args {
                    hidden: &hidden,
                    norm: &norm,
                    weight: &head.tensor,
                    out_rows: &out_rows,
                    epsilon: EPSILON,
                    softcap: 0.0,
                    weight_scale: &f32_tensor(&device, &[0], &[]),
                    rht: &i32_tensor(&device, &[0, 0], &[]),
                })
                .unwrap()
                .value;
            assert_within(
                &format!("head {format:?} O={o} {mapping:?}"),
                &read_f32(&logits),
                &expected,
                &tolerance,
            );
        }
    }
}

#[test]
fn cuda_head_logits_scoped_launches_match_host_model() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(83);
    let (d, v) = (256, 256);
    let head = weight(&device, Format::Q6K, v, d, &mut rng);
    for rows in [1, 8, 32, 128] {
        let features = (0..rows * d)
            .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
            .collect::<Vec<_>>();
        // The full rows' GEMV and GEMM forms; the indexed rows' exact-code
        // GEMV (`readout_project_rows_indexed`) is the M = 1 form.
        let (expected, tolerance) =
            project(&features, &head.values, Format::Q6K.resident(), rows, v, d, GEMM_MAPPINGS[0]);
        let indexed = Form::projection(BackendName::Cuda, 1, Float::Bf16, Format::Q6K.resident());
        let indexed_tolerance = (0..rows * v)
            .map(|i| {
                let (row, column) = (&features[i / v * d..][..d], &head.values[i % v * d..][..d]);
                indexed.exact(&Products::of(row, column))
            })
            .collect::<Vec<_>>();
        for _form in [0] {
            let specialization = NativeSpecialization::new()
                .with_static("V", v as u64)
                .with_static("D", d as u64)
                .with_static("S", v as u64)
                .with_static("I", 0)
                .with_static("WS", 0)
                .with_static("RHT", 0)
                .with_static("COARSE", 0);
            let kernel = declared::prepared(
                &device,
                &readout_project_rows::native_entry_with(readout_project_rows::Elements {
                    A: Element::bf16(),
                    OW: Format::Q6K.resident(),
                }),
                &specialization,
            )
            .unwrap();
            let logits = kernel
                .call(&charges, readout_project_rows::Args {
                    features: &bf16_tensor(&device, &[rows as u64, d as u64], &features),
                    weight: &head.tensor,
                    token_rows: &Tensor::zeros(
                        &charges,
                        Element::i32(),
                        &[rows as u64, 0, v as u64],
                    )
                    .unwrap(),
                    weight_scale: &Tensor::zeros(&charges, Element::f32(), &[0]).unwrap(),
                    softcap: 0.0,
                    rht: &i32_tensor(&device, &[0, 0], &[]),
                    coarse: &i32_tensor(&device, &[0, 0], &[]),
                })
                .unwrap()
                .value;
            assert_within(
                &format!("prepared projection rows={rows}"),
                &read_f32(&logits),
                &expected,
                &tolerance,
            );
            let columns = 5;
            let ids = (0..rows)
                .flat_map(|row| [((row * 19) % v) as i32, 8, 15, 16, (v - 1) as i32])
                .collect::<Vec<_>>();
            let indexed = declared::prepared(
                &device,
                &readout_project_rows::native_entry_with(readout_project_rows::Elements {
                    A: Element::bf16(),
                    OW: Format::Q6K.resident(),
                }),
                &specialization
                    .with_static("S", columns as u64)
                    .with_static("I", 1),
            )
            .unwrap()
            .call(&charges, readout_project_rows::Args {
                features: &bf16_tensor(&device, &[rows as u64, d as u64], &features),
                weight: &head.tensor,
                token_rows: &i32_tensor(&device, &[rows as u64, 1, columns as u64], &ids),
                weight_scale: &Tensor::zeros(&charges, Element::f32(), &[0]).unwrap(),
                softcap: 0.0,
                rht: &i32_tensor(&device, &[0, 0], &[]),
                coarse: &i32_tensor(&device, &[0, 0], &[]),
            })
            .unwrap()
            .value;
            let selected = ids
                .iter()
                .enumerate()
                .map(|(index, id)| index / columns * v + *id as usize)
                .collect::<Vec<_>>();
            assert_within(
                &format!("prepared indexed packed projection rows={rows}"),
                &read_f32(&indexed),
                &selected
                    .iter()
                    .map(|index| expected[*index])
                    .collect::<Vec<_>>(),
                &selected
                    .iter()
                    .map(|index| indexed_tolerance[*index])
                    .collect::<Vec<_>>(),
            );
        }
    }
}

/// The draft readout's columns gathered by token (I = 1, the indexed launch)
/// are the vocabulary's columns in order (I = 0, the GEMV classes: one row,
/// 2 to 8, 9 to 16) at the same token, bit for bit, at every row count a
/// draft verification can carry: a verify row reads the logits plain decode
/// reads, whichever form serves it.
#[test]
fn cuda_indexed_readout_logits_are_the_full_readout_logits() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(89);
    let (d, v, columns) = (512, 272, 7);
    let head = weight(&device, Format::Q6K, v, d, &mut rng);
    let features = (0..16 * d).map(|_| bf16_round(rng.uniform(-1.0, 1.0))).collect::<Vec<_>>();
    let form = |s: usize, indexed: u64| {
        declared::prepared(
            &device,
            &readout_project_rows::native_entry_with(readout_project_rows::Elements {
                A: Element::bf16(),
                OW: Format::Q6K.resident(),
            }),
            &NativeSpecialization::new()
                .with_static("V", v as u64)
                .with_static("D", d as u64)
                .with_static("S", s as u64)
                .with_static("I", indexed)
                .with_static("WS", 0)
                .with_static("RHT", 0)
                .with_static("COARSE", 0)
                .with_param("OPERAND", 0)
                .with_param("KSPLIT", 4)
                .with_param("GATHER_KSPLIT", 4)
                .with_launch_param(
                    common::backend_launch::<readout_project_rows::Entry>(
                        BackendName::Cuda,
                        "gemm",
                    ),
                    "ROTATE",
                    2,
                ),
        )
        .unwrap()
    };
    let (full, indexed) = (form(v, 0), form(columns, 1));
    let mut unlike = Vec::new();
    for rows in 1..=16usize {
        let input = bf16_tensor(&device, &[rows as u64, d as u64], &features[..rows * d]);
        let ids = (0..rows)
            .flat_map(|row| [((row * 19 + 3) % v) as i32, 0, 15, 16, 100, ((row * 37) % v) as i32, (v - 1) as i32])
            .collect::<Vec<_>>();
        let project = |kernel: &seismic::NativeKernel<readout_project_rows::Entry>, token_rows: &Tensor| {
            read_f32(
                &kernel
                    .call(&charges, readout_project_rows::Args {
                        features: &input,
                        weight: &head.tensor,
                        token_rows,
                        weight_scale: &Tensor::zeros(&charges, Element::f32(), &[0]).unwrap(),
                        softcap: 0.0,
                        rht: &i32_tensor(&device, &[0, 0], &[]),
                        coarse: &i32_tensor(&device, &[0, 0], &[]),
                    })
                    .unwrap()
                    .value,
            )
        };
        let logits = project(&full, &Tensor::zeros(&charges, Element::i32(), &[rows as u64, 0, v as u64]).unwrap());
        let gathered = project(&indexed, &i32_tensor(&device, &[rows as u64, 1, columns as u64], &ids));
        for (index, (&id, value)) in ids.iter().zip(&gathered).enumerate() {
            let row = index / columns;
            let expected = logits[row * v + id as usize];
            if value.to_bits() != expected.to_bits() {
                unlike.push(format!("O {rows} row {row} token {id}: indexed {value} full {expected}"));
            }
        }
    }
    assert!(unlike.is_empty(), "indexed logits unlike the full readout's:\n{}", unlike.join("\n"));
}

fn features_and_selected_rows_match_host_model(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(17);
    let (d, v) = (512, 272);
    let selected_values = [0i32, 271, 16, 15, 100, 100, 7];
    let sv = selected_values.len();
    let head = weight(&device, format, v, d, &mut rng);
    for o in [1usize, 3, 9] {
        let case = DenseCase::new(o, d, v, &mut rng);
        // The selected rows' logits (`readout_selected_rows_logits`) decode
        // the weight to F32, as the host holds it, and the GEMV's exact codes
        // are the same form.
        let (logits, tolerance) = head_expected(&case, &head, v, Some(format), GEMV_MAPPINGS[0]);
        let hidden = f32_tensor(&device, &[case.m as u64, d as u64], &case.residual);
        let norm = f32_tensor(&device, &[d as u64], &case.norm);
        let out_rows = i32_tensor(&device, &[o as u64], &case.out_rows);
        let features = declared::prepared(
            &device,
            &readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: Element::f32(),
                A: Element::bf16(),
            }),
            &NativeSpecialization::new()
                .with_static("D", d as u64)
                .with_static("PT", 1)
                .with_static("NM", d as u64),
        )
        .unwrap()
        .call(&charges, readout_features_rows::Args {
            hidden: &hidden
                .reshape(&[hidden.extents()[0], 1, hidden.extents()[1]])
                .unwrap(),
            norm: &norm,
            out_rows: &out_rows,
            epsilon: EPSILON,
        })
        .unwrap()
        .value;
        // The device and host differ only in the order of the square sum
        // and in rsqrt: within each value's rounding flip.
        let (expected_features, flips) = normalized(&case.selected(), &case.norm, o, d);
        assert_within(
            &format!("features {format:?} O={o}"),
            &read_bf16(&features),
            &expected_features,
            &flips,
        );
        let selected = i32_tensor(&device, &[sv as u64], &selected_values);
        let actual = declared::prepared(
            &device,
            &readout_selected_rows::native_entry_with(readout_selected_rows::Elements {
                NW: Element::f32(),
                OW: format.resident(),
                A: Element::bf16(),
            }),
            &NativeSpecialization::new()
                .with_static("V", v as u64)
                .with_static("D", d as u64)
                .with_static("PT", 1)
                .with_static("NM", d as u64),
        )
        .unwrap()
        .call(&charges, readout_selected_rows::Args {
            hidden: &hidden,
            norm: &norm,
            weight: &head.tensor,
            out_rows: &out_rows,
            selected: &selected,
            epsilon: EPSILON,
            softcap: 0.0,
        })
        .unwrap()
        .value;
        let expected: Vec<f64> = (0..o * sv)
            .map(|i| logits[(i / sv) * v + selected_values[i % sv] as usize])
            .collect();
        let tolerance: Vec<f64> = (0..o * sv)
            .map(|i| tolerance[(i / sv) * v + selected_values[i % sv] as usize])
            .collect();
        assert_within(
            &format!("selected {format:?} O={o}"),
            &read_f32(&actual),
            &expected,
            &tolerance,
        );
    }
}

/// The dense host model is the portable body's meaning: the reference
/// interpreter over the same mma16 bytes agrees with it.
fn dense_expand_host_model_matches_portable_body(format: Format) {
    use seismic_lang::{
        entry::ElementBindings,
        failure::SourceTermination,
        interp::{Arg, Interpreter, OutcomeValue, TensorData},
        reference_math::ReferenceScalar,
        registry,
        types::DType,
    };
    let Some(device) = cuda() else { return };
    let mut rng = Rng(3);
    let (o, h, f) = (2, 256, 32);
    let module = crate::common::kernels();
    let gate = weight(&device, format, f, h, &mut rng);
    let up = weight(&device, format, f, h, &mut rng);
    let case = DenseCase::new(o, h, f, &mut rng);
    let (expected, tolerance) = case.expand(&gate, &up, Some(format), GEMV_MAPPINGS[0]);
    let storage = registry::storage(&format.name(), Layout::Mma16).unwrap();
    let logical = module
        .entry(
            module.entry_named("dense_expand").unwrap(),
            &ElementBindings::new()
                .bind("NW", registry::dense(DType::F32))
                .bind("GW", storage)
                .bind("UW", storage)
                .bind("A", registry::dense(DType::BF16)),
        )
        .unwrap();
    let mut interpreter = Interpreter::new(&logical);
    let floats = |values: &[f32]| values.iter().map(|x| f64::from(*x)).collect::<Vec<_>>();
    let rows = case
        .out_rows
        .iter()
        .map(|x| f64::from(*x))
        .collect::<Vec<_>>();
    let args = vec![
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(
            DType::F32,
            vec![case.m, h],
            floats(&case.residual),
        ))),
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(
            DType::F32,
            vec![h],
            floats(&case.norm),
        ))),
        Arg::Tensor(
            interpreter
                .add_tensor(TensorData::encoded(storage, vec![f, h], gate.bytes.clone()).unwrap()),
        ),
        Arg::Tensor(
            interpreter
                .add_tensor(TensorData::encoded(storage, vec![f, h], up.bytes.clone()).unwrap()),
        ),
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(DType::I32, vec![o], rows))),
        Arg::Scalar(ReferenceScalar::F32(EPSILON.to_bits())),
        Arg::Scalar(ReferenceScalar::I32(0)),
        // No scales, no bounds, no clamp, no RHT.
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(DType::F32, vec![0], vec![]))),
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(DType::F32, vec![0], vec![]))),
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(DType::F32, vec![0], vec![]))),
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(DType::F32, vec![0], vec![]))),
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(DType::I32, vec![0, 0], vec![]))),
        Arg::Tensor(interpreter.add_tensor(TensorData::dense(DType::I32, vec![0, 0], vec![]))),
    ];
    let outcome = interpreter.run(&args).unwrap();
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("dense_expand portable body failed: {failure}");
    }
    let result = outcome.results().next().unwrap();
    let OutcomeValue::Tensor(product) = result.value() else {
        panic!("tensor result")
    };
    let actual: Vec<f32> = (0..o * f)
        .map(|i| product.read(i).unwrap() as f32)
        .collect();
    assert_within(
        &format!("portable expand {format:?}"),
        &actual,
        &expected,
        &tolerance,
    );
}

fn embedding_rows_decode_table_rows(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(5);
    let (v, d) = (40, 512);
    let table = weight(&device, format, v, d, &mut rng);
    let tokens_values = [0, 39, 17, 16, 15, 3];
    // (token, status) rows, the `sample_rows` result layout.
    let rows = tokens_values
        .iter()
        .flat_map(|token| [*token, 0])
        .collect::<Vec<_>>();
    let tokens = i32_tensor(&device, &[tokens_values.len() as u64, 2], &rows);
    let empty_scale = Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();
    let zero_rht = i32_tensor(&device, &[0, 0], &[]);
    let result = declared::prepared(
        &device,
        &embedding_rows::native_entry_with(embedding_rows::Elements {
            EW: format.resident(),
            A: Element::bf16(),
        }),
        &NativeSpecialization::new()
            .with_static("D", d as u64)
            .with_static("RHT", 0),
    )
    .unwrap()
    .call(&charges, embedding_rows::Args {
        table: &table.tensor,
        tokens: &tokens,
        directory: &i32_tensor(&device, &[0, 1], &[]),
        table_scale: &empty_scale,
        rht: &zero_rht,
        scale: 1.0,
        normalize: 0,
        epsilon: 0.0,
    })
    .unwrap();
    let rounded = read_bf16(&result.r0);
    let wide = read_f32(&result.r1);
    for (row, token) in tokens_values.iter().enumerate() {
        for column in 0..d {
            let expected = bf16_round(table.values[*token as usize * d + column] as f32);
            assert_eq!(
                rounded[row * d + column].to_bits(),
                expected.to_bits(),
                "{format:?} row {row} col {column}"
            );
            assert_eq!(
                wide[row * d + column].to_bits(),
                expected.to_bits(),
                "{format:?} row {row} col {column}"
            );
        }
    }
}

/// A streamed table's rows16 slots gather every row exactly as the table's
/// mma16 rows held whole do: every value, and with `normalize` every row's
/// RMS inverse, bit for bit.
fn embedding_rows_of_rows16_slots_equal_the_mma16_table(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(9);
    let (v, d) = (40, 512);
    let shape = [v as u64, d as u64];
    let tokens_values = [0, 39, 17, 16, 15, 3, 8];
    let rows = tokens_values
        .iter()
        .flat_map(|token| [*token, 0])
        .collect::<Vec<_>>();
    let tokens = i32_tensor(&device, &[tokens_values.len() as u64, 2], &rows);
    let direct = i32_tensor(&device, &[0, 1], &[]);
    let external = format.external(&mut rng, &shape, WEIGHT_SCALE);
    let source = format.source();
    let empty_scale = Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();
    let zero_rht = i32_tensor(&device, &[0, 0], &[]);
    let read = |layout: Layout, normalize: i32| {
        let element = format.element(layout);
        let bytes = element
            .repack_host(source, &shape, &external)
            .expect("registered GGUF conversion");
        let table = Tensor::from_host(&charges, element, &shape, &bytes).unwrap();
        let out = declared::prepared(
            &device,
            &embedding_rows::native_entry_with(embedding_rows::Elements {
                EW: element,
                A: Element::bf16(),
            }),
            &NativeSpecialization::new()
                .with_static("D", d as u64)
                .with_static("RHT", 0),
        )
        .unwrap()
        .call(&charges, embedding_rows::Args {
            table: &table,
            tokens: &tokens,
            directory: &direct,
            table_scale: &empty_scale,
            rht: &zero_rht,
            scale: 0.75,
            normalize,
            epsilon: 1e-6,
        })
        .unwrap();
        (
            out.r0.read_to_host().unwrap(),
            out.r1.read_to_host().unwrap(),
        )
    };
    for normalize in [0, 1] {
        assert_eq!(
            read(Layout::Rows16, normalize),
            read(Layout::Mma16, normalize),
            "{format:?} normalize {normalize}"
        );
    }
}

/// A read through a directory reads each selected row's slot (zeros for a
/// row without one and for a failed selection, as a direct read of no row),
/// exactly as a direct read of that slot does (`projection.rs` covers the
/// rows16 backends).
fn embedding_rows_read_the_slots_their_directory_names(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(6);
    let (v, d, logical) = (40, 512, 130);
    // Every third logical row has a slot.
    let directory_values = (0..logical)
        .map(|row| {
            if row % 3 == 0 {
                ((7 * row + 3) % v) as i32
            } else {
                -1
            }
        })
        .collect::<Vec<_>>();
    let directory = i32_tensor(&device, &[logical as u64, 1], &directory_values);
    let direct = i32_tensor(&device, &[0, 1], &[]);
    let table = weight(&device, format, v, d, &mut rng);
    let empty_scale = Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();
    let zero_rht = i32_tensor(&device, &[0, 0], &[]);
    let kernel = declared::prepared(
        &device,
        &embedding_rows::native_entry_with(embedding_rows::Elements {
            EW: format.resident(),
            A: Element::bf16(),
        }),
        &NativeSpecialization::new()
            .with_static("D", d as u64)
            .with_static("RHT", 0),
    )
    .unwrap();
    for rows in [1usize, 3, 64, 513] {
        // The second pair is a failed selection; statuses vary.
        let selected = (0..rows)
            .flat_map(|i| match i {
                1 => [-1, 7],
                _ => [((i * 97 + 6) % logical) as i32, (i % 2) as i32],
            })
            .collect::<Vec<_>>();
        let slots = selected
            .chunks_exact(2)
            .flat_map(|pair| {
                let slot = usize::try_from(pair[0]).map_or(-1, |row| directory_values[row]);
                [slot, pair[1]]
            })
            .collect::<Vec<_>>();
        let read = |pairs: &[i32], directory: &Tensor| {
            let out = kernel
                .call(&charges, embedding_rows::Args {
                    table: &table.tensor,
                    tokens: &i32_tensor(&device, &[rows as u64, 2], pairs),
                    directory,
                    table_scale: &empty_scale,
                    rht: &zero_rht,
                    scale: 1.0,
                    normalize: 0,
                    epsilon: 0.0,
                })
                .unwrap();
            (
                out.r0.read_to_host().unwrap(),
                out.r1.read_to_host().unwrap(),
            )
        };
        assert_eq!(
            read(&selected, &directory),
            read(&slots, &direct),
            "{format:?} rows {rows}: a read through the directory"
        );
    }
}

// ---------------------------------------------------------------------------
// GGUF formats: a module of tests a format (`gguf::<format>::`), generated
// from the registry.

fn rounds_rows_take_the_bits_of_one_row_steps(format: Format) {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(23);
    let (most, d, n, bf16) = (magnitude_kernels::constants::VERIFY_ROWS as usize, 2816, 512, Element::bf16());
    let weight = weight(&device, format, n, d, &mut rng).tensor;
    let empty = weight.slice_leading(0, 0).unwrap();
    let hidden = (0..most * d).map(|_| rng.uniform(-3.0, 3.0)).collect::<Vec<_>>();
    let norm = bf16_tensor(&device, &[d as u64], &(0..d).map(|_| rng.uniform(0.25, 1.25)).collect::<Vec<_>>());
    let (absent, no_limit) = (f32_tensor(&device, &[0], &[]), i32_tensor(&device, &[0, 0], &[]));
    let statics = |given: &[(&str, usize)]| {
        given.iter().fold(NativeSpecialization::new(), |statics, (name, value)| statics.with_static(*name, *value as u64))
    };
    let rows = |at: usize, m: usize| f32_tensor(&device, &[m as u64, d as u64], &hidden[at * d..(at + m) * d]);
    let every = |m: usize| i32_tensor(&device, &[m as u64], &(0..m as i32).collect::<Vec<_>>());
    let compare = |name: &str, run: &dyn Fn(usize, usize) -> Vec<Vec<f32>>| {
        let alone = (0..most).map(|at| run(at, 1)).collect::<Vec<_>>();
        let mut parted = Vec::new();
        for m in 2..=most {
            for (part, round) in run(0, m).iter().enumerate() {
                for (at, row) in round.chunks_exact(round.len() / m).enumerate() {
                    let apart = row.iter().zip(&alone[at][part]).filter(|(round, alone)| round.to_bits() != alone.to_bits()).count();
                    if apart > 0 {
                        parted.push(format!("output {part}, row {at} of {m}: {apart} values"));
                    }
                }
            }
        }
        assert!(parted.is_empty(), "{name} {format:?}, rows apart from the row alone:\n{}", parted.join("\n"));
    };

    let element = format.resident();
    let project = declared::prepared(
        &device,
        &project_rows::native_entry_with(project_rows::Elements { A: bf16, W: element, Y: Element::f32() }),
        &statics(&[("G", 1), ("K", d), ("N", n), ("WS", 0)]),
    )
    .unwrap();
    compare("project_rows", &|at, m| {
        let source = bf16_tensor(&device, &[m as u64, d as u64], &hidden[at * d..(at + m) * d]);
        let args = project_rows::Args { source: &source, weight: &weight, weight_scale: &absent, weight_bound: &absent };
        vec![read_f32(&project.call(&charges, args).unwrap().value)]
    });

    let expand = declared::prepared(
        &device,
        &dense_expand::native_entry_with(dense_expand::Elements { NW: bf16, GW: element, UW: element, A: bf16 }),
        &statics(&[("H", d), ("F", n), ("PT", 1), ("NM", d), ("GS", 0), ("US", 0), ("LB", 0)]),
    )
    .unwrap();
    compare("dense_expand", &|at, m| {
        let args = dense_expand::Args {
            residual: &rows(at, m),
            norm: &norm,
            gate_weight: &weight,
            up_weight: &weight,
            out_rows: &every(m),
            eps: EPSILON,
            activation: 1,
            glu_limit: &no_limit,
            gate_scale: &absent,
            up_scale: &absent,
            gate_bound: &absent,
            up_bound: &absent,
        };
        vec![read_bf16(&expand.call(&charges, args).unwrap().value)]
    });

    let attention = declared::prepared(
        &device,
        &magnitude_kernels::attention_project::native_entry_with(magnitude_kernels::attention_project::Elements {
            NW: bf16,
            QW: element,
            GW: element,
            KW: element,
            VW: element,
            IQW: element,
            IKW: element,
            A: bf16,
            Y: bf16,
            IY: bf16,
        }),
        &statics(&[
            ("D", d),
            ("PT", 1),
            ("NM", d),
            ("Q", n),
            ("GR", 0),
            ("K", n),
            ("V", n),
            ("IQ", 0),
            ("IK", 0),
            ("QS", 0),
            ("GS", 0),
            ("KS", 0),
            ("VS", 0),
            ("RHT", 0),
        ]),
    )
    .unwrap();
    compare("attention_project", &|at, m| {
        let args = magnitude_kernels::attention_project::Args {
            hidden: &rows(at, m),
            input_norm: &norm,
            query_weight: &weight,
            gate_weight: &empty,
            key_weight: &weight,
            value_weight: &weight,
            indexer_query_weight: &empty,
            indexer_key_weight: &empty,
            epsilon: EPSILON,
            project_mode: 0,
            query_scale: &absent,
            gate_scale: &absent,
            key_scale: &absent,
            value_scale: &absent,
            query_bound: &absent,
            gate_bound: &absent,
            key_bound: &absent,
            value_bound: &absent,
            indexer_query_bound: &absent,
            indexer_key_bound: &absent,
            rht: &no_limit,
        };
        let projected = attention.call(&charges, args).unwrap();
        [&projected.r0, &projected.r2, &projected.r3].map(read_bf16).to_vec()
    });

    let readout = declared::prepared(
        &device,
        &readout_head_rows::native_entry_with(readout_head_rows::Elements { NW: bf16, OW: element, A: bf16 }),
        &statics(&[("V", n), ("D", d), ("PT", 1), ("NM", d), ("WS", 0), ("RHT", 0)]),
    )
    .unwrap();
    compare("readout_head_rows", &|at, m| {
        let args = readout_head_rows::Args {
            hidden: &rows(at, m),
            norm: &norm,
            weight: &weight,
            out_rows: &every(m),
            epsilon: EPSILON,
            softcap: 30.0,
            weight_scale: &absent,
            rht: &no_limit,
        };
        vec![read_f32(&readout.call(&charges, args).unwrap().value)]
    });
}

gguf_format_tests! {
    mma16;
    every: [
        rounds_rows_take_the_bits_of_one_row_steps
        dense_expand_matches_host_model
        dense_output_matches_host_model
        grouped_project_rows_match_host_model
        gemm_row_bands_match_host_model
        head_rows_match_host_model
        features_and_selected_rows_match_host_model
        dense_expand_host_model_matches_portable_body
    ];
    partial_block: [dense_output_at_partial_block_widths];
    own_storage: [
        embedding_rows_decode_table_rows
        embedding_rows_of_rows16_slots_equal_the_mma16_table
        embedding_rows_read_the_slots_their_directory_names
    ];
}

// ---------------------------------------------------------------------------
// Sampling.

/// The portable body's Philox4x32-10 Gumbel score.
fn gumbel(value: f32, token: u32, draw: &[u32; 6]) -> f32 {
    if draw[0] != 1 {
        return value;
    }
    let (mut c0, mut c1, mut c2, mut c3) = (token, draw[3], draw[4], draw[5]);
    let (mut k0, mut k1) = (draw[1], draw[2]);
    for _ in 0..10 {
        let p0 = u64::from(3528531795u32) * u64::from(c0);
        let p1 = u64::from(3449720151u32) * u64::from(c2);
        let next0 = (p1 >> 32) as u32 ^ c1 ^ k0;
        let next2 = (p0 >> 32) as u32 ^ c3 ^ k1;
        c0 = next0;
        c1 = p1 as u32;
        c2 = next2;
        c3 = p0 as u32;
        k0 = k0.wrapping_add(2654435769);
        k1 = k1.wrapping_add(3144134277);
    }
    let uniform = ((c0 >> 9) as f32 + 0.5) * 0.00000011920928955078125;
    value - (-uniform.ln()).ln()
}

fn sample_host(logits: &[f32], mask: &[u32], constrained: bool, draw: &[u32; 6]) -> (i32, i32) {
    let mut bad = false;
    let mut best: Option<(f32, usize)> = None;
    for (token, value) in logits.iter().enumerate() {
        bad |= value.is_nan() || *value == f32::INFINITY;
        if (constrained && (mask[token / 32] >> (token % 32)) & 1 == 0) || !value.is_finite() {
            continue;
        }
        let score = gumbel(*value, token as u32, draw);
        if best.is_none_or(|(s, _)| score > s) {
            best = Some((score, token));
        }
    }
    match (bad, best) {
        (true, _) => (-1, 2),
        (false, None) => (-1, 1),
        (false, Some((_, token))) => (token as i32, 0),
    }
}

#[test]
fn cuda_sample_rows_match_portable_semantics_for_every_partition() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(19);
    let v = 5000usize;
    let words = v.div_ceil(32);
    let m = 5usize;
    let mut logits: Vec<f32> = (0..m * v).map(|_| rng.uniform(-8.0, 8.0)).collect();
    let mut mask: Vec<u32> = (0..m * words).map(|_| rng.next() | rng.next()).collect();
    // Row 2: everything masked (empty); row 3: a NaN (nonfinite source);
    // row 4: ties at the maximum (lowest index wins).
    mask[2 * words..3 * words].fill(0);
    logits[3 * v + 77] = f32::NAN;
    logits[4 * v + 100] = 50.0;
    logits[4 * v + 4000] = 50.0;
    mask[4 * words + 100 / 32] |= 1 << (100 % 32);
    mask[4 * words + 4000 / 32] |= 1 << (4000 % 32);
    let draws: Vec<[u32; 6]> = (0..m)
        .map(|row| {
            [
                u32::from(row % 2 == 0),
                rng.next(),
                rng.next(),
                17,
                row as u32,
                0,
            ]
        })
        .map(|mut d| {
            if d[4] == 4 {
                d[0] = 0;
            }
            d
        })
        .collect();
    // Row 0 is unconstrained: its random mask is ignored.
    let constrained = [0_i32, 1, 1, 1, 1];
    let expected: Vec<(i32, i32)> = (0..m)
        .map(|row| {
            sample_host(
                &logits[row * v..(row + 1) * v],
                &mask[row * words..(row + 1) * words],
                constrained[row] != 0,
                &draws[row],
            )
        })
        .collect();
    let logits_tensor = f32_tensor(&device, &[m as u64, v as u64], &logits);
    let mask_tensor = u32_tensor(&device, &[m as u64, words as u64], &mask);
    let constrained_tensor = i32_tensor(&device, &[m as u64], &constrained);
    let draws_tensor = u32_tensor(&device, &[m as u64, 6], &draws.concat());
    for parts in [16u64, 32, 64, 128] {
        for width in [256u64, 512] {
            let mut result = i32_tensor(&device, &[m as u64, 2], &vec![7; m * 2]);
            declared::prepared(
                &device,
                &sample_rows::native_entry(),
                &NativeSpecialization::new()
                    .with_static("V", v as u64)
                    .with_param("PARTS", parts)
                    .with_param("WIDTH", width),
            )
            .unwrap()
            .call(&charges, sample_rows::Args {
                logits: &logits_tensor,
                mask: &mask_tensor,
                constrained: &constrained_tensor,
                draws: &draws_tensor,
                result: &mut result,
            })
            .unwrap();
            let actual = read_i32(&result);
            for row in 0..m {
                assert_eq!(
                    (actual[row * 2], actual[row * 2 + 1]),
                    expected[row],
                    "row {row} PARTS={parts} WIDTH={width}"
                );
            }
        }
    }
}

/// The portable `shape_rows` body, row by row.
fn shape_host(logits: &[f32], params: &[f32; 8], history: &[i32]) -> Vec<f32> {
    let [temperature, top_k, top_p, min_p, repetition, presence, frequency, _] = *params;
    let top_k = top_k as i32;
    let penalized: Vec<f32> = logits
        .iter()
        .enumerate()
        .map(|(token, value)| {
            let count = history.iter().filter(|h| **h == token as i32).count();
            let mut value = *value;
            if count > 0 {
                value = if value < 0.0 {
                    value * repetition
                } else {
                    value / repetition
                };
                value = value - presence - frequency * count as f32;
            }
            value
        })
        .collect();
    if temperature == 0.0 {
        return penalized;
    }
    let tempered: Vec<f32> = penalized.iter().map(|v| v / temperature).collect();
    let mut sorted = tempered.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let topk: Vec<f32> = tempered
        .iter()
        .map(|v| {
            let greater = sorted.partition_point(|s| s > v);
            if top_k > 0 && greater >= top_k as usize {
                f32::NEG_INFINITY
            } else {
                *v
            }
        })
        .collect();
    let maximum = topk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let minp: Vec<f32> = topk
        .iter()
        .map(|v| {
            if min_p > 0.0 && (v - maximum).exp() < min_p {
                f32::NEG_INFINITY
            } else {
                *v
            }
        })
        .collect();
    if top_p >= 1.0 {
        return minp;
    }
    let shifted: Vec<f64> = minp
        .iter()
        .map(|v| f64::from((v - maximum).exp()))
        .collect();
    let total: f64 = shifted.iter().sum();
    let mut order: Vec<usize> = (0..minp.len()).collect();
    order.sort_by(|a, b| minp[*b].partial_cmp(&minp[*a]).unwrap().then(a.cmp(b)));
    let mut out = minp.clone();
    let mut preceding = 0.0;
    for token in order {
        if preceding / total >= f64::from(top_p) {
            out[token] = f32::NEG_INFINITY;
        }
        preceding += shifted[token];
    }
    out
}

#[test]
fn cuda_shape_rows_match_portable_semantics() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(23);
    let (v, hn) = (3000usize, 16usize);
    let rows: Vec<[f32; 8]> = vec![
        [0.0, 0.0, 1.0, 0.0, 1.3, 0.2, 0.1, 0.0], // greedy: penalties only
        [0.7, 40.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0], // top-k
        [1.0, 0.0, 0.9, 0.0, 1.1, 0.0, 0.05, 0.0], // top-p
        [0.8, 0.0, 1.0, 0.05, 1.0, 0.0, 0.0, 0.0], // min-p
        [0.6, 64.0, 0.8, 0.02, 1.2, 0.3, 0.1, 0.0], // everything
    ];
    let sx = rows.len();
    let mut logits: Vec<f32> = (0..sx * v).map(|_| rng.uniform(-6.0, 6.0)).collect();
    // Ties at the top-k boundary region.
    for row in 0..sx {
        for token in [5usize, 6, 7, 2999] {
            logits[row * v + token] = 5.5;
        }
    }
    let history: Vec<i32> = (0..sx * hn)
        .map(|i| {
            if i % 7 == 0 {
                -1
            } else {
                (rng.next() % v as u32) as i32
            }
        })
        .collect();
    let params_tensor = f32_tensor(&device, &[sx as u64, 8], &rows.concat());
    let history_tensor = i32_tensor(&device, &[sx as u64, hn as u64], &history);
    // Unconstrained rows: their empty masks are never read.
    let mask_tensor = u32_tensor(
        &device,
        &[sx as u64, v.div_ceil(32) as u64],
        &vec![0; sx * v.div_ceil(32)],
    );
    let constrained_tensor = i32_tensor(&device, &[sx as u64], &vec![0; sx]);
    for parts in [32u64, 64, 128] {
        for width in [256u64, 512] {
            // Shaped in place: every configuration shapes fresh logits.
            let mut shaped = f32_tensor(&device, &[sx as u64, v as u64], &logits);
            declared::prepared(
                &device,
                &shape_rows::native_entry(),
                &NativeSpecialization::new()
                    .with_static("V", v as u64)
                    .with_static("Hn", hn as u64)
                    .with_param("PARTS", parts)
                    .with_param("WIDTH", width),
            )
            .unwrap()
            .call(&charges, shape_rows::Args {
                logits: &mut shaped,
                mask: &mask_tensor,
                constrained: &constrained_tensor,
                params: &params_tensor,
                history: &history_tensor,
            })
            .unwrap();
            let actual = read_f32(&shaped);
            for (row, params) in rows.iter().enumerate() {
                let expected = shape_host(
                    &logits[row * v..(row + 1) * v],
                    params,
                    &history[row * hn..(row + 1) * hn],
                );
                for token in 0..v {
                    let (a, e) = (actual[row * v + token], expected[token]);
                    assert!(
                        a.to_bits() == e.to_bits(),
                        "row {row} token {token} PARTS={parts} WIDTH={width}: {a} vs {e}"
                    );
                }
            }
        }
    }
}

/// `BLOCKS == 2` declares the single-stream int8 GEMM layout bound
/// (`INT8_LAYOUT`), so `projection dense for cuda` admits it only for unpaired
/// (`SERVED == 1`) projections: `short_conv_project` (segmented with a paired
/// `(b_weight, x_weight)` segment) rejects `BLOCKS = 2` and runs `BLOCKS = 1`
/// cleanly at `M = 128`, while `project_rows` (`SERVED == 1`) still admits
/// `BLOCKS = 2`.
#[test]
fn short_conv_project_int8_blocks_admission() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let format = Format::rounded(magnitude_ggml::Encoding::Q8_0);
    let (h, ch, rows) = (256usize, 256usize, 128usize);
    let sc = Mapped::new(
        short_conv_project::native_entry_with(short_conv_project::Elements {
            NW: Element::bf16(),
            BW: format.resident(),
            CW: format.resident(),
            XW: format.resident(),
            A: Element::bf16(),
        }),
        move |_: &Device, blocks: u64| {
            NativeSpecialization::new()
                .with_static("H", h as u64)
                .with_static("CH", ch as u64)
                .with_static("BS", 0)
                .with_static("CS", 0)
                .with_static("XS", 0)
                .with_param("INT8", 1)
                .with_launch_param(DENSE_PAIR_GEMM, "BLOCKS", blocks)
        },
    );
    assert!(sc.admits(&device, 1), "short_conv_project must admit INT8=1 BLOCKS=1");
    assert!(
        !sc.admits(&device, 2),
        "short_conv_project has a paired segment (SERVED == 2) and must reject BLOCKS=2"
    );

    let single = Mapped::new(
        project_rows::native_entry_with(project_rows::Elements {
            A: Element::bf16(),
            W: format.resident(),
            Y: Element::f32(),
        }),
        move |_: &Device, blocks: u64| {
            NativeSpecialization::new()
                .with_static("G", 1)
                .with_static("K", h as u64)
                .with_static("N", ch as u64)
                .with_static("WS", 0)
                .with_static("RHT", 0)
                .with_param("INT8", 1)
                .with_launch_param(DENSE_PAIR_GEMM, "BLOCKS", blocks)
        },
    );
    assert!(single.admits(&device, 2), "unpaired single projection must still admit INT8=1 BLOCKS=2");

    let mut rng = Rng(42);
    let (bw, _) = timing_weight(&charges, format, false, [ch as u64, h as u64], &mut rng);
    let (cw, _) = timing_weight(&charges, format, false, [ch as u64, h as u64], &mut rng);
    let (xw, _) = timing_weight(&charges, format, false, [ch as u64, h as u64], &mut rng);
    let residual = f32_tensor(
        &device,
        &[rows as u64, h as u64],
        &(0..rows * h).map(|_| rng.uniform(-1.0, 1.0)).collect::<Vec<_>>(),
    );
    let norm = bf16_tensor(
        &device,
        &[h as u64],
        &(0..h).map(|_| bf16_round(rng.uniform(0.5, 1.5))).collect::<Vec<_>>(),
    );
    let absent = f32_tensor(&device, &[0], &[]);
    let out = sc
        .kernel(&device, 1)
        .call(
            &charges,
            short_conv_project::Args {
                residual: &residual,
                norm: &norm,
                b_weight: &bw,
                c_weight: &cw,
                x_weight: &xw,
                eps: 1e-5,
                b_scale: &absent,
                c_scale: &absent,
                x_scale: &absent,
            },
        )
        .unwrap()
        .value;
    let values = read_f32(&out);
    assert_eq!(values.len(), rows * 2 * ch);
    assert!(values.iter().all(|v| v.is_finite()), "non-finite output from short_conv_project");
}

/// CUDA segmented GEMV with a mixed paired segment (`B = IQ3_XXS, X = Q8_0`)
/// alongside an unpaired segment reusing the same grid (`C = IQ3_XXS`):
/// `segments_use_op_points` must select raw `PointsOf` + `stage_points` for the
/// entire block so both `(B, X)` (in `gemv_mma_group`) and `C` (in
/// `gemv_entries_group`) read initialized `block_points` and match the host.
#[test]
fn cuda_short_conv_project_mixed_bx_reusing_iq3_matches_host() {
    use magnitude_ggml::Encoding;
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let iq3 = Format::rounded(Encoding::Iq3Xxs);
    let q8 = Format::Q8;
    let (h, ch) = (512usize, 128usize);
    let mut rng = Rng(83);
    let bw = weight(&device, iq3, ch, h, &mut rng);
    let xw = weight(&device, q8, ch, h, &mut rng);
    let cw = weight(&device, iq3, ch, h, &mut rng);
    let norm_vals: Vec<f32> = (0..h).map(|_| bf16_round(rng.uniform(0.5, 1.5))).collect();
    let norm = bf16_tensor(&device, &[h as u64], &norm_vals);
    let absent = f32_tensor(&device, &[0], &[]);
    let entry = short_conv_project::native_entry_with(short_conv_project::Elements {
        NW: Element::bf16(),
        BW: iq3.resident(),
        CW: iq3.resident(),
        XW: q8.resident(),
        A: Element::bf16(),
    });
    let spec = declared::declared(
        &device,
        &entry,
        |dim| match dim {
            "H" => h as u64,
            "CH" => ch as u64,
            "BS" | "CS" | "XS" => 0,
            other => panic!("unexpected static {other}"),
        },
        &[("INT8", 0), ("K64", 0), ("OPERAND", 0), ("GEMM_SPLIT", 1)],
    )
    .unwrap();
    let kernel = declared::prepared(&device, &entry, &spec).unwrap();
    let mapping = Mapping {
        int8: 0,
        k64: 0,
        ksplit: 1,
        staging: 0,
        residency: 0,
        split: 1,
        rotate: 0,
    };
    for rows in [8usize, 16] {
        let residual_vals: Vec<f32> = (0..rows * h).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let residual = f32_tensor(&device, &[rows as u64, h as u64], &residual_vals);
        let (normed, flips) = normalized(&residual_vals, &norm_vals, rows, h);
        let (xb, ob) = operand_rows(&normed, h, mapping, Some(iq3));
        let (xx, ox) = operand_rows(&normed, h, mapping, Some(q8));
        let (b_vals, b_sums) = project_with_slack(&xb, &sum_slack(&flips, &ob), &bw, rows, ch, h, mapping);
        let (x_vals, x_sums) = project_with_slack(&xx, &sum_slack(&flips, &ox), &xw, rows, ch, h, mapping);
        let (c_vals, c_sums) = project_with_slack(&xb, &sum_slack(&flips, &ob), &cw, rows, ch, h, mapping);
        let out = kernel
            .call(
                &charges,
                short_conv_project::Args {
                    residual: &residual,
                    norm: &norm,
                    b_weight: &bw.tensor,
                    c_weight: &cw.tensor,
                    x_weight: &xw.tensor,
                    eps: EPSILON,
                    b_scale: &absent,
                    c_scale: &absent,
                    x_scale: &absent,
                },
            )
            .unwrap()
            .value;
        let actual = read_f32(&out);
        let mut expected = vec![0.0f64; rows * 2 * ch];
        let mut tol = vec![0.0f64; rows * 2 * ch];
        for r in 0..rows {
            for j in 0..ch {
                let idx = r * ch + j;
                let prod = b_vals[idx] * x_vals[idx];
                let prod_err = b_vals[idx].abs() * x_sums[idx]
                    + x_vals[idx].abs() * b_sums[idx]
                    + b_sums[idx] * x_sums[idx]
                    + 1e-5 * prod.abs()
                    + 1e-5;
                expected[r * 2 * ch + j] = prod;
                tol[r * 2 * ch + j] = prod_err;
                expected[r * 2 * ch + ch + j] = c_vals[idx];
                tol[r * 2 * ch + ch + j] = c_sums[idx] + 1e-5 * c_vals[idx].abs() + 1e-5;
            }
        }
        assert_within(
            &format!("cuda mixed short_conv_project B=IQ3 X=Q8 C=IQ3 M={rows}"),
            &actual,
            &expected,
            &tol,
        );
    }
}

/// CUDA mixed paired `dense_expand` (`IQ3_XXS` + `Q8_0` in both orders):
/// `gemv_group` falls back to `gemv_mma_group` because only one weight is
/// `GemvEntries`, so staging must populate raw `block_points` (matching
/// `gemv_uses_entries`) rather than `op_block_points`.
#[test]
fn cuda_mixed_paired_iq3_and_q8_matches_the_host() {
    use magnitude_ggml::Encoding;
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let iq3 = Format::rounded(Encoding::Iq3Xxs);
    let q8 = Format::Q8;
    let (h, f) = (512usize, 256usize);
    let mapping = Mapping {
        int8: 0,
        k64: 0,
        ksplit: 1,
        staging: 0,
        residency: 0,
        split: 1,
        rotate: 0,
    };
    for (gate_fmt, up_fmt) in [(iq3, q8), (q8, iq3)] {
        let mut rng = Rng(411);
        let gate = weight(&device, gate_fmt, f, h, &mut rng);
        let up = weight(&device, up_fmt, f, h, &mut rng);
        let entry = dense_expand::native_entry_with(dense_expand::Elements {
            NW: Element::f32(),
            GW: gate_fmt.resident(),
            UW: up_fmt.resident(),
            A: Element::bf16(),
        });
        let spec = declared::declared(
            &device,
            &entry,
            |dim| match dim {
                "H" | "NM" => h as u64,
                "F" => f as u64,
                "PT" => 1,
                "GS" | "US" | "LB" | "RHT" => 0,
                other => panic!("unexpected static {other}"),
            },
            &[("INT8", 0), ("K64", 0), ("OPERAND", 0)],
        )
        .unwrap();
        let kernel = declared::prepared(&device, &entry, &spec).unwrap();
        for o in [1usize, 8, 16] {
            let case = DenseCase::new(o, h, f, &mut rng);
            let residual = f32_tensor(&device, &[case.m as u64, h as u64], &case.residual);
            let norm = f32_tensor(&device, &[h as u64], &case.norm);
            let out_rows = i32_tensor(&device, &[o as u64], &case.out_rows);
            let (expected, tolerance) = case.expand(&gate, &up, None, mapping);
            let product = kernel
                .call(
                    &charges,
                    dense_expand::Args {
                        residual: &residual,
                        norm: &norm,
                        gate_weight: &gate.tensor,
                        up_weight: &up.tensor,
                        out_rows: &out_rows,
                        eps: EPSILON,
                        activation: 0,
                        glu_limit: &i32_tensor(&device, &[0, 0], &[]),
                        gate_scale: &f32_tensor(&device, &[0], &[]),
                        up_scale: &f32_tensor(&device, &[0], &[]),
                        gate_bound: &f32_tensor(&device, &[0], &[]),
                        up_bound: &f32_tensor(&device, &[0], &[]),
                        rht: &i32_tensor(&device, &[0, 0], &[]),
                    },
                )
                .unwrap()
                .value;
            assert_within(
                &format!("cuda mixed paired dense_expand ({gate_fmt:?}, {up_fmt:?}) O={o}"),
                &read_bf16(&product),
                &expected,
                &tolerance,
            );
        }
    }
}

/// The types the `dense_output` shape timings cover: every decode-axis class
/// (direct, k-quant, table, float, grid and odd widths), and the grid
/// formats again over uniform weights (every code 0, so every lookup reads
/// one table entry; `true`). `CUDA_TIMING_TYPES` (representation names,
/// comma-separated, such as `q4k,iq1s`) narrows them to those types.
fn timed_types() -> Vec<(Format, bool)> {
    use magnitude_ggml::Encoding;
    let random = [
        Encoding::Q4_0,
        Encoding::Q4_1,
        Encoding::Q8_0,
        Encoding::Q2K,
        Encoding::Q3K,
        Encoding::Q4K,
        Encoding::Q6K,
        Encoding::Iq4Nl,
        Encoding::Iq4Xs,
        Encoding::Mxfp4,
        Encoding::Iq1S,
        Encoding::Iq1M,
        Encoding::Iq2Xxs,
        Encoding::Iq2Xs,
        Encoding::Iq2S,
        Encoding::Iq3Xxs,
        Encoding::Iq3S,
        Encoding::Q1_0,
        Encoding::Q2_0,
        Encoding::Tq2_0,
    ]
    .map(Format::rounded)
    .into_iter()
    .chain([Format::F8_E4M3])
    .map(|format| (format, false));
    let uniform = [Encoding::Iq1S, Encoding::Iq2Xxs, Encoding::Iq3Xxs].map(|encoding| (Format::rounded(encoding), true));
    let only = std::env::var("CUDA_TIMING_TYPES").ok();
    random
        .chain(uniform)
        .filter(|(format, _)| only.as_deref().is_none_or(|only| only.split(',').any(|name| name == format.name())))
        .collect()
}

/// A timing weight of `format` and `shape` on `device` (random codes, or
/// every code 0 where `uniform`) and its resident bytes: the weight's bytes
/// alone, as its host values (an interpreted decode of 50M values) are no
/// part of a timing.
fn timing_weight(charges: &seismic::Charges, format: Format, uniform: bool, shape: [u64; 2], rng: &mut Rng) -> (Tensor, Vec<u8>) {
    let external = format.external(rng, &shape, 2.0 / (shape[1] as f32).sqrt());
    let external = if uniform { vec![0; external.len()] } else { external };
    let bytes = format.resident().repack_host(format.source(), &shape, &external).unwrap();
    (Tensor::from_host(charges, format.resident(), &shape, &bytes).unwrap(), bytes)
}

/// `dense_output` at Qwen3.5-9B's feed-forward down shape (H 4096, F 12288)
/// over the types of every decode-axis class (direct, k-quant, table,
/// float, grid and odd widths), at a decode row and a 512-row prefill
/// chunk: every configuration the declaration admits at the row count, each
/// the median device time of a call over 7 samples, reported as the
/// default's and the fastest admitted one's time and the weight's resident
/// bytes per second. The grid formats are timed again over uniform weights
/// (every code 0, so every lookup reads one table entry): what time their
/// lookups take. A shape timing for before/after comparisons of the
/// decoders and forms; `CUDA_TIMING_TYPES` narrows it to some types and
/// `CUDA_TIMING_ROWS` to some row counts.
#[test]
#[ignore = "timing at shape"]
fn dense_output_timing_at_shape() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let (h, f) = (4096usize, 12288usize);
    // `CUDA_TIMING_ROWS` (comma-separated, such as `1`) times only those
    // row counts.
    let row_counts: Vec<usize> = std::env::var("CUDA_TIMING_ROWS")
        .map(|rows| rows.split(',').map(|count| count.parse().expect("CUDA_TIMING_ROWS names row counts")).collect())
        .unwrap_or_else(|_| vec![1, 512]);
    let mut rng = Rng(97);
    for (format, uniform) in timed_types() {
        let (down_weight, bytes) = timing_weight(&charges, format, uniform, [h as u64, f as u64], &mut rng);
        let elements = || dense_output::Elements { DW: format.resident(), A: Element::bf16() };
        let statics = NativeSpecialization::new().with_static("H", h as u64).with_static("F", f as u64).with_static("DS", 0);
        for &rows in &row_counts {
            let product: Vec<f32> = (0..rows * f).map(|_| bf16_round(rng.uniform(-1.0, 1.0))).collect();
            let residual: Vec<f32> = (0..rows * h).map(|_| rng.uniform(-2.0, 2.0)).collect();
            let product = bf16_tensor(&device, &[rows as u64, f as u64], &product);
            let residual = f32_tensor(&device, &[rows as u64, h as u64], &residual);
            let inject = f32_tensor(&device, &[rows as u64, 0], &[]);
            let out_rows = i32_tensor(&device, &[rows as u64], &(0..rows as i32).collect::<Vec<_>>());
            let absent = f32_tensor(&device, &[0], &[]);
            let point = seismic::TuningPoint {
                label: format!("m{rows}"),
                weight: 1.0,
                class: None,
                cost: 1.0,
                workload: seismic::WorkloadRotation::All,
                rotation: vec![dense_output::Args {
                    residual: &residual,
                    inject: &inject,
                    product: &product,
                    down_weight: &down_weight,
                    out_rows: &out_rows,
                    down_scale: &absent,
                    down_bound: &absent,
                }],
                initialize: None,
                written: Default::default(),
            };
            let result = dense_output::native_tune_with(
                &charges,
                elements(),
                &statics,
                vec![point],
                seismic::NumericalRequirement::FidelityMargin {
                    margin_bits: seismic::MARGIN_BITS,
                    activation: Some(seismic::DType::BF16),
                    weight_noise: None,
                },
                seismic::Strategy::Survey(seismic::SurveyPlan {
                    samples: 7,
                    min_sample_seconds: 0.02,
                    domains: Default::default(),
                }),
            )
            .unwrap();
            // A record's time where the requirement admits it (its median),
            // and the least and greatest of its samples. The survey visits
            // the default first.
            let admitted = |record: &seismic::ConfigurationRecord| match &record.outcome {
                seismic::Outcome::Measured { points, .. } if result.admitted(record).is_ok() => {
                    let point = &points[0];
                    let least = point.samples.iter().copied().fold(f64::INFINITY, f64::min);
                    let greatest = point.samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    Some((point.median_seconds, least, greatest))
                }
                _ => None,
            };
            let report = |(seconds, least, greatest): (f64, f64, f64)| {
                format!(
                    "{:.1} us [{:.1}..{:.1}], {:.0} G values/s, {:.0} GB/s",
                    1e6 * seconds,
                    1e6 * least,
                    1e6 * greatest,
                    (h * f) as f64 / seconds / 1e9,
                    bytes.len() as f64 / seconds / 1e9
                )
            };
            let default = admitted(&result.configurations[0]).expect("the default configuration is measured and admitted");
            // The fastest admitted configuration, of those `within` holds.
            let fastest = |within: &dyn Fn(&seismic::Configuration) -> bool| {
                result
                    .configurations
                    .iter()
                    .filter(|record| within(&record.configuration))
                    .filter_map(|record| admitted(record).map(|time| (time, &record.configuration)))
                    .min_by(|a, b| a.0 .0.total_cmp(&b.0 .0))
            };
            let (best, chosen) = fastest(&|_| true).unwrap();
            eprintln!(
                "timing Cuda dense_output {format:?}{} H {h} F {f} M {rows}: default {}; best {} at {:?} {:?}",
                if uniform { " uniform" } else { "" },
                report(default),
                report(best),
                chosen.params,
                chosen.launches.iter().filter(|launch| !launch.is_empty()).collect::<Vec<_>>()
            );
            // The fastest of each INT8 choice, where the declaration offers
            // both: how far the form the survey did not choose is behind.
            for int8 in [0, 1] {
                let int8_is = |configuration: &seismic::Configuration| {
                    configuration.params.get("INT8").is_some_and(|value| *value == int8)
                };
                if let Some((time, _)) = fastest(&int8_is) {
                    eprintln!("timing Cuda dense_output {format:?} M {rows} INT8 {int8}: best {}", report(time));
                }
            }
            // The int8 GEMM's fastest at each of its blocks an SM, where the
            // declaration admits more than one (`BLOCKS`).
            for blocks in [1, 2] {
                let at = |configuration: &seismic::Configuration| {
                    configuration.params.get("INT8").is_some_and(|value| *value == 1)
                        && configuration.launches.iter().any(|launch| launch.get("BLOCKS") == Some(&blocks))
                };
                if let Some((time, _)) = fastest(&at) {
                    eprintln!("timing Cuda dense_output {format:?} M {rows} INT8 1 BLOCKS {blocks}: best {}", report(time));
                }
            }
        }
    }
}

/// `dense_output`'s int8 GEMM at the shape of
/// `dense_output_timing_at_shape` and 512 rows, at the declared defaults
/// but INT8 1, at each BLOCKS the declaration admits for the type, with no
/// search: the median and least device time of a call (15 samples of 200
/// calls) and the registers and local bytes a thread of its GEMM launch.
/// A before/after check of the int8 GEMM's loop; `CUDA_TIMING_TYPES` names
/// the types.
#[test]
#[ignore = "timing at shape"]
fn dense_output_int8_gemm_at_shape() {
    use seismic::measure::{Pending, Work};
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let (h, f, rows) = (4096usize, 12288usize, 512usize);
    let mut rng = Rng(97);
    for (format, _) in timed_types().into_iter().filter(|(_, uniform)| !uniform) {
        let (down_weight, _) = timing_weight(&charges, format, false, [h as u64, f as u64], &mut rng);
        let output = Mapped::new(
            dense_output::native_entry_with(dense_output::Elements { DW: format.resident(), A: Element::bf16() }),
            move |_: &Device, blocks: u64| {
                NativeSpecialization::new()
                    .with_static("H", h as u64)
                    .with_static("SN", 1)
                    .with_static("IN", 0)
                    .with_static("F", f as u64)
                    .with_static("DS", 0)
                    .with_param("INT8", 1)
                    .with_launch_param(DENSE_PAIR_GEMM, "BLOCKS", blocks)
            },
        );
        let product: Vec<f32> = (0..rows * f).map(|_| bf16_round(rng.uniform(-1.0, 1.0))).collect();
        let residual: Vec<f32> = (0..rows * h).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let product = bf16_tensor(&device, &[rows as u64, f as u64], &product);
        let residual = f32_tensor(&device, &[rows as u64, h as u64], &residual);
        let inject = f32_tensor(&device, &[rows as u64, 0], &[]);
        let out_rows = i32_tensor(&device, &[rows as u64], &(0..rows as i32).collect::<Vec<_>>());
        let absent = f32_tensor(&device, &[0], &[]);
        for blocks in [1, 2].into_iter().filter(|&blocks| output.admits(&device, blocks)) {
            let kernel = output.kernel(&device, blocks);
            // CUDA reports each function attribute of every formed launch.
            let programs = kernel.launch_programs();
            let statistic = |name: &str| {
                let program = programs[DENSE_PAIR_GEMM].as_ref().expect("the GEMM launch is formed at 512 rows");
                let statistic = program.statistics.iter().find(|statistic| statistic.name == name);
                match statistic.map(|statistic| statistic.value) {
                    Some(seismic::StatisticValue::Uint(value)) => value,
                    other => panic!("CUDA reports `{name}` of a formed launch as a count, not {other:?}"),
                }
            };
            let point = kernel
                .point(&charges, vec![dense_output::Args {
                    residual: &residual,
                    inject: &inject,
                    product: &product,
                    down_weight: &down_weight,
                    out_rows: &out_rows,
                    down_scale: &absent,
                    down_bound: &absent,
                }])
                .unwrap();
            const CALLS: usize = 200;
            point.submit(CALLS).unwrap().wait().unwrap();
            let mut seconds = (0..15)
                .map(|_| point.submit(CALLS).unwrap().seconds().unwrap() / CALLS as f64)
                .collect::<Vec<_>>();
            seconds.sort_by(f64::total_cmp);
            eprintln!(
                "int8 gemm {format:?} M {rows} BLOCKS {blocks}: {:.1} us (least {:.1}), registers {}, local bytes {}",
                1e6 * seconds[7],
                1e6 * seconds[0],
                statistic("registers"),
                statistic("local bytes")
            );
        }
    }
}

/// Verifies production qualification and admission (`dense_output::native_tune_with`)
/// for CUDA `K64` (`[0, 1]`) on `q3k` (`form(W, INT8_LOCAL) == 1 && !W::BIAS`),
/// plus mixed segmented `gated_delta_project` (`QW=q3k`, `GW=q4k`, `AW=bf16`,
/// `BW=bf16`) parity when `K64=1` folds `q3k` while `q4k` consumes per-half
/// `(d_64, d_64 * sum_q_h)` and `bf16` consumes `stage_row_s8_and_act`.
#[test]
fn cuda_dense_k64_fold_q3k_qualification_and_mixed_segmented_parity() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(6401);
    let (h, f, rows) = (256usize, 256usize, 70usize);
    let q3k = Format::rounded(magnitude_ggml::Encoding::Q3K);
    let down = weight(&device, q3k, h, f, &mut rng);
    let product_vals: Vec<f32> = (0..rows * f)
        .map(|i| {
            let col = i % f;
            let base = bf16_round(rng.uniform(-1.0, 1.0));
            match col % 64 {
                0..=31 => base,
                32 => 64.0,
                33 => -64.0,
                _ => 0.0,
            }
        })
        .collect();
    let product = bf16_tensor(&device, &[rows as u64, f as u64], &product_vals);
    let residual = f32_tensor(&device, &[rows as u64, h as u64], &vec![0.0f32; rows * h]);
    let inject = f32_tensor(&device, &[rows as u64, 0], &[]);
    let out_rows = i32_tensor(&device, &[rows as u64], &(0..rows as i32).collect::<Vec<_>>());
    let absent = f32_tensor(&device, &[0], &[]);
    let configuration = NativeSpecialization::new()
        .with_static("H", h as u64)
        .with_static("SN", 1)
        .with_static("IN", 0)
        .with_static("F", f as u64)
        .with_static("DS", 0)
        .with_param("OPERAND", 0)
        .with_param("SPLIT", 1)
        .with_launch_param(DENSE_PAIR_GEMM, "ROTATE", 2)
        .with_launch_param(DENSE_PAIR_GEMM, "BLOCKS", 1);
    let q3k_requirement = seismic::NumericalRequirement::FidelityMargin {
        margin_bits: seismic::MARGIN_BITS,
        activation: Some(seismic::DType::BF16),
        weight_noise: seismic_lang::registry::representation_info(
            seismic_lang::registry::representation("q3k").expect("q3k representation"),
        )
        .relative_rounding_noise(),
    };
    let qualify = |label: &str, requirement: seismic::NumericalRequirement| -> seismic::TuningResult {
        dense_output::native_tune_with(
            &charges,
            dense_output::Elements {
                DW: q3k.resident(),
                A: Element::bf16(),
            },
            &configuration,
            vec![seismic::TuningPoint {
                label: label.into(),
                weight: 1.0,
                class: None,
                cost: 1.0,
                workload: seismic::WorkloadRotation::All,
                rotation: vec![dense_output::Args {
                    residual: &residual,
                    inject: &inject,
                    product: &product,
                    down_weight: &down.tensor,
                    out_rows: &out_rows,
                    down_scale: &absent,
                    down_bound: &absent,
                }],
                initialize: None,
                written: Default::default(),
            }],
            requirement,
            seismic::Strategy::Search(seismic::SearchPlan {
                allowance: std::time::Duration::from_secs(30),
                settings: seismic::SearchSettings { error_rate: 0.05 },
                min_sample_seconds: 0.0001,
                start: Vec::new(),
            }),
        )
        .unwrap()
    };
    fn outcome_for(result: &seismic::TuningResult, int8: u64, k64: u64) -> &seismic::Outcome {
        &result
            .configurations
            .iter()
            .find(|r| {
                r.configuration.params.get("INT8") == Some(&int8)
                    && r.configuration.params.get("K64") == Some(&k64)
            })
            .unwrap_or_else(|| panic!("missing configuration (INT8={int8}, K64={k64})"))
            .outcome
    }

    // 1. Production q3k requirement admits both K64=0 and K64=1.
    let q3k_res = qualify("q3k_admitted", q3k_requirement);
    assert!(
        matches!(outcome_for(&q3k_res, 1, 0), seismic::Outcome::Measured { .. }),
        "q3k requirement must admit K64=0, got {:?}",
        outcome_for(&q3k_res, 1, 0)
    );
    assert!(
        matches!(outcome_for(&q3k_res, 1, 1), seismic::Outcome::Measured { .. }),
        "q3k requirement must admit K64=1, got {:?}",
        outcome_for(&q3k_res, 1, 1)
    );

    // 2. Stricter fidelity margin (3.5 bits at BF16 floor) rejects K64=1 via
    // Validation while admitting K64=0 (32-wide INT8 retention) and never
    // serving K64=1.
    let strict_req = seismic::NumericalRequirement::FidelityMargin {
        margin_bits: 3.5,
        activation: Some(seismic::DType::BF16),
        weight_noise: None,
    };
    let strict_res = qualify("strict_bf16_floor", strict_req);
    assert!(
        matches!(outcome_for(&strict_res, 1, 0), seismic::Outcome::Measured { .. }),
        "strict BF16-floor requirement must admit K64=0, got {:?}",
        outcome_for(&strict_res, 1, 0)
    );
    assert!(
        matches!(
            outcome_for(&strict_res, 1, 1),
            seismic::Outcome::Excluded(seismic::Exclusion::Validation { .. })
        ),
        "strict BF16-floor requirement must reject K64=1 via Validation, got {:?}",
        outcome_for(&strict_res, 1, 1)
    );
    assert_eq!(
        strict_res.overall.params.get("K64").copied(),
        Some(0),
        "production qualification must never select rejected K64=1 (selected {:?})",
        strict_res.overall.params
    );

    // 3. Mixed segmented gated_delta_project (QW=iq4xs, GW=q4k, AW=bf16, BW=bf16):
    // K64=1 folds iq4xs while q4k consumes per-half (d_64, d_64 * sum_q_h) and
    // bf16 consumes stage_row_s8_and_act<..., GROUP64=true>.
    let (nk, nv, w) = (2usize, 4usize, 32usize);
    let qkv_rows = (2 * nk + nv) * w;
    let z_rows = nv * w;
    let qkv_w = weight(&device, q3k, qkv_rows, h, &mut rng);
    let gate_w = weight(&device, Format::Q4K, z_rows, h, &mut rng);
    let alpha_w = bf16_tensor(
        &device,
        &[nv as u64, h as u64],
        &(0..nv * h).map(|_| bf16_round(rng.uniform(-0.5, 0.5))).collect::<Vec<_>>(),
    );
    let beta_w = f32_tensor(
        &device,
        &[nv as u64, h as u64],
        &(0..nv * h).map(|_| rng.uniform(-0.5, 0.5)).collect::<Vec<_>>(),
    );
    let hidden = f32_tensor(
        &device,
        &[rows as u64, h as u64],
        &(0..rows * h).map(|_| rng.uniform(-1.5, 1.5)).collect::<Vec<_>>(),
    );
    let norm = f32_tensor(
        &device,
        &[h as u64],
        &(0..h).map(|_| rng.uniform(0.5, 1.5)).collect::<Vec<_>>(),
    );
    let entry = gated_delta_project::native_entry_with(gated_delta_project::Elements {
        NW: Element::f32(),
        QW: q3k.resident(),
        GW: Format::Q4K.resident(),
        AW: Element::bf16(),
        BW: Element::f32(),
        A: Element::bf16(),
    });
    let run_gd = |int8: u64, k64: u64| -> Vec<f32> {
        let spec = declared::declared(
            &device,
            &entry,
            |dim| match dim {
                "H" => h as u64,
                "NK" => nk as u64,
                "NV" => nv as u64,
                "W" => w as u64,
                "NM" => h as u64,
                "PT" => 1,
                "QS" | "ZS" | "RHT" | "RHT_MASK" => 0,
                other => panic!("unexpected static {other}"),
            },
            &[("INT8", int8), ("K64", k64), ("OPERAND", 0), ("GEMM_SPLIT", 1)],
        )
        .unwrap();
        assert_eq!(spec.param("INT8"), Some(int8), "expected INT8={int8}");
        assert_eq!(spec.param("K64"), Some(k64), "expected K64={k64}");
        let no_rht = i32_tensor(&device, &[0, 0, 0], &[]);
        let out = declared::prepared(&device, &entry, &spec)
            .unwrap()
            .call(
                &charges,
                gated_delta_project::Args {
                    hidden: &hidden,
                    input_norm: &norm,
                    qkv_weight: &qkv_w.tensor,
                    gate_weight: &gate_w.tensor,
                    alpha_weight: &alpha_w,
                    beta_weight: &beta_w,
                    qkv_scale: &absent,
                    gate_scale: &absent,
                    qkv_bound: &absent,
                    gate_bound: &absent,
                    rht: &no_rht,
                    epsilon: 1e-6,
                },
            )
            .unwrap()
            .value;
        read_bf16(&out)
    };
    let gd_ref = run_gd(0, 0);
    let gd_k64 = run_gd(1, 1);
    let total_cols = qkv_rows + z_rows + 2 * nv;
    assert_eq!(gd_ref.len(), rows * total_cols);
    assert_eq!(gd_k64.len(), rows * total_cols);
    let segments = [
        ("qkv (q3k K64)", 0usize, qkv_rows, 0.02f64),
        ("gate (q4k per-half)", qkv_rows, qkv_rows + z_rows, 0.02f64),
        ("alpha (bf16 dense S8)", qkv_rows + z_rows, qkv_rows + z_rows + nv, 0.02f64),
        ("beta (f32 non-S8)", qkv_rows + z_rows + nv, total_cols, 1e-4f64),
    ];
    for (name, c0, c1, max_rel_rms) in segments {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for row in 0..rows {
            for col in c0..c1 {
                let idx = row * total_cols + col;
                let r = gd_ref[idx];
                let c = gd_k64[idx];
                assert!(c.is_finite(), "non-finite {name} output at ({row},{col}): {c}");
                let d = (c - r) as f64;
                err_sq += d * d;
                ref_sq += (r as f64) * (r as f64);
            }
        }
        let rel_rms = (err_sq / ref_sq.max(1e-30)).sqrt();
        assert!(
            rel_rms <= max_rel_rms,
            "mixed segmented gated_delta_project {name} relative RMS {rel_rms:.6} exceeds {max_rel_rms}"
        );
    }
}

/// Regression test for BUG-053: `Ergo-DSpark-BF16` `fc.weight` (`K = 40960`,
/// `N = 8192`) in `project_rows` previously requested `102,400 + 8,192 = 110,592`
/// shared bytes at `M = 1`, exceeding RTX 5090's 101,376 B opt-in SMEM limit.
/// Verifies:
/// - `M = 1` decode launches with `shared_bytes == 0` (well under 48 KiB),
/// - `M = 1` is bit-identical to row 0 of `M = 2`,
/// - `M = 1, 2, 8` (GEMV), `M = 17` (small GEMM), and `M = 65` (large GEMM)
///   match an F64 reference within tight `rel_l2` and `max_abs` tolerances.
#[test]
fn project_rows_wide_k_40960_ergo_dspark_parity() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(53);
    let k = 40960usize;
    let n = 8192usize;

    // Build BF16 weight [N, K] with deterministic low-magnitude values so sums
    // stay well-conditioned at K = 40960 without overflow.
    let weight_f32: Vec<f32> = (0..n * k)
        .map(|i| {
            // Fast deterministic LCG-like hash rounded to BF16 to keep host setup brisk.
            let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((x >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
            bf16_round((u - 0.5) * 0.02)
        })
        .collect();
    let weight_tensor = bf16_tensor(&device, &[n as u64, k as u64], &weight_f32);
    let absent = f32_tensor(&device, &[0], &[]);

    let entry = project_rows::native_entry_with(project_rows::Elements {
        A: Element::bf16(),
        W: Element::bf16(),
        Y: Element::bf16(),
    });
    let spec = declared::declared(
        &device,
        &entry,
        |dim| match dim {
            "G" => 1,
            "K" => k as u64,
            "N" => n as u64,
            "WS" | "RHT" => 0,
            other => panic!("unexpected static {other}"),
        },
        &[],
    )
    .expect("project_rows K=40960 N=8192 specializes");
    let kernel = declared::prepared(&device, &entry, &spec)
        .expect("project_rows K=40960 N=8192 prepares");

    let max_m = 65usize;
    let src_all: Vec<f32> = (0..max_m * k)
        .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
        .collect();

    // Spot-check reference rows/columns in F64 (check all N=8192 cols for M=1,2 and sampled cols for larger M).
    let ref_row_cols = |row: usize, cols: &[usize]| -> Vec<f64> {
        let x = &src_all[row * k..(row + 1) * k];
        cols.iter()
            .map(|&col| {
                let w = &weight_f32[col * k..(col + 1) * k];
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += (x[j] as f64) * (w[j] as f64);
                }
                acc
            })
            .collect()
    };

    let mut m1_out: Option<Vec<f32>> = None;
    for m in [1usize, 2, 8, 17, 65] {
        let src_tensor = bf16_tensor(&device, &[m as u64, k as u64], &src_all[..m * k]);
        let trace = device
            .trace_submissions(seismic::TraceDetail::Launches)
            .expect("trace submissions");
        let out = kernel
            .call(
                &charges,
                project_rows::Args {
                    source: &src_tensor,
                    weight: &weight_tensor,
                    weight_scale: &absent,
                    weight_bound: &absent,
                    rht: &i32_tensor(&device, &[0, 0], &[]),
                },
            )
            .unwrap_or_else(|e| panic!("project_rows K={k} N={n} M={m} failed: {e}"))
            .value;
        let subs = trace.collect().expect("collect trace");
        if m == 1 {
            let mut launch_count = 0usize;
            for sub in &subs {
                for l in &sub.launches {
                    if let Some(geom) = &l.geometry {
                        launch_count += 1;
                        assert!(
                            geom.shared_bytes <= 49152,
                            "M=1 launch #{} dynamic shared_bytes {} exceeds 48 KiB",
                            l.launch,
                            geom.shared_bytes
                        );
                        assert_eq!(
                            geom.shared_bytes, 0,
                            "project_rows_gemv at K=40960 M=1 must use 0 dynamic shared bytes"
                        );
                    }
                }
            }
            assert_eq!(launch_count, 1, "expected single project_rows_gemv launch at M=1");
        }

        let got = read_bf16(&out);
        assert_eq!(got.len(), m * n);
        if m == 1 {
            m1_out = Some(got.clone());
        } else if m == 2 {
            assert_eq!(
                &got[..n],
                m1_out.as_deref().unwrap(),
                "project_rows K=40960 M=1 must be bit-identical to row 0 of M=2"
            );
        }

        let check_cols: Vec<usize> = if m <= 2 {
            (0..n).step_by(32).collect()
        } else {
            (0..n).step_by(128).collect()
        };
        let check_rows: Vec<usize> = if m <= 2 {
            (0..m).collect()
        } else {
            vec![0, m / 2, m - 1]
        };
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        for row in check_rows {
            let expected = ref_row_cols(row, &check_cols);
            for (&col, &exp) in check_cols.iter().zip(expected.iter()) {
                let actual = got[row * n + col] as f64;
                assert!(actual.is_finite(), "non-finite output at M={m} ({row},{col})");
                let diff = (actual - exp).abs();
                err_sq += diff * diff;
                ref_sq += exp * exp;
                if diff > max_abs {
                    max_abs = diff;
                }
            }
        }
        let rel_l2 = (err_sq / ref_sq.max(1e-30)).sqrt();
        assert!(
            rel_l2 < 1e-2 && max_abs < 0.05,
            "project_rows K={k} N={n} M={m} parity failed: rel_l2={rel_l2:.6}, max_abs={max_abs:.6}"
        );
    }
}

/// Regression test verifying `rms` prologue (`dense_up`) and packed biased
/// weights (`project_rows` with `q4k`) at `K = 40960` also execute cleanly at
/// `M = 1` with zero dynamic shared memory and match `M = 2` row 0 bit-for-bit.
#[test]
fn wide_k_40960_rms_and_packed_zero_smem_parity() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(530);
    let k = 40960usize;
    let n = 128usize;

    // 1. RMS prologue (`dense_up`) at H=40960, F=128: M=1 must emit stage + zero-SMEM gemv
    //    and match row 0 of M=2 bit-for-bit.
    let residual_f32: Vec<f32> = (0..2 * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let norm_f32: Vec<f32> = (0..k).map(|_| rng.uniform(0.5, 1.5)).collect();
    let up_f32: Vec<f32> = (0..n * k).map(|_| bf16_round(rng.uniform(-0.02, 0.02))).collect();
    let residual = f32_tensor(&device, &[2, k as u64], &residual_f32);
    let norm = f32_tensor(&device, &[k as u64], &norm_f32);
    let up_weight = bf16_tensor(&device, &[n as u64, k as u64], &up_f32);
    let absent = f32_tensor(&device, &[0], &[]);

    let up_entry = dense_up::native_entry_with(dense_up::Elements {
        NW: Element::f32(),
        UW: Element::bf16(),
        A: Element::bf16(),
    });
    let up_spec = declared::declared(
        &device,
        &up_entry,
        |dim| match dim {
            "H" => k as u64,
            "PT" => 1,
            "NM" => k as u64,
            "F" => n as u64,
            "US" => 0,
            other => panic!("unexpected static {other}"),
        },
        &[],
    )
    .expect("dense_up H=40960 specializes");
    let up_kernel = declared::prepared(&device, &up_entry, &up_spec).expect("dense_up prepares");

    let out_rows_1 = i32_tensor(&device, &[1], &[0]);
    let out_rows_2 = i32_tensor(&device, &[2], &[0, 1]);
    let up_m1 = read_bf16(
        &up_kernel
            .call(
                &charges,
                dense_up::Args {
                    residual: &residual,
                    norm: &norm,
                    up_weight: &up_weight,
                    out_rows: &out_rows_1,
                    eps: 1e-6,
                    activation: 0,
                    up_scale: &absent,
                },
            )
            .expect("dense_up H=40960 M=1 runs")
            .value,
    );
    let up_m2 = read_bf16(
        &up_kernel
            .call(
                &charges,
                dense_up::Args {
                    residual: &residual,
                    norm: &norm,
                    up_weight: &up_weight,
                    out_rows: &out_rows_2,
                    eps: 1e-6,
                    activation: 0,
                    up_scale: &absent,
                },
            )
            .expect("dense_up H=40960 M=2 runs")
            .value,
    );
    assert_eq!(up_m1, &up_m2[..n], "dense_up H=40960 M=1 must match row 0 of M=2");
    assert!(up_m1.iter().all(|v| v.is_finite()));

    // 2. Packed biased weight (`q4k`) in `project_rows` at K=40960, N=128: M=1 must match row 0 of M=2.
    let q4k_w = weight(&device, Format::Q4K, n, k, &mut rng);
    let src_f32: Vec<f32> = (0..2 * k).map(|_| bf16_round(rng.uniform(-0.5, 0.5))).collect();
    let src_m1 = bf16_tensor(&device, &[1, k as u64], &src_f32[..k]);
    let src_m2 = bf16_tensor(&device, &[2, k as u64], &src_f32);
    let q4k_entry = project_rows::native_entry_with(project_rows::Elements {
        A: Element::bf16(),
        W: Format::Q4K.resident(),
        Y: Element::f32(),
    });
    let q4k_spec = declared::declared(
        &device,
        &q4k_entry,
        |dim| match dim {
            "G" => 1,
            "K" => k as u64,
            "N" => n as u64,
            "WS" | "RHT" => 0,
            other => panic!("unexpected static {other}"),
        },
        &[],
    )
    .expect("project_rows q4k K=40960 specializes");
    let q4k_kernel = declared::prepared(&device, &q4k_entry, &q4k_spec).expect("q4k prepares");
    let no_rht = i32_tensor(&device, &[0, 0], &[]);
    let q4k_m1 = read_f32(
        &q4k_kernel
            .call(
                &charges,
                project_rows::Args {
                    source: &src_m1,
                    weight: &q4k_w.tensor,
                    weight_scale: &absent,
                    weight_bound: &absent,
                    rht: &no_rht,
                },
            )
            .expect("project_rows q4k K=40960 M=1 runs")
            .value,
    );
    let q4k_m2 = read_f32(
        &q4k_kernel
            .call(
                &charges,
                project_rows::Args {
                    source: &src_m2,
                    weight: &q4k_w.tensor,
                    weight_scale: &absent,
                    weight_bound: &absent,
                    rht: &no_rht,
                },
            )
            .expect("project_rows q4k K=40960 M=2 runs")
            .value,
    );
    assert_eq!(q4k_m1, &q4k_m2[..n], "project_rows q4k K=40960 M=1 must match row 0 of M=2");
    assert!(q4k_m1.iter().all(|v| v.is_finite()));
}

/// Regression for `TrellisDirect::super_word` on residual Elastic formats (`el6`/`el8`):
/// a single 16-row tile x 256-col superblock places `record_factor_place(15) == 15`
/// at `16 * ROW_BYTES - 2` (bytes 78..79 of 80 B for `el6`, 110..111 of 112 B for `el8`),
/// right at the end of the weight allocation. Staged GEMM (`M > 16`, both FP and INT8)
/// must read `S_hi`/`S_lo_rel` without reading 4 bytes past the superblock boundary and
/// must match the host model on every row including row 15.
#[test]
fn cuda_elastic_residual_super_word_boundary_gemm() {
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(613);
    for encoding in [
        magnitude_ggml::Encoding::Elastic5,
        magnitude_ggml::Encoding::Elastic6,
        magnitude_ggml::Encoding::Elastic7,
        magnitude_ggml::Encoding::Elastic8,
        magnitude_ggml::Encoding::Elastic6Legacy,
        magnitude_ggml::Encoding::Elastic8Legacy,
    ] {
        let format = Format::rounded(encoding);
        for &(n, k) in &[(16usize, 256usize), (32usize, 512usize)] {
            let w = weight(&device, format, n, k, &mut rng);
            let projection = Mapped::new(
                project_rows::native_entry_with(project_rows::Elements {
                    A: Element::bf16(),
                    W: format.resident(),
                    Y: Element::f32(),
                }),
                move |device: &Device, mapping: Mapping| {
                    let entry = project_rows::native_entry_with(project_rows::Elements {
                        A: Element::bf16(),
                        W: format.resident(),
                        Y: Element::f32(),
                    });
                    mapping.single_params_for(
                        device,
                        &entry,
                        NativeSpecialization::new()
                            .with_static("G", 1)
                            .with_static("K", k as u64)
                            .with_static("N", n as u64)
                            .with_static("WS", 0)
                            .with_static("RHT", 0),
                    )
                },
            );
            let absent = f32_tensor(&device, &[0], &[]);
            let no_rht = i32_tensor(&device, &[0, 0], &[]);
            for m in [17usize, 32usize] {
                let source_values: Vec<f32> = (0..m * k)
                    .map(|_| bf16_round(rng.uniform(-1.0, 1.0)))
                    .collect();
                let source = bf16_tensor(&device, &[m as u64, k as u64], &source_values);
                let mut ran = 0usize;
                let boundary_mappings = [
                    Mapping { ksplit: 4, int8: 0, k64: 0, rotate: 2, residency: 1, split: 1, staging: 0 },
                    Mapping { ksplit: 4, int8: 1, k64: 0, rotate: 2, residency: 1, split: 1, staging: 1 },
                ];
                for mapping in boundary_mappings {
                    if !projection.admits(&device, mapping) {
                        continue;
                    }
                    ran += 1;
                    let (x, slack) = operand_rows(&source_values, k, mapping, Some(format));
                    let (expected, sums) = project_with_slack(&x, &slack, &w, m, n, k, mapping);
                    let tolerance: Vec<f64> = expected
                        .iter()
                        .zip(&sums)
                        .map(|(&y, &d)| Float::F32.rounded_from_exact(d, y))
                        .collect();
                    let result = projection
                        .kernel(&device, mapping)
                        .call(
                            &charges,
                            project_rows::Args {
                                source: &source,
                                weight: &w.tensor,
                                weight_scale: &absent,
                                weight_bound: &absent,
                                rht: &no_rht,
                            },
                        )
                        .unwrap()
                        .value;
                    assert_within(
                        &format!("elastic boundary {format:?} N={n} K={k} M={m} {mapping:?}"),
                        &read_f32(&result),
                        &expected,
                        &tolerance,
                    );
                }
                assert!(ran > 0, "elastic boundary {format:?} N={n} K={k} M={m} admitted 0 mappings");
            }
        }
    }
}

/// Regression for deduplicated IQ2/IQ3/IQ1 SMEM table reserves, `records_block_tables`,
/// and `SegmentsPointReaders` at Muse-Glimmer's `H = 6656` width:
/// - `dense_expand` (`(IQ3_XXS, IQ3_XXS)`, `(IQ2_XS, IQ2_XS)`, mixed `(IQ1_M, Q3_K)`)
/// - `attention_project` (`(IQ3_XXS, IQ3_XXS, IQ3_XXS)`, `(IQ2_XS, IQ2_XS, IQ2_XS)`)
///
/// M=1 (`shared_row`) must run without trapping and match row 0 of M=2 bit-for-bit.
#[test]
fn cuda_iq2_iq3_deduplicated_shared_row_and_records_tables() {
    use magnitude_ggml::Encoding;
    let Some(device) = cuda() else { return };
    let charges = seismic::Charges::tally(&device);
    let mut rng = Rng(907);
    let h = 6656usize;
    let f = 128usize;
    let absent = f32_tensor(&device, &[0], &[]);
    let no_rht = i32_tensor(&device, &[0, 0], &[]);

    let residual_f32: Vec<f32> = (0..2 * h).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let norm_f32: Vec<f32> = (0..h).map(|_| rng.uniform(0.5, 1.5)).collect();
    let residual = f32_tensor(&device, &[2, h as u64], &residual_f32);
    let norm = f32_tensor(&device, &[h as u64], &norm_f32);
    let out_rows_1 = i32_tensor(&device, &[1], &[0]);
    let out_rows_2 = i32_tensor(&device, &[2], &[0, 1]);

    for (gate_fmt, up_fmt) in [
        (Format::rounded(Encoding::Iq3Xxs), Format::rounded(Encoding::Iq3Xxs)),
        (Format::rounded(Encoding::Iq2Xs), Format::rounded(Encoding::Iq2Xs)),
        (Format::rounded(Encoding::Iq1M), Format::rounded(Encoding::Q3K)),
    ] {
        let gate = weight(&device, gate_fmt, f, h, &mut rng);
        let up = weight(&device, up_fmt, f, h, &mut rng);
        let entry = dense_expand::native_entry_with(dense_expand::Elements {
            NW: Element::f32(),
            GW: gate_fmt.resident(),
            UW: up_fmt.resident(),
            A: Element::bf16(),
        });
        let spec = declared::declared(
            &device,
            &entry,
            |dim| match dim {
                "H" | "NM" => h as u64,
                "F" => f as u64,
                "PT" => 1,
                "GS" | "US" | "LB" | "RHT" => 0,
                other => panic!("unexpected static {other}"),
            },
            &[("INT8", 0), ("K64", 0), ("OPERAND", 0)],
        )
        .unwrap();
        let kernel = declared::prepared(&device, &entry, &spec).unwrap();
        let call = |out_rows: &Tensor| {
            read_bf16(
                &kernel
                    .call(
                        &charges,
                        dense_expand::Args {
                            residual: &residual,
                            norm: &norm,
                            gate_weight: &gate.tensor,
                            up_weight: &up.tensor,
                            out_rows,
                            eps: EPSILON,
                            activation: 0,
                            glu_limit: &no_rht,
                            gate_scale: &absent,
                            up_scale: &absent,
                            gate_bound: &absent,
                            up_bound: &absent,
                            rht: &no_rht,
                        },
                    )
                    .unwrap()
                    .value,
            )
        };
        let m1 = call(&out_rows_1);
        let m2 = call(&out_rows_2);
        assert_eq!(m1, &m2[..f], "dense_expand ({gate_fmt:?}, {up_fmt:?}) H={h} M=1 vs M=2 row 0");
        assert!(m1.iter().all(|v| v.is_finite()));
    }

    let hidden_m1 = f32_tensor(&device, &[1, h as u64], &residual_f32[..h]);
    let hidden_m2 = f32_tensor(&device, &[2, h as u64], &residual_f32);
    let (q_n, kv_n) = (128usize, 64usize);
    for fmt in [Format::rounded(Encoding::Iq3Xxs), Format::rounded(Encoding::Iq2Xs)] {
        let qw = weight(&device, fmt, q_n, h, &mut rng);
        let kw = weight(&device, fmt, kv_n, h, &mut rng);
        let vw = weight(&device, fmt, kv_n, h, &mut rng);
        let empty_w = qw.tensor.slice_leading(0, 0).unwrap();
        let entry = attention_project::native_entry_with(attention_project::Elements {
            A: Element::bf16(),
            Y: Element::bf16(),
            IY: Element::bf16(),
            NW: Element::f32(),
            QW: fmt.resident(),
            GW: fmt.resident(),
            KW: fmt.resident(),
            VW: fmt.resident(),
            IQW: fmt.resident(),
            IKW: fmt.resident(),
        });
        let spec = declared::declared(
            &device,
            &entry,
            |dim| match dim {
                "D" | "NM" => h as u64,
                "PT" => 1,
                "Q" => q_n as u64,
                "K" | "V" => kv_n as u64,
                "GR" | "IQ" | "IK" | "QS" | "GS" | "KS" | "VS" | "RHT" => 0,
                other => panic!("unexpected static {other}"),
            },
            &[("INT8", 0), ("K64", 0), ("OPERAND", 0), ("GEMM_SPLIT", 1)],
        )
        .unwrap();
        let kernel = declared::prepared(&device, &entry, &spec).unwrap();
        let call = |hidden: &Tensor| {
            kernel
                .call(
                    &charges,
                    attention_project::Args {
                        hidden,
                        input_norm: &norm,
                        query_weight: &qw.tensor,
                        gate_weight: &empty_w,
                        key_weight: &kw.tensor,
                        value_weight: &vw.tensor,
                        indexer_query_weight: &empty_w,
                        indexer_key_weight: &empty_w,
                        epsilon: EPSILON,
                        project_mode: 0,
                        query_scale: &absent,
                        gate_scale: &absent,
                        key_scale: &absent,
                        value_scale: &absent,
                        query_bound: &absent,
                        gate_bound: &absent,
                        key_bound: &absent,
                        value_bound: &absent,
                        indexer_query_bound: &absent,
                        indexer_key_bound: &absent,
                        rht: &no_rht,
                    },
                )
                .unwrap()
        };
        let r1 = call(&hidden_m1);
        let r2 = call(&hidden_m2);
        assert_eq!(read_bf16(&r1.r0), &read_bf16(&r2.r0)[..q_n], "attention_project {fmt:?} Q M=1 vs M=2");
        assert_eq!(read_bf16(&r1.r2), &read_bf16(&r2.r2)[..kv_n], "attention_project {fmt:?} K M=1 vs M=2");
        assert_eq!(read_bf16(&r1.r3), &read_bf16(&r2.r3)[..kv_n], "attention_project {fmt:?} V M=1 vs M=2");
    }
}
