//! Exercise admitted direct and split reductions independently of which wins.
//! The same emitted launch graph runs in the bounds-checked SIMD interpreter
//! with one subgroup per CTA and the selected global scratch allocation.

use super::compile::{InspectedRegion, RowRegime, inspect_selected_region};
use super::step_graph::builder::{
    RegionEntrySourceSpec, inspect_entry_alternatives,
};
use crate::compile_bridge::vulkan_device_spec_from_props;
use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{LaunchScratchBinding, lower_scheduled_kernel_with_scratch};
use seismic_lang::narrow_float::bf16_round;
use seismic_lang::program::{ConstValue, StagedBindings};
use seismic_lang::{registry, types::DType};
use seismic_operand::{
    DeviceSpec,
    recipe::{SubgroupContract, SubgroupOps},
};
use seismic_schedule::planning::ComposedRegion;
use seismic_schedule::planning::partition::RegionAlternative;
use seismic_schedule::planning::providers::{
    ContractMapPayload, ContractMrwRealization, TypedOpExecutionPayload,
};
use seismic_schedule::{DispatchGrid, SplitReduceRole, StepNode};

const LANES: u32 = 16;
const M: usize = 4;
const N: usize = 7;
const K: usize = 160;
const SCALE: f32 = 0.625;

fn one_subgroup_device() -> DeviceSpec {
    let (id, mut caps, mut limits, dialect, mut hierarchy) =
        vulkan_device_spec_from_props(None).into_parts();
    caps.subgroup = SubgroupContract::GuaranteedFixed(LANES);
    caps.subgroup_ops = SubgroupOps::FULL;
    caps.matrix_atoms.clear();
    limits.max_threads_per_cta = LANES;
    limits.max_local_size = [LANES, 1, 1];
    limits.max_subgroups_per_cta = Some(1);
    hierarchy.execution_domain_ids = (0..80).collect();
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap()
}

fn bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| ((bf16_round(v).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Projection {
    GroupFirst,
    ColumnFirst,
    PackedColumnFirst { routed: bool },
    Residual,
}

fn mrw(candidate: &RegionAlternative, partitions: Option<u32>) -> Option<&ContractMrwRealization> {
    candidate.origin_sub_dags.iter().find_map(|sub| {
        let TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
            realization,
            ..
        }) = &sub.alternative.payload
        else {
            return None;
        };
        (realization.split.as_ref().map(|s| s.partitions) == partitions)
            .then_some(realization.as_ref())
    })
}

fn check_projection(entry: RegionEntrySourceSpec, projection: Projection) {
    // The full frontier may retain different split counts as costs change.
    // Also exercise a device whose Z limit admits at most three partitions
    // per group. It must still cover the uneven three-way geometry.
    let device = one_subgroup_device();
    let (id, caps, mut limits, dialect, hierarchy) = device.clone().into_parts();
    let groups = entry.bindings.known_dims.get("G").copied().unwrap_or(1);
    limits.max_grid_dim[2] = (groups * 3).try_into().unwrap();
    let constrained = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
    for (device, constrained) in [(device, false), (constrained, true)] {
        check_frontier(&entry, projection, device, constrained);
    }
}

fn check_frontier(
    entry: &RegionEntrySourceSpec,
    projection: Projection,
    device: DeviceSpec,
    constrained: bool,
) {
    let regime = RowRegime::Verify;
    let rows = entry.bindings.known_dims["M"];
    let packed = matches!(projection, Projection::PackedColumnFirst { .. });
    let (composed, options, alternatives) =
        inspect_entry_alternatives(entry, regime, rows, &device).unwrap();
    let check = |partitions: Option<u32>| {
        let (candidate, realization) = alternatives.iter()
            .find_map(|candidate| {
                mrw(candidate, partitions)
                    .filter(|r| !packed || r.mrw_mapping.tile_m == 2)
                    .map(|realization| (candidate, realization))
            })
            .unwrap_or_else(|| {
                panic!("no admitted MRW for {projection:?}, partitions={partitions:?}")
            });
        let map = &realization.contract_map;
        if projection != Projection::Residual {
            let (n_axis, group_axis) = if projection == Projection::GroupFirst {
                (1, 0)
            } else {
                (0, 1)
            };
            assert_eq!(map.b_physical_n_axis, Some(n_axis));
            let layout = map.batched_rank3.as_ref().unwrap();
            assert_eq!(layout.b_group_axis, group_axis);
            assert_eq!(
                layout.b_group_expr.is_some(),
                matches!(projection, Projection::PackedColumnFirst { routed: true })
            );
        }
        let inspected = inspect_selected_region(
            &entry.entry_name,
            &composed,
            &candidate.clone().into_execution(0, vec![0]),
            &device,
            &options,
        )
        .unwrap();
        check_candidate(entry, &composed, inspected, projection, partitions);
    };
    if constrained {
        check(Some(3));
        return;
    }
    check(None);
    if packed {
        return;
    }
    // The last possible split gives every subgroup just one valid
    // element. Check an uneven masked slice and this endpoint against
    // the same interpreter oracle used for full subgroups.
    check(Some(K as u32 - 1));
    check(Some(K as u32));
    let mut uneven = false;
    for count in 2..=K as u32 / LANES {
        if !K.is_multiple_of(count as usize)
            && alternatives.iter()
                .any(|candidate| mrw(candidate, Some(count)).is_some())
        {
            check(Some(count));
            uneven = true;
        }
    }
    assert!(uneven, "no uneven split for {projection:?}");
}

/// Small integer operands make all partial sums exactly representable,
/// independent of lane reduction order. Distinct rows, groups and columns
/// expose swapped axes. K is not divisible by the number of partitions.
fn check_candidate(
    entry: &RegionEntrySourceSpec,
    composed: &ComposedRegion,
    inspected: InspectedRegion,
    projection: Projection,
    partitions: Option<u32>,
) {
    let split_enabled = partitions.is_some();
    let parts = partitions.unwrap_or(1) as usize;
    let residual = projection == Projection::Residual;
    let dims = &entry.bindings.known_dims;
    let rows = dims["M"] as usize;
    let routed = matches!(projection, Projection::PackedColumnFirst { routed: true });
    // Two groups share one expert. None of the three uses its own index.
    let routes = [2_u32, 0, 0];
    let (groups, columns) = if residual {
        (1, dims["D"] as usize)
    } else {
        (dims["G"] as usize, dims["N"] as usize)
    };
    let (artifact, lowered, sources, ctx) = inspected;
    let graph = artifact.step_graph();
    assert_eq!(sources.len(), graph.nodes().len());
    for source in &sources {
        let words = source.payload.as_spirv_words().expect("Vulkan candidate");
        seismic_vulkan::formation::validate(words).expect("validate emitted SPIR-V");
    }

    let lhs: Vec<f32> = (0..rows * groups * K)
        .map(|i| (1 + 7 * (i / K) + (i % K) % 13) as f32)
        .collect();
    // Form the oracle in logical [group, column] order. Permute only
    // the input bytes, independently of the scheduler's reported axes.
    let rhs: Vec<f32> = (0..groups * columns * K)
        .map(|i| (1 + 4 * (i / K) + (i % K) % 3) as f32)
        .collect();
    let mut physical_rhs = Vec::with_capacity(rhs.len());
    if matches!(
        projection,
        Projection::ColumnFirst | Projection::PackedColumnFirst { .. }
    ) {
        for col in 0..columns {
            for group in 0..groups {
                let base = (group * columns + col) * K;
                physical_rhs.extend_from_slice(&rhs[base..base + K]);
            }
        }
    } else {
        physical_rhs.extend_from_slice(&rhs);
    }
    let outputs = rows * groups * columns;
    let hidden: Vec<f32> = (0..outputs).map(|i| 0.25 + i as f32 * 11.).collect();
    let partials: Vec<f32> = (0..outputs * parts)
        .map(|i| {
            let (out, part) = (i / parts, i % parts);
            let row_group = out / columns;
            let group = row_group % groups;
            let expert = if routed {
                routes[group] as usize
            } else {
                group
            };
            let group_col = expert * columns + out % columns;
            (part * K / parts..(part + 1) * K / parts)
                .map(|k| lhs[row_group * K + k] * rhs[group_col * K + k])
                .sum()
        })
        .collect();
    let scaled: Vec<f32> = partials
        .chunks_exact(parts)
        .map(|f| f.iter().sum::<f32>() * SCALE)
        .collect();
    assert!(
        scaled.iter().any(|&v| v != bf16_round(v)),
        "inputs must expose the cast"
    );
    // Routed groups need not be monotone, but every column still differs.
    for row in scaled.chunks_exact(if routed { columns } else { groups * columns }) {
        assert!(row.windows(2).all(|v| bf16_round(v[0]) < bf16_round(v[1])));
    }
    assert_eq!(composed.external_tensors.contains_key("hidden"), residual);
    let expected = if residual {
        f32_bytes(
            &scaled
                .iter()
                .zip(&hidden)
                .map(|(&v, &h)| h + bf16_round(v))
                .collect::<Vec<_>>(),
        )
    } else {
        bf16(&scaled)
    };

    let mut mem = CpuExecMemory::new();
    for (name, tid) in &composed.external_tensors {
        let bytes = match name.as_str() {
            "gated" | "source" => bf16(&lhs),
            "weight" if matches!(projection, Projection::PackedColumnFirst { .. }) => {
                // Construct GGUF Q8_0 independently of the emitted address
                // expressions. Rows16 pads each matrix separately.
                let source = registry::representation("gguf_q8_0").unwrap();
                let mut packets = Vec::new();
                for block in physical_rhs.chunks_exact(32) {
                    // Vary scale independently from code. All weights are
                    // small integers, exactly representable with either scale.
                    let half = block[0] < 40.;
                    packets.extend((if half { 0x3800u16 } else { 0x3c00u16 }).to_le_bytes());
                    packets.extend(block.iter().map(|&v| (if half { 2. * v } else { v }) as u8));
                }
                let repr = entry.bindings.reprs["W"];
                if source == repr {
                    packets
                } else {
                    let conversion = registry::representation_conversion(source, repr).unwrap();
                    seismic_lang::interp::repack(conversion.id, &[columns, groups, K], &packets)
                        .unwrap()
                }
            }
            "routes" => routes.into_iter().flat_map(u32::to_le_bytes).collect(),
            "output_weight" | "weight" => bf16(&physical_rhs),
            "output_scale" | "weight_scale" => f32_bytes(&[SCALE]),
            "hidden" => f32_bytes(&hidden),
            "out" => vec![0xff; expected.len()],
            _ => panic!("unbound {name}"),
        };
        mem.set_bytes(ctx.abi.tensor_ordinals[tid], bytes);
    }
    let out_ord = ctx.abi.tensor_ordinals[&composed.external_tensors["out"]];
    let mut args = CpuExecParams::default();
    let mut synthetic_params: std::collections::HashMap<seismic_loop_ir::ValId, u32> =
        std::collections::HashMap::new();
    for contraction in &lowered.contractions {
        if let Some(vid) = contraction.split_partitions_param {
            synthetic_params.insert(vid, parts as u32);
        }
    }
    fn subst_synthetic(
        e: &seismic_loop_ir::SymExpr,
        params: &std::collections::HashMap<seismic_loop_ir::ValId, u32>,
    ) -> seismic_loop_ir::SymExpr {
        use seismic_loop_ir::SymExpr;
        match e {
            SymExpr::Param(vid) => params
                .get(vid)
                .map_or_else(|| e.clone(), |&v| SymExpr::Const(i64::from(v))),
            SymExpr::Add(a, b) => SymExpr::Add(
                Box::new(subst_synthetic(a, params)),
                Box::new(subst_synthetic(b, params)),
            ),
            SymExpr::Sub(a, b) => SymExpr::Sub(
                Box::new(subst_synthetic(a, params)),
                Box::new(subst_synthetic(b, params)),
            ),
            SymExpr::Mul(a, b) => SymExpr::Mul(
                Box::new(subst_synthetic(a, params)),
                Box::new(subst_synthetic(b, params)),
            ),
            SymExpr::FloorDiv(a, b) => SymExpr::FloorDiv(
                Box::new(subst_synthetic(a, params)),
                Box::new(subst_synthetic(b, params)),
            ),
            SymExpr::CeilDiv(a, b) => SymExpr::CeilDiv(
                Box::new(subst_synthetic(a, params)),
                Box::new(subst_synthetic(b, params)),
            ),
            SymExpr::Min(a, b) => SymExpr::Min(
                Box::new(subst_synthetic(a, params)),
                Box::new(subst_synthetic(b, params)),
            ),
            SymExpr::Max(a, b) => SymExpr::Max(
                Box::new(subst_synthetic(a, params)),
                Box::new(subst_synthetic(b, params)),
            ),
            _ => e.clone(),
        }
    }
    let dim = |e: &seismic_loop_ir::SymExpr| {
        let substituted = subst_synthetic(e, &synthetic_params).simplify();
        composed
            .val_equiv
            .eval_sym_u64(&substituted)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or_else(|| panic!("unresolved extent {e:?}"))
    };
    for (&vid, &word) in &ctx.abi.param_words {
        let value = synthetic_params
            .get(&vid)
            .copied()
            .map(u64::from)
            .or_else(|| composed.val_equiv.known_const_of(vid))
            .unwrap_or_else(|| panic!("unbound dimension {vid:?}, facts {:?}", composed.program.dim_facts));
        args.u32_params.insert(word, value.try_into().unwrap());
        args.u64_params.insert(word, value);
    }
    for decl in &lowered.program.tensors {
        for (axis, extent) in decl.view.extents.iter().enumerate() {
            let word = ctx.abi.extent_params[&(decl.id, axis)];
            let value = dim(extent);
            args.u32_params.insert(word, value);
            args.u64_params.insert(word, u64::from(value));
        }
    }

    let workspace = ctx.abi.workspace_plan.as_ref().expect("planned workspace");
    let ws = ctx.abi.workspace_buffer_ordinal;
    let bytes = dim(&workspace.total_workspace_bytes) as usize;
    if split_enabled {
        assert!(bytes >= partials.len() * 4);
    }
    if let Some(ord) = ws {
        mem.set_bytes(ord, vec![0xff; bytes]);
    }
    let mut roles = Vec::new();
    let mut partial_tensor = None;
    for step in seismic_schedule::verify::step_graph_execution_order(graph).unwrap() {
        let index = step.0;
        let StepNode::Kernel(kernel) = &graph.nodes()[index] else {
            panic!("unexpected protocol")
        };
        let scratch = LaunchScratchBinding::from_workspace_plan(
            index,
            ws,
            workspace,
            artifact.dag_scratch_plans(),
            kernel.local_layout(),
        );
        let emitter = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "split_projection");
        lower_scheduled_kernel_with_scratch(&emitter, kernel, &ctx, Some(scratch)).unwrap();
        let DispatchGrid::Direct(grid) = kernel.grid() else {
            panic!("expected direct projection")
        };
        let [x, y, z] = grid.each_ref().map(dim);
        let [threads, 1, 1] = kernel.block() else {
            panic!("expected one-dimensional block")
        };
        assert!((1..=LANES).contains(&threads));
        for g in 0..z {
            for row in 0..y {
                for col in 0..x {
                    args.ctaid = [col, row, g];
                    emitter
                        .execute_active(&mut mem, &args, threads as usize)
                        .unwrap();
                }
            }
        }
        if let Some(split) = kernel.split_reduce() {
            let ws = ws.expect("global partials");
            roles.push(split.role);
            assert_eq!(dim(&split.partitions), parts as u32);
            assert_eq!(dim(&split.total_bytes_expr()) as usize, partials.len() * 4);
            assert_eq!(ctx.abi.tensor_ordinals[&split.partial_tensor], ws);
            let shape = ctx.abi.tensor_extents[&split.partial_tensor]
                .iter()
                .map(dim)
                .collect::<Vec<_>>();
            assert_eq!(
                shape,
                [rows as u32, groups as u32, columns as u32, parts as u32]
            );
            let output_body = kernel
                .graph()
                .nodes
                .iter()
                .find_map(|node| node.contraction_map())
                .expect("split launch must carry the contraction")
                .output_body
                .as_ref();
            match split.role {
                SplitReduceRole::Partial => {
                    assert!(output_body.is_none(), "partial must not own the epilogue");
                    assert_eq!(z as usize, groups * parts);
                    assert!(
                        mem.bytes(out_ord).unwrap().iter().all(|&b| b == 0xff),
                        "partial published output"
                    );
                    partial_tensor = Some(split.partial_tensor);
                    let slot = scratch
                        .intra_stage_slot_for_tensor(split.partial_tensor)
                        .or_else(|| {
                            scratch
                                .placement_for_tensor(split.partial_tensor)
                                .and_then(|alloc| scratch.external_slot_for_alloc(alloc))
                        })
                        .expect("partial global allocation");
                    let offset = dim(&slot.byte_offset) as usize;
                    assert_eq!(offset % 4, 0);
                    for (i, &reference) in partials.iter().enumerate() {
                        let got = mem.read_f32(ws, offset / 4 + i).unwrap();
                        assert_eq!(
                            got,
                            reference,
                            "P[output={}, part={}]",
                            i / parts,
                            i % parts
                        );
                    }
                }
                SplitReduceRole::Merge => {
                    assert_eq!(z as usize, groups);
                    assert_eq!(partial_tensor, Some(split.partial_tensor));
                    let contraction = lowered
                        .contractions
                        .iter()
                        .find(|c| c.split_partial == Some(split.partial_tensor))
                        .expect("merge has no lowered contraction");
                    assert_eq!(output_body, contraction.output_body.as_ref());
                    if let Some(body) = output_body {
                        // A separate epilogue can consume a raw scratch result.
                        // A fused residual must be a visible read of the merge.
                        let dest = contraction.output_tensor.expect("epilogue destination");
                        assert!(body.writes().contains(&dest));
                        if residual && dest == composed.external_tensors["out"] {
                            assert!(body.reads().contains(&composed.external_tensors["hidden"]));
                        }
                    }
                }
            }
        }
    }
    if split_enabled {
        assert_eq!(roles, [SplitReduceRole::Partial, SplitReduceRole::Merge]);
    } else {
        assert!(roles.is_empty());
    }
    let output = mem.bytes(out_ord).unwrap();
    assert_eq!(output.len(), expected.len());
    let width = if residual { 4 } else { 2 };
    for (index, (got, want)) in output
        .chunks_exact(width)
        .zip(expected.chunks_exact(width))
        .enumerate()
    {
        assert_eq!(
            got,
            want,
            "{projection:?} at row={} group={} col={} split={split_enabled}",
            index / columns / groups,
            (index / columns) % groups,
            index % columns
        );
    }
}

fn entry<'s>(
    name: &str,
    source: &'s str,
    reprs: &[&str],
    dims: &[(&str, usize)],
) -> RegionEntrySourceSpec<&'s str> {
    let mut bindings = StagedBindings::default();
    for &name in reprs {
        bindings
            .reprs
            .insert(name.into(), registry::dense(DType::BF16));
    }
    for &(name, n) in dims {
        bindings
            .known_dims
            .insert(name.into(), n.try_into().unwrap());
    }
    RegionEntrySourceSpec {
        source,
        entry_name: name.into(),
        bindings,
        precision: Default::default(),
        port_wires: vec![],
        barrier_flags: Default::default(),
        shared_input_key: None,
        parallel_domain: Default::default(),
        resource_estimate: Default::default(),
    }
}

#[test]
fn split_grouped_projection_preserves_axes_and_scales_after_merge() {
    let mut e = entry(
        "project_rows",
        include_str!("../../../../engine/kernels/computations/dense.seismic"),
        &["A", "W", "Y"],
        &[("M", M), ("G", 3), ("K", K), ("N", N), ("WEIGHT_RUNS", 0)],
    );
    e.bindings
        .optional_ports
        .insert("weight_scale".into(), true);
    e.bindings
        .optional_ports
        .insert("weight_bound".into(), false);
    check_projection(e, Projection::GroupFirst);
}

#[test]
fn split_attention_projection_rounds_once_before_adding_residual() {
    let mut e = entry(
        "attention_output",
        include_str!("../../../../engine/kernels/computations/attention.seismic"),
        &["A", "OW"],
        &[("M", M), ("Q", 5), ("W", K / 5), ("D", N), ("OUTPUT_RUNS", 0)],
    );
    e.bindings
        .consts
        .insert("UNROUNDED".into(), ConstValue::Bool(false));
    e.bindings
        .optional_ports
        .insert("output_scale".into(), true);
    e.bindings
        .optional_ports
        .insert("output_bound".into(), false);
    check_projection(e, Projection::Residual);
}

const COLUMN_FIRST: &str = r#"
        fn column_first<dim M, dim G, dim N, dim K, A: Float, W: Numeric, Y: Float>(
            source: &[M, G, K] A,
            weight: &[N, G, K] W,
            weight_scale: &[1] f32,
            out: &mut [M, G, N] Y,
        ) where K % 32 == 0 {
            par for (row, group, col) in (0..M, 0..G, 0..N) {
                let raw: f32 = contract for k in 0..K { (source[row, group, k], weight[col, group, k]) };
                out[row, group, col] = Y(raw * weight_scale[0]);
            }
        }
    "#;

#[test]
fn direct_and_split_projection_use_physical_column_pitch_for_ngk_weights() {
    // With N=1 the leading singleton is a column, not a broadcast group.
    // The N=7 case also exercises columns beyond the first CTA.
    for columns in [N, 1] {
        let e = entry(
            "column_first",
            COLUMN_FIRST,
            &["A", "W", "Y"],
            &[("M", M), ("G", 3), ("K", K), ("N", columns)],
        );
        check_projection(e, Projection::ColumnFirst);
    }
}

#[test]
fn packed_column_first_projection_preserves_expert_and_column() {
    const ROUTED: &str = r#"
        fn column_first<dim M, dim G, dim N, dim K, A: Float, W: Numeric, Y: Float>(
            source: &[M, G, K] A,
            weight: &[N, G, K] W,
            routes: &[G] Index<G>,
            weight_scale: &[1] f32,
            out: &mut [M, G, N] Y,
        ) where K % 32 == 0 {
            par for (row, group, col) in (0..M, 0..G, 0..N) {
                let expert = routes[group];
                let raw: f32 = contract for k in 0..K { (source[row, group, k], weight[col, expert, k]) };
                out[row, group, col] = Y(raw * weight_scale[0]);
            }
        }
    "#;
    // Odd M and N exercise both tail guards. Columns outnumber groups
    // and a Rows16 tile has padding after every three physical rows.
    for (format, routed) in [("gguf_q8_0", false), ("q8g32s@rows16", true)] {
        let mut e = entry(
            "column_first",
            if routed { ROUTED } else { COLUMN_FIRST },
            &["A", "Y"],
            &[("M", 5), ("G", 3), ("K", K), ("N", N)],
        );
        e.bindings
            .reprs
            .insert("W".into(), registry::representation(format).unwrap());
        check_frontier(
            &e,
            Projection::PackedColumnFirst { routed },
            one_subgroup_device(),
            false,
        );
    }
}

#[test]
fn exact_alias_forbids_two_reassociated_f32_partials() {
    // Products +2^27, -2^27, 1 at indices 0,64,65 (zero elsewhere)
    // give 1 in source order. Two independent F32 sums give 0 because
    // the second half rounds -2^27 + 1 to -2^27 before merging.
    const SOURCE: &str = r#"
        fn projection<dim M, dim N, dim K, A: Float, W: Numeric>(
            source: &[M, K] A,
            weight: &[N, K] W,
            out: &mut [M, N] f32,
        ) {
            par for (row, col) in (0..M, 0..N) {
                let sum: f32 = contract for k in 0..K { (source[row, k], weight[col, k]) };
                exact let held = sum;
                out[row, col] = held;
            }
        }
    "#;
    let default_source = SOURCE.replace("exact let held", "let held");
    let device = one_subgroup_device();
    for (source, allowed) in [(default_source.as_str(), true), (SOURCE, false)] {
        let projection = entry(
            "projection",
            source,
            &["A", "W"],
            &[("M", M), ("N", N), ("K", 128)],
        );
        let (_, _, alternatives) = inspect_entry_alternatives(
            &projection, RowRegime::Verify, M as u32, &device,
        ).unwrap();
        let offered = alternatives.iter().any(|candidate| mrw(candidate, Some(2)).is_some());
        assert_eq!(
            offered, allowed,
            "two F32 partials after alias absorption: {source}"
        );
    }
}
