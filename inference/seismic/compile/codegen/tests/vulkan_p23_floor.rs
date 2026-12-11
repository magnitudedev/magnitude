//! Permanent witness tests for P23 AMD V710 Vulkan decode & prefill floor:
//! - Cross-stage SSA dominance (`spirv-val --target-env vulkan1.3` clean on all kernels)
//! - Gather-indexed row extent admission (`dense_expand` hits `MultiRowWarpMapping` on
//!   both decode `1..2` and prefill `1..4097` instead of falling back to 1D scalar)
//! - Joint `(rows_per_warp, tile_m)` prefill register-budget solver raising Vulkan
//!   `tile_m` to `4..8` (cutting `M=388` prefill weight passes 2x-8x).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use seismic_codegen::lower::{lower_scheduled_kernel, LaunchScratchLayout, LoweringContext};
use seismic_codegen::spirv::{SpirvEmitter, SpirvModule, SpirvTarget};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{AdmitContract, RegionParam, TensorDecl, TensorId, TensorRole, ValId};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{
    plan_program_scratch_workspace_with_smem_cap, schedule_program_with_options,
    MultiRowWarpMapping, ScheduleProgramOptions, ServedRowRange, StepNode, TargetContext,
};

fn inference_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_corpus() -> CheckedModule {
    let inf = inference_root();
    let roots = [
        inf.join("seismic-std/lib"),
        inf.join("engine/kernels/kernels"),
    ];
    load(&roots, SourceSet::default(), NativeAssets::CpuOnly)
        .unwrap_or_else(|e| panic!("failed to load corpus: {e}"))
        .module
}

fn v710_vulkan_target(batch_m: u32) -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: "vulkan".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 65536,
        max_smem_bytes_per_sm: 65536,
        max_regs_per_thread: 128,
        max_regs_per_sm: 32768,
        reg_alloc_granularity: 8,
        supported_subgroup_sizes: [32, 64],
        supported_mmas: vec![
            MmaSpec {
                m: 16,
                n: 16,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            },
            MmaSpec {
                m: 16,
                n: 16,
                k: 16,
                a: MmaElem::S8,
                b: MmaElem::S8,
                acc: MmaElem::S32,
                block_scaled: false,
            },
        ],
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: true,
            has_int_dot: true,
            has_bf16: false,
        },
        batch_m,
    };
    (target, caps)
}

fn validate_spirv_if_installed(module: &SpirvModule) {
    if let Ok(mut child) = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        use std::io::Write;
        let bytes = module.to_bytes();
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val --target-env vulkan1.3 failed for {}:\n{}",
            module.entry_point,
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn count_spirv_barriers(words: &[u32]) -> (usize, usize, usize, usize) {
    let mut i = 5;
    let mut const_u32 = HashMap::new();
    let mut bars = Vec::new();
    while i < words.len() {
        let w = words[i];
        let count = (w >> 16) as usize;
        let opcode = (w & 0xFFFF) as u16;
        if opcode == 43 && count == 4 {
            const_u32.insert(words[i + 2], words[i + 3]);
        } else if opcode == 224 && count == 4 {
            bars.push((words[i + 1], words[i + 3]));
        }
        i += count.max(1);
    }
    let mut wg_fast = 0;
    let mut wg_full = 0;
    let mut sg_fast = 0;
    let mut sg_full = 0;
    for (sc_id, sem_id) in bars {
        let sc = const_u32.get(&sc_id).copied().unwrap_or(0);
        let sem = const_u32.get(&sem_id).copied().unwrap_or(0);
        let is_full = (sem & 0x40) != 0;
        if sc == 2 {
            if is_full {
                wg_full += 1;
            } else {
                wg_fast += 1;
            }
        } else if sc == 3 {
            if is_full {
                sg_full += 1;
            } else {
                sg_fast += 1;
            }
        }
    }
    (wg_fast, wg_full, sg_fast, sg_full)
}

fn compile_and_validate(
    module: &CheckedModule,
    name: &str,
    weight_scheme: &str,
    act_dtype: DType,
    statics: &[(&str, i64)],
    batch_m: u32,
    row_range: Option<ServedRowRange>,
) -> Vec<(Option<MultiRowWarpMapping>, [u32; 3], SpirvModule)> {
    let a_repr = dense(act_dtype);
    let f32_repr = dense(DType::F32);
    let w_repr = seismic_lang::registry::representation(weight_scheme)
        .unwrap_or_else(|| panic!("scheme {weight_scheme} not found"));
    let info = module
        .entries()
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("entry {name} not found"));
    let mut bindings = ElementBindings::new();
    for p in &info.element_parameters {
        let repr = match p.as_str() {
            "W" | "GW" | "UW" | "DW" | "BW" | "CW" | "XW" | "EGW" | "EUW" | "EDW" | "QW"
            | "KW" | "VW" | "OW" | "RW" | "LW" => w_repr,
            "R" | "NW" | "Y" => f32_repr,
            _ => a_repr,
        };
        bindings = bindings.bind(p.as_str(), repr);
    }
    let entry = module.entry(info.id, &bindings).unwrap();
    let static_map: BTreeMap<String, u64> = statics
        .iter()
        .map(|(k, v)| (k.to_string(), *v as u64))
        .collect();
    let program = try_lift_entry_with_statics(&entry, AdmitContract::Standard, &static_map)
        .unwrap_or_else(|e| panic!("lift {name}: {e}"));
    let (target, caps) = v710_vulkan_target(batch_m);
    let mut opts = ScheduleProgramOptions::for_tests();
    opts.row_range = row_range;
    let scheduled = schedule_program_with_options(&program, &target, caps, &opts)
        .unwrap_or_else(|e| panic!("schedule {name}: {e:?}"));

    let mut ctx = LoweringContext::default().with_program(&program);
    let mut next_w = 0usize;
    for p in &program.params {
        if let RegionParam::Scalar(vid, _) = *p {
            ctx.abi.param_words.entry(vid).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }
    next_w = next_w.max(100);
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.entry(decl.id).or_insert(ord);
        ctx.abi.slab_rows_words.entry(decl.id).or_insert_with(|| {
            let w = next_w;
            next_w += 1;
            w
        });
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.entry((decl.id, ax)).or_insert_with(|| {
                let w = next_w;
                next_w += 1;
                w
            });
        }
    }

    let kernels: Vec<&_> = scheduled
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let ws_ord = program.tensors.len();
    let all_tids: HashSet<TensorId> = program.tensors.iter().map(|d| d.id).collect();
    let kernel_refs: Vec<(HashSet<ValId>, HashSet<TensorId>)> = kernels
        .iter()
        .map(|_| (HashSet::new(), all_tids.clone()))
        .collect();
    let packed_scratch: Vec<&TensorDecl> = program
        .tensors
        .iter()
        .filter(|d| d.role == TensorRole::Scratch)
        .collect();
    let ws_plan = plan_program_scratch_workspace_with_smem_cap(
        &program,
        scheduled.dag_scratch_plans(),
        &kernels,
        &packed_scratch,
        &HashSet::new(),
        &kernel_refs,
        target.max_smem_bytes_per_cta,
        true,
    )
    .expect("scratch workspace");
    for &tid in &ws_plan.dag_global_tensors {
        ctx.abi.tensor_ordinals.insert(tid, ws_ord);
    }
    for alloc in &ws_plan.intra_stage_allocations {
        ctx.abi.tensor_ordinals.insert(alloc.tensor, ws_ord);
    }

    let mut out = Vec::new();
    for (k_idx, k) in kernels.iter().enumerate() {
        let layout = LaunchScratchLayout::from_workspace_spec(
            &scheduled.dag_scratch_plans()[ws_plan.launch_specs[k_idx].plan_index],
            &ws_plan.launch_specs[k_idx],
            ws_plan.workspace_allocated.then_some(ws_ord),
        )
        .unwrap()
        .with_intra_stage_allocations(&ws_plan.intra_stage_allocations)
        .with_intra_stage_shared_allocations(k_idx, &ws_plan.intra_stage_shared_allocations);
        let mut kctx = ctx.clone();
        kctx.abi.launch_scratch = Some(layout);
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3_coop_mat(),
            &format!("{name}_{k_idx}"),
         kctx.direct_launch_abi(), );
        lower_scheduled_kernel(&e, k, &kctx)
            .unwrap_or_else(|err| panic!("lower {name}_{k_idx}: {err}"));
        let m = e.finish();
        validate_spirv_if_installed(&m);
        out.push((k.multi_row_warp_mapping().cloned(), k.block(), m));
    }
    out
}

#[test]
fn vulkan_prefill_projections_hit_high_tile_m_mrw_and_pass_spirv_val() {
    let module = load_corpus();
    let prefill_rr = Some(ServedRowRange {
        min_rows: 1,
        max_rows: Some(4096),
    });
    let unbounded_prefill_rr = Some(ServedRowRange {
        min_rows: 129,
        max_rows: None,
    });
    let decode_rr = Some(ServedRowRange {
        min_rows: 1,
        max_rows: Some(1),
    });

    // 1. dense_expand prefill (M=388) and decode (M=1, dynamic O in 1..=1):
    //    both must admit MultiRowWarpMapping via gather-indexed row extent `O`.
    let de_prefill = compile_and_validate(
        &module,
        "dense_expand",
        "q8g32s@rows16",
        DType::F16,
        &[
            ("H", 2048),
            ("PT", 1),
            ("NM", 2048),
            ("F", 8192),
            ("GS", 0),
            ("US", 0),
            ("GB", 0),
            ("UB", 0),
            ("LB", 0),
        ],
        388,
        prefill_rr,
    );
    let de_mrw = de_prefill[1]
        .0
        .as_ref()
        .expect("dense_expand k1 must admit MultiRowWarpMapping on Vulkan prefill");
    assert!(
        de_mrw.tile_m >= 8,
        "dense_expand prefill tile_m should reach 8 via joint (rows_per_warp, tile_m) solver, got {}",
        de_mrw.tile_m
    );
    assert_eq!(count_spirv_barriers(&de_prefill[1].2.words), (0, 0, 0, 0));

    let de_decode = compile_and_validate(
        &module,
        "dense_expand",
        "q8g32s@rows16",
        DType::F16,
        &[
            ("H", 2048),
            ("PT", 1),
            ("NM", 2048),
            ("F", 8192),
            ("GS", 0),
            ("US", 0),
            ("GB", 0),
            ("UB", 0),
            ("LB", 0),
        ],
        1,
        decode_rr,
    );
    let de_dec_mrw = de_decode[1]
        .0
        .as_ref()
        .expect("dense_expand k1 must admit MultiRowWarpMapping on Vulkan decode");
    assert_eq!(de_dec_mrw.tile_m, 1);
    assert_eq!(de_dec_mrw.rows_per_warp, 4);

    // 2. short_conv_project prefill (3 contractions): tile_m >= 4 (was 2).
    let sc_prefill = compile_and_validate(
        &module,
        "short_conv_project",
        "q8g32s@rows16",
        DType::F16,
        &[("H", 2048), ("CH", 2048), ("BS", 0), ("CS", 0), ("XS", 0)],
        388,
        prefill_rr,
    );
    let sc_mrw = sc_prefill[1]
        .0
        .as_ref()
        .expect("short_conv_project k1 must admit MultiRowWarpMapping");
    assert!(
        sc_mrw.tile_m >= 4,
        "short_conv_project prefill tile_m should be >= 4 (was 2), got {}",
        sc_mrw.tile_m
    );

    // 3. project_rows prefill (1 contraction): tile_m >= 8 (was 4).
    let pr_prefill = compile_and_validate(
        &module,
        "project_rows",
        "q8g32s@rows16",
        DType::F16,
        &[("G", 1), ("K", 2048), ("N", 2048), ("WS", 0), ("WB", 0)],
        388,
        prefill_rr,
    );
    let pr_mrw = pr_prefill[1]
        .0
        .as_ref()
        .expect("project_rows k1 must admit MultiRowWarpMapping");
    assert!(
        pr_mrw.tile_m >= 8,
        "project_rows prefill tile_m should be >= 8 (was 4), got {}",
        pr_mrw.tile_m
    );

    // 3b. Unbounded long-prefill range (`129..u64::MAX`, `max_rows = None`, as
    //     produced by `four_layer_row_ranges(1..u64::MAX)` for M=388/480):
    //     all three projections must STILL admit MultiRowWarpMapping with
    //     tile_m >= 4..8 via X-linearized grid.x (grid.y == 1) and pass spirv-val!
    for (entry_name, statics, min_tile_m) in [
        (
            "dense_expand",
            &[
                ("H", 2048i64),
                ("PT", 1),
                ("NM", 2048),
                ("F", 8192),
                ("GS", 0),
                ("US", 0),
                ("GB", 0),
                ("UB", 0),
                ("LB", 0),
            ][..],
            8u32,
        ),
        (
            "short_conv_project",
            &[("H", 2048i64), ("CH", 2048), ("BS", 0), ("CS", 0), ("XS", 0)][..],
            4u32,
        ),
        (
            "project_rows",
            &[("G", 1i64), ("K", 2048), ("N", 2048), ("WS", 0), ("WB", 0)][..],
            8u32,
        ),
    ] {
        let ks = compile_and_validate(
            &module,
            entry_name,
            "q8g32s@rows16",
            DType::F16,
            statics,
            388,
            unbounded_prefill_rr,
        );
        let mrw = ks[1].0.as_ref().unwrap_or_else(|| {
            panic!("{entry_name} k1 must admit MultiRowWarpMapping for unbounded 129..u64::MAX")
        });
        assert!(
            mrw.tile_m >= min_tile_m,
            "{entry_name} unbounded prefill tile_m must be >= {min_tile_m}, got {}",
            mrw.tile_m
        );
    }

    // 4. post_norm_residual, sample_rows, attention_decode_k8v4, attention_prefill_k8v4
    //    must all validate cleanly under spirv-val --target-env vulkan1.3.
    let _ = compile_and_validate(
        &module,
        "post_norm_residual",
        "q8g32s@rows16",
        DType::F16,
        &[("D", 2048)],
        1,
        decode_rr,
    );
    let _ = compile_and_validate(
        &module,
        "sample_rows",
        "q8g32s@rows16",
        DType::F16,
        &[("V", 65536)],
        1,
        decode_rr,
    );
    let _ = compile_and_validate(
        &module,
        "attention_decode_k8v4",
        "q8g32s@rows16",
        DType::F16,
        &[
            ("KV", 8),
            ("G", 4),
            ("P", 32),
            ("S", 0),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 1),
            ("N", 1),
            ("NV", 0),
            ("KC", 16),
            ("KP", 4),
            ("VC", 8),
            ("VP", 4),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
        ],
        1,
        decode_rr,
    );
    let _ = compile_and_validate(
        &module,
        "attention_prefill_k8v4",
        "q8g32s@rows16",
        DType::F16,
        &[
            ("KV", 8),
            ("G", 4),
            ("P", 32),
            ("S", 0),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 1),
            ("N", 1),
            ("NV", 0),
            ("BR", 64),
            ("L", 0),
            ("KC", 16),
            ("KP", 4),
            ("VC", 8),
            ("VP", 4),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
        ],
        388,
        prefill_rr,
    );
    // Unbounded long-prefill range (`129..u64::MAX`): attention_prefill_k8v4 k1/k2
    // must keep 2D CTA-coop across all (KV * M) tuples via X-linearized grid.x
    // (`[8 * M, 1, 1]`) and pass spirv-val!
    let attn_unbounded = compile_and_validate(
        &module,
        "attention_prefill_k8v4",
        "q8g32s@rows16",
        DType::F16,
        &[
            ("KV", 8),
            ("G", 4),
            ("P", 32),
            ("S", 0),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 1),
            ("N", 1),
            ("NV", 0),
            ("BR", 64),
            ("L", 0),
            ("KC", 16),
            ("KP", 4),
            ("VC", 8),
            ("VP", 4),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
        ],
        388,
        unbounded_prefill_rr,
    );
    assert!(attn_unbounded.len() >= 3);
    assert_eq!(attn_unbounded[1].1, [128, 1, 1]);
    assert_eq!(attn_unbounded[2].1, [128, 1, 1]);
}
