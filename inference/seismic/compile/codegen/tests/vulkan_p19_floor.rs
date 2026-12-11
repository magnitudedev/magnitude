//! Permanent witness tests for P19 Vulkan SPIR-V barrier scoping and dynamic
//! 1D channel-parallel `Tiled1dLeaf` thread tiling.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::spirv::{SpirvEmitter, SpirvModule, SpirvTarget};
use seismic_lang::checked::{CheckedModule, SourceSet};
use seismic_lang::entry::ElementBindings;
use seismic_lang::registry::dense;
use seismic_lang::source::{load, NativeAssets};
use seismic_lang::types::DType;
use seismic_loop_ir::lift::try_lift_entry_with_statics;
use seismic_loop_ir::{AdmitContract, RegionParam, SymExpr};
use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
use seismic_schedule::{
    schedule_program_with_options, DispatchGrid, ScheduleProgramOptions, ServedRowRange, StepNode,
    TargetContext,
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
        supported_mmas: vec![MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        }],
        supports_in_dispatch_host_poll: false,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Vulkan {
            subgroup_size: 32,
            has_coop_mat: true,
            has_int8_coop_mat: false,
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
        let is_full = (sem & 0x40) != 0; // UNIFORM_MEMORY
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

fn compile_vulkan_entry(
    module: &CheckedModule,
    name: &str,
    weight_scheme: &str,
    act_dtype: DType,
    statics: &[(&str, i64)],
    batch_m: u32,
    row_range: Option<ServedRowRange>,
) -> Vec<(DispatchGrid, [u32; 3], SpirvModule)> {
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
            "R" => f32_repr,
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

    let mut out = Vec::new();
    for (k_idx, node) in scheduled.step_graph().nodes().iter().enumerate() {
        let StepNode::Kernel(k) = node else { continue };
        let e = SpirvEmitter::new(SpirvTarget::vulkan_1_3_coop_mat(), &format!("{name}_{k_idx}"), ctx.direct_launch_abi());
        lower_scheduled_kernel(&e, k, &ctx)
            .unwrap_or_else(|err| panic!("lower {name}_{k_idx}: {err}"));
        let m = e.finish();
        out.push((k.grid().clone(), k.block(), m));
    }
    out
}

#[test]
fn short_conv_rows_dynamic_dims_tiles_1d_leaf_zero_barriers_on_vulkan() {
    let module = load_corpus();
    // Real engine prepares `short_conv_rows` via `fixed!` with zero static dims.
    let kernels = compile_vulkan_entry(
        &module,
        "short_conv_rows",
        "q8g32s@rows16",
        DType::F16,
        &[],
        1,
        None,
    );
    assert!(kernels.len() >= 2, "expected k0 zeroing + k1 conv");
    let (grid, block, spirv) = &kernels[1];
    validate_spirv_if_installed(spirv);
    assert!(
        matches!(
            grid,
            DispatchGrid::Direct([SymExpr::CeilDiv(_, d), SymExpr::Const(1), SymExpr::Const(1)])
                if **d == SymExpr::Const(256)
        ),
        "short_conv_rows#1 with dynamic dims must hit Tiled1dLeaf CeilDiv(CH, 256), got {grid:?}"
    );
    assert_eq!(*block, [256, 1, 1]);
    assert_eq!(count_spirv_barriers(&spirv.words), (0, 0, 0, 0));
    assert_eq!(spirv.smem_bytes, 0);
}

#[test]
fn rms_norm_vulkan_reduction_barriers_stay_workgroup_scoped() {
    let module = load_corpus();
    let kernels = compile_vulkan_entry(
        &module,
        "rms_norm",
        "q8g32s@rows16",
        DType::F16,
        &[("H", 2048)],
        388,
        Some(ServedRowRange {
            min_rows: 1,
            max_rows: Some(4096),
        }),
    );
    assert!(!kernels.is_empty());
    let (_, _, spirv) = &kernels[0];
    let (wg_fast, wg_full, _, sg_full) = count_spirv_barriers(&spirv.words);
    assert!(wg_fast > 0, "expected workgroup-scoped SMEM barriers in rms_norm");
    assert_eq!(
        wg_full, 0,
        "pure SMEM reduction must not emit UniformMemory barriers"
    );
    assert_eq!(
        sg_full, 0,
        "pure SMEM reduction must not emit UniformMemory subgroup barriers"
    );
}
