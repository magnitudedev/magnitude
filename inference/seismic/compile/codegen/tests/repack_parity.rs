//! Bit-exact execution parity tests for `Stmt::Repack` lowering across
//! `Packet`, `Rows16`, `Rows32`, and `Mma16` layouts, including partial tiles,
//! alignment padding zeroing, multi-batch, and `records (result 0)` record ports.

use seismic_codegen::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_lang::checked::{check_source, SourceFile, SourceSet};
use seismic_lang::entry::{ElementBindings, LogicalEntry};
use seismic_lang::registry;
use seismic_loop_ir::{lift_entry, AdmitContract, RegionParam, RegionValue, TensorId};
use seismic_operand::{BackendTarget, TargetCapabilities};
use seismic_schedule::{
    schedule_program_with_options, ScheduleProgramOptions, StepNode, TargetContext,
};

const REPACK_SOURCE: &str = "\
fn repack_weight[B, N, K](source: &tensor[B, N, K] E) -> tensor[B, N, K] U:
    return repack[U = U](source)
";

fn instantiate_repack(src_name: &str, dst_name: &str) -> LogicalEntry {
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "repack.seismic".into(),
        text: REPACK_SOURCE.into(),
    }]))
    .expect("check repack_weight source");
    let entry_info = &module.entries()[0];
    let src_repr = registry::representation(src_name)
        .unwrap_or_else(|| panic!("unknown source repr `{src_name}`"));
    let dst_repr = registry::representation(dst_name)
        .unwrap_or_else(|| panic!("unknown dest repr `{dst_name}`"));
    let bindings = ElementBindings::new()
        .bind("E", src_repr)
        .bind("U", dst_repr);
    module
        .entry(entry_info.id, &bindings)
        .unwrap_or_else(|e| panic!("instantiate repack_weight({src_name} -> {dst_name}): {e:?}"))
}

fn cpu_target_and_caps() -> (TargetContext, TargetCapabilities) {
    let target = TargetContext {
        name: "arm-neon-sdot".to_string(),
        max_threads_per_cta: 256,
        max_ctas_per_sm: 1,
        max_smem_bytes_per_cta: 64 * 1024,
        max_smem_bytes_per_sm: 64 * 1024,
        max_regs_per_thread: 64,
        max_regs_per_sm: 4096,
        reg_alloc_granularity: 1,
        supported_subgroup_sizes: [4, 4],
        supported_mmas: vec![],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: None,
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Cpu {
            has_avx512_vnni: false,
            has_neon_sdot: true,
            has_sme2: false,
        },
        batch_m: 1,
    };
    (target, caps)
}

fn run_repack_parity(src_name: &str, dst_name: &str, shape: [u64; 3], use_record_port: bool) {
    let entry = instantiate_repack(src_name, dst_name);
    let src_repr = registry::representation(src_name).unwrap();
    let dst_repr = registry::representation(dst_name).unwrap();
    let conv = registry::representation_conversion(src_repr, dst_repr)
        .unwrap_or_else(|| panic!("no registered conversion {src_name} -> {dst_name}"));

    // 1. Lift + schedule.
    let program = lift_entry(&entry, AdmitContract::Standard);
    let (target, caps) = cpu_target_and_caps();
    let artifact = schedule_program_with_options(
        &program,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
    )
    .expect("schedule repack_weight");
    let kernel = artifact
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("scheduled kernel");

    // 2. Build LoweringContext matching ABI layout:
    //    buf 0 = source, buf 1 = destination,
    //    param words 0..3 = [B, N, K] for source (and destination).
    let src_tid = match program.params[0] {
        RegionParam::Tensor(tid) => tid,
        _ => panic!("expected tensor param"),
    };
    let dst_tid = match program.result {
        RegionValue::Tensor(tid) => tid,
        _ => panic!("expected tensor result"),
    };

    let mut ctx = LoweringContext::default().with_program(&program);
    ctx.abi.tensor_ordinals.insert(src_tid, 0);
    ctx.abi.tensor_ordinals.insert(dst_tid, 1);
    for axis in 0..3 {
        ctx.abi.extent_params.insert((src_tid, axis), axis);
        ctx.abi.extent_params.insert((dst_tid, axis), axis);
    }
    if use_record_port {
        ctx.abi.record_port_tensors.insert(dst_tid);
    }

    // Also verify MSL Metal 3.2 lowering succeeds cleanly.
    let msl = MslEmitter::new(MslVersion::Metal3_2, "repack_weight", ctx.direct_launch_abi());
    lower_scheduled_kernel(&msl, kernel, &ctx).expect("MSL Metal 3.2 lowering");
    let msl_src = msl.finish();
    assert!(
        msl_src.contains("kernel void repack_weight"),
        "expected MSL entry point"
    );

    // 3. Lower to CpuSimdEmitter for in-process bit-exact execution.
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "repack_weight");
    lower_scheduled_kernel(&cpu, kernel, &ctx).expect("CPU SIMD lowering");

    // 4. Construct deterministic admitted source bytes and compute host reference.
    let src_len = registry::canonical_bytes(src_repr, &shape).expect("src canonical bytes") as usize;
    let mut src_bytes: Vec<u8> = (0..src_len)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
        .collect();
    conv.admit_source(&shape, &mut src_bytes);

    let shape_usize: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let expected = seismic_lang::interp::repack(conv.id, &shape_usize, &src_bytes)
        .expect("host reference repack");

    // Pre-poison destination buffer(s) with 0xA5 so any unwritten padding byte fails loudly.
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, src_bytes);
    let b_dim = shape[0] as usize;
    let per_matrix_bytes = expected.len() / b_dim;
    if use_record_port {
        let mut table_bytes = Vec::with_capacity(b_dim * 8);
        for b in 0..b_dim {
            let ord = 2 + b;
            mem.set_bytes(ord, vec![0xA5u8; per_matrix_bytes]);
            let addr = ((ord as u64) + 1) << 32;
            table_bytes.extend_from_slice(&addr.to_le_bytes());
        }
        mem.set_bytes(1, table_bytes);
    } else {
        mem.set_bytes(1, vec![0xA5u8; expected.len()]);
    }

    // Compute exact dispatch grid from the scheduled kernel's symbolic grid.
    let eval_dim = |sym: &seismic_loop_ir::SymExpr| -> u32 {
        eval_sym(sym, &shape, src_tid, dst_tid) as u32
    };
    let seismic_schedule::DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kernel.grid() else {
        panic!("expected Direct dispatch grid");
    };
    let gx = eval_dim(gx_sym);
    let gy = eval_dim(gy_sym);
    let gz = eval_dim(gz_sym);
    let block = kernel.block();
    let lanes = CpuIsa::ArmNeonSdot.native_simd_lanes();

    for bz in 0..gz {
        for by in 0..gy {
            for bx in 0..gx {
                let mut tx = 0u32;
                while tx < block[0] {
                    let mut params = CpuExecParams::default();
                    params.u32_params.insert(0, shape[0] as u32);
                    params.u32_params.insert(1, shape[1] as u32);
                    params.u32_params.insert(2, shape[2] as u32);
                    params.ctaid = [bx, by, bz];
                    params.tid_base = tx;
                    cpu.execute(&mut mem, &params)
                        .expect("CPU execute repack_weight");
                    tx += lanes;
                }
            }
        }
    }

    let actual = if use_record_port {
        let mut combined = Vec::with_capacity(expected.len());
        for b in 0..b_dim {
            combined.extend_from_slice(mem.bytes(2 + b).unwrap());
        }
        combined
    } else {
        mem.bytes(1).unwrap().to_vec()
    };

    assert_eq!(
        actual.len(),
        expected.len(),
        "repack {src_name} -> {dst_name} length mismatch"
    );
    if actual != expected {
        let first_diff = actual
            .iter()
            .zip(&expected)
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "repack {src_name} -> {dst_name} (shape={shape:?}, record_port={use_record_port}) \
             differs at byte {first_diff}: actual=0x{:02x}, expected=0x{:02x}",
            actual[first_diff], expected[first_diff]
        );
    }
}

fn eval_sym(sym: &seismic_loop_ir::SymExpr, shape: &[u64; 3], src: TensorId, dst: TensorId) -> u64 {
    use seismic_loop_ir::SymExpr;
    match sym {
        SymExpr::Const(v) => (*v).max(0) as u64,
        SymExpr::Extent { tensor, axis } if *tensor == src || *tensor == dst => shape[*axis],
        SymExpr::Add(a, b) => eval_sym(a, shape, src, dst) + eval_sym(b, shape, src, dst),
        SymExpr::Sub(a, b) => eval_sym(a, shape, src, dst) - eval_sym(b, shape, src, dst),
        SymExpr::Mul(a, b) => eval_sym(a, shape, src, dst) * eval_sym(b, shape, src, dst),
        SymExpr::FloorDiv(a, b) => eval_sym(a, shape, src, dst) / eval_sym(b, shape, src, dst),
        SymExpr::CeilDiv(a, b) => {
            eval_sym(a, shape, src, dst).div_ceil(eval_sym(b, shape, src, dst))
        }
        SymExpr::Max(a, b) => eval_sym(a, shape, src, dst).max(eval_sym(b, shape, src, dst)),
        SymExpr::Min(a, b) => eval_sym(a, shape, src, dst).min(eval_sym(b, shape, src, dst)),
        other => panic!("unexpected sym in repack grid: {other:?}"),
    }
}

#[test]
fn repack_gguf_nvfp4_to_rows32_qualification_shape() {
    run_repack_parity("gguf_nvfp4", "nvfp4g16@rows32", [1, 17, 128], false);
}

#[test]
fn repack_gguf_nvfp4_to_rows32_record_port_multibatch() {
    run_repack_parity("gguf_nvfp4", "nvfp4g16@rows32", [2, 17, 128], true);
}

#[test]
fn repack_gguf_nvfp4_to_rows16_multibatch() {
    run_repack_parity("gguf_nvfp4", "nvfp4g16@rows16", [2, 17, 128], false);
}

#[test]
fn repack_gguf_nvfp4_to_mma16_partial_tile() {
    run_repack_parity("gguf_nvfp4", "nvfp4g16@mma16", [1, 17, 128], false);
}

#[test]
fn repack_gguf_nvfp4_to_mma16_fp4_mma_partial_tile() {
    run_repack_parity("gguf_nvfp4", "nvfp4g16a4@mma16", [1, 17, 128], false);
}

#[test]
fn repack_gguf_nvfp4_to_packet() {
    run_repack_parity("gguf_nvfp4", "nvfp4g16", [1, 5, 128], false);
}

#[test]
fn repack_gguf_q4k_to_rows32() {
    run_repack_parity("gguf_q4_k", "q4k@rows32", [1, 17, 512], false);
}

#[test]
fn repack_gguf_iq2_xs_records_to_mma16_parity_and_ptx() {
    // 1. Bit-exact CPU parity for all 3 RowPlaneContent::Records geometries:
    //    (16, 16) iq2xs@mma16, (32, 16) iq2xxs@mma16, (16, 12) iq1m@mma16.
    run_repack_parity("gguf_iq2_xs", "iq2xs@mma16", [1, 17, 512], false);
    run_repack_parity("gguf_iq2_xxs", "iq2xxs@mma16", [1, 17, 512], false);
    run_repack_parity("gguf_iq1_m", "iq1m@mma16", [1, 17, 512], false);

    // 2. Verify repack_weight (E=gguf_iq2_xs, U=iq2xs@mma16) compiles cleanly to PTX.
    let entry = instantiate_repack("gguf_iq2_xs", "iq2xs@mma16");
    let program = lift_entry(&entry, AdmitContract::Standard);
    let target = TargetContext {
        name: "cuda-sm86".to_string(),
        max_threads_per_cta: 1024,
        max_ctas_per_sm: 16,
        max_smem_bytes_per_cta: 99 * 1024,
        max_smem_bytes_per_sm: 102_400,
        max_regs_per_thread: 255,
        max_regs_per_sm: 65_536,
        reg_alloc_granularity: 4,
        supported_subgroup_sizes: [32, 32],
        supported_mmas: vec![],
        supports_in_dispatch_host_poll: true,
        supports_shared_u16: true,
        max_grid_dim: Some([2_147_483_647, 65_535, 65_535]),
    };
    let caps = TargetCapabilities {
        backend: BackendTarget::Cuda {
            sm_arch: 86,
            has_bf16: true,
            has_nvfp4_mma: false,
            has_dp4a: true,
        },
        batch_m: 1,
    };
    let artifact = seismic_schedule::schedule_program(&program, &target, caps)
        .expect("schedule repack_weight gguf_iq2_xs -> iq2xs@mma16 on CUDA");
    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    assert!(!kernels.is_empty());
    let mut ctx = LoweringContext::default().with_program(&program);
    let mut next_word = 0usize;
    for (ord, decl) in program.tensors.iter().enumerate() {
        ctx.abi.tensor_ordinals.insert(decl.id, ord);
        for ax in 0..decl.view.extents.len() {
            ctx.abi.extent_params.insert((decl.id, ax), next_word);
            next_word += 1;
        }
    }
    let emitter = seismic_codegen::ptx::PtxEmitter::new(
        seismic_codegen::ptx::PtxTarget::SM86,
        "repack_weight_iq2_xs_mma16",
        seismic_codegen::DirectLaunchAbi {
            buffer_count: program.tensors.len(),
            word_count: next_word,
        },
    );
    lower_scheduled_kernel(&emitter, kernels[0], &ctx)
        .expect("repack_weight gguf_iq2_xs -> iq2xs@mma16 must lower cleanly to PTX");
    let ptx = emitter.finish();
    assert!(
        ptx.contains(".visible .entry repack_weight_iq2_xs_mma16"),
        "expected PTX entry for repack_weight_iq2_xs_mma16"
    );
}

const ROUTED_COPY_SOURCE: &str = "\
fn routed_copy_test[S, D, L, N, K](
    source: &tensor[S, N, K] U,
    from_idx: &tensor[L] i32,
    to_idx: &tensor[L] i32,
    count: &tensor[1] i32,
    destination: &mut tensor[D, N, K] U,
):
    for entry in 0..L:
        let from = from_idx[entry]
        let to = to_idx[entry]
        if entry < count[0]:
            destination[to, :, :] = source[from, :, :]
";

fn run_packed_copy_parity(repr_name: &str, shape: [u64; 2], use_record_ports: bool) {
    let module = check_source(SourceSet::new(vec![SourceFile {
        path: "routed_copy_test.seismic".into(),
        text: ROUTED_COPY_SOURCE.into(),
    }]))
    .expect("check routed_copy_test source");
    let entry_info = &module.entries()[0];
    let repr = registry::representation(repr_name)
        .unwrap_or_else(|| panic!("unknown repr `{repr_name}`"));
    let bindings = ElementBindings::new().bind("U", repr);
    let entry = module
        .entry(entry_info.id, &bindings)
        .unwrap_or_else(|e| panic!("instantiate routed_copy_test({repr_name}): {e:?}"));

    let program = lift_entry(&entry, AdmitContract::Standard);
    let (target, caps) = cpu_target_and_caps();
    let artifact = schedule_program_with_options(
        &program,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
    )
    .expect("schedule routed_copy_test");
    let kernel = artifact
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("scheduled kernel");

    let param_tids: Vec<TensorId> = program
        .params
        .iter()
        .map(|p| match *p {
            RegionParam::Tensor(tid) => tid,
            _ => panic!("expected tensor param"),
        })
        .collect();
    let [src_tid, from_tid, to_tid, count_tid, dst_tid] = [
        param_tids[0],
        param_tids[1],
        param_tids[2],
        param_tids[3],
        param_tids[4],
    ];

    let s_dim = 3u64;
    let d_dim = 4u64;
    let l_dim = 3u64;
    let [n_dim, k_dim] = shape;

    let mut ctx = LoweringContext::default().with_program(&program);
    for (ord, &tid) in param_tids.iter().enumerate() {
        ctx.abi.tensor_ordinals.insert(tid, ord);
    }
    // Parameter words: 0=S, 1=D, 2=L, 3=N, 4=K.
    ctx.abi.extent_params.insert((src_tid, 0), 0);
    ctx.abi.extent_params.insert((src_tid, 1), 3);
    ctx.abi.extent_params.insert((src_tid, 2), 4);
    ctx.abi.extent_params.insert((from_tid, 0), 2);
    ctx.abi.extent_params.insert((to_tid, 0), 2);
    ctx.abi.extent_params.insert((dst_tid, 0), 1);
    ctx.abi.extent_params.insert((dst_tid, 1), 3);
    ctx.abi.extent_params.insert((dst_tid, 2), 4);
    if use_record_ports {
        ctx.abi.record_port_tensors.insert(src_tid);
        ctx.abi.record_port_tensors.insert(dst_tid);
    }

    // Verify MSL Metal 3.2 lowering succeeds cleanly.
    let msl = MslEmitter::new(MslVersion::Metal3_2, "routed_copy_test", ctx.direct_launch_abi());
    lower_scheduled_kernel(&msl, kernel, &ctx).expect("MSL Metal 3.2 lowering");
    let msl_src = msl.finish();
    assert!(msl_src.contains("kernel void routed_copy_test"));

    // Lower to CpuSimdEmitter for in-process bit-exact execution.
    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "routed_copy_test");
    lower_scheduled_kernel(&cpu, kernel, &ctx).expect("CPU SIMD lowering");

    let record_bytes = registry::canonical_bytes(repr, &[n_dim, k_dim])
        .expect("canonical record bytes") as usize;
    let src_records: Vec<Vec<u8>> = (0..s_dim as usize)
        .map(|s| {
            (0..record_bytes)
                .map(|i| ((i.wrapping_mul(29)) ^ (s.wrapping_mul(73)).wrapping_add(17)) as u8)
                .collect()
        })
        .collect();

    // Copy 2 of 3 entries: source[2] -> dst[1], source[0] -> dst[3]; leave dst[0], dst[2] untouched (0x55).
    let from_vals: [i32; 3] = [2, 0, 1];
    let to_vals: [i32; 3] = [1, 3, 2];
    let count_vals: [i32; 1] = [2];

    let mut mem = CpuExecMemory::new();
    mem.set_bytes(
        1,
        from_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    );
    mem.set_bytes(2, to_vals.iter().flat_map(|v| v.to_le_bytes()).collect());
    mem.set_bytes(3, count_vals.iter().flat_map(|v| v.to_le_bytes()).collect());

    if use_record_ports {
        let mut src_table = Vec::with_capacity((s_dim as usize) * 8);
        for s in 0..s_dim as usize {
            let ord = 10 + s;
            mem.set_bytes(ord, src_records[s].clone());
            let addr = ((ord as u64) + 1) << 32;
            src_table.extend_from_slice(&addr.to_le_bytes());
        }
        mem.set_bytes(0, src_table);

        let mut dst_table = Vec::with_capacity((d_dim as usize) * 8);
        for d in 0..d_dim as usize {
            let ord = 20 + d;
            mem.set_bytes(ord, vec![0x55u8; record_bytes]);
            let addr = ((ord as u64) + 1) << 32;
            dst_table.extend_from_slice(&addr.to_le_bytes());
        }
        mem.set_bytes(4, dst_table);
    } else {
        let mut src_flat = Vec::with_capacity((s_dim as usize) * record_bytes);
        for rec in &src_records {
            src_flat.extend_from_slice(rec);
        }
        mem.set_bytes(0, src_flat);
        mem.set_bytes(4, vec![0x55u8; (d_dim as usize) * record_bytes]);
    }

    fn eval_copy_sym(
        sym: &seismic_loop_ir::SymExpr,
        dims: &std::collections::HashMap<(TensorId, usize), u64>,
    ) -> u64 {
        use seismic_loop_ir::SymExpr;
        match sym {
            SymExpr::Const(v) => (*v).max(0) as u64,
            SymExpr::Extent { tensor, axis } => dims[&(*tensor, *axis)],
            SymExpr::Add(a, b) => eval_copy_sym(a, dims) + eval_copy_sym(b, dims),
            SymExpr::Sub(a, b) => eval_copy_sym(a, dims) - eval_copy_sym(b, dims),
            SymExpr::Mul(a, b) => eval_copy_sym(a, dims) * eval_copy_sym(b, dims),
            SymExpr::FloorDiv(a, b) => eval_copy_sym(a, dims) / eval_copy_sym(b, dims),
            SymExpr::CeilDiv(a, b) => eval_copy_sym(a, dims).div_ceil(eval_copy_sym(b, dims)),
            SymExpr::Max(a, b) => eval_copy_sym(a, dims).max(eval_copy_sym(b, dims)),
            SymExpr::Min(a, b) => eval_copy_sym(a, dims).min(eval_copy_sym(b, dims)),
            other => panic!("unexpected sym in routed_copy grid: {other:?}"),
        }
    }
    let mut dims = std::collections::HashMap::new();
    dims.insert((src_tid, 0), s_dim);
    dims.insert((src_tid, 1), n_dim);
    dims.insert((src_tid, 2), k_dim);
    dims.insert((from_tid, 0), l_dim);
    dims.insert((to_tid, 0), l_dim);
    dims.insert((count_tid, 0), 1);
    dims.insert((dst_tid, 0), d_dim);
    dims.insert((dst_tid, 1), n_dim);
    dims.insert((dst_tid, 2), k_dim);

    let seismic_schedule::DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kernel.grid() else {
        panic!("expected Direct dispatch grid");
    };
    let gx = eval_copy_sym(gx_sym, &dims) as u32;
    let gy = eval_copy_sym(gy_sym, &dims) as u32;
    let gz = eval_copy_sym(gz_sym, &dims) as u32;
    let block = kernel.block();
    let lanes = CpuIsa::ArmNeonSdot.native_simd_lanes();

    for bz in 0..gz {
        for by in 0..gy {
            for bx in 0..gx {
                let mut tx = 0u32;
                while tx < block[0] {
                    let mut params = CpuExecParams::default();
                    params.u32_params.insert(0, s_dim as u32);
                    params.u32_params.insert(1, d_dim as u32);
                    params.u32_params.insert(2, l_dim as u32);
                    params.u32_params.insert(3, n_dim as u32);
                    params.u32_params.insert(4, k_dim as u32);
                    params.ctaid = [bx, by, bz];
                    params.tid_base = tx;
                    cpu.execute(&mut mem, &params)
                        .expect("CPU execute routed_copy_test");
                    tx += lanes;
                }
            }
        }
    }

    let untouched = vec![0x55u8; record_bytes];
    let expected_records: [&[u8]; 4] = [&untouched, &src_records[2], &untouched, &src_records[0]];
    for d in 0..d_dim as usize {
        let actual: &[u8] = if use_record_ports {
            mem.bytes(20 + d).unwrap()
        } else {
            &mem.bytes(4).unwrap()[d * record_bytes..(d + 1) * record_bytes]
        };
        if actual != expected_records[d] {
            let first_diff = actual
                .iter()
                .zip(expected_records[d])
                .position(|(a, b)| a != b)
                .unwrap();
            panic!(
                "packed copy {repr_name} (shape={shape:?}, record_ports={use_record_ports}) \
                 dst[{d}] differs at byte {first_diff}: actual=0x{:02x}, expected=0x{:02x}",
                actual[first_diff], expected_records[d][first_diff]
            );
        }
    }
}

#[test]
fn packed_copy_nvfp4_rows32_record_ports() {
    run_packed_copy_parity("nvfp4g16@rows32", [17, 128], true);
}

#[test]
fn packed_copy_nvfp4_rows32_contiguous() {
    run_packed_copy_parity("nvfp4g16@rows32", [32, 144], false);
}

#[test]
fn packed_copy_nvfp4_mma16_record_ports() {
    run_packed_copy_parity("nvfp4g16@mma16", [17, 128], true);
}

#[test]
fn packed_copy_mxfp8_rows32_record_ports() {
    run_packed_copy_parity("mxfp8g32@rows32", [19, 128], true);
}

#[test]
fn packed_copy_q4k_rows16_record_ports() {
    run_packed_copy_parity("q4k@rows16", [13, 512], true);
}

#[test]
fn packed_copy_packet_layout_record_ports() {
    run_packed_copy_parity("nvfp4g16", [7, 128], true);
}

#[test]
fn repack_gguf_q8_0_large_vocab_grid_within_65535_and_parity() {
    // 1. Verify grid.y <= 65535 and grid.z <= 65535 at R=128000, C=2048 (and 248320).
    let entry = instantiate_repack("gguf_q8_0", "q8g32s");
    let program = lift_entry(&entry, AdmitContract::Standard);
    let (target, caps) = cpu_target_and_caps();
    let artifact = schedule_program_with_options(
        &program,
        &target,
        caps,
        &ScheduleProgramOptions::for_tests(),
    )
    .expect("schedule repack_weight gguf_q8_0 -> q8g32s");
    let kernel = artifact
        .step_graph()
        .nodes()
        .iter()
        .find_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .expect("scheduled kernel");
    let src_tid = match program.params[0] {
        RegionParam::Tensor(tid) => tid,
        _ => panic!("expected tensor param"),
    };
    let dst_tid = match program.result {
        RegionValue::Tensor(tid) => tid,
        _ => panic!("expected tensor result"),
    };
    let seismic_schedule::DispatchGrid::Direct([gx_sym, gy_sym, gz_sym]) = kernel.grid() else {
        panic!("expected Direct dispatch grid");
    };
    for shape in [[1u64, 128_000, 2048], [1u64, 248_320, 2048]] {
        let gx = eval_sym(gx_sym, &shape, src_tid, dst_tid);
        let gy = eval_sym(gy_sym, &shape, src_tid, dst_tid);
        let gz = eval_sym(gz_sym, &shape, src_tid, dst_tid);
        assert!(
            gy <= 65_535 && gz <= 65_535,
            "repack_weight gguf_q8_0 shape={shape:?} must satisfy grid.y={gy} <= 65535 && grid.z={gz} <= 65535"
        );
        assert_eq!(gy, 1);
        assert_eq!(gz, 1);
        assert_eq!(gx, shape[0] * shape[1]);
    }

    // Verify Vulkan SPIR-V lowering succeeds cleanly for the linearized kernel.
    let mut ctx = LoweringContext::default().with_program(&program);
    ctx.abi.tensor_ordinals.insert(src_tid, 0);
    ctx.abi.tensor_ordinals.insert(dst_tid, 1);
    for axis in 0..3 {
        ctx.abi.extent_params.insert((src_tid, axis), axis);
        ctx.abi.extent_params.insert((dst_tid, axis), axis);
    }
    let spirv = seismic_codegen::spirv::SpirvEmitter::new(
        seismic_codegen::spirv::SpirvTarget::vulkan_1_3(),
        "repack_weight",
     ctx.direct_launch_abi(), );
    lower_scheduled_kernel(&spirv, kernel, &ctx).expect("SPIR-V Vulkan 1.3 lowering");
    let spirv_mod = spirv.finish();
    assert!(!spirv_mod.words.is_empty(), "expected non-empty SPIR-V module");

    // 2. Bit-exact CPU oracle parity for linearized 3D mapping (multi-batch + non-power-of-2 rows).
    run_repack_parity("gguf_q8_0", "q8g32s@rows16", [2, 37, 128], false);
    run_repack_parity("gguf_q8_0", "q8g32s@rows32", [2, 37, 128], false);
    run_repack_parity("gguf_nvfp4", "nvfp4g16", [2, 37, 128], false);
}
