//! Live-silicon CPU SIMD (x86_64 AVX-512 & ARM64 NEON) parity, sentinel-guard,
//! and BEFORE vs AFTER hardware-floor benchmark suite running strictly through
//! the single-owner Seismic `lower_scheduled_kernel` -> `CpuSimdEmitter` ->
//! native C11+SIMD `dlopen` pipeline.

#![cfg(unix)]

#[path = "support/cpu.rs"]
mod support;

use std::time::Instant;

use seismic_codegen::cpu::CpuIsa;
use seismic_codegen::lower::LoweringContext;
use support::{verify_f32_parity, CpuDirectRunner, GuardedF32Buffer};
use seismic_loop_ir::{
    Block, ControlScopeId, LoopProgram, PrecisionContract, RegionValue, StmtId, SymExpr, TensorId,
    ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    CpuArchKind, DType, DecodePlacement, DeviceCapabilities, DeviceSpec, DialectVersionFloor,
    EmpiricalRateInterval, EmpiricalServiceRate, ExecutableOperandRecipe, HardExecutionLimits,
    HardwareServiceKind, HostNode, MatrixElem, MemoryBackingKind, MemoryLevelSpec,
    OnChipHierarchySpec, OperandFormat, OperandView, PhysicalIdentity, RateUnits,
    StorageCapabilities, SubgroupContract, SubgroupOps, TimingBoundary,
};
use seismic_schedule::{
    DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge,
    ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode, ValueResidency,
};

fn fill_deterministic(len: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..len {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((x >> 40) as i32) - (1 << 23);
        out.push((bits as f32) * (1.0 / ((1u32 << 23) as f32)));
    }
    out
}

fn choose_cpu_tile(isa: CpuIsa, m: u32, n: u32, k: u32) -> (u32, u32, u32) {
    let (tile_m, tile_n) = if m >= 16 {
        match isa {
            CpuIsa::X86Avx512Vnni => (32u32.min(m), 24u32.min(n).max(1)),
            CpuIsa::ArmNeonSdot | CpuIsa::ArmSme2 => (32u32.min(m), 32u32.min(n).max(1)),
        }
    } else {
        (m.min(4).max(1), 16u32.min(n).max(1))
    };
    let tile_k = k.clamp(1, 512);
    (tile_m, tile_n, tile_k)
}

fn build_f32_contract_kernel(
    isa: CpuIsa,
    m: u32,
    n: u32,
    k: u32,
) -> (ScheduledKernel, LoweringContext, [u32; 3]) {
    let lanes = isa.native_simd_lanes();
    let (tile_m, tile_n, tile_k) = choose_cpu_tile(isa, m, n, k);
    let exact = |v: f64, u: RateUnits| {
        EmpiricalRateInterval::try_known(v, v, v, u, 16).expect("valid interval")
    };
    let arch = match isa {
        CpuIsa::X86Avx512Vnni => CpuArchKind::X86_64,
        CpuIsa::ArmNeonSdot | CpuIsa::ArmSme2 => CpuArchKind::Aarch64,
    };
    let target = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xC1; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
            matrix_atoms: vec![],
            packed_dots: vec![],
            storage: StorageCapabilities {
                workgroup_16bit: true,
                ..StorageCapabilities::default()
            },
            float_controls: Default::default(),
            execution_mode_edges: vec![],
        },
        HardExecutionLimits {
            max_threads_per_cta: lanes,
            max_local_size: [lanes, lanes, lanes],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 1,
                max_warps_per_sm: 1,
                max_regs_per_thread: 32,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 1,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65535, 65535, 65535],
            min_buffer_alignment_bytes: 64,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa { arch, simd_lanes: lanes },
        OnChipHierarchySpec {
            memory_levels: vec![
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Workgroup,
                    level_name: "workgroup".into(),
                    backing: MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(64 * 1024),
                    effective_knee_bytes: Some(32 * 1024),
                    shared_pool_id: None,
                    sustained_bw: exact(800.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(5.0, RateUnits::NsPerEvent),
                },
                MemoryLevelSpec {
                    role: seismic_operand::MemoryLevelRole::Dram,
                    level_name: "dram".into(),
                    backing: MemoryBackingKind::Dedicated,
                    capacity_bytes: None,
                    effective_knee_bytes: None,
                    shared_pool_id: None,
                    sustained_bw: exact(100.0, RateUnits::BytesPerNs),
                    loaded_latency_ns: exact(80.0, RateUnits::NsPerEvent),
                },
            ],
            shared_pools: vec![],
            service_rates: vec![EmpiricalServiceRate {
                service: HardwareServiceKind::VectorCompute,
                operation: "fp32_fma".into(),
                timing_boundary: TimingBoundary::Device,
                rate: exact(1500.0, RateUnits::OpsPerNs),
                intercept_ns: None,
            }],
            barrier_overhead_ns: exact(5.0, RateUnits::NsPerEvent),
            launch_overhead_ns: exact(500.0, RateUnits::NsPerEvent),
            mode_edge_timings: vec![],
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: (0..16).collect(),
        },
    )
    .expect("valid CPU DeviceSpec");
    let mapping = ExecutionMapping::CpuSimd {
        worker_axis: 0,
        simd_axis: 1,
        simd_lanes: lanes,
    };
    let f32_fmt = OperandFormat::from_registry_name("f32").expect("f32 format");
    let recipe = ExecutableOperandRecipe::try_new(
        f32_fmt,
        OperandView::DirectNative(MatrixElem::F32),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    )
    .expect("valid F32 DirectNative recipe");
    let prog = LoopProgram {
        source_hash: 0xC900_51AE,
        params: vec![],
        tensors: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Contraction,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
    };
    let graph = ScheduledGraph {
        nodes: vec![ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![StmtId(0)],
                recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                tile_m,
                tile_n,
                tile_k,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping,
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        }],
    };
    let budget = ResourceBudget {
        regs_per_thread: 16,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
    };
    let grid = [n.div_ceil(tile_n), m.div_ceil(tile_m), 1];
    let mut pb = PlanBuilder::new(&prog, target);
    pb.push_kernel(
        graph,
        DispatchGrid::Direct([
            SymExpr::Const(i64::from(grid[0])),
            SymExpr::Const(i64::from(grid[1])),
            SymExpr::Const(1),
        ]),
        [lanes, 1, 1],
        budget,
    )
    .expect("valid CPU scheduled kernel");
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("artifact finishes cleanly");
    let kernel = match &artifact.step_graph().nodes()[0] {
        StepNode::Kernel(k) => k.clone(),
        other => panic!("expected Kernel node, got {other:?}"),
    };
    let mut ctx = LoweringContext {
                      abi: seismic_codegen::lower::AbiLayout {
                          m_extent: Some(m),
                          k_extent: Some(k),
                          n_extent: Some(n),
                          ..seismic_codegen::lower::AbiLayout::default()
                      },
                      ..Default::default()
                  };
    ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
    ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
    ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
    ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
    ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
    (kernel, ctx, grid)
}

/// Scalar F32 reference contraction `C[M, N] = A[M, K] * B^T[N, K]`.
fn scalar_ref_gemm_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc = a_row[kk].mul_add(b_row[kk], acc);
            }
            c_row[j] = acc;
        }
    }
}

/// Verify selected rows of `actual` against F64-accumulated scalar reference.
fn verify_rows_f64_ref_bt(
    a: &[f32],
    b: &[f32],
    actual: &[f32],
    n: usize,
    k: usize,
    rows: &[usize],
) -> f32 {
    let mut max_err = 0.0f32;
    for &i in rows {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += (a_row[kk] as f64) * (b_row[kk] as f64);
            }
            let want = acc as f32;
            let got = actual[i * n + j];
            assert!(!got.is_nan(), "NaN at ({i}, {j})");
            let err = (got - want).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

#[test]
fn live_cpu_floor_prefill_and_decode_parity_and_bench() {
    let runner = CpuDirectRunner::new();
    let info = runner.device_info();
    let isa = info.isa.expect("host CPU must support a CpuSimdEmitter ISA");
    let lanes = isa.native_simd_lanes();
    eprintln!(
        "\n=== LIVE CPU HARDWARE-FLOOR BENCHMARK (via lower_scheduled_kernel -> CpuSimdEmitter) ===\narch={} isa={:?} logical_cores={} avx512vnni={} avx512f={} avx2={} neon={} dotprod={}",
        info.arch, isa, info.logical_cores, info.has_avx512vnni, info.has_avx512f, info.has_avx2, info.has_neon, info.has_neon_dotprod
    );

    // ------------------------------------------------------------------------
    // 1. Odd-tail Guarded Parity: 77x133x128 (Prefill) & 1x133x127 (Decode)
    // ------------------------------------------------------------------------
    for &(m, n, k, label) in &[
        (77usize, 133usize, 128usize, "Prefill 77x133x128"),
        (1usize, 133usize, 127usize, "Decode  1x133x127 "),
    ] {
        let a = fill_deterministic(m * k, 101 + m as u64);
        let b = fill_deterministic(n * k, 202 + n as u64);
        let mut expected = vec![0.0f32; m * n];
        scalar_ref_gemm_bt(&a, &b, &mut expected, m, n, k);

        let (sk, ctx, grid) = build_f32_contract_kernel(isa, m as u32, n as u32, k as u32);
        let (compiled, timing) = runner
            .compile_scheduled_kernel(&format!("live_odd_{m}x{n}x{k}"), &sk, &ctx)
            .expect("compile odd-tail contraction");
        assert!(
            compiled.compiler_warnings().is_empty(),
            "zero compiler warnings required, got:\n{}",
            compiled.compiler_warnings()
        );

        let mut guarded = GuardedF32Buffer::new(m * n, 64);
        let bufs = [
            a.as_ptr() as u64,
            b.as_ptr() as u64,
            unsafe { guarded.data.as_mut_ptr().add(guarded.guard_elems) as u64 },
        ];
        unsafe {
            runner.launch_grid_parallel(&compiled, &bufs, &[], grid, lanes);
        }
        let payload = guarded
            .verify_and_payload(&guarded.data)
            .expect("sentinels intact on odd-tail contraction");
        let max_err =
            verify_f32_parity(payload, &expected, 1e-4, 1e-4).expect("odd-tail parity");
        eprintln!(
            "[PARITY ] {label}: max_err={max_err:.3e} sentinels=OK warnings=0 compile_ms={:.1}",
            timing.total_compile_ns() / 1e6
        );
    }

    // ------------------------------------------------------------------------
    // 2. Prefill GEMM Floor: 128x2048x2048 & 512x4096x4096
    // ------------------------------------------------------------------------
    for &(m, n, k, warmup, iters, bench_before) in &[
        (128usize, 2048usize, 2048usize, 2u32, 7u32, true),
        (512usize, 4096usize, 4096usize, 1u32, 5u32, false),
    ] {
        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
        let a = fill_deterministic(m * k, 1000 + m as u64);
        let b = fill_deterministic(n * k, 2000 + n as u64);

        let (sk, ctx, grid) = build_f32_contract_kernel(isa, m as u32, n as u32, k as u32);
        let (compiled, _) = runner
            .compile_scheduled_kernel(&format!("bench_prefill_{m}x{n}x{k}"), &sk, &ctx)
            .expect("compile prefill contraction");
        assert!(compiled.compiler_warnings().is_empty());

        let mut guarded = GuardedF32Buffer::new(m * n, 64);
        let bufs = [
            a.as_ptr() as u64,
            b.as_ptr() as u64,
            unsafe { guarded.data.as_mut_ptr().add(guarded.guard_elems) as u64 },
        ];

        let before_gflops = if bench_before {
            let mut c_ref = vec![0.0f32; m * n];
            let t0 = Instant::now();
            scalar_ref_gemm_bt(&a, &b, &mut c_ref, m, n, k);
            let dt_ns = t0.elapsed().as_secs_f64() * 1e9;
            Some(flops / dt_ns)
        } else {
            None
        };

        let st_ns = if m <= 128 {
            Some(unsafe {
                runner
                    .launch_grid_single_thread_timed(
                        &compiled,
                        &bufs,
                        &[],
                        grid,
                        lanes,
                        1,
                        3,
                    )
                    .expect("1T prefill timed")
            })
        } else {
            None
        };

        let mt_ns = unsafe {
            runner
                .launch_grid_parallel_timed(
                    &compiled,
                    &bufs,
                    &[],
                    grid,
                    lanes,
                    warmup,
                    iters,
                )
                .expect("MT prefill timed")
        };
        let payload = guarded
            .verify_and_payload(&guarded.data)
            .expect("sentinels intact");
        let sample_rows = [0usize, m / 2, m - 1];
        let max_err = verify_rows_f64_ref_bt(&a, &b, payload, n, k, &sample_rows);
        assert!(max_err < 1e-2, "prefill {m}x{n}x{k} max_err={max_err:e}");

        let mt_gflops = flops / mt_ns;
        let st_str = st_ns
            .map(|ns| format!("{:.2} GFLOP/s", flops / ns))
            .unwrap_or_else(|| "n/a".to_string());
        let before_str = before_gflops
            .map(|g| format!("{g:.2} GFLOP/s ({:.1}x speedup)", mt_gflops / g))
            .unwrap_or_else(|| "skipped".to_string());

        eprintln!(
            "[PREFILL] {m}x{n}x{k}: BEFORE={before_str} | AFTER_1T={st_str} | AFTER_{}T={mt_gflops:.2} GFLOP/s ({:.3} ms) | max_err={max_err:.3e}",
            runner.num_workers(),
            mt_ns / 1e6
        );
    }

    // ------------------------------------------------------------------------
    // 3. Decode GEMV Bandwidth Floor: 1x4096x4096, 4x4096x4096, 1x4096x14336
    // ------------------------------------------------------------------------
    for &(m, n, k, warmup, iters, bench_before) in &[
        (1usize, 4096usize, 4096usize, 3u32, 15u32, true),
        (4usize, 4096usize, 4096usize, 2u32, 9u32, false),
        (1usize, 4096usize, 14336usize, 2u32, 9u32, false),
    ] {
        let bytes = ((m * k + n * k + m * n) * std::mem::size_of::<f32>()) as f64;
        let x = fill_deterministic(m * k, 5000 + m as u64);
        let w = fill_deterministic(n * k, 6000 + k as u64);

        let (sk, ctx, grid) = build_f32_contract_kernel(isa, m as u32, n as u32, k as u32);
        let (compiled, _) = runner
            .compile_scheduled_kernel(&format!("bench_decode_{m}x{n}x{k}"), &sk, &ctx)
            .expect("compile decode contraction");
        assert!(compiled.compiler_warnings().is_empty());

        let mut guarded = GuardedF32Buffer::new(m * n, 64);
        let bufs = [
            x.as_ptr() as u64,
            w.as_ptr() as u64,
            unsafe { guarded.data.as_mut_ptr().add(guarded.guard_elems) as u64 },
        ];

        let before_gbs = if bench_before {
            let mut y_ref = vec![0.0f32; m * n];
            let t0 = Instant::now();
            scalar_ref_gemm_bt(&x, &w, &mut y_ref, m, n, k);
            let dt_ns = t0.elapsed().as_secs_f64() * 1e9;
            Some(bytes / dt_ns)
        } else {
            None
        };

        let st_ns = unsafe {
            runner
                .launch_grid_single_thread_timed(
                    &compiled,
                    &bufs,
                    &[],
                    grid,
                    lanes,
                    1,
                    3,
                )
                .expect("1T decode timed")
        };
        let mt_ns = unsafe {
            runner
                .launch_grid_parallel_timed(
                    &compiled,
                    &bufs,
                    &[],
                    grid,
                    lanes,
                    warmup,
                    iters,
                )
                .expect("MT decode timed")
        };

        let payload = guarded
            .verify_and_payload(&guarded.data)
            .expect("sentinels intact on decode");
        let rows: Vec<usize> = (0..m).collect();
        let max_err = verify_rows_f64_ref_bt(&x, &w, payload, n, k, &rows);
        assert!(max_err < 1e-2, "decode {m}x{n}x{k} max_err={max_err:e}");

        let st_gbs = bytes / st_ns;
        let mt_gbs = bytes / mt_ns;
        let before_str = before_gbs
            .map(|g| format!("{g:.2} GB/s ({:.1}x speedup)", mt_gbs / g))
            .unwrap_or_else(|| "skipped".to_string());

        eprintln!(
            "[DECODE ] {m}x{n}x{k} (W={:.1} MB): BEFORE={before_str} | AFTER_1T={st_gbs:.2} GB/s | AFTER_{}T={mt_gbs:.2} GB/s ({:.3} ms) | max_err={max_err:.3e}",
            (n * k * 4) as f64 / (1024.0 * 1024.0),
            runner.num_workers(),
            mt_ns / 1e6
        );
    }
}

#[test]
fn live_cpu_typed_contraction_soundness_and_equivalent_spelling() {
    use seismic_codegen::cpu::CpuSimdEmitter;
    use seismic_codegen::{SimtBuilder, SimtCmp};

    let runner = CpuDirectRunner::new();
    let info = runner.device_info();
    let isa = info.isa.expect("host CPU must support a CpuSimdEmitter ISA");
    let lanes = isa.native_simd_lanes();

    // 1. Soundness witness: dot product followed by `assign_f32(sum, 0.0)`
    // before store MUST store `0.0` (never hijacked by the floor fast path).
    {
        let k = 64u32;
        let n = 8u32;
        let emitter = CpuSimdEmitter::new(isa, "live_soundness_zero_before_store");
        let tid = emitter.tid_x();
        let cta_x = emitter.ctaid_x();
        let cta_y = emitter.ctaid_y();
        let a_base = emitter.load_buf_base(0);
        let b_base = emitter.load_buf_base(1);
        let c_base = emitter.load_buf_base(2);

        let k_lim = emitter.const_u32(k);
        let row_bytes = emitter.mul_u32(k_lim, emitter.const_u32(4));
        let a_row = emitter.add_base_u64(a_base, emitter.mul_wide_u32(cta_y, row_bytes));
        let b_row = emitter.add_base_u64(b_base, emitter.mul_wide_u32(cta_x, row_bytes));
        let acc = emitter.alloc_f32(emitter.const_f32(0.0));
        emitter
            .for_loop_u32(tid, k_lim, emitter.const_u32(lanes), None, |b, kk| {
                let off = b.shl_u32(kk, b.const_u32(2));
                let next = b.fma_f32(b.ld_global_f32(a_row, off), b.ld_global_f32(b_row, off), acc);
                b.assign_f32(acc, next);
                Ok(())
            })
            .expect("dot loop lowers");
        let mut sum = acc;
        let mut off = lanes / 2;
        while off > 0 {
            let other = emitter.shfl_bfly_f32(sum, off);
            sum = emitter.add_f32(sum, other);
            off /= 2;
        }
        let is_lane0 = emitter.cmp_u32(SimtCmp::Eq, tid, emitter.const_u32(0));
        let out_off = emitter.mul_u32(
            emitter.add_u32(emitter.mul_u32(cta_y, emitter.const_u32(n)), cta_x),
            emitter.const_u32(4),
        );
        let zero = emitter.const_f32(0.0);
        emitter
            .if_else(
                is_lane0,
                |b| {
                    b.assign_f32(sum, zero);
                    b.st_global_f32(c_base, out_off, sum);
                    Ok(())
                },
                |_| Ok(()),
            )
            .expect("store guard lowers");

        let compiled = emitter.compile_native().expect("compile soundness witness");
        assert!(
            compiled.compiler_warnings().is_empty(),
            "zero compiler warnings required, got:\n{}",
            compiled.compiler_warnings()
        );

        let a = vec![1.5f32; 2 * k as usize];
        let b = vec![2.5f32; n as usize * k as usize];
        let mut c = vec![42.0f32; 2 * n as usize];
        let bufs = [a.as_ptr() as u64, b.as_ptr() as u64, c.as_mut_ptr() as u64];
        unsafe {
            runner.launch_grid_parallel(&compiled, &bufs, &[], [n, 2, 1], lanes);
        }
        for (idx, &v) in c.iter().enumerate() {
            assert_eq!(
                v, 0.0,
                "live soundness witness at idx {idx} expected 0.0, got {v}"
            );
        }
    }

    // 2. Equivalent address spelling: runtime ParamWord K/N via `extent_params`
    // and remapped buffer ordinals lower through the typed contraction op and
    // match F32 reference with `max_err <= 1e-4`.
    {
        let (m, n, k) = (29usize, 51usize, 73usize);
        let a = fill_deterministic(m * k, 777);
        let b = fill_deterministic(n * k, 888);
        let mut expected = vec![0.0f32; m * n];
        scalar_ref_gemm_bt(&a, &b, &mut expected, m, n, k);

        let (sk, _, grid) = build_f32_contract_kernel(isa, m as u32, n as u32, k as u32);
        let mut ctx = LoweringContext::default();
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
        // Runtime ParamWords for A[M, K] (M -> word 2, K -> word 0) and B[N, K] (N -> word 1, K -> word 0).
        ctx.abi.param_words.insert(ValId(10), 0); // word 0 = K
        ctx.abi.param_words.insert(ValId(11), 1); // word 1 = N
        ctx.abi.param_words.insert(ValId(12), 2); // word 2 = M
        ctx.abi.tensor_extents.insert(
            TensorId(0),
            vec![SymExpr::Param(ValId(12)), SymExpr::Param(ValId(10))],
        );
        ctx.abi.tensor_extents.insert(
            TensorId(1),
            vec![SymExpr::Param(ValId(11)), SymExpr::Param(ValId(10))],
        );
        ctx.abi.tensor_extents.insert(
            TensorId(2),
            vec![SymExpr::Param(ValId(12)), SymExpr::Param(ValId(11))],
        );
        // Non-default buffer ordinal mapping: A -> 2, B -> 0, C -> 1.
        ctx.abi.tensor_ordinals.insert(TensorId(0), 2);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(2), 1);

        let (compiled, _) = runner
            .compile_scheduled_kernel("live_equiv_spelling", &sk, &ctx)
            .expect("compile equivalent-spelling contraction");
        assert!(compiled.compiler_warnings().is_empty());

        let mut guarded = GuardedF32Buffer::new(m * n, 64);
        let bufs = [
            b.as_ptr() as u64,
            unsafe { guarded.data.as_mut_ptr().add(guarded.guard_elems) as u64 },
            a.as_ptr() as u64,
        ];
        let words = [k as u64, n as u64, m as u64];
        unsafe {
            runner.launch_grid_parallel(&compiled, &bufs, &words, grid, lanes);
        }
        let payload = guarded
            .verify_and_payload(&guarded.data)
            .expect("sentinels intact on equivalent-spelling contraction");
        let max_err = verify_f32_parity(payload, &expected, 1e-4, 1e-4)
            .expect("equivalent-spelling parity <= 1e-4");
        eprintln!("[EQUIV  ] {m}x{n}x{k} (ParamWord + remapped ordinals): max_err={max_err:.3e} sentinels=OK");
    }
}
