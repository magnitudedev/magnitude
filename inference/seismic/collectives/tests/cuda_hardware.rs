//! Multi-GPU CUDA hardware verification tests for `seismic-topology`,
//! `seismic-cuda`, and `seismic-collectives`.
//!
//! Automatically skips on hosts with fewer than 2 CUDA devices so local
//! single-GPU / macOS test runs stay green.

use seismic_collectives::{
    bf16_bits_to_f32, f32_to_bf16_bits_rn, f32_to_f16_bits_rn, measure_links,
    reference_allreduce_sum, CollectiveDType, CollectiveGroup, CollectiveWirePrecision,
    CudaCollectiveConfig, HostSyncMode, LinkParticipant, MeasureLinksOptions, ReduceRounding,
    ReduceWriteMode, StreamCollectiveTicket,
};
use seismic_measure::HeldStore;
use seismic_topology::{
    BackendName, Identity, InterconnectKind, PhysicalIdentity, StoreKind,
};
use std::sync::{Mutex, MutexGuard};

fn gpu_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn cuda_gpu_count() -> u32 {
    let count = seismic_cuda::device_count().unwrap_or(0);
    if count >= 2 {
        seismic_lang::registry::test_device_reached("2-GPU CUDA collectives hardware test");
    }
    count
}

fn fill_pattern(dtype: CollectiveDType, count: usize, rank: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count * dtype.element_bytes());
    for i in 0..count {
        // Non-trivial signed values to exercise FP32 rank-order accumulation and rounding.
        let v = (((i as f32) * 0.0137 + (rank as f32) * 1.25).sin()) * 3.5
            + if rank == 0 { 0.125 } else { -0.0625 };
        match dtype {
            CollectiveDType::F32 => bytes.extend_from_slice(&v.to_le_bytes()),
            CollectiveDType::F16 => bytes.extend_from_slice(&f32_to_f16_bits_rn(v).to_le_bytes()),
            CollectiveDType::Bf16 => bytes.extend_from_slice(&f32_to_bf16_bits_rn(v).to_le_bytes()),
        }
    }
    bytes
}

#[test]
fn topology_discovers_pairwise_gpu_transfer_paths() {
    if cuda_gpu_count() < 2 {
        eprintln!("skipping: requires >= 2 CUDA GPUs");
        return;
    }

    let mut diagnostics = Vec::new();
    let cuda_reports: Vec<_> = seismic_cuda::topology::describe(&mut diagnostics)
        .into_iter()
        .map(|(report, _)| report)
        .collect();
    assert!(
        cuda_reports.len() >= 2,
        "expected >= 2 CUDA reports, got {} (diagnostics: {diagnostics:?})",
        cuda_reports.len()
    );
    for report in &cuda_reports {
        assert_eq!(
            report.peers.len(),
            cuda_reports.len() - 1,
            "each CUDA device must report peer capabilities to all other CUDA devices"
        );
    }

    let mut reports = seismic_topology::fixtures::rtx3090_host();
    reports.cuda = cuda_reports;
    let topo = seismic_topology::build(seismic_topology::Revision::next(), &reports);

    let host_ram = topo.host_ram().id();
    let gpu_to_gpu: Vec<_> = topo
        .transfer_paths()
        .iter()
        .filter(|p| p.from() != host_ram && p.to() != host_ram)
        .collect();
    assert!(
        gpu_to_gpu.len() >= 2,
        "expected >= 2 directed GPU-to-GPU transfer paths, got {}",
        gpu_to_gpu.len()
    );
    for path in &gpu_to_gpu {
        assert!(
            matches!(
                topo.store(path.from()).map(|s| s.kind()),
                Some(StoreKind::DeviceMemory(_))
            ),
            "peer path source must be DeviceMemory"
        );
        assert!(
            matches!(
                topo.store(path.to()).map(|s| s.kind()),
                Some(StoreKind::DeviceMemory(_))
            ),
            "peer path destination must be DeviceMemory"
        );
        assert!(
            path.interconnect().is_some(),
            "GPU-to-GPU transfer path must carry Some(InterconnectKind)"
        );
    }
    for path in topo.transfer_paths() {
        if path.from() == host_ram || path.to() == host_ram {
            assert_eq!(
                path.interconnect(),
                None,
                "HostRam <-> DeviceMemory and Volume -> HostRam paths must have interconnect == None"
            );
        }
    }
    eprintln!(
        "discovered {} GPU-to-GPU transfer paths; first interconnect = {:?}",
        gpu_to_gpu.len(),
        gpu_to_gpu[0].interconnect()
    );
}

#[test]
fn allreduce_bit_exact_across_decode_prefill_and_event_fallback() {
    let _guard = gpu_lock();
    if cuda_gpu_count() < 2 {
        eprintln!("skipping: requires >= 2 CUDA GPUs");
        return;
    }

    let d = 5120usize;
    let row_counts = [1usize, 4, 8, 512, 2048];

    for force_sync in [None, Some(HostSyncMode::CudaEvent)] {
        let mut cfg = CudaCollectiveConfig::new(vec![0, 1]);
        cfg.force_sync_mode = force_sync;
        let mut group = CollectiveGroup::cuda(cfg).expect("create 2-GPU CollectiveGroup");
        let cuda = group.as_cuda_mut().unwrap();

        for dtype in [CollectiveDType::Bf16, CollectiveDType::F16, CollectiveDType::F32] {
            for &m in &row_counts {
                let count = m * d;
                let payload_bytes = dtype.payload_bytes(count).unwrap();
                let h0 = fill_pattern(dtype, count, 0);
                let h1 = fill_pattern(dtype, count, 1);
                let expected = reference_allreduce_sum(dtype, &[&h0, &h1]);

                let b0 = cuda.context(0).alloc_device(payload_bytes).unwrap();
                let b1 = cuda.context(1).alloc_device(payload_bytes).unwrap();
                cuda.context(0).upload_sync(b0.device_ptr(), &h0).unwrap();
                cuda.context(1).upload_sync(b1.device_ptr(), &h1).unwrap();

                let flight = cuda
                    .all_reduce_sum(dtype, count, &[b0.device_ptr(), b1.device_ptr()])
                    .unwrap();
                cuda.drain(flight).unwrap();

                let mut out0 = vec![0u8; payload_bytes];
                let mut out1 = vec![0u8; payload_bytes];
                cuda.context(0).download_sync(b0.device_ptr(), &mut out0).unwrap();
                cuda.context(1).download_sync(b1.device_ptr(), &mut out1).unwrap();

                assert_eq!(
                    out0, expected,
                    "rank 0 bit-exact mismatch for dtype={dtype:?} M={m} sync={force_sync:?}"
                );
                assert_eq!(
                    out1, expected,
                    "rank 1 bit-exact mismatch for dtype={dtype:?} M={m} sync={force_sync:?}"
                );
            }
        }
    }
}

#[test]
fn graph_replay_1000_steps_epoch_rollover_and_cancel_safety() {
    let _guard = gpu_lock();
    if cuda_gpu_count() < 2 {
        eprintln!("skipping: requires >= 2 CUDA GPUs");
        return;
    }

    let count = 5120usize; // M=1, D=5120 BF16 (10 KB)
    let dtype = CollectiveDType::Bf16;
    let payload_bytes = dtype.payload_bytes(count).unwrap();

    // Start right near u32::MAX - 2 to verify cyclic u32 epoch rollover on real hardware!
    let mut cfg = CudaCollectiveConfig::new(vec![0, 1]);
    cfg.initial_epoch = u32::MAX - 2;
    let mut group = CollectiveGroup::cuda(cfg).expect("create 2-GPU CollectiveGroup");
    let cuda = group.as_cuda_mut().unwrap();

    // 1. Test partial staged submission + cancel leaves slot cleanly reusable.
    {
        let mut partial = cuda.begin_staged(dtype, count, 1).unwrap();
        let layout = partial.layout();
        partial.bind_rank(0, layout).unwrap();
        cuda.cancel_staged(partial);
        assert_eq!(cuda.last_committed_epoch(), u32::MAX - 2);
    }

    // 2. Build 1-step graph and replay 1,000 pipelined steps across u32::MAX rollover.
    let b0 = cuda.context(0).alloc_device(payload_bytes).unwrap();
    let b1 = cuda.context(1).alloc_device(payload_bytes).unwrap();
    let h0 = fill_pattern(dtype, count, 0);
    let h1 = fill_pattern(dtype, count, 1);
    let expected = reference_allreduce_sum(dtype, &[&h0, &h1]);

    // First verify single-replay bit-exactness across the u32::MAX -> 0 boundary.
    let graph = cuda
        .build_low_latency_graph(dtype, count, &[b0.device_ptr(), b1.device_ptr()], 1)
        .unwrap();
    for step in 0..8 {
        cuda.context(0).upload_sync(b0.device_ptr(), &h0).unwrap();
        cuda.context(1).upload_sync(b1.device_ptr(), &h1).unwrap();
        let flight = cuda.launch_low_latency_graph(&graph).unwrap();
        cuda.drain(flight).unwrap();

        let mut out0 = vec![0u8; payload_bytes];
        let mut out1 = vec![0u8; payload_bytes];
        cuda.context(0).download_sync(b0.device_ptr(), &mut out0).unwrap();
        cuda.context(1).download_sync(b1.device_ptr(), &mut out1).unwrap();
        assert_eq!(out0, expected, "rank 0 mismatch at rollover step {step}");
        assert_eq!(out1, expected, "rank 1 mismatch at rollover step {step}");
    }

    // Now run 1,000 pipelined replays (4-slot ring lookahead, draining only when ring wraps).
    let zeros = vec![0u8; payload_bytes];
    cuda.context(0).upload_sync(b0.device_ptr(), &zeros).unwrap();
    cuda.context(1).upload_sync(b1.device_ptr(), &zeros).unwrap();
    for _ in 0..1000 {
        let _ = cuda.launch_low_latency_graph(&graph).unwrap();
    }
    cuda.drain_all().unwrap();
}

#[test]
fn measure_links_resolves_curve_and_persists() {
    let _guard = gpu_lock();
    if cuda_gpu_count() < 2 {
        eprintln!("skipping: requires >= 2 CUDA GPUs");
        return;
    }

    let d0 = seismic_cuda::describe(0).unwrap();
    let d1 = seismic_cuda::describe(1).unwrap();
    let id0 = Identity {
        physical: PhysicalIdentity::Uuid(d0.uuid),
        backend: BackendName::Cuda,
        driver: format!("cuda driver {}", d0.driver_api),
    };
    let id1 = Identity {
        physical: PhysicalIdentity::Uuid(d1.uuid),
        backend: BackendName::Cuda,
        driver: format!("cuda driver {}", d1.driver_api),
    };
    let participants = [
        LinkParticipant {
            ordinal: 0,
            identity: id0.clone(),
        },
        LinkParticipant {
            ordinal: 1,
            identity: id1.clone(),
        },
    ];

    let store = HeldStore::default();
    let options = MeasureLinksOptions::default();
    let links = measure_links(
        &participants,
        InterconnectKind::HostStaged,
        &store,
        &options,
    )
    .expect("measure_links succeeds");

    let group_curve = links
        .group(&[id0.clone(), id1.clone()])
        .expect("group curve present");
    let t0_us = group_curve.latency_seconds() * 1e6;
    let bw_gb_s = group_curve.bandwidth_bytes_per_sec() / 1e9;
    let pred_10k_us = group_curve.seconds(10_240) * 1e6;
    eprintln!(
        "measured group curve: t0={t0_us:.2} us, B_link={bw_gb_s:.2} GB/s, pred(10KB)={pred_10k_us:.2} us"
    );
    assert!(t0_us > 0.0 && t0_us < 50.0, "unexpected t0={t0_us} us");
    assert!(bw_gb_s > 5.0, "unexpected bw={bw_gb_s} GB/s");
    assert!(links.directed(&id0, &id1).is_some());
    assert!(links.directed(&id1, &id0).is_some());

    // Second call with the same store must hit cached records and reproduce identical curve.
    let cached = measure_links(
        &participants,
        InterconnectKind::HostStaged,
        &store,
        &options,
    )
    .expect("cached measure_links succeeds");
    assert_eq!(cached.group(&[id0, id1]), Some(group_curve));
}

#[test]
fn overwrite_allreduce_replaces_nan_dst_and_preserves_guards_and_residual() {
    let _guard = gpu_lock();
    if cuda_gpu_count() < 2 {
        eprintln!("skipping: requires >= 2 CUDA GPUs");
        return;
    }

    const GUARD_ELEMS: usize = 4; // 16 bytes so `dst_ptr = base + 16` stays 16B-aligned
    const GUARD_VAL: f32 = 12345.0;

    let f32_to_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let bytes_to_f32 = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let make_partials = |count: usize, seed: f32| -> (Vec<f32>, Vec<f32>) {
        let p0 = (0..count)
            .map(|i| ((i as f32) * 0.017 + seed).sin() * 2.5 + 0.125)
            .collect();
        let p1 = (0..count)
            .map(|i| ((i as f32) * 0.023 - seed * 1.3).cos() * 1.75 - 0.0625)
            .collect();
        (p0, p1)
    };
    let expected_sum = |p0: &[f32], p1: &[f32], precision: CollectiveWirePrecision| -> Vec<f32> {
        p0.iter()
            .zip(p1.iter())
            .map(|(&a, &b)| match precision {
                CollectiveWirePrecision::ExactF32 => a + b,
                CollectiveWirePrecision::LossyBf16 => {
                    bf16_bits_to_f32(f32_to_bf16_bits_rn(a))
                        + bf16_bits_to_f32(f32_to_bf16_bits_rn(b))
                }
            })
            .collect()
    };
    let assert_guarded_eq = |raw: &[f32], expected: &[f32], ctx: &str| {
        assert_eq!(raw.len(), expected.len() + 2 * GUARD_ELEMS);
        for (i, &g) in raw[..GUARD_ELEMS].iter().enumerate() {
            assert_eq!(g.to_bits(), GUARD_VAL.to_bits(), "{ctx}: leading guard[{i}] clobbered ({g})");
        }
        for (i, &g) in raw[GUARD_ELEMS + expected.len()..].iter().enumerate() {
            assert_eq!(g.to_bits(), GUARD_VAL.to_bits(), "{ctx}: trailing guard[{i}] clobbered ({g})");
        }
        let body = &raw[GUARD_ELEMS..GUARD_ELEMS + expected.len()];
        for (i, (&got, &exp)) in body.iter().zip(expected.iter()).enumerate() {
            assert!(!got.is_nan(), "{ctx}: NaN leaked at index {i}");
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "{ctx}: mismatch at index {i}: got={got} expected={exp}"
            );
        }
    };

    for precision in [
        CollectiveWirePrecision::ExactF32,
        CollectiveWirePrecision::LossyBf16,
    ] {
        let mut cfg = CudaCollectiveConfig::new(vec![0, 1]);
        cfg.wire_precision = precision;
        let mut group = CollectiveGroup::cuda(cfg).expect("create 2-GPU CollectiveGroup");
        let cuda = group.as_cuda_mut().unwrap();
        let s0 = cuda.context(0).create_stream().unwrap();
        let s1 = cuda.context(1).create_stream().unwrap();
        let streams = [&s0, &s1];
        let raw_streams = [
            seismic_cuda::peer::PeerStreamRef::from(&s0).raw(),
            seismic_cuda::peer::PeerStreamRef::from(&s1).raw(),
        ];

        // 1. Whole-step `barrier_all_reduce_ops` across 1-CTA fused (5120),
        //    both sides of the register-cached cutoff `count_v4 = 1536` (6144, 6148),
        //    non-1-CTA v4 (20480), and odd-tail scalar (13, 1027).
        for count in [5120usize, 6144, 6148, 20480, 13, 1027] {
            let elem_bytes = count * 4;
            let total_elems = count + 2 * GUARD_ELEMS;
            let total_bytes = total_elems * 4;
            let guard_offset = (GUARD_ELEMS * 4) as u64;

            let p0_dev = cuda.context(0).alloc_device(elem_bytes).unwrap();
            let p1_dev = cuda.context(1).alloc_device(elem_bytes).unwrap();
            let d0_dev = cuda.context(0).alloc_device(total_bytes).unwrap();
            let d1_dev = cuda.context(1).alloc_device(total_bytes).unwrap();

            // Poison destination payload with NaN and surround with 12345.0 guards.
            let mut poisoned = vec![f32::NAN; total_elems];
            for v in &mut poisoned[..GUARD_ELEMS] {
                *v = GUARD_VAL;
            }
            for v in &mut poisoned[GUARD_ELEMS + count..] {
                *v = GUARD_VAL;
            }
            let poisoned_bytes = f32_to_bytes(&poisoned);
            cuda.context(0).upload_sync(d0_dev.device_ptr(), &poisoned_bytes).unwrap();
            cuda.context(1).upload_sync(d1_dev.device_ptr(), &poisoned_bytes).unwrap();

            // Two consecutive dirty-replay OverwriteDst steps with different inputs.
            let mut last_live = vec![0.0f32; count];
            for (step, seed) in [(0usize, 0.5f32), (1usize, 2.75f32)] {
                let (p0, p1) = make_partials(count, seed);
                let exp = expected_sum(&p0, &p1, precision);
                cuda.context(0).upload_sync(p0_dev.device_ptr(), &f32_to_bytes(&p0)).unwrap();
                cuda.context(1).upload_sync(p1_dev.device_ptr(), &f32_to_bytes(&p1)).unwrap();

                let gate = cuda.prepare_whole_step(1, elem_bytes).unwrap();
                let mut ops_by_rank = Vec::with_capacity(2);
                for rank in 0..2 {
                    let mut rank_ops = vec![cuda.start_gate_wait_op(rank).unwrap()];
                    let (p_ptr, d_ptr) = if rank == 0 {
                        (p0_dev.device_ptr(), d0_dev.device_ptr() + guard_offset)
                    } else {
                        (p1_dev.device_ptr(), d1_dev.device_ptr() + guard_offset)
                    };
                    let ar_ops = cuda
                        .barrier_all_reduce_store_ops(rank, 0, count, p_ptr, d_ptr)
                        .unwrap();
                    if count <= 16384 && count.is_multiple_of(4) {
                        assert_eq!(ar_ops.len(), 1, "count={count} aligned <= 16384 must use 1-CTA fused path");
                    } else {
                        assert_eq!(ar_ops.len(), 3, "count={count} must use 3-op fallback path");
                    }
                    rank_ops.extend(ar_ops);
                    ops_by_rank.push(rank_ops);
                }
                for (rank, ops) in ops_by_rank.iter().enumerate() {
                    for op in ops {
                        unsafe {
                            op.launch_on_peer_stream(cuda.context(rank), streams[rank])
                                .unwrap();
                        }
                    }
                }
                cuda.commit_all_launched(&gate).unwrap();
                for rank in 0..2 {
                    cuda.context(rank).stream_synchronize(streams[rank]).unwrap();
                }
                cuda.finish_whole_step(gate, true).unwrap();

                let mut out0 = vec![0u8; total_bytes];
                let mut out1 = vec![0u8; total_bytes];
                cuda.context(0).download_sync(d0_dev.device_ptr(), &mut out0).unwrap();
                cuda.context(1).download_sync(d1_dev.device_ptr(), &mut out1).unwrap();
                let ctx = format!("barrier OverwriteDst {precision:?} count={count} step={step}");
                assert_guarded_eq(&bytes_to_f32(&out0), &exp, &format!("{ctx} r0"));
                assert_guarded_eq(&bytes_to_f32(&out1), &exp, &format!("{ctx} r1"));
                last_live = exp;
            }

            // Verify AddResidual still preserves live non-zero residual in `dst`.
            let (p0, p1) = make_partials(count, 4.25);
            let delta = expected_sum(&p0, &p1, precision);
            let exp_add: Vec<f32> = last_live.iter().zip(delta.iter()).map(|(&r, &d)| r + d).collect();
            cuda.context(0).upload_sync(p0_dev.device_ptr(), &f32_to_bytes(&p0)).unwrap();
            cuda.context(1).upload_sync(p1_dev.device_ptr(), &f32_to_bytes(&p1)).unwrap();

            let gate = cuda.prepare_whole_step(1, elem_bytes).unwrap();
            let mut ops_by_rank = Vec::with_capacity(2);
            for rank in 0..2 {
                let mut rank_ops = vec![cuda.start_gate_wait_op(rank).unwrap()];
                let (p_ptr, d_ptr) = if rank == 0 {
                    (p0_dev.device_ptr(), d0_dev.device_ptr() + guard_offset)
                } else {
                    (p1_dev.device_ptr(), d1_dev.device_ptr() + guard_offset)
                };
                rank_ops.extend(
                    cuda.barrier_all_reduce_add_residual_ops(rank, 0, count, p_ptr, d_ptr)
                        .unwrap(),
                );
                ops_by_rank.push(rank_ops);
            }
            for (rank, ops) in ops_by_rank.iter().enumerate() {
                for op in ops {
                    unsafe {
                        op.launch_on_peer_stream(cuda.context(rank), streams[rank])
                            .unwrap();
                    }
                }
            }
            cuda.commit_all_launched(&gate).unwrap();
            for rank in 0..2 {
                cuda.context(rank).stream_synchronize(streams[rank]).unwrap();
            }
            cuda.finish_whole_step(gate, true).unwrap();

            let mut out0 = vec![0u8; total_bytes];
            let mut out1 = vec![0u8; total_bytes];
            cuda.context(0).download_sync(d0_dev.device_ptr(), &mut out0).unwrap();
            cuda.context(1).download_sync(d1_dev.device_ptr(), &mut out1).unwrap();
            let ctx = format!("barrier AddResidual {precision:?} count={count}");
            assert_guarded_eq(&bytes_to_f32(&out0), &exp_add, &format!("{ctx} r0"));
            assert_guarded_eq(&bytes_to_f32(&out1), &exp_add, &format!("{ctx} r1"));
        }

        // 2. Pipelined Copy-Engine `pipelined_all_reduce_finish_with_mode`
        //    across aligned v4 (20480) and odd-tail scalar (1027).
        for count in [20480usize, 1027] {
            let elem_bytes = count * 4;
            let total_elems = count + 2 * GUARD_ELEMS;
            let total_bytes = total_elems * 4;
            let guard_offset = (GUARD_ELEMS * 4) as u64;

            let p0_dev = cuda.context(0).alloc_device(elem_bytes).unwrap();
            let p1_dev = cuda.context(1).alloc_device(elem_bytes).unwrap();
            let d0_dev = cuda.context(0).alloc_device(total_bytes).unwrap();
            let d1_dev = cuda.context(1).alloc_device(total_bytes).unwrap();

            let mut poisoned = vec![f32::NAN; total_elems];
            for v in &mut poisoned[..GUARD_ELEMS] {
                *v = GUARD_VAL;
            }
            for v in &mut poisoned[GUARD_ELEMS + count..] {
                *v = GUARD_VAL;
            }
            let poisoned_bytes = f32_to_bytes(&poisoned);
            cuda.context(0).upload_sync(d0_dev.device_ptr(), &poisoned_bytes).unwrap();
            cuda.context(1).upload_sync(d1_dev.device_ptr(), &poisoned_bytes).unwrap();

            let p_ptrs = [p0_dev.device_ptr(), p1_dev.device_ptr()];
            let d_ptrs = [
                d0_dev.device_ptr() + guard_offset,
                d1_dev.device_ptr() + guard_offset,
            ];

            let mut last_live = vec![0.0f32; count];
            for (step, seed) in [(0usize, 1.1f32), (1usize, 3.3f32)] {
                let (p0, p1) = make_partials(count, seed);
                let exp = expected_sum(&p0, &p1, precision);
                cuda.context(0).upload_sync(p0_dev.device_ptr(), &f32_to_bytes(&p0)).unwrap();
                cuda.context(1).upload_sync(p1_dev.device_ptr(), &f32_to_bytes(&p1)).unwrap();

                let sub = step % 2;
                unsafe {
                    cuda.pipelined_all_reduce_start(sub, count, &p_ptrs, &raw_streams, true)
                        .unwrap();
                    cuda.pipelined_all_reduce_finish_with_mode(
                        sub,
                        count,
                        &p_ptrs,
                        &d_ptrs,
                        &raw_streams,
                        ReduceWriteMode::OverwriteDst,
                    )
                    .unwrap();
                    cuda.pipelined_all_reduce_drain(&raw_streams).unwrap();
                }

                let mut out0 = vec![0u8; total_bytes];
                let mut out1 = vec![0u8; total_bytes];
                cuda.context(0).download_sync(d0_dev.device_ptr(), &mut out0).unwrap();
                cuda.context(1).download_sync(d1_dev.device_ptr(), &mut out1).unwrap();
                let ctx = format!("pipelined OverwriteDst {precision:?} count={count} step={step}");
                assert_guarded_eq(&bytes_to_f32(&out0), &exp, &format!("{ctx} r0"));
                assert_guarded_eq(&bytes_to_f32(&out1), &exp, &format!("{ctx} r1"));
                last_live = exp;
            }

            // Verify pipelined AddResidual still preserves live non-zero residual.
            let (p0, p1) = make_partials(count, 5.5);
            let delta = expected_sum(&p0, &p1, precision);
            let exp_add: Vec<f32> = last_live.iter().zip(delta.iter()).map(|(&r, &d)| r + d).collect();
            cuda.context(0).upload_sync(p0_dev.device_ptr(), &f32_to_bytes(&p0)).unwrap();
            cuda.context(1).upload_sync(p1_dev.device_ptr(), &f32_to_bytes(&p1)).unwrap();
            unsafe {
                cuda.pipelined_all_reduce_start(0, count, &p_ptrs, &raw_streams, true)
                    .unwrap();
                cuda.pipelined_all_reduce_finish(0, count, &p_ptrs, &d_ptrs, &raw_streams)
                    .unwrap();
                cuda.pipelined_all_reduce_drain(&raw_streams).unwrap();
            }

            let mut out0 = vec![0u8; total_bytes];
            let mut out1 = vec![0u8; total_bytes];
            cuda.context(0).download_sync(d0_dev.device_ptr(), &mut out0).unwrap();
            cuda.context(1).download_sync(d1_dev.device_ptr(), &mut out1).unwrap();
            let ctx = format!("pipelined AddResidual {precision:?} count={count}");
            assert_guarded_eq(&bytes_to_f32(&out0), &exp_add, &format!("{ctx} r0"));
            assert_guarded_eq(&bytes_to_f32(&out1), &exp_add, &format!("{ctx} r1"));
        }
    }
}

/// Exact Astra `m4gett #1` witness on real CUDA hardware:
/// BF16-exact partials `p0 = 1.0`, `p1 = 2^-8` (`0.00390625`), `residual = 0.0`
/// under `LossyBf16` + `AddResidualRounded` / `OverwriteDstRounded` MUST yield
/// `1.0` (`0x3f800000`) rather than `1.00390625`, across 1-CTA fused, non-1-CTA
/// `v4`, scalar tail, and pipelined `v4`/scalar paths.
#[test]
fn lossy_bf16_rounded_epilogue_witness_across_all_paths() {
    let _guard = gpu_lock();
    if cuda_gpu_count() < 2 {
        eprintln!("skipping: requires >= 2 CUDA GPUs");
        return;
    }

    let f32_to_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let bytes_to_f32 = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let mut cfg = CudaCollectiveConfig::new(vec![0, 1]);
    cfg.wire_precision = CollectiveWirePrecision::LossyBf16;
    let mut group = CollectiveGroup::cuda(cfg).expect("create 2-GPU CollectiveGroup");
    let cuda = group.as_cuda_mut().unwrap();
    let s0 = cuda.context(0).create_stream().unwrap();
    let s1 = cuda.context(1).create_stream().unwrap();
    let streams = [&s0, &s1];
    let raw_streams = [
        seismic_cuda::peer::PeerStreamRef::from(&s0).raw(),
        seismic_cuda::peer::PeerStreamRef::from(&s1).raw(),
    ];

    let modes = [
        (
            ReduceWriteMode::AddResidualRounded(ReduceRounding::Bf16),
            2.0_f32.powi(-8),
            0.0_f32,
            0x3f80_0000_u32,
        ),
        (
            ReduceWriteMode::AddResidualRounded(ReduceRounding::Bf16),
            2.0_f32.powi(-8),
            2.0_f32.powi(-9),
            (1.0_f32 + 2.0_f32.powi(-9)).to_bits(),
        ),
        (
            ReduceWriteMode::OverwriteDstRounded(ReduceRounding::Bf16),
            2.0_f32.powi(-8),
            f32::NAN,
            0x3f80_0000_u32,
        ),
        (
            ReduceWriteMode::AddResidualRounded(ReduceRounding::F16),
            2.0_f32.powi(-11),
            0.0_f32,
            0x3f80_0000_u32,
        ),
        (
            ReduceWriteMode::OverwriteDstRounded(ReduceRounding::F16),
            2.0_f32.powi(-11),
            f32::NAN,
            0x3f80_0000_u32,
        ),
    ];

    // 1. Whole-step `barrier_all_reduce_ops` across 1-CTA fused (5120),
    //    non-1-CTA v4 (20480), and odd-tail scalar (13).
    if cuda.supports_whole_step_graph() {
        for count in [5120usize, 20480, 13] {
            let elem_bytes = count * 4;
            let p0_dev = cuda.context(0).alloc_device(elem_bytes).unwrap();
            let p1_dev = cuda.context(1).alloc_device(elem_bytes).unwrap();
            let d0_dev = cuda.context(0).alloc_device(elem_bytes).unwrap();
            let d1_dev = cuda.context(1).alloc_device(elem_bytes).unwrap();

            for &(mode, p1_val, dst_init, expected_bits) in &modes {
                let p0 = vec![1.0_f32; count];
                let p1 = vec![p1_val; count];
                let dst = vec![dst_init; count];
                cuda.context(0).upload_sync(p0_dev.device_ptr(), &f32_to_bytes(&p0)).unwrap();
                cuda.context(1).upload_sync(p1_dev.device_ptr(), &f32_to_bytes(&p1)).unwrap();
                cuda.context(0).upload_sync(d0_dev.device_ptr(), &f32_to_bytes(&dst)).unwrap();
                cuda.context(1).upload_sync(d1_dev.device_ptr(), &f32_to_bytes(&dst)).unwrap();

                let gate = cuda.prepare_whole_step(1, elem_bytes).unwrap();
                let mut ops_by_rank = Vec::with_capacity(2);
                for rank in 0..2 {
                    let mut rank_ops = vec![cuda.start_gate_wait_op(rank).unwrap()];
                    let (p_ptr, d_ptr) = if rank == 0 {
                        (p0_dev.device_ptr(), d0_dev.device_ptr())
                    } else {
                        (p1_dev.device_ptr(), d1_dev.device_ptr())
                    };
                    let ar_ops = cuda
                        .barrier_all_reduce_ops(rank, 0, count, p_ptr, d_ptr, mode)
                        .unwrap();
                    if count <= 16384 && count.is_multiple_of(4) {
                        assert_eq!(ar_ops.len(), 1);
                    } else {
                        assert_eq!(ar_ops.len(), 3);
                    }
                    rank_ops.extend(ar_ops);
                    ops_by_rank.push(rank_ops);
                }
                for (rank, ops) in ops_by_rank.iter().enumerate() {
                    for op in ops {
                        unsafe {
                            op.launch_on_peer_stream(cuda.context(rank), streams[rank])
                                .unwrap();
                        }
                    }
                }
                cuda.commit_all_launched(&gate).unwrap();
                for (rank, &stream) in streams.iter().enumerate() {
                    cuda.context(rank).stream_synchronize(stream).unwrap();
                }
                cuda.finish_whole_step(gate, true).unwrap();

                for (rank, dev) in [(0, &d0_dev), (1, &d1_dev)] {
                    let mut raw = vec![0u8; elem_bytes];
                    cuda.context(rank).download_sync(dev.device_ptr(), &mut raw).unwrap();
                    let vals = bytes_to_f32(&raw);
                    for (i, &got) in vals.iter().enumerate() {
                        assert_eq!(
                            got.to_bits(),
                            expected_bits,
                            "barrier LossyBf16 {mode:?} count={count} rank={rank} idx={i}: got {got} ({:#010x}) expected {:#010x}",
                            got.to_bits(),
                            expected_bits
                        );
                    }
                }
            }
        }
    }

    // 2. Pipelined Copy-Engine `pipelined_all_reduce_finish_with_mode`
    //    across aligned v4 (20480) and odd-tail scalar (13).
    for count in [20480usize, 13] {
        let elem_bytes = count * 4;
        let p0_dev = cuda.context(0).alloc_device(elem_bytes).unwrap();
        let p1_dev = cuda.context(1).alloc_device(elem_bytes).unwrap();
        let d0_dev = cuda.context(0).alloc_device(elem_bytes).unwrap();
        let d1_dev = cuda.context(1).alloc_device(elem_bytes).unwrap();
        let p_ptrs = [p0_dev.device_ptr(), p1_dev.device_ptr()];
        let d_ptrs = [d0_dev.device_ptr(), d1_dev.device_ptr()];

        for (step, &(mode, p1_val, dst_init, expected_bits)) in modes.iter().enumerate() {
            let p0 = vec![1.0_f32; count];
            let p1 = vec![p1_val; count];
            let dst = vec![dst_init; count];
            cuda.context(0).upload_sync(p0_dev.device_ptr(), &f32_to_bytes(&p0)).unwrap();
            cuda.context(1).upload_sync(p1_dev.device_ptr(), &f32_to_bytes(&p1)).unwrap();
            cuda.context(0).upload_sync(d0_dev.device_ptr(), &f32_to_bytes(&dst)).unwrap();
            cuda.context(1).upload_sync(d1_dev.device_ptr(), &f32_to_bytes(&dst)).unwrap();

            let sub = step % 2;
            unsafe {
                cuda.pipelined_all_reduce_start(sub, count, &p_ptrs, &raw_streams, true)
                    .unwrap();
                cuda.pipelined_all_reduce_finish_with_mode(
                    sub,
                    count,
                    &p_ptrs,
                    &d_ptrs,
                    &raw_streams,
                    mode,
                )
                .unwrap();
                cuda.pipelined_all_reduce_drain(&raw_streams).unwrap();
            }

            for (rank, dev) in [(0, &d0_dev), (1, &d1_dev)] {
                let mut raw = vec![0u8; elem_bytes];
                cuda.context(rank).download_sync(dev.device_ptr(), &mut raw).unwrap();
                let vals = bytes_to_f32(&raw);
                for (i, &got) in vals.iter().enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        expected_bits,
                        "pipelined LossyBf16 {mode:?} count={count} rank={rank} idx={i}: got {got} ({:#010x}) expected {:#010x}",
                        got.to_bits(),
                        expected_bits
                    );
                }
            }
        }
    }
}

/// Guards against the `DirectP2p` prefill WAR hazard (`m8mvq7`):
/// in-place prefill `all_reduce_sum` and `all_reduce_on_streams_with_mode`
/// (`partial_ptrs == dst_ptrs`, `> 128 KB`) with skewed peer stream timing
/// MUST NOT allow a fast rank to overwrite its source partial before a slower
/// peer completes its inbound read.
#[test]
fn prefill_in_place_allreduce_skewed_peer_preserves_partials() {
    let _guard = gpu_lock();
    if cuda_gpu_count() < 2 {
        eprintln!("skipping: requires >= 2 CUDA GPUs");
        return;
    }

    let count = 1usize << 19; // 524,288 F32 elems = 2 MiB (> 128 KB prefill threshold)
    let payload_bytes = count * 4;
    let h0 = fill_pattern(CollectiveDType::F32, count, 0);
    let h1 = fill_pattern(CollectiveDType::F32, count, 1);
    let expected = reference_allreduce_sum(CollectiveDType::F32, &[&h0, &h1]);

    let mut cfg = CudaCollectiveConfig::new(vec![0, 1]);
    cfg.allow_direct_p2p = true;
    let mut group = CollectiveGroup::cuda(cfg).expect("create 2-GPU CollectiveGroup");
    let cuda = group.as_cuda_mut().unwrap();
    let transport = cuda.transport();
    let d0 = seismic_cuda::describe(0).unwrap();
    let d1 = seismic_cuda::describe(1).unwrap();
    let mut diagnostics = Vec::new();
    let cuda_reports: Vec<_> = seismic_cuda::topology::describe(&mut diagnostics)
        .into_iter()
        .map(|(report, _)| report)
        .collect();
    let pair_interconnect = |src_uuid: [u8; 16], dst_uuid: [u8; 16]| {
        cuda_reports
            .iter()
            .find(|r| r.uuid == src_uuid)
            .and_then(|r| r.peers.iter().find(|p| p.peer_uuid == dst_uuid))
            .map_or(InterconnectKind::HostStaged, |peer| peer.interconnect_kind())
    };
    let reported_interconnect = match (
        pair_interconnect(d0.uuid, d1.uuid),
        pair_interconnect(d1.uuid, d0.uuid),
    ) {
        (InterconnectKind::HostStaged, _) | (_, InterconnectKind::HostStaged) => {
            InterconnectKind::HostStaged
        }
        (InterconnectKind::PcieP2p, _) | (_, InterconnectKind::PcieP2p) => {
            InterconnectKind::PcieP2p
        }
        (InterconnectKind::NvLink, InterconnectKind::NvLink) => InterconnectKind::NvLink,
    };
    let resolved_interconnect =
        seismic_collectives::links::executed_route(reported_interconnect, transport);
    eprintln!(
        "prefill_in_place_allreduce_skewed_peer_preserves_partials: interconnect={resolved_interconnect:?}, transport={transport:?}, reported={reported_interconnect:?}"
    );

    let b0 = cuda.context(0).alloc_device(payload_bytes).unwrap();
    let b1 = cuda.context(1).alloc_device(payload_bytes).unwrap();
    let scratch1_a = cuda.context(1).alloc_device(payload_bytes).unwrap();
    let scratch1_b = cuda.context(1).alloc_device(payload_bytes).unwrap();
    let s0 = cuda.context(0).create_stream().unwrap();
    let s1 = cuda.context(1).create_stream().unwrap();
    let raw_streams = [
        seismic_cuda::peer::PeerStreamRef::from(&s0).raw(),
        seismic_cuda::peer::PeerStreamRef::from(&s1).raw(),
    ];
    let ptrs = [b0.device_ptr(), b1.device_ptr()];

    // 1. `all_reduce_sum` prefill (in-place on `device_ptrs`).
    for step in 0..4 {
        cuda.context(0).upload_sync(b0.device_ptr(), &h0).unwrap();
        cuda.context(1).upload_sync(b1.device_ptr(), &h1).unwrap();
        let flight = cuda
            .all_reduce_sum(CollectiveDType::F32, count, &ptrs)
            .unwrap();
        cuda.drain(flight).unwrap();

        for (rank, dev) in [(0, &b0), (1, &b1)] {
            let mut out = vec![0u8; payload_bytes];
            cuda.context(rank).download_sync(dev.device_ptr(), &mut out).unwrap();
            assert_eq!(
                out, expected,
                "in-place prefill all_reduce_sum step={step} rank={rank} mismatch"
            );
        }
    }

    // 2. Stream-ordered in-place prefill (`partial_ptrs == dst_ptrs`) with
    //    heavy DtoD pre-work skewing rank 1's stream behind rank 0.
    for step in 0..4 {
        cuda.context(0).upload_sync(b0.device_ptr(), &h0).unwrap();
        cuda.context(1).upload_sync(b1.device_ptr(), &h1).unwrap();
        for _ in 0..8 {
            cuda.context(1)
                .memcpy_dtod_async(
                    scratch1_a.device_ptr(),
                    scratch1_b.device_ptr(),
                    payload_bytes,
                    &s1,
                )
                .unwrap();
        }
        let ticket = unsafe {
            cuda.all_reduce_on_streams_with_mode(
                CollectiveDType::F32,
                count,
                &ptrs,
                &ptrs,
                &raw_streams,
                ReduceWriteMode::OverwriteDst,
            )
            .unwrap()
        };
        let sub = match ticket {
            StreamCollectiveTicket::Cuda { sub, .. } => sub,
            StreamCollectiveTicket::Local => panic!("expected CUDA stream ticket"),
        };
        cuda.wait_stream_collective(sub).unwrap();

        for (rank, dev) in [(0, &b0), (1, &b1)] {
            let mut out = vec![0u8; payload_bytes];
            cuda.context(rank).download_sync(dev.device_ptr(), &mut out).unwrap();
            assert_eq!(
                out, expected,
                "skewed in-place prefill stream AllReduce step={step} rank={rank} mismatch"
            );
        }
    }
}

/// Regression test for BUG-033A: multi-GPU `BatchMemOp` (both direct stream
/// ops and CUDA graph nodes) followed by allocation churn and full primary
/// CUDA context release (`cuDevicePrimaryCtxRelease_v2`) must never UAF/SIGSEGV
/// in `libcuda.so` regardless of context teardown order.
#[test]
fn batch_mem_op_peer_context_teardown_survives_alloc_churn() {
    let _guard = gpu_lock();
    if cuda_gpu_count() < 2 {
        return;
    }

    for reverse_release in [false, true] {
        let keep0 = seismic_cuda::peer::PeerContext::retain(0).unwrap();
        let keep1 = seismic_cuda::peer::PeerContext::retain(1).unwrap();
        {
            let mut group = CollectiveGroup::cuda(CudaCollectiveConfig::new(vec![0, 1])).unwrap();
            let cuda = group.as_cuda_mut().unwrap();
            if let seismic_collectives::CollectiveTransport::HostStaged { sync } = cuda.transport() {
                assert_eq!(
                    sync,
                    seismic_collectives::HostSyncMode::BatchMemOp,
                    "Linux/Windows shared-alias PortableMapped must retain hardware BatchMemOp"
                );
            }

            let b0 = cuda.context(0).alloc_device(2 * 1024 * 1024).unwrap();
            let b1 = cuda.context(1).alloc_device(2 * 1024 * 1024).unwrap();
            let ptrs = [b0.device_ptr(), b1.device_ptr()];

            // Direct stream BatchMemOp decode AllReduce.
            let f = cuda.all_reduce_sum(CollectiveDType::Bf16, 4096, &ptrs).unwrap();
            cuda.drain(f).unwrap();

            // Graphed BatchMemOp decode AllReduce.
            let graph = cuda
                .build_low_latency_graph(CollectiveDType::Bf16, 4096, &ptrs, 4)
                .unwrap();
            let gf = cuda.launch_low_latency_graph(&graph).unwrap();
            cuda.drain(gf).unwrap();
            drop(graph);

            // Post-BatchMemOp device and host allocation churn before teardown.
            for _ in 0..4 {
                let _d0 = cuda.context(0).alloc_device(512 * 1024).unwrap();
                let _d1 = cuda.context(1).alloc_device(512 * 1024).unwrap();
                let _h0 = cuda
                    .context(0)
                    .alloc_portable_mapped_write_combined(512 * 1024)
                    .unwrap();
                let _h1 = cuda
                    .context(1)
                    .alloc_portable_mapped_write_combined(512 * 1024)
                    .unwrap();
            }
        }
        if reverse_release {
            drop(keep1);
            drop(keep0);
        } else {
            drop(keep0);
            drop(keep1);
        }
    }

    // Also verify releasing the caller's peer context handle while a
    // `PortableMapped` allocation is still live tears down cleanly once the
    // mapping drops.
    let keep0 = seismic_cuda::peer::PeerContext::retain(0).unwrap();
    let keep1 = seismic_cuda::peer::PeerContext::retain(1).unwrap();
    let s1 = keep1.create_stream().unwrap();
    let flags = keep0.alloc_portable_mapped(512).unwrap();
    assert!(flags.has_local_peer_mapping());
    let fl0 = flags.device_pointer_for(&keep0).unwrap();
    let fl1 = flags.device_pointer_for(&keep1).unwrap();
    let s0 = keep0.create_stream().unwrap();
    keep0
        .stream_batch_mem_op(&s0, &[(seismic_cuda::peer::BatchOpKind::Write, fl0, 7)])
        .unwrap();
    keep1
        .stream_batch_mem_op(
            &s1,
            &[
                (seismic_cuda::peer::BatchOpKind::Write, fl1 + 64, 7),
                (seismic_cuda::peer::BatchOpKind::WaitGeq, fl1, 7),
            ],
        )
        .unwrap();
    keep0.stream_synchronize(&s0).unwrap();
    keep1.stream_synchronize(&s1).unwrap();
    unsafe {
        assert_eq!(std::ptr::read_volatile(flags.host_ptr().cast::<u32>()), 7);
        assert_eq!(
            std::ptr::read_volatile(flags.host_ptr().add(64).cast::<u32>()),
            7
        );
    }
    drop(s1);
    drop(s0);
    drop(keep1);
    drop(keep0);
    drop(flags);
}
