//! Multi-GPU CUDA hardware verification tests for `seismic-topology`,
//! `seismic-cuda`, and `seismic-collectives`.
//!
//! Automatically skips on hosts with fewer than 2 CUDA devices so local
//! single-GPU / macOS test runs stay green.

use seismic_collectives::{
    f32_to_bf16_bits_rn, f32_to_f16_bits_rn, measure_links, reference_allreduce_sum,
    CollectiveDType, CollectiveGroup, CudaCollectiveConfig, HostSyncMode, LinkParticipant,
    MeasureLinksOptions,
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
        .build_decode_graph(dtype, count, &[b0.device_ptr(), b1.device_ptr()], 1)
        .unwrap();
    for step in 0..8 {
        cuda.context(0).upload_sync(b0.device_ptr(), &h0).unwrap();
        cuda.context(1).upload_sync(b1.device_ptr(), &h1).unwrap();
        let flight = cuda.launch_decode_graph(&graph).unwrap();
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
        let _ = cuda.launch_decode_graph(&graph).unwrap();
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
