//! Joint host/device assignment must beat the unshared device queue.
//! Exercise the actual request producer, including its lease and ownership transfer.

use magnitude_kernels::entries::{constants, routed_site_request as request};
use seismic::kernel::{
    CertifiedTensor, DeviceReaper, KernelEntry, RingHandle, RowRegime, ensure_ring_header_buffer,
};
use seismic::{BackendName, Charges, Element, PrecisionContract, Tensor};
use std::sync::Arc;

#[path = "common/formation.rs"]
mod formation;
#[path = "common/numerical.rs"]
mod numerical;

// Keep the assignment kernel independently formable even when another
// streaming producer fails first in the full protocol catalogue.
macro_rules! site_formation {
    ($case:ident, $backend:ident) => {
        #[test]
        fn $case() {
            let target = formation::floor(BackendName::$backend);
            let mut bindings = formation::bindings::<request::Entry>();
            bindings.reprs.insert("A".into(), Element::f32().id());
            let compiled = formation::form::<request::Entry>(&target, &bindings, RowRegime::Decode);
            assert!(!compiled.channel_abis().is_empty());
        }
    };
}
site_formation!(exact_site_forms_cpu, Cpu);
site_formation!(exact_site_forms_metal, Metal);
site_formation!(exact_site_forms_cuda, Cuda);
site_formation!(exact_site_forms_vulkan, Vulkan);

fn policy_words(
    cpu: i32,
    cpu_row: i32,
    handshake: i32,
    link: i32,
    link_contended: i32,
    hit: i32,
) -> Vec<i32> {
    let mut words = vec![0; constants::POLICY_WORDS as usize];
    words[constants::POLICY_PRICED as usize] = 1;
    words[constants::POLICY_CPU_NS as usize] = cpu;
    words[constants::POLICY_CPU_ROW_NS as usize] = cpu_row;
    words[constants::POLICY_HANDSHAKE_NS as usize] = handshake;
    words[constants::POLICY_LINK_NS as usize] = link;
    words[constants::POLICY_LINK_CONTENDED_NS as usize] = link_contended;
    words[constants::POLICY_HIT_NS as usize] = hit;
    words
}

fn assignment_spec() -> request::Spec {
    request::Spec {
        a: Element::f32(),
        precision: PrecisionContract::default(),
    }
}

#[test]
fn numerical_contended_tier_assignment() {
    let device = numerical::numerical_device();
    check_assignment(&device, &assignment_spec());
    assert!(device.qualification_dispatch_count().unwrap() > 0);
}

// Keep optimization admission independent of the numeric execution receipt.
#[test]
fn contended_tier_assignment_is_exclusive_and_minimizes_joint_time() {
    let spec = assignment_spec();
    let devices = seismic_native_tests::setup(
        &[
            BackendName::Cpu,
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
        ],
        |setup| setup.admit::<request::Entry>(&spec),
    );
    for device in devices {
        check_assignment(&device, &spec);
    }
}

fn check_assignment(device: &seismic::Device, spec: &request::Spec) {
    let charges = Charges::tally(device);
    let ring = RingHandle::new(
        2,
        request::Entry::site_ring_abi(),
        Arc::new(DeviceReaper::new()),
    )
    .unwrap();
    ensure_ring_header_buffer(&ring, &charges).unwrap();
    let kernel = device
        .prepare_kernel_with_regime::<request::Entry>(spec, RowRegime::Decode)
        .unwrap();
    let run_assign = |m: u64, ids: &[i32], records: &[i32], prices: &[i32]| {
        let k = ids.len() as u64 / m;
        let words = |element, shape: &[u64], xs: &[i32]| {
            let bytes: Vec<_> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
            Tensor::from_host(&charges, element, shape, &bytes).unwrap()
        };
        let shared = |el, shape: &[u64]| Tensor::shared(&charges, el, shape).unwrap();
        let read = |t: &Tensor| -> Vec<i32> {
            t.read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        let normalized = Tensor::zeros(&charges, Element::f32(), &[m, 4]).unwrap();
        let scores = Tensor::zeros(&charges, Element::f32(), &[m, k]).unwrap();
        let routes = words(Element::u32(), &[m, k], ids);
        let mut sources = words(Element::i32(), &[m, k], records);
        let policy = words(Element::i32(), &[constants::POLICY_WORDS], prices);
        let mut site_rows = shared(Element::f32(), &[m, 4]);
        let mut assignments = shared(Element::i32(), &[m, k]);
        let mut site_routes = shared(Element::i32(), &[m, k]);
        let mut site_scores = shared(Element::f32(), &[m, k]);
        let (lease, _) = ring.instance().reserve_device_signal(Vec::new()).unwrap();
        let key = lease.key();
        let args = request::Args {
            normalized: &normalized,
            routes: CertifiedTensor::host(&routes),
            scores: &scores,
            sources: &mut sources,
            policy: &policy,
            site_rows: &mut site_rows,
            site_assignments: &mut assignments,
            site_routes: &mut site_routes,
            site_scores: &mut site_scores,
            site_ring: &ring,
            slot: u64::from(key.physical_record),
            lane: 0,
            epoch: key.epoch,
        };
        let mut encoded = request::Entry::bind_args(&args, None);
        for (dim, size) in [
            ("E", 32),
            ("S", 16),
            ("TR", 16),
            ("FLIGHT", 2),
            ("LANES", 1),
        ] {
            encoded.push_dim(dim, size);
        }
        let before = device.qualification_dispatch_count();
        let mut batch = device.batch();
        batch
            .enqueue_encoded(&kernel.bind_encoded(&encoded).unwrap(), &encoded)
            .unwrap();
        batch.submit().unwrap().wait().unwrap();
        if let Some(before) = before {
            assert!(device.qualification_dispatch_count().unwrap() > before);
        }
        assert_eq!(
            ring.instance()
                .load_header(key.physical_record)
                .unwrap()
                .epoch(),
            key.epoch
        );
        ring.instance().publish_prefix(key, 1, false, true).unwrap();
        ring.instance().complete_device_signal(lease);
        assert_eq!(read(&site_routes), ids);
        let gpu = read(&sources);
        let cpu = read(&assignments);
        for ((&before, &after), &record) in records.iter().zip(&gpu).zip(&cpu) {
            if record < 0 {
                assert_eq!(before, after, "unassigned route changed for {ids:?}, sources={gpu:?}, assignments={cpu:?}");
            } else {
                assert_eq!(before, -2 - record, "only tier records can move to CPU");
                assert_eq!(after, -1, "CPU and GPU must never serve the same choice");
            }
        }
        (gpu, cpu)
    };

    // 1. C = 0: contended DMA (180 µs vs 100 µs uncontended), CPU 180 µs, handshake 20 µs, N = 3.
    //    GPU-only = 300 µs; C=1: max(360,200)=360; C=2: max(180,380)=380; C=3: 560 -> C = 0.
    let (recs, sites) = run_assign(
        1,
        &[10, 11, 12, 13],
        &[5, -2, -3, -4],
        &policy_words(180, 0, 20, 100, 180, 0),
    );
    assert_eq!(recs, vec![5, -2, -3, -4]);
    assert_eq!(sites, vec![-1, -1, -1, -1]);

    // 2. Exact tie: uncontended=100, contended=160, cpu=250, handshake=50, N=8.
    //    GPU-only=800; C=3 gives max(5*160=800, 50+750=800) = 800 == 800 -> C = 0.
    let (recs, sites) = run_assign(
        1,
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[-2, -3, -4, -5, -6, -7, -8, -9],
        &policy_words(250, 0, 50, 100, 160, 0),
    );
    assert_eq!(recs, vec![-2, -3, -4, -5, -6, -7, -8, -9]);
    assert_eq!(sites, vec![-1; 8]);

    // 3. Strictly faster split under contention: uncontended=100, contended=120, cpu=150, handshake=10, N=8.
    //    GPU-only=800; C=3: max(5*120=600, 10+450=460)=600 < 800; C=4: max(480, 610)=610 -> C = 3.
    let (recs, sites) = run_assign(
        1,
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[-2, -3, -4, -5, -6, -7, -8, -9],
        &policy_words(150, 0, 10, 100, 120, 0),
    );
    assert_eq!(recs, vec![-1, -1, -1, -5, -6, -7, -8, -9]);
    assert_eq!(sites, vec![0, 1, 2, -1, -1, -1, -1, -1]);

    // Link work grows with multiplicity. The only optimal split
    // sends the three-row record alone. Sorted prefixes cost 17, 13, 11.
    let mut prices = policy_words(4, 1, 1, 4, 4, 0);
    prices[constants::POLICY_LINK_ROW_NS as usize] = 4;
    prices[constants::POLICY_LINK_BUSY_NS as usize] = 1;
    let (recs, sites) = run_assign(4, &[10, 11, 11, 11], &[-2, -3, -3, -3], &prices);
    assert_eq!(recs, vec![-2, -1, -1, -1]);
    assert_eq!(sites, vec![-1, 1, 1, 1]);

    // 4. C = N: all misses offloaded to CPU -> 0 GPU misses -> no DMA contention.
    //    uncontended=100, contended=500, cpu=40, handshake=10, N=1 -> C=1 gives 50 < 100.
    let (recs, sites) = run_assign(
        1,
        &[10, 11],
        &[5, -2],
        &policy_words(40, 0, 10, 100, 500, 0),
    );
    assert_eq!(recs, vec![5, -1]);
    assert_eq!(sites, vec![-1, 0]);

    // 5. Zero contention (`POLICY_LINK_CONTENDED_NS == POLICY_LINK_NS` or `0`):
    //    produces identical assignment.
    let a = run_assign(
        1,
        &[0, 1, 2, 3],
        &[-2, -3, -4, -5],
        &policy_words(150, 0, 10, 100, 100, 0),
    );
    let b = run_assign(
        1,
        &[0, 1, 2, 3],
        &[-2, -3, -4, -5],
        &policy_words(150, 0, 10, 100, 0, 0),
    );
    assert_eq!(a, b);

    // The same four misses with a profitable split, no split, and full offload.
    for (prices, expected) in [
        (policy_words(180, 0, 20, 100, 180, 0), 2),
        (policy_words(220, 0, 20, 100, 220, 0), 0),
        (policy_words(50, 0, 10, 100, 500, 0), 4),
    ] {
        let (_, sites) = run_assign(1, &[0, 1, 2, 3], &[-2, -3, -4, -5], &prices);
        assert_eq!(sites.iter().filter(|&&s| s >= 0).count(), expected);
    }
    // Two rows select expert 9. It ranks after both singletons even
    // though it occurs first. The absent choice belongs to another rank.
    let ids = [9, 3, 5, 4, 9, 3];
    let records = [-4, -1, -2, -3, -4, -1];
    let mut prices = policy_words(60, 220, 10, 100, 100, 0);
    let (_, sites) = run_assign(2, &ids, &records, &prices);
    assert_eq!(sites, [-1, -1, 0, 1, -1, -1]);
    prices[constants::POLICY_PRICED as usize] = 0;
    let (gpu, sites) = run_assign(2, &ids, &records, &prices);
    assert_eq!(gpu, records);
    assert_eq!(sites, [-1; 6]);
}
