//! Integration tests verifying `MemoryLimits` enforcement across `Fit`,
//! `MemoryBudget::{stable, live_status}`, `MeshBudget`, and `Reading::device_with_limits`
//! using recorded hardware fixtures (zero `Devices::discover`).

use magnitude_executor::memory::supply::Reading;
use magnitude_executor::platform::{Fit, FitMode};
use magnitude_executor::{MemoryBudget, MeshBudget};
use seismic::{
    BackendName, ColdPages, Counted, Harm, HostSample, Lag, MemoryLimits, PhysicalIdentity,
    PressureLevel, RuntimeStatus, Sample, Status, StoreKind, StoreMemoryLimit, Supply,
};
use std::collections::BTreeMap;
use std::time::{Duration, Instant, SystemTime};

const GIB: u64 = 1 << 30;

fn host_sample_with_limit(total: u64, free: u64, limit: &StoreMemoryLimit) -> HostSample {
    let at = Instant::now();
    let extra = limit.reserve_bytes.unwrap_or(0).min(total);
    HostSample {
        at,
        page_bytes: 4096,
        total: total.saturating_sub(extra),
        supply: Supply {
            free_beyond_target: i64::try_from(free).unwrap().saturating_sub(extra as i64),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        counted: Counted {
            at,
            lag: Duration::ZERO,
        },
        cold: ColdPages::default(),
        evicted_anon: 0,
        own_reclaimed: None,
        wired: None,
        harm: Some(Harm { machine: 0, own: 0 }),
        pressure: Some(PressureLevel::Normal),
        lag: Lag {
            release: Duration::ZERO,
            growth: Duration::ZERO,
        },
        user_reserve: extra,
        user_cap: limit.max_bytes,
    }
}

#[test]
fn memory_limits_unified_discrete_per_gpu_and_mesh_split() {
    // 1. Apple Silicon unified memory: host.max_bytes caps budget below OS wired limit,
    //    never overrides a tighter OS wired limit, and leaves topology physical RAM untouched.
    let mac_topo = seismic::fixtures::recorded::m4_pro();
    let mac_phys_ram = mac_topo.host_ram().capacity().value;
    let mac_exec = mac_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Metal)
        .unwrap();
    let mac_free = mac_phys_ram.saturating_sub(8 * GIB);

    let auto_status = Status {
        sample: Sample {
            taken: SystemTime::now(),
            host: host_sample_with_limit(mac_phys_ram, mac_free, &StoreMemoryLimit::default()),
            volumes: Vec::new(),
            executors: vec![mac_exec.id()],
            grants: Vec::new(),
            memory_limits: MemoryLimits::default(),
        },
        runtime: RuntimeStatus::default(),
    };
    let auto_stable = MemoryBudget::stable(&mac_topo, mac_exec, &auto_status).unwrap();
    assert_eq!(mac_topo.host_ram().capacity().value, mac_phys_ram);

    let tight_cap = 20 * GIB;
    let tight_mac_limits = MemoryLimits {
        host: StoreMemoryLimit {
            max_bytes: Some(tight_cap),
            reserve_bytes: None,
        },
        ..Default::default()
    };
    let tight_mac_status = Status {
        sample: Sample {
            taken: SystemTime::now(),
            host: host_sample_with_limit(mac_phys_ram, mac_free, &tight_mac_limits.host),
            volumes: Vec::new(),
            executors: vec![mac_exec.id()],
            grants: Vec::new(),
            memory_limits: tight_mac_limits,
        },
        runtime: RuntimeStatus::default(),
    };
    let tight_stable = MemoryBudget::stable(&mac_topo, mac_exec, &tight_mac_status).unwrap();
    let tight_live = MemoryBudget::live_status(&mac_topo, mac_exec, &tight_mac_status).unwrap();
    assert!(tight_stable.device.capacity <= tight_cap);
    assert!(tight_stable.device.capacity < auto_stable.device.capacity);
    assert!(tight_live.device.available <= tight_cap);
    assert_eq!(mac_topo.host_ram().capacity().value, mac_phys_ram);

    // User cap above OS wired ceiling never overrides OS wired ceiling.
    let loose_mac_limits = MemoryLimits {
        host: StoreMemoryLimit {
            max_bytes: Some(mac_phys_ram),
            reserve_bytes: None,
        },
        ..Default::default()
    };
    let loose_mac_status = Status {
        sample: Sample {
            taken: SystemTime::now(),
            host: host_sample_with_limit(mac_phys_ram, mac_free, &loose_mac_limits.host),
            volumes: Vec::new(),
            executors: vec![mac_exec.id()],
            grants: Vec::new(),
            memory_limits: loose_mac_limits,
        },
        runtime: RuntimeStatus::default(),
    };
    let loose_stable = MemoryBudget::stable(&mac_topo, mac_exec, &loose_mac_status).unwrap();
    assert_eq!(loose_stable.device.capacity, auto_stable.device.capacity);

    // 2. Dual discrete GPUs: per-GPU override replaces global `vram` (never stacks)
    //    and flows directly into asymmetric `MeshBudget` shares.
    let uuid_a = [0x11u8; 16];
    let uuid_b = [0x22u8; 16];
    let mut gpu_reports = seismic::fixtures::linux_host(64 * GIB);
    let mut cuda_a = seismic::fixtures::rtx3090_cuda(uuid_a);
    cuda_a.luid = None;
    cuda_a.total = 24 * GIB;
    cuda_a.max_allocation = 24 * GIB;
    cuda_a.memory = seismic::fixtures::CudaMemory::Own {
        capacity: Ok(seismic::fixtures::CudaCapacity::ContextAdjusted(24 * GIB)),
    };
    let mut cuda_b = seismic::fixtures::rtx3090_cuda(uuid_b);
    cuda_b.luid = None;
    cuda_b.total = 24 * GIB;
    cuda_b.max_allocation = 24 * GIB;
    cuda_b.memory = seismic::fixtures::CudaMemory::Own {
        capacity: Ok(seismic::fixtures::CudaCapacity::ContextAdjusted(24 * GIB)),
    };
    gpu_reports.cuda.push(cuda_a);
    gpu_reports.cuda.push(cuda_b);
    let gpu_topo = seismic::fixtures::topology(&gpu_reports);
    let cuda_execs: Vec<_> = gpu_topo
        .executors()
        .iter()
        .filter(|e| e.backend() == BackendName::Cuda)
        .collect();
    assert_eq!(cuda_execs.len(), 2);

    let mut devices = BTreeMap::new();
    devices.insert(
        PhysicalIdentity::Uuid(uuid_a),
        StoreMemoryLimit {
            max_bytes: Some(8 * GIB),
            reserve_bytes: None,
        },
    );
    let mesh_limits = MemoryLimits {
        host: StoreMemoryLimit {
            max_bytes: Some(40 * GIB),
            reserve_bytes: None,
        },
        vram: StoreMemoryLimit {
            max_bytes: Some(16 * GIB),
            reserve_bytes: None,
        },
        devices,
    };
    let gpu_status = Status {
        sample: Sample {
            taken: SystemTime::now(),
            host: host_sample_with_limit(64 * GIB, 56 * GIB, &mesh_limits.host),
            volumes: Vec::new(),
            executors: cuda_execs.iter().map(|e| e.id()).collect(),
            grants: Vec::new(),
            memory_limits: mesh_limits,
        },
        runtime: RuntimeStatus::default(),
    };
    let budget_a = MemoryBudget::stable(&gpu_topo, cuda_execs[0], &gpu_status).unwrap();
    let budget_b = MemoryBudget::stable(&gpu_topo, cuda_execs[1], &gpu_status).unwrap();
    assert!(budget_a.device.capacity <= 8 * GIB);
    assert!(budget_b.device.capacity <= 16 * GIB);
    assert!(budget_b.device.capacity > budget_a.device.capacity);
    assert_eq!(budget_a.host.unwrap().capacity, 40 * GIB);
    assert_eq!(budget_b.host.unwrap().capacity, 40 * GIB);

    let mesh = MeshBudget::from_budgets(vec![budget_a, budget_b]).unwrap();
    assert!(mesh.devices[1].available > mesh.devices[0].available);
    assert!(mesh.devices.iter().map(|d| d.available).sum::<u64>() <= 24 * GIB);

    // 3. `Fit::place` enforces shared unified host cap across APU dedicated carve-out + HostRam.
    let strix = seismic::fixtures::recorded::strix_halo_windows();
    let apu_store = strix
        .stores()
        .iter()
        .find(|s| matches!(s.kind(), StoreKind::DeviceMemory(_)))
        .expect("APU carve-out store")
        .id();
    let host_store = strix.host_ram().id();
    let apu_cap = 24 * GIB;
    let apu_limits = MemoryLimits {
        host: StoreMemoryLimit {
            max_bytes: Some(apu_cap),
            reserve_bytes: None,
        },
        ..Default::default()
    };
    let apu_status = Status {
        sample: Sample {
            taken: SystemTime::now(),
            host: host_sample_with_limit(
                strix.host_ram().capacity().value,
                strix.host_ram().capacity().value,
                &apu_limits.host,
            ),
            volumes: Vec::new(),
            executors: strix.executors().iter().map(|e| e.id()).collect(),
            grants: Vec::new(),
            memory_limits: apu_limits,
        },
        runtime: RuntimeStatus::default(),
    };
    let fit = Fit::new(&strix, &apu_status);
    let demand_fit = fit
        .demand(&[], &[(apu_store, 16 * GIB), (host_store, 16 * GIB)], FitMode::Stable)
        .unwrap();
    assert!(!demand_fit.fits(), "combined APU + HostRam demand must not exceed unified host cap");
    let total_placed: u64 = demand_fit.placed.iter().map(|(_, b)| *b).sum();
    assert_eq!(total_placed, apu_cap);

    // 4. `Reading::device_with_limits` preserves exact `used = total - supply`
    //    under both `reserve_bytes` and `max_bytes`.
    let raw_free = 18 * GIB;
    let physical = 24 * GIB;
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let baseline_r = Reading::device(physical, raw_free, lag);
    let limited_r = Reading::device_with_limits(
        physical,
        raw_free,
        lag,
        StoreMemoryLimit {
            max_bytes: Some(12 * GIB),
            reserve_bytes: Some(4 * GIB),
        },
    );
    let baseline_used = i128::from(baseline_r.total()) - baseline_r.supply().signed_total();
    let limited_used = i128::from(limited_r.total()) - limited_r.supply().signed_total();
    assert_eq!(limited_used, baseline_used);
    assert_eq!(limited_r.total(), 20 * GIB);
    assert_eq!(limited_r.capacity(), 12 * GIB);
    assert_eq!(limited_r.supply().total(), 14 * GIB);
}
