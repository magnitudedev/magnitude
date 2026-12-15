//! The CPU backend's memory kinds in the topology's terms.

use seismic_topology::{HostReads, KindMemory, KindReport, Reach};

/// The backend's one kind: host memory it allocates, which every contract
/// is allocated in.
pub fn kind() -> KindReport {
    KindReport {
        id: 0,
        name: "host memory".into(),
        reach: Reach::Mapped { reads: HostReads::Cached },
        memory: KindMemory::HostRam,
    }
}

/// The pre-open CPU report uses the same permissions and worker limit as opening.
pub fn report(
    mut identity: String,
    cache: seismic_topology::CacheSize,
    processors: &seismic_topology::Processors,
) -> seismic_topology::CpuReport {
    let (availability, properties) = match crate::open::capabilities(processors) {
        Ok(host) => {
            identity.push_str(&format!(";isa={}", host.tier.tier().name()));
            (seismic_topology::Availability::Available, Some(seismic_lang::device::DeviceProperties::Cpu(host.properties)))
        }
        Err(reason) => (seismic_topology::Availability::Unavailable { reason }, None),
    };
    if cache.bytes > 0 {
        identity.push_str(&format!(";cache={}", cache.bytes));
    }
    seismic_topology::CpuReport {
        name: format!("Host CPU ({})", std::env::consts::ARCH),
        identity, cache, availability, properties,
        max_allocation: crate::MAX_ALLOCATION_BYTES,
        kind: kind(),
    }
}

#[cfg(test)]
mod tests {
    use seismic_topology::fixtures::{gb10, m4_pro, rtx3090};

    /// The recorded fixtures' CPU kind and largest allocation are the ones
    /// this backend declares.
    #[test]
    fn the_fixtures_cpu_is_the_backends() {
        for reports in [rtx3090(), m4_pro(), gb10()] {
            assert_eq!(super::kind(), reports.cpu.kind);
            assert_eq!(reports.cpu.max_allocation, crate::MAX_ALLOCATION_BYTES);
        }
    }
}

#[cfg(test)]
#[test]
fn cpu_report_does_not_invent_a_worker_when_no_core_is_allowed() {
    let empty = seismic_topology::Processors::flat(Default::default(), std::num::NonZeroUsize::MIN);
    let report = report("test".into(), seismic_topology::CacheSize::UNREPORTED, &empty);
    assert!(matches!(report.availability, seismic_topology::Availability::Unavailable { .. }));
    assert!(report.properties.is_none());
}
