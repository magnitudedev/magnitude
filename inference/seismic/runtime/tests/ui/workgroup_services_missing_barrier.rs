use seismic_operand::{GpuPhysics, GpuScalarRates, SampledRate, WorkgroupServices};

// Negative control (H2): Removing a required calibrated service field
// (`barrier_ns` on `WorkgroupServices`, `subgroup_barrier_ns` on
// `GpuPhysics::Subgroups`) must fail compilation.
fn incomplete_workgroup_services(rate: SampledRate) -> WorkgroupServices {
    WorkgroupServices {
        groups_per_ns: rate,
        fma_steps_per_ns: rate,
        fma_waves_per_ns: rate,
        bytes_per_ns: rate,
    }
}

fn incomplete_subgroup_physics(
    workgroup: WorkgroupServices,
    scalar: GpuScalarRates,
) -> GpuPhysics {
    GpuPhysics::Subgroups { workgroup, scalar }
}

fn main() {
    let _ = (incomplete_workgroup_services, incomplete_subgroup_physics);
}
