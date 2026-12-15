//! Measure on the opened Metal queue using the same formed MSL and GPU
//! timestamps as production. Matrix evidence belongs to the exact atom.

use super::ProbeContext;
use seismic_operand::{PhysicalService, SampledRate};

pub(super) fn measure(
    ctx: &ProbeContext<'_>,
    service: PhysicalService,
) -> Result<SampledRate, String> {
    use PhysicalService::*;
    match service {
        GpuScalar(op) => super::gpu_scalar::measure(ctx, op),
        CpuScalar(..) | CpuQ8(..) | CpuTileSession => {
            Err("CPU scalar service unavailable on GPU".into())
        }
        DramRead | L2Read | Launch | VectorF32 | Matrix(_) => ctx.common(service),
        WorkgroupMemory | WorkgroupBarrier | SubgroupBarrier => {
            super::workgroup::measure(ctx, service)
        }
        LoadStore | PackedIntDot(..) => super::issue::measure(ctx, service),
        GpuFmaStep | GpuFmaWave => super::occupancy::measure(ctx, service),
        GpuGroup => super::occupancy::group_issue(ctx),
    }
}
