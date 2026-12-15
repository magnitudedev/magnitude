use super::ShardedMeshExecutor;
use seismic::group::GroupLinkCurveBound;

impl ShardedMeshExecutor {
    /// A repeated CPU executor identity cannot name two distinct rank endpoints
    /// in a persistent link table. The live group can still be measured directly.
    /// Commit a new bound only after its own transfers and fit have succeeded.
    pub fn calibrate_host_staged(&mut self, charges: &[seismic::Charges]) -> Result<(), String> {
        let measured = self
            .device_group
            .measure_host_staged_curve(charges)?
            .ok_or("group does not support host-staged collective measurements")?;
        self.link_curve_bound = GroupLinkCurveBound::Calibrated(measured);
        Ok(())
    }
}
