use seismic_operand::DeviceSpec;
use seismic_schedule::physics::ResourceGraph;

// Negative control (H2): Static `DeviceSpec` (uncalibrated hardware spec)
// cannot authorize a calibrated `ResourceGraph::from_physics`.
fn build_graph_without_calibration(spec: &DeviceSpec) -> ResourceGraph {
    ResourceGraph::from_physics(spec)
}

fn main() {
    let _ = build_graph_without_calibration;
}
