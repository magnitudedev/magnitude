use seismic_runtime::DevicePhysics;

// Negative control (H2): DevicePhysics is sealed with private fields so no
// caller can fabricate uncalibrated physics or omit required services.
fn fabricate_device_physics() -> DevicePhysics {
    DevicePhysics {}
}

fn main() {
    let _ = fabricate_device_physics;
}
