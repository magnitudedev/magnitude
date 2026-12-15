use seismic_measure::{GigaBytesPerSec, Measured};

// Negative control (H2): Measured<T> fields are private and from_probe is
// crate-private so raw literals / analytical peaks cannot enter FloorLedger
// or MeasuredCeilings at compile time.
fn fabricate_measured_bandwidth() -> Measured<GigaBytesPerSec> {
    Measured {
        value: GigaBytesPerSec(1024.0),
        rel_iqr: None,
        fingerprint: [0u8; 32],
    }
}

fn main() {
    let _ = fabricate_measured_bandwidth;
}
