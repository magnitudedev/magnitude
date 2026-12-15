use seismic_operand::{MemoryPhysics, OperationalReads, SampledRate};

// Negative control (H2): Removing a required calibrated memory tier rate
// (`l2_read`) from `MemoryPhysics::Attributed` must fail compilation.
fn incomplete_attributed_memory(
    dram_read: SampledRate,
    curve: OperationalReads,
) -> MemoryPhysics {
    MemoryPhysics::Attributed { dram_read, curve }
}

fn main() {
    let _ = incomplete_attributed_memory;
}
