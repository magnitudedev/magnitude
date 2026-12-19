// Reductions of the CPU entries, in the defined order of
// `seismic::cpu::reduce` (fixed lanes, fixed combine tree), so every tier
// gives the same bits. The counterpart of `metal/lib/core/reduce.h`,
// `cuda/lib/core/reduce.cuh` and `vulkan/lib/core/reduce.glsl`.

pub use seismic::cpu::reduce::{argmax, dot, max, sum, sum_squares};
use seismic::cpu::reduce::{LANES, combine};

/// `sum(exp(x - shift))`, each exponential accumulated into its lane.
#[inline(always)]
pub fn sum_exp(values: &[f32], shift: f32) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let chunks = values.chunks_exact(LANES);
    let tail = chunks.remainder();
    for chunk in chunks {
        for lane in 0..LANES {
            lanes[lane] += (chunk[lane] - shift).exp();
        }
    }
    for (lane, &value) in tail.iter().enumerate() {
        lanes[lane] += (value - shift).exp();
    }
    combine(lanes)
}

/// `1 / sqrt(sum(x^2) / len + epsilon)`: the RMS normalization factor of a
/// row. The portable bodies sum the squares in any order.
#[inline(always)]
pub fn rms_inverse(x: &[f32], epsilon: f32) -> f32 {
    1.0 / (sum_squares(x) / x.len() as f32 + epsilon).sqrt()
}
