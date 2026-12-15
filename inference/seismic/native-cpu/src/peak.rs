//! CPU machine-line arithmetic using the same feature boundaries as native kernels.
use crate::{isa::HostTier, Isa, Tier};

#[derive(Clone, Copy)]
pub enum Operand {
    F32,
    Int8,
}

const ROUNDS: usize = 8;

pub struct Peak {
    steps: usize,
    chains: u32,
    operand: Operand,
    run_chain: unsafe fn(Operand, usize, u32),
}

// Generate one target-feature boundary per detected tier from the same
// table that defines the token and the feature test.
macro_rules! probes {
    ($($token:ident $name:ident $arch:tt [$($feature:tt),*];)*) => {
        $(
            #[cfg(target_arch = $arch)]
            $(#[target_feature(enable = $feature)])*
            unsafe fn $name(operand: Operand, steps: usize, unroll: u32) {
                run::<crate::$token>(operand, steps, unroll);
            }
        )*
        fn select(tier: Tier) -> unsafe fn(Operand, usize, u32) {
            match tier {
                $(
                    #[cfg(target_arch = $arch)]
                    Tier::$token => $name,
                )*
                _ => unreachable!("a detected tier belongs to this architecture"),
            }
        }
    };
}

seismic_cpu_tiers::tiers!(probes);

impl Peak {
    pub fn new(host: HostTier, operand: Operand, steps: u64, chains: u32) -> Result<Self, String> {
        if !CHAINS.contains(&u64::from(chains)) {
            return Err(format!("no {chains}-way CPU probe"));
        }
        let tier = host.tier();
        let width = match operand {
            Operand::Int8 if tier.quantized_dots() == 0 => {
                return Err("CPU tier has no quantized dot instructions".into())
            }
            Operand::Int8 if tier.vector_bytes() == 64 && tier.has("avx512vnni") => 64,
            Operand::Int8 => tier.vector_bytes().min(32),
            Operand::F32 => tier.vector_bytes() / 4,
        };
        let steps = usize::try_from(steps).map_err(|e| e.to_string())?;
        if steps == 0 || steps % (width * chains as usize * ROUNDS) != 0 {
            return Err("steps do not fill whole vector rounds".into());
        }
        Ok(Self {
            steps,
            chains,
            operand,
            run_chain: select(tier),
        })
    }

    pub fn run(&self) {
        // SAFETY: only a HostTier can select this feature boundary.
        unsafe { (self.run_chain)(self.operand, self.steps, self.chains) }
    }
}

macro_rules! chain_counts {
    ($($count:literal),*) => {
        pub const CHAINS: &[u64] = &[$($count),*];

        #[inline(always)]
        fn run<L: Isa>(operand: Operand, steps: usize, unroll: u32) {
            match unroll {
                $($count => accumulate::<L, $count>(operand, steps),)*
                _ => unreachable!("the CPU probe validated its chain count"),
            }
        }
    }
}

chain_counts!(1, 2, 4, 8, 16, 32);

#[inline(always)]
fn accumulate<L: Isa, const C: usize>(operand: Operand, steps: usize) {
    match operand {
        Operand::F32 => {
            std::hint::black_box(chains::<L, C>(std::hint::black_box(0.5), steps));
        }
        Operand::Int8 => {
            std::hint::black_box(dots::<L, C>(std::hint::black_box(1), steps));
        }
    }
}

/// The sum of C chains' values after `steps` multiply-adds among them, each
/// `chain * x + x`, a chain seeded `x` plus its index.
#[inline(always)]
fn chains<L: Isa, const C: usize>(x: f32, steps: usize) -> f32 {
    let rounds = steps / (L::TIER.vector_bytes() / 4 * C * ROUNDS);
    // SAFETY: each path's features are the tier's: its vector width says
    // which.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        match L::TIER.vector_bytes() {
            64 => x86::wide::<C>(x, rounds),
            32 => x86::avx2::<C>(x, rounds),
            _ => x86::sse::<C>(x, rounds),
        }
    }
    // SAFETY: every aarch64 tier has NEON.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::fmas::<C>(x, rounds)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::ROUNDS;
    use std::arch::x86_64::*;

    /// AVX-512's fused multiply-adds on 512-bit registers.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn wide<const C: usize>(x: f32, rounds: usize) -> f32 {
        let xs = _mm512_set1_ps(x);
        let mut chains: [__m512; C] = std::array::from_fn(|k| _mm512_set1_ps(x + k as f32));
        for _ in 0..rounds {
            for _ in 0..ROUNDS {
                for k in 0..C {
                    chains[k] = _mm512_fmadd_ps(chains[k], xs, xs);
                }
            }
        }
        chains
            .iter()
            .map(|chain| _mm512_reduce_add_ps(*chain))
            .sum()
    }

    /// AVX2's fused multiply-adds on 256-bit registers.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2<const C: usize>(x: f32, rounds: usize) -> f32 {
        let xs = _mm256_set1_ps(x);
        let mut chains: [__m256; C] = std::array::from_fn(|k| _mm256_set1_ps(x + k as f32));
        for _ in 0..rounds {
            for _ in 0..ROUNDS {
                for k in 0..C {
                    chains[k] = _mm256_fmadd_ps(chains[k], xs, xs);
                }
            }
        }
        chains
            .iter()
            .map(|chain| {
                std::mem::transmute::<__m256, [f32; 8]>(*chain)
                    .iter()
                    .sum::<f32>()
            })
            .sum()
    }

    /// SSE's multiplies and adds on 128-bit registers (no FMA).
    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse<const C: usize>(x: f32, rounds: usize) -> f32 {
        let xs = _mm_set1_ps(x);
        let mut chains: [__m128; C] = std::array::from_fn(|k| _mm_set1_ps(x + k as f32));
        for _ in 0..rounds {
            for _ in 0..ROUNDS {
                for k in 0..C {
                    chains[k] = _mm_add_ps(_mm_mul_ps(chains[k], xs), xs);
                }
            }
        }
        chains
            .iter()
            .map(|chain| {
                std::mem::transmute::<__m128, [f32; 4]>(*chain)
                    .iter()
                    .sum::<f32>()
            })
            .sum()
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::ROUNDS;
    use std::arch::aarch64::*;

    /// NEON's fused multiply-adds on 128-bit registers.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn fmas<const C: usize>(x: f32, rounds: usize) -> f32 {
        let xs = vdupq_n_f32(x);
        let mut chains: [float32x4_t; C] = std::array::from_fn(|k| vdupq_n_f32(x + k as f32));
        for _ in 0..rounds {
            for _ in 0..ROUNDS {
                for k in 0..C {
                    chains[k] = vfmaq_f32(xs, chains[k], xs);
                }
            }
        }
        chains.iter().map(|chain| vaddvq_f32(*chain)).sum()
    }
}

/// The wrapped sum of C accumulators after `steps` int8 multiply-adds among
/// them.
#[inline(always)]
fn dots<L: Isa, const C: usize>(byte: i8, steps: usize) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if L::TIER.vector_bytes() == 64 && L::TIER.has("avx512vnni") {
        use std::arch::x86_64::*;
        // SAFETY: the tier has AVX-512 VNNI; the peak runs its whole
        // registers, twice the forms' 256-bit dots.
        unsafe {
            let operand = _mm512_set1_epi8(byte);
            let mut sums: [__m512i; C] = std::array::from_fn(|k| _mm512_set1_epi32(k as i32));
            for _ in 0..steps / (64 * C * ROUNDS) {
                for _ in 0..ROUNDS {
                    for sum in sums.iter_mut() {
                        *sum = crate::quantized_dot_wide::<L>(*sum, operand, operand);
                    }
                }
            }
            return sums.iter().fold(0u32, |total, sum| {
                let lanes: [i32; 16] = std::mem::transmute(*sum);
                lanes
                    .iter()
                    .fold(total, |total, lane| total.wrapping_add(*lane as u32))
            });
        }
    }
    #[cfg(target_arch = "x86_64")]
    if L::QUANTIZED_DOTS > 0 {
        use std::arch::x86_64::*;
        // SAFETY: the tier's features are this function's, inlined into its
        // boundary; its dots are the INT8 form's.
        unsafe {
            let operand = _mm256_set1_epi8(byte);
            let mut sums: [__m256i; C] = std::array::from_fn(|k| _mm256_set1_epi32(k as i32));
            for _ in 0..steps / (32 * C * ROUNDS) {
                for _ in 0..ROUNDS {
                    for sum in sums.iter_mut() {
                        // The pair products do not depend on the accumulator,
                        // so a tier without a fused dot reads its weights
                        // opaquely, else they would be hoisted out of the
                        // loop and shared between accumulators.
                        let weights = if L::QUANTIZED_DOTS == 1 {
                            std::hint::black_box(operand)
                        } else {
                            operand
                        };
                        *sum = crate::quantized_dot::<L>(*sum, weights, operand);
                    }
                }
            }
            return sums.iter().fold(0u32, |total, sum| {
                let lanes: [i32; 8] = std::mem::transmute(*sum);
                lanes
                    .iter()
                    .fold(total, |total, lane| total.wrapping_add(*lane as u32))
            });
        }
    }
    #[cfg(target_arch = "aarch64")]
    if L::QUANTIZED_DOTS > 0 {
        use std::arch::aarch64::*;
        // SAFETY: the tier has NEON's dot product.
        unsafe {
            let operand = vdupq_n_s8(byte);
            let mut sums: [int32x4_t; C] = std::array::from_fn(|k| vdupq_n_s32(k as i32));
            for _ in 0..steps / (16 * C * ROUNDS) {
                for _ in 0..ROUNDS {
                    for sum in sums.iter_mut() {
                        *sum = crate::quantized_dot_neon(*sum, operand, operand);
                    }
                }
            }
            return sums.iter().fold(0u32, |total, sum| {
                total.wrapping_add(vaddvq_s32(*sum) as u32)
            });
        }
    }
    // A tier with no quantized dots is refused before this runs: a scalar
    // loop of ours would time nothing of the hardware.
    unreachable!("the job refuses the int8 probe on a tier without quantized dots")
}

#[cfg(test)]
#[test]
fn cpu_peak_validates_chains_and_whole_rounds_before_issue() {
    let Some(host) = HostTier::detect() else { return };
    let round = (host.tier().vector_bytes() / 4 * ROUNDS) as u64;
    for &count in CHAINS {
        assert!(Peak::new(host, Operand::F32, count * round, count as u32).is_ok());
        assert!(Peak::new(host, Operand::F32, count * round - 1, count as u32).is_err());
    }
    for count in [0, 3, 64] {
        assert!(Peak::new(host, Operand::F32, 64 * round, count).is_err());
    }
    assert!(Peak::new(host, Operand::F32, 0, 1).is_err());
    assert_eq!(Peak::new(host, Operand::Int8, 512, 1).is_ok(), host.tier().quantized_dots() > 0);
}
