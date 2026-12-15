//! Instruction probes use the same OS and feature snapshot as the opened
//! pool. A missing signedness is an unsupported service, never an emulation.

use crate::Instructions;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorProduct {
    Signed,
    Unsigned,
    Mixed,
    Bf16,
}

pub struct VectorProbe {
    run: unsafe fn(usize),
    products: usize,
}

impl VectorProbe {
    pub fn products(&self, rounds: usize) -> usize {
        self.products * rounds
    }

    pub fn run(&self, rounds: std::num::NonZeroUsize) {
        // SAFETY: only Executor::vector_product selects a kernel, using
        // opened permissions for the exact instruction and vector width.
        unsafe { (self.run)(rounds.get()) }
    }
}

impl crate::Executor {
    pub fn vector_product(&self, product: VectorProduct) -> Result<VectorProbe, String> {
        use VectorProduct::*;
        let (run, lanes): (unsafe fn(usize), usize) = match (self.instructions(), product) {
            #[cfg(target_arch = "x86_64")]
            (
                Instructions::X86 {
                    avx512f: true,
                    vnni: true,
                    ..
                },
                Mixed,
            ) => (mixed, 64),
            #[cfg(target_arch = "x86_64")]
            (
                Instructions::X86 {
                    avx512f: true,
                    bf16: true,
                    ..
                },
                Bf16,
            ) => (bf16, 32),
            #[cfg(target_arch = "aarch64")]
            (
                Instructions::Arm {
                    neon: true,
                    dotprod: true,
                    ..
                },
                Signed,
            ) => (signed, 16),
            #[cfg(target_arch = "aarch64")]
            (
                Instructions::Arm {
                    neon: true,
                    dotprod: true,
                    ..
                },
                Unsigned,
            ) => (unsigned, 16),
            #[cfg(target_arch = "aarch64")]
            (
                Instructions::Arm {
                    neon: true,
                    i8mm: true,
                    ..
                },
                Mixed,
            ) => (mixed, 16),
            _ => {
                return Err(format!(
                    "opened CPU cannot issue {product:?} vector product"
                ))
            }
        };
        Ok(VectorProbe {
            run,
            products: 4 * lanes,
        })
    }
}

// Four independent result registers, each updated once per counted round.
// Opaque assembly prevents constant input folding or removal of unused sums.
#[cfg(target_arch = "x86_64")]
macro_rules! zmm_product {
    ($name:ident, $op:literal, $bits:expr) => {
        unsafe fn $name(rounds: usize) {
            // SAFETY: the caller proved the opcode and a nonzero trip count.
            // Inputs are one broadcast word. All touched registers are listed.
            unsafe {
                core::arch::asm!(
                    "vpbroadcastd zmm4, {bits:e}",
                    "vpxord zmm0, zmm0, zmm0", "vpxord zmm1, zmm1, zmm1",
                    "vpxord zmm2, zmm2, zmm2", "vpxord zmm3, zmm3, zmm3",
                    "2:",
                    concat!($op, " zmm0, zmm4, zmm4"),
                    concat!($op, " zmm1, zmm4, zmm4"),
                    concat!($op, " zmm2, zmm4, zmm4"),
                    concat!($op, " zmm3, zmm4, zmm4"),
                    "dec {count}", "jnz 2b",
                    count = inout(reg) rounds => _, bits = in(reg) $bits,
                    out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _,
                    options(nostack, nomem),
                );
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
zmm_product!(mixed, "vpdpbusd", 0x0101_0101u32);
#[cfg(target_arch = "x86_64")]
zmm_product!(bf16, "vdpbf16ps", 0x3f80_3f80u32);

#[cfg(target_arch = "aarch64")]
macro_rules! neon_product {
    ($name:ident, $feature:literal, $op:literal) => {
        #[target_feature(enable = $feature)]
        unsafe fn $name(rounds: usize) {
            // SAFETY: the caller proved the instruction set and trip count.
            unsafe {
                core::arch::asm!(
                    "movi v4.16b, #1", "movi v0.4s, #0", "movi v1.4s, #0",
                    "movi v2.4s, #0", "movi v3.4s, #0",
                    "2:",
                    concat!($op, " v0.4s, v4.16b, v4.16b"),
                    concat!($op, " v1.4s, v4.16b, v4.16b"),
                    concat!($op, " v2.4s, v4.16b, v4.16b"),
                    concat!($op, " v3.4s, v4.16b, v4.16b"),
                    "subs {count}, {count}, #1", "b.ne 2b",
                    count = inout(reg) rounds => _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _,
                    options(nostack, nomem),
                );
            }
        }
    };
}
#[cfg(target_arch = "aarch64")]
neon_product!(signed, "dotprod", "sdot");
#[cfg(target_arch = "aarch64")]
neon_product!(unsigned, "dotprod", "udot");
#[cfg(target_arch = "aarch64")]
neon_product!(mixed, "i8mm", "usdot");
