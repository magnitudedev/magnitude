//! OS and architecture permissions used by the CPU compiler. Capture them
//! once, before the first pool starts, independently of its worker width.
use seismic_native_cpu::amx::CpuAmxSupport;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instructions {
    X86 {
        avx2: bool,
        avx512f: bool,
        vnni: bool,
        fp16: bool,
        bf16: bool,
        amx: CpuAmxSupport,
    },
    Arm {
        neon: bool,
        dotprod: bool,
        i8mm: bool,
        fp16: bool,
        sme2: bool,
    },
}

impl Instructions {
    pub fn host() -> Self {
        static HOST: std::sync::OnceLock<Instructions> = std::sync::OnceLock::new();
        *HOST.get_or_init(Self::detect)
    }

    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            Self::X86 {
                avx2: has!("avx2"),
                avx512f: has!("avx512f"),
                vnni: has!("avx512vnni"),
                fp16: has!("avx512fp16"),
                bf16: has!("avx512bf16"),
                amx: seismic_native_cpu::amx::support(),
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::is_aarch64_feature_detected as has;
            Self::Arm {
                neon: has!("neon"),
                dotprod: has!("dotprod"),
                i8mm: has!("i8mm"),
                fp16: has!("fp16"),
                sme2: host_has_sme2(),
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn host_has_sme2() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let mut val: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        // SAFETY: `val` and `len` are valid stack locals for `sysctlbyname`.
        let rc = unsafe {
            libc::sysctlbyname(
                c"hw.optional.arm.FEAT_SME2".as_ptr(),
                (&mut val as *mut i32).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        rc == 0 && val != 0
    }
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        // Linux AArch64 `AT_HWCAP2` bit 37 (`HWCAP2_SME2`).
        const HWCAP2_SME2: libc::c_ulong = 1 << 37;
        // SAFETY: `getauxval` reads the immutable process auxiliary vector.
        let hwcap2 = unsafe { libc::getauxval(libc::AT_HWCAP2) };
        (hwcap2 & HWCAP2_SME2) != 0
    }
    #[cfg(not(all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux"))))]
    {
        false
    }
}
