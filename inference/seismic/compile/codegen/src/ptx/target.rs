use super::*;

/// Locked CUDA SM semantic floor (`sm_70` Volta / V100: Independent Thread Scheduling).
pub const PTX_MIN_SM_FLOOR: u16 = 70;

/// Non-monotonic SM architecture legality predicate for PTX instructions.
///
/// Forward-compatible instructions use [`MinSm`](Self::MinSm), while
/// architecture-locked (`a`-suffixed) Hopper/Blackwell instructions use
/// explicit family predicates because SM capability is NOT monotonic across
/// `sm_90a` (`wgmma`), `sm_100a` (`tcgen05`), and `sm_120a` (warp `block_scale`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxArchConstraint {
    /// Forward-compatible minimum SM decimal code (`target.sm_code() >= min_sm`).
    MinSm(u16),
    /// Hopper `sm_90a`-only (`wgmma.*` — unsupported on `sm_100a` and `sm_120a`).
    Sm90aOnly,
    /// Datacenter Blackwell `sm_100a`-family only (`tcgen05.*` / TMEM — unsupported on `sm_120a`).
    Sm100aOnly,
    /// Consumer/Workstation Blackwell warp-level `block_scale` (`sm_120a` / `sm_121a`).
    Sm120aFamily,
}

impl PtxArchConstraint {
    /// True iff `target` satisfies this architecture constraint.
    pub const fn matches(self, target: PtxTarget) -> bool {
        match self {
            Self::MinSm(min_sm) => target.sm_code() >= min_sm,
            Self::Sm90aOnly => target.sm_code() == 90,
            Self::Sm100aOnly => target.sm_major == 10,
            Self::Sm120aFamily => target.sm_major == 12,
        }
    }
}

impl fmt::Display for PtxArchConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MinSm(sm) => write!(f, "sm_{sm}+"),
            Self::Sm90aOnly => f.write_str("sm_90a"),
            Self::Sm100aOnly => f.write_str("sm_100a"),
            Self::Sm120aFamily => f.write_str("sm_120a"),
        }
    }
}

/// Declarative PTX ISA / SM requirement attached to target instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxInstReq {
    /// Architecture legality predicate (monotonic `MinSm` or explicit `a`-suffix family).
    pub arch: PtxArchConstraint,
    /// Minimum PTX ISA `(major, minor)` version.
    pub min_ptx: (u8, u8),
    /// Whether `.target sm_XXa` architecture-locked suffix is required (Hopper/Blackwell).
    pub requires_arch_suffix: bool,
}

impl PtxInstReq {
    pub const BASELINE_SM70: Self = Self {
        arch: PtxArchConstraint::MinSm(70),
        min_ptx: (6, 0),
        requires_arch_suffix: false,
    };
    pub const MMA_F16_SM70: Self = Self {
        arch: PtxArchConstraint::MinSm(70),
        min_ptx: (6, 4),
        requires_arch_suffix: false,
    };
    pub const LDMATRIX_X4: Self = Self {
        arch: PtxArchConstraint::MinSm(75),
        min_ptx: (6, 5),
        requires_arch_suffix: false,
    };
    pub const LDMATRIX_X2: Self = Self {
        arch: PtxArchConstraint::MinSm(75),
        min_ptx: (6, 5),
        requires_arch_suffix: false,
    };
    pub const MMA_SM75: Self = Self {
        arch: PtxArchConstraint::MinSm(75),
        min_ptx: (6, 5),
        requires_arch_suffix: false,
    };
    pub const MMA_SM80: Self = Self {
        arch: PtxArchConstraint::MinSm(80),
        min_ptx: (7, 0),
        requires_arch_suffix: false,
    };
    pub const MAX_NAN_SM80: Self = Self {
        arch: PtxArchConstraint::MinSm(80),
        min_ptx: (7, 0),
        requires_arch_suffix: false,
    };
    pub const DP4A: Self = Self {
        arch: PtxArchConstraint::MinSm(61),
        min_ptx: (5, 0),
        requires_arch_suffix: false,
    };
    pub const CP_ASYNC: Self = Self {
        arch: PtxArchConstraint::MinSm(80),
        min_ptx: (7, 0),
        requires_arch_suffix: false,
    };
    pub const BF16: Self = Self {
        arch: PtxArchConstraint::MinSm(80),
        min_ptx: (7, 0),
        requires_arch_suffix: false,
    };
    pub const L2_CACHE_HINT: Self = Self {
        arch: PtxArchConstraint::MinSm(80),
        min_ptx: (7, 4),
        requires_arch_suffix: false,
    };
    pub const MMA_FP8_SM89: Self = Self {
        arch: PtxArchConstraint::MinSm(89),
        min_ptx: (8, 4),
        requires_arch_suffix: false,
    };
    pub const PDL_SM90: Self = Self {
        arch: PtxArchConstraint::MinSm(90),
        min_ptx: (8, 3),
        requires_arch_suffix: false,
    };
    pub const TMA_SM90: Self = Self {
        arch: PtxArchConstraint::MinSm(90),
        min_ptx: (8, 0),
        requires_arch_suffix: false,
    };
    pub const SETMAXNREG_SM90A: Self = Self {
        arch: PtxArchConstraint::MinSm(90),
        min_ptx: (8, 0),
        requires_arch_suffix: true,
    };
    pub const WGMMA_SM90A: Self = Self {
        arch: PtxArchConstraint::Sm90aOnly,
        min_ptx: (8, 0),
        requires_arch_suffix: true,
    };
    pub const TCGEN05_SM100A: Self = Self {
        arch: PtxArchConstraint::Sm100aOnly,
        min_ptx: (8, 6),
        requires_arch_suffix: true,
    };
    pub const BLACKWELL_FP4: Self = Self {
        arch: PtxArchConstraint::Sm120aFamily,
        min_ptx: (8, 7),
        requires_arch_suffix: true,
    };

    /// True iff `target` satisfies both the SM architecture constraint and
    /// driver PTX ISA ceiling (and meets the locked `sm_70` semantic floor).
    pub const fn is_supported_on(self, target: PtxTarget) -> bool {
        target.sm_code() >= PTX_MIN_SM_FLOOR
            && self.arch.matches(target)
            && (target.driver_max_ptx.0 > self.min_ptx.0
                || (target.driver_max_ptx.0 == self.min_ptx.0
                    && target.driver_max_ptx.1 >= self.min_ptx.1))
    }
}

/// Exact CUDA SM compute-capability target + driver PTX ceiling and launch
/// limits for PTX emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxTarget<'d> {
    pub(super) matrix_support: crate::MatrixSupport<'d>,
    pub(super) sm_major: u16,
    pub(super) sm_minor: u16,
    /// Maximum PTX ISA `(major, minor)` supported by the active CUDA driver
    /// (`cuDriverGetVersion()`). Defaults to `(u8::MAX, u8::MAX)` when unbounded.
    pub(super) driver_max_ptx: (u8, u8),
    /// Maximum CUDA kernel `.param` space size in bytes (from
    /// `DeviceSpec::limits().max_param_bytes` when constructed via
    /// [`Self::from_device_spec`]; defaults to [`CUDA_MAX_PARAM_BYTES`]).
    pub(super) max_param_bytes: usize,
    /// Maximum dynamic shared memory per CTA in bytes (from
    /// `DeviceSpec::limits().max_smem_bytes_per_cta` when constructed via
    /// [`Self::from_device_spec`], or the exhaustive known-SM table).
    pub(super) max_smem_bytes: Option<u32>,
    /// Architectural maximum resident CTAs per SM (from `DeviceSpec` or known-SM table).
    pub(super) max_ctas_per_sm: Option<u32>,
    /// Architectural maximum resident warps per SM (from `DeviceSpec` or known-SM table).
    pub(super) max_warps_per_sm: Option<u32>,
}

/// Exhaustive architectural limits for known NVIDIA SM compute capabilities (`sm_70+`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SmArchSpec {
    max_smem_bytes: u32,
    max_ctas_per_sm: u32,
    max_warps_per_sm: u32,
    baseline_ptx: (u8, u8),
}

const fn lookup_sm_arch_spec(sm_code: u16) -> Option<SmArchSpec> {
    match sm_code {
        // Volta V100: 96 KiB SMEM
        70 => Some(SmArchSpec {
            max_smem_bytes: 98_304,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 64,
            baseline_ptx: (6, 0),
        }),
        // Volta Xavier: 96 KiB SMEM
        72 => Some(SmArchSpec {
            max_smem_bytes: 98_304,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 64,
            baseline_ptx: (6, 1),
        }),
        // Turing: 64 KiB SMEM
        75 => Some(SmArchSpec {
            max_smem_bytes: 65_536,
            max_ctas_per_sm: 16,
            max_warps_per_sm: 32,
            baseline_ptx: (6, 5),
        }),
        // Ampere A100: 163 KiB SMEM
        80 => Some(SmArchSpec {
            max_smem_bytes: 166_912,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 64,
            baseline_ptx: (7, 0),
        }),
        // Ampere GA10x (RTX 3090 / A40): 99 KiB SMEM
        86 => Some(SmArchSpec {
            max_smem_bytes: 101_376,
            max_ctas_per_sm: 16,
            max_warps_per_sm: 48,
            baseline_ptx: (7, 1),
        }),
        // Ampere Jetson Orin: 163 KiB SMEM
        87 => Some(SmArchSpec {
            max_smem_bytes: 166_912,
            max_ctas_per_sm: 16,
            max_warps_per_sm: 48,
            baseline_ptx: (7, 4),
        }),
        // Ada Lovelace (RTX 4090 / L40): 99 KiB SMEM
        89 => Some(SmArchSpec {
            max_smem_bytes: 101_376,
            max_ctas_per_sm: 24,
            max_warps_per_sm: 48,
            baseline_ptx: (7, 8),
        }),
        // Hopper H100: 227 KiB SMEM
        90 => Some(SmArchSpec {
            max_smem_bytes: 232_448,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 64,
            baseline_ptx: (8, 3),
        }),
        // Datacenter Blackwell B200: 227 KiB SMEM
        100 => Some(SmArchSpec {
            max_smem_bytes: 232_448,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 64,
            baseline_ptx: (8, 6),
        }),
        // Blackwell Thor: 227 KiB SMEM
        101 => Some(SmArchSpec {
            max_smem_bytes: 232_448,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 64,
            baseline_ptx: (8, 6),
        }),
        // Datacenter Blackwell B300: 227 KiB SMEM
        103 => Some(SmArchSpec {
            max_smem_bytes: 232_448,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 64,
            baseline_ptx: (8, 8),
        }),
        // Consumer Blackwell RTX 5090: 99 KiB SMEM
        120 => Some(SmArchSpec {
            max_smem_bytes: 101_376,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 48,
            baseline_ptx: (8, 7),
        }),
        // Workstation Blackwell GB10: 99 KiB SMEM
        121 => Some(SmArchSpec {
            max_smem_bytes: 101_376,
            max_ctas_per_sm: 32,
            max_warps_per_sm: 48,
            baseline_ptx: (8, 8),
        }),
        _ => None,
    }
}

impl<'d> PtxTarget<'d> {
    pub const SM70: Self = Self::new(7, 0);
    pub const SM75: Self = Self::new(7, 5);
    pub const SM80: Self = Self::new(8, 0);
    pub const SM86: Self = Self::new(8, 6);
    pub const SM89: Self = Self::new(8, 9);
    pub const SM90: Self = Self::new(9, 0);
    pub const SM100: Self = Self::new(10, 0);
    pub const SM120: Self = Self::new(12, 0);
    pub const SM121: Self = Self::new(12, 1);

    pub const fn new(sm_major: u16, sm_minor: u16) -> Self {
        let sm_code = sm_major * 10 + sm_minor;
        let (max_smem_bytes, max_ctas_per_sm, max_warps_per_sm) = match lookup_sm_arch_spec(sm_code)
        {
            Some(spec) => (
                Some(spec.max_smem_bytes),
                Some(spec.max_ctas_per_sm),
                Some(spec.max_warps_per_sm),
            ),
            None => (None, None, None),
        };
        Self {
            matrix_support: crate::MatrixSupport::Dialect,
            sm_major,
            sm_minor,
            driver_max_ptx: (u8::MAX, u8::MAX),
            max_param_bytes: CUDA_MAX_PARAM_BYTES,
            max_smem_bytes,
            max_ctas_per_sm,
            max_warps_per_sm,
        }
    }

    /// Cap the maximum PTX ISA version accepted by the target CUDA driver.
    pub const fn with_driver_max_ptx(mut self, major: u8, minor: u8) -> Self {
        if major < self.driver_max_ptx.0
            || (major == self.driver_max_ptx.0 && minor < self.driver_max_ptx.1)
        {
            self.driver_max_ptx = (major, minor);
        }
        self
    }

    /// Set the maximum CUDA kernel `.param` space size in bytes.
    pub const fn with_max_param_bytes(mut self, max_param_bytes: usize) -> Self {
        self.max_param_bytes = max_param_bytes;
        self
    }

    /// Set the maximum dynamic shared memory per CTA in bytes.
    pub const fn with_max_smem_bytes(mut self, max_smem_bytes: u32) -> Self {
        self.max_smem_bytes = Some(max_smem_bytes);
        self
    }

    /// Set the maximum resident CTAs per SM.
    pub const fn with_max_ctas_per_sm(mut self, max_ctas_per_sm: u32) -> Self {
        self.max_ctas_per_sm = Some(max_ctas_per_sm);
        self
    }

    /// Set the maximum resident warps per SM.
    pub const fn with_max_warps_per_sm(mut self, max_warps_per_sm: u32) -> Self {
        self.max_warps_per_sm = Some(max_warps_per_sm);
        self
    }

    /// Construct from a decimal SM code (`70` -> `sm_70`, `86` -> `sm_86`, `120` -> `sm_120`, `121` -> `sm_121`).
    pub const fn from_sm_code(sm_arch: u16) -> Self {
        Self::new(sm_arch / 10, sm_arch % 10)
    }

    /// Construct a concrete [`PtxTarget`] directly from a single-owner
    /// [`DeviceSpec`], deriving `sm_arch` and the bounded driver PTX ISA
    /// ceiling from `spec.dialect_floor`.
    ///
    /// Fails closed if `spec.dialect_floor` is not [`DialectVersionFloor::CudaPtx`],
    /// if `sm_arch` is below [`PTX_MIN_SM_FLOOR`], or if `ptx_major`/`ptx_minor`
    /// cannot be represented as a valid PTX `(u8, u8)` version.
    pub fn from_device_spec(spec: &'d DeviceSpec) -> Result<Self, String> {
        let DialectVersionFloor::CudaPtx {
            sm_arch,
            ptx_major,
            ptx_minor,
        } = spec.dialect_floor()
        else {
            return Err(format!(
                "PtxTarget::from_device_spec requires DialectVersionFloor::CudaPtx, got {:?}",
                spec.dialect_floor()
            ));
        };
        let target = Self {
            matrix_support: crate::MatrixSupport::Device(spec.capabilities()),
            ..Self::from_sm_code(sm_arch)
        };
        if !target.is_supported_floor() {
            return Err(format!(
                "CUDA SM target sm_{sm_arch} is below locked PTX semantic floor sm_{PTX_MIN_SM_FLOOR}"
            ));
        }
        let (maj, min) = if ptx_major == 0 && ptx_minor == 0 {
            target.try_baseline_ptx_version().ok_or_else(|| {
                format!("unknown CUDA SM architecture sm_{sm_arch}: explicit PTX version required")
            })?
        } else {
            let maj = u8::try_from(ptx_major)
                .map_err(|_| format!("invalid PTX major version {ptx_major}"))?;
            let min = u8::try_from(ptx_minor)
                .map_err(|_| format!("invalid PTX minor version {ptx_minor}"))?;
            (maj, min)
        };
        let limits = spec.limits();
        let mut target = target
            .with_driver_max_ptx(maj, min)
            .with_max_param_bytes(limits.max_param_bytes as usize)
            .with_max_smem_bytes(limits.max_smem_bytes_per_cta);
        if let seismic_operand::ResidencyLimits::Reported(res) = limits.residency {
            target = target
                .with_max_ctas_per_sm(res.max_ctas_per_sm)
                .with_max_warps_per_sm(res.max_warps_per_sm);
        }
        Ok(target)
    }

    pub const fn sm_code(self) -> u16 {
        self.sm_major * 10 + self.sm_minor
    }

    pub const fn driver_max_ptx(self) -> (u8, u8) {
        self.driver_max_ptx
    }

    pub const fn is_supported_floor(self) -> bool {
        self.sm_code() >= PTX_MIN_SM_FLOOR
    }

    pub const fn is_blackwell_or_newer(self) -> bool {
        self.sm_major >= 10
    }

    /// Maximum CUDA kernel `.param` space size in bytes.
    pub const fn max_param_bytes(self) -> usize {
        self.max_param_bytes
    }

    /// Maximum dynamic shared memory per CTA for this target (bytes), if known.
    pub const fn try_max_smem_bytes(self) -> Option<u32> {
        self.max_smem_bytes
    }

    /// Maximum dynamic shared memory per CTA for this target (bytes).
    pub const fn max_smem_bytes(self) -> u32 {
        match self.max_smem_bytes {
            Some(v) => v,
            None => panic!("unknown SM architecture: max_smem_bytes must come from DeviceSpec or known SM table"),
        }
    }

    /// Architectural maximum resident CTAs per SM, if known.
    pub const fn try_max_ctas_per_sm(self) -> Option<u32> {
        self.max_ctas_per_sm
    }

    /// Architectural maximum resident CTAs per SM.
    pub const fn max_ctas_per_sm(self) -> u32 {
        match self.max_ctas_per_sm {
            Some(v) => v,
            None => panic!("unknown SM architecture: max_ctas_per_sm must come from DeviceSpec or known SM table"),
        }
    }

    /// Architectural maximum resident warps per SM, if known.
    pub const fn try_max_warps_per_sm(self) -> Option<u32> {
        self.max_warps_per_sm
    }

    /// Architectural maximum resident warps per SM.
    pub const fn max_warps_per_sm(self) -> u32 {
        match self.max_warps_per_sm {
            Some(v) => v,
            None => panic!("unknown SM architecture: max_warps_per_sm must come from DeviceSpec or known SM table"),
        }
    }

    /// Minimum PTX ISA version required by this SM target baseline, if known.
    pub const fn try_baseline_ptx_version(self) -> Option<(u8, u8)> {
        match lookup_sm_arch_spec(self.sm_code()) {
            Some(spec) => Some(spec.baseline_ptx),
            None => None,
        }
    }

    /// Minimum PTX ISA version required by this SM target baseline.
    pub const fn baseline_ptx_version(self) -> (u8, u8) {
        match self.try_baseline_ptx_version() {
            Some(v) => v,
            None => panic!("unknown SM architecture: baseline PTX version requires a known SM target or explicit DeviceSpec"),
        }
    }

    /// Format the `.target` directive (`sm_{major}{minor}` or `sm_{major}{minor}a`
    /// when architecture-locked instructions were emitted).
    pub fn target_str(self, requires_arch_suffix: bool) -> String {
        if requires_arch_suffix && self.sm_major >= 9 {
            format!("sm_{}{}a", self.sm_major, self.sm_minor)
        } else {
            format!("sm_{}{}", self.sm_major, self.sm_minor)
        }
    }
}

/// Legacy coarse NVIDIA SM architecture selector (convertible into [`PtxTarget`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxArch {
    /// Ampere (RTX 3090, `sm_86`, PTX ISA 8.0).
    Sm86,
    /// Blackwell (RTX 5090, `sm_120`, PTX ISA 8.7).
    Sm120,
}

impl From<PtxArch> for PtxTarget<'_> {
    fn from(arch: PtxArch) -> Self {
        match arch {
            PtxArch::Sm86 => Self::SM86,
            PtxArch::Sm120 => Self::SM120,
        }
    }
}

impl PtxArch {
    pub const fn ptx_version(self) -> &'static str {
        match self {
            Self::Sm86 => "8.0",
            Self::Sm120 => "8.7",
        }
    }

    pub const fn target_str(self) -> &'static str {
        match self {
            Self::Sm86 => "sm_86",
            Self::Sm120 => "sm_120a",
        }
    }
}
