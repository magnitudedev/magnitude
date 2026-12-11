//! Thin CUDA PTX floor emitter (`sm_86` Ampere + `sm_120` Blackwell).
//!
//! Implements [`SimtBuilder`] directly against verified floor-ISA PTX
//! instructions:
//! - `.maxntid` + `.minnctapersm` occupancy directives (never blind `.maxnreg`).
//! - Hoisted 64-bit base pointers (`%rd`) + 32-bit inner-loop byte offsets (`%r`)
//!   combined via `mad.wide.u32` (or `[%rd + imm]` for constant offsets) so inner
//!   K loops emit zero 64-bit pointer increments (`add.u64` is emitted only by
//!   `add_base_u64` for outer >4 GiB window rebasing).
//! - 128-bit streaming loads (`ld.global.v4.nc.L1::no_allocate.L2::256B.u32`),
//!   32-bit `.shared` loads/stores, `cp.async.cg.shared.global`, `ldmatrix`.
//! - `lop3.b32`, `prmt.b32`, `fma.rn.f16x2`, `fma.rn.bf16x2`, and SM120-only
//!   `cvt.rn.f16x2.e2m1x2` + `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X`
//!   (both fail-closed `Err` on `sm_86`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};

use seismic_operand::{MmaElem, MmaSpec};

use crate::verify::{EmissionVerifier, PdlPhase, RegClass, Uniformity, ValueKey, VerifyError};
use crate::{
    AtomicRmw, DirectLaunchAbi, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, MmaFragRole,
    MmaOperand, MmaScaleOperand, ScaleVecMode, SimtBuilder, SimtCmp, StorageCoherence, Window16B,
};

/// Locked CUDA SM semantic floor (`sm_70` Volta / V100: Independent Thread Scheduling).
pub const PTX_MIN_SM_FLOOR: u16 = 70;

/// Declarative PTX ISA / SM requirement attached to target instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxInstReq {
    /// Minimum SM decimal code (semantic floor `70`, then `75`, `80`, `86`, `89`, `90`, `120`, `121`).
    pub min_sm: u16,
    /// Minimum PTX ISA `(major, minor)` version.
    pub min_ptx: (u8, u8),
    /// Whether `.target sm_XXa` architecture-locked suffix is required (Hopper/Blackwell).
    pub requires_arch_suffix: bool,
}

impl PtxInstReq {
    pub const BASELINE_SM70: Self = Self {
        min_sm: 70,
        min_ptx: (6, 0),
        requires_arch_suffix: false,
    };
    pub const MMA_F16_SM70: Self = Self {
        min_sm: 70,
        min_ptx: (6, 4),
        requires_arch_suffix: false,
    };
    pub const LDMATRIX_X4: Self = Self {
        min_sm: 75,
        min_ptx: (6, 5),
        requires_arch_suffix: false,
    };
    pub const LDMATRIX_X2: Self = Self {
        min_sm: 75,
        min_ptx: (6, 5),
        requires_arch_suffix: false,
    };
    pub const MMA_SM75: Self = Self {
        min_sm: 75,
        min_ptx: (6, 5),
        requires_arch_suffix: false,
    };
    pub const MMA_SM80: Self = Self {
        min_sm: 80,
        min_ptx: (7, 0),
        requires_arch_suffix: false,
    };
    pub const CP_ASYNC: Self = Self {
        min_sm: 80,
        min_ptx: (7, 0),
        requires_arch_suffix: false,
    };
    pub const BF16: Self = Self {
        min_sm: 80,
        min_ptx: (7, 0),
        requires_arch_suffix: false,
    };
    pub const L2_CACHE_HINT: Self = Self {
        min_sm: 80,
        min_ptx: (7, 4),
        requires_arch_suffix: false,
    };
    pub const PDL_SM90: Self = Self {
        min_sm: 90,
        min_ptx: (8, 3),
        requires_arch_suffix: false,
    };
    pub const TMA_SM90: Self = Self {
        min_sm: 90,
        min_ptx: (8, 0),
        requires_arch_suffix: true,
    };
    pub const BLACKWELL_FP4: Self = Self {
        min_sm: 120,
        min_ptx: (8, 7),
        requires_arch_suffix: true,
    };
}

/// Exact CUDA SM compute-capability target + driver PTX ceiling for PTX emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxTarget {
    pub sm_major: u16,
    pub sm_minor: u16,
    /// Maximum PTX ISA `(major, minor)` supported by the active CUDA driver
    /// (`cuDriverGetVersion()`). Defaults to `(u8::MAX, u8::MAX)` when unbounded.
    pub driver_max_ptx: (u8, u8),
}

impl PtxTarget {
    pub const SM70: Self = Self::new(7, 0);
    pub const SM75: Self = Self::new(7, 5);
    pub const SM80: Self = Self::new(8, 0);
    pub const SM86: Self = Self::new(8, 6);
    pub const SM89: Self = Self::new(8, 9);
    pub const SM90: Self = Self::new(9, 0);
    pub const SM120: Self = Self::new(12, 0);
    pub const SM121: Self = Self::new(12, 1);

    pub const fn new(sm_major: u16, sm_minor: u16) -> Self {
        Self {
            sm_major,
            sm_minor,
            driver_max_ptx: (u8::MAX, u8::MAX),
        }
    }

    /// Cap the maximum PTX ISA version accepted by the target CUDA driver.
    pub const fn with_driver_max_ptx(mut self, major: u8, minor: u8) -> Self {
        self.driver_max_ptx = (major, minor);
        self
    }

    /// Construct from a decimal SM code (`70` -> `sm_70`, `86` -> `sm_86`, `120` -> `sm_120`, `121` -> `sm_121`).
    pub const fn from_sm_code(sm_arch: u16) -> Self {
        Self::new(sm_arch / 10, sm_arch % 10)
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
        self.sm_major >= 12
    }

    /// Maximum dynamic shared memory per CTA for this SM tier (bytes).
    pub const fn max_smem_bytes(self) -> u32 {
        match self.sm_code() {
            70 => 98_304,   // Volta V100: 96 KiB
            75 => 65_536,   // Turing: 64 KiB
            80 => 166_912,  // Ampere A100: 163 KiB
            90 => 232_448,  // Hopper H100: 227 KiB
            _ => 101_376,   // SM86/SM89/SM120/SM121: 99 KiB
        }
    }

    /// Minimum PTX ISA version required by this SM target baseline.
    pub const fn baseline_ptx_version(self) -> (u8, u8) {
        match (self.sm_major, self.sm_minor) {
            (12, m) if m >= 1 => (8, 8), // sm_121+ (GB10) requires PTX 8.8
            (12, 0) => (8, 7),           // sm_120 (RTX 5090)
            (9, _) => (8, 3),            // sm_90 (Hopper)
            (8, 9) => (7, 8),            // sm_89 (Ada)
            (8, 6) => (7, 1),            // sm_86 (Ampere)
            (8, _) => (7, 0),            // sm_80 (Ampere)
            (7, 5) => (6, 5),            // sm_75 (Turing)
            _ => (6, 0),                 // sm_70 (Volta semantic floor)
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

impl From<PtxArch> for PtxTarget {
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

/// Sealed PTX register handles (`.0` is private; formatted strictly via `Display`
/// so `%r` vs `%rs` register-class clobbering is a Rust compile error).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxU16(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxU32(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxS32(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxU64(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxF32(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxF16x2(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxBF16x2(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxPred(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PtxB8(u32);

impl fmt::Display for PtxU16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%rh{}", self.0)
    }
}
impl fmt::Display for PtxU32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%r{}", self.0)
    }
}
impl fmt::Display for PtxS32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%rs{}", self.0)
    }
}
impl fmt::Display for PtxU64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%rd{}", self.0)
    }
}
impl fmt::Display for PtxF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%f{}", self.0)
    }
}
impl fmt::Display for PtxF16x2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%h2_{}", self.0)
    }
}
impl fmt::Display for PtxBF16x2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%bf2_{}", self.0)
    }
}
impl fmt::Display for PtxPred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%p{}", self.0)
    }
}
impl fmt::Display for PtxB8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%rb{}", self.0)
    }
}

/// Opaque PTX warp-level MMA accumulator (`m16n8` = 4 regs/lane; `sm_70` `m8n8k4` = 8 regs/lane).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxMmaAcc {
    F32x4 { spec: MmaSpec, regs: [PtxF32; 4] },
    F32x8 { spec: MmaSpec, regs: [PtxF32; 8] },
    S32x4 { spec: MmaSpec, regs: [PtxS32; 4] },
}

/// Opaque role-typed PTX warp register fragment (`A` = 4 words, `B` = 2 words).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxMmaFrag {
    role: MmaFragRole,
    elem_dtype: MmaElem,
    words: [PtxU32; 4],
    word_count: u8,
}

/// One typed kernel parameter in the exact order declared in `.visible .entry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxParam {
    /// Device base pointer parameter `buf_<ordinal>`.
    Buf(usize),
    /// By-value 128-byte, 64-byte-aligned TMA descriptor `tma_desc_<ordinal>[128]`.
    TensorMap(usize),
    /// By-value 8-byte-aligned scalar word array `seismic_words[<bytes>]`.
    RuntimeWords { bytes: usize },
    /// Device pointer to scalar result buffer `seismic_scalar_results`.
    RuntimeScalarResults,
}

/// Maximum CUDA kernel `.param` space size in bytes (4 KiB on SM80–SM120).
pub const CUDA_MAX_PARAM_BYTES: usize = 4096;

impl PtxParam {
    /// `(size_bytes, align_bytes)` of this parameter in CUDA `.param` space.
    pub const fn param_layout(self) -> (usize, usize) {
        match self {
            Self::Buf(_) | Self::RuntimeScalarResults => (8, 8),
            Self::TensorMap(_) => (128, 64),
            Self::RuntimeWords { bytes } => (bytes, 8),
        }
    }
}

/// Exact entry point name, ordered parameter ABI, and dynamic shared memory
/// requirement emitted directly by [`PtxEmitter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxSignature {
    pub entry_name: String,
    pub params: Vec<PtxParam>,
    /// Dynamic shared memory bytes required by `.extern .shared` arena (0 if static).
    pub dynamic_smem_bytes: u32,
}

impl PtxSignature {
    /// Total aligned byte size of all `.param` entries in CUDA parameter space.
    pub fn total_param_bytes(&self) -> usize {
        let mut offset = 0usize;
        for &param in &self.params {
            let (size, align) = param.param_layout();
            offset = (offset + align - 1) & !(align - 1);
            offset = offset.saturating_add(size);
        }
        offset
    }
}

/// Emitted PTX module text paired with its exact emitter-owned [`PtxSignature`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxModule {
    pub ptx: String,
    pub signature: PtxSignature,
}

struct PtxState {
    target: PtxTarget,
    requires_arch_suffix: bool,
    min_ptx_version: (u8, u8),
    abi: DirectLaunchAbi,
    kernel_name: String,
    meta: Option<KernelMeta>,
    buf_coherence: HashMap<usize, StorageCoherence>,
    u64_buf_ordinal: HashMap<u32, usize>,
    scalar_coherence: HashMap<u32, StorageCoherence>,
    tma_ordinals: Vec<usize>,
    shared_decls: Vec<(String, u32, u32, u32)>,
    uses_setmaxnreg: bool,
    u16_cnt: u32,
    u32_cnt: u32,
    s32_cnt: u32,
    u64_cnt: u32,
    f32_cnt: u32,
    f16x2_cnt: u32,
    bf16x2_cnt: u32,
    pred_cnt: u32,
    b8_cnt: u32,
    label_cnt: u32,
    const_u32s: HashMap<u32, u32>,
    const_u32_tables: std::collections::BTreeMap<String, Vec<u32>>,
    evict_first_policy: Option<PtxU64>,
    evict_last_policy: Option<PtxU64>,
    exact_math: bool,
    prolog: String,
    body: String,
    indent: usize,
    verifier: EmissionVerifier,
    pdl_phase: PdlPhase,
    pdl_independent_bufs: HashSet<usize>,
    explicit_pdl_wait_emitted: bool,
    explicit_pdl_launch_emitted: bool,
}

impl PtxState {
    fn new(target: PtxTarget, kernel_name: String, abi: DirectLaunchAbi) -> Self {
        let mut verifier = EmissionVerifier::new_strict();
        if !target.is_supported_floor() {
            verifier.record_error(VerifyError::UnsupportedIsa {
                target: target.target_str(false),
                required: format!("sm_{PTX_MIN_SM_FLOOR} (Volta semantic floor)"),
                op: "PtxEmitter::new",
            });
        }
        let baseline = target.baseline_ptx_version();
        let min_ptx_version = if target.driver_max_ptx < baseline {
            PtxInstReq::BASELINE_SM70.min_ptx
        } else {
            baseline
        };
        Self {
            target,
            requires_arch_suffix: false,
            min_ptx_version,
            abi,
            kernel_name,
            meta: None,
            buf_coherence: HashMap::new(),
            u64_buf_ordinal: HashMap::new(),
            scalar_coherence: HashMap::new(),
            tma_ordinals: Vec::new(),
            shared_decls: Vec::new(),
            uses_setmaxnreg: false,
            u16_cnt: 0,
            u32_cnt: 0,
            s32_cnt: 0,
            u64_cnt: 0,
            f32_cnt: 0,
            f16x2_cnt: 0,
            bf16x2_cnt: 0,
            pred_cnt: 0,
            b8_cnt: 0,
            label_cnt: 0,
            const_u32s: HashMap::new(),
            const_u32_tables: std::collections::BTreeMap::new(),
            evict_first_policy: None,
            evict_last_policy: None,
            exact_math: false,
            prolog: String::with_capacity(512),
            body: String::with_capacity(4096),
            indent: 1,
            verifier,
            pdl_phase: PdlPhase::Disabled,
            pdl_independent_bufs: HashSet::new(),
            explicit_pdl_wait_emitted: false,
            explicit_pdl_launch_emitted: false,
        }
    }

    fn base_coherence(&self, base: PtxU64) -> StorageCoherence {
        let mut coh = self
            .scalar_coherence
            .get(&base.0)
            .copied()
            .unwrap_or(StorageCoherence::DeviceLocal);
        if let Some(&ord) = self.u64_buf_ordinal.get(&base.0) {
            if let Some(&bc) = self.buf_coherence.get(&ord) {
                coh = coh.merge(bc);
            }
        }
        coh
    }

    fn is_system_coherent_base(&self, base: PtxU64) -> bool {
        self.base_coherence(base).is_system_coherent()
    }

    fn propagate_u64_coherence(&mut self, dst: u32, src: PtxU64) {
        let src_coh = self.base_coherence(src);
        if src_coh != StorageCoherence::DeviceLocal {
            self.scalar_coherence
                .entry(dst)
                .and_modify(|c| *c = c.merge(src_coh))
                .or_insert(src_coh);
        }
        if let Some(&src_ord) = self.u64_buf_ordinal.get(&src.0) {
            match self.u64_buf_ordinal.get(&dst).copied() {
                None => {
                    self.u64_buf_ordinal.insert(dst, src_ord);
                }
                Some(dst_ord) if dst_ord == src_ord => {}
                Some(dst_ord) => {
                    if let Some(&dst_coh) = self.buf_coherence.get(&dst_ord) {
                        if dst_coh != StorageCoherence::DeviceLocal {
                            self.scalar_coherence
                                .entry(dst)
                                .and_modify(|c| *c = c.merge(dst_coh))
                                .or_insert(dst_coh);
                        }
                    }
                    self.u64_buf_ordinal.remove(&dst);
                }
            }
        }
    }

    fn effective_access_mode(
        &self,
        base: PtxU64,
        mode: seismic_schedule::AccessMode,
    ) -> seismic_schedule::AccessMode {
        if self.is_system_coherent_base(base) {
            seismic_schedule::AccessMode::Default
        } else {
            mode
        }
    }

    fn emit_prolog(&mut self, line: &str) {
        self.prolog.push_str("    ");
        self.prolog.push_str(line);
        self.prolog.push('\n');
    }

    /// Central declarative ISA gate validating BOTH device SM and `driver_max_ptx`,
    /// and monotonically raising `min_ptx_version` and `requires_arch_suffix`.
    fn check_isa_req(&mut self, req: PtxInstReq, op: &'static str) -> Result<(), String> {
        if self.target.sm_code() < PTX_MIN_SM_FLOOR
            || self.target.sm_code() < req.min_sm
            || self.target.driver_max_ptx < req.min_ptx
        {
            return Err(format!(
                "PTX op `{op}` requires sm_{} / ptx {}.{}, unsupported on {} (driver_max_ptx={}.{})",
                req.min_sm,
                req.min_ptx.0,
                req.min_ptx.1,
                self.target.target_str(false),
                self.target.driver_max_ptx.0,
                self.target.driver_max_ptx.1,
            ));
        }
        if req.min_ptx > self.min_ptx_version {
            self.min_ptx_version = req.min_ptx;
        }
        if req.requires_arch_suffix {
            self.requires_arch_suffix = true;
        }
        Ok(())
    }

    /// Non-Result ISA gate for infallible `SimtBuilder` ops: records a verification
    /// error so `try_finish_module()` fails closed.
    fn require_isa_or_record(&mut self, req: PtxInstReq, op: &'static str) {
        if self.check_isa_req(req, op).is_err() {
            self.verifier.record_error(VerifyError::UnsupportedIsa {
                target: format!(
                    "{} (driver_max_ptx={}.{})",
                    self.target.target_str(false),
                    self.target.driver_max_ptx.0,
                    self.target.driver_max_ptx.1,
                ),
                required: format!("sm_{} / ptx {}.{}", req.min_sm, req.min_ptx.0, req.min_ptx.1),
                op,
            });
        }
    }

    fn check_pdl_global_load(&mut self, base: PtxU64, op: &'static str) {
        if self.pdl_phase == PdlPhase::PreWait {
            let is_independent = self
                .u64_buf_ordinal
                .get(&base.0)
                .is_some_and(|ord| self.pdl_independent_bufs.contains(ord));
            if !is_independent {
                self.verifier
                    .record_error(VerifyError::PdlDependentLoadBeforeWait { op });
            }
        }
    }

    fn check_pdl_global_store(&mut self, op: &'static str) {
        match self.pdl_phase {
            PdlPhase::PreWait => self
                .verifier
                .record_error(VerifyError::PdlStoreBeforeWait { op }),
            PdlPhase::PostLaunchDependents => self
                .verifier
                .record_error(VerifyError::PdlStoreAfterLaunchDependents { op }),
            PdlPhase::Disabled | PdlPhase::PostWait => {}
        }
    }

    fn supports_l2_cache_hint(&self) -> bool {
        self.target.sm_code() >= PtxInstReq::L2_CACHE_HINT.min_sm
            && self.target.driver_max_ptx >= PtxInstReq::L2_CACHE_HINT.min_ptx
    }

    /// Lazily allocate a hoisted 64-bit L2 `evict_first` cache policy register
    /// initialized once in the kernel prologue via `createpolicy.fractional.L2::evict_first.b64`.
    fn ensure_evict_first_policy(&mut self) -> PtxU64 {
        if let Some(p) = self.evict_first_policy {
            return p;
        }
        let p = self.fresh_u64();
        self.evict_first_policy = Some(p);
        p
    }

    /// Lazily allocate a hoisted 64-bit L2 `evict_last` cache policy register
    /// initialized once in the kernel prologue via `createpolicy.fractional.L2::evict_last.b64`.
    fn ensure_evict_last_policy(&mut self) -> PtxU64 {
        if let Some(p) = self.evict_last_policy {
            return p;
        }
        let p = self.fresh_u64();
        self.evict_last_policy = Some(p);
        p
    }

    fn record_tma_desc(&mut self, ordinal: usize) {
        if !self.tma_ordinals.contains(&ordinal) {
            self.tma_ordinals.push(ordinal);
        }
    }

    fn dynamic_smem_layout(&self) -> (Vec<u32>, u32, u32) {
        let mut dyn_offsets: Vec<u32> = Vec::with_capacity(self.shared_decls.len());
        let mut total_smem: u32 = 0;
        let mut max_align: u32 = 16;
        for &(_, align, bytes, _) in &self.shared_decls {
            let a = align.max(16);
            max_align = max_align.max(a);
            total_smem = (total_smem + a - 1) & !(a - 1);
            dyn_offsets.push(total_smem);
            total_smem += bytes;
        }
        (dyn_offsets, total_smem, max_align)
    }

    fn build_signature(&self, dynamic_smem_bytes: u32) -> PtxSignature {
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = self.abi;
        let word_bytes = word_count.max(1) * 8;
        let mut params = Vec::with_capacity(buffer_count + 2 + self.tma_ordinals.len());
        for ord in 0..buffer_count {
            params.push(PtxParam::Buf(ord));
        }
        params.push(PtxParam::RuntimeWords { bytes: word_bytes });
        params.push(PtxParam::RuntimeScalarResults);
        for &ord in &self.tma_ordinals {
            params.push(PtxParam::TensorMap(ord));
        }
        PtxSignature {
            entry_name: self.kernel_name.clone(),
            params,
            dynamic_smem_bytes,
        }
    }

    fn runtime_word_operand(word_idx: usize, word_count: usize, fn_name: &str) -> String {
        assert!(
            word_idx < word_count,
            "{fn_name}({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        if word_idx == 0 {
            "[seismic_words]".to_string()
        } else {
            format!("[seismic_words+{}]", word_idx * 8)
        }
    }

    fn fresh_u16(&mut self) -> PtxU16 {
        let id = self.u16_cnt;
        self.u16_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U16, id), Uniformity::Workgroup);
        PtxU16(id)
    }
    fn fresh_u32(&mut self) -> PtxU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U32, id), Uniformity::Workgroup);
        PtxU32(id)
    }
    fn fresh_s32(&mut self) -> PtxS32 {
        let id = self.s32_cnt;
        self.s32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::S32, id), Uniformity::Workgroup);
        PtxS32(id)
    }
    fn fresh_u64(&mut self) -> PtxU64 {
        let id = self.u64_cnt;
        self.u64_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U64, id), Uniformity::Workgroup);
        PtxU64(id)
    }
    fn fresh_f32(&mut self) -> PtxF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::F32, id), Uniformity::Workgroup);
        PtxF32(id)
    }
    fn fresh_f16x2(&mut self) -> PtxF16x2 {
        let id = self.f16x2_cnt;
        self.f16x2_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::F16x2, id), Uniformity::Workgroup);
        PtxF16x2(id)
    }
    fn fresh_bf16x2(&mut self) -> PtxBF16x2 {
        let id = self.bf16x2_cnt;
        self.bf16x2_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::BF16x2, id), Uniformity::Workgroup);
        PtxBF16x2(id)
    }
    fn fresh_pred(&mut self) -> PtxPred {
        let id = self.pred_cnt;
        self.pred_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::Pred, id), Uniformity::Workgroup);
        PtxPred(id)
    }
    fn fresh_b8(&mut self) -> PtxB8 {
        let id = self.b8_cnt;
        self.b8_cnt += 1;
        PtxB8(id)
    }
    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.label_cnt;
        self.label_cnt += 1;
        format!("L_{prefix}_{id}")
    }

    fn emit(&mut self, line: &str) {
        for _ in 0..self.indent {
            self.body.push_str("    ");
        }
        self.body.push_str(line);
        self.body.push('\n');
    }

    /// Resolve `(base: %rd, offset: %r)` into a PTX memory operand string
    /// without ever incrementing `base` via `add.u64`.
    /// - Constant offset `0` -> `[%rd{base}]`
    /// - Constant offset `c` -> `[%rd{base}+{c}]`
    /// - Dynamic offset `%r{off}` -> `mad.wide.u32 %rd_eff, %r{off}, 1, %rd{base};` -> `[%rd_eff]`
    fn resolve_global_addr(&mut self, base: PtxU64, byte_offset: PtxU32) -> String {
        if let Some(&c) = self.const_u32s.get(&byte_offset.0) {
            if c == 0 {
                return format!("[%rd{}]", base.0);
            }
            return format!("[%rd{}+{c}]", base.0);
        }
        let eff = self.fresh_u64();
        self.emit(&format!(
            "mad.wide.u32 %rd{}, %r{}, 1, %rd{};",
            eff.0, byte_offset.0, base.0
        ));
        format!("[%rd{}]", eff.0)
    }

    /// Resolve `(base: %rd, offset: %r)` into a `%rd` register (required by
    /// `cp.async.cg.shared.global` which takes `[%rd]` without `+imm`).
    fn resolve_global_reg(&mut self, base: PtxU64, byte_offset: PtxU32) -> PtxU64 {
        if let Some(&0) = self.const_u32s.get(&byte_offset.0) {
            return base;
        }
        let eff = self.fresh_u64();
        self.emit(&format!(
            "mad.wide.u32 %rd{}, %r{}, 1, %rd{};",
            eff.0, byte_offset.0, base.0
        ));
        eff
    }
}

/// Thin CUDA PTX emitter implementing [`SimtBuilder`].
pub struct PtxEmitter {
    state: RefCell<PtxState>,
}

impl PtxEmitter {
    pub fn new(
        target: impl Into<PtxTarget>,
        kernel_name: impl Into<String>,
        abi: DirectLaunchAbi,
    ) -> Self {
        Self {
            state: RefCell::new(PtxState::new(target.into(), kernel_name.into(), abi)),
        }
    }

    pub fn target(&self) -> PtxTarget {
        self.state.borrow().target
    }

    pub fn arch(&self) -> PtxArch {
        if self.state.borrow().target.is_blackwell_or_newer() {
            PtxArch::Sm120
        } else {
            PtxArch::Sm86
        }
    }

    pub fn abi(&self) -> DirectLaunchAbi {
        self.state.borrow().abi
    }

    /// Current Programmatic Dependent Launch phase ([`PdlPhase`]).
    pub fn pdl_phase(&self) -> PdlPhase {
        self.state.borrow().pdl_phase
    }

    /// Enter `PdlPhase::PreWait` for phase-typed PDL prologue overlap (`sm_90+`, PTX 8.3+).
    ///
    /// Until [`Self::pdl_wait`] is called, only pure arithmetic, entry-hoisted param/base
    /// loads, `shared_alloc`, and loads from buffers explicitly marked via
    /// [`Self::mark_buf_pdl_independent`] are permitted; dependent global loads and
    /// all global stores fail closed.
    pub fn begin_pdl_prologue(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::PDL_SM90, "begin_pdl_prologue")?;
        s.pdl_phase = PdlPhase::PreWait;
        Ok(())
    }

    /// Mark buffer `ordinal` as PDL-independent (e.g., read-only model weights) so
    /// loads from it are legal during [`PdlPhase::PreWait`].
    pub fn mark_buf_pdl_independent(&self, ordinal: usize) {
        self.state.borrow_mut().pdl_independent_bufs.insert(ordinal);
    }

    /// Emit `griddepcontrol.wait;` inline and transition `PdlPhase::PreWait -> PostWait`.
    pub fn pdl_wait(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::PDL_SM90, "griddepcontrol.wait")?;
        s.emit("griddepcontrol.wait;");
        s.pdl_phase = PdlPhase::PostWait;
        s.explicit_pdl_wait_emitted = true;
        Ok(())
    }

    /// Emit `griddepcontrol.launch_dependents;` inline and transition to
    /// `PdlPhase::PostLaunchDependents` (forbidding any subsequent global stores).
    pub fn pdl_launch_dependents(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::PDL_SM90, "griddepcontrol.launch_dependents")?;
        s.emit("griddepcontrol.launch_dependents;");
        s.pdl_phase = PdlPhase::PostLaunchDependents;
        s.explicit_pdl_launch_emitted = true;
        Ok(())
    }

    /// Return the exact typed [`PtxSignature`] for the kernel currently built in
    /// this emitter without text formatting or parsing.
    pub fn signature(&self) -> PtxSignature {
        let s = self.state.borrow();
        let (_, total_smem, _) = s.dynamic_smem_layout();
        let dynamic_smem_bytes = if total_smem > 49_152 { total_smem } else { 0 };
        s.build_signature(dynamic_smem_bytes)
    }

    /// Assemble the complete PTX module text paired with its exact typed
    /// [`PtxSignature`] derived directly from emitter-side state (zero post-hoc
    /// string patching or text parsing).
    ///
    /// Fails closed if the kernel's aligned `.param` space exceeds CUDA's
    /// 4 KiB (`CUDA_MAX_PARAM_BYTES`) architectural limit.
    pub fn try_finish_module(&self) -> Result<PtxModule, String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        let (dyn_offsets, total_smem, max_align) = s.dynamic_smem_layout();
        let max_smem = s.target.max_smem_bytes();
        if total_smem > max_smem {
            return Err(format!(
                "CUDA kernel `{}` shared memory ({total_smem} bytes) exceeds {} limit ({max_smem} bytes)",
                s.kernel_name,
                s.target.target_str(false),
            ));
        }
        if s.min_ptx_version > s.target.driver_max_ptx {
            return Err(format!(
                "CUDA kernel `{}` requires PTX {}.{}, exceeding driver_max_ptx {}.{}",
                s.kernel_name,
                s.min_ptx_version.0,
                s.min_ptx_version.1,
                s.target.driver_max_ptx.0,
                s.target.driver_max_ptx.1,
            ));
        }
        let use_dynamic_smem = total_smem > 49_152;
        let dynamic_smem_bytes = if use_dynamic_smem { total_smem } else { 0 };

        let signature = s.build_signature(dynamic_smem_bytes);
        let total_param_bytes = signature.total_param_bytes();
        if total_param_bytes > CUDA_MAX_PARAM_BYTES {
            return Err(format!(
                "CUDA kernel `{}` parameter space size ({total_param_bytes} bytes across {} params) exceeds {CUDA_MAX_PARAM_BYTES}-byte limit",
                signature.entry_name,
                signature.params.len(),
            ));
        }

        let mut out = String::with_capacity(s.prolog.len() + s.body.len() + 1024);
        let (ver_maj, ver_min) = s.min_ptx_version;
        let _ = writeln!(out, ".version {ver_maj}.{ver_min}");
        let _ = writeln!(
            out,
            ".target {}",
            s.target.target_str(s.requires_arch_suffix)
        );
        let _ = writeln!(out, ".address_size 64\n");

        let emit_pdl = (s.target.sm_code() >= 90
            && s.meta.is_some_and(|m| m.pdl_policy.should_emit()))
            || s.pdl_phase != PdlPhase::Disabled;

        // CUDA caps static `.shared` allocations at 48 KiB (49,152 B). When total
        // shared allocations exceed 48 KiB, promote all allocations into a single
        // `.extern .shared` dynamic SMEM arena so SM120's 99 KiB SMEM is usable
        // via `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
        if use_dynamic_smem {
            let _ = writeln!(
                out,
                ".extern .shared .align {max_align} .b8 __seismic_dyn_smem[];\n"
            );
        }

        // Export module-level PDL opt-in symbol once per PTX module so
        // `DirectModule::load` enables `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`.
        if emit_pdl {
            let _ = writeln!(
                out,
                ".visible .global .align 4 .u32 seismic_programmatic_dependency = 1;\n"
            );
        }

        for (name, values) in &s.const_u32_tables {
            let _ = write!(out, ".const .align 4 .b32 {name}[{}] = {{", values.len());
            for (i, &v) in values.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "0x{v:08x}");
            }
            let _ = writeln!(out, "}};\n");
        }

        let _ = writeln!(out, ".visible .entry {}(", signature.entry_name);
        for (idx, param) in signature.params.iter().enumerate() {
            let comma = if idx + 1 < signature.params.len() { "," } else { "" };
            match *param {
                PtxParam::Buf(ord) => {
                    let _ = writeln!(out, "    .param .u64 buf_{ord}{comma}");
                }
                PtxParam::TensorMap(ord) => {
                    let _ = writeln!(
                        out,
                        "    .param .align 64 .b8 tma_desc_{ord}[128]{comma}"
                    );
                }
                PtxParam::RuntimeWords { bytes } => {
                    let _ = writeln!(
                        out,
                        "    .param .align 8 .b8 seismic_words[{bytes}]{comma}"
                    );
                }
                PtxParam::RuntimeScalarResults => {
                    let _ = writeln!(out, "    .param .u64 seismic_scalar_results{comma}");
                }
            }
        }
        let _ = writeln!(out, ")");

        if let Some(meta) = s.meta {
            if meta.block_threads > 0 {
                if s.uses_setmaxnreg {
                    let _ = writeln!(out, ".reqntid {}, 1, 1", meta.block_threads);
                } else {
                    let _ = writeln!(out, ".maxntid {}, 1, 1", meta.block_threads);
                }
            }
            if meta.min_ctas_per_sm > 0 {
                let effective_min_ctas = cap_min_ctas_per_sm_for_regs(
                    &s.body,
                    meta.block_threads,
                    meta.min_ctas_per_sm,
                    meta.required_min_ctas_per_sm,
                );
                let _ = writeln!(out, ".minnctapersm {effective_min_ctas}");
            }
        }
        let _ = writeln!(out, "{{");

        if s.u16_cnt > 0 {
            let _ = writeln!(out, "    .reg .b16 %rh<{}>;", s.u16_cnt);
        }
        if s.u32_cnt > 0 {
            let _ = writeln!(out, "    .reg .b32 %r<{}>;", s.u32_cnt);
        }
        if s.s32_cnt > 0 {
            let _ = writeln!(out, "    .reg .s32 %rs<{}>;", s.s32_cnt);
        }
        if s.u64_cnt > 0 {
            let _ = writeln!(out, "    .reg .u64 %rd<{}>;", s.u64_cnt);
        }
        if s.f32_cnt > 0 {
            let _ = writeln!(out, "    .reg .f32 %f<{}>;", s.f32_cnt);
        }
        if s.f16x2_cnt > 0 {
            let _ = writeln!(out, "    .reg .b32 %h2_<{}>;", s.f16x2_cnt);
        }
        if s.bf16x2_cnt > 0 {
            let _ = writeln!(out, "    .reg .b32 %bf2_<{}>;", s.bf16x2_cnt);
        }
        if s.pred_cnt > 0 {
            let _ = writeln!(out, "    .reg .pred %p<{}>;", s.pred_cnt);
        }
        if s.b8_cnt > 0 {
            let _ = writeln!(out, "    .reg .b8 %rb<{}>;", s.b8_cnt);
        }
        if !use_dynamic_smem {
            for (name, align, bytes, _) in &s.shared_decls {
                let _ = writeln!(out, "    .shared .align {align} .b8 {name}[{bytes}];");
            }
        }
        out.push('\n');
        if emit_pdl && !s.explicit_pdl_wait_emitted {
            let _ = writeln!(out, "    griddepcontrol.wait;");
        }
        if let Some(policy) = s.evict_first_policy {
            let _ = writeln!(
                out,
                "    createpolicy.fractional.L2::evict_first.b64 {policy}, 1.0;"
            );
        }
        if let Some(policy) = s.evict_last_policy {
            let _ = writeln!(
                out,
                "    createpolicy.fractional.L2::evict_last.b64 {policy}, 1.0;"
            );
        }
        if use_dynamic_smem {
            let mut prolog = s.prolog.clone();
            for ((name, _, _, dst_reg), &off) in s.shared_decls.iter().zip(dyn_offsets.iter()) {
                let needle = format!("mov.u32 %r{dst_reg}, {name};");
                let replacement = if off == 0 {
                    format!("mov.u32 %r{dst_reg}, __seismic_dyn_smem;")
                } else {
                    format!(
                        "mov.u32 %r{dst_reg}, __seismic_dyn_smem;\n    add.u32 %r{dst_reg}, %r{dst_reg}, {off};"
                    )
                };
                prolog = prolog.replacen(&needle, &replacement, 1);
            }
            out.push_str(&prolog);
        } else {
            out.push_str(&s.prolog);
        }
        out.push_str(&s.body);
        if emit_pdl && !s.explicit_pdl_launch_emitted {
            let _ = writeln!(out, "    griddepcontrol.launch_dependents;");
        }
        let _ = writeln!(out, "    ret;");
        let _ = writeln!(out, "}}");
        Ok(PtxModule {
            ptx: out,
            signature,
        })
    }

    /// Assemble the complete PTX module text, returning `Err` if architectural
    /// limits (such as the 4 KiB `.param` space cap) are exceeded.
    pub fn try_finish(&self) -> Result<String, String> {
        self.try_finish_module().map(|m| m.ptx)
    }

    /// Assemble the complete PTX module text paired with its exact typed
    /// [`PtxSignature`]. Panics on architectural invariant violations; use
    /// [`Self::try_finish_module`] to handle them as `Err`.
    pub fn finish_module(&self) -> PtxModule {
        self.try_finish_module()
            .unwrap_or_else(|e| panic!("PtxEmitter::finish_module invariant violation: {e}"))
    }

    /// Assemble the complete PTX module text with exact `.version` and `.target`
    /// derived directly from emitter-side ISA tracking (zero post-hoc string patching).
    pub fn finish(&self) -> String {
        self.finish_module().ptx
    }
}

fn cmp_str(op: SimtCmp) -> &'static str {
    match op {
        SimtCmp::Eq => "eq",
        SimtCmp::Ne => "ne",
        SimtCmp::Lt => "lt",
        SimtCmp::Le => "le",
        SimtCmp::Gt => "gt",
        SimtCmp::Ge => "ge",
    }
}

fn scope_str(scope: MemScope) -> &'static str {
    match scope {
        MemScope::Subgroup | MemScope::Workgroup => "cta",
        MemScope::Device => "gpu",
        MemScope::System => "sys",
    }
}

fn mma_spec_isa_req(spec: MmaSpec) -> Option<PtxInstReq> {
    match (spec.m, spec.n, spec.k, spec.a, spec.b, spec.acc, spec.block_scaled) {
        (8, 8, 4, MmaElem::F16, MmaElem::F16, MmaElem::F32, false) => Some(PtxInstReq::MMA_F16_SM70),
        (16, 8, 8, MmaElem::F16, MmaElem::F16, MmaElem::F32, false) => Some(PtxInstReq::MMA_SM75),
        (16, 8, 16, MmaElem::F16, MmaElem::F16, MmaElem::F32, false)
        | (16, 8, 32, MmaElem::S8, MmaElem::S8, MmaElem::S32, false) => Some(PtxInstReq::MMA_SM80),
        (16, 8, 16, MmaElem::BF16, MmaElem::BF16, MmaElem::F32, false) => Some(PtxInstReq::BF16),
        (16, 8, 64, MmaElem::NvFp4, MmaElem::NvFp4, MmaElem::F32, true) => {
            Some(PtxInstReq::BLACKWELL_FP4)
        }
        _ => None,
    }
}

fn validate_mma_spec(target: PtxTarget, spec: MmaSpec) -> Result<PtxInstReq, String> {
    let Some(req) = mma_spec_isa_req(spec) else {
        return Err(format!(
            "unsupported PTX MmaSpec {:?} on {}",
            spec,
            target.target_str(false)
        ));
    };
    if target.sm_code() < PTX_MIN_SM_FLOOR
        || target.sm_code() < req.min_sm
        || target.driver_max_ptx < req.min_ptx
    {
        return Err(format!(
            "PTX MmaSpec {:?} requires sm_{} / ptx {}.{}, unsupported on {} (driver_max_ptx={}.{})",
            spec,
            req.min_sm,
            req.min_ptx.0,
            req.min_ptx.1,
            target.target_str(false),
            target.driver_max_ptx.0,
            target.driver_max_ptx.1,
        ));
    }
    Ok(req)
}

/// Fast two-part Cody-Waite `2*pi` range reduction in FP32 before
/// `sin.approx.f32` / `cos.approx.f32` so RoPE phases stay accurate at 128K+
/// context lengths (where raw `sin.approx.f32`/`cos.approx.f32` degrade linearly
/// for `|x| > 2*pi`).
fn emit_cody_waite_reduce_two_pi(s: &mut PtxState, a: PtxF32) -> PtxF32 {
    const INV_TWO_PI: f32 = (1.0_f64 / std::f64::consts::TAU) as f32;
    const TWO_PI_HI: f32 = std::f64::consts::TAU as f32;
    const TWO_PI_LO: f32 = (std::f64::consts::TAU - (TWO_PI_HI as f64)) as f32;

    let inv_c = s.fresh_f32();
    let scaled = s.fresh_f32();
    let k = s.fresh_f32();
    let neg_hi = s.fresh_f32();
    let neg_lo = s.fresh_f32();
    let r1 = s.fresh_f32();
    let r = s.fresh_f32();

    s.emit(&format!("mov.f32 %f{}, 0f{:08X};", inv_c.0, INV_TWO_PI.to_bits()));
    s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", scaled.0, a.0, inv_c.0));
    s.emit(&format!("cvt.rni.f32.f32 %f{}, %f{};", k.0, scaled.0));
    s.emit(&format!("mov.f32 %f{}, 0f{:08X};", neg_hi.0, (-TWO_PI_HI).to_bits()));
    s.emit(&format!("mov.f32 %f{}, 0f{:08X};", neg_lo.0, (-TWO_PI_LO).to_bits()));
    s.emit(&format!("fma.rn.f32 %f{}, %f{}, %f{}, %f{};", r1.0, k.0, neg_hi.0, a.0));
    s.emit(&format!("fma.rn.f32 %f{}, %f{}, %f{}, %f{};", r.0, k.0, neg_lo.0, r1.0));
    r
}

impl SimtBuilder for PtxEmitter {
    type U16 = PtxU16;
    type U32 = PtxU32;
    type S32 = PtxS32;
    type U64 = PtxU64;
    type F32 = PtxF32;
    type F16x2 = PtxF16x2;
    type BF16x2 = PtxBF16x2;
    type Pred = PtxPred;
    type MmaAcc = PtxMmaAcc;
    type MmaFrag = PtxMmaFrag;

    // ---- Kernel Metadata & ABI ----

    fn set_kernel_meta(&self, meta: KernelMeta) {
        self.state.borrow_mut().meta = Some(meta);
    }

    fn set_exact_math(&self, exact: bool) {
        self.state.borrow_mut().exact_math = exact;
    }

    fn set_buffer_coherence(&self, buf_ordinal: usize, coherence: StorageCoherence) {
        let mut s = self.state.borrow_mut();
        let entry = s
            .buf_coherence
            .entry(buf_ordinal)
            .or_insert(StorageCoherence::DeviceLocal);
        *entry = entry.merge(coherence);
    }

    fn mark_ptr_system_coherent(&self, ptr: Self::U64) {
        let mut s = self.state.borrow_mut();
        if let Some(&ord) = s.u64_buf_ordinal.get(&ptr.0) {
            let entry = s
                .buf_coherence
                .entry(ord)
                .or_insert(StorageCoherence::DeviceLocal);
            *entry = entry.merge(StorageCoherence::Awaited);
        } else {
            let entry = s
                .scalar_coherence
                .entry(ptr.0)
                .or_insert(StorageCoherence::DeviceLocal);
            *entry = entry.merge(StorageCoherence::Awaited);
        }
    }

    fn is_base_system_coherent(&self, ptr: Self::U64) -> bool {
        self.state.borrow().is_system_coherent_base(ptr)
    }

    fn block_threads(&self) -> Option<u32> {
        self.state.borrow().meta.map(|m| m.block_threads)
    }

    fn load_buf_base(&self, ordinal: usize) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let buffer_count = s.abi.buffer_count;
        assert!(
            ordinal < buffer_count,
            "load_buf_base({ordinal}) out of bounds for DirectLaunchAbi buffer_count={buffer_count}"
        );
        let dst = s.fresh_u64();
        s.u64_buf_ordinal.insert(dst.0, ordinal);
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst.0), Uniformity::Workgroup);
        s.emit_prolog(&format!("ld.param.u64 {dst}, [buf_{ordinal}];"));
        dst
    }

    fn load_param_u32(&self, word_idx: usize) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let operand = PtxState::runtime_word_operand(word_idx, s.abi.word_count, "load_param_u32");
        let dst = s.fresh_u32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
        s.emit_prolog(&format!("ld.param.u32 {dst}, {operand};"));
        dst
    }

    fn load_param_u64(&self, word_idx: usize) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let operand = PtxState::runtime_word_operand(word_idx, s.abi.word_count, "load_param_u64");
        let dst = s.fresh_u64();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst.0), Uniformity::Workgroup);
        s.emit_prolog(&format!("ld.param.u64 {dst}, {operand};"));
        dst
    }

    fn load_param_f32(&self, word_idx: usize) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let operand = PtxState::runtime_word_operand(word_idx, s.abi.word_count, "load_param_f32");
        let dst = s.fresh_f32();
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::F32, dst.0), Uniformity::Workgroup);
        s.emit_prolog(&format!("ld.param.f32 {dst}, {operand};"));
        dst
    }

    fn const_u32(&self, v: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.const_u32s.insert(dst.0, v);
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u32 {dst}, 0x{v:08X};"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit(&format!("mov.u32 {dst}, 0x{v:08X};"));
        }
        dst
    }

    fn const_s32(&self, v: i32) -> Self::S32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_s32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::S32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.s32 {dst}, {v};"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::S32, dst.0), Uniformity::Workgroup);
            s.emit(&format!("mov.s32 {dst}, {v};"));
        }
        dst
    }

    fn const_u64(&self, v: u64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U64, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u64 {dst}, 0x{v:016X};"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U64, dst.0), Uniformity::Workgroup);
            s.emit(&format!("mov.u64 {dst}, 0x{v:016X};"));
        }
        dst
    }

    fn const_f32(&self, v: f32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::F32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.f32 {dst}, 0f{:08X};", v.to_bits()));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::F32, dst.0), Uniformity::Workgroup);
            s.emit(&format!("mov.f32 {dst}, 0f{:08X};", v.to_bits()));
        }
        dst
    }

    fn const_pred(&self, v: bool) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_pred();
        let imm = u8::from(v);
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::Pred, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("setp.ne.u32 {dst}, {imm}, 0;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::Pred, dst.0), Uniformity::Workgroup);
            s.emit(&format!("setp.ne.u32 {dst}, {imm}, 0;"));
        }
        dst
    }

    // ---- Mutable Loop-Carried Cells ----

    fn alloc_f32(&self, init: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, init.0));
        let dst = s.fresh_f32();
        s.verifier
            .define_mutable(ValueKey::new(RegClass::F32, dst.0), u);
        s.emit(&format!("mov.f32 {dst}, {init};"));
        dst
    }

    fn assign_f32(&self, dst: Self::F32, val: Self::F32) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::F32, dst.0), u);
        s.emit(&format!("mov.f32 {dst}, {val};"));
    }

    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F16x2, init.0));
        let dst = s.fresh_f16x2();
        s.verifier
            .define_mutable(ValueKey::new(RegClass::F16x2, dst.0), u);
        s.emit(&format!("mov.b32 {dst}, {init};"));
        dst
    }

    fn assign_f16x2(&self, dst: Self::F16x2, val: Self::F16x2) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F16x2, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::F16x2, dst.0), u);
        s.emit(&format!("mov.b32 {dst}, {val};"));
    }

    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, init.0));
        let dst = s.fresh_u32();
        // Mutable cell: intentionally NOT recorded in const_u32s.
        s.verifier
            .define_mutable(ValueKey::new(RegClass::U32, dst.0), u);
        s.emit(&format!("mov.u32 {dst}, {init};"));
        dst
    }

    fn assign_u32(&self, dst: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::U32, dst.0), u);
        s.const_u32s.remove(&dst.0);
        s.emit(&format!("mov.u32 {dst}, {val};"));
    }

    fn alloc_u64(&self, init: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, init.0));
        let dst = s.fresh_u64();
        s.propagate_u64_coherence(dst.0, init);
        s.verifier
            .define_mutable(ValueKey::new(RegClass::U64, dst.0), u);
        s.emit(&format!("mov.u64 {dst}, {init};"));
        dst
    }

    fn assign_u64(&self, dst: Self::U64, val: Self::U64) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::U64, dst.0), u);
        s.propagate_u64_coherence(dst.0, val);
        s.emit(&format!("mov.u64 {dst}, {val};"));
    }

    // ---- Scalar & Bitwise ALU ----

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, b.0)));
        let dst = s.fresh_u32();
        s.verifier.define(ValueKey::new(RegClass::U32, dst.0), u);
        s.emit(&format!("add.u32 {dst}, {a}, {b};"));
        dst
    }

    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("sub.u32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("mul.lo.u32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // PTX `shl.b32` clamps shifts >= 32 to 0, so mask explicitly unless compile-time constant.
        if let Some(&c) = s.const_u32s.get(&shift.0) {
            let imm = c & 31;
            s.emit(&format!("shl.b32 %r{}, %r{}, {imm};", dst.0, a.0));
        } else {
            let masked = s.fresh_u32();
            s.emit(&format!("and.b32 %r{}, %r{}, 31;", masked.0, shift.0));
            s.emit(&format!("shl.b32 %r{}, %r{}, %r{};", dst.0, a.0, masked.0));
        }
        dst
    }

    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // PTX `shr.u32` clamps shifts >= 32 to 0, so mask explicitly unless compile-time constant.
        if let Some(&c) = s.const_u32s.get(&shift.0) {
            let imm = c & 31;
            s.emit(&format!("shr.u32 %r{}, %r{}, {imm};", dst.0, a.0));
        } else {
            let masked = s.fresh_u32();
            s.emit(&format!("and.b32 %r{}, %r{}, 31;", masked.0, shift.0));
            s.emit(&format!("shr.u32 %r{}, %r{}, %r{};", dst.0, a.0, masked.0));
        }
        dst
    }

    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        if let Some(&c) = s.const_u32s.get(&shift.0) {
            let imm = c & 31;
            s.emit(&format!("shr.s32 %r{}, %r{}, {imm};", dst.0, a.0));
        } else {
            let masked = s.fresh_u32();
            s.emit(&format!("and.b32 %r{}, %r{}, 31;", masked.0, shift.0));
            s.emit(&format!("shr.s32 %r{}, %r{}, %r{};", dst.0, a.0, masked.0));
        }
        dst
    }

    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("and.b32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("or.b32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("xor.b32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn not_u32(&self, a: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("not.b32 %r{}, %r{};", dst.0, a.0));
        dst
    }

    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let p_nz = s.fresh_pred();
        let safe_b = s.fresh_u32();
        let raw = s.fresh_u32();
        let dst = s.fresh_u32();
        s.emit(&format!("setp.ne.u32 %p{}, %r{}, 0;", p_nz.0, b.0));
        s.emit(&format!("selp.u32 %r{}, %r{}, 1, %p{};", safe_b.0, b.0, p_nz.0));
        s.emit(&format!("div.u32 %r{}, %r{}, %r{};", raw.0, a.0, safe_b.0));
        s.emit(&format!("selp.u32 %r{}, %r{}, 0, %p{};", dst.0, raw.0, p_nz.0));
        dst
    }

    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let p_nz = s.fresh_pred();
        let safe_b = s.fresh_u32();
        let raw = s.fresh_u32();
        let dst = s.fresh_u32();
        s.emit(&format!("setp.ne.u32 %p{}, %r{}, 0;", p_nz.0, b.0));
        s.emit(&format!("selp.u32 %r{}, %r{}, 1, %p{};", safe_b.0, b.0, p_nz.0));
        s.emit(&format!("rem.u32 %r{}, %r{}, %r{};", raw.0, a.0, safe_b.0));
        s.emit(&format!("selp.u32 %r{}, %r{}, 0, %p{};", dst.0, raw.0, p_nz.0));
        dst
    }

    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let rhs_reg = s.fresh_u64();
        s.emit(&format!("mov.u64 %rd{}, {rhs};", rhs_reg.0));
        let rem64 = s.fresh_u64();
        s.emit(&format!(
            "rem.u64 %rd{}, %rd{}, %rd{};",
            rem64.0, lhs.0, rhs_reg.0
        ));
        let dst = s.fresh_u32();
        s.emit(&format!("cvt.u32.u64 %r{}, %rd{};", dst.0, rem64.0));
        dst
    }

    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.emit(&format!("sub.u64 %rd{}, %rd{}, %rd{};", dst.0, a.0, b.0));
        dst
    }

    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.emit(&format!("mul.lo.u64 %rd{}, %rd{}, %rd{};", dst.0, a.0, b.0));
        dst
    }

    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let masked = s.fresh_u32();
        s.emit(&format!("and.b32 %r{}, %r{}, 63;", masked.0, shift.0));
        let dst = s.fresh_u64();
        s.emit(&format!("shr.u64 %rd{}, %rd{}, %r{};", dst.0, a.0, masked.0));
        dst
    }

    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.emit(&format!("div.u64 %rd{}, %rd{}, %rd{};", dst.0, a.0, b.0));
        dst
    }

    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.emit(&format!("rem.u64 %rd{}, %rd{}, %rd{};", dst.0, a.0, b.0));
        dst
    }

    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.emit(&format!("mul.wide.u32 %rd{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, imm_lut: u8) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!(
            "lop3.b32 %r{}, %r{}, %r{}, %r{}, 0x{imm_lut:02X};",
            dst.0, a.0, b.0, c.0
        ));
        dst
    }

    fn prmt_u32(&self, a: Self::U32, b: Self::U32, selector: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!(
            "prmt.b32 %r{}, %r{}, %r{}, 0x{selector:04X};",
            dst.0, a.0, b.0
        ));
        dst
    }

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("add.rn.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0));
        dst
    }

    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0));
        dst
    }

    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!(
            "fma.rn.f32 %f{}, %f{}, %f{}, %f{};",
            dst.0, a.0, b.0, c.0
        ));
        dst
    }

    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("min.u32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("max.u32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("min.s32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("max.s32 %r{}, %r{}, %r{};", dst.0, a.0, b.0));
        dst
    }

    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("max.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0));
        dst
    }

    fn exp2_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("ex2.approx.f32 %f{}, %f{};", dst.0, a.0));
        dst
    }

    fn exp_f32(&self, a: Self::F32) -> Self::F32 {
        let exact = self.state.borrow().exact_math;
        if !exact {
            let log2_e = self.const_f32(std::f32::consts::LOG2_E);
            return self.exp2_f32(self.mul_f32(a, log2_e));
        }
        // Exact-contract Sun/FreeBSD `expf` recipe (identical bit-for-bit to
        // `seismic_lang::reference_math::exp` and `cpu/c_emit.rs::seismic_ref_exp_f32`),
        // using explicit rounded `f32` ops (no FMA contraction) and canonical qNaN
        // (`0x7FC00000`) on any NaN input.
        let mut s = self.state.borrow_mut();
        let bits = s.fresh_u32();
        let abs_bits = s.fresh_u32();
        let sign_bits = s.fresh_u32();
        let p_neg = s.fresh_pred();
        let p_not_neg = s.fresh_pred();
        let p_nan = s.fresh_pred();
        let p_ovf_mag = s.fresh_pred();
        let p_ovf = s.fresh_pred();
        let p_unf_mag = s.fresh_pred();
        let p_unf = s.fresh_pred();
        let p_reduces = s.fresh_pred();
        let p_medium = s.fresh_pred();
        let p_tiny = s.fresh_pred();

        let neg_ln2_hi = s.fresh_f32();
        let pos_ln2_hi = s.fresh_f32();
        let med_ln2_hi = s.fresh_f32();
        let medium_hi = s.fresh_f32();
        let neg_ln2_lo = s.fresh_f32();
        let pos_ln2_lo = s.fresh_f32();
        let medium_lo = s.fresh_f32();
        let medium_k = s.fresh_s32();

        let neg_half = s.fresh_f32();
        let pos_half = s.fresh_f32();
        let half = s.fresh_f32();
        let invln2 = s.fresh_f32();
        let invln2_x = s.fresh_f32();
        let large_k_arg = s.fresh_f32();
        let large_k = s.fresh_s32();
        let large_kf = s.fresh_f32();
        let large_kf_hi = s.fresh_f32();
        let large_hi = s.fresh_f32();
        let large_lo = s.fresh_f32();

        let hi = s.fresh_f32();
        let lo = s.fresh_f32();
        let k_red = s.fresh_s32();
        let k = s.fresh_s32();
        let hi_minus_lo = s.fresh_f32();
        let r = s.fresh_f32();

        let one = s.fresh_f32();
        let two = s.fresh_f32();
        let t = s.fresh_f32();
        let p1_c = s.fresh_f32();
        let p2_c = s.fresh_f32();
        let t_p2 = s.fresh_f32();
        let poly = s.fresh_f32();
        let t_poly = s.fresh_f32();
        let c = s.fresh_f32();
        let rc = s.fresh_f32();

        let c_m2 = s.fresh_f32();
        let q0 = s.fresh_f32();
        let q0_mr = s.fresh_f32();
        let unreduced = s.fresh_f32();

        let two_mc = s.fresh_f32();
        let q1 = s.fresh_f32();
        let lo_mq1 = s.fresh_f32();
        let inner = s.fresh_f32();
        let y = s.fresh_f32();

        let p_deep = s.fresh_pred();
        let bias = s.fresh_s32();
        let field = s.fresh_s32();
        let field_u = s.fresh_u32();
        let twopk_bits = s.fresh_u32();
        let twopk = s.fresh_f32();
        let scaled0 = s.fresh_f32();
        let twom100 = s.fresh_f32();
        let scaled_deep = s.fresh_f32();
        let scaled1 = s.fresh_f32();
        let p_k128 = s.fresh_pred();
        let y_two = s.fresh_f32();
        let two127 = s.fresh_f32();
        let scaled_128 = s.fresh_f32();
        let scaled = s.fresh_f32();

        let p_k0 = s.fresh_pred();
        let ord0 = s.fresh_f32();
        let one_plus_x = s.fresh_f32();
        let ord1 = s.fresh_f32();
        let pos_inf = s.fresh_f32();
        let ord2 = s.fresh_f32();
        let zero_f = s.fresh_f32();
        let ord3 = s.fresh_f32();
        let canon_nan = s.fresh_f32();
        let dst = s.fresh_f32();

        s.emit(&format!("mov.b32 %r{}, %f{};", bits.0, a.0));
        s.emit(&format!("and.b32 %r{}, %r{}, 0x7FFFFFFF;", abs_bits.0, bits.0));
        s.emit(&format!("and.b32 %r{}, %r{}, 0x80000000;", sign_bits.0, bits.0));
        s.emit(&format!("setp.ne.u32 %p{}, %r{}, 0;", p_neg.0, sign_bits.0));
        s.emit(&format!("not.pred %p{}, %p{};", p_not_neg.0, p_neg.0));
        s.emit(&format!("setp.gt.u32 %p{}, %r{}, 0x7F800000;", p_nan.0, abs_bits.0));
        s.emit(&format!("setp.ge.u32 %p{}, %r{}, 0x42B17218;", p_ovf_mag.0, abs_bits.0));
        s.emit(&format!("and.pred %p{}, %p{}, %p{};", p_ovf.0, p_not_neg.0, p_ovf_mag.0));
        s.emit(&format!("setp.gt.u32 %p{}, %r{}, 0x42CFF1B5;", p_unf_mag.0, abs_bits.0));
        s.emit(&format!("and.pred %p{}, %p{}, %p{};", p_unf.0, p_neg.0, p_unf_mag.0));
        s.emit(&format!("setp.gt.u32 %p{}, %r{}, 0x3EB17218;", p_reduces.0, abs_bits.0));
        s.emit(&format!("setp.lt.u32 %p{}, %r{}, 0x3F851592;", p_medium.0, abs_bits.0));
        s.emit(&format!("setp.lt.u32 %p{}, %r{}, 0x39000000;", p_tiny.0, abs_bits.0));

        // 0.5 ln2 < |x| < 1.5 ln2
        s.emit(&format!("mov.f32 %f{}, 0fBF317200;", neg_ln2_hi.0));
        s.emit(&format!("mov.f32 %f{}, 0f3F317200;", pos_ln2_hi.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", med_ln2_hi.0, neg_ln2_hi.0, pos_ln2_hi.0, p_neg.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", medium_hi.0, a.0, med_ln2_hi.0));
        s.emit(&format!("mov.f32 %f{}, 0fB5BFBE8E;", neg_ln2_lo.0));
        s.emit(&format!("mov.f32 %f{}, 0f35BFBE8E;", pos_ln2_lo.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", medium_lo.0, neg_ln2_lo.0, pos_ln2_lo.0, p_neg.0));
        s.emit(&format!("selp.s32 %rs{}, -1, 1, %p{};", medium_k.0, p_neg.0));

        // Otherwise k = (int)(invln2 * x + half[xsb])
        s.emit(&format!("mov.f32 %f{}, 0fBF000000;", neg_half.0));
        s.emit(&format!("mov.f32 %f{}, 0f3F000000;", pos_half.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", half.0, neg_half.0, pos_half.0, p_neg.0));
        s.emit(&format!("mov.f32 %f{}, 0f3FB8AA3B;", invln2.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", invln2_x.0, invln2.0, a.0));
        s.emit(&format!("add.rn.f32 %f{}, %f{}, %f{};", large_k_arg.0, invln2_x.0, half.0));
        s.emit(&format!("cvt.rzi.s32.f32 %rs{}, %f{};", large_k.0, large_k_arg.0));
        s.emit(&format!("cvt.rn.f32.s32 %f{}, %rs{};", large_kf.0, large_k.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", large_kf_hi.0, large_kf.0, pos_ln2_hi.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", large_hi.0, a.0, large_kf_hi.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", large_lo.0, large_kf.0, pos_ln2_lo.0));

        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", hi.0, medium_hi.0, large_hi.0, p_medium.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", lo.0, medium_lo.0, large_lo.0, p_medium.0));
        s.emit(&format!("selp.s32 %rs{}, %rs{}, %rs{}, %p{};", k_red.0, medium_k.0, large_k.0, p_medium.0));
        s.emit(&format!("selp.s32 %rs{}, %rs{}, 0, %p{};", k.0, k_red.0, p_reduces.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", hi_minus_lo.0, hi.0, lo.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", r.0, hi_minus_lo.0, a.0, p_reduces.0));

        // Rational approximation
        s.emit(&format!("mov.f32 %f{}, 0f3F800000;", one.0));
        s.emit(&format!("mov.f32 %f{}, 0f40000000;", two.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", t.0, r.0, r.0));
        s.emit(&format!("mov.f32 %f{}, 0f3E2AAA8F;", p1_c.0));
        s.emit(&format!("mov.f32 %f{}, 0fBB355215;", p2_c.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", t_p2.0, t.0, p2_c.0));
        s.emit(&format!("add.rn.f32 %f{}, %f{}, %f{};", poly.0, p1_c.0, t_p2.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", t_poly.0, t.0, poly.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", c.0, r.0, t_poly.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", rc.0, r.0, c.0));

        // k == 0: one - ((r*c)/(c - 2.0) - r)
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", c_m2.0, c.0, two.0));
        s.emit(&format!("div.rn.f32 %f{}, %f{}, %f{};", q0.0, rc.0, c_m2.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", q0_mr.0, q0.0, r.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", unreduced.0, one.0, q0_mr.0));

        // k != 0: y = one - ((lo - (r*c)/(2.0 - c)) - hi)
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", two_mc.0, two.0, c.0));
        s.emit(&format!("div.rn.f32 %f{}, %f{}, %f{};", q1.0, rc.0, two_mc.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", lo_mq1.0, lo.0, q1.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", inner.0, lo_mq1.0, hi.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", y.0, one.0, inner.0));

        // Scale by 2^k
        s.emit(&format!("setp.lt.s32 %p{}, %rs{}, -125;", p_deep.0, k.0));
        s.emit(&format!("selp.s32 %rs{}, 227, 127, %p{};", bias.0, p_deep.0));
        s.emit(&format!("add.s32 %rs{}, %rs{}, %rs{};", field.0, k.0, bias.0));
        s.emit(&format!("mov.b32 %r{}, %rs{};", field_u.0, field.0));
        s.emit(&format!("shl.b32 %r{}, %r{}, 23;", twopk_bits.0, field_u.0));
        s.emit(&format!("mov.b32 %f{}, %r{};", twopk.0, twopk_bits.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", scaled0.0, y.0, twopk.0));
        s.emit(&format!("mov.f32 %f{}, 0f0D800000;", twom100.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", scaled_deep.0, scaled0.0, twom100.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", scaled1.0, scaled_deep.0, scaled0.0, p_deep.0));
        s.emit(&format!("setp.eq.s32 %p{}, %rs{}, 128;", p_k128.0, k.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", y_two.0, y.0, two.0));
        s.emit(&format!("mov.f32 %f{}, 0f7F000000;", two127.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", scaled_128.0, y_two.0, two127.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", scaled.0, scaled_128.0, scaled1.0, p_k128.0));

        // Final selection with canonical qNaN (`0x7FC00000`).
        s.emit(&format!("setp.eq.s32 %p{}, %rs{}, 0;", p_k0.0, k.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", ord0.0, unreduced.0, scaled.0, p_k0.0));
        s.emit(&format!("add.rn.f32 %f{}, %f{}, %f{};", one_plus_x.0, one.0, a.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", ord1.0, one_plus_x.0, ord0.0, p_tiny.0));
        s.emit(&format!("mov.f32 %f{}, 0f7F800000;", pos_inf.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", ord2.0, pos_inf.0, ord1.0, p_ovf.0));
        s.emit(&format!("mov.f32 %f{}, 0f00000000;", zero_f.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", ord3.0, zero_f.0, ord2.0, p_unf.0));
        s.emit(&format!("mov.f32 %f{}, 0f7FC00000;", canon_nan.0));
        s.emit(&format!("selp.f32 %f{}, %f{}, %f{}, %p{};", dst.0, canon_nan.0, ord3.0, p_nan.0));
        dst
    }

    fn log_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let lg2 = s.fresh_f32();
        let ln2 = s.fresh_f32();
        let dst = s.fresh_f32();
        s.emit(&format!("lg2.approx.f32 %f{}, %f{};", lg2.0, a.0));
        s.emit(&format!(
            "mov.f32 %f{}, 0f{:08X};",
            ln2.0,
            std::f32::consts::LN_2.to_bits()
        ));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", dst.0, lg2.0, ln2.0));
        dst
    }

    fn cos_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let r = emit_cody_waite_reduce_two_pi(&mut s, a);
        let dst = s.fresh_f32();
        s.emit(&format!("cos.approx.f32 %f{}, %f{};", dst.0, r.0));
        dst
    }

    fn sin_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let r = emit_cody_waite_reduce_two_pi(&mut s, a);
        let dst = s.fresh_f32();
        s.emit(&format!("sin.approx.f32 %f{}, %f{};", dst.0, r.0));
        dst
    }

    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        if s.exact_math {
            let sq = s.fresh_f32();
            let dst = s.fresh_f32();
            s.emit(&format!("sqrt.rn.f32 %f{}, %f{};", sq.0, a.0));
            s.emit(&format!("rcp.rn.f32 %f{}, %f{};", dst.0, sq.0));
            return dst;
        }
        let dst = s.fresh_f32();
        s.emit(&format!("rsqrt.approx.f32 %f{}, %f{};", dst.0, a.0));
        dst
    }

    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("sqrt.rn.f32 %f{}, %f{};", dst.0, a.0));
        dst
    }

    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("div.rn.f32 %f{}, %f{}, %f{};", dst.0, a.0, b.0));
        dst
    }

    // ---- Packed Half-Precision, Conversions & Narrow Unpack ----

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u64();
        s.emit(&format!("cvt.u64.u32 %rd{}, %r{};", dst.0, v.0));
        dst
    }

    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("cvt.u32.u64 %r{}, %rd{};", dst.0, v.0));
        dst
    }

    fn cvt_f16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("cvt.f32.f16 %f{}, %rh{};", dst.0, bits.0));
        dst
    }

    fn cvt_f32_to_f16(&self, v: Self::F32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u16();
        s.emit(&format!("cvt.rn.f16.f32 %rh{}, %f{};", dst.0, v.0));
        dst
    }

    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let wide = s.fresh_u32();
        let shifted = s.fresh_u32();
        let dst = s.fresh_f32();
        s.emit(&format!("cvt.u32.u16 %r{}, %rh{};", wide.0, bits.0));
        s.emit(&format!("shl.b32 %r{}, %r{}, 16;", shifted.0, wide.0));
        s.emit(&format!("mov.b32 %f{}, %r{};", dst.0, shifted.0));
        dst
    }

    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        s.require_isa_or_record(PtxInstReq::BF16, "cvt.rn.bf16.f32");
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = s.fresh_u16();
        s.verifier.define(ValueKey::new(RegClass::U16, dst.0), u);
        s.emit(&format!("cvt.rn.bf16.f32 {dst}, {v};"));
        dst
    }

    fn pack_f32x2_to_f16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::F32, lo.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::F32, hi.0)));
        let dst = s.fresh_u32();
        s.verifier.define(ValueKey::new(RegClass::U32, dst.0), u);
        // PTX `cvt.rn.f16x2.f32 d, a, b` packs `b` into low 16 bits and `a` into high 16 bits.
        s.emit(&format!("cvt.rn.f16x2.f32 {dst}, {hi}, {lo};"));
        Ok(dst)
    }

    fn pack_f32x2_to_bf16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::BF16, "cvt.rn.bf16x2.f32")?;
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::F32, lo.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::F32, hi.0)));
        let dst = s.fresh_u32();
        s.verifier.define(ValueKey::new(RegClass::U32, dst.0), u);
        // PTX `cvt.rn.bf16x2.f32 d, a, b` packs `b` into low 16 bits and `a` into high 16 bits.
        s.emit(&format!("cvt.rn.bf16x2.f32 {dst}, {hi}, {lo};"));
        Ok(dst)
    }

    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("cvt.rn.f32.s32 %f{}, %rs{};", dst.0, v.0));
        dst
    }

    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_s32();
        s.emit(&format!("cvt.rzi.s32.f32 %rs{}, %f{};", dst.0, v.0));
        dst
    }

    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("mov.b32 %f{}, %r{};", dst.0, v.0));
        dst
    }

    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("mov.b32 %r{}, %f{};", dst.0, v.0));
        dst
    }

    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, v.0));
        dst
    }

    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f16x2();
        s.emit(&format!("mov.b32 %h2_{}, %r{};", dst.0, v.0));
        dst
    }

    fn bitcast_f16x2_to_u32(&self, v: Self::F16x2) -> Option<Self::U32> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("mov.b32 %r{}, %h2_{};", dst.0, v.0));
        Some(dst)
    }

    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_bf16x2();
        s.emit(&format!("mov.b32 %bf2_{}, %r{};", dst.0, v.0));
        dst
    }

    fn fma_f16x2(&self, a: Self::F16x2, b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f16x2();
        s.emit(&format!(
            "fma.rn.f16x2 %h2_{}, %h2_{}, %h2_{}, %h2_{};",
            dst.0, a.0, b.0, c.0
        ));
        dst
    }

    fn fma_bf16x2(&self, a: Self::BF16x2, b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 {
        let mut s = self.state.borrow_mut();
        s.require_isa_or_record(PtxInstReq::BF16, "fma.rn.bf16x2");
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::BF16x2, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::BF16x2, b.0)))
            .join(s.verifier.use_val(ValueKey::new(RegClass::BF16x2, c.0)));
        let dst = s.fresh_bf16x2();
        s.verifier.define(ValueKey::new(RegClass::BF16x2, dst.0), u);
        s.emit(&format!("fma.rn.bf16x2 {dst}, {a}, {b}, {c};"));
        dst
    }

    fn f16x2_sum_to_f32(&self, v: Self::F16x2) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let lo_h = s.fresh_u16();
        let hi_h = s.fresh_u16();
        let lo_f = s.fresh_f32();
        let hi_f = s.fresh_f32();
        let sum = s.fresh_f32();
        s.emit(&format!(
            "mov.b32 {{%rh{}, %rh{}}}, %h2_{};",
            lo_h.0, hi_h.0, v.0
        ));
        s.emit(&format!("cvt.f32.f16 %f{}, %rh{};", lo_f.0, lo_h.0));
        s.emit(&format!("cvt.f32.f16 %f{}, %rh{};", hi_f.0, hi_h.0));
        s.emit(&format!("add.rn.f32 %f{}, %f{}, %f{};", sum.0, lo_f.0, hi_f.0));
        sum
    }

    fn unpack_f16x2_to_f32(&self, v: Self::U32) -> [Self::F32; 2] {
        let mut s = self.state.borrow_mut();
        let lo_h = s.fresh_u16();
        let hi_h = s.fresh_u16();
        let lo_f = s.fresh_f32();
        let hi_f = s.fresh_f32();
        s.emit(&format!(
            "mov.b32 {{%rh{}, %rh{}}}, %r{};",
            lo_h.0, hi_h.0, v.0
        ));
        s.emit(&format!("cvt.f32.f16 %f{}, %rh{};", lo_f.0, lo_h.0));
        s.emit(&format!("cvt.f32.f16 %f{}, %rh{};", hi_f.0, hi_h.0));
        [lo_f, hi_f]
    }

    fn cmp_f32_ieee(&self, op: SimtCmp, a: Self::F32, b: Self::F32) -> Option<Self::Pred> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_pred();
        let cmp = match op {
            SimtCmp::Eq => "eq",
            SimtCmp::Ne => "neu",
            SimtCmp::Lt => "lt",
            SimtCmp::Le => "le",
            SimtCmp::Gt => "gt",
            SimtCmp::Ge => "ge",
        };
        s.emit(&format!(
            "setp.{cmp}.f32 %p{}, %f{}, %f{};",
            dst.0, a.0, b.0
        ));
        Some(dst)
    }

    fn cvt_f32_to_u32_rz_sat(&self, v: Self::F32) -> Option<Self::U32> {
        let mut s = self.state.borrow_mut();
        let raw = s.fresh_u32();
        let is_num = s.fresh_pred();
        let dst = s.fresh_u32();
        s.emit(&format!("cvt.rzi.u32.f32 %r{}, %f{};", raw.0, v.0));
        s.emit(&format!("setp.num.f32 %p{}, %f{}, %f{};", is_num.0, v.0, v.0));
        s.emit(&format!(
            "selp.u32 %r{}, %r{}, 0, %p{};",
            dst.0, raw.0, is_num.0
        ));
        Some(dst)
    }

    fn cvt_f32_to_s32_rz_sat(&self, v: Self::F32) -> Option<Self::U32> {
        let mut s = self.state.borrow_mut();
        let raw_s = s.fresh_s32();
        let raw_u = s.fresh_u32();
        let is_num = s.fresh_pred();
        let dst = s.fresh_u32();
        s.emit(&format!("cvt.rzi.s32.f32 %rs{}, %f{};", raw_s.0, v.0));
        s.emit(&format!("mov.b32 %r{}, %rs{};", raw_u.0, raw_s.0));
        s.emit(&format!("setp.num.f32 %p{}, %f{}, %f{};", is_num.0, v.0, v.0));
        s.emit(&format!(
            "selp.u32 %r{}, %r{}, 0, %p{};",
            dst.0, raw_u.0, is_num.0
        ));
        Some(dst)
    }

    fn cvt_e2m1x2_f16x2(&self, packed_u32: Self::U32, pair_idx: u8) -> Result<Self::F16x2, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::BLACKWELL_FP4, "cvt.rn.f16x2.e2m1x2")?;
        if pair_idx >= 4 {
            return Err(format!("cvt_e2m1x2_f16x2 pair_idx {pair_idx} out of range 0..4"));
        }
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, packed_u32.0));
        let byte_reg = s.fresh_b8();
        if pair_idx == 0 {
            s.emit(&format!("cvt.u8.u32 {byte_reg}, {packed_u32};"));
        } else {
            let shifted = s.fresh_u32();
            s.emit(&format!(
                "shr.u32 {shifted}, {packed_u32}, {};",
                u32::from(pair_idx) * 8
            ));
            s.emit(&format!("cvt.u8.u32 {byte_reg}, {shifted};"));
        }
        let dst = s.fresh_f16x2();
        s.verifier.define(ValueKey::new(RegClass::F16x2, dst.0), u);
        s.emit(&format!("cvt.rn.f16x2.e2m1x2 {dst}, {byte_reg};"));
        Ok(dst)
    }

    fn decode_e2m1_f32(&self, raw_nibble: Self::U32) -> Option<Self::F32> {
        // Every E2M1 magnitude `0..7` has F16 low byte `0x00` and high byte in the 8-byte table
        // `{0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}` (`0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0`).
        // A single `prmt.b32` + sign `lop3.b32` + `cvt.f32.f16` decodes all 16 nibbles bit-exactly
        // (including `-0.0` for `0x8`) with zero predicates or branches.
        let mut s = self.state.borrow_mut();
        let sel_sh = s.fresh_u32();
        let sel = s.fresh_u32();
        let mag = s.fresh_u32();
        let sg = s.fresh_u32();
        let h_u32 = s.fresh_u32();
        let h16 = s.fresh_u16();
        let dst = s.fresh_f32();
        s.emit(&format!("shl.b32 %r{}, %r{}, 4;", sel_sh.0, raw_nibble.0));
        s.emit(&format!("and.b32 %r{}, %r{}, 0x0070;", sel.0, sel_sh.0));
        s.emit(&format!(
            "prmt.b32 %r{}, 0x3E3C3800, 0x46444240, %r{};",
            mag.0, sel.0
        ));
        s.emit(&format!("shl.b32 %r{}, %r{}, 12;", sg.0, raw_nibble.0));
        s.emit(&format!(
            "lop3.b32 %r{}, %r{}, %r{}, 0x8000, 0xF8;",
            h_u32.0, mag.0, sg.0
        ));
        s.emit(&format!("cvt.u16.u32 %rh{}, %r{};", h16.0, h_u32.0));
        s.emit(&format!("cvt.f32.f16 %f{}, %rh{};", dst.0, h16.0));
        Some(dst)
    }

    fn decode_e2m1x2_f16x2_lut(&self, packed_u32: Self::U32, pair_idx: u8) -> Option<Self::F16x2> {
        if pair_idx >= 4 {
            return None;
        }
        // Fast PTX `prmt.b32` 8-byte LUT decode for pre-SM120 CUDA (e.g. sm_80/sm_86/sm_89/sm_90):
        // All 8 E2M1 magnitudes map to exact F16 values with low byte `0x00` and high byte in:
        //   LUT_LO = 0x3E3C3800 = [0x00, 0x38, 0x3C, 0x3E] -> [0.0, 0.5, 1.0, 1.5]
        //   LUT_HI = 0x46444240 = [0x40, 0x42, 0x44, 0x46] -> [2.0, 3.0, 4.0, 6.0]
        // Selector bytes `[0, mag0, 0, mag1]` produce `[0x00, hi0, 0x00, hi1]` in ONE `prmt.b32`,
        // then two `lop3.b32 (a | (b & c), 0xF8)` merge `sign0` (bit 15) and `sign1` (bit 31).
        // Shifts are fused with `pair_idx * 8` (8-9 PTX ops total, zero predicates/branches).
        let mut s = self.state.borrow_mut();
        let shift_reg = |s: &mut PtxState, src: PtxU32, delta: i32| -> PtxU32 {
            if delta == 0 {
                src
            } else if delta > 0 {
                let r = s.fresh_u32();
                s.emit(&format!("shl.b32 %r{}, %r{}, {};", r.0, src.0, delta));
                r
            } else {
                let r = s.fresh_u32();
                s.emit(&format!("shr.b32 %r{}, %r{}, {};", r.0, src.0, -delta));
                r
            }
        };
        let p = i32::from(pair_idx) * 8;
        let t0_raw = shift_reg(&mut s, packed_u32, 4 - p);
        let t1_raw = shift_reg(&mut s, packed_u32, 8 - p);
        let t0 = s.fresh_u32();
        s.emit(&format!("and.b32 %r{}, %r{}, 0x0070;", t0.0, t0_raw.0));
        let sel = s.fresh_u32();
        s.emit(&format!(
            "lop3.b32 %r{}, %r{}, %r{}, 0x7000, 0xF8;",
            sel.0, t0.0, t1_raw.0
        ));
        let mag = s.fresh_u32();
        s.emit(&format!(
            "prmt.b32 %r{}, 0x3E3C3800, 0x46444240, %r{};",
            mag.0, sel.0
        ));
        let sg0 = shift_reg(&mut s, packed_u32, 12 - p);
        let sg1 = shift_reg(&mut s, packed_u32, 24 - p);
        let with_s0 = s.fresh_u32();
        s.emit(&format!(
            "lop3.b32 %r{}, %r{}, %r{}, 0x8000, 0xF8;",
            with_s0.0, mag.0, sg0.0
        ));
        let dst = s.fresh_f16x2();
        s.emit(&format!(
            "lop3.b32 %h2_{}, %r{}, %r{}, 0x80000000, 0xF8;",
            dst.0, with_s0.0, sg1.0
        ));
        Some(dst)
    }

    // ---- Predicates & Structured Control Flow ----

    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, b.0)));
        let dst = s.fresh_pred();
        s.verifier.define(ValueKey::new(RegClass::Pred, dst.0), u);
        s.emit(&format!("setp.{}.u32 {dst}, {a}, {b};", cmp_str(op)));
        dst
    }

    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U64, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U64, b.0)));
        let dst = s.fresh_pred();
        s.verifier.define(ValueKey::new(RegClass::Pred, dst.0), u);
        s.emit(&format!("setp.{}.u64 {dst}, {a}, {b};", cmp_str(op)));
        dst
    }

    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::Pred, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::Pred, b.0)));
        let dst = s.fresh_pred();
        s.verifier.define(ValueKey::new(RegClass::Pred, dst.0), u);
        s.emit(&format!("and.pred {dst}, {a}, {b};"));
        dst
    }

    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, t.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, f.0)))
            .join(s.verifier.use_val(ValueKey::new(RegClass::Pred, p.0)));
        let dst = s.fresh_u32();
        s.verifier.define(ValueKey::new(RegClass::U32, dst.0), u);
        s.emit(&format!("selp.u32 {dst}, {t}, {f}, {p};"));
        dst
    }

    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::F32, t.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::F32, f.0)))
            .join(s.verifier.use_val(ValueKey::new(RegClass::Pred, p.0)));
        let dst = s.fresh_f32();
        s.verifier.define(ValueKey::new(RegClass::F32, dst.0), u);
        s.emit(&format!("selp.f32 {dst}, {t}, {f}, {p};"));
        dst
    }

    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        let (lbl_else, lbl_end, pred_u) = {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            let e = s.fresh_label("else");
            let end = s.fresh_label("endif");
            s.emit(&format!("@!{pred} bra {e};"));
            s.indent += 1;
            s.verifier.scopes.push_scope(pu);
            (e, end, pu)
        };

        let then_res = then_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit(&format!("bra {lbl_end};"));
            s.emit(&format!("{lbl_else}:"));
            s.indent += 1;
            s.verifier.scopes.push_scope(pred_u);
        }
        if let Err(err) = then_res {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            return Err(err);
        }

        let else_res = else_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit(&format!("{lbl_end}:"));
        }
        else_res
    }

    fn for_loop_u32<F>(
        &self,
        init: Self::U32,
        limit: Self::U32,
        step: Self::U32,
        unroll: Option<u32>,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&Self, Self::U32) -> Result<(), String>,
    {
        let (idx, lbl_head, lbl_exit) = {
            let mut s = self.state.borrow_mut();
            let loop_u = s
                .verifier
                .use_val(ValueKey::new(RegClass::U32, init.0))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, limit.0)))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, step.0)));
            let idx = s.fresh_u32();
            s.emit(&format!("mov.u32 {idx}, {init};"));
            let head = s.fresh_label("for_head");
            let exit = s.fresh_label("for_exit");
            if let Some(u) = unroll {
                if u <= 1 {
                    s.emit(".pragma \"nounroll\";");
                }
            }
            s.emit(&format!("{head}:"));
            let done = s.fresh_pred();
            s.emit(&format!("setp.ge.u32 {done}, {idx}, {limit};"));
            s.emit(&format!("@{done} bra {exit};"));
            s.indent += 1;
            s.verifier.scopes.push_scope(loop_u);
            s.verifier
                .define(ValueKey::new(RegClass::U32, idx.0), loop_u);
            (idx, head, exit)
        };

        let body_res = body(self, idx);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit(&format!("add.u32 {idx}, {idx}, {step};"));
            s.emit(&format!("bra {lbl_head};"));
            s.emit(&format!("{lbl_exit}:"));
        }
        body_res
    }

    fn while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        let (lbl_head, lbl_exit) = {
            let mut s = self.state.borrow_mut();
            let head = s.fresh_label("while_head");
            let exit = s.fresh_label("while_exit");
            s.emit(&format!("{head}:"));
            s.indent += 1;
            let cur_u = s.verifier.scopes.current_uniformity();
            s.verifier.scopes.push_scope(cur_u);
            (head, exit)
        };

        let pred = match cond(self) {
            Ok(p) => p,
            Err(e) => {
                let mut s = self.state.borrow_mut();
                s.verifier.scopes.pop_scope();
                s.indent -= 1;
                return Err(e);
            }
        };
        {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            s.emit(&format!("@!{pred} bra {lbl_exit};"));
            s.verifier.scopes.push_scope(pu);
        }

        let body_res = body(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit(&format!("bra {lbl_head};"));
            s.emit(&format!("{lbl_exit}:"));
        }
        body_res
    }

    // ---- Hoisted-Base Global & 32-Bit Shared Memory ----

    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U64, base.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U64, byte_delta.0)));
        let dst = s.fresh_u64();
        s.propagate_u64_coherence(dst.0, base);
        s.verifier.define(ValueKey::new(RegClass::U64, dst.0), u);
        s.emit(&format!("add.u64 {dst}, {base}, {byte_delta};"));
        dst
    }

    fn ld_global_v4_u32(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        streaming: bool,
    ) -> [Self::U32; 4] {
        self.ld_global_v4_u32_with_mode(
            window,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    fn ld_global_v4_u32_with_mode(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 4] {
        let base = window.base();
        let byte_offset = window.byte_offset();
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U64, base.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        s.check_pdl_global_load(base, "ld_global_v4_u32");
        let effective_mode = s.effective_access_mode(base, mode);
        let addr = s.resolve_global_addr(base, byte_offset);
        let r0 = s.fresh_u32();
        let r1 = s.fresh_u32();
        let r2 = s.fresh_u32();
        let r3 = s.fresh_u32();
        for r in [r0, r1, r2, r3] {
            s.verifier.define(ValueKey::new(RegClass::U32, r.0), u);
        }
        match effective_mode {
            seismic_schedule::AccessMode::Streaming if s.supports_l2_cache_hint() => {
                let policy = s.ensure_evict_first_policy();
                s.emit(&format!(
                    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {{{r0}, {r1}, {r2}, {r3}}}, {addr}, {policy};"
                ));
            }
            seismic_schedule::AccessMode::Streaming => {
                s.emit(&format!(
                    "ld.global.nc.v4.u32 {{{r0}, {r1}, {r2}, {r3}}}, {addr};"
                ));
            }
            seismic_schedule::AccessMode::RetainHint if s.supports_l2_cache_hint() => {
                let policy = s.ensure_evict_last_policy();
                s.emit(&format!(
                    "ld.global.nc.L2::cache_hint.v4.u32 {{{r0}, {r1}, {r2}, {r3}}}, {addr}, {policy};"
                ));
            }
            seismic_schedule::AccessMode::RetainHint => {
                s.emit(&format!(
                    "ld.global.nc.v4.u32 {{{r0}, {r1}, {r2}, {r3}}}, {addr};"
                ));
            }
            seismic_schedule::AccessMode::Default => {
                s.emit(&format!(
                    "ld.global.v4.u32 {{{r0}, {r1}, {r2}, {r3}}}, {addr};"
                ));
            }
        }
        [r0, r1, r2, r3]
    }

    fn ld_global_v2_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 2] {
        let mut s = self.state.borrow_mut();
        let effective_mode = s.effective_access_mode(base, mode);
        let addr = s.resolve_global_addr(base, byte_offset);
        let r0 = s.fresh_u32();
        let r1 = s.fresh_u32();
        match effective_mode {
            seismic_schedule::AccessMode::Streaming => {
                let policy = s.ensure_evict_first_policy();
                s.emit(&format!(
                    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {{%r{}, %r{}}}, {addr}, %rd{};",
                    r0.0, r1.0, policy.0
                ));
            }
            seismic_schedule::AccessMode::RetainHint => {
                let policy = s.ensure_evict_last_policy();
                s.emit(&format!(
                    "ld.global.nc.L2::cache_hint.v2.u32 {{%r{}, %r{}}}, {addr}, %rd{};",
                    r0.0, r1.0, policy.0
                ));
            }
            seismic_schedule::AccessMode::Default => {
                s.emit(&format!(
                    "ld.global.v2.u32 {{%r{}, %r{}}}, {addr};",
                    r0.0, r1.0
                ));
            }
        }
        [r0, r1]
    }

    fn ld_global_u8(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let addr = s.resolve_global_addr(base, byte_offset);
        let dst = s.fresh_u32();
        s.emit(&format!("ld.global.u8 %r{}, {addr};", dst.0));
        dst
    }

    fn st_global_u8(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        let addr = s.resolve_global_addr(base, byte_offset);
        s.emit(&format!("st.global.u8 {addr}, %r{};", val.0));
    }

    fn ld_global_u16(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let addr = s.resolve_global_addr(base, byte_offset);
        let dst = s.fresh_u16();
        s.emit(&format!("ld.global.u16 %rh{}, {addr};", dst.0));
        dst
    }

    fn ld_global_u16_zext(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let addr = s.resolve_global_addr(base, byte_offset);
        let dst = s.fresh_u32();
        s.emit(&format!("ld.global.u16 %r{}, {addr};", dst.0));
        dst
    }

    fn st_global_u16(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U16) {
        let mut s = self.state.borrow_mut();
        let addr = s.resolve_global_addr(base, byte_offset);
        s.emit(&format!("st.global.u16 {addr}, %rh{};", val.0));
    }

    fn ld_global_u32(&self, base: Self::U64, byte_offset: Self::U32, streaming: bool) -> Self::U32 {
        self.ld_global_u32_with_mode(
            base,
            byte_offset,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    fn ld_global_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U64, base.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        s.check_pdl_global_load(base, "ld_global_u32");
        let effective_mode = s.effective_access_mode(base, mode);
        let addr = s.resolve_global_addr(base, byte_offset);
        let dst = s.fresh_u32();
        s.verifier.define(ValueKey::new(RegClass::U32, dst.0), u);
        match effective_mode {
            seismic_schedule::AccessMode::Streaming if s.supports_l2_cache_hint() => {
                let policy = s.ensure_evict_first_policy();
                s.emit(&format!(
                    "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 {dst}, {addr}, {policy};"
                ));
            }
            seismic_schedule::AccessMode::Streaming => {
                s.emit(&format!("ld.global.nc.u32 {dst}, {addr};"));
            }
            seismic_schedule::AccessMode::RetainHint if s.supports_l2_cache_hint() => {
                let policy = s.ensure_evict_last_policy();
                s.emit(&format!(
                    "ld.global.nc.L2::cache_hint.u32 {dst}, {addr}, {policy};"
                ));
            }
            seismic_schedule::AccessMode::RetainHint => {
                s.emit(&format!("ld.global.nc.u32 {dst}, {addr};"));
            }
            seismic_schedule::AccessMode::Default => {
                s.emit(&format!("ld.global.u32 {dst}, {addr};"));
            }
        }
        dst
    }

    fn st_global_u32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U64, base.0));
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0));
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U32, val.0));
        s.check_pdl_global_store("st_global_u32");
        let addr = s.resolve_global_addr(base, byte_offset);
        s.emit(&format!("st.global.u32 {addr}, {val};"));
    }

    fn ld_global_f32(&self, base: Self::U64, byte_offset: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U64, base.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        s.check_pdl_global_load(base, "ld_global_f32");
        let addr = s.resolve_global_addr(base, byte_offset);
        let dst = s.fresh_f32();
        s.verifier.define(ValueKey::new(RegClass::F32, dst.0), u);
        s.emit(&format!("ld.global.f32 {dst}, {addr};"));
        dst
    }

    fn st_global_f32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::F32) {
        let mut s = self.state.borrow_mut();
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U64, base.0));
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0));
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        s.check_pdl_global_store("st_global_f32");
        let addr = s.resolve_global_addr(base, byte_offset);
        s.emit(&format!("st.global.f32 {addr}, {val};"));
    }

    fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let sym = if s.shared_decls.iter().any(|(n, _, _, _)| n == name) {
            format!("{name}_{}", s.shared_decls.len())
        } else {
            name.to_string()
        };
        let dst = s.fresh_u32();
        s.shared_decls
            .push((sym.clone(), align.max(4), bytes.max(4), dst.0));
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
        s.emit_prolog(&format!("mov.u32 {dst}, {sym};"));
        dst
    }

    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u16();
        s.emit(&format!("ld.shared.u16 %rh{}, [%r{}];", dst.0, smem_offset.0));
        Ok(dst)
    }

    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String> {
        self.state
            .borrow_mut()
            .emit(&format!("st.shared.u16 [%r{}], %rh{};", smem_offset.0, val.0));
        Ok(())
    }

    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        s.emit(&format!("ld.shared.u32 %r{}, [%r{}];", dst.0, smem_offset.0));
        dst
    }

    fn ld_shared_u32x4(&self, smem_offset: Self::U32) -> [Self::U32; 4] {
        let mut s = self.state.borrow_mut();
        let r0 = s.fresh_u32();
        let r1 = s.fresh_u32();
        let r2 = s.fresh_u32();
        let r3 = s.fresh_u32();
        s.emit(&format!(
            "ld.shared.v4.u32 {{%r{}, %r{}, %r{}, %r{}}}, [%r{}];",
            r0.0, r1.0, r2.0, r3.0, smem_offset.0
        ));
        [r0, r1, r2, r3]
    }

    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        self.state
            .borrow_mut()
            .emit(&format!("st.shared.u32 [%r{}], %r{};", smem_offset.0, val.0));
    }

    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_f32();
        s.emit(&format!("ld.shared.f32 %f{}, [%r{}];", dst.0, smem_offset.0));
        dst
    }

    fn st_shared_f32(&self, smem_offset: Self::U32, val: Self::F32) {
        self.state
            .borrow_mut()
            .emit(&format!("st.shared.f32 [%r{}], %f{};", smem_offset.0, val.0));
    }

    fn cp_async_g2s_16b(
        &self,
        smem_offset: Self::U32,
        window: Window16B<Self::U64, Self::U32>,
        pred: Self::Pred,
    ) -> Result<(), String> {
        let global_base = window.base();
        let global_byte_offset = window.byte_offset();
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::CP_ASYNC, "cp.async.cg.shared.global")?;
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U64, global_base.0));
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, global_byte_offset.0));
        let _ = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
        s.check_pdl_global_load(global_base, "cp_async_g2s_16b");
        let g_reg = s.resolve_global_reg(global_base, global_byte_offset);
        let src_size = s.fresh_u32();
        // Use 4-operand `cp.async.cg` with `src-size = pred ? 16 : 0` so predicated-off
        // rows / K-tails are hardware zero-filled in SMEM without dereferencing `[%rd]`.
        s.emit(&format!("selp.u32 {src_size}, 16, 0, {pred};"));
        s.emit(&format!(
            "cp.async.cg.shared.global [{smem_offset}], [{g_reg}], 16, {src_size};"
        ));
        Ok(())
    }

    fn cp_async_commit(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::CP_ASYNC, "cp.async.commit_group")?;
        s.emit("cp.async.commit_group;");
        Ok(())
    }

    fn cp_async_wait_group(&self, max_pending: u32) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::CP_ASYNC, "cp.async.wait_group")?;
        s.emit(&format!("cp.async.wait_group {max_pending};"));
        Ok(())
    }

    // ---- SM90a+ Hopper/Blackwell 1-CTA TMA, mbarrier & Warpgroup Register Reallocation ----

    fn supports_tma_warp_spec(&self) -> bool {
        let t = self.state.borrow().target;
        t.sm_code() >= PtxInstReq::TMA_SM90.min_sm && t.driver_max_ptx >= PtxInstReq::TMA_SM90.min_ptx
    }

    fn load_tma_desc(&self, ordinal: usize) -> Result<Self::U64, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "load_tma_desc")?;
        s.record_tma_desc(ordinal);
        let raw = s.fresh_u64();
        let dst = s.fresh_u64();
        s.emit(&format!("mov.u64 {raw}, tma_desc_{ordinal};"));
        s.emit(&format!("cvta.param.u64 {dst}, {raw};"));
        Ok(dst)
    }

    fn elect_one_sync(&self) -> Result<Self::Pred, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "elect.sync")?;
        let dst = s.fresh_pred();
        s.emit(&format!("elect.sync _|{dst}, 0xffffffff;"));
        Ok(dst)
    }

    fn set_max_nreg_dec(&self, regs: u32) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "setmaxnreg.dec")?;
        if !(24..=256).contains(&regs) || regs % 8 != 0 {
            return Err(format!(
                "setmaxnreg.dec requires regs in 24..=256 divisible by 8, got {regs}"
            ));
        }
        s.uses_setmaxnreg = true;
        s.emit(&format!("setmaxnreg.dec.sync.aligned.u32 {regs};"));
        Ok(())
    }

    fn set_max_nreg_inc(&self, regs: u32) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "setmaxnreg.inc")?;
        if !(24..=256).contains(&regs) || regs % 8 != 0 {
            return Err(format!(
                "setmaxnreg.inc requires regs in 24..=256 divisible by 8, got {regs}"
            ));
        }
        s.uses_setmaxnreg = true;
        s.emit(&format!("setmaxnreg.inc.sync.aligned.u32 {regs};"));
        Ok(())
    }

    fn fence_proxy_async_shared_cta(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "fence.proxy.async.shared::cta")?;
        s.emit("fence.proxy.async.shared::cta;");
        Ok(())
    }

    fn mbarrier_init(&self, smem_mbar: Self::U32, arrive_count: u32) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "mbarrier.init")?;
        if arrive_count == 0 || arrive_count >= (1 << 20) {
            return Err(format!(
                "mbarrier.init arrive_count must be in 1..(2^20), got {arrive_count}"
            ));
        }
        s.emit(&format!(
            "mbarrier.init.shared::cta.b64 [{smem_mbar}], {arrive_count};"
        ));
        Ok(())
    }

    fn mbarrier_arrive_expect_tx(
        &self,
        smem_mbar: Self::U32,
        tx_bytes: u32,
        pred: Self::Pred,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "mbarrier.arrive.expect_tx")?;
        s.emit(&format!(
            "@{pred} mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [{smem_mbar}], {tx_bytes};"
        ));
        Ok(())
    }

    fn mbarrier_arrive(&self, smem_mbar: Self::U32, pred: Self::Pred) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "mbarrier.arrive")?;
        s.emit(&format!(
            "@{pred} mbarrier.arrive.release.cta.shared::cta.b64 _, [{smem_mbar}];"
        ));
        Ok(())
    }

    fn mbarrier_wait_parity(&self, smem_mbar: Self::U32, phase: Self::U32) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "mbarrier.try_wait.parity")?;
        let lbl = s.fresh_label("mbar_wait");
        let rdy = s.fresh_pred();
        s.emit(&format!("{lbl}:"));
        s.emit(&format!(
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 {rdy}, [{smem_mbar}], {phase};"
        ));
        s.emit(&format!("@!{rdy} bra {lbl};"));
        Ok(())
    }

    fn cp_async_bulk_tensor_2d(
        &self,
        smem_dst: Self::U32,
        tma_desc: Self::U64,
        coord0: Self::U32,
        coord1: Self::U32,
        smem_mbar: Self::U32,
        pred: Self::Pred,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "cp.async.bulk.tensor.2d")?;
        s.emit(&format!(
            "@{pred} cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [{smem_dst}], [{tma_desc}, {{{coord0}, {coord1}}}], [{smem_mbar}];"
        ));
        Ok(())
    }

    // ---- Atomics, Protocol & Subgroup ----

    fn load_acquire_u32(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let addr = s.resolve_global_addr(base, byte_offset);
        let dst = s.fresh_u32();
        s.emit(&format!(
            "ld.acquire.{}.global.u32 %r{}, {addr};",
            scope_str(scope),
            dst.0
        ));
        Ok(dst)
    }

    fn ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: Self::U32,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        s.const_u32_tables
            .entry(name.to_string())
            .or_insert_with(|| values.to_vec());
        let off = s.fresh_u64();
        let base = s.fresh_u64();
        let addr = s.fresh_u64();
        let dst = s.fresh_u32();
        s.emit(&format!("mul.wide.u32 %rd{}, %r{}, 4;", off.0, idx.0));
        s.emit(&format!("mov.u64 %rd{}, {name};", base.0));
        s.emit(&format!(
            "add.u64 %rd{}, %rd{}, %rd{};",
            addr.0, base.0, off.0
        ));
        s.emit(&format!("ld.const.u32 %r{}, [%rd{}];", dst.0, addr.0));
        Ok(dst)
    }

    fn load_acquire_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U64, String> {
        let mut s = self.state.borrow_mut();
        let addr = s.resolve_global_addr(base, byte_offset);
        let dst = s.fresh_u64();
        s.emit(&format!(
            "ld.acquire.{}.global.u64 %rd{}, {addr};",
            scope_str(scope),
            dst.0
        ));
        Ok(dst)
    }

    fn store_release_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U64,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let addr = s.resolve_global_addr(base, byte_offset);
        s.emit(&format!(
            "st.release.{}.global.u64 {addr}, %rd{};",
            scope_str(scope),
            val.0
        ));
        Ok(())
    }

    fn atomic_rmw_u32(
        &self,
        op: AtomicRmw,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U32,
        cmp: Option<Self::U32>,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let sc = scope_str(scope);
        match op {
            AtomicRmw::AddU32 => {
                let addr = s.resolve_global_addr(base, byte_offset);
                let dst = s.fresh_u32();
                s.emit(&format!(
                    "atom.global.{sc}.add.u32 %r{}, {addr}, %r{};",
                    dst.0, val.0
                ));
                Ok(dst)
            }
            AtomicRmw::ExchU32 => {
                let addr = s.resolve_global_addr(base, byte_offset);
                let dst = s.fresh_u32();
                s.emit(&format!(
                    "atom.global.{sc}.exch.b32 %r{}, {addr}, %r{};",
                    dst.0, val.0
                ));
                Ok(dst)
            }
            AtomicRmw::CasU32 => {
                let cmp_reg = cmp.ok_or_else(|| "AtomicRmw::CasU32 requires cmp operand".to_string())?;
                let addr = s.resolve_global_addr(base, byte_offset);
                let dst = s.fresh_u32();
                s.emit(&format!(
                    "atom.global.{sc}.cas.b32 %r{}, {addr}, %r{}, %r{};",
                    dst.0, cmp_reg.0, val.0
                ));
                Ok(dst)
            }
            AtomicRmw::MaxU32 => {
                let addr = s.resolve_global_addr(base, byte_offset);
                let dst = s.fresh_u32();
                s.emit(&format!(
                    "atom.global.{sc}.max.u32 %r{}, {addr}, %r{};",
                    dst.0, val.0
                ));
                Ok(dst)
            }
            AtomicRmw::MinU32 => {
                let addr = s.resolve_global_addr(base, byte_offset);
                let dst = s.fresh_u32();
                s.emit(&format!(
                    "atom.global.{sc}.min.u32 %r{}, {addr}, %r{};",
                    dst.0, val.0
                ));
                Ok(dst)
            }
            AtomicRmw::MaxS32 | AtomicRmw::MinS32 => {
                let addr = s.resolve_global_addr(base, byte_offset);
                let op_str = if op == AtomicRmw::MaxS32 {
                    "max.s32"
                } else {
                    "min.s32"
                };
                let s_val = s.fresh_s32();
                let s_dst = s.fresh_s32();
                let dst = s.fresh_u32();
                s.emit(&format!("mov.b32 %rs{}, %r{};", s_val.0, val.0));
                s.emit(&format!(
                    "atom.global.{sc}.{op_str} %rs{}, {addr}, %rs{};",
                    s_dst.0, s_val.0
                ));
                s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, s_dst.0));
                Ok(dst)
            }
        }
    }

    fn barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        _order: MemOrder,
        domain: MemDomain,
    ) {
        let mut s = self.state.borrow_mut();
        s.verifier.check_barrier(exec);
        if domain != MemDomain::Shared {
            match mem {
                MemScope::Subgroup | MemScope::Workgroup => {}
                MemScope::Device => s.emit("membar.gl;"),
                MemScope::System => s.emit("membar.sys;"),
            }
        }
        match exec {
            ExecScope::Workgroup => s.emit("bar.sync 0;"),
            ExecScope::Subgroup => s.emit("bar.warp.sync 0xffffffff;"),
        }
    }

    fn subgroup_size(&self) -> u32 {
        32
    }

    fn tid_x(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Thread);
            s.emit_prolog(&format!("mov.u32 {dst}, %tid.x;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Thread);
            s.emit(&format!("mov.u32 {dst}, %tid.x;"));
        }
        dst
    }

    fn ctaid_x(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u32 {dst}, %ctaid.x;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit(&format!("mov.u32 {dst}, %ctaid.x;"));
        }
        dst
    }

    fn ctaid_y(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u32 {dst}, %ctaid.y;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit(&format!("mov.u32 {dst}, %ctaid.y;"));
        }
        dst
    }

    fn ctaid_z(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_u32();
        if s.indent > 1 {
            s.verifier
                .define_at_entry(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u32 {dst}, %ctaid.z;"));
        } else {
            s.verifier
                .define(ValueKey::new(RegClass::U32, dst.0), Uniformity::Workgroup);
            s.emit(&format!("mov.u32 {dst}, %ctaid.z;"));
        }
        dst
    }

    fn shfl_bfly_f32(&self, val: Self::F32, offset: u32) -> Self::F32 {
        self.shfl_bfly_f32_masked(val, offset, 0xffff_ffff)
    }

    fn shfl_bfly_f32_masked(&self, val: Self::F32, offset: u32, member_mask: u32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        s.verifier
            .check_masked_shuffle("ptx", 32, block_threads, offset, member_mask, true);
        let dst = s.fresh_f32();
        s.verifier
            .define(ValueKey::new(RegClass::F32, dst.0), Uniformity::Thread);
        s.emit(&format!(
            "shfl.sync.bfly.b32 {dst}, {val}, {offset}, 0x1f, 0x{member_mask:08x};"
        ));
        dst
    }

    fn shfl_idx_f32(&self, val: Self::F32, src_lane: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        let _ = s.verifier.use_val(ValueKey::new(RegClass::U32, src_lane.0));
        let dst = s.fresh_f32();
        s.verifier
            .define(ValueKey::new(RegClass::F32, dst.0), Uniformity::Subgroup);
        s.emit(&format!(
            "shfl.sync.idx.b32 {dst}, {val}, {src_lane}, 0x1f, 0xffffffff;"
        ));
        dst
    }

    fn ldmatrix_x4(
        &self,
        smem_offset: Self::U32,
        trans: bool,
    ) -> Result<[Self::U32; 4], String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::LDMATRIX_X4, "ldmatrix.sync.aligned.x4")?;
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let r0 = s.fresh_u32();
        let r1 = s.fresh_u32();
        let r2 = s.fresh_u32();
        let r3 = s.fresh_u32();
        for r in [r0, r1, r2, r3] {
            s.verifier
                .define(ValueKey::new(RegClass::U32, r.0), Uniformity::Thread);
        }
        let suffix = if trans { ".trans" } else { "" };
        s.emit(&format!(
            "ldmatrix.sync.aligned.x4{suffix}.m8n8.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{smem_offset}];"
        ));
        Ok([r0, r1, r2, r3])
    }

    // ---- Hardware Dot & Opaque MMA ----

    fn dp4a_s32(&self, a: Self::U32, b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> {
        let mut s = self.state.borrow_mut();
        let dst = s.fresh_s32();
        s.emit(&format!("dp4a.s32.s32 {dst}, {a}, {b}, {acc};"));
        Ok(dst)
    }

    fn mma_pack_fragment(
        &self,
        role: MmaFragRole,
        elem_dtype: MmaElem,
        words: &[Self::U32],
    ) -> Result<Self::MmaFrag, String> {
        let valid = match role {
            MmaFragRole::A => words.len() == 2 || words.len() == 4,
            MmaFragRole::B => words.len() == 1 || words.len() == 2,
        };
        if !valid {
            return Err(format!(
                "PTX mma_pack_fragment({role:?}, {elem_dtype:?}) got unsupported word count {}",
                words.len()
            ));
        }
        let mut buf = [words[0]; 4];
        for (dst, &src) in buf.iter_mut().zip(words.iter()) {
            *dst = src;
        }
        Ok(PtxMmaFrag {
            role,
            elem_dtype,
            words: buf,
            word_count: words.len() as u8,
        })
    }

    fn mma_zero(&self, spec: MmaSpec) -> Result<Self::MmaAcc, String> {
        let req = {
            let s = self.state.borrow();
            validate_mma_spec(s.target, spec)?
        };
        self.state.borrow_mut().check_isa_req(req, "mma_zero")?;
        match (spec.m, spec.n, spec.k, spec.acc) {
            (8, 8, 4, MmaElem::F32) => Ok(PtxMmaAcc::F32x8 {
                spec,
                regs: [
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                ],
            }),
            (_, _, _, MmaElem::F32) => Ok(PtxMmaAcc::F32x4 {
                spec,
                regs: [
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                    self.const_f32(0.0),
                ],
            }),
            (_, _, _, MmaElem::S32) => Ok(PtxMmaAcc::S32x4 {
                spec,
                regs: [
                    self.const_s32(0),
                    self.const_s32(0),
                    self.const_s32(0),
                    self.const_s32(0),
                ],
            }),
            (_, _, _, other) => Err(format!("unsupported PTX MMA accumulator type {other:?}")),
        }
    }

    fn mma_step(
        &self,
        spec: MmaSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String> {
        let mut s = self.state.borrow_mut();
        let req = validate_mma_spec(s.target, spec)?;
        s.check_isa_req(req, "mma.sync.aligned")?;

        let (need_a_words, need_b_words): (u8, u8) = match (spec.m, spec.n, spec.k) {
            (8, 8, 4) => (2, 2),
            (16, 8, 8) => (2, 1),
            (16, 8, 16) | (16, 8, 32) | (16, 8, 64) => (4, 2),
            _ => {
                return Err(format!(
                    "unsupported PTX MMA shape m{}n{}k{}",
                    spec.m, spec.n, spec.k
                ));
            }
        };

        // Resolve A fragment registers (either OpaqueFragment or PTX-internal ldmatrix.x4).
        let a_words: [PtxU32; 4] = match a {
            MmaOperand::OpaqueFragment(frag) => {
                if frag.role != MmaFragRole::A {
                    return Err(format!(
                        "PTX mma_step A operand requires MmaFragRole::A, got {:?}",
                        frag.role
                    ));
                }
                if frag.elem_dtype != spec.a {
                    return Err(format!(
                        "PTX mma_step A fragment elem_dtype mismatch: expected {:?}, got {:?}",
                        spec.a, frag.elem_dtype
                    ));
                }
                if frag.word_count != need_a_words {
                    return Err(format!(
                        "PTX mma_step A fragment for m{}n{}k{} requires {} words, got {}",
                        spec.m, spec.n, spec.k, need_a_words, frag.word_count
                    ));
                }
                frag.words
            }
            MmaOperand::SmemTile {
                offset,
                row_stride_bytes,
                transpose,
                elem_dtype,
            } => {
                s.check_isa_req(PtxInstReq::LDMATRIX_X4, "ldmatrix.sync.aligned.x4")?;
                if need_a_words != 4 {
                    return Err(format!(
                        "PTX mma_step SmemTile A requires 4-word fragment shape (m16n8k16+); use OpaqueFragment for m{}n{}k{}",
                        spec.m, spec.n, spec.k
                    ));
                }
                if spec.block_scaled {
                    return Err(
                        "PTX block-scaled mma_step requires OpaqueFragment for A".to_string(),
                    );
                }
                if *elem_dtype != spec.a {
                    return Err(format!(
                        "PTX mma_step A SmemTile elem_dtype mismatch: expected {:?}, got {:?}",
                        spec.a, elem_dtype
                    ));
                }
                if *row_stride_bytes < 32 || *row_stride_bytes % 16 != 0 {
                    return Err(format!(
                        "PTX mma_step A SmemTile row_stride_bytes ({row_stride_bytes}) must be >= 32 and 16-byte aligned"
                    ));
                }
                let lane = s.fresh_u32();
                s.emit(&format!("mov.u32 {lane}, %laneid;"));
                let row = s.fresh_u32();
                let col_byte = s.fresh_u32();
                if !*transpose {
                    s.emit(&format!("and.b32 {row}, {lane}, 15;"));
                    s.emit(&format!("and.b32 {col_byte}, {lane}, 16;"));
                } else {
                    let hi = s.fresh_u32();
                    let lo = s.fresh_u32();
                    s.emit(&format!("shr.u32 {hi}, {lane}, 4;"));
                    s.emit(&format!("shl.b32 {hi}, {hi}, 3;"));
                    s.emit(&format!("and.b32 {lo}, {lane}, 7;"));
                    s.emit(&format!("or.b32 {row}, {hi}, {lo};"));
                    let cbit = s.fresh_u32();
                    s.emit(&format!("and.b32 {cbit}, {lane}, 8;"));
                    s.emit(&format!("shl.b32 {col_byte}, {cbit}, 1;"));
                }
                let row_off = s.fresh_u32();
                s.emit(&format!(
                    "mad.lo.u32 {row_off}, {row}, {row_stride_bytes}, {col_byte};"
                ));
                let addr = s.fresh_u32();
                s.emit(&format!("add.u32 {addr}, {offset}, {row_off};"));
                let r0 = s.fresh_u32();
                let r1 = s.fresh_u32();
                let r2 = s.fresh_u32();
                let r3 = s.fresh_u32();
                let suffix = if *transpose { ".trans" } else { "" };
                s.emit(&format!(
                    "ldmatrix.sync.aligned.x4{suffix}.m8n8.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{addr}];"
                ));
                [r0, r1, r2, r3]
            }
            MmaOperand::DeviceTensorTile { .. } => {
                return Err(
                    "PTX Tensor Cores do not support direct DeviceTensorTile for A; stage into SmemTile first"
                        .to_string(),
                );
            }
        };

        // Resolve B fragment registers (either OpaqueFragment or PTX-internal ldmatrix.x2).
        let b_words: [PtxU32; 2] = match b {
            MmaOperand::OpaqueFragment(frag) => {
                if frag.role != MmaFragRole::B {
                    return Err(format!(
                        "PTX mma_step B operand requires MmaFragRole::B, got {:?}",
                        frag.role
                    ));
                }
                if frag.elem_dtype != spec.b {
                    return Err(format!(
                        "PTX mma_step B fragment elem_dtype mismatch: expected {:?}, got {:?}",
                        spec.b, frag.elem_dtype
                    ));
                }
                if frag.word_count != need_b_words {
                    return Err(format!(
                        "PTX mma_step B fragment for m{}n{}k{} requires {} words, got {}",
                        spec.m, spec.n, spec.k, need_b_words, frag.word_count
                    ));
                }
                [frag.words[0], frag.words[1]]
            }
            MmaOperand::SmemTile {
                offset,
                row_stride_bytes,
                transpose,
                elem_dtype,
            } => {
                s.check_isa_req(PtxInstReq::LDMATRIX_X2, "ldmatrix.sync.aligned.x2")?;
                if need_b_words != 2 {
                    return Err(format!(
                        "PTX mma_step SmemTile B requires 2-word fragment shape (m16n8k16+); use OpaqueFragment for m{}n{}k{}",
                        spec.m, spec.n, spec.k
                    ));
                }
                if spec.block_scaled {
                    return Err(
                        "PTX block-scaled mma_step requires OpaqueFragment for B".to_string(),
                    );
                }
                if *elem_dtype != spec.b {
                    return Err(format!(
                        "PTX mma_step B SmemTile elem_dtype mismatch: expected {:?}, got {:?}",
                        spec.b, elem_dtype
                    ));
                }
                let min_stride = if *transpose { 32u32 } else { 16u32 };
                if *row_stride_bytes < min_stride || *row_stride_bytes % 16 != 0 {
                    return Err(format!(
                        "PTX mma_step B SmemTile row_stride_bytes ({row_stride_bytes}) must be >= {min_stride} and 16-byte aligned"
                    ));
                }
                let lane = s.fresh_u32();
                s.emit(&format!("mov.u32 {lane}, %laneid;"));
                let addr = s.fresh_u32();
                if *transpose {
                    // SMEM stores B as [N=8, K=32B] -> rows are N, cols are K.
                    // `mma.row.col` expects B column-major, so no `.trans` is needed!
                    let row = s.fresh_u32();
                    let cbit = s.fresh_u32();
                    let col_byte = s.fresh_u32();
                    let row_off = s.fresh_u32();
                    s.emit(&format!("and.b32 {row}, {lane}, 7;"));
                    s.emit(&format!("and.b32 {cbit}, {lane}, 8;"));
                    s.emit(&format!("shl.b32 {col_byte}, {cbit}, 1;"));
                    s.emit(&format!(
                        "mad.lo.u32 {row_off}, {row}, {row_stride_bytes}, {col_byte};"
                    ));
                    s.emit(&format!("add.u32 {addr}, {offset}, {row_off};"));
                } else {
                    // SMEM stores B as [K=16, N=16B] -> transpose into column-major B fragment.
                    let row = s.fresh_u32();
                    s.emit(&format!("and.b32 {row}, {lane}, 15;"));
                    s.emit(&format!(
                        "mad.lo.u32 {addr}, {row}, {row_stride_bytes}, {offset};"
                    ));
                }
                let b0 = s.fresh_u32();
                let b1 = s.fresh_u32();
                let suffix = if *transpose { "" } else { ".trans" };
                s.emit(&format!(
                    "ldmatrix.sync.aligned.x2{suffix}.m8n8.shared.b16 {{{b0}, {b1}}}, [{addr}];"
                ));
                [b0, b1]
            }
            MmaOperand::DeviceTensorTile { .. } => {
                return Err(
                    "PTX Tensor Cores do not support direct DeviceTensorTile for B; stage into SmemTile first"
                        .to_string(),
                );
            }
        };

        if !spec.block_scaled && scales.is_some() {
            return Err("non-block-scaled PTX mma_step does not accept scales".to_string());
        }

        match (
            spec.m,
            spec.n,
            spec.k,
            spec.a,
            spec.b,
            spec.acc,
            spec.block_scaled,
            acc,
        ) {
            (
                8,
                8,
                4,
                MmaElem::F16,
                MmaElem::F16,
                MmaElem::F32,
                false,
                PtxMmaAcc::F32x8 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 \
                     {{{}, {}, {}, {}, {}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}, {}, {}, {}, {}}};",
                    regs[0], regs[1], regs[2], regs[3], regs[4], regs[5], regs[6], regs[7],
                    a_words[0], a_words[1],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3], regs[4], regs[5], regs[6], regs[7],
                ));
                Ok(PtxMmaAcc::F32x8 { spec, regs })
            }
            (
                16,
                8,
                8,
                MmaElem::F16,
                MmaElem::F16,
                MmaElem::F32,
                false,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 \
                     {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}}}, {{{}, {}, {}, {}}};",
                    regs[0], regs[1], regs[2], regs[3],
                    a_words[0], a_words[1],
                    b_words[0],
                    regs[0], regs[1], regs[2], regs[3],
                ));
                Ok(PtxMmaAcc::F32x4 { spec, regs })
            }
            (
                16,
                8,
                16,
                MmaElem::F16,
                MmaElem::F16,
                MmaElem::F32,
                false,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                    regs[0], regs[1], regs[2], regs[3],
                    a_words[0], a_words[1], a_words[2], a_words[3],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3],
                ));
                Ok(PtxMmaAcc::F32x4 { spec, regs })
            }
            (
                16,
                8,
                16,
                MmaElem::BF16,
                MmaElem::BF16,
                MmaElem::F32,
                false,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                    regs[0], regs[1], regs[2], regs[3],
                    a_words[0], a_words[1], a_words[2], a_words[3],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3],
                ));
                Ok(PtxMmaAcc::F32x4 { spec, regs })
            }
            (
                16,
                8,
                32,
                MmaElem::S8,
                MmaElem::S8,
                MmaElem::S32,
                false,
                PtxMmaAcc::S32x4 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                    regs[0], regs[1], regs[2], regs[3],
                    a_words[0], a_words[1], a_words[2], a_words[3],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3],
                ));
                Ok(PtxMmaAcc::S32x4 { spec, regs })
            }
            (
                16,
                8,
                64,
                MmaElem::NvFp4,
                MmaElem::NvFp4,
                MmaElem::F32,
                true,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                let sc = scales.ok_or_else(|| {
                    "NVFP4 block-scaled m16n8k64 MMA requires MmaScaleOperand".to_string()
                })?;
                if sc.mode != ScaleVecMode::NvFp4Vec4xUe4m3 {
                    return Err(format!(
                        "NVFP4 block-scaled m16n8k64 MMA requires ScaleVecMode::NvFp4Vec4xUe4m3, got {:?}",
                        sc.mode
                    ));
                }
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}}, {}, {{{}, {}}}, {}, {{{}, {}}};",
                    regs[0], regs[1], regs[2], regs[3],
                    a_words[0], a_words[1], a_words[2], a_words[3],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3],
                    sc.scale_a, sc.a_selector[0], sc.a_selector[1],
                    sc.scale_b, sc.b_selector[0], sc.b_selector[1],
                ));
                Ok(PtxMmaAcc::F32x4 { spec, regs })
            }
            _ => Err(format!("mismatched MMA accumulator for spec {spec:?}")),
        }
    }

    fn mma_scale_rows(
        &self,
        spec: MmaSpec,
        acc: Self::MmaAcc,
        scale_row0: Self::F32,
        scale_row1: Self::F32,
    ) -> Result<Self::MmaAcc, String> {
        let target = self.state.borrow().target;
        validate_mma_spec(target, spec)?;
        match acc {
            PtxMmaAcc::F32x4 { regs, .. } => {
                let r0 = self.mul_f32(regs[0], scale_row0);
                let r1 = self.mul_f32(regs[1], scale_row0);
                let r2 = self.mul_f32(regs[2], scale_row1);
                let r3 = self.mul_f32(regs[3], scale_row1);
                Ok(PtxMmaAcc::F32x4 {
                    spec,
                    regs: [r0, r1, r2, r3],
                })
            }
            PtxMmaAcc::F32x8 { regs, .. } => Ok(PtxMmaAcc::F32x8 {
                spec,
                regs: [
                    self.mul_f32(regs[0], scale_row0),
                    self.mul_f32(regs[1], scale_row0),
                    self.mul_f32(regs[2], scale_row1),
                    self.mul_f32(regs[3], scale_row1),
                    self.mul_f32(regs[4], scale_row0),
                    self.mul_f32(regs[5], scale_row0),
                    self.mul_f32(regs[6], scale_row1),
                    self.mul_f32(regs[7], scale_row1),
                ],
            }),
            PtxMmaAcc::S32x4 { .. } => {
                Err("mma_scale_rows requires F32 MMA accumulator".to_string())
            }
        }
    }

    fn mma_fold_s32_to_f32(
        &self,
        s32_spec: MmaSpec,
        f32_spec: MmaSpec,
        acc_s32: &mut Self::MmaAcc,
        acc_f32: &mut Self::MmaAcc,
        scales: crate::MmaFoldScales<Self>,
    ) -> Result<(), String> {
        let target = self.state.borrow().target;
        validate_mma_spec(target, s32_spec)?;
        validate_mma_spec(target, f32_spec)?;
        if s32_spec.acc != MmaElem::S32 || f32_spec.acc != MmaElem::F32 {
            return Err(format!(
                "mma_fold_s32_to_f32 requires (S32, F32) accumulators, got ({:?}, {:?})",
                s32_spec.acc, f32_spec.acc
            ));
        }
        if s32_spec.m != f32_spec.m || s32_spec.n != f32_spec.n {
            return Err(format!(
                "mma_fold_s32_to_f32 shape mismatch: {}x{} vs {}x{}",
                s32_spec.m, s32_spec.n, f32_spec.m, f32_spec.n
            ));
        }
        match (acc_s32, acc_f32) {
            (
                PtxMmaAcc::S32x4 { regs: s32_regs, .. },
                PtxMmaAcc::F32x4 { regs: f32_regs, .. },
            ) => {
                let (frag_scales, frag_biases): ([Self::F32; 4], [Option<Self::F32>; 4]) =
                    match scales {
                        crate::MmaFoldScales::Uniform {
                            scale_a,
                            scale_b,
                            bias,
                        } => {
                            let s = self.mul_f32(scale_a, scale_b);
                            ([s, s, s, s], [bias, bias, bias, bias])
                        }
                        crate::MmaFoldScales::Fragment2x2 {
                            a_scales: [a0, a1],
                            b_scales: [b0, b1],
                            biases,
                        } => {
                            let s00 = self.mul_f32(a0, b0);
                            let s01 = self.mul_f32(a0, b1);
                            let s10 = self.mul_f32(a1, b0);
                            let s11 = self.mul_f32(a1, b1);
                            let b_arr = match biases {
                                Some([b00, b01, b10, b11]) => {
                                    [Some(b00), Some(b01), Some(b10), Some(b11)]
                                }
                                None => [None, None, None, None],
                            };
                            ([s00, s01, s10, s11], b_arr)
                        }
                        crate::MmaFoldScales::PerRowColGlobal {
                            scale_a_base,
                            scale_a_byte_off,
                            scale_b_base,
                            scale_b_byte_off,
                            bias,
                        } => {
                            let lane = self.and_u32(self.tid_x(), self.const_u32(31));
                            let r0 = self.shr_u32(lane, self.const_u32(2));
                            let r1 = self.add_u32(r0, self.const_u32(8));
                            let c0 = self.shl_u32(self.and_u32(lane, self.const_u32(3)), self.const_u32(1));
                            let c1 = self.add_u32(c0, self.const_u32(1));
                            let c2 = self.const_u32(2);
                            let a0 = self.ld_global_f32(
                                scale_a_base,
                                self.add_u32(scale_a_byte_off, self.shl_u32(r0, c2)),
                            );
                            let a1 = self.ld_global_f32(
                                scale_a_base,
                                self.add_u32(scale_a_byte_off, self.shl_u32(r1, c2)),
                            );
                            let b0 = self.ld_global_f32(
                                scale_b_base,
                                self.add_u32(scale_b_byte_off, self.shl_u32(c0, c2)),
                            );
                            let b1 = self.ld_global_f32(
                                scale_b_base,
                                self.add_u32(scale_b_byte_off, self.shl_u32(c1, c2)),
                            );
                            let s00 = self.mul_f32(a0, b0);
                            let s01 = self.mul_f32(a0, b1);
                            let s10 = self.mul_f32(a1, b0);
                            let s11 = self.mul_f32(a1, b1);
                            let b_arr = if let Some((b_base, b_off, b_stride)) = bias {
                                let ld_b = |r: Self::U32, c: Self::U32| {
                                    let idx = self.add_u32(self.mul_u32(r, b_stride), c);
                                    let off = self.add_u32(b_off, self.shl_u32(idx, c2));
                                    self.ld_global_f32(b_base, off)
                                };
                                [
                                    Some(ld_b(r0, c0)),
                                    Some(ld_b(r0, c1)),
                                    Some(ld_b(r1, c0)),
                                    Some(ld_b(r1, c1)),
                                ]
                            } else {
                                [None, None, None, None]
                            };
                            ([s00, s01, s10, s11], b_arr)
                        }
                        crate::MmaFoldScales::PerRowColShared {
                            scale_a_smem_off,
                            scale_b_smem_off,
                            min_bias,
                        } => {
                            let lane = self.and_u32(self.tid_x(), self.const_u32(31));
                            let r0 = self.shr_u32(lane, self.const_u32(2));
                            let r1 = self.add_u32(r0, self.const_u32(8));
                            let c0 = self.shl_u32(self.and_u32(lane, self.const_u32(3)), self.const_u32(1));
                            let c1 = self.add_u32(c0, self.const_u32(1));
                            let c2 = self.const_u32(2);
                            let a0 = self.ld_shared_f32(
                                self.add_u32(scale_a_smem_off, self.shl_u32(r0, c2)),
                            );
                            let a1 = self.ld_shared_f32(
                                self.add_u32(scale_a_smem_off, self.shl_u32(r1, c2)),
                            );
                            let b0 = self.ld_shared_f32(
                                self.add_u32(scale_b_smem_off, self.shl_u32(c0, c2)),
                            );
                            let b1 = self.ld_shared_f32(
                                self.add_u32(scale_b_smem_off, self.shl_u32(c1, c2)),
                            );
                            let s00 = self.mul_f32(a0, b0);
                            let s01 = self.mul_f32(a0, b1);
                            let s10 = self.mul_f32(a1, b0);
                            let s11 = self.mul_f32(a1, b1);
                            let b_arr = if let Some((sum_a_off, bias_b_off)) = min_bias {
                                let sa0 = self.ld_shared_f32(
                                    self.add_u32(sum_a_off, self.shl_u32(r0, c2)),
                                );
                                let sa1 = self.ld_shared_f32(
                                    self.add_u32(sum_a_off, self.shl_u32(r1, c2)),
                                );
                                let mb0 = self.ld_shared_f32(
                                    self.add_u32(bias_b_off, self.shl_u32(c0, c2)),
                                );
                                let mb1 = self.ld_shared_f32(
                                    self.add_u32(bias_b_off, self.shl_u32(c1, c2)),
                                );
                                [
                                    Some(self.mul_f32(mb0, sa0)),
                                    Some(self.mul_f32(mb1, sa0)),
                                    Some(self.mul_f32(mb0, sa1)),
                                    Some(self.mul_f32(mb1, sa1)),
                                ]
                            } else {
                                [None, None, None, None]
                            };
                            ([s00, s01, s10, s11], b_arr)
                        }
                    };
                for i in 0..4 {
                    let s32_f = self.cvt_s32_to_f32(s32_regs[i]);
                    let mut s = self.state.borrow_mut();
                    s.emit(&format!(
                        "fma.rn.f32 %f{}, %f{}, %f{}, %f{};",
                        f32_regs[i].0, s32_f.0, frag_scales[i].0, f32_regs[i].0
                    ));
                    if let Some(bias) = frag_biases[i] {
                        s.emit(&format!(
                            "add.rn.f32 %f{}, %f{}, %f{};",
                            f32_regs[i].0, f32_regs[i].0, bias.0
                        ));
                    }
                    s.emit(&format!("mov.s32 %rs{}, 0;", s32_regs[i].0));
                }
                Ok(())
            }
            _ => Err("mma_fold_s32_to_f32 requires (S32x4, F32x4) PTX accumulators".to_string()),
        }
    }

    fn mma_store_shared(
        &self,
        spec: MmaSpec,
        acc: &Self::MmaAcc,
        smem_offset: Self::U32,
        row_stride_bytes: Self::U32,
    ) -> Result<(), String> {
        let target = self.state.borrow().target;
        validate_mma_spec(target, spec)?;
        let tid = self.tid_x();
        let c31 = self.const_u32(31);
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let c4 = self.const_u32(4);
        let c8 = self.const_u32(8);
        let c1 = self.const_u32(1);

        let lane = self.and_u32(tid, c31);
        let row0 = self.shr_u32(lane, c2);
        let row1 = self.add_u32(row0, c8);
        let tig = self.and_u32(lane, c3);
        let col0 = self.shl_u32(tig, c1);
        let col1 = self.add_u32(col0, c1);

        let coords = [(row0, col0), (row0, col1), (row1, col0), (row1, col1)];
        for (i, &(r, c)) in coords.iter().enumerate() {
            let row_bytes = self.mul_u32(r, row_stride_bytes);
            let col_bytes = self.mul_u32(c, c4);
            let rel = self.add_u32(row_bytes, col_bytes);
            let addr = self.add_u32(smem_offset, rel);
            match acc {
                PtxMmaAcc::F32x4 { regs, .. } => self.st_shared_f32(addr, regs[i]),
                PtxMmaAcc::F32x8 { .. } => {
                    return Err("mma_store_shared for sm_70 m8n8k4 F32x8 is not supported".to_string());
                }
                PtxMmaAcc::S32x4 { regs, .. } => {
                    let u = {
                        let mut s = self.state.borrow_mut();
                        let dst = s.fresh_u32();
                        s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, regs[i].0));
                        dst
                    };
                    self.st_shared_u32(addr, u);
                }
            }
        }
        Ok(())
    }

    fn mma_store_global_masked(
        &self,
        spec: MmaSpec,
        acc: &Self::MmaAcc,
        dst_base: Self::U64,
        dst_byte_offset: Self::U32,
        row_stride_bytes: Self::U64,
        valid_m: Self::U32,
        valid_n: Self::U32,
    ) -> Result<(), String> {
        let target = self.state.borrow().target;
        validate_mma_spec(target, spec)?;
        let tid = self.tid_x();
        let c31 = self.const_u32(31);
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let c4 = self.const_u32(4);
        let c7 = self.const_u32(7);
        let c8 = self.const_u32(8);
        let c1 = self.const_u32(1);
        let zero = self.const_u32(0);

        let lane = self.and_u32(tid, c31);
        let row0 = self.shr_u32(lane, c2);
        let row1 = self.add_u32(row0, c8);
        let tig = self.and_u32(lane, c3);
        let col0 = self.shl_u32(tig, c1);
        let col1 = self.add_u32(col0, c1);

        let base_ptr = self.add_base_u64(dst_base, self.cvt_u32_to_u64(dst_byte_offset));
        let row_ptr_64 = |b: &Self, r: PtxU32| -> PtxU64 {
            let row_off = {
                let mut s = b.state.borrow_mut();
                let r64 = s.fresh_u64();
                let prod = s.fresh_u64();
                s.emit(&format!("cvt.u64.u32 %rd{}, %r{};", r64.0, r.0));
                s.emit(&format!(
                    "mul.lo.u64 %rd{}, %rd{}, %rd{};",
                    prod.0, r64.0, row_stride_bytes.0
                ));
                prod
            };
            b.add_base_u64(base_ptr, row_off)
        };

        // Fast vectorized 8-byte `st.global.v2.f32` path when both `row_stride_bytes`
        // and `dst_byte_offset` are 8-byte aligned and both adjacent columns
        // `(col0, col1)` are in bounds; falls back to masked scalar stores on
        // odd-N or unaligned tails.
        if let PtxMmaAcc::F32x4 { regs, .. } = acc {
            let stride_lo = self.cvt_u64_to_u32(row_stride_bytes);
            let align_or = self.or_u32(stride_lo, dst_byte_offset);
            let is_aligned8 = self.cmp_u32(SimtCmp::Eq, self.and_u32(align_or, c7), zero);
            let both_cols_valid = self.cmp_u32(SimtCmp::Lt, col1, valid_n);
            let can_v2 = self.and_pred(is_aligned8, both_cols_valid);
            self.if_else(
                can_v2,
                |b| {
                    let col_bytes = b.mul_u32(col0, c4);
                    for (row_idx, &r) in [row0, row1].iter().enumerate() {
                        let p_m = b.cmp_u32(SimtCmp::Lt, r, valid_m);
                        let row_ptr = row_ptr_64(b, r);
                        let mut s = b.state.borrow_mut();
                        let g_reg = s.resolve_global_reg(row_ptr, col_bytes);
                        let r_lo = regs[row_idx * 2];
                        let r_hi = regs[row_idx * 2 + 1];
                        s.emit(&format!(
                            "@%p{} st.global.v2.f32 [%rd{}], {{%f{}, %f{}}};",
                            p_m.0, g_reg.0, r_lo.0, r_hi.0
                        ));
                    }
                    Ok(())
                },
                |b| {
                    let coords = [(row0, col0), (row0, col1), (row1, col0), (row1, col1)];
                    for (i, &(r, c)) in coords.iter().enumerate() {
                        let p_m = b.cmp_u32(SimtCmp::Lt, r, valid_m);
                        let p_n = b.cmp_u32(SimtCmp::Lt, c, valid_n);
                        let in_bounds = b.and_pred(p_m, p_n);
                        b.if_else(
                            in_bounds,
                            |b| {
                                let row_ptr = row_ptr_64(b, r);
                                let col_bytes = b.mul_u32(c, c4);
                                b.st_global_f32(row_ptr, col_bytes, regs[i]);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                    }
                    Ok(())
                },
            )?;
            return Ok(());
        }

        let coords = [(row0, col0), (row0, col1), (row1, col0), (row1, col1)];
        for (i, &(r, c)) in coords.iter().enumerate() {
            let p_m = self.cmp_u32(SimtCmp::Lt, r, valid_m);
            let p_n = self.cmp_u32(SimtCmp::Lt, c, valid_n);
            let in_bounds = self.and_pred(p_m, p_n);
            self.if_else(
                in_bounds,
                |b| {
                    let row_ptr = row_ptr_64(b, r);
                    let col_bytes = b.mul_u32(c, c4);
                    match acc {
                        PtxMmaAcc::F32x4 { regs, .. } => {
                            b.st_global_f32(row_ptr, col_bytes, regs[i])
                        }
                        PtxMmaAcc::F32x8 { .. } => {
                            return Err("mma_store_global_masked for sm_70 m8n8k4 F32x8 is not supported".to_string());
                        }
                        PtxMmaAcc::S32x4 { regs, .. } => {
                            let u = {
                                let mut s = b.state.borrow_mut();
                                let dst = s.fresh_u32();
                                s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, regs[i].0));
                                dst
                            };
                            b.st_global_u32(row_ptr, col_bytes, u);
                        }
                    }
                    Ok(())
                },
                |_| Ok(()),
            )?;
        }
        Ok(())
    }
}

/// Architectural SM register-file geometry shared across NVIDIA SM80–SM121.
const CUDA_MAX_REGS_PER_SM: u32 = 65_536;
const CUDA_SUBPARTITIONS_PER_SM: u32 = 4;
const CUDA_REGS_PER_SUBPARTITION: u32 = CUDA_MAX_REGS_PER_SM / CUDA_SUBPARTITIONS_PER_SM;
const CUDA_REG_ALLOC_GRANULARITY: u32 = 8;
const CUDA_WARP_SIZE: u32 = 32;

/// Cap any opportunistic `.minnctapersm` occupancy boost above
/// `required_min_ctas` by the kernel's exact backward-dataflow peak live
/// 32-bit register demand so `ptxas` is never forced to spill live registers
/// to local memory (`__local_depot`) to satisfy an opportunistic pre-codegen
/// occupancy boost, while NEVER silently lowering an explicit required floor
/// (`required_min_ctas`).
pub(crate) fn cap_min_ctas_per_sm_for_regs(
    body: &str,
    block_threads: u32,
    requested_min_ctas: u32,
    required_min_ctas: u32,
) -> u32 {
    let floor = required_min_ctas.max(1).min(requested_min_ctas);
    if requested_min_ctas <= floor || block_threads == 0 {
        return requested_min_ctas;
    }
    let peak_live_regs = estimate_ptx_peak_live_regs(body);
    let alloc_regs = peak_live_regs
        .max(CUDA_REG_ALLOC_GRANULARITY)
        .div_ceil(CUDA_REG_ALLOC_GRANULARITY)
        * CUDA_REG_ALLOC_GRANULARITY;
    let warps_per_cta = block_threads.div_ceil(CUDA_WARP_SIZE).max(1);
    let max_ctas_by_regs = if warps_per_cta >= CUDA_SUBPARTITIONS_PER_SM {
        let warps_per_subpart = warps_per_cta.div_ceil(CUDA_SUBPARTITIONS_PER_SM);
        let regs_per_cta_subpart = alloc_regs
            .saturating_mul(warps_per_subpart)
            .saturating_mul(CUDA_WARP_SIZE)
            .max(1);
        CUDA_REGS_PER_SUBPARTITION / regs_per_cta_subpart
    } else {
        let regs_per_cta = alloc_regs
            .saturating_mul(warps_per_cta)
            .saturating_mul(CUDA_WARP_SIZE)
            .max(1);
        CUDA_MAX_REGS_PER_SM / regs_per_cta
    };
    requested_min_ctas.min(max_ctas_by_regs.max(floor))
}

/// Exact backward-dataflow peak simultaneously-live 32-bit register count over
/// emitted PTX instructions (`%rd` = 2 regs, 32-bit/16-bit/8-bit scalar regs = 1 reg,
/// predicates `%p` and single-def immediate-constant `mov`s = 0 regs).
pub(crate) fn estimate_ptx_peak_live_regs(body: &str) -> u32 {
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum RegClass {
        U16,
        U32,
        S32,
        U64,
        F32,
        F16x2,
        BF16x2,
        B8,
    }

    impl RegClass {
        const fn width_32b(self) -> u32 {
            match self {
                Self::U64 => 2,
                _ => 1,
            }
        }
    }

    fn parse_reg_tokens(text: &str, out: &mut Vec<(RegClass, u32)>) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        while i < len {
            if bytes[i] == b'%' {
                let start = i + 1;
                let (cls, num_start) = if text[start..].starts_with("bf2_") {
                    (Some(RegClass::BF16x2), start + 4)
                } else if text[start..].starts_with("h2_") {
                    (Some(RegClass::F16x2), start + 3)
                } else if text[start..].starts_with("rd") {
                    (Some(RegClass::U64), start + 2)
                } else if text[start..].starts_with("rs") {
                    (Some(RegClass::S32), start + 2)
                } else if text[start..].starts_with("rh") {
                    (Some(RegClass::U16), start + 2)
                } else if text[start..].starts_with("rb") {
                    (Some(RegClass::B8), start + 2)
                } else if text[start..].starts_with('r') {
                    (Some(RegClass::U32), start + 1)
                } else if text[start..].starts_with('f') {
                    (Some(RegClass::F32), start + 1)
                } else {
                    (None, start)
                };
                if let Some(cls) = cls {
                    let mut end = num_start;
                    while end < len && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    if end > num_start {
                        if let Ok(id) = text[num_start..end].parse::<u32>() {
                            out.push((cls, id));
                        }
                        i = end;
                        continue;
                    }
                }
            }
            i += 1;
        }
    }

    fn split_first_top_level_comma(s: &str) -> Option<(&str, &str)> {
        let mut depth = 0u32;
        for (idx, ch) in s.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => return Some((&s[..idx], &s[idx + 1..])),
                _ => {}
            }
        }
        None
    }

    struct Inst {
        defs: Vec<usize>,
        uses: Vec<usize>,
        is_predicated: bool,
    }

    struct BasicBlock {
        insts: Vec<Inst>,
        succs: Vec<usize>,
        branch_target: Option<String>,
        falls_through: bool,
    }

    struct RegTable {
        map: HashMap<(RegClass, u32), usize>,
        widths: Vec<u32>,
        def_counts: Vec<u32>,
        imm_mov_flags: Vec<bool>,
        reg_only_use_flags: Vec<bool>,
    }

    impl RegTable {
        fn intern(&mut self, key: (RegClass, u32)) -> usize {
            if let Some(&idx) = self.map.get(&key) {
                return idx;
            }
            let idx = self.widths.len();
            self.map.insert(key, idx);
            self.widths.push(key.0.width_32b());
            self.def_counts.push(0);
            self.imm_mov_flags.push(false);
            self.reg_only_use_flags.push(false);
            idx
        }
    }

    let mut regs = RegTable {
        map: HashMap::new(),
        widths: Vec::new(),
        def_counts: Vec::new(),
        imm_mov_flags: Vec::new(),
        reg_only_use_flags: Vec::new(),
    };

    let mut label_to_bb: HashMap<String, usize> = HashMap::new();
    let mut blocks: Vec<BasicBlock> = vec![BasicBlock {
        insts: Vec::new(),
        succs: Vec::new(),
        branch_target: None,
        falls_through: true,
    }];
    let mut scratch_defs: Vec<(RegClass, u32)> = Vec::new();
    let mut scratch_uses: Vec<(RegClass, u32)> = Vec::new();

    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("//") || line == "{" || line == "}" {
            continue;
        }
        if let Some(label) = line.strip_suffix(':') {
            let label_name = label.trim().to_string();
            let cur_bb = blocks.len() - 1;
            if !blocks[cur_bb].insts.is_empty() || blocks[cur_bb].branch_target.is_some() {
                blocks.push(BasicBlock {
                    insts: Vec::new(),
                    succs: Vec::new(),
                    branch_target: None,
                    falls_through: true,
                });
            }
            let bb_idx = blocks.len() - 1;
            label_to_bb.insert(label_name, bb_idx);
            continue;
        }

        // Strip optional predicate guard (`@%p0` / `@!%p0`).
        let (is_predicated, rest) = if line.starts_with('@') {
            match line.split_once(char::is_whitespace) {
                Some((_, tail)) => (true, tail.trim_start()),
                None => continue,
            }
        } else {
            (false, line)
        };

        let rest_no_semi = rest.trim_end_matches(';').trim();
        if rest_no_semi.is_empty() {
            continue;
        }

        let (opcode, operands) = match rest_no_semi.split_once(char::is_whitespace) {
            Some((op, ops)) => (op, ops.trim()),
            None => (rest_no_semi, ""),
        };

        if opcode == "bra" || opcode.starts_with("bra.") {
            let target = operands.trim().to_string();
            let cur_bb = blocks.len() - 1;
            blocks[cur_bb].branch_target = Some(target);
            blocks[cur_bb].falls_through = is_predicated;
            blocks.push(BasicBlock {
                insts: Vec::new(),
                succs: Vec::new(),
                branch_target: None,
                falls_through: true,
            });
            continue;
        }
        if opcode == "ret" {
            let cur_bb = blocks.len() - 1;
            blocks[cur_bb].falls_through = false;
            blocks.push(BasicBlock {
                insts: Vec::new(),
                succs: Vec::new(),
                branch_target: None,
                falls_through: true,
            });
            continue;
        }

        scratch_defs.clear();
        scratch_uses.clear();
        let is_no_def = opcode.starts_with("st.")
            || opcode.starts_with("cp.async.")
            || opcode.starts_with("red.")
            || opcode.starts_with("bar.")
            || opcode.starts_with("barrier.")
            || opcode.starts_with("membar.")
            || opcode.starts_with("fence.")
            || opcode.starts_with("prefetch.")
            || opcode.starts_with("griddepcontrol.")
            || opcode.starts_with("setmaxnreg.")
            || operands.trim_start().starts_with('[');

        let has_reg_only_operands = opcode.starts_with("mma.")
            || opcode.starts_with("wgmma.")
            || opcode.starts_with("tcgen05.")
            || opcode.starts_with("fma.")
            || opcode.starts_with("shfl.")
            || opcode.starts_with("prmt.")
            || opcode.starts_with("dp4a.")
            || opcode.starts_with("ldmatrix.")
            || opcode.starts_with("stmatrix.")
            || opcode.starts_with("cp.async.")
            || opcode.starts_with("mbarrier.")
            || opcode.starts_with("st.")
            || opcode.starts_with("ld.")
            || opcode.starts_with("atom.")
            || opcode.starts_with("red.");

        let mut is_imm_mov = false;
        if is_no_def {
            parse_reg_tokens(operands, &mut scratch_uses);
        } else if let Some((dst_part, src_part)) = split_first_top_level_comma(operands) {
            parse_reg_tokens(dst_part, &mut scratch_defs);
            parse_reg_tokens(src_part, &mut scratch_uses);
            if !is_predicated
                && opcode.starts_with("mov.")
                && scratch_defs.len() == 1
                && scratch_uses.is_empty()
                && !src_part.contains('%')
                && !src_part.contains('[')
            {
                is_imm_mov = true;
            }
        } else {
            parse_reg_tokens(operands, &mut scratch_uses);
        }

        let mut defs = Vec::with_capacity(scratch_defs.len());
        for &r in &scratch_defs {
            let idx = regs.intern(r);
            regs.def_counts[idx] += 1;
            if is_imm_mov {
                regs.imm_mov_flags[idx] = true;
            }
            defs.push(idx);
        }
        let mut uses = Vec::with_capacity(scratch_uses.len());
        for &r in &scratch_uses {
            let idx = regs.intern(r);
            if has_reg_only_operands {
                regs.reg_only_use_flags[idx] = true;
            }
            uses.push(idx);
        }

        let cur_bb = blocks.len() - 1;
        blocks[cur_bb].insts.push(Inst {
            defs,
            uses,
            is_predicated,
        });
    }

    let num_regs = regs.widths.len();
    if num_regs == 0 {
        return 0;
    }

    // Fold single-def immediate-constant `mov`s to 0 physical register weight
    // only when not consumed by register-only operands (`fma`, `mma`, `shfl`,
    // memory addresses, etc.).
    let mut reg_widths = regs.widths;
    for idx in 0..num_regs {
        if regs.def_counts[idx] == 1
            && regs.imm_mov_flags[idx]
            && !regs.reg_only_use_flags[idx]
        {
            reg_widths[idx] = 0;
        }
    }

    // Wire CFG successor edges.
    let num_bbs = blocks.len();
    for b_idx in 0..num_bbs {
        if let Some(ref target) = blocks[b_idx].branch_target {
            if let Some(&t_bb) = label_to_bb.get(target) {
                blocks[b_idx].succs.push(t_bb);
            }
        }
        if blocks[b_idx].falls_through && b_idx + 1 < num_bbs {
            if !blocks[b_idx].succs.contains(&(b_idx + 1)) {
                blocks[b_idx].succs.push(b_idx + 1);
            }
        }
    }

    // Precompute per-BB `bb_use` and `bb_def` bitsets.
    let words = num_regs.div_ceil(64);
    let mut bb_use = vec![vec![0u64; words]; num_bbs];
    let mut bb_def = vec![vec![0u64; words]; num_bbs];
    for (b_idx, bb) in blocks.iter().enumerate() {
        for inst in &bb.insts {
            for &u in &inst.uses {
                if reg_widths[u] > 0 && (bb_def[b_idx][u / 64] & (1u64 << (u % 64))) == 0 {
                    bb_use[b_idx][u / 64] |= 1u64 << (u % 64);
                }
            }
            if !inst.is_predicated {
                for &d in &inst.defs {
                    if reg_widths[d] > 0 {
                        bb_def[b_idx][d / 64] |= 1u64 << (d % 64);
                    }
                }
            }
        }
    }

    // Standard backward dataflow fixed-point over basic blocks.
    let mut live_in = vec![vec![0u64; words]; num_bbs];
    let mut live_out = vec![vec![0u64; words]; num_bbs];
    let mut changed = true;
    while changed {
        changed = false;
        for b_idx in (0..num_bbs).rev() {
            for w in 0..words {
                let mut out_w = 0u64;
                for &s in &blocks[b_idx].succs {
                    out_w |= live_in[s][w];
                }
                live_out[b_idx][w] = out_w;
                let in_w = bb_use[b_idx][w] | (out_w & !bb_def[b_idx][w]);
                if in_w != live_in[b_idx][w] {
                    live_in[b_idx][w] = in_w;
                    changed = true;
                }
            }
        }
    }

    // Walk each basic block backward instruction-by-instruction to measure exact
    // peak simultaneously-live 32-bit register weight.
    let mut live = vec![0u64; words];
    let mut peak: u32 = 0;
    for (b_idx, bb) in blocks.iter().enumerate() {
        live.copy_from_slice(&live_out[b_idx]);
        let mut cur_weight: u32 = 0;
        for (w, &bits) in live.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                cur_weight += reg_widths[w * 64 + tz];
                m &= m - 1;
            }
        }
        if cur_weight > peak {
            peak = cur_weight;
        }
        for inst in bb.insts.iter().rev() {
            // Peak while `defs` are written (live_out U defs).
            let mut after_weight = cur_weight;
            for &d in &inst.defs {
                let w = reg_widths[d];
                if w > 0 && (live[d / 64] & (1u64 << (d % 64))) == 0 {
                    after_weight += w;
                }
            }
            if after_weight > peak {
                peak = after_weight;
            }
            // Remove unconditional `defs`, add `uses` -> live_before.
            // Predicated writes are conditional defs and do NOT kill the prior
            // value of `dst` on the false path.
            if !inst.is_predicated {
                for &d in &inst.defs {
                    let w = reg_widths[d];
                    let mask = 1u64 << (d % 64);
                    if w > 0 && (live[d / 64] & mask) != 0 {
                        live[d / 64] &= !mask;
                        cur_weight -= w;
                    }
                }
            }
            for &u in &inst.uses {
                let w = reg_widths[u];
                let mask = 1u64 << (u % 64);
                if w > 0 && (live[u / 64] & mask) == 0 {
                    live[u / 64] |= mask;
                    cur_weight += w;
                }
            }
            if cur_weight > peak {
                peak = cur_weight;
            }
        }
    }
    peak
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_schedule::AccessMode;

    #[test]
    fn ptx_access_mode_emits_evict_last_for_retain_hint_and_evict_first_for_streaming() {
        let retain_emitter = PtxEmitter::new(PtxArch::Sm120, "test_retain", DirectLaunchAbi::new(2, 0));
        let ptr = retain_emitter.load_buf_base(0);
        let zero = retain_emitter.const_u32(0);
        let v = retain_emitter.ld_global_v4_u32_with_mode(
            Window16B::verified(ptr, zero, "ptx_test"),
            AccessMode::RetainHint,
        );
        let s = retain_emitter.ld_global_u32_with_mode(
            ptr,
            retain_emitter.const_u32(16),
            AccessMode::RetainHint,
        );
        let sum = retain_emitter.add_u32(v[0], s);
        retain_emitter.st_global_u32(retain_emitter.load_buf_base(1), zero, sum);
        let retain_ptx = retain_emitter.finish();
        assert!(
            retain_ptx.contains("createpolicy.fractional.L2::evict_last.b64"),
            "RetainHint must emit L2::evict_last policy:\n{retain_ptx}"
        );
        assert!(
            retain_ptx.contains("ld.global.nc.L2::cache_hint.v4.u32"),
            "RetainHint v4 load must use L2::cache_hint:\n{retain_ptx}"
        );
        assert!(
            !retain_ptx.contains("L2::evict_first"),
            "RetainHint kernel must not emit L2::evict_first:\n{retain_ptx}"
        );

        let stream_emitter = PtxEmitter::new(PtxArch::Sm120, "test_stream", DirectLaunchAbi::new(2, 0));
        let ptr = stream_emitter.load_buf_base(0);
        let zero = stream_emitter.const_u32(0);
        let v = stream_emitter.ld_global_v4_u32_with_mode(
            Window16B::verified(ptr, zero, "ptx_test"),
            AccessMode::Streaming,
        );
        stream_emitter.st_global_u32(stream_emitter.load_buf_base(1), zero, v[0]);
        let stream_ptx = stream_emitter.finish();
        assert!(
            stream_ptx.contains("createpolicy.fractional.L2::evict_first.b64"),
            "Streaming must emit L2::evict_first policy:\n{stream_ptx}"
        );
        assert!(
            !stream_ptx.contains("L2::evict_last"),
            "Streaming kernel must not emit L2::evict_last:\n{stream_ptx}"
        );

        let default_emitter = PtxEmitter::new(PtxArch::Sm120, "test_default", DirectLaunchAbi::new(2, 0));
        let ptr = default_emitter.load_buf_base(0);
        let zero = default_emitter.const_u32(0);
        let v = default_emitter.ld_global_v4_u32_with_mode(
            Window16B::verified(ptr, zero, "ptx_test"),
            AccessMode::Default,
        );
        default_emitter.st_global_u32(default_emitter.load_buf_base(1), zero, v[0]);
        let default_ptx = default_emitter.finish();
        assert!(
            !default_ptx.contains("L2::evict_first") && !default_ptx.contains("L2::evict_last"),
            "Default access mode must not emit L2 eviction policy:\n{default_ptx}"
        );
    }

    #[test]
    fn finish_module_emits_typed_signature_matching_direct_launch_ptx_and_dynamic_smem() {
        let emitter = PtxEmitter::new(
            PtxArch::Sm120,
            "direct_launch_typed_abi",
            DirectLaunchAbi::new(3, 4),
        );
        let b2 = emitter.load_buf_base(2);
        let _u32_p = emitter.load_param_u32(0);
        let _tma = emitter.load_tma_desc(1).expect("SM120 TMA desc");
        let b0 = emitter.load_buf_base(0);
        let _f32_p = emitter.load_param_f32(1);
        let _u64_p = emitter.load_param_u64(3);
        let _smem = emitter.shared_alloc("big_arena", 128, 65_536);
        let z = emitter.const_u32(0);
        let v = emitter.ld_global_f32(b2, z);
        emitter.st_global_f32(b0, z, v);

        let module = emitter.finish_module();
        assert_eq!(module.signature, emitter.signature());
        assert_eq!(module.signature.entry_name, "direct_launch_typed_abi");
        assert_eq!(module.signature.dynamic_smem_bytes, 65_536);
        assert_eq!(
            module.signature.params,
            vec![
                PtxParam::Buf(0),
                PtxParam::Buf(1),
                PtxParam::Buf(2),
                PtxParam::RuntimeWords { bytes: 32 },
                PtxParam::RuntimeScalarResults,
                PtxParam::TensorMap(1),
            ]
        );
        let expected_header = concat!(
            ".visible .entry direct_launch_typed_abi(\n",
            "    .param .u64 buf_0,\n",
            "    .param .u64 buf_1,\n",
            "    .param .u64 buf_2,\n",
            "    .param .align 8 .b8 seismic_words[32],\n",
            "    .param .u64 seismic_scalar_results,\n",
            "    .param .align 64 .b8 tma_desc_1[128]\n",
            ")\n",
        );
        assert!(
            module.ptx.contains(expected_header),
            "expected header:\n{expected_header}\ngot:\n{}",
            module.ptx
        );
        assert!(
            module
                .ptx
                .contains(".extern .shared .align 128 .b8 __seismic_dyn_smem[];"),
            "expected dynamic shared arena:\n{}",
            module.ptx
        );
        assert!(
            !module.ptx.contains("// seismic:dynamic_smem_bytes="),
            "comment smuggling must be removed:\n{}",
            module.ptx
        );
    }

    #[test]
    fn runtime_direct_launch_unblocks_tma_tensor_maps_with_typed_signature() {
        let abi = DirectLaunchAbi {
            buffer_count: 2,
            word_count: 3,
        };
        let emitter = PtxEmitter::new(PtxArch::Sm120, "runtime_tma_ws", abi);
        let _b0 = emitter.load_buf_base(0);
        let _w0 = emitter.load_param_u32(0);
        let tma0 = emitter
            .load_tma_desc(0)
            .expect("RuntimeDirectLaunch must support TMA desc 0 on SM120");
        let tma2 = emitter
            .load_tma_desc(2)
            .expect("RuntimeDirectLaunch must support TMA desc 2 on SM120");
        // Duplicate load must deduplicate in the emitted signature.
        let _tma0_again = emitter
            .load_tma_desc(0)
            .expect("duplicate TMA desc 0 load");
        let smem = emitter.shared_alloc("tma_tile", 128, 1024);
        let mbar = emitter.shared_alloc("mbar", 8, 8);
        let z = emitter.const_u32(0);
        let pred = emitter.const_pred(true);
        emitter
            .cp_async_bulk_tensor_2d(smem, tma0, z, z, mbar, pred)
            .expect("emit TMA 2D load for desc 0");
        emitter
            .cp_async_bulk_tensor_2d(smem, tma2, z, z, mbar, pred)
            .expect("emit TMA 2D load for desc 2");

        let module = emitter.finish_module();
        assert_eq!(module.signature.entry_name, "runtime_tma_ws");
        assert_eq!(module.signature.dynamic_smem_bytes, 0);
        assert_eq!(
            module.signature.params,
            vec![
                PtxParam::Buf(0),
                PtxParam::Buf(1),
                PtxParam::RuntimeWords { bytes: 24 },
                PtxParam::RuntimeScalarResults,
                PtxParam::TensorMap(0),
                PtxParam::TensorMap(2),
            ]
        );
        let expected_header = concat!(
            ".visible .entry runtime_tma_ws(\n",
            "    .param .u64 buf_0,\n",
            "    .param .u64 buf_1,\n",
            "    .param .align 8 .b8 seismic_words[24],\n",
            "    .param .u64 seismic_scalar_results,\n",
            "    .param .align 64 .b8 tma_desc_0[128],\n",
            "    .param .align 64 .b8 tma_desc_2[128]\n",
            ")\n",
        );
        assert!(
            module.ptx.contains(expected_header),
            "expected RuntimeDirectLaunch TMA header:\n{expected_header}\ngot:\n{}",
            module.ptx
        );
        assert!(module.ptx.contains("mov.u64 %rd1, tma_desc_0;"));
        assert!(module.ptx.contains(&format!("cvta.param.u64 %rd{}, %rd1;", tma0.0)));
        assert!(module.ptx.contains("mov.u64 %rd3, tma_desc_2;"));
        assert!(module.ptx.contains(&format!("cvta.param.u64 %rd{}, %rd3;", tma2.0)));

        // Non-Blackwell targets must still fail closed on TMA descriptors.
        let sm86 = PtxEmitter::new(PtxArch::Sm86, "runtime_tma_sm86_fail", abi);
        assert!(
            sm86.load_tma_desc(0).is_err(),
            "SM86 RuntimeDirectLaunch must still fail closed on TMA descriptors"
        );
    }

    #[test]
    fn ptx_shifts_mask_count_mod_32_and_trig_uses_cody_waite_reduction() {
        let emitter = PtxEmitter::new(
            PtxArch::Sm120,
            "ptx_shift_and_trig",
            DirectLaunchAbi::new(1, 3),
        );
        let a = emitter.load_param_u32(0);
        let sh = emitter.load_param_u32(1);
        let l = emitter.shl_u32(a, sh);
        let r = emitter.shr_u32(l, sh);
        let x = emitter.load_param_f32(2);
        let s = emitter.sin_f32(x);
        let c = emitter.cos_f32(x);
        let sum = emitter.add_f32(s, c);
        let out = emitter.load_buf_base(0);
        let z = emitter.const_u32(0);
        emitter.st_global_u32(out, z, r);
        emitter.st_global_f32(out, z, sum);

        let ptx = emitter.try_finish().expect("valid PTX");
        assert!(
            ptx.matches("and.b32 ").count() >= 2 && ptx.contains(", 31;"),
            "PTX shl_u32/shr_u32 must mask shift count with `& 31`:\n{ptx}"
        );
        assert!(
            ptx.matches("cvt.rni.f32.f32").count() == 2
                && ptx.matches("fma.rn.f32").count() == 4
                && ptx.contains("sin.approx.f32")
                && ptx.contains("cos.approx.f32"),
            "PTX sin_f32/cos_f32 must emit Cody-Waite 2*pi reduction before sin/cos.approx.f32:\n{ptx}"
        );

        // Verify Cody-Waite reduction accuracy at 128K RoPE position.
        const INV_TWO_PI: f32 = (1.0_f64 / std::f64::consts::TAU) as f32;
        const TWO_PI_HI: f32 = std::f64::consts::TAU as f32;
        const TWO_PI_LO: f32 = (std::f64::consts::TAU - (TWO_PI_HI as f64)) as f32;
        for &pos in &[0.0_f32, 32768.0, 131072.0, -131072.5] {
            let k = (pos * INV_TWO_PI).round_ties_even();
            let r1 = k.mul_add(-TWO_PI_HI, pos);
            let red = k.mul_add(-TWO_PI_LO, r1);
            let ref_sin = (pos as f64).sin() as f32;
            let ref_cos = (pos as f64).cos() as f32;
            assert!(
                (red.sin() - ref_sin).abs() < 1e-5,
                "sin({pos}) drift: reduced={} vs ref={}",
                red.sin(),
                ref_sin
            );
            assert!(
                (red.cos() - ref_cos).abs() < 1e-5,
                "cos({pos}) drift: reduced={} vs ref={}",
                red.cos(),
                ref_cos
            );
        }
    }

    #[test]
    fn try_finish_fails_closed_when_param_space_exceeds_4096_bytes() {
        // DirectLaunchAbi(0, 0) has RuntimeWords(8) + RuntimeScalarResults(8) = 16 B,
        // aligned up to 64 B for TensorMap(align 64).
        // 31 TensorMap params: 64 + 31 * 128 = 4032 B (<= 4096 B: must succeed).
        let ok_emitter = PtxEmitter::new(
            PtxArch::Sm120,
            "param_limit_ok_tma",
            DirectLaunchAbi::new(0, 0),
        );
        for ord in 0..31 {
            ok_emitter.load_tma_desc(ord).expect("SM120 TMA desc");
        }
        let ok_mod = ok_emitter
            .try_finish_module()
            .expect("31 TensorMaps == 4032 bytes must succeed");
        assert_eq!(ok_mod.signature.total_param_bytes(), 4032);

        // 32 TensorMap params: 64 + 32 * 128 = 4160 B (> 4096 B: must fail closed).
        let over_tma = PtxEmitter::new(
            PtxArch::Sm120,
            "param_limit_over_tma",
            DirectLaunchAbi::new(0, 0),
        );
        for ord in 0..32 {
            over_tma.load_tma_desc(ord).expect("SM120 TMA desc");
        }
        let err = over_tma
            .try_finish_module()
            .expect_err("32 TensorMaps == 4160 bytes must fail closed");
        assert!(
            err.contains("4096") && err.contains("4160"),
            "unexpected error message: {err}"
        );

        // DirectLaunchAbi with 513 words (4104 B) + bufs + scalar_results > 4096 B.
        let over_rt = PtxEmitter::new(
            PtxArch::Sm120,
            "param_limit_over_runtime_words",
            DirectLaunchAbi {
                buffer_count: 1,
                word_count: 513,
            },
        );
        let err = over_rt
            .try_finish()
            .expect_err("DirectLaunchAbi > 4096 B must fail closed");
        assert!(err.contains("4096"), "unexpected error message: {err}");
    }

    #[test]
    fn ptx_native_f16x2_unpack_ieee_cmp_and_sat_cvt() {
        let emitter = PtxEmitter::new(
            PtxArch::Sm120,
            "native_float_ops",
            DirectLaunchAbi::new(0, 0),
        );
        let packed = emitter.const_u32(0x3C00_3800);
        let [lo, hi] = emitter.unpack_f16x2_to_f32(packed);
        let p_eq = emitter.cmp_f32_ieee(SimtCmp::Eq, lo, hi).unwrap();
        let p_ne = emitter.cmp_f32_ieee(SimtCmp::Ne, lo, hi).unwrap();
        let p_lt = emitter.cmp_f32_ieee(SimtCmp::Lt, lo, hi).unwrap();
        let _ = emitter.and_pred(emitter.and_pred(p_eq, p_ne), p_lt);
        let _ = emitter.cvt_f32_to_u32_rz_sat(lo).unwrap();
        let _ = emitter.cvt_f32_to_s32_rz_sat(hi).unwrap();
        let ptx = emitter.finish();
        assert!(ptx.contains("mov.b32 {%rh0, %rh1}, %r0;"), "missing packed f16x2 unpack:\n{ptx}");
        assert!(ptx.contains("setp.eq.f32"), "missing setp.eq.f32:\n{ptx}");
        assert!(ptx.contains("setp.neu.f32"), "missing unordered setp.neu.f32:\n{ptx}");
        assert!(ptx.contains("setp.lt.f32"), "missing setp.lt.f32:\n{ptx}");
        assert!(ptx.contains("cvt.rzi.u32.f32"), "missing cvt.rzi.u32.f32:\n{ptx}");
        assert!(ptx.contains("cvt.rzi.s32.f32"), "missing cvt.rzi.s32.f32:\n{ptx}");
        assert!(ptx.contains("setp.num.f32"), "missing NaN guard setp.num.f32:\n{ptx}");
    }

    #[test]
    fn ptx_barrier_explicit_and_per_storage_coherence() {
        let e = PtxEmitter::new(
            PtxArch::Sm120,
            "ptx_barrier_and_coherence",
            DirectLaunchAbi::new(2, 0),
        );
        e.set_buffer_coherence(0, StorageCoherence::Awaited);
        e.set_buffer_coherence(1, StorageCoherence::DeviceLocal);

        let awaited_buf = e.load_buf_base(0);
        let weights_buf = e.load_buf_base(1);
        let z = e.const_u32(0);
        let _a = e.ld_global_v4_u32(Window16B::verified(awaited_buf, z, "ptx_test"), true);
        let _w = e.ld_global_v4_u32(Window16B::verified(weights_buf, z, "ptx_test"), true);

        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Device,
            MemOrder::AcqRel,
            MemDomain::Device,
        );
        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::System,
            MemOrder::AcqRel,
            MemDomain::SharedAndDevice,
        );
        e.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );

        let ptx = e.finish();
        // Awaited buf 0 suppresses .nc read-only cache hint; DeviceLocal buf 1 keeps .nc streaming hint.
        assert!(
            ptx.contains("ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd0];"),
            "Awaited buffer must not emit .nc streaming load:\n{ptx}"
        );
        assert!(
            ptx.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32"),
            "DeviceLocal buffer must keep .nc streaming load:\n{ptx}"
        );
        assert!(ptx.contains("membar.gl;\n    bar.sync 0;"), "{ptx}");
        assert!(ptx.contains("membar.sys;\n    bar.sync 0;"), "{ptx}");
        assert!(ptx.contains("bar.warp.sync 0xffffffff;"), "{ptx}");
    }

    #[test]
    fn ptx_mark_ptr_system_coherent_suppresses_nc_on_indirect_record_port_pointer() {
        let e = PtxEmitter::new(
            PtxArch::Sm120,
            "ptx_indirect_coherent_ptr",
            DirectLaunchAbi::new(1, 1),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let rec_ptr = e.load_param_u64(0);
        let dev_ptr = e.load_buf_base(0);
        assert!(!e.is_base_system_coherent(rec_ptr));
        assert!(!e.is_base_system_coherent(dev_ptr));

        e.mark_ptr_system_coherent(rec_ptr);
        assert!(e.is_base_system_coherent(rec_ptr));

        // Rebase and select/carry through alloc_u64 + assign_u64.
        let off = e.const_u64(64);
        let rebased = e.add_base_u64(rec_ptr, off);
        assert!(e.is_base_system_coherent(rebased));

        let cell = e.alloc_u64(e.const_u64(0));
        assert!(!e.is_base_system_coherent(cell));
        e.assign_u64(cell, rebased);
        assert!(e.is_base_system_coherent(cell));

        let z = e.const_u32(0);
        let _r = e.ld_global_v4_u32(Window16B::verified(cell, z, "ptx_test"), true);
        let _d = e.ld_global_v4_u32(Window16B::verified(dev_ptr, z, "ptx_test"), true);

        let ptx = e.finish();
        // Indirect coherent pointer must NOT use `.nc` or `.nc.L1::no_allocate`.
        assert!(
            ptx.contains(&format!("ld.global.v4.u32 {{%r1, %r2, %r3, %r4}}, [%rd{}];", cell.0)),
            "mark_ptr_system_coherent indirect pointer must suppress .nc streaming load:\n{ptx}"
        );
        // DeviceLocal buffer must still keep `.nc.L1::no_allocate`.
        assert!(
            ptx.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32"),
            "DeviceLocal buffer must keep .nc streaming load:\n{ptx}"
        );
    }

    #[test]
    fn set_exact_math_uses_rn_rsqrt_and_non_ftz_exp2() {
        let emit_with = |exact: bool| -> String {
            let e = PtxEmitter::new(PtxTarget::SM120, "exact_math_ptx", DirectLaunchAbi::new(1, 0));
            e.set_kernel_meta(KernelMeta {
                block_threads: 128,
                min_ctas_per_sm: 1,
                required_min_ctas_per_sm: 1,
                required_subgroup_size: None,
                max_smem_bytes: 0,
                pdl_policy: crate::PdlPolicy::disabled(),
            });
            e.set_exact_math(exact);
            let out = e.load_buf_base(0);
            let x = e.const_f32(1.5);
            let e1 = e.exp2_f32(x);
            let e2 = e.exp2_f32(e1);
            let r = e.rsqrt_f32(e2);
            e.st_global_f32(out, e.const_u32(0), r);
            e.finish()
        };

        let fast = emit_with(false);
        assert!(
            fast.contains("ex2.approx.f32"),
            "Standard SM120 mode should emit ex2.approx.f32:\n{fast}"
        );
        assert!(
            fast.contains("rsqrt.approx.f32"),
            "Standard mode should emit rsqrt.approx.f32:\n{fast}"
        );

        let exact = emit_with(true);
        assert!(
            exact.contains("ex2.approx.f32"),
            "Exact mode should emit non-ftz ex2.approx.f32:\n{exact}"
        );
        assert!(
            !exact.contains("rsqrt.approx.f32"),
            "Exact mode must NOT emit rsqrt.approx.f32:\n{exact}"
        );
        assert!(
            exact.contains("sqrt.rn.f32") && exact.contains("rcp.rn.f32"),
            "Exact mode must emit IEEE sqrt.rn.f32 + rcp.rn.f32 for rsqrt:\n{exact}"
        );
    }

    #[test]
    fn exact_exp_f32_uses_cody_waite_and_distinguishes_adjacent_inputs() {
        let emit_exp = |exact: bool| -> String {
            let e = PtxEmitter::new(PtxTarget::SM120, "exact_exp_ptx", DirectLaunchAbi::new(1, 0));
            e.set_exact_math(exact);
            let out = e.load_buf_base(0);
            let x = e.ld_global_f32(out, e.const_u32(0));
            let y = e.exp_f32(x);
            e.st_global_f32(out, e.const_u32(0), y);
            e.finish()
        };

        let fast = emit_exp(false);
        assert!(
            fast.contains("ex2.approx.f32"),
            "Standard mode should use fast ex2.approx.f32:\n{fast}"
        );

        let exact = emit_exp(true);
        assert!(
            !exact.contains("ex2.approx"),
            "Exact mode exp_f32 must NOT collapse via x * LOG2_E -> ex2.approx:\n{exact}"
        );
        assert!(
            exact.contains("0f3F317200")
                && exact.contains("0f35BFBE8E")
                && exact.contains("0f3E2AAA8F")
                && exact.contains("0fBB355215")
                && exact.contains("0f7FC00000")
                && exact.contains("div.rn.f32")
                && !exact.contains("fma.rn.f32"),
            "Exact mode exp_f32 must emit the exact Sun/FreeBSD language recipe (no FMA, canonical qNaN):\n{exact}"
        );

        // Verify the exact language recipe evaluated with identical IEEE-754 f32 ops
        // matches source bit-for-bit on `-0.3f`, adjacent `0x42480002` vs `0x42480003`,
        // and canonicalizes NaN payloads (`0x7fc00001 -> 0x7fc00000`).
        let eval_exact_ptx_exp = |bits: u32| -> u32 {
            let x = f32::from_bits(bits);
            let abs_bits = bits & 0x7FFF_FFFF;
            let negative = (bits & 0x8000_0000) != 0;
            let nan = abs_bits > 0x7F80_0000;
            let overflow = !negative && abs_bits >= 0x42B1_7218;
            let underflow = negative && abs_bits > 0x42CF_F1B5;
            let reduces = abs_bits > 0x3EB1_7218;
            let medium = abs_bits < 0x3F85_1592;
            let tiny = abs_bits < 0x3900_0000;

            let medium_hi = x - f32::from_bits(if negative { 0xBF31_7200 } else { 0x3F31_7200 });
            let medium_lo = f32::from_bits(if negative { 0xB5BF_BE8E } else { 0x35BF_BE8E });
            let medium_k = if negative { -1i32 } else { 1i32 };

            let half = f32::from_bits(if negative { 0xBF00_0000 } else { 0x3F00_0000 });
            let large_k_arg = f32::from_bits(0x3FB8_AA3B) * x + half;
            let large_k = if large_k_arg.is_nan() {
                0i32
            } else {
                large_k_arg as i32
            };
            let large_kf = large_k as f32;
            let large_hi = x - large_kf * f32::from_bits(0x3F31_7200);
            let large_lo = large_kf * f32::from_bits(0x35BF_BE8E);

            let hi = if medium { medium_hi } else { large_hi };
            let lo = if medium { medium_lo } else { large_lo };
            let k = if reduces {
                if medium { medium_k } else { large_k }
            } else {
                0
            };
            let r = if reduces { hi - lo } else { x };

            let one = 1.0f32;
            let two = 2.0f32;
            let t = r * r;
            let c = r - t * (f32::from_bits(0x3E2A_AA8F) + t * f32::from_bits(0xBB35_5215));
            let rc = r * c;
            let unreduced = one - ((rc / (c - two)) - r);
            let y = one - ((lo - (rc / (two - c))) - hi);

            let deep = k < -125;
            let field = k + if deep { 227 } else { 127 };
            let twopk = f32::from_bits((field as u32) << 23);
            let mut scaled = y * twopk;
            if deep {
                scaled *= f32::from_bits(0x0D80_0000);
            }
            if k == 128 {
                scaled = (y * two) * f32::from_bits(0x7F00_0000);
            }
            let mut ordinary = if k == 0 { unreduced } else { scaled };
            if tiny {
                ordinary = one + x;
            }
            if overflow {
                ordinary = f32::from_bits(0x7F80_0000);
            }
            if underflow {
                ordinary = 0.0f32;
            }
            if nan {
                0x7FC0_0000
            } else {
                ordinary.to_bits()
            }
        };
        assert_eq!(
            eval_exact_ptx_exp((-0.3f32).to_bits()),
            0x3f3d_a643,
            "exp(-0.3f) must match language source bit-for-bit (0x3f3da643)"
        );
        let out_a = eval_exact_ptx_exp(0x4248_0002);
        let out_b = eval_exact_ptx_exp(0x4248_0003);
        assert_eq!(out_a, 0x638c_8865, "0x42480002 must yield 0x638c8865");
        assert_eq!(out_b, 0x638c_8888, "0x42480003 must yield 0x638c8888");
        assert_ne!(out_a, out_b);
        assert_eq!(
            eval_exact_ptx_exp(0x7fc0_0001),
            0x7fc0_0000,
            "NaN payload 0x7fc00001 must canonicalize to 0x7fc00000"
        );
    }

    #[test]
    fn ptx_constant_shift_folding_and_native_signed_atomics() {
        let e = PtxEmitter::new(
            PtxTarget::from_sm_code(120),
            "shift_and_atom_s32",
            DirectLaunchAbi::new(1, 0),
        );
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        let x = e.ld_global_u32(base, z, false);
        let c4 = e.const_u32(4);
        let c35 = e.const_u32(35); // folds mod 32 -> 3
        let shl = e.shl_u32(x, c4);
        let shr = e.shr_u32(shl, c35);
        let ash = e.shr_i32(shr, c4);
        let dyn_sh = e.tid_x();
        let dyn_res = e.shr_u32(ash, dyn_sh);
        let max_old = e
            .atomic_rmw_u32(
                AtomicRmw::MaxS32,
                MemScope::Device,
                base,
                z,
                dyn_res,
                None,
            )
            .expect("MaxS32");
        let min_old = e
            .atomic_rmw_u32(
                AtomicRmw::MinS32,
                MemScope::Device,
                base,
                e.const_u32(4),
                max_old,
                None,
            )
            .expect("MinS32");
        e.st_global_u32(base, e.const_u32(8), min_old);
        let ptx = e.finish();

        // Constant shifts emit immediate shift amounts with zero `and.b32 ..., 31`.
        assert!(ptx.contains("shl.b32 %r"), "missing shl.b32:\n{ptx}");
        assert!(ptx.contains(", 4;"), "expected immediate shift 4:\n{ptx}");
        assert!(
            ptx.contains("shr.u32 %r") && ptx.contains(", 3;"),
            "expected shift 35 folded to immediate 3:\n{ptx}"
        );
        assert!(
            ptx.contains("shr.s32 %r") && ptx.contains(", 4;"),
            "expected shr.s32 immediate 4:\n{ptx}"
        );
        // Only the 1 dynamic shift should emit `and.b32 ..., 31;`.
        assert_eq!(
            ptx.matches(", 31;").count(),
            1,
            "expected exactly 1 dynamic shift mask:\n{ptx}"
        );
        // Native signed atomics instead of CAS retry loop.
        assert!(
            ptx.contains("atom.global.gpu.max.s32 "),
            "expected native atom.global.gpu.max.s32:\n{ptx}"
        );
        assert!(
            ptx.contains("atom.global.gpu.min.s32 "),
            "expected native atom.global.gpu.min.s32:\n{ptx}"
        );
        assert!(
            !ptx.contains("cas.b32"),
            "MaxS32/MinS32 must not emit CAS retry loop:\n{ptx}"
        );
    }

    #[test]
    fn ptx_pdl_emits_programmatic_symbol_and_griddepcontrol_on_hopper_and_blackwell() {
        let emit_for = |target: PtxTarget, pdl_policy: crate::PdlPolicy| -> String {
            let e = PtxEmitter::new(target, "pdl_kernel", DirectLaunchAbi::new(1, 0));
            e.set_kernel_meta(KernelMeta {
                block_threads: 128,
                min_ctas_per_sm: 1,
                required_min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
                max_smem_bytes: 0,
                pdl_policy,
                });
            let base = e.load_buf_base(0);
            e.st_global_u32(base, e.const_u32(0), e.const_u32(1));
            e.finish()
        };

        let sym = ".visible .global .align 4 .u32 seismic_programmatic_dependency = 1;";

        for target in [PtxTarget::new(9, 0), PtxTarget::SM120] {
            let ptx = emit_for(target, crate::PdlPolicy::for_waves(1));
            assert_eq!(
                ptx.matches(sym).count(),
                1,
                "expected exactly one programmatic symbol on {:?}:\n{ptx}",
                target
            );
            let sym_pos = ptx.find(sym).expect("programmatic symbol present");
            let entry_pos = ptx.find(".visible .entry").expect("entry present");
            assert!(
                sym_pos < entry_pos,
                "programmatic symbol must be emitted at module scope before .visible .entry:\n{ptx}"
            );
            assert!(
                ptx.contains("griddepcontrol.wait;"),
                "expected griddepcontrol.wait on {:?}:\n{ptx}",
                target
            );
            assert!(
                ptx.contains("griddepcontrol.launch_dependents;"),
                "expected griddepcontrol.launch_dependents on {:?}:\n{ptx}",
                target
            );
        }

        // Disabled policy or multi-wave policy must emit neither symbol nor instructions.
        for policy in [crate::PdlPolicy::disabled(), crate::PdlPolicy::for_waves(2)] {
            let ptx = emit_for(PtxTarget::SM120, policy);
            assert!(
                !ptx.contains("seismic_programmatic_dependency"),
                "PDL symbol must not be emitted for {:?}:\n{ptx}",
                policy
            );
            assert!(
                !ptx.contains("griddepcontrol"),
                "griddepcontrol must not be emitted for {:?}:\n{ptx}",
                policy
            );
        }

        // Pre-Hopper (sm_89) must emit neither symbol nor instructions even with waves=1.
        let ptx_sm89 = emit_for(PtxTarget::from_sm_code(89), crate::PdlPolicy::for_waves(1));
        assert!(
            !ptx_sm89.contains("seismic_programmatic_dependency"),
            "sm_89 must not emit PDL symbol:\n{ptx_sm89}"
        );
        assert!(
            !ptx_sm89.contains("griddepcontrol"),
            "sm_89 must not emit griddepcontrol:\n{ptx_sm89}"
        );
    }

    #[test]
    fn ptx_mma_fold_s32_to_f32_folds_in_registers_without_smem_or_barriers() {
        let e = PtxEmitter::new(PtxTarget::SM120, "test_fold_s32", DirectLaunchAbi::new(1, 0));
        let s32_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let f32_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let acc_s32 = e.mma_zero(s32_spec).expect("s32 zero");
        let acc_f32 = e.mma_zero(f32_spec).expect("f32 zero");
        let a_frag = e
            .mma_pack_fragment(
                MmaFragRole::A,
                MmaElem::S8,
                &[e.const_u32(1), e.const_u32(2), e.const_u32(3), e.const_u32(4)],
            )
            .expect("pack A");
        let b_frag = e
            .mma_pack_fragment(
                MmaFragRole::B,
                MmaElem::S8,
                &[e.const_u32(5), e.const_u32(6)],
            )
            .expect("pack B");
        let mut acc_s32 = e
            .mma_step(
                s32_spec,
                &MmaOperand::OpaqueFragment(a_frag),
                &MmaOperand::OpaqueFragment(b_frag),
                acc_s32,
                None,
            )
            .expect("s8 mma_step");
        let mut acc_f32 = acc_f32;
        e.mma_fold_s32_to_f32(
            s32_spec,
            f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::Uniform {
                scale_a: e.const_f32(0.25),
                scale_b: e.const_f32(0.5),
                bias: Some(e.const_f32(-0.125)),
            },
        )
        .expect("mma_fold_s32_to_f32");
        assert!(matches!(acc_f32, PtxMmaAcc::F32x4 { .. }));
        assert!(matches!(acc_s32, PtxMmaAcc::S32x4 { .. }));
        let dst = e.load_buf_base(0);
        e.mma_store_global_masked(
            f32_spec,
            &acc_f32,
            dst,
            e.const_u32(0),
            e.const_u64(32),
            e.const_u32(16),
            e.const_u32(8),
        )
        .expect("store f32");
        let ptx = e.finish();
        assert!(
            ptx.contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"),
            "expected S8 MMA instruction:\n{ptx}"
        );
        assert!(
            ptx.contains("cvt.rn.f32.s32"),
            "expected in-register s32->f32 conversion:\n{ptx}"
        );
        assert!(
            ptx.contains("fma.rn.f32"),
            "expected in-register FMA fold:\n{ptx}"
        );
        assert!(
            !ptx.contains("st.shared") && !ptx.contains("ld.shared") && !ptx.contains("bar.sync"),
            "mma_fold_s32_to_f32 must emit 0 SMEM ops and 0 barriers:\n{ptx}"
        );
    }

    #[test]
    fn ptx_mma_fold_s32_to_f32_fragment_2x2_applies_distinct_row_col_scales() {
        // Astra mcsgv5 (1): PTX m16n8k32 holds 2 distinct A rows (r0, r1) x 2 distinct B cols
        // (c0, c1). With a_scales = [1, 2] and b_scales = [1, 3], the 4 accumulator registers
        // MUST receive 4 distinct outer-product scales [1*1=1, 1*3=3, 2*1=2, 2*3=6].
        let e = PtxEmitter::new(PtxTarget::SM120, "test_fold_2x2", DirectLaunchAbi::new(1, 0));
        let s32_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let f32_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let mut acc_s32 = e.mma_zero(s32_spec).expect("s32 zero");
        let mut acc_f32 = e.mma_zero(f32_spec).expect("f32 zero");
        let a0 = e.const_f32(1.0);
        let a1 = e.const_f32(2.0);
        let b0 = e.const_f32(1.0);
        let b1 = e.const_f32(3.0);
        e.mma_fold_s32_to_f32(
            s32_spec,
            f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::Fragment2x2 {
                a_scales: [a0, a1],
                b_scales: [b0, b1],
                biases: None,
            },
        )
        .expect("Fragment2x2 fold");
        let ptx = e.finish();
        // Verify all 4 distinct outer-product muls (a0*b0, a0*b1, a1*b0, a1*b1) are emitted,
        // and each of the 4 fma.rn.f32 instructions uses its own distinct scale register.
        let mul_lines: Vec<&str> = ptx.lines().filter(|l| l.contains("mul.rn.f32")).collect();
        assert_eq!(
            mul_lines.len(),
            4,
            "expected 4 distinct outer-product scale muls for [1,2] x [1,3] -> [1,3,2,6]:\n{ptx}"
        );
        assert!(
            mul_lines[0].contains(&format!("%f{}, %f{}", a0.0, b0.0)),
            "reg 0 (r0,c0) must use a0*b0 (1*1=1): {}",
            mul_lines[0]
        );
        assert!(
            mul_lines[1].contains(&format!("%f{}, %f{}", a0.0, b1.0)),
            "reg 1 (r0,c1) must use a0*b1 (1*3=3): {}",
            mul_lines[1]
        );
        assert!(
            mul_lines[2].contains(&format!("%f{}, %f{}", a1.0, b0.0)),
            "reg 2 (r1,c0) must use a1*b0 (2*1=2): {}",
            mul_lines[2]
        );
        assert!(
            mul_lines[3].contains(&format!("%f{}, %f{}", a1.0, b1.0)),
            "reg 3 (r1,c1) must use a1*b1 (2*3=6): {}",
            mul_lines[3]
        );
        let fma_lines: Vec<&str> = ptx.lines().filter(|l| l.contains("fma.rn.f32")).collect();
        assert_eq!(fma_lines.len(), 4, "expected 4 FMA folds:\n{ptx}");
        let mut scale_regs = std::collections::HashSet::new();
        for line in &fma_lines {
            let parts: Vec<&str> = line.split(',').collect();
            scale_regs.insert(parts[2].trim());
        }
        assert_eq!(
            scale_regs.len(),
            4,
            "each of the 4 FMA instructions must use a distinct per-coordinate scale reg:\n{ptx}"
        );
        // Clearing S32 accumulators MUST target `%rs<id>` (signed S32 regs), NEVER `%r<id>`
        // (which would clobber live U32 registers such as SMEM offsets or loop bounds!).
        assert!(
            !ptx.lines().any(|l| {
                let t = l.trim();
                t.starts_with("mov.s32 %r") && !t.starts_with("mov.s32 %rs")
            }),
            "mma_fold_s32_to_f32 must NEVER emit `mov.s32 %r<u32>` (clobbers live U32 regs!):\n{ptx}"
        );
        let clear_s32_lines: Vec<&str> = ptx
            .lines()
            .filter(|l| l.trim().starts_with("mov.s32 %rs") && l.trim().ends_with(", 0;"))
            .collect();
        assert!(
            clear_s32_lines.len() >= 8, // 4 from mma_zero + 4 from mma_fold_s32_to_f32
            "expected S32 accumulator clears on %rs regs, got {}:\n{ptx}",
            clear_s32_lines.len()
        );
    }

    #[test]
    fn minnctapersm_capped_by_exact_ptx_liveness_and_never_forces_spills() {
        // 1. Low-register kernel (<= 64 live 32-bit regs) with 128 threads preserves `.minnctapersm 8`.
        let low = PtxEmitter::new(
            PtxArch::Sm120,
            "low_reg_kernel",
            DirectLaunchAbi {
                buffer_count: 2,
                word_count: 1,
            },
        );
        low.set_kernel_meta(KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 8,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let b0 = low.load_buf_base(0);
        let b1 = low.load_buf_base(1);
        let tid = low.tid_x();
        // Many single-def immediate constants must NOT inflate live register count.
        let mut acc = low.ld_global_u32(b0, tid, false);
        for c in 1u32..40 {
            acc = low.add_u32(acc, low.const_u32(c));
        }
        low.st_global_u32(b1, tid, acc);
        let low_ptx = low.finish();
        assert!(
            low_ptx.contains(".minnctapersm 8\n"),
            "low-reg kernel must preserve .minnctapersm 8:\n{low_ptx}"
        );

        // 2. High-register kernel (~96+ simultaneously live F32 regs across a loop) requesting
        //    `.minnctapersm 12` at 128 threads (which would force 40 regs/thread and massive
        //    local-memory spilling) MUST be capped to <= 5 CTAs/SM (`65536 / (128 * 96) = 5`).
        let high = PtxEmitter::new(
            PtxArch::Sm120,
            "high_reg_kernel",
            DirectLaunchAbi {
                buffer_count: 2,
                word_count: 1,
            },
        );
        high.set_kernel_meta(KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 12,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let hb0 = high.load_buf_base(0);
        let hb1 = high.load_buf_base(1);
        let htid = high.tid_x();
        let mut live_regs = Vec::with_capacity(96);
        for i in 0..96u32 {
            let off = high.add_u32(htid, high.const_u32(i * 4));
            live_regs.push(high.ld_global_f32(hb0, off));
        }
        let sum_cell = high.alloc_f32(high.const_f32(0.0));
        high.for_loop_u32(
            high.const_u32(0),
            high.const_u32(4),
            high.const_u32(1),
            None,
            |b, _| {
                for &r in &live_regs {
                    b.assign_f32(sum_cell, b.add_f32(sum_cell, r));
                }
                Ok(())
            },
        )
        .unwrap();
        high.st_global_f32(hb1, htid, sum_cell);
        let high_ptx = high.finish();
        let min_ctas_line = high_ptx
            .lines()
            .find(|l| l.starts_with(".minnctapersm "))
            .expect("expected .minnctapersm directive");
        let emitted_ctas: u32 = min_ctas_line
            .trim_start_matches(".minnctapersm ")
            .trim()
            .parse()
            .unwrap();
        assert!(
            emitted_ctas <= 5,
            "96+ live-reg kernel at 128 threads must cap .minnctapersm <= 5 (got {emitted_ctas})"
        );

        // 3. mk2vs4 #1: Explicit required_min_ctas_per_sm floor (e.g. 8) must NEVER
        //    be silently lowered by register-liveness capping, while any opportunistic
        //    boost above it (12 -> 8) is still clamped down to the explicit floor.
        let required_floor = PtxEmitter::new(
            PtxArch::Sm120,
            "required_floor_kernel",
            DirectLaunchAbi {
                buffer_count: 2,
                word_count: 1,
            },
        );
        required_floor.set_kernel_meta(KernelMeta {
            block_threads: 128,
            min_ctas_per_sm: 12,
            required_min_ctas_per_sm: 8,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let rb0 = required_floor.load_buf_base(0);
        let rb1 = required_floor.load_buf_base(1);
        let rtid = required_floor.tid_x();
        let mut rlive = Vec::with_capacity(96);
        for i in 0..96u32 {
            let off = required_floor.add_u32(rtid, required_floor.const_u32(i * 4));
            rlive.push(required_floor.ld_global_f32(rb0, off));
        }
        let rsum = required_floor.alloc_f32(required_floor.const_f32(0.0));
        required_floor
            .for_loop_u32(
                required_floor.const_u32(0),
                required_floor.const_u32(4),
                required_floor.const_u32(1),
                None,
                |b, _| {
                    for &r in &rlive {
                        b.assign_f32(rsum, b.add_f32(rsum, r));
                    }
                    Ok(())
                },
            )
            .unwrap();
        required_floor.st_global_f32(rb1, rtid, rsum);
        let floor_ptx = required_floor.finish();
        assert!(
            floor_ptx.contains(".minnctapersm 8\n"),
            "explicit required_min_ctas_per_sm=8 must never be silently lowered below 8 (and opportunistic 12 clamps to 8):\n{floor_ptx}"
        );
    }

    /// Astra `m7bh9q #3`: `mbarrier.init.shared::cta.b64 [%r], count` (and any
    /// `[%r]` memory-operand-first instruction) USES `[%r]` rather than defining
    /// `%r`, so `%r` stays live before the `mbarrier.init` instruction.
    #[test]
    fn m7bh9q_3_mbarrier_init_uses_address_reg_not_def() {
        let ptx_body = r#"
            mov.u32 %r0, %tid.x;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r2, %ntid.x;
            mbarrier.init.shared::cta.b64 [%r0], 128;
            add.u32 %r3, %r1, %r2;
            st.global.u32 [%rd0], %r3;
            ret;
        "#;
        // At `mbarrier.init`, `%r0`, `%r1`, `%r2`, and `%rd0` (2x 32-bit regs)
        // must all be simultaneously live = 5 regs. If `mbarrier.init` wrongly
        // treated `[%r0]` as a def, `%r0` would be dead before `mbarrier.init`
        // and peak would drop.
        let peak = estimate_ptx_peak_live_regs(ptx_body);
        assert_eq!(
            peak, 5,
            "mbarrier.init [%r0] must treat %r0 as a USE (live with %r1, %r2, %rd0 -> peak 5), got {peak}"
        );
    }

    /// Astra `m7bh9q #3`: Predicated writes (`@%p0 mov.u32 %r0, %r1;`) are
    /// conditional defs and MUST NOT kill the prior value of `%r0` on the false
    /// path, so `%r0` remains simultaneously live with `%r1` and `%r2`.
    #[test]
    fn m7bh9q_3_predicated_write_does_not_kill_prior_value() {
        let ptx_body = r#"
            mov.u32 %r0, %tid.x;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r2, %ntid.x;
            @%p0 mov.u32 %r0, %r1;
            add.u32 %r3, %r0, %r2;
            st.global.u32 [%rd0], %r3;
            ret;
        "#;
        // Before `@%p0 mov.u32 %r0, %r1`, `%r0` (needed if !%p0), `%r1`, `%r2`,
        // and `%rd0` (width 2) are all simultaneously live = 5 regs.
        // If the predicated write killed `%r0`, live_before would only be
        // `{%r1, %r2, %rd0}` = 4 regs.
        let peak = estimate_ptx_peak_live_regs(ptx_body);
        assert_eq!(
            peak, 5,
            "predicated write @%p0 mov %r0, %r1 must not kill prior %r0 (peak 5), got {peak}"
        );
    }

    /// Astra `m7bh9q #3`: Immediate-constant `mov`s used in register-only
    /// operands (`fma`, `mma`, `shfl`, etc.) MUST NOT be zero-weighted.
    #[test]
    fn m7bh9q_3_imm_const_used_in_reg_only_operand_not_zero_weighted() {
        let ptx_body = r#"
            mov.f32 %f0, 0f3f800000;
            fma.rn.f32 %f1, %f2, %f3, %f0;
            st.global.f32 [%rd0], %f1;
            ret;
        "#;
        // At `fma.rn.f32`, `%f0`, `%f2`, `%f3`, and `%rd0` (width 2) are all
        // simultaneously live = 5 regs (if `%f0` were zero-weighted, peak would be 4).
        let peak = estimate_ptx_peak_live_regs(ptx_body);
        assert_eq!(
            peak, 5,
            "constant %f0 used in fma.rn.f32 must not be zero-weighted (peak 5), got {peak}"
        );
    }

    #[test]
    fn sm86_e2m1x2_f16x2_lut_emits_prmt_lop3_and_matches_all_256_bytes_bit_exact() {
        let emitter = PtxEmitter::new(
            PtxArch::Sm86,
            "test_e2m1_lut_sm86",
            DirectLaunchAbi {
                buffer_count: 1,
                word_count: 0,
            },
        );
        let base = emitter.load_buf_base(0);
        let tid = emitter.tid_x();
        let word = emitter.ld_global_u32(base, tid, false);
        for pair_idx in 0..4u8 {
            assert!(
                emitter.cvt_e2m1x2_f16x2(word, pair_idx).is_err(),
                "sm_86 must not emit SM120-only cvt.rn.f16x2.e2m1x2"
            );
            let decoded = emitter
                .decode_e2m1x2_f16x2_lut(word, pair_idx)
                .expect("PtxEmitter must provide fast prmt.b32 LUT decode on sm_86");
            let u = emitter
                .bitcast_f16x2_to_u32(decoded)
                .expect("bitcast_f16x2_to_u32");
            emitter.st_global_u32(base, emitter.const_u32(u32::from(pair_idx) * 4), u);
        }
        let ptx = emitter.finish();
        assert!(
            ptx.contains("prmt.b32") && ptx.contains("0x3E3C3800, 0x46444240"),
            "sm_86 LUT decode must use prmt.b32 8-byte LUT:\n{ptx}"
        );
        assert!(
            ptx.contains("lop3.b32"),
            "sm_86 LUT decode must use lop3.b32:\n{ptx}"
        );
        assert!(
            !ptx.contains("setp.") && !ptx.contains("selp.") && !ptx.contains("cvt.rn.f16x2.e2m1x2"),
            "sm_86 LUT decode must have zero predicates/branches and zero SM120 cvt:\n{ptx}"
        );

        // Exhaustive bit-exact verification of the exact PTX `prmt.b32` + `lop3.b32`
        // sequence across all 256 byte values and all 4 `pair_idx in 0..4`.
        const E2M1_F16_BITS: [u16; 16] = [
            0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
            0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
        ];
        let prmt_lut = |sel: u32| -> u32 {
            let table: [u8; 8] = [0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46];
            let mut out = 0u32;
            for byte_i in 0..4u32 {
                let idx = ((sel >> (byte_i * 4)) & 0x7) as usize;
                out |= u32::from(table[idx]) << (byte_i * 8);
            }
            out
        };
        let shift_i32 = |v: u32, delta: i32| -> u32 {
            if delta == 0 {
                v
            } else if delta > 0 {
                v << (delta as u32)
            } else {
                v >> ((-delta) as u32)
            }
        };
        for pair_idx in 0..4u8 {
            let p = i32::from(pair_idx) * 8;
            for byte in 0..=255u32 {
                // Fill other bytes with non-zero noise to verify zero bit-bleed across bytes.
                let noise = 0xA55A_FF3Cu32 & !(0xFFu32 << (u32::from(pair_idx) * 8));
                let packed = noise | (byte << (u32::from(pair_idx) * 8));
                let t0_raw = shift_i32(packed, 4 - p);
                let t1_raw = shift_i32(packed, 8 - p);
                let t0 = t0_raw & 0x0070;
                let sel = t0 | (t1_raw & 0x7000);
                let mag = prmt_lut(sel);
                let sg0 = shift_i32(packed, 12 - p);
                let sg1 = shift_i32(packed, 24 - p);
                let with_s0 = mag | (sg0 & 0x8000);
                let got = with_s0 | (sg1 & 0x8000_0000);
                let lo = E2M1_F16_BITS[(byte & 0xF) as usize];
                let hi = E2M1_F16_BITS[((byte >> 4) & 0xF) as usize];
                let expected = u32::from(lo) | (u32::from(hi) << 16);
                assert_eq!(
                    got, expected,
                    "bit-exact mismatch for pair_idx={pair_idx}, byte=0x{byte:02X}: got 0x{got:08X}, expected 0x{expected:08X}"
                );
            }
        }
    }
}
