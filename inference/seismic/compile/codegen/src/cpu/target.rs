//! CPU target lowering from single-owner [`DeviceSpec`] (`CpuTarget`),
//! overflow-safe packed int8 dot selection, and stateful execution-mode edge
//! validation.
//!
//! Zero vendor-name or SKU-name hardcoding: every ISA feature, SIMD lane width,
//! packed dot lowering, and matrix execution mode edge is derived structurally
//! from `DeviceSpec.{capabilities, limits, dialect_floor}`.

use seismic_operand::recipe::{
    ExecutionModeEdge, ExecutionModeKind, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleSupport, PackedDotSignMode, PackedDotSpec,
};
use seismic_operand::{CpuArchKind, DeviceSpec, DialectVersionFloor};

use super::{CpuDeviceInfo, CpuIsa};

/// Static integer value bounds `[min, max]` for a packed 8-bit dot operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Int8ValueBounds {
    pub min: i32,
    pub max: i32,
}

impl Int8ValueBounds {
    /// Unsigned 4-bit codes `[0, 15]`.
    pub const U4: Self = Self { min: 0, max: 15 };
    /// Unsigned 5-bit codes `[0, 31]`.
    pub const U5: Self = Self { min: 0, max: 31 };
    /// Unsigned 6-bit codes `[0, 63]`.
    pub const U6: Self = Self { min: 0, max: 63 };
    /// Unsigned 7-bit codes `[0, 127]` (maximum unsigned range safe for AVX2 `vpmaddubsw` × `s8`).
    pub const U7: Self = Self { min: 0, max: 127 };
    /// Full unsigned 8-bit codes `[0, 255]` (saturates AVX2 `vpmaddubsw` × `s8`).
    pub const U8: Self = Self { min: 0, max: 255 };
    /// Signed 4-bit codes `[-8, 7]`.
    pub const S4: Self = Self { min: -8, max: 7 };
    /// Full signed 8-bit codes `[-128, 127]`.
    pub const S8: Self = Self { min: -128, max: 127 };

    /// Construct validated static value bounds `min <= max`.
    pub fn new(min: i32, max: i32) -> Result<Self, String> {
        if min > max {
            return Err(format!("invalid Int8ValueBounds: min ({min}) > max ({max})"));
        }
        Ok(Self { min, max })
    }
}

/// Policy when no direct hardware [`PackedDotSpec`] is intermediate-overflow-free
/// for the requested operand value bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PackedDotOverflowPolicy {
    /// Fail closed with an explicit error (never silently emit a saturating or
    /// wrapping intermediate dot instruction).
    #[default]
    FailClosed,
    /// Emit an overflow-free safe lowering (AVX2 sign-bit split `u = (u & 0x7F) + 128*(u >> 7)`
    /// or exact 16-bit widening `vpmovzxbw`/`vpmovsxbw`+`vpmaddwd` / `smull`+`saddlp`).
    SafeWidenOrSplit,
}

/// Selected hardware lowering strategy for a packed 8-bit dot product, proven
/// overflow-free against [`PackedDotSpec::is_intermediate_overflow_free`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedDotLowering {
    /// Direct 32-bit intermediate non-saturating 4×8-bit dot
    /// (`vpdpbusd`/`vpdpbssd` on x86-64, `sdot`/`usdot` on AArch64).
    Direct32Bit { sign_mode: PackedDotSignMode },
    /// Direct 16-bit intermediate pairwise dot (`vpmaddubsw` + `vpmaddwd` on AVX2)
    /// proven non-saturating by `PackedDotSpec::is_intermediate_overflow_free`.
    Direct16BitPairwise { sign_mode: PackedDotSignMode },
    /// Sign-bit split (`u = (u & 0x7F) + 128 * (u >> 7)`) into two proven
    /// non-saturating 16-bit `vpmaddubsw` steps widened to `s32` (R4.1 Option A).
    SignBitSplit16Bit,
    /// Exact widening multiply-accumulate (`vpmovzxbw`/`vpmovsxbw` + `vpmaddwd`
    /// on x86-64, or `smull`/`umull` + `saddlp`/`uaddlp` on AArch64) with zero
    /// 16-bit saturation or wraparound (R4.1 Option B / R4.5).
    WidenedExact { sign_mode: PackedDotSignMode },
}

impl PackedDotLowering {
    pub(super) const fn sign_mode(self) -> PackedDotSignMode {
        match self {
            Self::Direct32Bit { sign_mode }
            | Self::Direct16BitPairwise { sign_mode }
            | Self::WidenedExact { sign_mode } => sign_mode,
            Self::SignBitSplit16Bit => PackedDotSignMode::MixedSignedness,
        }
    }
}

/// Single-owner CPU emitter target configuration constructed directly from
/// [`DeviceSpec`] (`capabilities`, `limits`, `dialect_floor`) with zero
/// vendor-name hardcoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuTarget {
    pub arch: CpuArchKind,
    /// Renderer family. Optional instructions require their own capability.
    pub isa: CpuIsa,
    /// Binary16 arithmetic is independent of dot-product and matrix extensions.
    pub native_f16_fma: bool,
    /// Active 32-bit SIMD lane count (`4` = 128-bit NEON, `8` = 256-bit AVX2,
    /// `16` = 512-bit AVX-512 / SME2).
    pub simd_lanes: u32,
    pub max_threads_per_cta: u32,
    pub max_smem_bytes_per_cta: u32,
    pub min_buffer_alignment_bytes: u32,
    pub packed_dots: Vec<PackedDotSpec>,
    pub matrix_atoms: Vec<MatrixAtomSpec>,
    pub execution_mode_edges: Vec<ExecutionModeEdge>,
    pub default_dot_overflow_policy: PackedDotOverflowPolicy,
}

impl CpuTarget {
    /// Construct a validated [`CpuTarget`] directly from `spec.{capabilities, limits, dialect_floor}`.
    ///
    /// Never inspects `spec.device_id` or `spec.hierarchy` (zero vendor-name hardcoding).
    pub fn from_device_spec(spec: &DeviceSpec) -> Result<Self, String> {
        let caps = spec.capabilities();
        let limits = spec.limits();
        let (arch, simd_lanes) = match spec.dialect_floor() {
            DialectVersionFloor::CpuIsa { arch, simd_lanes } => (arch, simd_lanes),
            other => {
                return Err(format!(
                    "CpuTarget::from_device_spec requires DialectVersionFloor::CpuIsa, got {other:?}"
                ));
            }
        };
        if arch == CpuArchKind::Riscv64 {
            return Err(
                "CpuTarget::from_device_spec does not yet support CpuArchKind::Riscv64"
                    .to_string(),
            );
        }

        if limits.max_threads_per_cta == 0 {
            return Err("CpuTarget::from_device_spec requires max_threads_per_cta > 0".to_string());
        }
        let has_streaming_matrix = caps
            .execution_mode_edges
            .iter()
            .any(|e| e.kind == ExecutionModeKind::StreamingMatrix);

        // Validate every execution mode edge against the target architecture.
        for (idx, edge) in caps.execution_mode_edges.iter().enumerate() {
            validate_arch_mode_edge(arch, *edge).map_err(|e| {
                format!("CpuTarget::from_device_spec invalid execution_mode_edges[{idx}]: {e}")
            })?;
        }

        // Validate every matrix atom's mode_edge_index resolves cleanly.
        for (idx, atom) in caps.matrix_atoms.iter().enumerate() {
            if let Some(edge_idx) = atom.mode_edge_index {
                if caps
                    .execution_mode_edges
                    .get(usize::from(edge_idx))
                    .is_none()
                {
                    return Err(format!(
                        "CpuTarget::from_device_spec matrix_atoms[{idx}] references out-of-range mode_edge_index {edge_idx} (len={})",
                        caps.execution_mode_edges.len()
                    ));
                }
            }
        }

        let isa = match arch {
            CpuArchKind::Aarch64 => {
                if has_streaming_matrix && simd_lanes == 16 {
                    CpuIsa::ArmSme2
                } else {
                    CpuIsa::ArmNeonSdot
                }
            }
            CpuArchKind::X86_64 => CpuIsa::X86Avx512Vnni,
            CpuArchKind::Riscv64 => unreachable!(),
        };

        Ok(Self {
            arch,
            isa,
            simd_lanes,
            native_f16_fma: caps.storage.shader_float16 && caps.storage.shader_fma_float16,
            max_threads_per_cta: limits.max_threads_per_cta,
            max_smem_bytes_per_cta: limits.max_smem_bytes_per_cta,
            min_buffer_alignment_bytes: limits.min_buffer_alignment_bytes,
            packed_dots: caps.packed_dots.clone(),
            matrix_atoms: caps.matrix_atoms.clone(),
            execution_mode_edges: caps.execution_mode_edges.clone(),
            default_dot_overflow_policy: PackedDotOverflowPolicy::FailClosed,
        })
    }

    /// Ordinary vector instructions available to the host compiler. Both
    /// device discovery and direct execution consume this projection. Stateful
    /// matrix modes need additional OS permission and never widen these vectors.
    pub fn from_probe(info: &CpuDeviceInfo) -> Result<Self, String> {
        use PackedDotSignMode::{MixedSignedness, SignedSigned, UnsignedUnsigned};
        let mut signs = Vec::new();
        let mut extra_dots = Vec::new();
        let mut matrix_atoms = Vec::new();
        let (arch, isa, simd_lanes, native_f16_fma) = match info.arch {
            "aarch64" if info.has_neon => {
                if info.has_neon_dotprod {
                    signs.extend([SignedSigned, UnsignedUnsigned]);
                }
                if info.has_neon_i8mm {
                    signs.push(MixedSignedness);
                }
                // The native C emitter implements USDOT but does not yet
                // implement SMMLA or BFMMLA. An assembly listing alone
                // cannot authorize a matrix atom for native execution.
                (CpuArchKind::Aarch64, CpuIsa::ArmNeonSdot, 4, info.has_neon_fp16)
            }
            "aarch64" => return Err("AArch64 CPU code generation requires NEON".into()),
            "x86_64" => {
                // AVX512_VNNI grants VPDPBUSD. VPDPBSSD requires a separate
                // extension and has no 512-bit AVX-VNNI-INT8 encoding.
                if info.has_avx512f && info.has_avx512vnni {
                    signs.push(MixedSignedness);
                }
                if info.has_avx2 {
                    // AVX2 VPMADDUBSW computes two-element saturating signed
                    // 16-bit pairwise sums of u8 * s8; intermediate overflow
                    // legality is enforced by `is_intermediate_overflow_free`.
                    extra_dots.push(avx2_pairwise_dot());
                }
                if info.has_avx512f && info.has_avx512bf16 {
                    matrix_atoms.push(cpu_atom(
                        1, 16, 2, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, None,
                    ));
                }
                let lanes = if info.has_avx512f {
                    16
                } else if info.has_avx2 {
                    8
                } else {
                    4
                };
                (
                    CpuArchKind::X86_64,
                    CpuIsa::X86Avx512Vnni,
                    lanes,
                    info.has_avx512f && info.has_avx512fp16,
                )
            }
            arch => return Err(format!("unsupported CPU architecture `{arch}`")),
        };
        let mut dots = packed_dots(signs);
        dots.extend(extra_dots);
        Ok(Self {
            arch,
            isa,
            simd_lanes,
            native_f16_fma,
            max_threads_per_cta: 64,
            max_smem_bytes_per_cta: 64 * 1024,
            min_buffer_alignment_bytes: 16,
            packed_dots: dots,
            matrix_atoms,
            execution_mode_edges: Vec::new(),
            default_dot_overflow_policy: PackedDotOverflowPolicy::SafeWidenOrSplit,
        })
    }

    /// An explicit preset grants only the features named by the caller.
    pub fn from_isa(isa: CpuIsa) -> Self {
        match isa {
            CpuIsa::ArmNeonSdot => Self::from_probe(&CpuDeviceInfo {
                arch: "aarch64",
                has_neon: true,
                has_neon_dotprod: true,
                ..Default::default()
            })
            .expect("NEON dot-product preset"),
            CpuIsa::X86Avx512Vnni => Self::from_probe(&CpuDeviceInfo {
                arch: "x86_64",
                has_avx512f: true,
                has_avx512vnni: true,
                ..Default::default()
            })
            .expect("AVX-512 VNNI preset"),
            CpuIsa::ArmSme2 => Self {
                arch: CpuArchKind::Aarch64,
                isa,
                simd_lanes: 16,
                max_threads_per_cta: 64,
                max_smem_bytes_per_cta: 64 * 1024,
                min_buffer_alignment_bytes: 16,
                native_f16_fma: true,
                packed_dots: packed_dots(vec![
                    PackedDotSignMode::SignedSigned,
                    PackedDotSignMode::MixedSignedness,
                ]),
                matrix_atoms: vec![
                    cpu_atom(16, 16, 4, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, Some(0)),
                    cpu_atom(16, 16, 2, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, Some(0)),
                    cpu_atom(16, 16, 2, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, Some(0)),
                    cpu_atom(16, 16, 1, MatrixElem::F32, MatrixElem::F32, MatrixElem::F32, Some(0)),
                ],
                execution_mode_edges: vec![ExecutionModeEdge {
                    kind: ExecutionModeKind::StreamingMatrix,
                    enter_cost_ns: 20,
                    exit_cost_ns: 20,
                    clobbers_vector_regs: true,
                    cluster_shared_unit: true,
                }],
                default_dot_overflow_policy: PackedDotOverflowPolicy::FailClosed,
            },
        }
    }

    pub fn with_dot_overflow_policy(mut self, policy: PackedDotOverflowPolicy) -> Self {
        self.default_dot_overflow_policy = policy;
        self
    }

    /// Pseudo-assembly rendering has been removed; native compilation consumes C11 source.
    pub const fn has_assembly_renderer(&self) -> bool {
        false
    }

    pub const fn vector_bits(&self) -> u32 {
        self.simd_lanes * 32
    }

    pub const fn is_aarch64(&self) -> bool {
        matches!(self.arch, CpuArchKind::Aarch64)
    }

    pub const fn is_x86_64(&self) -> bool {
        matches!(self.arch, CpuArchKind::X86_64)
    }

    /// True when targeting x86-64 256-bit AVX2/FMA (`ymm0..ymm15`, 8 × 32-bit lanes).
    pub const fn is_avx2_tier(&self) -> bool {
        self.is_x86_64() && self.simd_lanes == 8
    }

    /// True when targeting x86-64 512-bit AVX-512 (`zmm0..zmm31`, 16 × 32-bit lanes).
    pub const fn is_avx512_tier(&self) -> bool {
        self.is_x86_64() && self.simd_lanes == 16
    }

    /// True if `packed_dots` advertises a hardware-accelerated, non-saturating 32-bit
    /// intermediate 4×8-bit dot instruction for `sign_mode`.
    pub fn has_packed_dot_32bit(&self, sign_mode: PackedDotSignMode) -> bool {
        Self::supports_direct_dot(&self.packed_dots, sign_mode)
    }

    /// The exact non-saturating 4x8 to i32 operation, shared with backend classification.
    pub fn supports_direct_dot(dots: &[PackedDotSpec], sign_mode: PackedDotSignMode) -> bool {
        dots.iter().any(|dot| dot.supports_direct(sign_mode))
    }

    /// x86-64 VNNI `vpdpbusd` (`u8 × s8 -> s32`) witness (AVX-VNNI on 8-lane or AVX-512 VNNI on 16-lane).
    pub fn has_x86_vnni_u8s8(&self) -> bool {
        self.is_x86_64() && self.has_packed_dot_32bit(PackedDotSignMode::MixedSignedness)
    }

    /// x86-64 `vpdpbssd` (`s8 × s8 -> s32`) witness (`AVX-VNNI-INT8` or `AVX10.2`).
    pub fn has_x86_vnni_s8s8(&self) -> bool {
        self.is_x86_64() && self.has_packed_dot_32bit(PackedDotSignMode::SignedSigned)
    }

    /// x86-64 Intel AMX (`ExecutionModeKind::TileConfig`) witness.
    pub fn has_x86_amx(&self) -> bool {
        self.is_x86_64()
            && self
                .execution_mode_edges
                .iter()
                .any(|e| e.kind == ExecutionModeKind::TileConfig)
    }

    /// x86-64 Intel AMX matrix atom witness for `(a, b, acc)` gated on `TileConfig`.
    pub fn has_x86_amx_atom(&self, a: MatrixElem, b: MatrixElem, acc: MatrixElem) -> bool {
        self.is_x86_64()
            && self.matrix_atoms.iter().any(|atom| {
                atom.a == a && atom.b == b && atom.acc == acc
                    && atom.amx_input(&self.execution_mode_edges).is_some()
            })
    }

    /// x86-64 `AVX512_BF16` (`vdpbf16ps` / `vcvtneps2bf16`) witness.
    pub fn has_x86_avx512_bf16(&self) -> bool {
        self.is_avx512_tier()
            && self.matrix_atoms.iter().any(|atom| {
                atom.a == MatrixElem::BF16
                    && atom.b == MatrixElem::BF16
                    && atom.acc == MatrixElem::F32
                    && atom.mode_edge_index.is_none()
            })
    }

    /// x86-64 `AVX512_FP16` (`vfmadd231ph`) witness.
    pub fn has_x86_avx512_fp16(&self) -> bool {
        self.is_avx512_tier() && self.native_f16_fma
    }

    /// AArch64 `FEAT_DotProd` (`sdot`) witness.
    pub fn has_arm_sdot(&self) -> bool {
        self.is_aarch64() && self.has_packed_dot_32bit(PackedDotSignMode::SignedSigned)
    }

    /// AArch64 `FEAT_I8MM` (`usdot`) witness.
    pub fn has_arm_usdot(&self) -> bool {
        self.is_aarch64() && self.has_packed_dot_32bit(PackedDotSignMode::MixedSignedness)
    }

    /// AArch64 `FEAT_I8MM` (`smmla`) matrix atom witness.
    pub fn has_arm_smmla(&self) -> bool {
        self.is_aarch64()
            && self.matrix_atoms.iter().any(|atom| {
                atom.a == MatrixElem::S8
                    && atom.b == MatrixElem::S8
                    && atom.acc == MatrixElem::S32
                    && atom.mode_edge_index.is_none()
            })
    }

    /// AArch64 `FEAT_BF16` (`bfmmla` / `bfdot` / `bfcvtn`) witness.
    pub fn has_arm_bfmmla(&self) -> bool {
        self.is_aarch64()
            && self.matrix_atoms.iter().any(|atom| {
                atom.a == MatrixElem::BF16
                    && atom.b == MatrixElem::BF16
                    && atom.acc == MatrixElem::F32
                    && atom.mode_edge_index.is_none()
            })
    }

    /// AArch64 `FEAT_SME` / `FEAT_SME2` (`ExecutionModeKind::StreamingMatrix`) witness.
    pub fn has_arm_sme(&self) -> bool {
        self.is_aarch64()
            && self
                .execution_mode_edges
                .iter()
                .any(|e| e.kind == ExecutionModeKind::StreamingMatrix)
    }

    /// AArch64 SME/SME2 matrix atom witness for `(a, b, acc)` gated on `StreamingMatrix`.
    pub fn has_arm_sme_atom(&self, a: MatrixElem, b: MatrixElem, acc: MatrixElem) -> bool {
        self.is_aarch64()
            && self.matrix_atoms.iter().any(|atom| {
                atom.a == a
                    && atom.b == b
                    && atom.acc == acc
                    && atom
                        .mode_edge_index
                        .and_then(|idx| self.execution_mode_edges.get(usize::from(idx)))
                        .is_some_and(|e| e.kind == ExecutionModeKind::StreamingMatrix)
            })
    }

    /// Select a structurally overflow-free packed 8-bit dot lowering using
    /// [`PackedDotSpec::is_intermediate_overflow_free`].
    ///
    /// Prefers direct 32-bit intermediate instructions (`vpdpbusd`, `sdot`, `usdot`)
    /// over 16-bit pairwise instructions (`vpmaddubsw`). Never emits a saturating
    /// or wrapping 16-bit intermediate when operand bounds can exceed its range:
    /// returns `Err` under [`PackedDotOverflowPolicy::FailClosed`], or selects
    /// [`PackedDotLowering::SignBitSplit16Bit`] / [`PackedDotLowering::WidenedExact`]
    /// under [`PackedDotOverflowPolicy::SafeWidenOrSplit`].
    pub fn select_packed_dot_lowering(
        &self,
        sign_mode: PackedDotSignMode,
        a_bounds: Int8ValueBounds,
        b_bounds: Int8ValueBounds,
        policy: PackedDotOverflowPolicy,
    ) -> Result<PackedDotLowering, String> {
        // The pairwise path emits VPMADDUBSW, which requires unsigned
        // bytes on the left and signed bytes on the right.
        let pairwise = self.is_avx2_tier() && sign_mode == PackedDotSignMode::MixedSignedness;
        let mut best_16bit = false;
        let mut has_unsatisfied_narrow = false;

        for dot in &self.packed_dots {
            let direct = Self::supports_direct_dot(std::slice::from_ref(dot), sign_mode);
            if !direct && !(pairwise && supports_pairwise_dot(dot, sign_mode)) {
                continue;
            }
            if dot.is_intermediate_overflow_free(
                a_bounds.min,
                a_bounds.max,
                b_bounds.min,
                b_bounds.max,
            ) {
                if direct {
                    return Ok(PackedDotLowering::Direct32Bit { sign_mode });
                }
                best_16bit = true;
            } else {
                has_unsatisfied_narrow = true;
            }
        }

        if best_16bit {
            return Ok(PackedDotLowering::Direct16BitPairwise { sign_mode });
        }

        match policy {
            PackedDotOverflowPolicy::FailClosed => {
                if has_unsatisfied_narrow {
                    Err(format!(
                        "packed int8 dot ({sign_mode:?}) with operand bounds a=[{}, {}], b=[{}, {}] \
                         violates PackedDotSpec::is_intermediate_overflow_free on {:?} \
                         (16-bit intermediate can saturate/overflow; widen or split operands)",
                        a_bounds.min, a_bounds.max, b_bounds.min, b_bounds.max, self.arch
                    ))
                } else {
                    Err(format!(
                        "no hardware PackedDotSpec supports {sign_mode:?} with 32-bit non-saturating \
                         accumulator on {:?}",
                        self.arch
                    ))
                }
            }
            PackedDotOverflowPolicy::SafeWidenOrSplit => {
                // R4.1 Option A: sign-bit split u8 = (u & 0x7F) + 128 * (u >> 7) into
                // two proven non-saturating 16-bit vpmaddubsw steps.
                if pairwise && a_bounds.min >= 0 && a_bounds.max <= 255 {
                    let can_split = self.packed_dots.iter().any(|dot| {
                        supports_pairwise_dot(dot, sign_mode)
                            && dot.is_intermediate_overflow_free(0, 127, b_bounds.min, b_bounds.max)
                            && dot.is_intermediate_overflow_free(0, 1, b_bounds.min, b_bounds.max)
                    });
                    if can_split {
                        return Ok(PackedDotLowering::SignBitSplit16Bit);
                    }
                }
                if self.isa == CpuIsa::ArmSme2 {
                    return Err("NEON widening is unavailable in streaming mode".into());
                }
                Ok(PackedDotLowering::WidenedExact { sign_mode })
            }
        }
    }

    /// A matching element type alone cannot authorize a tile shape or mode.
    pub fn find_matrix_atom(&self, spec: &MatrixAtomSpec) -> Option<&MatrixAtomSpec> {
        self.matrix_atoms.iter().find(|atom| {
            *atom == spec && atom.required_subgroup_size.is_none()
        })
    }

    /// Resolve the required stateful [`ExecutionModeEdge`] for `spec`, if the
    /// matching [`MatrixAtomSpec`] is mode-gated.
    ///
    /// Fails closed if `spec` requests a mode-gated atom (`spec.mode_edge_index.is_some()`)
    /// that this [`CpuTarget`] does not advertise in `matrix_atoms` / `execution_mode_edges`.
    pub fn mode_edge_for_mma(
        &self,
        spec: &MatrixAtomSpec,
    ) -> Result<Option<ExecutionModeEdge>, String> {
        let Some(atom) = self.find_matrix_atom(spec) else {
            if spec.mode_edge_index.is_some() {
                return Err(format!(
                    "mode-gated MatrixAtomSpec {spec:?} is not supported by CpuTarget {} (no matching matrix_atom)",
                    self.target_str()
                ));
            }
            return Ok(None);
        };
        let Some(edge_idx) = atom.mode_edge_index else {
            return Ok(None);
        };
        let edge = self
            .execution_mode_edges
            .get(usize::from(edge_idx))
            .copied()
            .ok_or_else(|| {
                format!(
                    "MatrixAtomSpec {spec:?} references out-of-range mode_edge_index {edge_idx}"
                )
            })?;
        self.validate_mode_edge(edge)?;
        if edge.kind == ExecutionModeKind::TileConfig
            && atom.amx_input(&self.execution_mode_edges).is_none()
        {
            return Err(format!("unsupported AMX instruction geometry {atom:?}"));
        }
        Ok(Some(edge))
    }

    /// Validate that `edge` is legal for this CPU target's architecture AND
    /// advertised in `self.execution_mode_edges`.
    pub fn validate_mode_edge(&self, edge: ExecutionModeEdge) -> Result<(), String> {
        validate_arch_mode_edge(self.arch, edge)?;
        if !self.execution_mode_edges.contains(&edge)
            || (edge.kind == ExecutionModeKind::StreamingMatrix && self.isa != CpuIsa::ArmSme2)
        {
            return Err(format!(
                "ExecutionModeKind::{:?} is not enabled for CpuTarget {}",
                edge.kind,
                self.target_str()
            ));
        }
        Ok(())
    }

    /// Target triple string reflecting the concrete architecture, SIMD width, and ISA tier.
    pub fn target_str(&self) -> &'static str {
        match (self.arch, self.isa, self.simd_lanes) {
            (CpuArchKind::Aarch64, CpuIsa::ArmSme2, _) => "aarch64-sme2",
            (CpuArchKind::Aarch64, _, _) => {
                if self.has_arm_sdot() {
                    "aarch64-neon-sdot"
                } else {
                    "aarch64-neon"
                }
            }
            (CpuArchKind::X86_64, _, 4) => "x86_64-portable",
            (CpuArchKind::X86_64, _, 8) => {
                if self.has_x86_vnni_u8s8() || self.has_x86_vnni_s8s8() {
                    "x86_64-avx2-vnni"
                } else {
                    "x86_64-avx2"
                }
            }
            (CpuArchKind::X86_64, _, _) => {
                if self.has_x86_amx() {
                    "x86_64-avx512-amx"
                } else if self.has_x86_vnni_u8s8() || self.has_x86_vnni_s8s8() {
                    "x86_64-avx512-vnni"
                } else {
                    "x86_64-avx512"
                }
            }
            (CpuArchKind::Riscv64, _, _) => "riscv64-rvv",
        }
    }
}

fn supports_pairwise_dot(dot: &PackedDotSpec, sign_mode: PackedDotSignMode) -> bool {
    dot.hardware_accelerated
        && dot.packed_4x8_input
        && dot.lanes_per_acc == 2
        && dot.input_bits == 8
        && dot.intermediate_bits == 16
        && dot.acc_bits == 32
        && !dot.saturates_acc
        && dot.supports_sign_mode(sign_mode)
}

fn avx2_pairwise_dot() -> PackedDotSpec {
    PackedDotSpec {
        lanes_per_acc: 2,
        input_bits: 8,
        intermediate_bits: 16,
        acc_bits: 32,
        saturates_intermediate: true,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![PackedDotSignMode::MixedSignedness],
    }
}

fn packed_dots(sign_modes: Vec<PackedDotSignMode>) -> Vec<PackedDotSpec> {
    if sign_modes.is_empty() {
        return Vec::new();
    }
    vec![PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes,
    }]
}

fn validate_arch_mode_edge(arch: CpuArchKind, edge: ExecutionModeEdge) -> Result<(), String> {
    match (arch, edge.kind) {
        (CpuArchKind::X86_64, ExecutionModeKind::TileConfig)
        | (CpuArchKind::Aarch64, ExecutionModeKind::StreamingMatrix) => Ok(()),
        (other_arch, kind) => Err(format!(
            "ExecutionModeKind::{kind:?} is illegal on CpuArchKind::{other_arch:?}"
        )),
    }
}

fn cpu_atom(
    m: u32,
    n: u32,
    k: u32,
    a: MatrixElem,
    b: MatrixElem,
    acc: MatrixElem,
    mode_edge_index: Option<u16>,
) -> MatrixAtomSpec {
    MatrixAtomSpec {
        m,
        n,
        k,
        a,
        b,
        acc,
        scope: MatrixAtomScope::Thread,
        required_subgroup_size: None,
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index,
        loader_a: None,
        loader_b: None,
    }
}
