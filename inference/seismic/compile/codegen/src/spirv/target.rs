//! Enabled Vulkan features, SPIR-V version bounds and resource limits.

use super::*;

/// Explicit Vulkan / SPIR-V hardware & driver capability bitflags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvCapFlags(pub u32);

impl SpirvCapFlags {
    pub const FLOAT16: Self = Self(1 << 0);
    pub const INT8: Self = Self(1 << 1);
    pub const INT16: Self = Self(1 << 2);
    pub const INT64: Self = Self(1 << 3);
    pub const INT64_ATOMICS: Self = Self(1 << 4);
    pub const BF16_KHR: Self = Self(1 << 5);
    pub const DOT_4X8: Self = Self(1 << 6);
    pub const SUBGROUP_SHUFFLE: Self = Self(1 << 7);
    pub const COOP_MAT_KHR: Self = Self(1 << 8);
    pub const MAX_RECONVERGE: Self = Self(1 << 9);
    pub const FMA_KHR: Self = Self(1 << 10);
    /// `SPV_KHR_workgroup_memory_explicit_layout` +
    /// `WorkgroupMemoryExplicitLayout16BitAccessKHR`: aliased `Block`-decorated
    /// `u32` and `u16` `Workgroup` shared memory views (zero atomics, zero extra SMEM).
    pub const WORKGROUP_EXPLICIT_LAYOUT_16BIT: Self = Self(1 << 11);
    /// `SPV_KHR_integer_dot_product` mixed-sign 4×8-bit packed dot (`OpSUDot`).
    /// Gated separately from `DOT_4X8` (`OpSDot`) because some GPUs accelerate
    /// signed×signed `OpSDot` without accelerating mixed-sign `OpSUDot`.
    pub const DOT_4X8_MIXED_SIGN: Self = Self(1 << 12);
    /// `SPV_KHR_physical_storage_buffer` (`PhysicalStorageBuffer64` / Buffer Device Address).
    pub const BDA: Self = Self(1 << 13);
    /// `SPV_KHR_integer_dot_product` unsigned×unsigned 4×8-bit packed dot (`OpUDot`).
    /// Gated separately from `DOT_4X8` (`OpSDot`) and `DOT_4X8_MIXED_SIGN` (`OpSUDot`).
    pub const DOT_4X8_UNSIGNED: Self = Self(1 << 14);
    /// `SPV_EXT_float8` (`OpCapability Float8EXT` + `Float8CooperativeMatrixEXT`) for
    /// non-block-scaled FP8 (`E4M3`) cooperative matrix operands (e.g., RDNA4 GFX12).
    pub const FLOAT8_EXT: Self = Self(1 << 15);
    /// `SPV_KHR_fma` (`OpFmaKHR`) for 16-bit float (`shader_fma_float16 && shader_float16`).
    pub const FMA_KHR_F16: Self = Self(1 << 16);
    /// `SPV_KHR_fma` (`OpFmaKHR`) for 64-bit float (`shader_fma_float64`).
    pub const FMA_KHR_F64: Self = Self(1 << 17);
    /// `SPV_KHR_float_controls` `SignedZeroInfNanPreserve` for 32-bit float.
    pub const FLOAT_CONTROLS_SZINP_F32: Self = Self(1 << 18);
    /// `SPV_KHR_float_controls` `SignedZeroInfNanPreserve` for 16-bit float.
    pub const FLOAT_CONTROLS_SZINP_F16: Self = Self(1 << 19);
    /// `SPV_KHR_float_controls` `RoundingModeRTE` for 32-bit float.
    pub const FLOAT_CONTROLS_RTE_F32: Self = Self(1 << 20);
    /// `SPV_KHR_float_controls` `RoundingModeRTE` for 16-bit float.
    pub const FLOAT_CONTROLS_RTE_F16: Self = Self(1 << 21);
    /// `SPV_KHR_float_controls` `DenormPreserve` for 32-bit float.
    pub const FLOAT_CONTROLS_DENORM_PRESERVE_F32: Self = Self(1 << 22);
    /// `SPV_KHR_float_controls` `DenormPreserve` for 16-bit float.
    pub const FLOAT_CONTROLS_DENORM_PRESERVE_F16: Self = Self(1 << 23);
    /// `VkPhysicalDeviceFloatControlsProperties::denormBehaviorIndependence` allows 32-bit independent (`Bits32Only` or `All`).
    pub const FLOAT_CONTROLS_DENORM_INDEP_32: Self = Self(1 << 24);
    /// `VkPhysicalDeviceFloatControlsProperties::denormBehaviorIndependence == All`.
    pub const FLOAT_CONTROLS_DENORM_INDEP_ALL: Self = Self(1 << 25);
    /// `VkPhysicalDeviceFloatControlsProperties::roundingModeIndependence` allows 32-bit independent (`Bits32Only` or `All`).
    pub const FLOAT_CONTROLS_ROUNDING_INDEP_32: Self = Self(1 << 26);
    /// `VkPhysicalDeviceFloatControlsProperties::roundingModeIndependence == All`.
    pub const FLOAT_CONTROLS_ROUNDING_INDEP_ALL: Self = Self(1 << 27);
    /// `SPV_KHR_float_controls` `SignedZeroInfNanPreserve` for 64-bit float.
    pub const FLOAT_CONTROLS_SZINP_F64: Self = Self(1 << 28);
    /// `SPV_KHR_float_controls` `RoundingModeRTE` for 64-bit float.
    pub const FLOAT_CONTROLS_RTE_F64: Self = Self(1 << 29);
    /// `SPV_KHR_float_controls` `DenormPreserve` for 64-bit float.
    pub const FLOAT_CONTROLS_DENORM_PRESERVE_F64: Self = Self(1 << 30);

    const FLOAT_CONTROLS_MASK: Self = Self(
        Self::FLOAT_CONTROLS_SZINP_F32.0
            | Self::FLOAT_CONTROLS_SZINP_F16.0
            | Self::FLOAT_CONTROLS_RTE_F32.0
            | Self::FLOAT_CONTROLS_RTE_F16.0
            | Self::FLOAT_CONTROLS_DENORM_PRESERVE_F32.0
            | Self::FLOAT_CONTROLS_DENORM_PRESERVE_F16.0
            | Self::FLOAT_CONTROLS_DENORM_INDEP_32.0
            | Self::FLOAT_CONTROLS_DENORM_INDEP_ALL.0
            | Self::FLOAT_CONTROLS_ROUNDING_INDEP_32.0
            | Self::FLOAT_CONTROLS_ROUNDING_INDEP_ALL.0
            | Self::FLOAT_CONTROLS_SZINP_F64.0
            | Self::FLOAT_CONTROLS_RTE_F64.0
            | Self::FLOAT_CONTROLS_DENORM_PRESERVE_F64.0,
    );

    /// Full f16+f32 exact-math float-control capability preset (for synthetic baseline targets).
    pub const FLOAT_CONTROLS_EXACT_F16_F32: Self = Self(
        Self::FLOAT_CONTROLS_SZINP_F32.0
            | Self::FLOAT_CONTROLS_SZINP_F16.0
            | Self::FLOAT_CONTROLS_RTE_F32.0
            | Self::FLOAT_CONTROLS_RTE_F16.0
            | Self::FLOAT_CONTROLS_DENORM_PRESERVE_F32.0
            | Self::FLOAT_CONTROLS_DENORM_PRESERVE_F16.0
            | Self::FLOAT_CONTROLS_DENORM_INDEP_32.0
            | Self::FLOAT_CONTROLS_DENORM_INDEP_ALL.0
            | Self::FLOAT_CONTROLS_ROUNDING_INDEP_32.0
            | Self::FLOAT_CONTROLS_ROUNDING_INDEP_ALL.0,
    );

    /// Vulkan 1.2 baseline (SPIR-V 1.5: BDA + VulkanMemoryModel + SubgroupShuffle + F16/Int8/Int16/Int64 + WorkgroupExplicitLayout16Bit).
    pub const VULKAN_1_2_BASELINE: Self = Self(
        Self::FLOAT16.0
            | Self::INT8.0
            | Self::INT16.0
            | Self::INT64.0
            | Self::INT64_ATOMICS.0
            | Self::SUBGROUP_SHUFFLE.0
            | Self::WORKGROUP_EXPLICIT_LAYOUT_16BIT.0
            | Self::BDA.0
            | Self::FLOAT_CONTROLS_EXACT_F16_F32.0,
    );

    /// Vulkan 1.3 baseline (SPIR-V 1.6: adds Dot4x8, Dot4x8Unsigned, Dot4x8MixedSign, BF16, MaximallyReconvergesKHR).
    pub const VULKAN_1_3_BASELINE: Self = Self(
        Self::VULKAN_1_2_BASELINE.0
            | Self::BF16_KHR.0
            | Self::DOT_4X8.0
            | Self::DOT_4X8_UNSIGNED.0
            | Self::DOT_4X8_MIXED_SIGN.0
            | Self::MAX_RECONVERGE.0,
    );

    /// Vulkan 1.3 + `SPV_KHR_cooperative_matrix`.
    pub const VULKAN_1_3_COOP_MAT: Self = Self(Self::VULKAN_1_3_BASELINE.0 | Self::COOP_MAT_KHR.0);

    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn without(self, flag: Self) -> Self {
        Self(self.0 & !flag.0)
    }

    /// Encode [`FloatControlCapabilities`] into SPIR-V capability flags.
    pub const fn from_float_controls(fc: FloatControlCapabilities) -> Self {
        let mut bits = 0u32;
        if fc.f32.signed_zero_inf_nan_preserve {
            bits |= Self::FLOAT_CONTROLS_SZINP_F32.0;
        }
        if fc.f16.signed_zero_inf_nan_preserve {
            bits |= Self::FLOAT_CONTROLS_SZINP_F16.0;
        }
        if fc.f64.signed_zero_inf_nan_preserve {
            bits |= Self::FLOAT_CONTROLS_SZINP_F64.0;
        }
        if fc.f32.rounding_mode_rte {
            bits |= Self::FLOAT_CONTROLS_RTE_F32.0;
        }
        if fc.f16.rounding_mode_rte {
            bits |= Self::FLOAT_CONTROLS_RTE_F16.0;
        }
        if fc.f64.rounding_mode_rte {
            bits |= Self::FLOAT_CONTROLS_RTE_F64.0;
        }
        if fc.f32.denorm_preserve {
            bits |= Self::FLOAT_CONTROLS_DENORM_PRESERVE_F32.0;
        }
        if fc.f16.denorm_preserve {
            bits |= Self::FLOAT_CONTROLS_DENORM_PRESERVE_F16.0;
        }
        if fc.f64.denorm_preserve {
            bits |= Self::FLOAT_CONTROLS_DENORM_PRESERVE_F64.0;
        }
        match fc.denorm_behavior_independence {
            FloatControlsIndependence::None => {}
            FloatControlsIndependence::Bits32Only => {
                bits |= Self::FLOAT_CONTROLS_DENORM_INDEP_32.0;
            }
            FloatControlsIndependence::All => {
                bits |= Self::FLOAT_CONTROLS_DENORM_INDEP_32.0
                    | Self::FLOAT_CONTROLS_DENORM_INDEP_ALL.0;
            }
        }
        match fc.rounding_mode_independence {
            FloatControlsIndependence::None => {}
            FloatControlsIndependence::Bits32Only => {
                bits |= Self::FLOAT_CONTROLS_ROUNDING_INDEP_32.0;
            }
            FloatControlsIndependence::All => {
                bits |= Self::FLOAT_CONTROLS_ROUNDING_INDEP_32.0
                    | Self::FLOAT_CONTROLS_ROUNDING_INDEP_ALL.0;
            }
        }
        Self(bits)
    }

    /// Replace the float-control capability bits in `self` with `fc`.
    pub const fn with_float_controls(self, fc: FloatControlCapabilities) -> Self {
        Self((self.0 & !Self::FLOAT_CONTROLS_MASK.0) | Self::from_float_controls(fc).0)
    }

    /// Decode the float-control capability witnesses carried by `self`.
    pub const fn to_float_control_capabilities(self) -> FloatControlCapabilities {
        let denorm_behavior_independence =
            if self.contains(Self::FLOAT_CONTROLS_DENORM_INDEP_ALL) {
                FloatControlsIndependence::All
            } else if self.contains(Self::FLOAT_CONTROLS_DENORM_INDEP_32) {
                FloatControlsIndependence::Bits32Only
            } else {
                FloatControlsIndependence::None
            };
        let rounding_mode_independence =
            if self.contains(Self::FLOAT_CONTROLS_ROUNDING_INDEP_ALL) {
                FloatControlsIndependence::All
            } else if self.contains(Self::FLOAT_CONTROLS_ROUNDING_INDEP_32) {
                FloatControlsIndependence::Bits32Only
            } else {
                FloatControlsIndependence::None
            };
        FloatControlCapabilities {
            f16: FloatWidthControlCapabilities {
                denorm_preserve: self.contains(Self::FLOAT_CONTROLS_DENORM_PRESERVE_F16),
                denorm_flush_to_zero: false,
                signed_zero_inf_nan_preserve: self.contains(Self::FLOAT_CONTROLS_SZINP_F16),
                rounding_mode_rte: self.contains(Self::FLOAT_CONTROLS_RTE_F16),
                rounding_mode_rtz: false,
            },
            f32: FloatWidthControlCapabilities {
                denorm_preserve: self.contains(Self::FLOAT_CONTROLS_DENORM_PRESERVE_F32),
                denorm_flush_to_zero: false,
                signed_zero_inf_nan_preserve: self.contains(Self::FLOAT_CONTROLS_SZINP_F32),
                rounding_mode_rte: self.contains(Self::FLOAT_CONTROLS_RTE_F32),
                rounding_mode_rtz: false,
            },
            f64: FloatWidthControlCapabilities {
                denorm_preserve: self.contains(Self::FLOAT_CONTROLS_DENORM_PRESERVE_F64),
                denorm_flush_to_zero: false,
                signed_zero_inf_nan_preserve: self.contains(Self::FLOAT_CONTROLS_SZINP_F64),
                rounding_mode_rte: self.contains(Self::FLOAT_CONTROLS_RTE_F64),
                rounding_mode_rtz: false,
            },
            denorm_behavior_independence,
            rounding_mode_independence,
        }
    }

    /// Derive SPIR-V capability flags directly from a single-owner [`DeviceSpec`].
    ///
    /// This module is the sole owner of SPIR-V flag derivation: every capability bit
    /// (`WORKGROUP_EXPLICIT_LAYOUT_16BIT`, `DOT_4X8`, `DOT_4X8_UNSIGNED`,
    /// `DOT_4X8_MIXED_SIGN`, `INT8`, `INT16`, `FLOAT16`, `INT64`, `INT64_ATOMICS`,
    /// `FMA_KHR`, `FMA_KHR_F16`, `FMA_KHR_F64`, `BF16_KHR`, `SUBGROUP_SHUFFLE`,
    /// `COOP_MAT_KHR`, `BDA`, and `FloatControlCapabilities`) is derived strictly
    /// from explicit witnesses in `spec.capabilities` with zero feature implication.
    pub fn from_device_spec(spec: &DeviceSpec) -> Self {
        let caps = spec.capabilities();
        let storage = &caps.storage;
        let mut flags = Self(0);

        let has_bf16_matrix = caps.matrix_atoms.iter().any(|m| {
            m.a == MatrixElem::BF16 || m.b == MatrixElem::BF16 || m.acc == MatrixElem::BF16
        });

        // Storage8/16 NEVER imply general arithmetic capabilities.
        if storage.supports_float16_arithmetic() {
            flags = flags.union(Self::FLOAT16);
        }
        if storage.supports_int8_arithmetic() {
            flags = flags.union(Self::INT8);
        }
        if storage.supports_int16_arithmetic() {
            flags = flags.union(Self::INT16);
        }

        // BDA NEVER unconditionally implies Int64 or Int64Atomics.
        // PhysicalStorageBuffer64 with u64 address arithmetic requires explicit
        // `buffer_device_address && shader_int64`.
        if storage.supports_int64_arithmetic() {
            flags = flags.union(Self::INT64);
        }
        if storage.supports_buffer_int64_atomics() || storage.supports_workgroup_int64_atomics() {
            flags = flags.union(Self::INT64_ATOMICS);
        }
        if storage.supports_physical_storage_buffer_64() && !storage.descriptor_only_fallback {
            flags = flags.union(Self::BDA);
        }

        // Per-width `OpFmaKHR` (`VK_KHR_shader_fma`) witnesses.
        if storage.supports_fma_khr_f16() {
            flags = flags.union(Self::FMA_KHR_F16);
        }
        if storage.supports_fma_khr_f32() {
            flags = flags.union(Self::FMA_KHR);
        }
        if storage.supports_fma_khr_f64() {
            flags = flags.union(Self::FMA_KHR_F64);
        }

        if caps.subgroup.maximal_reconvergence() {
            flags = flags.union(Self::MAX_RECONVERGE);
        }
        if caps.subgroup_ops.shuffle {
            flags = flags.union(Self::SUBGROUP_SHUFFLE);
        }
        if storage.workgroup_explicit_layout_16bit {
            flags = flags.union(Self::WORKGROUP_EXPLICIT_LAYOUT_16BIT);
        }

        // Per-sign-tuple packed 4x8-bit dot witnesses (never infer all tuples from any one).
        let has_packed_dot_signed = caps.packed_dots.iter().any(|d| {
            d.packed_4x8_input
                && d.hardware_accelerated
                && d.supports_sign_mode(PackedDotSignMode::SignedSigned)
        });
        let has_packed_dot_unsigned = caps.packed_dots.iter().any(|d| {
            d.packed_4x8_input
                && d.hardware_accelerated
                && d.supports_sign_mode(PackedDotSignMode::UnsignedUnsigned)
        });
        let has_packed_dot_mixed = caps.packed_dots.iter().any(|d| {
            d.packed_4x8_input
                && d.hardware_accelerated
                && d.supports_sign_mode(PackedDotSignMode::MixedSignedness)
        });
        let has_fp8_matrix = caps.matrix_atoms.iter().any(|m| {
            matches!(m.a, MatrixElem::F8E4M3 | MatrixElem::F8E5M2)
                || matches!(m.b, MatrixElem::F8E4M3 | MatrixElem::F8E5M2)
        });
        if has_packed_dot_signed {
            flags = flags.union(Self::DOT_4X8);
        }
        if has_packed_dot_unsigned {
            flags = flags.union(Self::DOT_4X8_UNSIGNED);
        }
        if has_packed_dot_mixed {
            flags = flags.union(Self::DOT_4X8_MIXED_SIGN);
        }
        if has_fp8_matrix {
            flags = flags.union(Self::FLOAT8_EXT);
        }
        if has_bf16_matrix {
            flags = flags.union(Self::BF16_KHR);
        }
        if !caps.matrix_atoms.is_empty() {
            flags = flags.union(Self::COOP_MAT_KHR);
        }
        flags = flags.union(Self::from_float_controls(caps.float_controls));
        flags
    }
}

/// Target Vulkan 1.2 / 1.3 capability and resource-limit profile for SPIR-V emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvTarget<'d> {
    pub(super) matrix_support: crate::MatrixSupport<'d>,
    /// Default subgroup size when `KernelMeta::required_subgroup_size` is `None`
    /// (`32` for RDNA3/4 Wave32 and NVIDIA Vulkan; `64` for Wave64).
    pub subgroup_size: u32,
    /// Maximum SPIR-V version supported by the target (`(1, 5)` for Vulkan 1.2,
    /// `(1, 6)` for Vulkan 1.3). Header monotonically derives `1.5 -> 1.6`.
    pub(super) max_spirv_version: (u8, u8),
    /// Explicit SPIR-V capability flags supported by the device/driver.
    pub(super) caps: SpirvCapFlags,
    /// Maximum `Workgroup` shared memory in bytes (`VkPhysicalDeviceLimits::maxComputeSharedMemorySize`).
    pub max_smem_bytes: u32,
    /// Maximum per-invocation private `Function`-storage-class scratch bytes.
    pub max_thread_scratch_bytes: u32,
}

impl<'d> SpirvTarget<'d> {
    /// Vulkan 1.2 baseline target (SPIR-V 1.5, Wave32, CoopMat disabled, 32 KiB SMEM).
    pub const fn vulkan_1_2() -> Self {
        Self {
            matrix_support: crate::MatrixSupport::Dialect,
            subgroup_size: 32,
            max_spirv_version: (1, 5),
            caps: SpirvCapFlags::VULKAN_1_2_BASELINE,
            max_smem_bytes: 32_768,
            max_thread_scratch_bytes: 16_384,
        }
    }

    /// Vulkan 1.3 baseline target (SPIR-V 1.6, Wave32, Cooperative Matrix disabled).
    pub const fn vulkan_1_3() -> Self {
        Self {
            matrix_support: crate::MatrixSupport::Dialect,
            subgroup_size: 32,
            max_spirv_version: (1, 6),
            caps: SpirvCapFlags::VULKAN_1_3_BASELINE,
            max_smem_bytes: 49_152,
            max_thread_scratch_bytes: 16_384,
        }
    }

    /// Vulkan 1.3 + `VK_KHR_cooperative_matrix` target (SPIR-V 1.6, Wave32, CoopMat enabled).
    pub const fn vulkan_1_3_coop_mat() -> Self {
        Self {
            matrix_support: crate::MatrixSupport::Dialect,
            subgroup_size: 32,
            max_spirv_version: (1, 6),
            caps: SpirvCapFlags::VULKAN_1_3_COOP_MAT,
            max_smem_bytes: 49_152,
            max_thread_scratch_bytes: 16_384,
        }
    }

    pub const fn with_subgroup_size(mut self, subgroup_size: u32) -> Self {
        self.subgroup_size = subgroup_size;
        self
    }

    pub const fn with_max_smem_bytes(mut self, max_smem_bytes: u32) -> Self {
        self.max_smem_bytes = max_smem_bytes;
        self
    }

    pub const fn with_max_thread_scratch_bytes(mut self, max_thread_scratch_bytes: u32) -> Self {
        self.max_thread_scratch_bytes = max_thread_scratch_bytes;
        self
    }

    pub const fn caps(self) -> SpirvCapFlags {
        self.caps
    }

    /// Device-bound profiles can disable, but cannot invent, enabled features.
    pub const fn with_caps(mut self, caps: SpirvCapFlags) -> Self {
        self.caps = match self.matrix_support {
            crate::MatrixSupport::Dialect => caps,
            crate::MatrixSupport::Device(_) => SpirvCapFlags(self.caps.0 & caps.0),
        };
        self
    }

    /// Construct a concrete [`SpirvTarget`] directly from a single-owner
    /// [`DeviceSpec`], deriving `subgroup_size`, `max_smem_bytes`,
    /// `max_spirv_version` and [`SpirvCapFlags`] from
    /// `spec.{capabilities, limits, dialect_floor}`.
    ///
    /// Fails closed if `spec.dialect_floor` is not [`DialectVersionFloor::VulkanSpirv`]
    /// or if the SPIR-V version is below `(1, 5)` (Vulkan 1.2 floor).
    pub fn from_device_spec(spec: &'d DeviceSpec) -> Result<Self, String> {
        let DialectVersionFloor::VulkanSpirv {
            spirv_major,
            spirv_minor,
            ..
        } = spec.dialect_floor()
        else {
            return Err(format!(
                "SpirvTarget::from_device_spec requires DialectVersionFloor::VulkanSpirv, got {:?}",
                spec.dialect_floor()
            ));
        };
        let maj = u8::try_from(spirv_major)
            .map_err(|_| format!("invalid SPIR-V major version {spirv_major}"))?;
        let min = u8::try_from(spirv_minor)
            .map_err(|_| format!("invalid SPIR-V minor version {spirv_minor}"))?;
        if (maj, min) < (1, 5) {
            return Err(format!(
                "unsupported SPIR-V version {maj}.{min}; minimum supported floor is SPIR-V 1.5 (Vulkan 1.2)"
            ));
        }
        let caps = SpirvCapFlags::from_device_spec(spec);
        let subgroup_size = spec.capabilities().subgroup.fixed_width_or_scalar();
        let max_smem_bytes = spec.limits().max_smem_bytes_per_cta.max(1);
        Ok(Self {
            matrix_support: crate::MatrixSupport::Device(spec.capabilities()),
            subgroup_size,
            max_spirv_version: (maj, min),
            caps,
            max_smem_bytes,
            max_thread_scratch_bytes: Self::vulkan_1_2().max_thread_scratch_bytes,
        })
    }

    /// Construct a concrete [`SpirvTarget`] from `spec`, applying an optional
    /// scheduler-selected subgroup width (e.g. Wave32 vs Wave64 on RDNA3/4)
    /// after validating that `spec.capabilities().subgroup` legally admits it
    /// either as the fixed unpinned width or as a pinnable pipeline subgroup
    /// size (`VK_EXT_subgroup_size_control`).
    pub fn from_device_spec_with_subgroup_size(
        spec: &'d DeviceSpec,
        selected_subgroup_size: Option<u32>,
    ) -> Result<Self, String> {
        let mut target = Self::from_device_spec(spec)?;
        if let Some(sg) = selected_subgroup_size {
            let contract = &spec.capabilities().subgroup;
            if !contract.supports_fixed_width(sg) {
                return Err(format!(
                    "selected Vulkan subgroup size {sg} is not supported by device subgroup contract {contract:?}"
                ));
            }
            target.subgroup_size = sg;
        } else {
            // No selection means independent work. Do not turn the
            // discovery preference into a pipeline request.
            target.subgroup_size = spec.capabilities().subgroup
                .effective_unpinned_fixed_width().unwrap_or(1);
        }
        Ok(target)
    }
}
