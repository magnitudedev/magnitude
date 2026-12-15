//! Explicit SIMD permissions for CPU lowering.

use super::CpuIsa;

/// SIMD capabilities reported by the host backend or an explicit offline target.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuDeviceInfo {
    pub arch: &'static str,
    /// Runtime-probed [`CpuIsa`] supported by this host CPU for [`super::CpuSimdEmitter`],
    /// or `None` when the host lacks the required SIMD ISA features.
    pub isa: Option<CpuIsa>,
    pub logical_cores: usize,
    pub physical_cores: usize,
    pub has_avx512vnni: bool,
    pub has_avx512f: bool,
    pub has_avx512fp16: bool,
    pub has_avx512bf16: bool,
    pub has_avx2: bool,
    pub has_neon: bool,
    pub has_neon_dotprod: bool,
    pub has_neon_i8mm: bool,
    pub has_neon_fp16: bool,
}

impl CpuDeviceInfo {
    /// Select the highest supported [`CpuIsa`] from probed x86-64 feature flags.
    pub const fn select_x86_isa(
        has_avx512vnni: bool,
        has_avx512f: bool,
        _has_avx2: bool,
    ) -> Option<CpuIsa> {
        if has_avx512vnni && has_avx512f {
            Some(CpuIsa::X86Avx512Vnni)
        } else {
            None
        }
    }

    /// Select the highest supported [`CpuIsa`] from probed AArch64 feature flags.
    pub const fn select_aarch64_isa(
        has_neon: bool,
        has_neon_dotprod: bool,
        _has_neon_i8mm: bool,
    ) -> Option<CpuIsa> {
        if has_neon && has_neon_dotprod {
            Some(CpuIsa::ArmNeonSdot)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isa_selection_reflects_probed_features_without_hardcoding() {
        assert_eq!(
            CpuDeviceInfo::select_x86_isa(true, true, true),
            Some(CpuIsa::X86Avx512Vnni)
        );
        // AVX-512F without VNNI or AVX2-only must not claim AVX-512 VNNI.
        assert_eq!(CpuDeviceInfo::select_x86_isa(false, true, true), None);
        assert_eq!(CpuDeviceInfo::select_x86_isa(false, false, true), None);
        assert_eq!(CpuDeviceInfo::select_x86_isa(false, false, false), None);

        assert_eq!(
            CpuDeviceInfo::select_aarch64_isa(true, true, false),
            Some(CpuIsa::ArmNeonSdot)
        );
        assert_eq!(
            CpuDeviceInfo::select_aarch64_isa(true, true, true),
            Some(CpuIsa::ArmNeonSdot)
        );
        // NEON without dotprod must not claim ArmNeonSdot.
        assert_eq!(CpuDeviceInfo::select_aarch64_isa(true, false, false), None);
        assert_eq!(CpuDeviceInfo::select_aarch64_isa(false, false, false), None);
    }

    #[test]
    fn cpu_permissions_follow_features_and_packet_width() {
        use crate::cpu::{CpuSimdEmitter, CpuTarget};
        use crate::SimtBuilder;
        use seismic_operand::recipe::PackedDotSignMode::UnsignedUnsigned;

        let arm = CpuDeviceInfo {
            arch: "aarch64",
            has_neon: true,
            has_neon_dotprod: true,
            ..Default::default()
        };
        let dot = CpuTarget::from_probe(&arm).unwrap();
        assert_eq!(dot, CpuTarget::from_isa(CpuIsa::ArmNeonSdot));
        assert!(dot.has_arm_sdot() && dot.has_packed_dot_32bit(UnsignedUnsigned));
        assert!(!dot.has_arm_usdot() && !dot.has_arm_smmla());
        assert!(!dot.has_arm_bfmmla() && !dot.native_f16_fma);
        let e = CpuSimdEmitter::with_target(dot, "arm_dot_only");
        let x = e.const_u32(0);
        let h = e.bitcast_u32_to_f16x2(x);
        let _ = e.fma_f16x2(h, h, h);
        let _ = e.dp4a_u8s8_s32(x, x, e.const_s32(0)).unwrap();
        let c_src = e.try_finish_c_source().unwrap();
        assert!(c_src.contains("#define SEISMIC_TARGET_ARM_SDOT 1"));
        assert!(c_src.contains("#define SEISMIC_TARGET_ARM_USDOT 0"));

        let i8mm = CpuTarget::from_probe(&CpuDeviceInfo {
            has_neon_dotprod: false,
            has_neon_i8mm: true,
            ..arm
        }).unwrap();
        assert!(i8mm.has_arm_usdot() && !i8mm.has_arm_smmla());
        assert!(!i8mm.has_arm_sdot() && !i8mm.has_arm_bfmmla());

        let x86 = CpuDeviceInfo {
            arch: "x86_64",
            has_avx512vnni: true,
            has_avx512f: true,
            ..Default::default()
        };
        let vnni = CpuTarget::from_probe(&x86).unwrap();
        assert_eq!(vnni, CpuTarget::from_isa(CpuIsa::X86Avx512Vnni));
        assert!(vnni.has_x86_vnni_u8s8() && !vnni.has_x86_vnni_s8s8());
        assert!(!vnni.has_x86_avx512_bf16() && !vnni.has_x86_avx512_fp16());

        for (avx2, width) in [(false, 4), (true, 8)] {
            let target = CpuTarget::from_probe(&CpuDeviceInfo {
                has_avx512f: false,
                has_avx2: avx2,
                ..x86
            }).unwrap();
            assert!(!target.has_x86_vnni_u8s8());
            let e = CpuSimdEmitter::with_target(target, "narrow_x86");
            assert_eq!(e.native_simd_lanes(), width);
            assert_eq!(e.subgroup_size(), width);
            let source = e.try_finish_c_source().unwrap();
            assert!(source.contains(&format!("#define SEISMIC_LANES {width}u")));
            assert!(source.contains("const uint32_t narrow_x86__lanes = SEISMIC_LANES"));
            assert!(source.contains("#define SEISMIC_TARGET_AVX512 0"));
            assert!(e.try_finish().is_err());
        }
    }

    #[test]
    fn cpu_permissions_reject_inexact_dot_witnesses() {
        use crate::cpu::{CpuTarget, Int8ValueBounds, PackedDotOverflowPolicy};
        use seismic_operand::recipe::PackedDotSignMode::SignedSigned;

        for case in 0..5 {
            let mut target = CpuTarget::from_isa(CpuIsa::ArmNeonSdot);
            let dot = &mut target.packed_dots[0];
            match case {
                0 => dot.packed_4x8_input = false,
                1 => dot.lanes_per_acc = 2,
                2 => dot.saturates_intermediate = true,
                3 => dot.saturates_acc = true,
                _ => dot.hardware_accelerated = false,
            }
            assert!(!target.has_arm_sdot());
            assert!(target.select_packed_dot_lowering(
                SignedSigned,
                Int8ValueBounds::S8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::FailClosed,
            ).is_err());
        }
    }
}
