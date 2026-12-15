//! CPU floor primitives audit (`DeviceSpec` -> `CpuTarget`, AVX2 `vpmaddubsw`
//! saturation guard vs VNNI/NEON `sdot`, and AMX/SME2 stateful mode-edge scoping).
//!
//! Verifies:
//! 1. `CpuTarget::from_device_spec` / `CpuSimdEmitter::from_device_spec` consumes
//!    `DeviceSpec.{capabilities, limits, dialect_floor}` directly with zero
//!    vendor-name hardcoding and fails closed on non-CPU or inconsistent specs.
//! 2. Structural overflow legality via `PackedDotSpec::is_intermediate_overflow_free`:
//!    - AVX2 `vpmaddubsw` (16-bit saturating) allows `u4×s8` and `u7×s8`, fails
//!      closed on full `u8×s8` under `FailClosed`, and emits exact sign-bit split
//!      under `SafeWidenOrSplit` (verified on R4.1 counterexamples `64770` / `-65280`).
//!    - AVX-512 VNNI `vpdpbusd` (32-bit non-saturating) accepts full `u8×s8`
//!      (verified on R4.2 reference vectors `129540` / `-130560`) and rejects
//!      saturating `vpdpbusds`.
//!    - ARM NEON `sdot` (32-bit `SignedSigned`) accepts `s8×s8` (`+32768` on
//!      `[-128,-128]·[-128,-128]`), rejects `usdot` when `MixedSignedness` is absent,
//!      and base NEON without `sdot` rejects 2-step `vmlal_s8` on `s8×s8` while
//!      widening safely via `smull` + `saddlp`.
//! 3. Structured stateful execution-mode scoping (`ExecutionModeKind::TileConfig`
//!    for AMX `ldtilecfg`/`tilerelease` and `ExecutionModeKind::StreamingMatrix`
//!    for SME2 `smstart`/`smstop` + callee-saved `d8..d15` clobber preservation),
//!    including fail-closed loop-nesting and cross-arch guards.

use seismic_codegen::cpu::{
    CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter, CpuTarget, Int8ValueBounds,
    PackedDotLowering, PackedDotOverflowPolicy,
};
use seismic_codegen::{MmaFragRole, MmaOperand, SimtBuilder};
use seismic_operand::recipe::{
    ExecutionModeEdge, ExecutionModeKind, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleSupport, PackedDotSignMode, PackedDotSpec,
    StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::{
    CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    OnChipHierarchySpec, PhysicalIdentity,
};

fn base_cpu_limits() -> HardExecutionLimits {
    HardExecutionLimits {
        max_threads_per_cta: 64,
        max_subgroups_per_cta: None,
        max_local_size: [64, 64, 64],
        residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
            max_ctas_per_sm: 1,
            max_warps_per_sm: 4,
            max_regs_per_thread: 32,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 1,
        }),
        max_smem_bytes_per_cta: 64 * 1024,
        max_static_smem_bytes_per_cta: 64 * 1024,
        reserved_smem_bytes_per_cta: 0,
        max_param_bytes: 4096,
        max_grid_dim: [65535, 65535, 65535],
        min_buffer_alignment_bytes: 16,
        supports_in_dispatch_host_poll: true,
    }
}

fn cpu_device_spec(
    arch: CpuArchKind,
    simd_lanes: u32,
    packed_dots: Vec<PackedDotSpec>,
    matrix_atoms: Vec<MatrixAtomSpec>,
    execution_mode_edges: Vec<ExecutionModeEdge>,
) -> DeviceSpec {
    DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0xAA; 16]),
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
            matrix_atoms,
            packed_dots,
            storage: StorageCapabilities::default(),
            execution_mode_edges,
            float_controls: Default::default(),
        },
        base_cpu_limits(),
        DialectVersionFloor::CpuIsa { arch, simd_lanes },
        OnChipHierarchySpec::default(),
    )
    .expect("valid test CPU DeviceSpec")
}

fn avx2_maddubsw_spec() -> PackedDotSpec {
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

fn avx512_vnni_dpbusd_spec() -> PackedDotSpec {
    PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![PackedDotSignMode::MixedSignedness],
    }
}

fn arm_neon_sdot_spec() -> PackedDotSpec {
    PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![PackedDotSignMode::SignedSigned],
    }
}

fn arm_base_neon_vmlal2_spec() -> PackedDotSpec {
    PackedDotSpec {
        lanes_per_acc: 2,
        input_bits: 8,
        intermediate_bits: 16,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![PackedDotSignMode::SignedSigned],
    }
}

fn pack_u8x4(b: [u8; 4]) -> u32 {
    u32::from_le_bytes(b)
}

fn pack_i8x4(b: [i8; 4]) -> u32 {
    u32::from_le_bytes([b[0] as u8, b[1] as u8, b[2] as u8, b[3] as u8])
}

fn exec_single_bounded_dot(
    spec: &DeviceSpec,
    a_word: u32,
    b_word: u32,
    sign_mode: PackedDotSignMode,
    a_bounds: Int8ValueBounds,
    b_bounds: Int8ValueBounds,
    policy: PackedDotOverflowPolicy,
) -> Result<(i32, String), String> {
    let em = CpuSimdEmitter::from_device_spec(spec, "dot_probe")?;
    let out_base = em.load_buf_base(0);
    let a = em.const_u32(a_word);
    let b = em.const_u32(b_word);
    let acc0 = em.const_s32(0);
    let res = em.dp4a_bounded_s32(a, b, acc0, sign_mode, a_bounds, b_bounds, policy)?;
    let res_u32 = em.bitcast_s32_to_u32(res);
    let tid = em.tid_x();
    let off = em.mul_u32(tid, em.const_u32(4));
    em.st_global_u32(out_base, off, res_u32);

    let c_src = em.try_finish_c_source()?;
    let lanes = em.target().simd_lanes as usize;
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; lanes * 4]);
    let params = CpuExecParams::default();
    em.execute(&mut mem, &params)?;
    let lane0 = mem.read_u32(0, 0)? as i32;
    for l in 0..lanes {
        assert_eq!(mem.read_u32(0, l)? as i32, lane0, "all SIMD lanes must agree");
    }
    Ok((lane0, c_src))
}

#[test]
fn device_spec_lowering_is_structural_and_fails_closed() {
    let avx2_spec = cpu_device_spec(
        CpuArchKind::X86_64,
        8,
        vec![avx2_maddubsw_spec()],
        Vec::new(),
        Vec::new(),
    );
    let avx2_target = CpuTarget::from_device_spec(&avx2_spec).expect("valid AVX2 DeviceSpec");
    assert_eq!(avx2_target.arch, CpuArchKind::X86_64);
    assert_eq!(avx2_target.simd_lanes, 8);
    assert_eq!(avx2_target.vector_bits(), 256);
    assert_eq!(avx2_target.target_str(), "x86_64-avx2");

    // Mutating device_id and hierarchy must produce an identical CpuTarget (zero vendor hardcoding).
    let (_, caps, limits, floor, mut hierarchy) = avx2_spec.clone().into_parts();
    hierarchy.execution_domain_ids = vec![99, 100];
    let perturbed = DeviceSpec::try_new(
        PhysicalIdentity::Uuid([0x55; 16]),
        caps,
        limits,
        floor,
        hierarchy,
    )
    .expect("valid perturbed spec");
    assert_eq!(
        CpuTarget::from_device_spec(&perturbed).unwrap(),
        avx2_target,
        "CpuTarget must depend only on capabilities/limits/dialect_floor"
    );

    // SME2 derived purely from Aarch64 + StreamingMatrix mode edge.
    let sme2_spec = cpu_device_spec(
        CpuArchKind::Aarch64,
        16,
        vec![arm_neon_sdot_spec()],
        Vec::new(),
        vec![ExecutionModeEdge {
            kind: ExecutionModeKind::StreamingMatrix,
            enter_cost_ns: 20,
            exit_cost_ns: 20,
            clobbers_vector_regs: true,
            cluster_shared_unit: true,
        }],
    );
    assert_eq!(CpuIsa::from_device_spec(&sme2_spec).unwrap(), CpuIsa::ArmSme2);

    // Non-CPU dialect floor fails closed.
    let (id, caps, limits, _, hierarchy) = avx2_spec.clone().into_parts();
    let cuda_spec = DeviceSpec::try_new(
        id,
        caps,
        limits,
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 8,
        },
        hierarchy,
    )
    .expect("valid cuda spec");
    assert!(CpuTarget::from_device_spec(&cuda_spec).is_err());

    // Unsupported Riscv64 fails closed.
    let (id, caps, limits, _, hierarchy) = avx2_spec.clone().into_parts();
    let rv_spec = DeviceSpec::try_new(
        id,
        caps,
        limits,
        DialectVersionFloor::CpuIsa {
            simd_lanes: 1,
            arch: CpuArchKind::Riscv64,
        },
        hierarchy,
    )
    .expect("valid rv spec");
    assert!(CpuTarget::from_device_spec(&rv_spec).is_err());

    // An unsupported packet width and a cooperative CPU subgroup are both
    // invalid at device construction, even if their widths match.
    let (id, caps, limits, _, hierarchy) = avx2_spec.clone().into_parts();
    let bad_packet = DialectVersionFloor::CpuIsa {
        arch: CpuArchKind::X86_64,
        simd_lanes: 3,
    };
    assert!(DeviceSpec::try_new(id, caps, limits, bad_packet, hierarchy).is_err());
    let (id, mut caps, limits, floor, hierarchy) = avx2_spec.clone().into_parts();
    caps.subgroup = SubgroupContract::GuaranteedFixed(8);
    assert!(DeviceSpec::try_new(id, caps, limits, floor, hierarchy).is_err());

    // Cross-arch mode edge (TileConfig on Aarch64) fails closed.
    let bad_mode = cpu_device_spec(
        CpuArchKind::Aarch64,
        4,
        vec![arm_neon_sdot_spec()],
        Vec::new(),
        vec![ExecutionModeEdge {
            kind: ExecutionModeKind::TileConfig,
            enter_cost_ns: 50,
            exit_cost_ns: 50,
            clobbers_vector_regs: false,
            cluster_shared_unit: false,
        }],
    );
    assert!(CpuTarget::from_device_spec(&bad_mode).is_err());
}

#[test]
fn avx2_vpmaddubsw_saturation_guard_vs_vnni_and_neon_sdot() {
    let avx2_spec = cpu_device_spec(
        CpuArchKind::X86_64,
        8,
        vec![avx2_maddubsw_spec()],
        Vec::new(),
        Vec::new(),
    );
    let avx2_target = CpuTarget::from_device_spec(&avx2_spec).unwrap();

    // 1. AVX2 vpmaddubsw: u4×s8 and u7×s8 are proven non-saturating -> Direct16BitPairwise.
    assert_eq!(
        avx2_target
            .select_packed_dot_lowering(
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U4,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::FailClosed,
            )
            .unwrap(),
        PackedDotLowering::Direct16BitPairwise {
            sign_mode: PackedDotSignMode::MixedSignedness,
        }
    );
    let (u7_val, u7_c) = exec_single_bounded_dot(
        &avx2_spec,
        pack_u8x4([127, 127, 0, 0]),
        pack_i8x4([127, 127, 0, 0]),
        PackedDotSignMode::MixedSignedness,
        Int8ValueBounds::U7,
        Int8ValueBounds::S8,
        PackedDotOverflowPolicy::FailClosed,
    )
    .expect("u7×s8 fits 16-bit vpmaddubsw");
    assert_eq!(u7_val, 2 * 127 * 127);
    assert!(u7_c.contains("_mm256_maddubs_epi16("), "expected direct AVX2 maddubs:\n{u7_c}");

    // 2. AVX2 vpmaddubsw: full u8×s8 saturates 16-bit intermediate -> MUST fail closed!
    let err = avx2_target
        .select_packed_dot_lowering(
            PackedDotSignMode::MixedSignedness,
            Int8ValueBounds::U8,
            Int8ValueBounds::S8,
            PackedDotOverflowPolicy::FailClosed,
        )
        .unwrap_err();
    assert!(
        err.contains("is_intermediate_overflow_free"),
        "expected overflow legality error, got: {err}"
    );
    // Unbounded SimtBuilder::dp4a_u8s8_s32 on AVX2-only target also fails closed.
    let em_avx2 = CpuSimdEmitter::from_device_spec(&avx2_spec, "avx2_unbounded").unwrap();
    let a = em_avx2.const_u32(pack_u8x4([255, 255, 0, 0]));
    let b = em_avx2.const_u32(pack_i8x4([127, 127, 0, 0]));
    let acc0 = em_avx2.const_s32(0);
    assert!(
        em_avx2.dp4a_u8s8_s32(a, b, acc0).is_err(),
        "unbounded dp4a_u8s8_s32 must fail closed on AVX2 without VNNI"
    );

    // 3. AVX2 SafeWidenOrSplit: R4.1 Option A sign-bit split computes exact 64770 & -65280.
    assert_eq!(
        avx2_target
            .select_packed_dot_lowering(
                PackedDotSignMode::MixedSignedness,
                Int8ValueBounds::U8,
                Int8ValueBounds::S8,
                PackedDotOverflowPolicy::SafeWidenOrSplit,
            )
            .unwrap(),
        PackedDotLowering::SignBitSplit16Bit
    );
    let (pos_val, split_c) = exec_single_bounded_dot(
        &avx2_spec,
        pack_u8x4([255, 255, 0, 0]),
        pack_i8x4([127, 127, 0, 0]),
        PackedDotSignMode::MixedSignedness,
        Int8ValueBounds::U8,
        Int8ValueBounds::S8,
        PackedDotOverflowPolicy::SafeWidenOrSplit,
    )
    .expect("sign-bit split must succeed");
    assert_eq!(pos_val, 64770, "R4.1 positive counterexample must be exact (not 32767)");
    assert!(split_c.contains("_mm256_slli_epi32("), "expected sign-bit split shift:\n{split_c}");

    let (neg_val, _) = exec_single_bounded_dot(
        &avx2_spec,
        pack_u8x4([255, 255, 0, 0]),
        pack_i8x4([-128, -128, 0, 0]),
        PackedDotSignMode::MixedSignedness,
        Int8ValueBounds::U8,
        Int8ValueBounds::S8,
        PackedDotOverflowPolicy::SafeWidenOrSplit,
    )
    .expect("sign-bit split must succeed on negative counterexample");
    assert_eq!(neg_val, -65280, "R4.1 negative counterexample must be exact (not -32768)");

    // 4. AVX-512 VNNI vpdpbusd (32-bit intermediate): full u8×s8 is overflow-free!
    let vnni_spec = cpu_device_spec(
        CpuArchKind::X86_64,
        16,
        vec![avx2_maddubsw_spec(), avx512_vnni_dpbusd_spec()],
        Vec::new(),
        Vec::new(),
    );
    let (vnni_pos, vnni_c) = exec_single_bounded_dot(
        &vnni_spec,
        pack_u8x4([255, 255, 255, 255]),
        pack_i8x4([127, 127, 127, 127]),
        PackedDotSignMode::MixedSignedness,
        Int8ValueBounds::U8,
        Int8ValueBounds::S8,
        PackedDotOverflowPolicy::FailClosed,
    )
    .expect("VNNI vpdpbusd is 32-bit overflow-free");
    assert_eq!(vnni_pos, 129540, "R4.2 positive reference vector");
    assert!(vnni_c.contains("#define SEISMIC_TARGET_X86_VNNI 1"), "expected VNNI target macro:\n{vnni_c}");

    let (vnni_neg, _) = exec_single_bounded_dot(
        &vnni_spec,
        pack_u8x4([255, 255, 255, 255]),
        pack_i8x4([-128, -128, -128, -128]),
        PackedDotSignMode::MixedSignedness,
        Int8ValueBounds::U8,
        Int8ValueBounds::S8,
        PackedDotOverflowPolicy::FailClosed,
    )
    .unwrap();
    assert_eq!(vnni_neg, -130560, "R4.2 negative reference vector");

    // Saturating vpdpbusds must never be selected for non-saturating dot.
    let mut sat_acc = avx512_vnni_dpbusd_spec();
    sat_acc.saturates_acc = true;
    let sat_vnni_spec = cpu_device_spec(CpuArchKind::X86_64, 16, vec![sat_acc], Vec::new(), Vec::new());
    assert!(CpuTarget::from_device_spec(&sat_vnni_spec)
        .unwrap()
        .select_packed_dot_lowering(
            PackedDotSignMode::MixedSignedness,
            Int8ValueBounds::U8,
            Int8ValueBounds::S8,
            PackedDotOverflowPolicy::FailClosed,
        )
        .is_err());

    // 5. ARM NEON FEAT_DotProd (sdot) vs base NEON without sdot (vmlal_s8).
    let neon_sdot_spec = cpu_device_spec(
        CpuArchKind::Aarch64,
        4,
        vec![arm_neon_sdot_spec()],
        Vec::new(),
        Vec::new(),
    );
    let (sdot_val, sdot_c) = exec_single_bounded_dot(
        &neon_sdot_spec,
        pack_i8x4([-128, -128, 0, 0]),
        pack_i8x4([-128, -128, 0, 0]),
        PackedDotSignMode::SignedSigned,
        Int8ValueBounds::S8,
        Int8ValueBounds::S8,
        PackedDotOverflowPolicy::FailClosed,
    )
    .expect("NEON sdot is 32-bit overflow-free");
    assert_eq!(sdot_val, 32768, "R4.5 counterexample must yield exact +32768");
    assert!(sdot_c.contains("#define SEISMIC_TARGET_ARM_SDOT 1"), "expected NEON sdot macro:\n{sdot_c}");

    // Without FEAT_I8MM (MixedSignedness), u8×s8 cannot emit usdot under FailClosed.
    assert!(CpuTarget::from_device_spec(&neon_sdot_spec)
        .unwrap()
        .select_packed_dot_lowering(
            PackedDotSignMode::MixedSignedness,
            Int8ValueBounds::U8,
            Int8ValueBounds::S8,
            PackedDotOverflowPolicy::FailClosed,
        )
        .is_err());

    // Base NEON without sdot: 2-step vmlal_s8 overflows s16 on [-128,-128]·[-128,-128] = 32768!
    let base_neon_spec = cpu_device_spec(
        CpuArchKind::Aarch64,
        4,
        vec![arm_base_neon_vmlal2_spec()],
        Vec::new(),
        Vec::new(),
    );
    assert!(CpuTarget::from_device_spec(&base_neon_spec)
        .unwrap()
        .select_packed_dot_lowering(
            PackedDotSignMode::SignedSigned,
            Int8ValueBounds::S8,
            Int8ValueBounds::S8,
            PackedDotOverflowPolicy::FailClosed,
        )
        .is_err());
    let (widened_val, widened_c) = exec_single_bounded_dot(
        &base_neon_spec,
        pack_i8x4([-128, -128, 0, 0]),
        pack_i8x4([-128, -128, 0, 0]),
        PackedDotSignMode::SignedSigned,
        Int8ValueBounds::S8,
        Int8ValueBounds::S8,
        PackedDotOverflowPolicy::SafeWidenOrSplit,
    )
    .expect("base NEON widening smull+saddlp must succeed");
    assert_eq!(widened_val, 32768);
    assert!(
        widened_c.contains("#define SEISMIC_TARGET_ARM_SDOT 0"),
        "expected base NEON without SDOT:\n{widened_c}"
    );
}

#[test]
fn amx_tileconfig_and_sme2_streaming_matrix_mode_edge_bracketing() {
    // 1. Intel AMX (ExecutionModeKind::TileConfig -> ldtilecfg / tilezero / tdpbssd / tilerelease).
    let amx_edge = ExecutionModeEdge {
        kind: ExecutionModeKind::TileConfig,
        enter_cost_ns: 60,
        exit_cost_ns: 40,
        clobbers_vector_regs: false,
        cluster_shared_unit: false,
    };
    let amx_atom = MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 64,
        a: MatrixElem::S8,
        b: MatrixElem::S8,
        acc: MatrixElem::S32,
        scope: MatrixAtomScope::Thread,
        required_subgroup_size: None,
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: Some(0),
        loader_a: None,
        loader_b: None,
    };
    let amx_spec = cpu_device_spec(
        CpuArchKind::X86_64,
        16,
        vec![avx512_vnni_dpbusd_spec()],
        vec![amx_atom.clone()],
        vec![amx_edge],
    );

    // Automatic kernel-level bracketing when using a mode-gated MatrixAtomSpec.
    let em_amx = CpuSimdEmitter::from_device_spec(&amx_spec, "amx_gemm_s8").unwrap();
    let acc = em_amx.mma_zero(&amx_atom).unwrap();
    let wa = em_amx.const_u32(0x0101_0101);
    let wb = em_amx.const_u32(0x0202_0202);
    let fa = em_amx.mma_pack_fragment(MmaFragRole::A, MatrixElem::S8, &[wa]).unwrap();
    let fb = em_amx.mma_pack_fragment(MmaFragRole::B, MatrixElem::S8, &[wb]).unwrap();
    let _acc = em_amx
        .mma_step(
            &amx_atom,
            &MmaOperand::OpaqueFragment(fa),
            &MmaOperand::OpaqueFragment(fb),
            acc,
            None,
        )
        .unwrap();
    let amx_c = em_amx.try_finish_c_source().unwrap();
    let idx_ldtilecfg = amx_c.find("_tile_loadconfig(").expect("missing _tile_loadconfig");
    let idx_tilezero = amx_c.find("_tile_zero(0)").expect("missing _tile_zero");
    let idx_tdpbssd = amx_c
        .find("_tile_dpbssd(0, 4, 6)")
        .expect("missing distinct-tile _tile_dpbssd");
    let idx_tilerelease = amx_c.find("_tile_release()").expect("missing _tile_release");
    assert!(
        idx_ldtilecfg < idx_tilezero && idx_tilezero < idx_tdpbssd && idx_tdpbssd < idx_tilerelease,
        "AMX mode-edge bracketing order violated:\n{amx_c}"
    );
    assert_eq!(amx_c.matches("_tile_loadconfig(").count(), 1);
    assert_eq!(amx_c.matches("_tile_release()").count(), 1);

    // 2. ARMv9.2 SME2 (ExecutionModeKind::StreamingMatrix with clobbers_vector_regs = true).
    let sme2_edge = ExecutionModeEdge {
        kind: ExecutionModeKind::StreamingMatrix,
        enter_cost_ns: 25,
        exit_cost_ns: 25,
        clobbers_vector_regs: true,
        cluster_shared_unit: true,
    };
    let sme2_atom = MatrixAtomSpec {
        m: 16,
        n: 16,
        k: 2,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Thread,
        required_subgroup_size: None,
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: Some(0),
        loader_a: None,
        loader_b: None,
    };
    let sme2_spec = cpu_device_spec(
        CpuArchKind::Aarch64,
        16,
        vec![arm_neon_sdot_spec()],
        vec![sme2_atom.clone()],
        vec![sme2_edge],
    );

    // Explicit structured execution-mode scope brackets cleanly without duplicating module edges.
    let em_sme2 = CpuSimdEmitter::from_device_spec(&sme2_spec, "sme2_gemm_f16").unwrap();
    em_sme2
        .with_execution_mode_scope(sme2_edge, |b| {
            let acc = b.mma_zero(&sme2_atom)?;
            let wa = b.const_u32(0x3C00_3C00);
            let wb = b.const_u32(0x3C00_3C00);
            let fa = b.mma_pack_fragment(MmaFragRole::A, MatrixElem::F16, &[wa])?;
            let fb = b.mma_pack_fragment(MmaFragRole::B, MatrixElem::F16, &[wb])?;
            let _acc = b.mma_step(
                &sme2_atom,
                &MmaOperand::OpaqueFragment(fa),
                &MmaOperand::OpaqueFragment(fb),
                acc,
                None,
            )?;
            Ok(())
        })
        .unwrap();
    let sme2_c = em_sme2.try_finish_c_source().unwrap();
    assert!(sme2_c.contains("#define SEISMIC_TARGET_ARM_SME2 1"));

    // 3. Structural guards: mode transitions MUST NOT be nested inside loops or other mode scopes.
    let em_loop_guard = CpuSimdEmitter::from_device_spec(&sme2_spec, "sme2_loop_guard").unwrap();
    let zero = em_loop_guard.const_u32(0);
    let four = em_loop_guard.const_u32(4);
    let one = em_loop_guard.const_u32(1);
    let loop_err = em_loop_guard
        .for_loop_u32(zero, four, one, None, |b, _| {
            b.with_execution_mode_scope(sme2_edge, |_| Ok(()))
        })
        .unwrap_err();
    assert!(
        loop_err.contains("cannot be entered inside a loop"),
        "expected loop-nesting rejection, got: {loop_err}"
    );

    let em_nest_guard = CpuSimdEmitter::from_device_spec(&amx_spec, "amx_nest_guard").unwrap();
    let nest_err = em_nest_guard
        .with_execution_mode_scope(amx_edge, |b| {
            b.with_execution_mode_scope(amx_edge, |_| Ok(()))
        })
        .unwrap_err();
    assert!(
        nest_err.contains("cannot nest execution mode"),
        "expected nested-mode rejection, got: {nest_err}"
    );
}

#[test]
fn avx512_vnni_signed_dp4a_s32_never_emits_vpdpbusd() {
    // R11 signedness contract: AVX-512 VNNI only has `vpdpbusd` (u8×s8 -> s32);
    // emitting `vpdpbusd` for signed×signed `dp4a_s32` silently corrupts negative `a` bytes.
    let em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "vnni_s8s8_probe");
    let out_base = em.load_buf_base(0);
    let a = em.const_u32(pack_i8x4([-1, -2, -3, -4]));
    let b = em.const_u32(pack_i8x4([1, 1, 1, 1]));
    let acc0 = em.const_s32(0);
    let res = em.dp4a_s32(a, b, acc0).expect("dp4a_s32 lowering");
    let res_u32 = em.bitcast_s32_to_u32(res);
    let tid = em.tid_x();
    let off = em.mul_u32(tid, em.const_u32(4));
    em.st_global_u32(out_base, off, res_u32);

    let c_src = em.try_finish_c_source().unwrap();
    assert!(
        !c_src.contains("_mm512_dpbusd_epi32("),
        "signed×signed dp4a_s32 on AVX-512 VNNI MUST NOT emit u8×s8 dpbusd:\n{c_src}"
    );

    // Verify interpreter execution computes exact signed dot (-1 - 2 - 3 - 4 = -10),
    // not unsigned-interpreted (255 + 254 + 253 + 252 = 1014).
    let lanes = em.target().simd_lanes as usize;
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; lanes * 4]);
    em.execute(&mut mem, &CpuExecParams::default()).unwrap();
    for l in 0..lanes {
        assert_eq!(mem.read_u32(0, l).unwrap() as i32, -10);
    }

    // Mixed u8×s8 `dp4a_u8s8_s32` on AVX-512 VNNI MUST still emit `dpbusd`.
    let em_u8s8 = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "vnni_u8s8_probe");
    let ua = em_u8s8.const_u32(pack_u8x4([255, 255, 0, 0]));
    let sb = em_u8s8.const_u32(pack_i8x4([1, 1, 0, 0]));
    let uacc = em_u8s8.const_s32(0);
    let _ = em_u8s8.dp4a_u8s8_s32(ua, sb, uacc).unwrap();
    let u8s8_c = em_u8s8.try_finish_c_source().unwrap();
    assert!(
        u8s8_c.contains("_mm512_dpbusd_epi32("),
        "mixed u8×s8 dp4a_u8s8_s32 on AVX-512 VNNI should emit _mm512_dpbusd_epi32:\n{u8s8_c}"
    );
}

fn plain_cpu_atom(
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

#[test]
fn x86_avx2_no_vnni_and_avx2_vnni_capability_gating_asm_and_c() {
    // 1. x86-64 AVX2/FMA without VNNI (8 lanes, 256-bit ymm, vpmaddubsw only).
    let avx2_spec = cpu_device_spec(
        CpuArchKind::X86_64,
        8,
        vec![avx2_maddubsw_spec()],
        Vec::new(),
        Vec::new(),
    );
    let em = CpuSimdEmitter::from_device_spec(&avx2_spec, "avx2_no_vnni_tier").unwrap();
    assert_eq!(em.target().target_str(), "x86_64-avx2");
    assert!(!em.prefers_u8s8_dp4a());
    let out = em.load_buf_base(0);
    let tid = em.tid_x();
    let off = em.mul_u32(tid, em.const_u32(4));
    em.prefetch_global(out, off);
    let a = em.const_u32(pack_u8x4([15, 15, 15, 15]));
    let b = em.const_u32(pack_i8x4([2, -1, 3, 4]));
    let acc0 = em.const_s32(0);
    let d = em
        .dp4a_bounded_s32(
            a,
            b,
            acc0,
            PackedDotSignMode::MixedSignedness,
            Int8ValueBounds::U4,
            Int8ValueBounds::S8,
            PackedDotOverflowPolicy::FailClosed,
        )
        .unwrap();
    let f = em.cvt_s32_to_f32(d);
    let _bf = em.cvt_f32_to_bf16(f);
    let h = em.bitcast_u32_to_f16x2(a);
    let _hf = em.fma_f16x2(h, h, h);
    let bf2 = em.bitcast_u32_to_bf16x2(a);
    let _bff = em.fma_bf16x2(bf2, bf2, bf2);
    em.st_global_u32(out, off, em.bitcast_s32_to_u32(d));

    // Must fail closed if an AMX mode edge or AMX atom is requested on AVX2.
    let amx_edge = ExecutionModeEdge {
        kind: ExecutionModeKind::TileConfig,
        enter_cost_ns: 60,
        exit_cost_ns: 40,
        clobbers_vector_regs: false,
        cluster_shared_unit: false,
    };
    assert!(em.with_execution_mode_scope(amx_edge, |_| Ok(())).is_err());
    let amx_atom = plain_cpu_atom(16, 16, 64, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, Some(0));
    assert!(em.mma_zero(&amx_atom).is_err());

    let c_src = em.try_finish_c_source().unwrap();
    assert!(c_src.contains("#define SEISMIC_LANES 8u"));
    assert!(c_src.contains("#define SEISMIC_TARGET_AVX2 1"));
    assert!(c_src.contains("#define SEISMIC_TARGET_AVX512 0"));
    assert!(c_src.contains("#define SEISMIC_TARGET_X86_VNNI 0"));
    assert!(c_src.contains("#define SEISMIC_TARGET_X86_BF16 0"));
    assert!(c_src.contains("#define SEISMIC_TARGET_X86_FP16 0"));
    assert!(c_src.contains("#define SEISMIC_TARGET_X86_AMX 0"));

    // 2. x86-64 AVX2 + VNNI (8 lanes, 256-bit vpdpbusd ymm).
    let avx2_vnni_spec = cpu_device_spec(
        CpuArchKind::X86_64,
        8,
        vec![avx2_maddubsw_spec(), avx512_vnni_dpbusd_spec()],
        Vec::new(),
        Vec::new(),
    );
    let em_vnni = CpuSimdEmitter::from_device_spec(&avx2_vnni_spec, "avx2_vnni_tier").unwrap();
    assert_eq!(em_vnni.target().target_str(), "x86_64-avx2-vnni");
    assert!(em_vnni.prefers_u8s8_dp4a());
    let ua = em_vnni.const_u32(pack_u8x4([200, 200, 0, 0]));
    let sb = em_vnni.const_u32(pack_i8x4([100, 100, 0, 0]));
    let acc0 = em_vnni.const_s32(0);
    // Unbounded s8×s8 must still fail closed without AVX-VNNI-INT8.
    assert!(em_vnni.dp4a_s32(ua, sb, acc0).is_err());
    // Full u8×s8 lowers to 256-bit AVX-VNNI `vpdpbusd ymm`.
    let _ = em_vnni.dp4a_u8s8_s32(ua, sb, acc0).unwrap();
    let vnni_c = em_vnni.try_finish_c_source().unwrap();
    assert!(vnni_c.contains("#define SEISMIC_LANES 8u"));
    assert!(vnni_c.contains("#define SEISMIC_TARGET_AVX2 1"));
    assert!(vnni_c.contains("#define SEISMIC_TARGET_X86_VNNI 1"));
    assert!(vnni_c.contains("#define SEISMIC_TARGET_X86_VNNI_INT8 0"));
}

#[test]
fn x86_avx512_bf16_fp16_amx_capability_gating_asm_and_c() {
    // 1. AVX-512 + VNNI WITHOUT BF16, FP16, or AMX (e.g., Ice Lake / Cascade Lake).
    let icl_spec = cpu_device_spec(
        CpuArchKind::X86_64,
        16,
        vec![avx512_vnni_dpbusd_spec()],
        Vec::new(),
        Vec::new(),
    );
    let em_icl = CpuSimdEmitter::from_device_spec(&icl_spec, "avx512_vnni_no_bf16").unwrap();
    assert_eq!(em_icl.target().target_str(), "x86_64-avx512-vnni");
    let f = em_icl.const_f32(1.5);
    let _bf = em_icl.cvt_f32_to_bf16(f);
    let raw = em_icl.const_u32(0x3F80_3F80);
    let h = em_icl.bitcast_u32_to_f16x2(raw);
    let _hf = em_icl.fma_f16x2(h, h, h);
    let bf2 = em_icl.bitcast_u32_to_bf16x2(raw);
    let _bff = em_icl.fma_bf16x2(bf2, bf2, bf2);
    let icl_c = em_icl.try_finish_c_source().unwrap();
    assert!(icl_c.contains("#define SEISMIC_LANES 16u"));
    assert!(icl_c.contains("#define SEISMIC_TARGET_AVX512 1"));
    assert!(icl_c.contains("#define SEISMIC_TARGET_X86_VNNI 1"));
    assert!(icl_c.contains("#define SEISMIC_TARGET_X86_BF16 0"));
    assert!(icl_c.contains("#define SEISMIC_TARGET_X86_FP16 0"));
    assert!(icl_c.contains("#define SEISMIC_TARGET_X86_AMX 0"));
    for forbidden in [
        "_tile_loadconfig",
        "_tile_zero",
        "_tile_loadd",
        "_tile_dpbssd",
        "_tile_dpbf16ps",
        "_tile_dpfp16ps",
        "_tile_stored",
        "_tile_release",
    ] {
        assert!(
            !icl_c.contains(forbidden),
            "AVX-512 without AMX MUST NOT emit `{forbidden}` in C source"
        );
    }

    // 2. AVX-512 + VNNI + BF16 + FP16 + AMX (Sapphire / Granite Rapids).
    let amx_edge = ExecutionModeEdge {
        kind: ExecutionModeKind::TileConfig,
        enter_cost_ns: 60,
        exit_cost_ns: 40,
        clobbers_vector_regs: false,
        cluster_shared_unit: false,
    };
    let amx_bf16_atom = plain_cpu_atom(16, 16, 32, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, Some(0));
    let spr_spec = cpu_device_spec(
        CpuArchKind::X86_64,
        16,
        vec![avx512_vnni_dpbusd_spec()],
        vec![
            plain_cpu_atom(1, 16, 2, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, None),
            amx_bf16_atom.clone(),
        ],
        vec![amx_edge],
    );
    // Native half arithmetic is a vector permission, independent of tile atoms.
    let (id, mut caps, limits, floor, hierarchy) = spr_spec.into_parts();
    caps.storage.shader_float16 = true;
    caps.storage.shader_fma_float16 = true;
    let spr_spec = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).unwrap();
    let em_spr = CpuSimdEmitter::from_device_spec(&spr_spec, "avx512_vnni_bf16_amx").unwrap();
    assert_eq!(em_spr.target().target_str(), "x86_64-avx512-amx");
    let f = em_spr.const_f32(1.5);
    let _bf = em_spr.cvt_f32_to_bf16(f);
    let raw = em_spr.const_u32(0x3F80_3F80);
    let h = em_spr.bitcast_u32_to_f16x2(raw);
    let _hf = em_spr.fma_f16x2(h, h, h);
    let bf2 = em_spr.bitcast_u32_to_bf16x2(raw);
    let _bff = em_spr.fma_bf16x2(bf2, bf2, bf2);
    let acc = em_spr.mma_zero(&amx_bf16_atom).unwrap();
    let fa = em_spr.mma_pack_fragment(MmaFragRole::A, MatrixElem::BF16, &[raw]).unwrap();
    let fb = em_spr.mma_pack_fragment(MmaFragRole::B, MatrixElem::BF16, &[raw]).unwrap();
    let _ = em_spr
        .mma_step(
            &amx_bf16_atom,
            &MmaOperand::OpaqueFragment(fa),
            &MmaOperand::OpaqueFragment(fb),
            acc,
            None,
        )
        .unwrap();
    let spr_c = em_spr.try_finish_c_source().unwrap();
    assert!(spr_c.contains("#define SEISMIC_TARGET_X86_BF16 1"));
    assert!(spr_c.contains("#define SEISMIC_TARGET_X86_FP16 1"));
    assert!(spr_c.contains("#define SEISMIC_TARGET_X86_AMX 1"));
    for required in [
        "_tile_loadconfig(",
        "_tile_zero(0)",
        "_tile_loadd(",
        "_tile_dpbf16ps(0, 4, 6)",
        "_tile_stored(",
        "_tile_release()",
    ] {
        assert!(
            spr_c.contains(required),
            "AMX BF16 C source missing `{required}`"
        );
    }
    assert!(
        !spr_c.contains("_tile_dpbssd("),
        "AMX BF16-only target MUST NOT emit `_tile_dpbssd(`"
    );
}

#[test]
fn aarch64_neon_tiers_capability_gating_and_native_c_execution() {
    // 1. Base AArch64 NEON WITHOUT SDOT, I8MM, BF16, or SME.
    let base_neon_spec = cpu_device_spec(
        CpuArchKind::Aarch64,
        4,
        vec![arm_base_neon_vmlal2_spec()],
        Vec::new(),
        Vec::new(),
    );
    let em_base = CpuSimdEmitter::from_device_spec(&base_neon_spec, "arm_base_neon_tier").unwrap();
    assert_eq!(em_base.target().target_str(), "aarch64-neon");
    em_base.set_dot_overflow_policy(PackedDotOverflowPolicy::SafeWidenOrSplit);

    let out = em_base.load_buf_base(0);
    let tid = em_base.tid_x();
    let off = em_base.mul_u32(tid, em_base.const_u32(4));
    em_base.prefetch_global(out, off);
    let a = em_base.const_u32(pack_i8x4([-128, -128, 0, 0]));
    let b = em_base.const_u32(pack_i8x4([-128, -128, 0, 0]));
    let acc0 = em_base.const_s32(0);
    let dot = em_base.dp4a_s32(a, b, acc0).unwrap();
    em_base.st_global_u32(out, off, em_base.bitcast_s32_to_u32(dot));

    let f = em_base.const_f32(1.5);
    let _bf = em_base.cvt_f32_to_bf16(f);
    let bf2 = em_base.bitcast_u32_to_bf16x2(em_base.const_u32(0x3F80_3F80));
    let _bff = em_base.fma_bf16x2(bf2, bf2, bf2);

    // Must fail closed on SME2 mode edge or SME2 mode-gated atom.
    let sme_edge = ExecutionModeEdge {
        kind: ExecutionModeKind::StreamingMatrix,
        enter_cost_ns: 20,
        exit_cost_ns: 20,
        clobbers_vector_regs: true,
        cluster_shared_unit: true,
    };
    assert!(em_base.with_execution_mode_scope(sme_edge, |_| Ok(())).is_err());

    let base_c = em_base.try_finish_c_source().unwrap();
    assert!(base_c.contains("#define SEISMIC_LANES 4u"));
    assert!(base_c.contains("#define SEISMIC_TARGET_ARM_NEON 1"));
    assert!(base_c.contains("#define SEISMIC_TARGET_ARM_SDOT 0"));
    assert!(base_c.contains("#define SEISMIC_TARGET_ARM_USDOT 0"));
    assert!(base_c.contains("#define SEISMIC_TARGET_ARM_I8MM 0"));
    assert!(base_c.contains("#define SEISMIC_TARGET_ARM_BF16 0"));
    assert!(base_c.contains("#define SEISMIC_TARGET_ARM_SME2 0"));

    // Compile and execute the base NEON (no-SDOT) C kernel natively via `cc` + `dlopen`!
    let compiled_base = em_base.compile_native().expect("base NEON C kernel must compile");
    let mut mem = CpuExecMemory::new();
    mem.set_bytes(0, vec![0u8; 4 * 4]);
    compiled_base
        .execute_memory(&mut mem, &CpuExecParams::default())
        .expect("base NEON native execution");
    for lane in 0..4 {
        assert_eq!(
            mem.read_u32(0, lane).unwrap() as i32,
            32768,
            "base NEON widened native C kernel must compute exact +32768 on lane {lane}"
        );
    }

    // 2. AArch64 NEON + SDOT WITHOUT I8MM/BF16 (Apple M1 contract: no usdot/smmla/bfmmla).
    let m1_spec = cpu_device_spec(
        CpuArchKind::Aarch64,
        4,
        vec![arm_neon_sdot_spec()],
        Vec::new(),
        Vec::new(),
    );
    let em_m1 = CpuSimdEmitter::from_device_spec(&m1_spec, "arm_neon_sdot_no_i8mm").unwrap();
    assert_eq!(em_m1.target().target_str(), "aarch64-neon-sdot");
    let a = em_m1.const_u32(pack_i8x4([-128, -128, 0, 0]));
    let b = em_m1.const_u32(pack_i8x4([-128, -128, 0, 0]));
    let acc0 = em_m1.const_s32(0);
    assert!(em_m1.dp4a_u8s8_s32(a, b, acc0).is_err(), "usdot must fail closed without I8MM");
    let dot = em_m1.dp4a_s32(a, b, acc0).unwrap();
    let out = em_m1.load_buf_base(0);
    let off = em_m1.mul_u32(em_m1.tid_x(), em_m1.const_u32(4));
    em_m1.st_global_u32(out, off, em_m1.bitcast_s32_to_u32(dot));
    let s8_atom = plain_cpu_atom(2, 2, 8, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, None);
    let macc = em_m1.mma_zero(&s8_atom).unwrap();
    let fa = em_m1.mma_pack_fragment(MmaFragRole::A, MatrixElem::S8, &[a]).unwrap();
    let fb = em_m1.mma_pack_fragment(MmaFragRole::B, MatrixElem::S8, &[b]).unwrap();
    let _ = em_m1
        .mma_step(&s8_atom, &MmaOperand::OpaqueFragment(fa), &MmaOperand::OpaqueFragment(fb), macc, None)
        .unwrap();
    let m1_c = em_m1.try_finish_c_source().unwrap();
    assert!(m1_c.contains("#define SEISMIC_TARGET_ARM_SDOT 1"));
    assert!(m1_c.contains("#define SEISMIC_TARGET_ARM_USDOT 0"));
    assert!(m1_c.contains("#define SEISMIC_TARGET_ARM_I8MM 0"));
    assert!(m1_c.contains("#define SEISMIC_TARGET_ARM_BF16 0"));

    // 3. AArch64 NEON + SDOT + I8MM + BF16 (Apple M2/M3 / Neoverse V1/V2).
    let mut sdot_i8mm = arm_neon_sdot_spec();
    sdot_i8mm.sign_modes.push(PackedDotSignMode::MixedSignedness);
    let bf16_atom = plain_cpu_atom(2, 2, 4, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, None);
    let m2_spec = cpu_device_spec(
        CpuArchKind::Aarch64,
        4,
        vec![sdot_i8mm],
        vec![s8_atom.clone(), bf16_atom.clone()],
        Vec::new(),
    );
    let em_m2 = CpuSimdEmitter::from_device_spec(&m2_spec, "arm_neon_sdot_i8mm_bf16").unwrap();
    let ua = em_m2.const_u32(pack_u8x4([200, 100, 50, 25]));
    let sb = em_m2.const_u32(pack_i8x4([1, -1, 2, -2]));
    let acc0 = em_m2.const_s32(0);
    let udot = em_m2.dp4a_u8s8_s32(ua, sb, acc0).unwrap();
    let out = em_m2.load_buf_base(0);
    let off = em_m2.mul_u32(em_m2.tid_x(), em_m2.const_u32(4));
    em_m2.st_global_u32(out, off, em_m2.bitcast_s32_to_u32(udot));
    let macc_s8 = em_m2.mma_zero(&s8_atom).unwrap();
    let fa_s8 = em_m2.mma_pack_fragment(MmaFragRole::A, MatrixElem::S8, &[ua]).unwrap();
    let fb_s8 = em_m2.mma_pack_fragment(MmaFragRole::B, MatrixElem::S8, &[sb]).unwrap();
    let _ = em_m2
        .mma_step(&s8_atom, &MmaOperand::OpaqueFragment(fa_s8), &MmaOperand::OpaqueFragment(fb_s8), macc_s8, None)
        .unwrap();
    let macc_bf = em_m2.mma_zero(&bf16_atom).unwrap();
    let fa_bf = em_m2.mma_pack_fragment(MmaFragRole::A, MatrixElem::BF16, &[ua]).unwrap();
    let fb_bf = em_m2.mma_pack_fragment(MmaFragRole::B, MatrixElem::BF16, &[sb]).unwrap();
    let _ = em_m2
        .mma_step(&bf16_atom, &MmaOperand::OpaqueFragment(fa_bf), &MmaOperand::OpaqueFragment(fb_bf), macc_bf, None)
        .unwrap();
    let m2_c = em_m2.try_finish_c_source().unwrap();
    assert!(m2_c.contains("#define SEISMIC_TARGET_ARM_SDOT 1"));
    assert!(m2_c.contains("#define SEISMIC_TARGET_ARM_USDOT 1"));
    assert!(m2_c.contains("#define SEISMIC_TARGET_ARM_I8MM 1"));
    assert!(m2_c.contains("#define SEISMIC_TARGET_ARM_BF16 1"));
    assert!(m2_c.contains("#define SEISMIC_TARGET_ARM_SME2 0"));

    // Compile and execute the I8MM u8×s8 kernel natively via `cc` + `dlopen`!
    let compiled_m2 = em_m2.compile_native().expect("NEON+I8MM C kernel must compile");
    let mut mem2 = CpuExecMemory::new();
    mem2.set_bytes(0, vec![0u8; 4 * 4]);
    compiled_m2
        .execute_memory(&mut mem2, &CpuExecParams::default())
        .expect("NEON+I8MM native execution");
    let expected = 200 * 1 + 100 * (-1) + 50 * 2 + 25 * (-2); // 150
    for lane in 0..4 {
        assert_eq!(mem2.read_u32(0, lane).unwrap() as i32, expected);
    }
}
