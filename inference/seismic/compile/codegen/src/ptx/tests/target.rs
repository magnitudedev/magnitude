use super::*;

#[test]
fn device_matrix_atom_cuda_intersects_exact_tuple_with_driver_and_sm() {
    let fp8 = test_matrix_atom(
        16,
        8,
        32,
        MatrixElem::F8E4M3,
        MatrixElem::F8E4M3,
        MatrixElem::F32,
        MatrixScaleSupport::None,
    );
    let mixed = MatrixAtomSpec {
        b: MatrixElem::F8E5M2,
        ..fp8.clone()
    };
    let make = |sm_arch, ptx_minor| {
        cuda_test_device(
            DialectVersionFloor::CudaPtx {
                sm_arch,
                ptx_major: 8,
                ptx_minor,
            },
            vec![fp8.clone()],
        )
    };
    let device = make(89, 4);
    let target = PtxTarget::from_device_spec(&device).unwrap();
    let emit = PtxEmitter::new(target, "cuda_exact_set", DirectLaunchAbi::new(1, 0));
    emit.mma_zero(&fp8).unwrap();
    assert!(validate_matrix_atom(PtxTarget::SM89, &mixed).is_ok());
    assert!(!emit.supports_matrix_atom(&mixed));
    assert!(emit.mma_zero(&mixed).is_err());
    for unadvertised in [make(90, 4), make(100, 7)] {
        let target = PtxTarget::from_device_spec(&unadvertised).unwrap();
        let emit = PtxEmitter::new(target, "cuda_scope", DirectLaunchAbi::new(1, 0));
        assert!(!emit.supports_wgmma());
    }
    for rejected in [make(86, 4), make(89, 3)] {
        let target = PtxTarget::from_device_spec(&rejected).unwrap();
        assert!(validate_matrix_atom(target.with_driver_max_ptx(8, 7), &fp8).is_err());
    }
}

#[test]
fn ptx_target_from_device_spec_derives_sm_and_ptx_version() {
    use seismic_operand::{
        DeviceCapabilities, HardExecutionLimits, OnChipHierarchySpec, PhysicalIdentity,
    };

    let make_spec = |dialect_floor| cuda_test_device(dialect_floor, vec![]);

    let sm120_spec = make_spec(DialectVersionFloor::CudaPtx {
        sm_arch: 120,
        ptx_major: 8,
        ptx_minor: 7,
    });
    let sm120 = PtxTarget::from_device_spec(&sm120_spec).expect("sm_120 PTX 8.7");
    assert_eq!(sm120.sm_code(), 120);
    assert_eq!(sm120.driver_max_ptx(), (8, 7));
    assert_eq!(sm120.max_param_bytes(), 4096);
    assert_eq!(sm120.max_smem_bytes(), 49_152);

    let sm86_default_spec = make_spec(DialectVersionFloor::CudaPtx {
        sm_arch: 86,
        ptx_major: 0,
        ptx_minor: 0,
    });
    let sm86_default = PtxTarget::from_device_spec(&sm86_default_spec).expect("sm_86 baseline");
    assert_eq!(sm86_default.sm_code(), 86);
    assert_eq!(sm86_default.driver_max_ptx(), (7, 1));

    // Carry CUDA 12.1+ 32_764-byte max_param_bytes and custom max_smem_bytes_per_cta
    // from DeviceSpec and enforce them in try_finish_module.
    let cuda121_spec = DeviceSpec::try_new(
        PhysicalIdentity::Registry(2),
        DeviceCapabilities::default(),
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(
                seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 32,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 256,
                },
            ),
            max_smem_bytes_per_cta: 65_536,
            max_static_smem_bytes_per_cta: 49_152,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 32_764,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 120,
            ptx_major: 8,
            ptx_minor: 7,
        },
        OnChipHierarchySpec::default(),
    )
    .expect("valid CUDA 12.1+ DeviceSpec");
    let sm120_cuda121 = PtxTarget::from_device_spec(&cuda121_spec).expect("sm_120 CUDA 12.1+");
    assert_eq!(sm120_cuda121.max_param_bytes(), 32_764);
    assert_eq!(sm120_cuda121.max_smem_bytes(), 65_536);

    // 5120 bytes of runtime words (> 4096 default, <= 32_764 DeviceSpec):
    // accepted on sm120_cuda121, rejected on default PtxTarget::SM120.
    let big_abi = DirectLaunchAbi::new(1, 5120 / 8);
    let ok_emitter = PtxEmitter::new(sm120_cuda121, "big_params_ok", big_abi);
    assert!(ok_emitter.try_finish_module().is_ok());

    let fail_default_emitter = PtxEmitter::new(PtxTarget::SM120, "big_params_fail", big_abi);
    assert!(fail_default_emitter.try_finish_module().is_err());

    // Shared memory 80 KiB (<= 99 KiB SM120 arch default, > 64 KiB DeviceSpec):
    // rejected on sm120_cuda121, accepted on default PtxTarget::SM120.
    let smem_fail = PtxEmitter::new(sm120_cuda121, "smem_over_spec", DirectLaunchAbi::new(1, 0));
    let _ = smem_fail.shared_alloc("tile", 16, 80 * 1024);
    assert!(smem_fail.try_finish_module().is_err());

    let smem_ok = PtxEmitter::new(
        PtxTarget::SM120,
        "smem_under_arch",
        DirectLaunchAbi::new(1, 0),
    );
    let _ = smem_ok.shared_alloc("tile", 16, 80 * 1024);
    assert!(smem_ok.try_finish_module().is_ok());

    // Fail closed on < sm_70 or non-CUDA dialect floor.
    assert!(
        PtxTarget::from_device_spec(&make_spec(DialectVersionFloor::CudaPtx {
            sm_arch: 61,
            ptx_major: 7,
            ptx_minor: 0,
        }))
        .is_err()
    );
    assert!(
        PtxTarget::from_device_spec(&make_spec(DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        }))
        .is_err()
    );
}

#[test]
fn non_monotonic_arch_targets_sm100_vs_sm120_and_a_suffix_predicates() {
    // SM100 is distinct from SM120: 227 KiB dynamic SMEM, PTX 8.6 baseline, Blackwell+.
    assert_eq!(PtxTarget::SM100.sm_code(), 100);
    assert_eq!(PtxTarget::SM100.max_smem_bytes(), 232_448);
    assert_eq!(PtxTarget::SM100.baseline_ptx_version(), (8, 6));
    assert!(PtxTarget::SM100.is_blackwell_or_newer());
    assert!(PtxTarget::SM120.is_blackwell_or_newer());
    assert!(!PtxTarget::SM90.is_blackwell_or_newer());
    assert_eq!(PtxTarget::SM120.max_smem_bytes(), 101_376);
    assert_eq!(PtxTarget::SM120.baseline_ptx_version(), (8, 7));

    // Non-monotonic `a`-suffix predicates:
    // - wgmma: sm_90a ONLY (NOT sm_100a, NOT sm_120a)
    assert!(PtxInstReq::WGMMA_SM90A.is_supported_on(PtxTarget::SM90));
    assert!(!PtxInstReq::WGMMA_SM90A.is_supported_on(PtxTarget::SM100));
    assert!(!PtxInstReq::WGMMA_SM90A.is_supported_on(PtxTarget::SM120));
    assert!(!PtxInstReq::WGMMA_SM90A.is_supported_on(PtxTarget::SM89));

    // - tcgen05: sm_100a-family ONLY (NOT sm_90a, NOT sm_120a!)
    assert!(PtxInstReq::TCGEN05_SM100A.is_supported_on(PtxTarget::SM100));
    assert!(PtxInstReq::TCGEN05_SM100A.is_supported_on(PtxTarget::new(10, 3)));
    assert!(!PtxInstReq::TCGEN05_SM100A.is_supported_on(PtxTarget::SM90));
    assert!(!PtxInstReq::TCGEN05_SM100A.is_supported_on(PtxTarget::SM120));

    // - warp block_scale FP4: sm_120a / sm_121a (NOT sm_90a, NOT sm_100a)
    assert!(PtxInstReq::BLACKWELL_FP4.is_supported_on(PtxTarget::SM120));
    assert!(PtxInstReq::BLACKWELL_FP4.is_supported_on(PtxTarget::SM121));
    assert!(!PtxInstReq::BLACKWELL_FP4.is_supported_on(PtxTarget::SM100));
    assert!(!PtxInstReq::BLACKWELL_FP4.is_supported_on(PtxTarget::SM90));
}
