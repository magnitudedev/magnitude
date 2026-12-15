//! Feature selection, resource limits and module contracts.

use super::*;
#[test]
fn device_matrix_atom_metal_rejects_unprobed_bfloat_and_empty_set() {
    let half = test_metal_atom(8, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32);
    let bf = test_metal_atom(8, 8, 8, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32);
    let device = test_metal_device_spec(7, 3, 2, vec![half.clone()]);
    let abi = DirectLaunchAbi::new(1, 0);
    let emit = MslEmitter::from_device_spec(&device, "metal_exact_set", abi).unwrap();
    assert!(validate_matrix_atom(emit.version(), &bf).is_ok());
    emit.mma_zero(&half).unwrap();
    assert!(emit.mma_zero(&bf).is_err());
    let mut changed_loader = half.clone();
    changed_loader.loader_a = Some(half.effective_loader_a());
    assert!(emit.mma_zero(&changed_loader).is_err());
    let empty = test_metal_device_spec(7, 3, 2, vec![]);
    let emit = MslEmitter::from_device_spec(&empty, "metal_empty_set", abi).unwrap();
    assert!(emit.mma_zero(&half).is_err());
}

#[test]
fn abi_ceilings_fail_closed_for_threadgroup_memory_and_buffer_slots() {
    // Exact 32 KiB succeeds.
    let ok_smem = MslEmitter::new(
        MslVersion::Metal3_2,
        "smem_exact_32k",
        DirectLaunchAbi::new(0, 0),
    );
    let _ = ok_smem.shared_alloc("tile", 16, METAL_MAX_THREADGROUP_MEMORY_BYTES);
    assert!(ok_smem.try_finish().is_ok());

    // > 32 KiB fails closed.
    let over_smem = MslEmitter::new(
        MslVersion::Metal3_2,
        "smem_over_32k",
        DirectLaunchAbi::new(0, 0),
    );
    let _ = over_smem.shared_alloc("tile", 16, METAL_MAX_THREADGROUP_MEMORY_BYTES + 16);
    let err = over_smem
        .try_finish()
        .expect_err("threadgroup memory > 32 KiB must fail closed");
    assert!(
        err.contains("32768") || err.contains("32 KiB"),
        "unexpected error: {err}"
    );

    // Exact 31 buffer slots succeeds.
    let ok_bufs = MslEmitter::new(
        MslVersion::Metal3_2,
        "bufs_exact_31",
        DirectLaunchAbi::new(METAL_MAX_BUFFER_SLOTS, 0),
    );
    for i in 0..METAL_MAX_BUFFER_SLOTS {
        let _ = ok_bufs.load_buf_base(i);
    }
    assert!(ok_bufs.try_finish().is_ok());

    // 32 buffer slots fails closed.
    let over_bufs = MslEmitter::new(
        MslVersion::Metal3_2,
        "bufs_over_31",
        DirectLaunchAbi::new(METAL_MAX_BUFFER_SLOTS + 1, 0),
    );
    let err = over_bufs
        .try_finish()
        .expect_err("buffer slots > 31 must fail closed");
    assert!(err.contains("31"), "unexpected error: {err}");

    // 30 buffers + seismic_words = 31 slots succeeds, including at exact 4096 B words (512 x 8B).
    let ok_direct_30_words = MslEmitter::new(
        MslVersion::Metal3_2,
        "direct_exact_31_with_words",
        DirectLaunchAbi {
            buffer_count: 30,
            word_count: METAL_MAX_WORD_BYTES / 8,
        },
    );
    let _ = ok_direct_30_words.load_buf_base(29);
    let _ = ok_direct_30_words.load_param_u64(0);
    assert!(ok_direct_30_words.try_finish().is_ok());

    // 31 buffers + seismic_words = 32 slots fails closed.
    let over_direct = MslEmitter::new(
        MslVersion::Metal3_2,
        "direct_over_31",
        DirectLaunchAbi {
            buffer_count: 31,
            word_count: 1,
        },
    );
    let err_direct = over_direct
        .try_finish()
        .expect_err("DirectLaunchAbi > 31 slots must fail closed");
    assert!(err_direct.contains("31"), "unexpected error: {err_direct}");

    // > 4096 B seismic_words (513 x 8B = 4104 B) fails closed.
    let over_words = MslEmitter::new(
        MslVersion::Metal3_2,
        "direct_words_over_4096",
        DirectLaunchAbi {
            buffer_count: 1,
            word_count: METAL_MAX_WORD_BYTES / 8 + 1,
        },
    );
    let err_words = over_words
        .try_finish()
        .expect_err("seismic_words > 4096 B must fail closed");
    assert!(
        err_words.contains("4104") && err_words.contains("4096"),
        "unexpected error: {err_words}"
    );
}

#[test]
fn msl_version_from_device_spec_derives_dialect_and_clamps_family() {
    use seismic_operand::{
        DeviceCapabilities, HardExecutionLimits, OnChipHierarchySpec, PhysicalIdentity,
    };

    let make_spec = |dialect_floor| {
        DeviceSpec::try_new(
            PhysicalIdentity::Registry(1),
            DeviceCapabilities::default(),
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(
                    seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 16,
                        max_warps_per_sm: 32,
                        max_regs_per_thread: 128,
                        max_regs_per_sm: 32_768,
                        reg_alloc_granularity: 8,
                    },
                ),
                max_smem_bytes_per_cta: 32_768,
                max_static_smem_bytes_per_cta: 32_768,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65_535, 65_535, 65_535],
                min_buffer_alignment_bytes: 16,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            dialect_floor,
            OnChipHierarchySpec::default(),
        )
        .expect("valid test DeviceSpec")
    };

    assert_eq!(
        MslVersion::from_device_spec(&make_spec(DialectVersionFloor::MetalMsl {
            gpu_family: 10,
            msl_major: 4,
            msl_minor: 0,
        })),
        Ok(MslVersion::Metal4_0)
    );
    assert_eq!(
        MslVersion::from_device_spec(&make_spec(DialectVersionFloor::MetalMsl {
            gpu_family: 9,
            msl_major: 4,
            msl_minor: 0,
        })),
        Ok(MslVersion::Metal3_2)
    );
    assert_eq!(
        MslVersion::from_device_spec(&make_spec(DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 1,
        })),
        Ok(MslVersion::Metal3_1)
    );
    assert!(
        MslVersion::from_device_spec(&make_spec(DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 0,
        }))
        .is_err()
    );
    assert!(
        MslVersion::from_device_spec(&make_spec(DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        }))
        .is_err()
    );
}

#[test]
fn msl_module_require_safe_math_tracks_exact_math() {
    let standard = MslEmitter::new(
        MslVersion::Metal3_2,
        "standard_math_mod",
        DirectLaunchAbi::new(0, 0),
    );
    let std_mod = standard.try_finish_module().expect("standard module");
    assert!(!std_mod.require_safe_math);

    let exact = MslEmitter::new(
        MslVersion::Metal3_2,
        "exact_math_mod",
        DirectLaunchAbi::new(0, 0),
    );
    exact.set_exact_math(true);
    let exact_mod = exact.try_finish_module().expect("exact module");
    assert!(exact_mod.require_safe_math);
}
