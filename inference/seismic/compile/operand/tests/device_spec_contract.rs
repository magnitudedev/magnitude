//! Contract tests for single-owner `DeviceSpec`, `DialectVersionFloor`,
//! `OnChipHierarchySpec`, and `DeviceLegalityKey`.

use seismic_operand::recipe::{
    ExecutionModeEdge, ExecutionModeKind, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleFormat, MatrixScaleSupport, PackedDotSignMode,
    PackedDotSpec, StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::{
    derive_recipes, derive_recipes_for_device_spec, derive_recipes_for_device_spec_for_role,
    BackendTarget, BindRequirement, DeviceCapabilities, DeviceSpec, DeviceSpecError,
    DialectVersionFloor, ExecutionModeRequirements, FloatControlCapabilities,
    FloatControlsIndependence, FloatDenormMode, FloatRoundingMode, FloatWidthControlCapabilities,
    HardExecutionLimits, HostNode, LaunchLimitViolation, LaunchResourceRequest,
    MatrixAddressMapping, MatrixFragmentResult, MatrixOperandDemand,
    MatrixOperandLoaderConstraint, MatrixOperandRole, MemoryBackingKind, MemoryLevelSpec,
    OnChipHierarchySpec, OperandFormat, PackedDotSemantics, PackedFloatDotSemantics,
    PackedFloatElem, PackedFloatRounding, PackedIntElem, PhysicalIdentity, PlaneDialect,
    PlaneSynthesisContext, RegisterDemand, SharedPoolSpec, TargetCapabilities,
};

fn sample_gpu_uuid() -> PhysicalIdentity {
    PhysicalIdentity::Uuid([
        0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ])
}

fn sample_cuda_spec(device_id: PhysicalIdentity) -> DeviceSpec {
    DeviceSpec::try_new(
        device_id,
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(32),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: vec![MatrixAtomSpec {
                m: 16,
                n: 8,
                k: 16,
                a: MatrixElem::F16,
                b: MatrixElem::F16,
                acc: MatrixElem::F32,
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size: Some(32),
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }],
            packed_dots: vec![PackedDotSpec {
                lanes_per_acc: 4,
                input_bits: 8,
                intermediate_bits: 32,
                acc_bits: 32,
                saturates_intermediate: false,
                saturates_acc: false,
                packed_4x8_input: true,
                hardware_accelerated: true,
                sign_modes: vec![
                    PackedDotSignMode::SignedSigned,
                    PackedDotSignMode::UnsignedUnsigned,
                    PackedDotSignMode::MixedSignedness,
                ],
            }],
            storage: StorageCapabilities::default(),
            float_controls: FloatControlCapabilities::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1024,
            max_local_size: [1024, 1024, 64],
            residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                max_ctas_per_sm: 16,
                max_warps_per_sm: 48,
                max_regs_per_thread: 255,
                max_regs_per_sm: 65_536,
                reg_alloc_granularity: 256,
            }),
            max_smem_bytes_per_cta: 32 * 1024,
            max_static_smem_bytes_per_cta: 32 * 1024,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [2_147_483_647, 65_535, 65_535],
            min_buffer_alignment_bytes: 256,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CudaPtx {
            sm_arch: 89,
            ptx_major: 8,
            ptx_minor: 4,
        },
        OnChipHierarchySpec {
            memory_levels: vec![MemoryLevelSpec {
                role: seismic_operand::MemoryLevelRole::Workgroup,
                level_name: "smem".to_string(),
                backing: MemoryBackingKind::Dedicated,
                capacity_bytes: Some(100 * 1024),
                shared_pool_id: None,
            }],
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: vec![0],
        },
    )
    .expect("sample_cuda_spec must be valid")
}

#[test]
fn memory_service_roles_reject_missing_roles_and_conflicting_aliases() {
    use seismic_operand::MemoryLevelRole::*;
    let spec = sample_cuda_spec(sample_gpu_uuid());
    let mut hierarchy = spec.hierarchy().clone();
    for role in [L2, Dram] {
        let mut level = hierarchy.memory_levels[0].clone();
        level.role = role;
        hierarchy.memory_levels.push(level);
    }
    let typed = spec.clone().with_hierarchy(hierarchy.clone()).unwrap();
    let mut profile = serde_json::to_value(&typed).unwrap();
    for level in profile["hierarchy"]["memory_levels"].as_array_mut().unwrap() {
        level.as_object_mut().unwrap().remove("role");
    }
    // Missing explicit `role` on any serialized memory level must fail closed.
    assert!(serde_json::from_value::<DeviceSpec>(profile).is_err());
    hierarchy.memory_levels[2].role = UnifiedL2Dram;
    assert!(spec.with_hierarchy(hierarchy).is_err());
}

#[test]
fn same_physical_device_cuda_vs_vulkan_share_device_id_with_distinct_specs() {
    let gpu_id = sample_gpu_uuid();
    let cuda_spec = sample_cuda_spec(gpu_id.clone());

    let (id, mut caps, mut limits, _, hierarchy) = cuda_spec.clone().into_parts();
    caps.subgroup = SubgroupContract::RequestableSet {
        sizes: vec![32],
        require_full_subgroups: true,
    };
    caps.matrix_atoms[0].layout = MatrixLayoutTransparency::OpaqueCooperative;
    limits.supports_in_dispatch_host_poll = false;
    let vulkan_spec = DeviceSpec::try_new(
        id,
        caps,
        limits,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        hierarchy,
    )
    .expect("valid vulkan spec");

    assert_eq!(cuda_spec.device_id(), vulkan_spec.device_id());
    assert_eq!(cuda_spec.device_id(), &gpu_id);
    assert_ne!(cuda_spec, vulkan_spec);
    assert_ne!(cuda_spec.legality_key(), vulkan_spec.legality_key());
    assert_ne!(
        cuda_spec.legality_digest_bytes(),
        vulkan_spec.legality_digest_bytes()
    );
}

#[test]
fn hierarchy_only_changes_preserve_bit_identical_legality_key_and_digest() {
    let base = sample_cuda_spec(sample_gpu_uuid());

    // Mutate every static topology field in `hierarchy`:
    // Dedicated -> CacheBacked, add SharedPoolSpec, alter diagnostic names,
    // switch execution domains and NUMA affinity.
    let recalibrated = base
        .clone()
        .with_hierarchy(OnChipHierarchySpec {
            memory_levels: vec![MemoryLevelSpec {
                role: seismic_operand::MemoryLevelRole::Workgroup,
                level_name: "cache_backed_scratch".to_string(),
                backing: MemoryBackingKind::CacheBacked,
                capacity_bytes: Some(256 * 1024),
                shared_pool_id: Some(7),
            }],
            shared_pools: vec![SharedPoolSpec {
                id: 7,
                total_bytes: 512 * 1024,
                register_union_tax: 0.18,
            }],
            host_numa_node: HostNode::Any,
            execution_domain_ids: vec![1, 2, 3],
        })
        .expect("valid recalibrated hierarchy");

    assert_ne!(base.hierarchy(), recalibrated.hierarchy());
    assert_eq!(base.legality_key(), recalibrated.legality_key());
    assert_eq!(
        base.legality_digest_bytes(),
        recalibrated.legality_digest_bytes()
    );

    // Changing an actual legality field (e.g. dialect floor or hard limit) MUST change both.
    let (id, caps, limits, _, hierarchy) = recalibrated.into_parts();
    let bumped_ptx = DeviceSpec::try_new(
        id,
        caps,
        limits,
        DialectVersionFloor::CudaPtx {
            sm_arch: 89,
            ptx_major: 8,
            ptx_minor: 5,
        },
        hierarchy,
    )
    .expect("valid bumped_ptx");
    assert_ne!(base.legality_key(), bumped_ptx.legality_key());
    assert_ne!(
        base.legality_digest_bytes(),
        bumped_ptx.legality_digest_bytes()
    );
}

#[test]
fn hard_limits_structurally_enforce_smem_and_launch_ceilings() {
    let spec = sample_cuda_spec(sample_gpu_uuid());
    assert_eq!(spec.limits().max_smem_bytes_per_cta, 32 * 1024);

    // Legal 32 KiB tile passes.
    let legal_req = LaunchResourceRequest {
        local_size: [256, 1, 1],
        static_smem_bytes_per_cta: 32 * 1024,
        dynamic_smem_bytes_per_cta: 0,
        param_bytes: 64,
        regs_per_thread: RegisterDemand::ProvenPhysical(128),
        grid_dim: [128, 1, 1],
        buffer_alignment_bytes: Some(256),
        requires_in_dispatch_host_poll: true,
        pinned_subgroup_size: None,
        require_full_subgroups: false,
    };
    assert_eq!(spec.check_launch_limits(&legal_req), Ok(()));

    // 40 KiB static tile against 32 KiB `max_smem_bytes_per_cta` fails closed.
    let smem_overflow = LaunchResourceRequest {
        static_smem_bytes_per_cta: 40 * 1024,
        ..legal_req
    };
    assert_eq!(
        spec.check_launch_limits(&smem_overflow),
        Err(LaunchLimitViolation::StaticSmemBytesPerCtaExceeded {
            requested: 40 * 1024,
            max: 32 * 1024,
        })
    );

    // Other hard ceilings fail closed with exact typed violations.
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            local_size: [512, 4, 1],
            ..legal_req
        }),
        Err(LaunchLimitViolation::ThreadsPerCtaExceeded {
            requested: 2048,
            max: 1024,
        })
    );
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            regs_per_thread: RegisterDemand::ProvenPhysical(256),
            ..legal_req
        }),
        Err(LaunchLimitViolation::RegsPerThreadExceeded {
            requested: 256,
            max: 255,
        })
    );
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            grid_dim: [1, 70_000, 1],
            ..legal_req
        }),
        Err(LaunchLimitViolation::GridDimExceeded {
            axis: 1,
            requested: 70_000,
            max: 65_535,
        })
    );
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            buffer_alignment_bytes: Some(128),
            ..legal_req
        }),
        Err(LaunchLimitViolation::BufferAlignmentInsufficient {
            provided: 128,
            device_min: 256,
        })
    );

    let (id, caps, mut limits, floor, hierarchy) = spec.into_parts();
    limits.supports_in_dispatch_host_poll = false;
    let no_poll_spec =
        DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("valid no_poll_spec");
    assert_eq!(
        no_poll_spec.check_launch_limits(&legal_req),
        Err(LaunchLimitViolation::InDispatchHostPollUnsupported)
    );
}

#[test]
fn timing_perturbations_preserve_legality_digest() {
    let (id, mut caps, limits, floor, hierarchy) =
        sample_cuda_spec(sample_gpu_uuid()).into_parts();
    caps.execution_mode_edges = vec![ExecutionModeEdge {
        kind: ExecutionModeKind::StreamingMatrix,
        enter_cost_ns: 25,
        exit_cost_ns: 30,
        clobbers_vector_regs: true,
        cluster_shared_unit: false,
    }];
    caps.matrix_atoms[0].mode_edge_index = Some(0);
    let base = DeviceSpec::try_new(id, caps, limits, floor, hierarchy)
        .expect("base spec must be valid");

    // 1. Perturb ONLY transition timings on `ExecutionModeEdge`.
    let (id, mut caps, limits, floor, hierarchy) = base.clone().into_parts();
    caps.execution_mode_edges[0].enter_cost_ns = 9_999;
    caps.execution_mode_edges[0].exit_cost_ns = 12_345;
    let timing_perturbed =
        DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("valid timing_perturbed");

    assert_eq!(base.legality_key(), timing_perturbed.legality_key());
    assert_eq!(
        base.legality_digest_bytes(),
        timing_perturbed.legality_digest_bytes()
    );

    // 2. Changing an actual legality mode requirement (e.g. `clobbers_vector_regs` or `kind`)
    // MUST change both `legality_key` and `legality_digest_bytes`.
    let (id, mut caps, limits, floor, hierarchy) = base.clone().into_parts();
    caps.execution_mode_edges[0].clobbers_vector_regs = false;
    let req_changed = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).unwrap();
    assert_ne!(base.legality_key(), req_changed.legality_key());
    assert_ne!(
        base.legality_digest_bytes(),
        req_changed.legality_digest_bytes()
    );

    let (id, mut caps, limits, floor, hierarchy) = base.clone().into_parts();
    caps.execution_mode_edges[0].kind = ExecutionModeKind::TileConfig;
    let kind_changed = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).unwrap();
    assert_ne!(
        base.legality_digest_bytes(),
        kind_changed.legality_digest_bytes()
    );
}

#[test]
fn dangling_mode_edge_and_serde_deserialization_fail_closed_and_handles_preserve_contract() {
    let base = sample_cuda_spec(sample_gpu_uuid());
    let (id, mut bad_caps, limits, floor, hierarchy) = base.clone().into_parts();
    bad_caps.matrix_atoms[0].mode_edge_index = Some(99);

    // `DeviceSpec::try_new` rejects dangling `mode_edge_index: Some(99)` fail-closed.
    let err = DeviceSpec::try_new(
        id.clone(),
        bad_caps.clone(),
        limits.clone(),
        floor,
        hierarchy.clone(),
    )
    .expect_err("dangling mode_edge_index: Some(99) must fail closed");
    assert_eq!(
        err,
        DeviceSpecError::DanglingModeEdge {
            atom_index: 0,
            mode_edge_index: 99,
            edge_count: 0,
        }
    );

    // `DeviceCapabilities::mode_edge` also fails closed instead of silently returning `None`.
    assert_eq!(
        bad_caps.mode_edge(&bad_caps.matrix_atoms[0]),
        Err(DeviceSpecError::DanglingModeEdge {
            atom_index: 0,
            mode_edge_index: 99,
            edge_count: 0,
        })
    );

    // Serde deserialization ALSO enforces `try_new` validation: tampering JSON to
    // inject `mode_edge_index: 99` or inconsistent `max_local_size` fails closed!
    let json = serde_json::to_string(&base).expect("serialize valid spec");
    let tampered_edge = json.replace("\"mode_edge_index\":null", "\"mode_edge_index\":99");
    assert!(
        serde_json::from_str::<DeviceSpec>(&tampered_edge).is_err(),
        "deserializing dangling mode_edge_index must fail closed"
    );
    let tampered_local = json.replace("\"max_local_size\":[1024,1024,64]", "\"max_local_size\":[2048,1024,64]");
    assert!(
        serde_json::from_str::<DeviceSpec>(&tampered_local).is_err(),
        "deserializing max_local_size > max_threads_per_cta must fail closed"
    );

    // Valid `DeviceSpec::try_new` exposes context-bound `MatrixAtomHandle` retaining
    // exact subgroup, saturation, scale, mode requirements, conservative loader, and fragment contract.
    let mut valid_caps = base.capabilities().clone();
    valid_caps.execution_mode_edges.push(ExecutionModeEdge {
        kind: ExecutionModeKind::TileConfig,
        enter_cost_ns: 60,
        exit_cost_ns: 40,
        clobbers_vector_regs: false,
        cluster_shared_unit: true,
    });
    valid_caps.matrix_atoms[0].scale_support = MatrixScaleSupport::BlockScaled {
        group_elems: 16,
        scale_vec_factor: 4,
        scale_format: MatrixScaleFormat::Ue4m3,
    };
    valid_caps.matrix_atoms[0].saturating_accumulation = true;
    valid_caps.matrix_atoms[0].mode_edge_index = Some(0);

    let valid_spec = DeviceSpec::try_new(id, valid_caps, limits, floor, hierarchy)
        .expect("valid spec must construct");

    let handles = valid_spec.matrix_atom_handles();
    assert_eq!(handles.len(), 1);
    let h = handles[0];
    assert_eq!(h.shape(), (16, 8, 16));
    assert_eq!(h.required_subgroup_size(), Some(32));
    assert!(h.is_subgroup_legal());
    assert!(h.saturating_accumulation());
    // Unwitnessed loader defaults conservatively to `LinearOnly { transpose_supported: false }`,
    // NEVER inventing `SwizzledTile` or `transpose_supported: true` from `ExplicitLaneMap`!
    assert_eq!(
        h.loader_a(),
        MatrixOperandLoaderConstraint {
            min_align_bytes: 2,
            pitch_multiple_bytes: 2,
            allowed_mappings: vec![MatrixAddressMapping::LinearOnly {
                transpose_supported: false,
            }],
        }
    );
    assert_eq!(
        h.scale_support(),
        MatrixScaleSupport::BlockScaled {
            group_elems: 16,
            scale_vec_factor: 4,
            scale_format: MatrixScaleFormat::Ue4m3,
        }
    );
    assert_eq!(h.layout(), MatrixLayoutTransparency::ExplicitLaneMap);
    assert_eq!(
        h.mode_requirements(),
        Some(ExecutionModeRequirements {
            kind: ExecutionModeKind::TileConfig,
            clobbers_vector_regs: false,
            clobbers_callee_saved_fp: false,
            requires_os_perm: true,
            cluster_shared_unit: true,
        })
    );
}

#[test]
fn identical_shape_atoms_not_lossily_deduped_and_order_invariant() {
    let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();

    // Two atoms with IDENTICAL `(m, n, k, a, b, acc) = (8, 16, 32, F16, F16, F32)`:
    // - `illegal_atom` requires subgroup size 64 (illegal on GuaranteedFixed(32))
    //   and has `saturating_accumulation: true`.
    // - `legal_atom` requires subgroup size 32 (legal!) and `mode_edge_index: Some(0)`.
    let illegal_atom = MatrixAtomSpec {
        m: 8,
        n: 16,
        k: 32,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(64),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: true,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let legal_atom = MatrixAtomSpec {
        m: 8,
        n: 16,
        k: 32,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::OpaqueCooperative,
        saturating_accumulation: false,
        mode_edge_index: Some(0),
        loader_a: None,
        loader_b: None,
    };

    let make_caps = |atoms: Vec<MatrixAtomSpec>| {
        TargetCapabilities::from_backend(
            BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: false,
                has_int8_coop_mat: false,
                has_int_dot: false,
                has_bf16: false,
            },
            64,
        )
        .with_subgroup(SubgroupContract::GuaranteedFixed(32), SubgroupOps::FULL)
        .with_execution_mode_edges(vec![ExecutionModeEdge {
            kind: ExecutionModeKind::StreamingMatrix,
            enter_cost_ns: 20,
            exit_cost_ns: 20,
            clobbers_vector_regs: true,
            cluster_shared_unit: false,
        }])
        .with_matrix_atoms(atoms)
    };

    // Forward order: [illegal, legal]; Reversed order: [legal, illegal].
    let forward = derive_recipes(&f16_fmt, make_caps(vec![illegal_atom.clone(), legal_atom.clone()]));
    let reversed = derive_recipes(&f16_fmt, make_caps(vec![legal_atom.clone(), illegal_atom]));

    let fwd_atoms: Vec<_> = forward
        .iter()
        .filter(|r| r.matrix_atom_contract().is_some())
        .collect();
    let rev_atoms: Vec<_> = reversed
        .iter()
        .filter(|r| r.matrix_atom_contract().is_some())
        .collect();

    assert_eq!(fwd_atoms.len(), 1);
    assert_eq!(fwd_atoms, rev_atoms);

    let contract = fwd_atoms[0].matrix_atom_contract().unwrap();
    assert_eq!(contract.atom, legal_atom);
    assert_eq!(
        contract.fragment_result,
        MatrixFragmentResult::OpaqueCooperative
    );
    // Conservative fallback when loader is not explicitly witnessed.
    assert_eq!(
        contract.loader_a.allowed_mappings,
        vec![MatrixAddressMapping::LinearOnly {
            transpose_supported: false,
        }]
    );
    assert_eq!(
        fwd_atoms[0].bind_requirements(),
        &[
            BindRequirement::VulkanCoopMatScope { subgroup_size: 32 },
            BindRequirement::CpuSme2StreamingActive,
        ]
    );

    // Two LEGAL atoms with identical `(m, n, k, a, b, acc)` but different
    // `saturating_accumulation` MUST BOTH survive (no lossy dedup!).
    let mut legal_sat_atom = legal_atom.clone();
    legal_sat_atom.saturating_accumulation = true;
    let both = derive_recipes(&f16_fmt, make_caps(vec![legal_atom, legal_sat_atom]));
    let both_atoms: Vec<_> = both
        .iter()
        .filter(|r| r.matrix_atom_contract().is_some())
        .collect();
    assert_eq!(
        both_atoms.len(),
        2,
        "distinct saturating_accumulation contracts must not be lossily deduplicated"
    );
}

#[test]
fn device_spec_same_shape_atoms_with_incompatible_loaders_are_order_invariant() {
    let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();

    // Atom A: conservative linear-only loader (no transpose, 2B align).
    let linear_atom = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    // Atom B: identical `(16, 8, 16, F16, F16, F32)` shape, but explicitly
    // witnesses 16B-aligned row-major + transpose support for operand B.
    let transposed_loader_atom = MatrixAtomSpec {
        loader_a: Some(MatrixOperandLoaderConstraint {
            min_align_bytes: 8,
            pitch_multiple_bytes: 16,
            allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                transpose_supported: false,
            }],
        }),
        loader_b: Some(MatrixOperandLoaderConstraint {
            min_align_bytes: 16,
            pitch_multiple_bytes: 16,
            allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                transpose_supported: true,
            }],
        }),
        ..linear_atom.clone()
    };

    // Contraction site demands RowMajor(transpose=false) for A and RowMajor(transpose=true) for B.
    let demand = MatrixOperandDemand {
        a_align_bytes: 8,
        a_pitch_bytes: 32,
        a_mapping: MatrixAddressMapping::RowMajor {
            transpose_supported: false,
        },
        b_align_bytes: 16,
        b_pitch_bytes: 32,
        b_mapping: MatrixAddressMapping::RowMajor {
            transpose_supported: true,
        },
    };

    let base = sample_cuda_spec(sample_gpu_uuid());
    let build_spec = |atoms: Vec<MatrixAtomSpec>| {
        let (id, mut caps, limits, floor, hierarchy) = base.clone().into_parts();
        caps.matrix_atoms = atoms;
        DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("valid spec")
    };

    let spec_fwd = build_spec(vec![linear_atom.clone(), transposed_loader_atom.clone()]);
    let spec_rev = build_spec(vec![transposed_loader_atom.clone(), linear_atom]);

    let fwd = derive_recipes_for_device_spec(&f16_fmt, &spec_fwd, Some(demand));
    let rev = derive_recipes_for_device_spec(&f16_fmt, &spec_rev, Some(demand));

    assert_eq!(fwd.len(), 1);
    assert_eq!(fwd, rev);
    assert_eq!(
        fwd[0].matrix_atom_contract().unwrap().atom,
        transposed_loader_atom
    );
    for (role, align_bytes) in [(MatrixOperandRole::LhsA, 8), (MatrixOperandRole::RhsB, 16)] {
        let derive = |fmt: &OperandFormat, demand| {
            derive_recipes_for_device_spec_for_role(fmt, &spec_fwd, Some(demand), role)
        };
        let native = derive(&f16_fmt, demand);
        assert_eq!(native.len(), 1);
        assert_eq!(native[0].matrix_atom_contract(), fwd[0].matrix_atom_contract());
        assert!(native[0].bind_requirements().is_empty());
        assert_eq!(native[0].direct_global_origin_alignment(role, false), None);
        assert_eq!(native[0].direct_global_origin_alignment(role, true), Some(align_bytes));

        let converted = derive(&OperandFormat::from_registry_name("f32").unwrap(), demand);
        assert_eq!(converted.len(), 1);
        assert_eq!(converted[0].direct_global_origin_alignment(role, true), None);

        // Loader admission still checks the complete pair, even on the opposite side.
        assert!(derive(&f16_fmt, MatrixOperandDemand { b_align_bytes: 8, ..demand }).is_empty());
        assert!(derive(&f16_fmt, MatrixOperandDemand { a_pitch_bytes: 8, ..demand }).is_empty());
    }
}

#[test]
fn ordered_input_type_dot_distinguishes_asymmetric_positions_and_splits_float_semantics() {
    let dot_spec = PackedDotSpec {
        lanes_per_acc: 4,
        input_bits: 8,
        intermediate_bits: 32,
        acc_bits: 32,
        saturates_intermediate: false,
        saturates_acc: false,
        packed_4x8_input: true,
        hardware_accelerated: true,
        sign_modes: vec![PackedDotSignMode::MixedSignedness],
    };

    let u8_i8 = dot_spec
        .ordered_int_semantics(PackedIntElem::U8, PackedIntElem::I8)
        .expect("(u8, i8) semantics");
    let i8_u8 = dot_spec
        .ordered_int_semantics(PackedIntElem::I8, PackedIntElem::U8)
        .expect("(i8, u8) semantics");

    assert!(u8_i8.matches_ordered_pair(PackedIntElem::U8, PackedIntElem::I8));
    assert!(!u8_i8.matches_ordered_pair(PackedIntElem::I8, PackedIntElem::U8));
    assert!(i8_u8.matches_ordered_pair(PackedIntElem::I8, PackedIntElem::U8));
    assert!(!i8_u8.matches_ordered_pair(PackedIntElem::U8, PackedIntElem::I8));

    // Asymmetric bytes: `0xff` (255 as u8, -1 as i8) and `0x02` (+2 in both).
    // Position 1: a = [0xff], b = [0x02]
    assert_eq!(u8_i8.eval_dot_bytes(&[0xff], &[0x02]), Some(510));
    assert_eq!(i8_u8.eval_dot_bytes(&[0xff], &[0x02]), Some(-2));

    // Position 2: a = [0x02], b = [0xff]
    assert_eq!(u8_i8.eval_dot_bytes(&[0x02], &[0xff]), Some(-2));
    assert_eq!(i8_u8.eval_dot_bytes(&[0x02], &[0xff]), Some(510));

    // Verify helper on `PackedDotSpec` directly matches.
    assert_eq!(
        dot_spec.eval_ordered_dot_bytes(PackedIntElem::U8, PackedIntElem::I8, &[0xff], &[0x02]),
        Some(510)
    );
    assert_eq!(
        dot_spec.eval_ordered_dot_bytes(PackedIntElem::I8, PackedIntElem::U8, &[0xff], &[0x02]),
        Some(-2)
    );

    // Floating-point packed dot semantics (BF16) are structurally disjoint from
    // integer sign vectors and integer saturation flags.
    let bf16_dot = PackedDotSemantics::Float(PackedFloatDotSemantics {
        a_elem: PackedFloatElem::BF16,
        b_elem: PackedFloatElem::BF16,
        lanes_per_acc: 2,
        acc_bits: 32,
        rounding: PackedFloatRounding::FusedDotAccumulate,
    });
    assert!(matches!(
        bf16_dot,
        PackedDotSemantics::Float(PackedFloatDotSemantics {
            a_elem: PackedFloatElem::BF16,
            b_elem: PackedFloatElem::BF16,
            ..
        })
    ));
}

#[test]
fn per_axis_local_size_static_dynamic_reserved_smem_param_and_register_distinction() {
    let (id, caps, mut limits, floor, hierarchy) =
        sample_cuda_spec(sample_gpu_uuid()).into_parts();
    limits.max_threads_per_cta = 1024;
    limits.max_local_size = [1024, 1024, 64];
    limits.max_smem_bytes_per_cta = 100 * 1024;
    limits.max_static_smem_bytes_per_cta = 48 * 1024;
    limits.reserved_smem_bytes_per_cta = 1024;
    limits.max_param_bytes = 4096;
    limits.residency.reported_mut().unwrap().max_regs_per_thread = 128;
    let spec = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("valid spec");

    // Changing `max_local_size[2]` or `max_param_bytes` MUST change `legality_digest_bytes()`.
    let (id2, caps2, mut z_limits, floor2, hierarchy2) = spec.clone().into_parts();
    z_limits.max_local_size[2] = 32;
    let spec_z32 = DeviceSpec::try_new(id2, caps2, z_limits, floor2, hierarchy2).unwrap();
    assert_ne!(
        spec.legality_digest_bytes(),
        spec_z32.legality_digest_bytes(),
        "changing max_local_size[2] must change legality_digest_bytes()"
    );

    let (id3, caps3, mut p_limits, floor3, hierarchy3) = spec.clone().into_parts();
    p_limits.max_param_bytes = 2048;
    let spec_p2k = DeviceSpec::try_new(id3, caps3, p_limits, floor3, hierarchy3).unwrap();
    assert_ne!(
        spec.legality_digest_bytes(),
        spec_p2k.legality_digest_bytes(),
        "changing max_param_bytes must change legality_digest_bytes()"
    );

    let base_req = LaunchResourceRequest {
        local_size: [128, 4, 2], // product = 1024, Z = 2 <= 64
        static_smem_bytes_per_cta: 48 * 1024,
        dynamic_smem_bytes_per_cta: 51 * 1024, // 48 KiB + 51 KiB + 1 KiB reserved = 100 KiB
        param_bytes: 4096,
        regs_per_thread: RegisterDemand::ProvenPhysical(128),
        grid_dim: [16, 1, 1],
        buffer_alignment_bytes: Some(256),
        requires_in_dispatch_host_poll: true,
        pinned_subgroup_size: None,
        require_full_subgroups: false,
    };
    assert_eq!(spec.check_launch_limits(&base_req), Ok(()));

    // Per-axis Z limit violation (`128 > 64`) through normal `DeviceSpec::check_launch_limits`
    // even when total threads (`128 <= 1024`) fits!
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            local_size: [1, 1, 128],
            ..base_req
        }),
        Err(LaunchLimitViolation::LocalSizeAxisExceeded {
            axis: 2,
            requested: 128,
            max: 64,
        })
    );

    // Static SMEM ceiling violation (`49 KiB > 48 KiB`) even when total fits under 100 KiB.
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            static_smem_bytes_per_cta: 49 * 1024,
            dynamic_smem_bytes_per_cta: 0,
            ..base_req
        }),
        Err(LaunchLimitViolation::StaticSmemBytesPerCtaExceeded {
            requested: 49 * 1024,
            max: 48 * 1024,
        })
    );

    // Static + dynamic + reserved SMEM overflow (`48 KiB + 52 KiB + 1 KiB = 101 KiB > 100 KiB`).
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            static_smem_bytes_per_cta: 48 * 1024,
            dynamic_smem_bytes_per_cta: 52 * 1024,
            ..base_req
        }),
        Err(LaunchLimitViolation::SmemBytesPerCtaExceeded {
            requested: 101 * 1024,
            max: 100 * 1024,
        })
    );

    // Param bytes ceiling violation (`4097 > 4096`).
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            param_bytes: 4097,
            ..base_req
        }),
        Err(LaunchLimitViolation::ParamBytesExceeded {
            requested: 4097,
            max: 4096,
        })
    );

    // Proven physical register count > max fails hard legality, whereas a pre-emission
    // estimate > max does NOT trigger a hard physical legality rejection (flagged via
    // `exceeds_estimated_register_budget` instead).
    let est_over = RegisterDemand::PreEmissionEstimate(160);
    assert!(spec.limits().exceeds_estimated_register_budget(est_over));
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            regs_per_thread: est_over,
            ..base_req
        }),
        Ok(())
    );
    assert_eq!(
        spec.check_launch_limits(&LaunchResourceRequest {
            regs_per_thread: RegisterDemand::ProvenPhysical(129),
            ..base_req
        }),
        Err(LaunchLimitViolation::RegsPerThreadExceeded {
            requested: 129,
            max: 128,
        })
    );
}

#[test]
fn fixed_subgroup_width_without_pin_permission_rejects_pinned_accepts_unpinned() {
    // Case (a): Guaranteed fixed subgroup width WITHOUT pipeline-creation pinning permission.
    // Both `GuaranteedFixed(32)` and `Explicit { fixed_width: Some(32), can_pin_size_at_pipeline_creation: false, .. }`
    // must reject `pinned_subgroup_size = Some(32)` while accepting unpinned launches.
    let (id, mut caps, limits, _, hierarchy) = sample_cuda_spec(sample_gpu_uuid()).into_parts();
    caps.subgroup = SubgroupContract::GuaranteedFixed(32);
    let floor = DialectVersionFloor::VulkanSpirv {
        api_major: 1,
        api_minor: 2,
        spirv_major: 1,
        spirv_minor: 5,
    };
    let fixed_spec =
        DeviceSpec::try_new(id.clone(), caps.clone(), limits.clone(), floor, hierarchy.clone())
            .expect("valid fixed subgroup spec");

    assert!(!fixed_spec
        .capabilities()
        .subgroup
        .can_pin_size_at_pipeline_creation());

    let unpinned_req = LaunchResourceRequest {
        local_size: [256, 1, 1],
        grid_dim: [16, 1, 1],
        pinned_subgroup_size: None,
        require_full_subgroups: false,
        ..LaunchResourceRequest::default()
    };
    assert_eq!(fixed_spec.check_launch(&unpinned_req), Ok(()));

    let pinned_req = LaunchResourceRequest {
        pinned_subgroup_size: Some(32),
        ..unpinned_req
    };
    assert_eq!(
        fixed_spec.check_launch(&pinned_req),
        Err(LaunchLimitViolation::SubgroupSizePinningUnsupported { requested: 32 })
    );

    // Same contract via `SubgroupContract::Explicit` with fixed width = 32, pin = false,
    // full_subgroups = false.
    caps.subgroup = SubgroupContract::Explicit {
        fixed_width: Some(32),
        min_width: 32,
        max_width: 32,
        requestable_sizes: Vec::new(),
        can_pin_size_at_pipeline_creation: false,
        allows_varying_subgroup_size: false,
        supports_require_full_subgroups: false,
        uniform_control_flow: true,
        maximal_reconvergence: false,
    };
    let explicit_fixed_spec =
        DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("valid explicit fixed spec");
    assert_eq!(explicit_fixed_spec.check_launch(&unpinned_req), Ok(()));
    assert_eq!(
        explicit_fixed_spec.check_launch(&pinned_req),
        Err(LaunchLimitViolation::SubgroupSizePinningUnsupported { requested: 32 })
    );
    assert_eq!(
        explicit_fixed_spec.check_launch(&LaunchResourceRequest {
            require_full_subgroups: true,
            ..unpinned_req
        }),
        Err(LaunchLimitViolation::FullSubgroupsUnsupported)
    );
}

#[test]
fn pinned_subgroup_size_enforces_vuid_02756_and_local_x_full_subgroup_divisibility() {
    let (id, mut caps, mut limits, _, hierarchy) = sample_cuda_spec(sample_gpu_uuid()).into_parts();
    caps.subgroup = SubgroupContract::Explicit {
        fixed_width: None,
        min_width: 8,
        max_width: 32,
        requestable_sizes: vec![8, 16, 32],
        can_pin_size_at_pipeline_creation: true,
        allows_varying_subgroup_size: true,
        supports_require_full_subgroups: true,
        uniform_control_flow: true,
        maximal_reconvergence: true,
    };
    limits.max_threads_per_cta = 1024;
    limits.max_local_size = [1024, 1024, 64];
    limits.max_subgroups_per_cta = Some(32);

    let floor = DialectVersionFloor::VulkanSpirv {
        api_major: 1,
        api_minor: 3,
        spirv_major: 1,
        spirv_minor: 6,
    };
    let spec = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("valid xe spec");

    // Case (b): Requestable `pinned_subgroup_size = Some(16)` with total XYZ = 1024
    // (<= `max_threads_per_cta = 1024`), but > `16 * max_subgroups_per_cta` (16 * 32 = 512).
    // Must be rejected by VUID 02756!
    let vuid_02756_overflow = LaunchResourceRequest {
        local_size: [64, 16, 1], // total = 1024 <= 1024, but 1024 > 16 * 32 = 512
        grid_dim: [8, 1, 1],
        pinned_subgroup_size: Some(16),
        require_full_subgroups: false,
        ..LaunchResourceRequest::default()
    };
    assert_eq!(
        spec.check_launch(&vuid_02756_overflow),
        Err(LaunchLimitViolation::SubgroupsPerCtaExceeded {
            requested_threads: 1024,
            subgroup_size: 16,
            max_subgroups: 32,
        })
    );

    // Exact boundary `16 * 32 = 512` threads passes.
    let vuid_02756_ok = LaunchResourceRequest {
        local_size: [64, 8, 1], // total = 512 == 16 * 32
        ..vuid_02756_overflow
    };
    assert_eq!(spec.check_launch(&vuid_02756_ok), Ok(()));

    // Case (c): Legal subgroup count (`total = 32 <= 16 * 32 = 512`) with
    // `require_full_subgroups = true`, but illegal `local_size[0] = 8` (not divisible by 16,
    // even though `local_size[0] * local_size[1] = 32` IS divisible by 16!).
    let bad_local_x = LaunchResourceRequest {
        local_size: [8, 4, 1],
        grid_dim: [4, 1, 1],
        pinned_subgroup_size: Some(16),
        require_full_subgroups: true,
        ..LaunchResourceRequest::default()
    };
    assert_eq!(
        spec.check_launch(&bad_local_x),
        Err(LaunchLimitViolation::LocalSizeXNotDivisibleBySubgroupSize {
            local_x: 8,
            subgroup_size: 16,
        })
    );

    // Fixing `local_size[0]` to 16 (divisible by 16) with same total threads (32) passes!
    let good_local_x = LaunchResourceRequest {
        local_size: [16, 2, 1],
        ..bad_local_x
    };
    assert_eq!(spec.check_launch(&good_local_x), Ok(()));

    // Mutating `max_subgroups_per_cta` changes `legality_digest_bytes()`.
    let (id2, caps2, mut limits2, floor2, hierarchy2) = spec.clone().into_parts();
    limits2.max_subgroups_per_cta = Some(64);
    let spec2 = DeviceSpec::try_new(id2, caps2, limits2, floor2, hierarchy2).unwrap();
    assert_ne!(spec.legality_digest_bytes(), spec2.legality_digest_bytes());
}

#[test]
fn feature_non_implication_and_float_control_joint_independence_contracts() {
    // Case (d): Storage8/16 and BDA MUST NOT imply general arithmetic, 64-bit atomics, or OpFmaKHR.
    let storage_only = StorageCapabilities {
        storage_buffer_8bit: true,
        storage_buffer_16bit: true,
        buffer_device_address: true,
        ..StorageCapabilities::default()
    };
    assert!(!storage_only.shader_int8);
    assert!(!storage_only.shader_int16);
    assert!(!storage_only.shader_float16);
    assert!(!storage_only.shader_int64);
    assert!(!storage_only.buffer_int64_atomics);
    assert!(!storage_only.workgroup_int64_atomics);
    assert!(!storage_only.shader_fma_float16);
    assert!(!storage_only.shader_fma_float32);
    assert!(!storage_only.shader_fma_float64);

    assert!(!storage_only.supports_int8_arithmetic());
    assert!(!storage_only.supports_int16_arithmetic());
    assert!(!storage_only.supports_float16_arithmetic());
    assert!(!storage_only.supports_int64_arithmetic());
    assert!(!storage_only.supports_physical_storage_buffer_64());
    assert!(!storage_only.supports_buffer_int64_atomics());
    assert!(!storage_only.supports_workgroup_int64_atomics());
    assert!(!storage_only.supports_fma_khr_f16());
    assert!(!storage_only.supports_fma_khr_f32());
    assert!(!storage_only.supports_fma_khr_f64());

    // Enabling `shader_float16` does NOT imply `OpFmaKHR` for FP16; enabling `buffer_int64_atomics`
    // without `shader_int64` still fails `supports_buffer_int64_atomics()`.
    let partial = StorageCapabilities {
        shader_float16: true,
        buffer_int64_atomics: true,
        ..storage_only
    };
    assert!(partial.supports_float16_arithmetic());
    assert!(!partial.supports_fma_khr_f16());
    assert!(!partial.supports_buffer_int64_atomics());

    // FloatControlCapabilities joint independence enforcement (`VkPhysicalDeviceFloatControlsProperties`):
    let width_both = FloatWidthControlCapabilities {
        denorm_preserve: true,
        denorm_flush_to_zero: true,
        signed_zero_inf_nan_preserve: true,
        rounding_mode_rte: true,
        rounding_mode_rtz: true,
    };

    // Independence::None -> f16 and f32 MUST agree when both specify a mode.
    let fc_none = FloatControlCapabilities {
        f16: width_both,
        f32: width_both,
        f64: width_both,
        denorm_behavior_independence: FloatControlsIndependence::None,
        rounding_mode_independence: FloatControlsIndependence::None,
    };
    assert!(fc_none.supports_denorm_modes(
        Some(FloatDenormMode::Preserve),
        Some(FloatDenormMode::Preserve),
        None
    ));
    assert!(!fc_none.supports_denorm_modes(
        Some(FloatDenormMode::FlushToZero),
        Some(FloatDenormMode::Preserve),
        None
    ));
    assert!(!fc_none.supports_rounding_modes(
        Some(FloatRoundingMode::Rtz),
        Some(FloatRoundingMode::Rte),
        None
    ));

    // Independence::Bits32Only -> f32 may differ from f16/f64, but f16 and f64 must agree.
    let fc_32_only = FloatControlCapabilities {
        denorm_behavior_independence: FloatControlsIndependence::Bits32Only,
        rounding_mode_independence: FloatControlsIndependence::Bits32Only,
        ..fc_none
    };
    assert!(fc_32_only.supports_denorm_modes(
        Some(FloatDenormMode::FlushToZero),
        Some(FloatDenormMode::Preserve),
        Some(FloatDenormMode::FlushToZero)
    ));
    assert!(!fc_32_only.supports_denorm_modes(
        Some(FloatDenormMode::FlushToZero),
        Some(FloatDenormMode::Preserve),
        Some(FloatDenormMode::Preserve)
    ));

    // Independence::All -> all widths may specify independent modes.
    let fc_all = FloatControlCapabilities {
        denorm_behavior_independence: FloatControlsIndependence::All,
        rounding_mode_independence: FloatControlsIndependence::All,
        ..fc_none
    };
    assert!(fc_all.supports_denorm_modes(
        Some(FloatDenormMode::FlushToZero),
        Some(FloatDenormMode::Preserve),
        Some(FloatDenormMode::Preserve)
    ));
    assert!(fc_all.supports_rounding_modes(
        Some(FloatRoundingMode::Rtz),
        Some(FloatRoundingMode::Rte),
        Some(FloatRoundingMode::Rtz)
    ));

    // Mutating explicit arithmetic/FMA/float-control witnesses changes `legality_digest_bytes()`.
    let base = sample_cuda_spec(sample_gpu_uuid());
    let (id, mut caps_fma, limits, floor, hierarchy) = base.clone().into_parts();
    caps_fma.storage.shader_fma_float32 = true;
    let with_fma = DeviceSpec::try_new(id, caps_fma, limits, floor, hierarchy).unwrap();
    assert_ne!(base.legality_digest_bytes(), with_fma.legality_digest_bytes());

    let (id, mut caps_fc, limits, floor, hierarchy) = base.clone().into_parts();
    caps_fc.float_controls = fc_32_only;
    let with_fc = DeviceSpec::try_new(id, caps_fc, limits, floor, hierarchy).unwrap();
    assert_ne!(base.legality_digest_bytes(), with_fc.legality_digest_bytes());
}

#[test]
fn derive_recipes_for_device_spec_supports_quantized_weights_and_mixed_operand_atoms() {
    use seismic_operand::{MatrixScaleFormat, NarrowCode, OperandView, PackedFloat};

    let base = sample_cuda_spec(sample_gpu_uuid());
    let row_major_loader = |transpose_supported| MatrixOperandLoaderConstraint {
        min_align_bytes: 16,
        pitch_multiple_bytes: 16,
        allowed_mappings: vec![MatrixAddressMapping::RowMajor {
            transpose_supported,
        }],
    };

    // 1. Mixed-operand dense/quantized atom (A = F16, B = BF16) with explicit loaders.
    let mixed_f16_bf16 = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::BF16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: Some(row_major_loader(false)),
        loader_b: Some(row_major_loader(true)),
    };

    // 2. Native block-scaled NVFP4 atom.
    let nvfp4_atom = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 64,
        a: MatrixElem::NvFp4,
        b: MatrixElem::NvFp4,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::BlockScaled {
            group_elems: 16,
            scale_vec_factor: 4,
            scale_format: MatrixScaleFormat::Ue4m3,
        },
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: Some(row_major_loader(false)),
        loader_b: Some(row_major_loader(true)),
    };

    // 3. INT8 atom for ExactSignedI8 / DirectNative(S8) quantized weights.
    let s8_atom = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 32,
        a: MatrixElem::S8,
        b: MatrixElem::S8,
        acc: MatrixElem::S32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: Some(row_major_loader(false)),
        loader_b: Some(row_major_loader(true)),
    };

    let (id, mut caps, limits, floor, hierarchy) = base.into_parts();
    caps.matrix_atoms = vec![
        mixed_f16_bf16.clone(),
        nvfp4_atom.clone(),
        s8_atom.clone(),
    ];
    let spec = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("valid spec");

    let demand = MatrixOperandDemand {
        a_align_bytes: 16,
        a_pitch_bytes: 32,
        a_mapping: MatrixAddressMapping::RowMajor {
            transpose_supported: false,
        },
        b_align_bytes: 16,
        b_pitch_bytes: 32,
        b_mapping: MatrixAddressMapping::RowMajor {
            transpose_supported: true,
        },
    };

    // A may stay in F16 or be converted for a quantized dot. Only the former is native.
    let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
    let f16_recs = derive_recipes_for_device_spec_for_role(
        &f16_fmt,
        &spec,
        Some(demand),
        MatrixOperandRole::LhsA,
    );
    assert_eq!(f16_recs.len(), 3);
    for (atom, view) in [
        (&mixed_f16_bf16, OperandView::DirectNative(MatrixElem::F16)),
        (&nvfp4_atom, OperandView::QuantizeActivationNvFp4),
        (&s8_atom, OperandView::QuantizeActivationI8),
    ] {
        assert!(f16_recs.iter().any(|r| r.mma() == Some(atom) && r.view() == view
            && !r.bind_requirements().contains(&BindRequirement::NvFp4ScaleBit7Clear)));
    }
    assert!(derive_recipes_for_device_spec(&f16_fmt, &spec, Some(demand)).is_empty());

    // Packed/quantized NVFP4 weight (`gguf_nvfp4`) on RhsB derives:
    // - native block-scaled NVFP4 atom with `NvFp4ScaleBit7Clear`,
    // - mixed-operand BF16 atom via `NativeUnpack { E2M1 -> BF16x2 }`,
    // - S8 atom via `ExactSignedI8 { code_multiplier: 2 }`.
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();
    let nvfp4_recs = derive_recipes_for_device_spec_for_role(
        &nvfp4_fmt,
        &spec,
        Some(demand),
        MatrixOperandRole::RhsB,
    );
    assert_eq!(nvfp4_recs.len(), 3, "got: {nvfp4_recs:?}");
    assert!(nvfp4_recs.iter().any(|r| {
        r.mma() == Some(&nvfp4_atom)
            && r.view() == OperandView::DirectNative(MatrixElem::NvFp4)
            && r.bind_requirements()
                .contains(&BindRequirement::NvFp4ScaleBit7Clear)
            && r.fold().is_some()
    }));
    assert!(nvfp4_recs.iter().any(|r| {
        r.mma() == Some(&mixed_f16_bf16)
            && r.view()
                == OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::BF16x2,
                }
            && r.matrix_atom_contract().unwrap().loader_b == row_major_loader(true)
    }));
    assert!(nvfp4_recs.iter().any(|r| {
        r.mma() == Some(&s8_atom)
            && r.view() == OperandView::ExactSignedI8 { code_multiplier: 2 }
    }));

    // Packed Q4_K weight (`q4k`) on RhsB derives SWAR BF16 (mixed atom) and ExactSignedI8(1)
    // (S8 atom), and rejects the incompatible NVFP4 block-scaled atom.
    let q4k_fmt = OperandFormat::from_registry_name("q4k").unwrap();
    let q4k_recs = derive_recipes_for_device_spec_for_role(
        &q4k_fmt,
        &spec,
        Some(demand),
        MatrixOperandRole::RhsB,
    );
    assert_eq!(q4k_recs.len(), 2, "got: {q4k_recs:?}");
    assert!(q4k_recs.iter().any(|r| {
        r.mma() == Some(&mixed_f16_bf16)
            && matches!(
                r.view(),
                OperandView::SwarPacked {
                    target: PackedFloat::BF16x2,
                    ..
                }
            )
    }));
    assert!(q4k_recs.iter().any(|r| {
        r.mma() == Some(&s8_atom)
            && r.view() == OperandView::ExactSignedI8 { code_multiplier: 1 }
    }));
}

#[test]
fn asymmetric_matrix_atom_enforces_side_specific_role_legality() {
    use seismic_operand::{NarrowCode, OperandView, PackedFloat};

    let base = sample_cuda_spec(sample_gpu_uuid());
    let asym_f16_bf16 = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::BF16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };
    let (id, mut caps, limits, floor, hierarchy) = base.into_parts();
    caps.matrix_atoms = vec![asym_f16_bf16.clone()];
    let spec = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("valid spec");

    let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
    let bf16_fmt = OperandFormat::from_registry_name("bf16").unwrap();
    let q4k_fmt = OperandFormat::from_registry_name("q4k").unwrap();
    let nvfp4_fmt = OperandFormat::from_registry_name("gguf_nvfp4").unwrap();

    // Role-ambiguous `derive_recipes_for_device_spec` MUST NOT guess a side for asymmetric atoms.
    assert!(derive_recipes_for_device_spec(&f16_fmt, &spec, None).is_empty());
    assert!(derive_recipes_for_device_spec(&bf16_fmt, &spec, None).is_empty());

    // Asymmetric pair 1: (F16, F16) against (A=F16, B=BF16) -> LhsA gets DirectNative(F16),
    // RhsB gets ScalarDecoded(BF16) (cross-format conversion producing atom.b, NEVER DirectNative(F16)).
    let lhs_f16 =
        derive_recipes_for_device_spec_for_role(&f16_fmt, &spec, None, MatrixOperandRole::LhsA);
    let rhs_f16 =
        derive_recipes_for_device_spec_for_role(&f16_fmt, &spec, None, MatrixOperandRole::RhsB);
    assert_eq!(lhs_f16.len(), 1);
    assert_eq!(lhs_f16[0].view(), OperandView::DirectNative(MatrixElem::F16));
    assert_eq!(rhs_f16.len(), 1);
    assert_eq!(
        rhs_f16[0].view(),
        OperandView::ScalarDecoded(seismic_lang::types::DType::BF16),
        "F16 source for RhsB of (A=F16, B=BF16) must convert to BF16 (never DirectNative(F16)), got: {rhs_f16:?}"
    );

    // Asymmetric pair 2: BF16 on LhsA of (A=F16, B=BF16) -> ScalarDecoded(F16) (never DirectNative(BF16)).
    let lhs_bf16 =
        derive_recipes_for_device_spec_for_role(&bf16_fmt, &spec, None, MatrixOperandRole::LhsA);
    assert_eq!(lhs_bf16.len(), 1);
    assert_eq!(
        lhs_bf16[0].view(),
        OperandView::ScalarDecoded(seismic_lang::types::DType::F16),
        "BF16 source for LhsA of (A=F16, B=BF16) must convert to F16 (never DirectNative(BF16)), got: {lhs_bf16:?}"
    );

    // Incompatible integer dense format is rejected on both sides.
    let i32_fmt = OperandFormat::from_registry_name("i32").unwrap();
    assert!(
        derive_recipes_for_device_spec_for_role(&i32_fmt, &spec, None, MatrixOperandRole::LhsA)
            .is_empty()
    );
    assert!(
        derive_recipes_for_device_spec_for_role(&i32_fmt, &spec, None, MatrixOperandRole::RhsB)
            .is_empty()
    );

    // Positive asymmetric pair: (F16, BF16) against (A=F16, B=BF16) -> BOTH sides succeed with exact views.
    let rhs_bf16 =
        derive_recipes_for_device_spec_for_role(&bf16_fmt, &spec, None, MatrixOperandRole::RhsB);
    assert_eq!(rhs_bf16.len(), 1);
    assert_eq!(
        rhs_bf16[0].view(),
        OperandView::DirectNative(MatrixElem::BF16)
    );
    assert_eq!(lhs_f16[0].mma(), Some(&asym_f16_bf16));
    assert_eq!(rhs_bf16[0].mma(), Some(&asym_f16_bf16));

    // Two packed operands eligible for both F16 and BF16 must each derive their exact
    // side's decoded view and side-specific bind requirements (`DecodedWeightFitsF16` on F16 only).
    let q4k_lhs =
        derive_recipes_for_device_spec_for_role(&q4k_fmt, &spec, None, MatrixOperandRole::LhsA);
    let q4k_rhs =
        derive_recipes_for_device_spec_for_role(&q4k_fmt, &spec, None, MatrixOperandRole::RhsB);
    assert_eq!(q4k_lhs.len(), 1);
    assert_eq!(q4k_rhs.len(), 1);
    assert_eq!(q4k_lhs[0].view().produced_matrix_elem(), Some(MatrixElem::F16));
    assert!(matches!(
        q4k_lhs[0].view(),
        OperandView::SwarPacked {
            target: PackedFloat::F16x2,
            ..
        }
    ));
    assert_eq!(q4k_rhs[0].view().produced_matrix_elem(), Some(MatrixElem::BF16));
    assert!(matches!(
        q4k_rhs[0].view(),
        OperandView::SwarPacked {
            target: PackedFloat::BF16x2,
            ..
        }
    ));

    let nvfp4_lhs =
        derive_recipes_for_device_spec_for_role(&nvfp4_fmt, &spec, None, MatrixOperandRole::LhsA);
    let nvfp4_rhs =
        derive_recipes_for_device_spec_for_role(&nvfp4_fmt, &spec, None, MatrixOperandRole::RhsB);
    assert_eq!(nvfp4_lhs.len(), 1);
    assert_eq!(nvfp4_rhs.len(), 1);
    assert_eq!(
        nvfp4_lhs[0].view(),
        OperandView::NativeUnpack {
            from: NarrowCode::E2M1,
            to: PackedFloat::F16x2,
        }
    );
    assert_eq!(
        nvfp4_rhs[0].view(),
        OperandView::NativeUnpack {
            from: NarrowCode::E2M1,
            to: PackedFloat::BF16x2,
        }
    );
}

#[test]
fn plane_synthesis_context_from_device_spec_never_assumes_unproven_16b_alignment() {
    use seismic_operand::recipe::{synthesize_plane_access_recipes, OperandFamilySpec};

    let cuda_spec = sample_cuda_spec(sample_gpu_uuid());
    let ctx_unproven_zero = PlaneSynthesisContext::from_device_spec(&cuda_spec, 0);
    let ctx_unproven_one = PlaneSynthesisContext::from_device_spec(&cuda_spec, 1);
    assert_eq!(ctx_unproven_zero.dialect, PlaneDialect::Cuda);
    assert_eq!(ctx_unproven_zero.origin_align_bytes, 1);
    assert_eq!(
        ctx_unproven_zero.slab_align_bytes,
        cuda_spec.limits().min_buffer_alignment_bytes
    );
    assert_eq!(ctx_unproven_zero, ctx_unproven_one);

    // Synthesizing plane access recipes with unproven 1B alignment MUST NOT claim 16B loads.
    let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
    let recipes = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: f16_fmt.clone(),
            static_n: Some(64),
            static_k: Some(128),
        },
        &ctx_unproven_one,
    );
    assert_eq!(recipes.len(), 1);
    assert_eq!(recipes[0].align_proofs.origin_align_bytes, 1);
    assert!(
        recipes[0]
            .vector_candidates
            .iter()
            .all(|c| c.width_bytes <= 2),
        "unproven 1B alignment must not synthesize >2B vector loads, got: {:?}",
        recipes[0].vector_candidates
    );

    // Proven 16B alignment unlocks 16B vector loads cleanly.
    let ctx_proven_16 = PlaneSynthesisContext::from_device_spec(&cuda_spec, 16);
    assert_eq!(ctx_proven_16.origin_align_bytes, 16);
    let recipes_16 = synthesize_plane_access_recipes(
        &OperandFamilySpec::Contraction {
            format: f16_fmt,
            static_n: Some(64),
            static_k: Some(128),
        },
        &ctx_proven_16,
    );
    assert_eq!(recipes_16[0].align_proofs.origin_align_bytes, 16);
    assert!(recipes_16[0]
        .vector_candidates
        .iter()
        .any(|c| c.width_bytes == 16));
}

#[test]
fn device_physics_implements_measured_ceilings_and_feeds_floor_ledger() {
    use seismic_measure::{
        CalibrationError, CollectiveTransfer, ContentionDomainKey, DeviceEngineWork, EngineWork,
        ExecutionGap, FloorError, FloorLedger, FloorRung, InterconnectContentionProbe,
        MeasuredCeilings, MemoryHierarchyProbe, PipeKind, PipeThroughputProbe, StoreKey,
        SubmissionQuantumProbe, Terms, TransferRouteKey,
    };
    use seismic_operand::DevicePhysics;
    use std::collections::BTreeMap;

    let spec = sample_cuda_spec(sample_gpu_uuid());
    let base_digest = spec.legality_digest_bytes();
    let base_physics = DevicePhysics::test_fixture(&spec, |_| Ok(1.0)).unwrap();

    let exec = spec.default_executor_key();
    let store = spec.default_store_key();
    let host_store = StoreKey::from("host-ram");
    let bus_domain = ContentionDomainKey::from("pcie-root:0");

    // DevicePhysics without populated ceilings fails closed on MeasuredCeilings queries.
    assert!(matches!(
        base_physics.check_executor(&exec),
        Err(CalibrationError::MissingExecutor(_))
    ));
    assert!(matches!(
        base_physics.store_peak_bw_gbs(&store),
        Err(CalibrationError::MissingStore(_))
    ));
    let mut bytes = BTreeMap::new();
    bytes.insert(store.clone(), 100_000_000);
    let gap = ExecutionGap::from_components(1, 5.0, 0.0, 0.0, 0.0).unwrap();
    let uncal_err = FloorLedger::compute(
        FloorRung::Rung0ExactM1,
        &base_physics,
        &exec,
        bytes.clone(),
        &[],
        0.0,
        gap,
    )
    .unwrap_err();
    assert!(matches!(
        uncal_err,
        FloorError::Calibration(CalibrationError::MissingExecutor(_))
    ));

    // Sustained-only MemoryTierPhysics MUST NOT silently alias sustained_bw_gbs as store_peak_bw_gbs.
    let sustained_only =
        MemoryHierarchyProbe::from_measured_bandwidth(800.0, 0.01, None, "cuda:0:dram-only")
            .unwrap();
    let partial_physics = base_physics
        .clone()
        .with_memory_tier_physics(store.clone(), sustained_only)
        .unwrap();
    assert!(matches!(
        partial_physics.store_peak_bw_gbs(&store),
        Err(CalibrationError::MissingStorePeakBandwidth(_))
    ));

    // Populate single-owner DevicePhysics directly with seismic-measure probe outputs.
    let mem_tier = MemoryHierarchyProbe::from_measured_peak_and_sustained(
        1_200.0,
        1_000.0,
        0.01,
        None,
        "cuda:0:hbm",
    )
    .unwrap();
    let pipe_rates = PipeThroughputProbe::from_measured_rates(
        &[(PipeKind::ScalarF32Fma, 50_000.0)],
        0.01,
        "cuda:0:pipes",
    )
    .unwrap();
    let submission =
        SubmissionQuantumProbe::from_measured_timings(5.0, 12.0, 0.01, "cuda:0:submit").unwrap();
    let route = TransferRouteKey::new(host_store.clone(), store.clone());
    let link_terms = Terms::new([10.0e-6, 1.0 / 50e9]).unwrap();
    let curve = InterconnectContentionProbe::transfer_curve_from_two_regime_terms(
        link_terms,
        link_terms,
        64 * 1024,
        Some(bus_domain.clone()),
        &[1_000_000, 10_000_000, 50_000_000],
        "host-to-cuda0",
    );
    let contention = InterconnectContentionProbe::contention_physics_from_bandwidth(
        50.0,
        0.85,
        vec![route.clone()],
        "pcie-root:0",
    )
    .unwrap();

    let calibrated = base_physics
        .with_memory_tier_physics(store.clone(), mem_tier)
        .unwrap()
        .with_pipe_rates(exec.clone(), pipe_rates)
        .with_submission_physics(exec.clone(), submission)
        .with_transfer_curve(route, curve)
        .with_contention_physics(bus_domain.clone(), contention)
        .unwrap();

    assert_eq!(calibrated.spec().legality_digest_bytes(), base_digest);
    assert!((calibrated.store_peak_bw_gbs(&store).unwrap().get().get() - 1_200.0).abs() < 1e-9);

    let ledger = FloorLedger::compute(
        FloorRung::Rung0ExactM1,
        &calibrated,
        &exec,
        bytes.clone(),
        &[EngineWork {
            pipe: PipeKind::ScalarF32Fma,
            compulsory_ops: 2.5e9,
        }],
        0.0,
        gap,
    )
    .unwrap();
    let expected_bytes_ms = 100_000_000.0 / (1_200.0 * 1e6);
    assert!((ledger.l_bytes_ms - expected_bytes_ms).abs() < 1e-9);
    assert!((ledger.l_compute_ms - 0.05).abs() < 1e-9);
    assert!((ledger.l_floor_ms - expected_bytes_ms).abs() < 1e-9);

    let multi = FloorLedger::compute_multi_device(
        FloorRung::Rung0ExactM1,
        &calibrated,
        bytes,
        &[DeviceEngineWork {
            executor: exec.clone(),
            work: EngineWork {
                pipe: PipeKind::ScalarF32Fma,
                compulsory_ops: 2.5e9,
            },
        }],
        &[CollectiveTransfer::direct(
            host_store.clone(),
            store.clone(),
            bus_domain.clone(),
            10_000_000,
            1,
        )],
        0.0,
        gap,
    )
    .unwrap();
    assert!(multi.l_comm_ms > 0.20 && multi.l_comm_ms < 0.22);
    assert!((multi.l_floor_ms - multi.l_comm_ms).abs() < 1e-9);

    // CalibrationRecord JSON round-trip preserves all calibrated ceilings on DevicePhysics.
    let json = serde_json::to_string(&calibrated).unwrap();
    let record: seismic_operand::CalibrationRecord = serde_json::from_str(&json).unwrap();
    let roundtrip = spec.restore_calibration(record).unwrap();
    assert_eq!(roundtrip.spec().legality_digest_bytes(), base_digest);
    assert_eq!(
        roundtrip.store_peak_bw_gbs(&store).unwrap(),
        calibrated.store_peak_bw_gbs(&store).unwrap()
    );
    assert_eq!(
        roundtrip
            .pipe_rate_gops(&exec, &PipeKind::ScalarF32Fma)
            .unwrap(),
        calibrated
            .pipe_rate_gops(&exec, &PipeKind::ScalarF32Fma)
            .unwrap()
    );
    assert_eq!(
        roundtrip.contention_domain(&bus_domain).unwrap(),
        calibrated.contention_domain(&bus_domain).unwrap()
    );
    assert!(
        (roundtrip
            .transfer_us(&host_store, &store, 10_000_000, 1)
            .unwrap()
            - calibrated
                .transfer_us(&host_store, &store, 10_000_000, 1)
                .unwrap())
        .abs()
            < 1e-9
    );
}

#[test]
fn measured_physics_requires_each_qualified_service_and_preserves_legality() {
    use seismic_operand::{
        CalibrationFailure, ExecutionPhysics, GpuPhysics, GpuScalarOp, GpuUniversalScalarOp,
        PhysicalService::*,
    };
    let device = sample_cuda_spec(sample_gpu_uuid());
    let legality = device.legality_digest_bytes();
    let legal_atoms = device.legal_matrix_atoms();
    assert_eq!(legal_atoms.len(), 1);
    let first_atom_id = legal_atoms[0].id();

    let required = device.calibrate_fixture(|_| Ok(1.)).unwrap().required_services();
    assert!(required.contains(&Matrix(first_atom_id)));
    assert!(required.contains(&SubgroupBarrier));
    assert!(required.contains(&GpuScalar(GpuScalarOp::Universal(
        GpuUniversalScalarOp::StrictDivF32
    ))));
    assert!(required.contains(&GpuScalar(GpuScalarOp::Universal(
        GpuUniversalScalarOp::Exp2F32
    ))));
    assert!(!required.iter().any(|key| matches!(key, CpuScalar(..))));
    assert_eq!(
        required.iter().filter(|k| matches!(k, PackedIntDot(..))).count(),
        3
    );
    for &absent in &required {
        let failure = device
            .calibrate_fixture(|key| {
                if key == absent {
                    Err("probe refused".into())
                } else {
                    Ok(1.0)
                }
            })
            .unwrap_err();
        assert_eq!(
            failure,
            CalibrationFailure::Measurements(vec![(absent, "probe refused".into())])
        );
    }
    for invalid in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(device.calibrate_fixture(|_| Ok(invalid)).is_err());
    }
    let complete = device
        .calibrate_fixture(|key| Ok(if key == Matrix(first_atom_id) { 37.0 } else { 3.0 }))
        .unwrap();
    assert_eq!(complete.get(DramRead).unwrap(), 3.0);
    assert!(matches!(
        complete.execution(),
        ExecutionPhysics::Gpu(GpuPhysics::Subgroups { .. })
    ));
    assert_eq!(complete.matrix(legal_atoms[0]).unwrap().ops_per_ns().nominal(), 37.0);
    let entries = complete.observations();
    assert_eq!(device.legality_digest_bytes(), legality);
    let wire = serde_json::to_value(&device).unwrap();
    assert!(wire.get("physics").is_none());
    assert!(wire.get("measured_memory_tiers").is_none());
    assert!(wire.get("measured_pipe_rates").is_none());
    assert_eq!(serde_json::from_value::<DeviceSpec>(wire).unwrap(), device);
    let mut incomplete = serde_json::to_value(&entries).unwrap();
    incomplete["values"].as_array_mut().unwrap().pop();
    assert_eq!(
        device.restore_calibration(serde_json::from_value(incomplete).unwrap()),
        Err(CalibrationFailure::InvalidCalibration)
    );
    let foreign = sample_cuda_spec(PhysicalIdentity::Registry(42));
    assert!(foreign.restore_calibration(entries.clone()).is_err());
    let serialized = serde_json::to_value(&entries).unwrap();
    for i in 0..required.len() {
        let mut wrong = serialized.clone();
        wrong["values"][i] = serialized["values"][(i + 1) % required.len()].clone();
        assert!(device
            .restore_calibration(serde_json::from_value(wrong).unwrap())
            .is_err());
    }
    assert_eq!(device.restore_calibration(entries).unwrap(), complete);
    let changed = device
        .clone()
        .with_hierarchy({
            let mut hierarchy = device.hierarchy().clone();
            hierarchy.memory_levels.clear();
            hierarchy
        })
        .unwrap();
    assert_eq!(complete.spec().as_ref(), &device);
    assert_ne!(changed.hierarchy(), complete.spec().hierarchy());
    assert_eq!(changed.legality_digest_bytes(), legality);
}

#[test]
fn observed_service_extrema_survive_restoration_without_becoming_bounds() {
    use seismic_operand::{PhysicalService::*, SampledRate};
    let device = sample_cuda_spec(sample_gpu_uuid());
    let first_atom_id = device.legal_matrix_atoms()[0].id();
    assert!(SampledRate::new(2., 1., 4., 10).is_err());
    assert!(SampledRate::new(1., 2., 4., 1).is_err());
    assert!(SampledRate::new(1., 2., 4., 0).is_err());
    assert!(serde_json::from_str::<SampledRate>("[3,1,2,10,false]").is_err());
    let vector = SampledRate::new(1., 2., 4., 10).unwrap();
    let measured = device
        .calibrate_sampled_fixture(|key| {
            if key == VectorF32 {
                Ok(vector)
            } else {
                SampledRate::single(3.)
            }
        })
        .unwrap();
    assert_eq!(measured.vector_f32_samples(), vector);
    assert_eq!(measured.vector_f32(), 2.);
    assert_eq!(measured.get_samples(VectorF32).unwrap(), vector);
    assert_eq!(
        measured.get_samples(Matrix(first_atom_id)).unwrap().sample_count(),
        1
    );
    let wire = serde_json::to_value(&measured).unwrap();
    let restored = device
        .restore_calibration(serde_json::from_value(wire).unwrap())
        .unwrap();
    assert_eq!(restored.vector_f32_samples(), vector);
    assert_eq!(measured.memory().curve(), restored.memory().curve());
    let launch = seismic_operand::LaunchRate::differential(vector).unwrap();
    assert!(device.calibrate_sampled(Vec::new(), Ok(launch), |_| Ok(vector)).is_err());
    assert!(device.calibrate_attributed(Vec::new(), Ok(launch), |_| Ok(vector)).is_err());
    assert!(device.calibrate_sampled_fixture(|_| Ok(vector)).is_ok());
    assert!(device
        .calibrate_sampled_fixture(|_| Ok(vector.inclusive()))
        .is_err());
}

#[test]
fn operational_reads_require_the_exact_execution_and_never_supply_tier_rates() {
    use seismic_operand::{MemoryPhysics, PhysicalService::*, PrimedGridRead, ReadObservation};
    let device = sample_cuda_spec(sample_gpu_uuid());
    let key = PrimedGridRead {
        bytes: 1 << 20,
        grid_ctas: 64,
        block_threads: 128,
        subgroup_width: 32,
    };
    let read = ReadObservation::new(key, [120., 113., 118., 114., 117.]).unwrap();
    assert!(ReadObservation::new(key, [f64::NAN; 5]).is_err());
    let small = ReadObservation::new(
        PrimedGridRead {
            bytes: key.bytes / 2,
            ..key
        },
        [234.; 5],
    )
    .unwrap();
    let physics = device
        .calibrate_operational(vec![small, read], |service| {
            assert!(!matches!(service, DramRead | L2Read));
            Ok(3.)
        })
        .unwrap();
    assert!(physics.get(DramRead).is_err());
    assert!(physics.get(L2Read).is_err());
    let MemoryPhysics::Operational {
        dram_read: None,
        l2_read: None,
        curve: reads,
    } = physics.memory()
    else {
        panic!("expected scoped reads")
    };
    assert_eq!(reads.at(key), Ok(&read));
    assert_eq!(reads.rate(key.bytes).nominal(), 117.);
    assert_eq!(reads.rate(key.bytes / 2).nominal(), 234.);
    assert_eq!(reads.rate(key.bytes * 3).nominal(), 117.);
    assert_eq!(reads.rate(16).nominal(), 234.);
    let held_out = key.bytes * 3 / 4;
    assert!(reads.at(PrimedGridRead { bytes: held_out, ..key }).is_err());
    assert!((reads.rate(held_out).nominal() - 140.4).abs() < 1e-9);
    assert_eq!(read.samples_bytes_per_ns()[2], 117.);
    for other in [
        PrimedGridRead { bytes: key.bytes + 16, ..key },
        PrimedGridRead { grid_ctas: 32, ..key },
        PrimedGridRead { block_threads: 256, ..key },
        PrimedGridRead { subgroup_width: 16, ..key },
    ] {
        assert!(reads.at(other).is_err());
    }
    let record = physics.observations();
    let wire = serde_json::to_value(&record).unwrap();
    let restored = device
        .restore_calibration(serde_json::from_value(wire.clone()).unwrap())
        .unwrap();
    assert_eq!(restored.observations(), record);
    let mut corrupt = wire.clone();
    corrupt["reads"][0]["samples"][1] = 0.into();
    assert!(device
        .restore_calibration(serde_json::from_value(corrupt).unwrap())
        .is_err());
    let mut stripped = wire;
    stripped["reads"] = serde_json::json!([]);
    assert!(device
        .restore_calibration(serde_json::from_value(stripped).unwrap())
        .is_err());
    assert!(device
        .calibrate_operational(vec![read, small], |service| {
            if service == Launch {
                Err("missing launch".into())
            } else {
                Ok(2.)
            }
        })
        .is_err());
    assert!(device.calibrate_operational(vec![read, read], |_| Ok(2.)).is_err());
    assert!(device.calibrate_operational(vec![], |_| Ok(2.)).is_err());
    assert_eq!(physics, restored);
}

#[test]
fn repeated_grid_read_bills_one_dispatch_even_above_measured_range() {
    use seismic_operand::{MemoryPhysics, PrimedGridRead, ReadObservation};
    let device = sample_cuda_spec(sample_gpu_uuid());
    let mut knots = Vec::new();
    // 100ns initial window plus a measured 20ns each repeated sweep.
    for bytes in [4096u64, 2048] {
        let key = PrimedGridRead {
            bytes,
            grid_ctas: 4,
            block_threads: 128,
            subgroup_width: 32,
        };
        knots.push(
            ReadObservation::paired_grid(key, [bytes as f64 / 100.; 5], 4, [60e-9; 3]).unwrap(),
        );
    }
    let physics = device.calibrate_operational(knots, |_| Ok(1.)).unwrap();
    let MemoryPhysics::Operational { curve: reads, .. } = physics.memory() else {
        panic!("unreported cache")
    };
    for (footprint, traffic, expected) in [
        (4096, 4096, 100.),
        (4096, 8192, 120.),
        (4096, 16384, 160.),
        (8192, 8192, 120.),
    ] {
        let cost = reads.cost(footprint, traffic).resolved().unwrap();
        assert!(cost.includes_dispatch());
        assert!((cost.nominal() - expected).abs() < 1e-10);
    }
}

#[test]
fn flat_launch_amortized_batch_roundtrip_and_inclusive_rejection() {
    use seismic_operand::{
        DispatchEstimatorOrigin, LaunchRate, PrimedGridRead, ReadObservation, SampledRate,
    };
    let device = sample_cuda_spec(sample_gpu_uuid());
    let raw = SampledRate::new(1_200.0, 1_500.0, 1_900.0, 8).unwrap();

    // Launch can NEVER be tagged `.inclusive()`.
    assert!(LaunchRate::new(raw.inclusive(), DispatchEstimatorOrigin::AmortizedBatch).is_err());
    assert!(LaunchRate::differential(raw.inclusive()).is_err());

    let amortized = LaunchRate::amortized_batch(raw).unwrap();
    assert_eq!(amortized.origin(), DispatchEstimatorOrigin::AmortizedBatch);
    assert!(amortized.is_amortized_batch());
    assert!(!amortized.rate().includes_dispatch());

    let reads = [4096u64, 2048]
        .into_iter()
        .map(|bytes| {
            ReadObservation::new(
                PrimedGridRead {
                    bytes,
                    grid_ctas: 4,
                    block_threads: 128,
                    subgroup_width: 32,
                },
                [100.; 5],
            )
            .unwrap()
        })
        .collect();
    let physics = device
        .calibrate_with_launch(false, false, reads, Ok(amortized), |_| SampledRate::single(2.0))
        .unwrap();
    assert_eq!(physics.launch_origin(), DispatchEstimatorOrigin::AmortizedBatch);
    assert_eq!(physics.launch_rate(), amortized);
    assert!(!physics.launch_samples().includes_dispatch());

    // Round-trip through JSON preserves AmortizedBatch origin and rejects tampered inclusive Launch.
    let wire = serde_json::to_value(&physics).unwrap();
    let restored = device
        .restore_calibration(serde_json::from_value(wire.clone()).unwrap())
        .unwrap();
    assert_eq!(restored.launch_origin(), DispatchEstimatorOrigin::AmortizedBatch);
    assert_eq!(restored, physics);

    let mut tampered = wire.clone();
    for entry in tampered["values"].as_array_mut().unwrap() {
        if entry[0] == serde_json::json!("Launch") {
            entry[1][4] = serde_json::json!(true);
        }
    }
    assert!(device
        .restore_calibration(serde_json::from_value(tampered).unwrap())
        .is_err());

    // Missing `launch_origin` on deserialize MUST fail (never default to DifferentialSlope).
    let mut missing_origin = wire;
    missing_origin
        .as_object_mut()
        .unwrap()
        .remove("launch_origin");
    assert!(serde_json::from_value::<seismic_operand::CalibrationRecord>(missing_origin).is_err());
}

#[test]
fn legal_matrix_atom_id_ordered_identity_restore_and_backend_filtering() {
    use seismic_operand::{
        CalibrationFailure, CpuArchKind, CpuScalarOp, ExecutionPhysics, PhysicalService::*,
        ResidencyLimits, UnsupportedService,
    };

    // 1. GPU spec with: [0] illegal Thread atom (excluded), [1] legal Subgroup atom,
    //    [2] duplicate alias of [1] (deduplicated, still resolvable in O(1)),
    //    [3] distinct legal Subgroup atom.
    let base = sample_cuda_spec(sample_gpu_uuid());
    let (id, mut caps, limits, floor, hierarchy) = base.into_parts();
    let subgroup_a = caps.matrix_atoms[0].clone();
    let mut thread_atom = subgroup_a.clone();
    thread_atom.scope = MatrixAtomScope::Thread;
    thread_atom.required_subgroup_size = None;
    let mut subgroup_b = subgroup_a.clone();
    subgroup_b.a = MatrixElem::BF16;
    subgroup_b.b = MatrixElem::BF16;
    caps.matrix_atoms = vec![
        thread_atom.clone(),
        subgroup_a.clone(),
        subgroup_a,
        subgroup_b.clone(),
    ];
    let gpu = DeviceSpec::try_new(id.clone(), caps, limits.clone(), floor, hierarchy.clone())
        .unwrap();

    let legal = gpu.legal_matrix_atoms();
    assert_eq!(legal.len(), 2);
    // Dense IDs are 0, 1 while physical capability_indices are 1, 3!
    assert_eq!(legal[0].id().dense_index(), 0);
    assert_eq!(legal[0].capability_index(), 1);
    assert_eq!(legal[0].chosen_width(), 32);
    assert_eq!(legal[1].id().dense_index(), 1);
    assert_eq!(legal[1].capability_index(), 3);
    assert_eq!(gpu.legal_matrix_atom_for_capability(0), None);
    // Duplicate alias capability_index=2 resolves to canonical legal[0]!
    assert_eq!(
        gpu.legal_matrix_atom_for_capability(1).unwrap().id(),
        legal[0].id()
    );
    assert_eq!(
        gpu.legal_matrix_atom_for_capability(2).unwrap().id(),
        legal[0].id()
    );
    assert_eq!(
        gpu.legal_matrix_atom_for_capability(3).unwrap().id(),
        legal[1].id()
    );

    let physics = gpu
        .calibrate_fixture(|svc| {
            Ok(match svc {
                Matrix(id) if id == legal[0].id() => 111.0,
                Matrix(id) if id == legal[1].id() => 222.0,
                _ => 5.0,
            })
        })
        .unwrap();
    assert_eq!(physics.matrix_services().len(), 2);
    assert_eq!(physics.matrix(legal[0]).unwrap().capability_index(), 1);
    assert_eq!(
        physics.matrix(legal[0]).unwrap().ops_per_ns().nominal(),
        111.0
    );
    assert_eq!(physics.matrix(legal[1]).unwrap().capability_index(), 3);
    assert_eq!(
        physics.matrix(legal[1]).unwrap().ops_per_ns().nominal(),
        222.0
    );

    // Adversarial control (c): duplicate capability alias resolves in O(1) to identical canonical rate.
    assert_eq!(physics.resolve_matrix(0), None);
    let orig_ref = physics.resolve_matrix(1).expect("canonical cap_idx 1");
    let alias_ref = physics.resolve_matrix(2).expect("duplicate alias cap_idx 2");
    assert_eq!(orig_ref, alias_ref);
    assert_eq!(alias_ref.ops_per_ns().nominal(), 111.0);
    assert_eq!(
        physics.resolve_matrix(3).unwrap().ops_per_ns().nominal(),
        222.0
    );

    // Adversarial control (a): foreign spec with same dense ordinal (0) but different atom
    // must NEVER silently return the wrong atom or panic!
    let mut foreign_caps = gpu.capabilities().clone();
    foreign_caps.matrix_atoms = vec![subgroup_b];
    let foreign_gpu = DeviceSpec::try_new(id, foreign_caps, limits, floor, hierarchy).unwrap();
    let foreign_legal = foreign_gpu.legal_matrix_atoms()[0];
    let foreign_id = foreign_legal.id();
    assert_eq!(foreign_id.dense_index(), 0);
    assert_eq!(legal[0].id().dense_index(), 0);
    assert_eq!(
        physics.matrix(foreign_legal),
        Err(UnsupportedService(Matrix(foreign_id)))
    );
    assert_eq!(physics.matrix_for_spec(&foreign_gpu, foreign_id), None);
    assert_eq!(
        physics.get_samples(Matrix(foreign_id)),
        Err(UnsupportedService(Matrix(foreign_id)))
    );
    assert_eq!(gpu.legal_matrix_atom(foreign_id), None);

    // Checked restore rejects reordered, duplicated, and omitted matrix_identities.
    let record = physics.observations();
    let wire = serde_json::to_value(&record).unwrap();

    let mut reordered = wire.clone();
    reordered["matrix_identities"].as_array_mut().unwrap().swap(0, 1);
    assert_eq!(
        gpu.restore_calibration(serde_json::from_value(reordered).unwrap()),
        Err(CalibrationFailure::InvalidCalibration)
    );

    let mut duplicated = wire.clone();
    let first_id = duplicated["matrix_identities"][0].clone();
    duplicated["matrix_identities"][1] = first_id;
    assert_eq!(
        gpu.restore_calibration(serde_json::from_value(duplicated).unwrap()),
        Err(CalibrationFailure::InvalidCalibration)
    );

    let mut omitted = wire;
    omitted["matrix_identities"].as_array_mut().unwrap().pop();
    assert_eq!(
        gpu.restore_calibration(serde_json::from_value(omitted).unwrap()),
        Err(CalibrationFailure::InvalidCalibration)
    );

    // 2. CPU spec preserves Thread/width=1 AMX atoms and returns borrowed packet rows.
    let cpu = DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "test-x86-cpu".to_string(),
        },
        DeviceCapabilities {
            subgroup: SubgroupContract::NoSubgroup,
            subgroup_ops: SubgroupOps::NONE,
            matrix_atoms: vec![thread_atom],
            packed_dots: Vec::new(),
            storage: StorageCapabilities::default(),
            float_controls: FloatControlCapabilities::default(),
            execution_mode_edges: Vec::new(),
        },
        HardExecutionLimits {
            max_threads_per_cta: 1,
            max_local_size: [1, 1, 1],
            residency: ResidencyLimits::Cpu,
            max_smem_bytes_per_cta: 0,
            max_static_smem_bytes_per_cta: 0,
            reserved_smem_bytes_per_cta: 0,
            max_param_bytes: 4096,
            max_grid_dim: [65_535, 1, 1],
            min_buffer_alignment_bytes: 64,
            supports_in_dispatch_host_poll: true,
            max_subgroups_per_cta: None,
        },
        DialectVersionFloor::CpuIsa {
            arch: CpuArchKind::X86_64,
            simd_lanes: 8,
        },
        OnChipHierarchySpec {
            memory_levels: Vec::new(),
            shared_pools: Vec::new(),
            host_numa_node: HostNode::Node(0),
            execution_domain_ids: vec![0, 1],
        },
    )
    .unwrap();
    let cpu_atoms = cpu.legal_matrix_atoms();
    assert_eq!(cpu_atoms.len(), 1);
    assert_eq!(cpu_atoms[0].scope(), MatrixAtomScope::Thread);
    assert_eq!(cpu_atoms[0].chosen_width(), 1);
    assert_eq!(cpu_atoms[0].capability_index(), 0);
    let cpu_physics = cpu.calibrate_fixture(|_| Ok(7.0)).unwrap();
    assert_eq!(
        cpu_physics
            .matrix(cpu_atoms[0])
            .unwrap()
            .ops_per_ns()
            .nominal(),
        7.0
    );
    let ExecutionPhysics::Cpu(cpu_exec) = cpu_physics.execution() else {
        panic!("expected CPU physics");
    };
    assert!(cpu_exec.packet(0).is_none());
    assert!(cpu_exec.packet(9).is_none());
    let row8 = cpu_exec.packet(8).expect("valid 8-lane packet row");
    assert_eq!(row8.active_lanes(), 8);
    assert_eq!(row8.rate(CpuScalarOp::Exp2F32).nominal(), 7.0);
    // Cross-device restore fails cleanly.
    assert_eq!(
        cpu.restore_calibration(record),
        Err(CalibrationFailure::InvalidCalibration)
    );
}

#[test]
fn gpu_opened_physics_narrow_cvt_rates_unify_legality_and_lookup() {
    use seismic_operand::{
        CalibrationFailure, ExecutionPhysics, GpuNarrowCvtOp, GpuScalarOp, PhysicalService::*,
    };

    // CUDA SM89 with storage_buffer_16bit = true: all 3 narrow conversion capabilities present.
    let (id, mut caps, limits, floor, hierarchy) =
        sample_cuda_spec(sample_gpu_uuid()).into_parts();
    caps.storage.storage_buffer_16bit = true;
    let rich_cuda = DeviceSpec::try_new(
        id.clone(),
        caps.clone(),
        limits.clone(),
        floor,
        hierarchy.clone(),
    )
    .unwrap();

    assert!(rich_cuda.supports_gpu_f16_storage());
    assert!(rich_cuda.supports_gpu_bf16_widen());
    assert!(rich_cuda.supports_gpu_bf16_narrow());
    assert_eq!(
        rich_cuda.gpu_q8_dot(),
        Some((0, PackedDotSignMode::SignedSigned))
    );

    let rich_physics = rich_cuda
        .calibrate_fixture(|svc| {
            Ok(match svc {
                GpuScalar(GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F16ToF32)) => 11.0,
                GpuScalar(GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F32ToF16)) => 12.0,
                GpuScalar(GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::Bf16ToF32)) => 13.0,
                GpuScalar(GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F32ToBf16)) => 14.0,
                _ => 2.0,
            })
        })
        .unwrap();
    let ExecutionPhysics::Gpu(rich_gpu) = rich_physics.execution() else {
        panic!("expected GPU physics");
    };
    let f16_rates = rich_gpu
        .scalar()
        .f16_storage()
        .expect("opened physics yields f16 storage rates");
    assert_eq!(f16_rates.f16_to_f32().nominal(), 11.0);
    assert_eq!(f16_rates.f32_to_f16().nominal(), 12.0);
    assert_eq!(
        rich_gpu.scalar().bf16_widen().unwrap().rate().nominal(),
        13.0
    );
    assert_eq!(
        rich_gpu.scalar().bf16_narrow().unwrap().rate().nominal(),
        14.0
    );

    // Adversarial control (b): capability-negative CUDA SM75 without storage_buffer_16bit.
    // Narrow rates live inside the opened DevicePhysics handle itself, so crossing a witness
    // from rich_cuda onto poor_cuda is structurally unrepresentable (zero panics possible).
    caps.storage.storage_buffer_16bit = false;
    let poor_cuda = DeviceSpec::try_new(
        id,
        caps,
        limits,
        DialectVersionFloor::CudaPtx {
            sm_arch: 75,
            ptx_major: 6,
            ptx_minor: 5,
        },
        hierarchy,
    )
    .unwrap();
    assert!(!poor_cuda.supports_gpu_f16_storage());
    assert!(poor_cuda.supports_gpu_bf16_widen());
    assert!(!poor_cuda.supports_gpu_bf16_narrow());
    let poor_physics = poor_cuda.calibrate_fixture(|_| Ok(3.0)).unwrap();
    let ExecutionPhysics::Gpu(poor_gpu) = poor_physics.execution() else {
        panic!("expected GPU physics");
    };
    assert_eq!(poor_gpu.scalar().f16_storage(), None);
    assert!(poor_gpu.scalar().bf16_widen().is_some());
    assert_eq!(poor_gpu.scalar().bf16_narrow(), None);
    // Restoring rich_cuda's calibration onto capability-negative poor_cuda fails cleanly.
    assert_eq!(
        poor_cuda.restore_calibration(rich_physics.observations()),
        Err(CalibrationFailure::InvalidCalibration)
    );
}

#[test]
fn operational_memory_preserves_single_tier_diagnostic_evidence_without_attribution() {
    use seismic_operand::{
        LaunchRate, MemoryPhysics, PhysicalService::*, PrimedGridRead, ReadObservation, SampledRate,
    };
    let device = sample_cuda_spec(sample_gpu_uuid());
    let reads: Vec<_> = [4096u64, 2048]
        .into_iter()
        .map(|bytes| {
            ReadObservation::new(
                PrimedGridRead {
                    bytes,
                    grid_ctas: 4,
                    block_threads: 128,
                    subgroup_width: 32,
                },
                [100.; 5],
            )
            .unwrap()
        })
        .collect();
    let launch = LaunchRate::differential(SampledRate::single(500.0).unwrap()).unwrap();

    // Only DRAM evidenced (no L2): stays Operational, preserves dram_read, attributed() == None.
    let dram_only = device
        .calibrate_with_launch(true, false, reads, Ok(launch), |svc| {
            assert_ne!(svc, L2Read);
            SampledRate::single(if svc == DramRead { 850.0 } else { 2.0 })
        })
        .unwrap();
    assert!(!dram_only.memory().is_attributed());
    assert_eq!(dram_only.memory().attributed(), None);
    assert_eq!(dram_only.memory().dram_read().unwrap().nominal(), 850.0);
    assert_eq!(dram_only.memory().l2_read(), None);
    assert!(matches!(
        dram_only.memory(),
        MemoryPhysics::Operational {
            dram_read: Some(_),
            l2_read: None,
            ..
        }
    ));

    // Round-trip preserves single-tier diagnostic evidence without promoting to Attributed.
    let restored = device.restore_calibration(dram_only.observations()).unwrap();
    assert_eq!(restored, dram_only);
}
