//! T1 parity test: compares compile-time generated `EntryContract` methods
//! (`contract_admit`, `contract_default_params`, `contract_sizing`) bit-for-bit
//! against `CheckedModule` / `native_implementation_at` /
//! `NativeGraphCheckedEntry` across representative entries and all 4 backends.

use seismic::{
    BackendName, ContractError, Element, EntryContract, NativeSpecialization,
    NativeSpecializationError, OperandFormSpec, OperandRole, ScratchSpec, TensorResultSpec,
};
use seismic_lang::checked::NativeOperand;

const ALL_BACKENDS: [BackendName; 4] = [
    BackendName::Cpu,
    BackendName::Metal,
    BackendName::Cuda,
    BackendName::Vulkan,
];

fn assert_contract_parity<E: EntryContract>(
    label: &str,
    elements: &[(&str, Element)],
    dims: &[(&str, u64)],
) {
    for backend in ALL_BACKENDS {
        let impl_opt = seismic::generated::native_implementation_at::<E>(backend, elements)
            .expect("bundle decodes cleanly");

        let checked_bind = seismic::generated::NativeGraphCheckedEntry::bind::<E>(backend, elements)
            .expect("bundle decodes cleanly");

        let Some(implementation) = impl_opt else {
            let err = E::contract_default_params(backend, None, elements, dims).unwrap_err();
            assert!(
                matches!(
                    err,
                    ContractError::NoImplementation(_) | ContractError::UnsupportedElements
                ),
                "{label} ({backend:?}): expected NoImplementation/UnsupportedElements, got {err:?}"
            );
            let err = E::contract_admit(backend, None, elements, dims, &[]).unwrap_err();
            assert!(
                matches!(
                    err,
                    ContractError::NoImplementation(_) | ContractError::UnsupportedElements
                ),
                "{label} ({backend:?}): expected NoImplementation/UnsupportedElements, got {err:?}"
            );
            continue;
        };

        let Ok(checked) = checked_bind else {
            let err = E::contract_default_params(backend, None, elements, dims).unwrap_err();
            assert_eq!(
                err,
                ContractError::UnsupportedElements,
                "{label} ({backend:?}): element domain rejected by CheckedModule"
            );
            continue;
        };

        let dim_lookup = |name: &str| {
            dims.iter()
                .find(|(candidate, _)| *candidate == name)
                .map(|(_, value)| *value)
        };

        let mut statics = NativeSpecialization::new();
        for name in &implementation.statics {
            let value = dim_lookup(name).unwrap_or_else(|| {
                panic!("{label} ({backend:?}): test omitted static dimension `{name}`")
            });
            statics = statics.with_static(name.clone(), value);
        }

        // 1. Compare contract_default_params against default_specialization_without_device.
        let expected_default = implementation.default_specialization_without_device(&statics);
        let actual_default = E::contract_default_params(backend, None, elements, dims);

        let (spec, device_dependent) = match expected_default {
            None => {
                // Implementation's defaults or constraint read `device.NAME`.
                assert!(
                    matches!(actual_default, Err(ContractError::DeviceDependent(_))),
                    "{label} ({backend:?}): expected DeviceDependent, got {actual_default:?}"
                );
                let constraint_reads_device =
                    implementation.constraint.as_ref().is_some_and(|constraint| {
                        let mut reads = Vec::new();
                        constraint.device_reads(&mut reads);
                        !reads.is_empty()
                    });
                if constraint_reads_device {
                    continue;
                }
                let mut first = None;
                let walked = implementation
                    .at_device(&seismic::device::BackendFloor(backend))
                    .walk_admissible(&statics, |configuration| {
                        first = Some(configuration.clone());
                        false
                    });
                match (walked, first) {
                    (Ok(()), Some(spec)) => (spec, true),
                    _ => continue,
                }
            }
            Some(Err(NativeSpecializationError::Inadmissible)) => {
                assert_eq!(
                    actual_default,
                    Err(ContractError::DomainViolation),
                    "{label} ({backend:?}): expected DomainViolation"
                );
                continue;
            }
            Some(Err(NativeSpecializationError::Default { .. })) => {
                assert!(
                    matches!(actual_default, Err(ContractError::NoDefault(_))),
                    "{label} ({backend:?}): expected NoDefault, got {actual_default:?}"
                );
                continue;
            }
            Some(Err(other)) => {
                panic!("{label} ({backend:?}): unexpected default_specialization error: {other}");
            }
            Some(Ok(spec)) => (spec, false),
        };

        let spec_ref = &spec;
        let expected_params: Vec<(&str, u64)> = implementation
            .params
            .iter()
            .map(|p| {
                (
                    p.name.as_str(),
                    spec_ref
                        .param(&p.name)
                        .expect("default specialization binds every entry param"),
                )
            })
            .chain(
                implementation
                    .launches
                    .iter()
                    .enumerate()
                    .flat_map(|(launch_idx, launch)| {
                        launch.params.iter().map(move |p| {
                            (
                                p.name.as_str(),
                                spec_ref
                                    .launch_param(launch_idx, &p.name)
                                    .expect("default specialization binds every launch param"),
                            )
                        })
                    }),
            )
            .collect();

        let params: Vec<(&str, u64)> = if device_dependent {
            expected_params
        } else {
            let params = actual_default.unwrap_or_else(|err| {
                panic!("{label} ({backend:?}): contract_default_params failed: {err:?}")
            });
            assert_eq!(
                params, expected_params,
                "{label} ({backend:?}): default params mismatch"
            );
            params
        };

        // 2. Compare contract_admit against implementation.validate(&spec).
        assert_eq!(
            implementation
                .at_device(&seismic::device::BackendFloor(backend))
                .validate(&spec),
            Ok(()),
            "{label} ({backend:?}): runtime validate should accept default spec"
        );
        assert_eq!(
            E::contract_admit(backend, None, elements, dims, &params),
            Ok(()),
            "{label} ({backend:?}): contract_admit should accept default params"
        );

        // Negative checks on contract_admit: unknown parameter & out-of-domain value.
        let mut with_unknown = params.clone();
        with_unknown.push(("__NO_SUCH_PARAM__", 1));
        assert!(
            matches!(
                E::contract_admit(backend, None, elements, dims, &with_unknown),
                Err(ContractError::InvalidParameter(_))
            ),
            "{label} ({backend:?}): unknown param must fail"
        );

        if !params.is_empty() {
            let mut out_of_domain = params.clone();
            out_of_domain[0].1 = u64::MAX;
            assert!(
                matches!(
                    E::contract_admit(backend, None, elements, dims, &out_of_domain),
                    Err(ContractError::ParameterOutsideDomain { .. })
                ),
                "{label} ({backend:?}): out-of-domain param must fail"
            );
        }

        if let Some(first_static) = implementation.statics.first() {
            let missing_dims: Vec<(&str, u64)> = dims
                .iter()
                .copied()
                .filter(|(name, _)| *name != first_static.as_str())
                .collect();
            assert!(
                matches!(
                    E::contract_admit(backend, None, elements, &missing_dims, &params),
                    Err(ContractError::MissingDimension(dim)) if dim == first_static.as_str()
                ),
                "{label} ({backend:?}): missing static `{first_static}` must fail"
            );
        }

        // 3. Compare contract_sizing against CheckedModule / NativeGraphCheckedEntry.
        let sizing = E::contract_sizing(backend, None, elements, dims, &params).unwrap_or_else(|err| {
            panic!("{label} ({backend:?}): contract_sizing failed: {err:?}")
        });

        // 3a. Results parity.
        let (_, expected_results_meta) = checked
            .shapes(dims)
            .unwrap_or_else(|err| panic!("{label} ({backend:?}): checked.shapes failed: {err}"));
        let expected_results: Vec<TensorResultSpec> = expected_results_meta
            .into_iter()
            .flatten()
            .map(|meta| TensorResultSpec {
                element: meta.element,
                bytes: meta.canonical_bytes,
            })
            .collect();
        assert_eq!(
            sizing.results, expected_results,
            "{label} ({backend:?}): result specs mismatch"
        );

        // 3b. Scratch parity.
        let param_lookup = |name: &str| spec.param(name);
        let expected_scratch: Vec<ScratchSpec> = implementation
            .scratch
            .iter()
            .map(|buffer| {
                let bytes = buffer
                    .charge(&dim_lookup, &param_lookup)
                    .unwrap_or_else(|err| {
                        panic!(
                            "{label} ({backend:?}): scratch `{}` charge failed: {err}",
                            buffer.name
                        )
                    });
                ScratchSpec {
                    bytes,
                    sync: buffer.sync,
                    emission: buffer.emission,
                }
            })
            .collect();
        assert_eq!(
            sizing.scratch, expected_scratch,
            "{label} ({backend:?}): scratch specs mismatch"
        );

        // 3c. Operand forms parity.
        let expected_operands: Vec<OperandFormSpec> = implementation
            .scratch
            .iter()
            .enumerate()
            .filter_map(|(scratch_index, buffer)| {
                buffer.operand.as_ref().map(|operand| match operand {
                    NativeOperand::Formed {
                        parameter,
                        formation,
                        pairs,
                        rows,
                        norm,
                        formed,
                        recipe,
                    } => OperandFormSpec {
                        scratch_index,
                        role: OperandRole::Formed {
                            parameter: *parameter,
                            formation: *formation,
                            pairs: pairs.holds(&dim_lookup, &param_lookup).unwrap(),
                            formed: formed.holds(&dim_lookup, &param_lookup).unwrap(),
                            recipe: seismic_lang::registry::OperandRecipe::from_code(
                                recipe.evaluate(&dim_lookup, &param_lookup).unwrap(),
                            )
                            .expect("valid operand recipe code"),
                        },
                        rows: *rows,
                        norm: *norm,
                    },
                    NativeOperand::Emitted { result, rows, norm } => OperandFormSpec {
                        scratch_index,
                        role: OperandRole::Emitted { result: *result },
                        rows: *rows,
                        norm: *norm,
                    },
                })
            })
            .collect();
        assert_eq!(
            sizing.operand_forms, expected_operands,
            "{label} ({backend:?}): operand forms mismatch"
        );

        // 3d. Active launches parity (including repeat rounds).
        let active: Vec<bool> = implementation
            .launches
            .iter()
            .enumerate()
            .map(|(launch_idx, launch)| {
                let launch_param_lookup = |name: &str| {
                    spec.launch_param(launch_idx, name)
                        .or_else(|| spec.param(name))
                };
                match &launch.when {
                    None => true,
                    Some(cond) => cond.holds(&dim_lookup, &launch_param_lookup).unwrap(),
                }
            })
            .collect();
        let rounds = match &implementation.repeat {
            None => 1u64,
            Some(repeat) => repeat.count.evaluate(&dim_lookup, &param_lookup).unwrap(),
        };
        let expected_active_launches = implementation
            .dispatch_order(rounds)
            .filter(|&ordinal| active[ordinal])
            .count() as u64;
        assert_eq!(
            sizing.active_launches, expected_active_launches,
            "{label} ({backend:?}): active launches mismatch"
        );
    }
}

#[test]
fn dense_expand_parity_all_backends() {
    let bf16 = Element::bf16();
    let f32 = Element::f32();
    let q4k = Element::named("q4k").expect("q4k registered");

    let dims_decode = [
        ("M", 1),
        ("O", 1),
        ("H", 2048),
        ("PT", 1),
        ("NM", 2048),
        ("F", 5632),
        ("GS", 0),
        ("US", 0),
        ("GB", 0),
        ("UB", 0),
        ("LB", 0),
    ];
    let dims_prefill = [
        ("M", 128),
        ("O", 128),
        ("H", 2048),
        ("PT", 1),
        ("NM", 2048),
        ("F", 5632),
        ("GS", 0),
        ("US", 0),
        ("GB", 0),
        ("UB", 0),
        ("LB", 0),
    ];
    let dims_streams_decode = [
        ("M", 1),
        ("O", 1),
        ("H", 2048),
        ("PT", 4),
        ("NM", 0),
        ("F", 5632),
        ("GS", 0),
        ("US", 0),
        ("GB", 0),
        ("UB", 0),
        ("LB", 0),
    ];
    let dims_streams_prefill = [
        ("M", 128),
        ("O", 128),
        ("H", 2048),
        ("PT", 4),
        ("NM", 0),
        ("F", 5632),
        ("GS", 0),
        ("US", 0),
        ("GB", 0),
        ("UB", 0),
        ("LB", 0),
    ];

    for (tag, dims) in [
        ("decode", &dims_decode[..]),
        ("prefill", &dims_prefill[..]),
        ("streams-decode", &dims_streams_decode[..]),
        ("streams-prefill", &dims_streams_prefill[..]),
    ] {
        assert_contract_parity::<magnitude_kernels::dense_expand::Entry>(
            &format!("dense_expand/{tag}/bf16"),
            &[("A", bf16), ("NW", f32), ("GW", bf16), ("UW", bf16)],
            dims,
        );
        assert_contract_parity::<magnitude_kernels::dense_expand::Entry>(
            &format!("dense_expand/{tag}/q4k"),
            &[("A", bf16), ("NW", f32), ("GW", q4k), ("UW", q4k)],
            dims,
        );
    }
}

#[test]
fn dense_output_parity_all_backends() {
    let bf16 = Element::bf16();
    let q4k = Element::named("q4k").expect("q4k registered");

    let dims_single = [
        ("M", 32),
        ("O", 32),
        ("H", 2048),
        ("SN", 1),
        ("IN", 0),
        ("F", 5632),
        ("DS", 0),
        ("DB", 0),
    ];
    let dims_streams = [
        ("M", 32),
        ("O", 32),
        ("H", 2048),
        ("SN", 4),
        ("IN", 4),
        ("F", 5632),
        ("DS", 0),
        ("DB", 0),
    ];
    for (tag, dims) in [("single", &dims_single[..]), ("streams", &dims_streams[..])] {
        assert_contract_parity::<magnitude_kernels::dense_output::Entry>(
            &format!("dense_output/{tag}/bf16"),
            &[("A", bf16), ("DW", bf16)],
            dims,
        );
        assert_contract_parity::<magnitude_kernels::dense_output::Entry>(
            &format!("dense_output/{tag}/q4k"),
            &[("A", bf16), ("DW", q4k)],
            dims,
        );
    }
}

#[test]
fn readout_project_rows_parity_all_backends() {
    let bf16 = Element::bf16();
    let q4k = Element::named("q4k").expect("q4k registered");
    let dims = [
        ("O", 4),
        ("V", 32000),
        ("D", 2048),
        ("S", 32000),
        ("I", 0),
        ("WS", 0),
        ("RHT", 0),
        ("COARSE", 0),
    ];
    assert_contract_parity::<magnitude_kernels::readout_project_rows::Entry>(
        "readout_project_rows/bf16",
        &[("A", bf16), ("OW", bf16)],
        &dims,
    );
    assert_contract_parity::<magnitude_kernels::readout_project_rows::Entry>(
        "readout_project_rows/q4k",
        &[("A", bf16), ("OW", q4k)],
        &dims,
    );
    let el6 = Element::named("el6").expect("el6 registered");
    let coarse_dims = [
        ("O", 4),
        ("V", 32000),
        ("D", 2048),
        ("S", 32000),
        ("I", 0),
        ("WS", 0),
        ("RHT", 1),
        ("COARSE", 1),
    ];
    assert_contract_parity::<magnitude_kernels::readout_project_rows::Entry>(
        "readout_project_rows/el6_coarse",
        &[("A", bf16), ("OW", el6)],
        &coarse_dims,
    );
}

#[test]
fn attention_decode_parity_all_backends() {
    let bf16 = Element::bf16();
    let dims = [
        ("M", 1),
        ("T", 256),
        ("KV", 8),
        ("G", 4),
        ("P", 64),
        ("S", 0),
        ("I", 0),
        ("U", 0),
        ("F", 1),
        ("NQ", 0),
        ("N", 0),
        ("NV", 0),
        ("R", 1),
        ("SK", 0),
        ("RA", 0),
        ("RT", 0),
        ("RO", 0),
        ("VK", 0),
        ("KR", 0),
        ("AB", 0),
        ("KS", 0),
        ("TS", 0),
    ];
    assert_contract_parity::<magnitude_kernels::attention_decode::Entry>(
        "attention_decode/bf16",
        &[("A", bf16)],
        &dims,
    );
}

#[test]
fn repack_and_elementwise_parity_all_backends() {
    let f32 = Element::f32();
    let bf16 = Element::bf16();
    let q4k_src = Element::named("gguf_q4_k").expect("gguf_q4_k registered");
    let q4k_dst = Element::named("q4k").expect("q4k registered");

    assert_contract_parity::<magnitude_kernels::repack_weight::Entry>(
        "repack_weight/q4k",
        &[("E", q4k_src), ("U", q4k_dst)],
        &[("B", 1), ("N", 1024), ("K", 2048)],
    );
    // Dense-to-dense repack exercises `unit_columns(U)` returning None on backends that read it.
    assert_contract_parity::<magnitude_kernels::repack_weight::Entry>(
        "repack_weight/f32_to_bf16",
        &[("E", f32), ("U", bf16)],
        &[("B", 1), ("N", 1024), ("K", 2048)],
    );
    assert_contract_parity::<magnitude_kernels::widen_rows::Entry>(
        "widen_rows/bf16",
        &[("A", bf16)],
        &[("M", 16), ("D", 2048)],
    );
    assert_contract_parity::<magnitude_kernels::corrector_features::Entry>(
        "corrector_features",
        &[],
        &[("M", 4), ("V", 1024), ("K", 64), ("H", 128)],
    );
}

#[test]
fn packed_and_non_float_element_admission_parity() {
    let gguf_q2_k = Element::named("gguf_q2_k").expect("gguf_q2_k registered");
    let q2k_rows16 = Element::named("q2k@rows16").expect("q2k@rows16 registered");

    fn assert_admits<E: EntryContract>(
        label: &str,
        backends: &[BackendName],
        elements: &[(&str, Element)],
        dims: &[(&str, u64)],
    ) {
        assert_contract_parity::<E>(label, elements, dims);
        for &backend in backends {
            let params = E::contract_default_params(backend, None, elements, dims).unwrap_or_else(|err| {
                panic!("{label} ({backend:?}): contract_default_params failed: {err:?}")
            });
            assert_eq!(
                E::contract_admit(backend, None, elements, dims, &params),
                Ok(()),
                "{label} ({backend:?}): contract_admit should succeed"
            );
        }
    }

    let routed_land_elems = [
        ("SG", gguf_q2_k),
        ("SU", gguf_q2_k),
        ("SD", gguf_q2_k),
        ("UG", q2k_rows16),
        ("UU", q2k_rows16),
        ("UD", q2k_rows16),
        ("A", Element::bf16()),
    ];
    let routed_round_elems = [
        ("SG", gguf_q2_k),
        ("SU", gguf_q2_k),
        ("SD", gguf_q2_k),
        ("UG", q2k_rows16),
        ("UU", q2k_rows16),
        ("UD", q2k_rows16),
    ];
    let routed_land_dims = [
        ("M", 1),
        ("K", 8),
        ("FW", 64),
        ("FLIGHT", 4),
        ("L", 8),
        ("V", 4),
        ("GV", 4),
        ("S", 8),
        ("GS", 8),
        ("F", 512),
        ("H", 256),
        ("SM", 0),
        ("SF", 0),
        ("SR", 0),
    ];
    assert_admits::<magnitude_kernels::routed_land::Entry>(
        "routed_land/q2k",
        &[BackendName::Cuda, BackendName::Metal],
        &routed_land_elems,
        &routed_land_dims,
    );

    let routed_round_dims = [
        ("FLIGHT", 4),
        ("LANES", 16),
        ("L", 8),
        ("V", 4),
        ("GV", 4),
        ("S", 8),
        ("GS", 8),
        ("F", 512),
        ("H", 256),
        ("E", 8),
        ("EL", 64),
    ];
    assert_admits::<magnitude_kernels::routed_round::Entry>(
        "routed_round/q2k",
        &[BackendName::Cuda, BackendName::Metal],
        &routed_round_elems,
        &routed_round_dims,
    );

    let routed_copy_dims = [("S", 8), ("D", 8), ("L", 4), ("N", 512), ("K", 256)];
    assert_admits::<magnitude_kernels::routed_copy::Entry>(
        "routed_copy/bool",
        &[BackendName::Cuda, BackendName::Metal],
        &[("U", Element::bool())],
        &routed_copy_dims,
    );
    assert_admits::<magnitude_kernels::routed_copy::Entry>(
        "routed_copy/q2k_rows16",
        &[BackendName::Cuda, BackendName::Metal],
        &[("U", q2k_rows16)],
        &routed_copy_dims,
    );

    let copy_rows_dims = [("N", 4), ("T", 64), ("KV", 8), ("W", 128)];
    assert_admits::<magnitude_kernels::copy_rows::Entry>(
        "copy_rows/u32",
        &[BackendName::Cuda, BackendName::Metal, BackendName::Cpu],
        &[("A", Element::u32())],
        &copy_rows_dims,
    );
    assert_admits::<magnitude_kernels::copy_rows::Entry>(
        "copy_rows/i32",
        &[BackendName::Cuda, BackendName::Metal, BackendName::Cpu],
        &[("A", Element::i32())],
        &copy_rows_dims,
    );

    assert_admits::<magnitude_kernels::repack_weight::Entry>(
        "repack_weight/q2k_rows16",
        &[BackendName::Cuda, BackendName::Metal, BackendName::Cpu],
        &[("E", gguf_q2_k), ("U", q2k_rows16)],
        &[("B", 2), ("N", 512), ("K", 256)],
    );
}

#[test]
fn contract_node_shape_presence_matches_native_implementation_all_entries() {
    use std::collections::BTreeSet;

    fn check_entry<E: EntryContract>(name: &'static str, checked: &mut BTreeSet<&'static str>) {
        assert!(checked.insert(name), "duplicate entry in test list: {name}");
        for backend in ALL_BACKENDS {
            let has_shape = E::contract_node_shape(backend).is_ok();
            let has_native = seismic::generated::native_implementation_for_backend::<E>(backend)
                .unwrap_or_else(|err| panic!("{name} ({backend:?}): bundle decode failed: {err}"))
                .is_some();
            assert_eq!(
                has_shape, has_native,
                "{name} ({backend:?}): contract_node_shape.is_ok()={has_shape} != native_implementation_for_backend.is_some()={has_native}"
            );
        }
    }

    macro_rules! check_all_entries {
        ($checked:ident; $($entry:ident),+ $(,)?) => {
            $(
                check_entry::<magnitude_kernels::$entry::Entry>(stringify!($entry), &mut $checked);
            )+
        };
    }

    let mut checked = BTreeSet::new();
    check_all_entries!(
        checked;
        affine_encode,
        affine_decode,
        attention_absorb,
        attention_output,
        attention_project,
        held_in_activation,
        head_norm,
        rotate_pairs,
        head_rotary,
        rounded_head_rotary,
        output_rotary,
        gated_column,
        gate_row,
        attention_rows,
        block_read,
        attention_decode,
        attention_prefill,
        attention_rows_k8v4,
        attention_append_dense,
        attention_append_k8v4,
        append_rows_k8v4,
        attention_decode_k8v4,
        attention_prefill_k8v4,
        cluster_token_rows,
        shortlist_token_rows,
        place_logits_rows,
        select_compact_rows,
        corrector_features,
        corrector_rows,
        corrector_nodes,
        corrector_attention,
        corrector_factors,
        corrector_path,
        project_rows,
        tap_rows,
        feature_rows,
        widen_rows,
        draft_confidence,
        token_confidence,
        draft_convolve_input,
        draft_convolve_residual,
        draft_convolve_residual_norm,
        draft_gated_rows,
        draft_top_k,
        draft_path_step,
        draft_rows,
        readout_project_rows,
        dense_expand,
        dense_output,
        dense_up,
        activate,
        glu,
        form_input,
        sum_parts,
        scatter,
        output_gate,
        scale_rows,
        cap_logit,
        rank_experts,
        rank_choices,
        select_experts,
        route_shared,
        import_dense,
        packing_bound,
        repack_weight,
        indexer_keys,
        indexer_score,
        rows_topk,
        unit_reads,
        candidate_blocks,
        candidate_rows,
        ngram_rows,
        ngram_gate,
        ngram_add,
        ngram_inject,
        per_layer_gate,
        pool_rows,
        token_norm,
        readout_features_rows,
        readout_head_rows,
        readout_selected_rows,
        gumbel_rows,
        progressive_view,
        certify_level,
        readout_top_rows,
        readout_refine_rows,
        readout_exact_rows,
        readout_planes_rows,
        gated_delta_project,
        gated_delta_convolve,
        delta_advance,
        gated_delta_advance,
        gated_delta_rows,
        gated_delta_step,
        gated_delta_project_convolved,
        gated_delta_step_convolved,
        gated_delta_chunk,
        kimi_delta_advance,
        kimi_delta_rows,
        kimi_delta_step,
        kimi_delta_chunk,
        delta_product_project,
        delta_product_advance,
        delta_product_rows,
        delta_product_step,
        delta_product_chunk,
        delta_product_project_convolved,
        delta_product_step_convolved,
        post_norm_residual,
        moe_tail,
        per_layer_inputs,
        round_codes,
        power_of_two_ceil,
        element_mantissa,
        element_min_exponent,
        element_max,
        block_scale,
        round_element,
        block_round,
        routed_route,
        routed_route_shared,
        routed_expand,
        routed_output,
        decode_output_published,
        decode_output_join,
        routed_group,
        routed_experts,
        routed_combine,
        routed_select,
        decode_source,
        routed_gate_up,
        routed_up,
        decode_down,
        routed_down,
        decode_join,
        decode_selected,
        routed_experts_up,
        routed_scatter,
        step_sequence,
        pair_at,
        held,
        flight_slot,
        slot_answered,
        slot_succeeded,
        store_pair,
        request_slot,
        resolve,
        first_of,
        assign,
        routed_route_streamed,
        routed_select_streamed,
        routed_site_request,
        site_publish,
        any_sited,
        routed_down_project,
        routed_down_sited,
        routed_output_project,
        routed_output_sited,
        routed_output_streamed,
        landed_entries,
        land_tensor,
        land,
        source_landed,
        routed_land,
        routed_step,
        scratch_lane,
        routed_scratch_request,
        routed_round,
        routed_scratch_grids,
        stage_list,
        routed_list_grid,
        routed_pass_map,
        routed_copy,
        routed_seed_commit,
        ordered_key,
        count_boundary,
        mass_boundary,
        tie_cutoff,
        shape_rows,
        selection_logprobs,
        short_conv_rows,
        short_conv_project,
        copy_rows,
        state_space_rows,
        state_space_step,
        state_space_chunk,
        state_space_gate,
        group_rms,
        stream_mix_down,
        stream_mix_up,
        stream_mix_sinkhorn,
        collapse,
        stream_collapse,
        stream_join,
        stream_read_static,
        repeat_rows,
        gathered_bucket,
        gathered_row,
        embedding_rows,
        conditioning_overlay,
        stored_rows,
        selection_notice,
        feature_copy,
        vision_patch_stem,
        vision_activate,
        vision_norm,
        vision_linear,
        vision_clamp,
        vision_rotate,
        vision_attention,
        vision_gated_convolution,
        vision_pool,
        vision_position,
        vision_frame,
        matmul,
        argmax_row,
        attention_update,
        attention,
        attention_append,
        attention_gate,
        delta_steps,
        delta_step,
        silu,
        multiply,
        add,
        sigmoid,
        gelu_tanh,
        embedding,
        embedding_row,
        gate_projection_add,
        gated_norm,
        gated_projection,
        erf_values,
        gelu,
        kv_append,
        layer_norm,
        linear,
        linear_bias,
        logits,
        norm_gated_projection,
        norm_logits,
        norm_projection,
        operand_rows,
        operand_row,
        nvfp4_row,
        nvfp4_global,
        ue4m3,
        e2m1,
        projection,
        projection_add,
        recurrent_prepare_rows,
        recurrent_prepare,
        rms_norm,
        sum_any_order,
        norm_rotary,
        rotary_prepare,
        sample_rows,
        import_weight,
        import_weight_negative_exp,
        computes,
        exact_chooses,
        exact_rows,
        gate_up_choice,
        guess_chain,
        name_entry,
        owned_expert,
        publish_front,
        routed_gate_up_part,
        routed_stage_host,
        select_route,
        stands,
        weight_word,
        attention_rel_bias,
        block_attn_res_mix,
        block_attn_res_mix_norm,
        block_fwht_256,
        causal_short_conv,
        draft_select_chain,
        e4m3,
        gated_post_norm_residual,
        head_l2_clip,
        inkling_head_prep,
        message_gate_mix,
        message_gate_mix_norm,
        mxfp8_row,
        mxfp8_scale,
        nvfp4_fouroversix_mae_row,
        nvfp4_global_for,
        project_segments,
        rel_bias_project,
        rht_sign,
        rht_splitmix64,
        rms_concat,
        rms_concat_project,
        rnn_markov_gate,
        routed_down_norm_combine,
        routed_expert_norm,
        routed_own_routes,
        routed_own_sources,
        routed_up_part,
        select_unit_segments,
        up_choice,
        apply_static_rht,
        gated_delta_project_impl,
        gated_delta_splice_ab,
        glu_rows,
        rht_fixed_mask_word,
        scale_inject,
        stream_group_rms,
        stream_mix_activate,
        stream_mix_up_collapse,
    );

    let module = magnitude_kernels::module().expect("bundle decodes cleanly");
    let catalog: BTreeSet<&str> = module
        .checked()
        .entries()
        .iter()
        .map(|entry| entry.name.as_str())
        .collect();
    assert_eq!(
        checked, catalog,
        "contract_node_shape parity test must cover every entry in magnitude_kernels"
    );
}

struct OverrideDevice {
    backend: BackendName,
    overrides: &'static [(&'static str, u64)],
}

impl seismic::device::DeviceValues for OverrideDevice {
    fn value(&self, name: &str) -> u64 {
        self.overrides
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| *v)
            .unwrap_or_else(|| seismic::device::BackendFloor(self.backend).value(name))
    }

    fn measured(&self, name: &str) -> Option<u64> {
        seismic::device::BackendFloor(self.backend).measured(name)
    }
}

fn param_value(params: &[(&str, u64)], name: &str) -> u64 {
    params
        .iter()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("missing parameter `{name}` in {params:?}"))
}

#[test]
fn canonical_default_gaps_are_closed() {
    let bf16 = Element::bf16();

    // 1. CUDA routed summed/choice: GATHER_TPW defaults to 1 (matching TPW=1) so
    //    quantized gathered decode kernels avoid 128-reg local-memory spills and
    //    254-reg 1-block/SM cliffs across CUDA GPUs while keeping 2 in search space.
    let cuda_dev = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[("units", 48)],
    };
    let routed_params = magnitude_kernels::routed_output::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_dev),
        &[("A", bf16), ("EDW", bf16), ("SDW", bf16), ("NW", bf16)],
        &[
            ("M", 4),
            ("H", 7168),
            ("SN", 1),
            ("IN", 0),
            ("E", 256),
            ("K", 8),
            ("F", 2048),
            ("S", 2048),
            ("XS", 0),
            ("TR", 0),
            ("NO", 0),
            ("DS", 0),
            ("DR", 0),
            ("SDS", 0),
            ("RHT", 0),
            ("SRHT", 0),
        ],
    )
    .expect("CUDA routed_output defaults resolve");
    assert_eq!(param_value(&routed_params, "GATHER_TPW"), 1);

    let cuda_wide = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[("units", 170)],
    };
    let routed_down_wide = magnitude_kernels::routed_down::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_wide),
        &[("A", bf16), ("EDW", bf16), ("R", bf16)],
        &[
            ("M", 4),
            ("H", 5120),
            ("E", 384),
            ("K", 6),
            ("F", 2304),
            ("XS", 0),
            ("TR", 0),
            ("DS", 0),
            ("DR", 0),
        ],
    )
    .expect("CUDA routed_down wide-SM defaults resolve");
    assert_eq!(param_value(&routed_down_wide, "GATHER_TPW"), 1);

    // 2. Metal dense single: TALL defaults to 0 when G > 1 (e.g. project_rows G=64),
    //    and stays 1 when G == 1 and K % 64 == 0.
    let metal_m5 = OverrideDevice {
        backend: BackendName::Metal,
        overrides: &[
            ("units", 20),
            ("shared_bytes_per_group", 32768),
            ("max_group_threads", 1024),
            ("subgroup_width", 32),
            ("tensor_ops", 1),
        ],
    };
    let proj_g64 = magnitude_kernels::project_rows::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m5),
        &[("A", bf16), ("W", bf16), ("Y", bf16)],
        &[("M", 64), ("G", 64), ("K", 128), ("N", 512), ("WS", 0), ("WB", 0)],
    )
    .expect("Metal project_rows G=64 defaults resolve");
    assert_eq!(param_value(&proj_g64, "TALL"), 0);

    let proj_g1 = magnitude_kernels::project_rows::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m5),
        &[("A", bf16), ("W", bf16), ("Y", bf16)],
        &[("M", 64), ("G", 1), ("K", 128), ("N", 512), ("WS", 0), ("WB", 0)],
    )
    .expect("Metal project_rows G=1 defaults resolve");
    assert_eq!(param_value(&proj_g1, "TALL"), 1);

    // 3. Vulkan attention_decode_k8v4: SLICES follows register-pressure rule bounded by SIMDS=2.
    let vulkan_v710 = OverrideDevice {
        backend: BackendName::Vulkan,
        overrides: &[
            ("units", 28),
            ("shared_bytes_per_group", 65536),
            ("max_group_threads", 1024),
        ],
    };
    let vk_g8_w256 = magnitude_kernels::attention_decode_k8v4::Entry::contract_default_params(
        BackendName::Vulkan,
        Some(&vulkan_v710),
        &[("A", bf16)],
        &[
            ("M", 1),
            ("T", 256),
            ("KV", 2),
            ("G", 8),
            ("P", 128),
            ("S", 0),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 0),
            ("N", 0),
            ("NV", 0),
            ("KC", 64),
            ("KP", 16),
            ("VC", 32),
            ("VP", 16),
            ("R", 1),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
        ],
    )
    .expect("Vulkan attention_decode_k8v4 G=8 W=256 defaults resolve");
    assert_eq!(param_value(&vk_g8_w256, "SIMDS"), 2);
    assert_eq!(param_value(&vk_g8_w256, "SLICES"), 2);

    let vk_g4_w128 = magnitude_kernels::attention_decode_k8v4::Entry::contract_default_params(
        BackendName::Vulkan,
        Some(&vulkan_v710),
        &[("A", bf16)],
        &[
            ("M", 1),
            ("T", 256),
            ("KV", 4),
            ("G", 4),
            ("P", 64),
            ("S", 0),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 0),
            ("N", 0),
            ("NV", 0),
            ("KC", 32),
            ("KP", 8),
            ("VC", 16),
            ("VP", 8),
            ("R", 1),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
        ],
    )
    .expect("Vulkan attention_decode_k8v4 G=4 W=128 defaults resolve");
    assert_eq!(param_value(&vk_g4_w128, "SLICES"), 1);

    // 4. Metal attention_decode: MATRIX==2 scales PARTS occupancy by active threadgroup width
    //    so KV=1, G=64, S=512, units=20 picks PARTS=16 instead of 64.
    let metal_mla = magnitude_kernels::attention_decode::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m5),
        &[("A", bf16)],
        &[
            ("M", 1),
            ("T", 256),
            ("KV", 1),
            ("G", 64),
            ("P", 0),
            ("S", 512),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 0),
            ("N", 0),
            ("NV", 0),
            ("R", 1),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
            ("KR", 0),
            ("AB", 0),
            ("KS", 0),
            ("TS", 0),
        ],
    )
    .expect("Metal attention_decode MLA defaults resolve");
    assert_eq!(param_value(&metal_mla, "MATRIX"), 2);
    assert_eq!(param_value(&metal_mla, "PARTS"), 16);

    // 5. Routed decode GATHERED defaults to 1 across CUDA and for Metal weights
    //    past 3-bit packed (> 12 B / 32 codes or unpacked, preserving the
    //    gathered/matrix path where weight reuse wins), while Metal <= 3-bit
    //    routed weights default to GATHERED=0 (with ROWS=2 on choice) while
    //    keeping GATHERED in [0, 1] tunable. Metal summed keeps LANES=8
    //    whenever SUMMED_STAGE <= 32 (falling back to 16 only when LANES=8
    //    with ROWS=2 exceeds the 8-packet register budget).
    let cuda_gate_up = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_dev),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &[
            ("M", 2),
            ("H", 7168),
            ("E", 256),
            ("K", 8),
            ("F", 2048),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
            ("RHT", 0),
        ],
    )
    .expect("CUDA routed_gate_up defaults resolve");
    assert_eq!(param_value(&cuda_gate_up, "GATHERED"), 1);
    assert_eq!(param_value(&cuda_gate_up, "GATHER_TPW"), 1);
    assert_eq!(param_value(&cuda_gate_up, "KSPLIT"), 2);

    // 5b. CUDA routed choice with wide K (WIDTH >= 4096, dual gate+up matrices)
    //     uses at least KSPLIT=2 (deriving 2 vs 4 from `2 * device.units`),
    //     while short-K choice and summed derive 1/2/4 from `2 * device.units`.
    let cuda_3090 = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[("units", 82)],
    };
    let cuda_5090 = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[("units", 170)],
    };
    let cuda_3060 = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[("units", 28)],
    };
    let cuda_gate_up_5120 = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_3090),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &[
            ("M", 2),
            ("H", 5120),
            ("E", 384),
            ("K", 6),
            ("F", 2304),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
            ("RHT", 0),
        ],
    )
    .expect("CUDA routed_gate_up H=5120 defaults resolve");
    assert_eq!(param_value(&cuda_gate_up_5120, "KSPLIT"), 2);

    let cuda_gate_up_5120_wide = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_5090),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &[
            ("M", 2),
            ("H", 5120),
            ("E", 384),
            ("K", 6),
            ("F", 2304),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
            ("RHT", 0),
        ],
    )
    .expect("CUDA routed_gate_up H=5120 wide-SM defaults resolve");
    assert_eq!(param_value(&cuda_gate_up_5120_wide, "KSPLIT"), 2);

    let cuda_gate_up_2560 = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_3060),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &[
            ("M", 2),
            ("H", 2560),
            ("E", 512),
            ("K", 10),
            ("F", 640),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
            ("RHT", 0),
        ],
    )
    .expect("CUDA routed_gate_up H=2560 defaults resolve");
    assert_eq!(param_value(&cuda_gate_up_2560, "KSPLIT"), 1);

    let cuda_down = magnitude_kernels::routed_down::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_3090),
        &[("A", bf16), ("EDW", bf16), ("R", bf16)],
        &[
            ("M", 2),
            ("H", 5120),
            ("E", 384),
            ("K", 6),
            ("F", 2304),
            ("XS", 0),
            ("TR", 0),
            ("DS", 0),
            ("DR", 0),
        ],
    )
    .expect("CUDA routed_down defaults resolve");
    assert_eq!(param_value(&cuda_down, "KSPLIT"), 1);

    // 5c. CUDA dense: long-K under-tiled single projections (K >= 8192, GEMM_TILES * G < units)
    //     default to SPLIT=2. GEMV KSPLIT targets 2 * units blocks by default, and for
    //     non-paired (SERVED == 1) large-K projections raises the target by +2 * units at
    //     K / P >= KSPLIT * 2048 and another +2 * units at K / P >= KSPLIT * 4096:
    //     - single K=4096 (G=8, N=1024, 128 blocks at KSPLIT=2 < 4 * 48 = 192) promotes to KSPLIT=4;
    //     - single K=2048 (same grid, below K >= 4096) stays at KSPLIT=2 (128 >= 2 * 48 = 96);
    //     - paired K=4096 (dense_expand F=8192, SERVED=2, 128 blocks at KSPLIT=2) stays at KSPLIT=2.
    let cuda_attn_out = magnitude_kernels::attention_output::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_dev),
        &[("A", bf16), ("OW", bf16)],
        &[("M", 512), ("D", 5120), ("SN", 4), ("IN", 20), ("Q", 8), ("W", 1024), ("OS", 0), ("OB", 0), ("RHT", 0)],
    )
    .expect("CUDA attention_output defaults resolve");
    assert_eq!(param_value(&cuda_attn_out, "SPLIT"), 2);

    let cuda_proj_g8 = magnitude_kernels::project_rows::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_dev),
        &[("A", bf16), ("W", bf16), ("Y", bf16)],
        &[("M", 4), ("G", 8), ("K", 4096), ("N", 1024), ("WS", 0), ("WB", 0)],
    )
    .expect("CUDA project_rows G=8 K=4096 defaults resolve");
    assert_eq!(param_value(&cuda_proj_g8, "KSPLIT"), 4);
    assert_eq!(param_value(&cuda_proj_g8, "SPLIT"), 1);

    let cuda_proj_g8_k2048 = magnitude_kernels::project_rows::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_dev),
        &[("A", bf16), ("W", bf16), ("Y", bf16)],
        &[("M", 4), ("G", 8), ("K", 2048), ("N", 1024), ("WS", 0), ("WB", 0)],
    )
    .expect("CUDA project_rows G=8 K=2048 defaults resolve");
    assert_eq!(param_value(&cuda_proj_g8_k2048, "KSPLIT"), 2);
    assert_eq!(param_value(&cuda_proj_g8_k2048, "SPLIT"), 1);

    let cuda_dense_expand_k4096 = magnitude_kernels::dense_expand::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_dev),
        &[("NW", Element::f32()), ("GW", bf16), ("UW", bf16), ("A", bf16)],
        &[
            ("M", 4),
            ("O", 4),
            ("H", 4096),
            ("PT", 1),
            ("NM", 4096),
            ("F", 8192),
            ("GS", 0),
            ("US", 0),
            ("GB", 0),
            ("UB", 0),
            ("LB", 0),
        ],
    )
    .expect("CUDA dense_expand K=4096 defaults resolve");
    assert_eq!(param_value(&cuda_dense_expand_k4096, "KSPLIT"), 2);

    let metal_down_k8 = magnitude_kernels::routed_down::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m5),
        &[("A", bf16), ("EDW", bf16), ("R", bf16)],
        &[
            ("M", 4),
            ("H", 4096),
            ("E", 256),
            ("K", 8),
            ("F", 1536),
            ("XS", 0),
            ("TR", 0),
            ("DS", 0),
            ("DR", 0),
        ],
    )
    .expect("Metal routed_down K=8 F=1536 defaults resolve");
    assert_eq!(param_value(&metal_down_k8, "GATHERED"), 1);
    assert_eq!(param_value(&metal_down_k8, "LANES"), 8);
    assert_eq!(param_value(&metal_down_k8, "ROWS"), 2);

    let metal_down_k4 = magnitude_kernels::routed_down::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m5),
        &[("A", bf16), ("EDW", bf16), ("R", bf16)],
        &[
            ("M", 4),
            ("H", 4096),
            ("E", 256),
            ("K", 4),
            ("F", 1536),
            ("XS", 0),
            ("TR", 0),
            ("DS", 0),
            ("DR", 0),
        ],
    )
    .expect("Metal routed_down K=4 F=1536 defaults resolve");
    assert_eq!(param_value(&metal_down_k4, "GATHERED"), 1);
    assert_eq!(param_value(&metal_down_k4, "LANES"), 16);
    assert_eq!(param_value(&metal_down_k4, "ROWS"), 2);

    let metal_output = magnitude_kernels::routed_output::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m5),
        &[("A", bf16), ("EDW", bf16), ("SDW", bf16), ("NW", bf16)],
        &[
            ("M", 4),
            ("H", 4096),
            ("SN", 1),
            ("IN", 0),
            ("E", 256),
            ("K", 8),
            ("F", 1536),
            ("S", 1536),
            ("XS", 0),
            ("TR", 0),
            ("NO", 0),
            ("DS", 0),
            ("DR", 0),
            ("SDS", 0),
            ("RHT", 0),
            ("SRHT", 0),
        ],
    )
    .expect("Metal routed_output defaults resolve");
    assert_eq!(param_value(&metal_output, "GATHERED"), 1);
    assert_eq!(param_value(&metal_output, "LANES"), 8);
    assert_eq!(param_value(&metal_output, "ROWS"), 2);

    let metal_gate_up = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m5),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &[
            ("M", 4),
            ("H", 4096),
            ("E", 256),
            ("K", 8),
            ("F", 1536),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
            ("RHT", 0),
        ],
    )
    .expect("Metal routed_gate_up defaults resolve");
    assert_eq!(param_value(&metal_gate_up, "GATHERED"), 1);
    assert_eq!(param_value(&metal_gate_up, "ROWS"), 1);

    let metal_m2 = OverrideDevice {
        backend: BackendName::Metal,
        overrides: &[
            ("units", 19),
            ("shared_bytes_per_group", 32768),
            ("tensor_ops", 0),
        ],
    };
    let metal_gate_up_m2 = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m2),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &[
            ("M", 4),
            ("H", 2560),
            ("E", 512),
            ("K", 10),
            ("F", 640),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
            ("RHT", 0),
        ],
    )
    .expect("Metal M2 routed_gate_up defaults resolve");
    assert_eq!(param_value(&metal_gate_up_m2, "GATHERED"), 1);
    assert_eq!(param_value(&metal_gate_up_m2, "ROWS"), 1);

    let metal_output_m2 = magnitude_kernels::routed_output::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_m2),
        &[("A", bf16), ("EDW", bf16), ("SDW", bf16), ("NW", bf16)],
        &[
            ("M", 4),
            ("H", 2560),
            ("SN", 1),
            ("IN", 0),
            ("E", 512),
            ("K", 10),
            ("F", 640),
            ("S", 640),
            ("XS", 0),
            ("TR", 0),
            ("NO", 0),
            ("DS", 0),
            ("DR", 0),
            ("SDS", 0),
            ("RHT", 0),
            ("SRHT", 0),
        ],
    )
    .expect("Metal M2 routed_output defaults resolve");
    assert_eq!(param_value(&metal_output_m2, "GATHERED"), 1);
    assert_eq!(param_value(&metal_output_m2, "LANES"), 8);
    assert_eq!(param_value(&metal_output_m2, "ROWS"), 2);
}

#[test]
fn metal_routed_decode_narrow_vs_gathered_defaults() {
    let bf16 = Element::bf16();
    let q2g64 = Element::named("q2g64@rows32").expect("q2g64@rows32 element");
    let iq4g32s = Element::named("iq4g32s@rows32").expect("iq4g32s@rows32 element");
    let nvfp4 = Element::named("nvfp4g16@rows32").expect("nvfp4g16@rows32 element");
    let mxfp8 = Element::named("mxfp8g32@rows32").expect("mxfp8g32@rows32 element");
    let metal_m5 = OverrideDevice {
        backend: BackendName::Metal,
        overrides: &[
            ("units", 20),
            ("shared_bytes_per_group", 32768),
            ("tensor_ops", 1),
        ],
    };
    let metal_m4 = OverrideDevice {
        backend: BackendName::Metal,
        overrides: &[
            ("units", 16),
            ("shared_bytes_per_group", 32768),
            ("tensor_ops", 0),
        ],
    };

    for dev in [&metal_m5, &metal_m4] {
        let gate_up_q2 = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
            BackendName::Metal,
            Some(dev),
            &[("A", bf16), ("EGW", q2g64), ("EUW", q2g64)],
            &[
                ("M", 4),
                ("H", 2560),
                ("E", 512),
                ("K", 10),
                ("F", 640),
                ("GS", 0),
                ("US", 0),
                ("GR", 0),
                ("UR", 0),
                ("XS", 0),
                ("TR", 0),
                ("LB", 0),
                ("RHT", 0),
            ],
        )
        .expect("Metal q2g64 routed_gate_up defaults resolve");
        assert_eq!(param_value(&gate_up_q2, "GATHERED"), 0);
        assert_eq!(param_value(&gate_up_q2, "MATRIX"), 0);
        assert_eq!(param_value(&gate_up_q2, "ROWS"), 2);

        // Mixed routed/shared formats (q2g64 routed EDW + iq4g32s shared SDW):
        // routed EDW determines GATHERED=0 without being masked by SDW.
        let output_q2_mixed_shared = magnitude_kernels::routed_output::Entry::contract_default_params(
            BackendName::Metal,
            Some(dev),
            &[("A", bf16), ("EDW", q2g64), ("SDW", iq4g32s), ("NW", bf16)],
            &[
                ("M", 4),
                ("H", 2560),
                ("SN", 1),
                ("IN", 0),
                ("E", 512),
                ("K", 10),
                ("F", 640),
                ("S", 640),
                ("XS", 0),
                ("TR", 0),
                ("NO", 0),
                ("DS", 0),
                ("DR", 0),
                ("SDS", 0),
                ("RHT", 0),
                ("SRHT", 0),
            ],
        )
        .expect("Metal q2g64/iq4g32s routed_output defaults resolve");
        assert_eq!(param_value(&output_q2_mixed_shared, "GATHERED"), 0);
        assert_eq!(param_value(&output_q2_mixed_shared, "MATRIX"), 0);
        assert_eq!(param_value(&output_q2_mixed_shared, "LANES"), 8);
        assert_eq!(param_value(&output_q2_mixed_shared, "ROWS"), 2);

        for (label, w, expected_summed_matrix) in [
            ("nvfp4g16@rows32", nvfp4, 0),
            ("mxfp8g32@rows32", mxfp8, 1),
            ("bf16", bf16, 0),
        ] {
            let gate_up_wide = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
                BackendName::Metal,
                Some(dev),
                &[("A", bf16), ("EGW", w), ("EUW", w)],
                &[
                    ("M", 4),
                    ("H", 2304),
                    ("E", 128),
                    ("K", 8),
                    ("F", 1152),
                    ("GS", 0),
                    ("US", 0),
                    ("GR", 0),
                    ("UR", 0),
                    ("XS", 0),
                    ("TR", 0),
                    ("LB", 0),
                    ("RHT", 0),
                ],
            )
            .unwrap_or_else(|e| panic!("Metal {label} routed_gate_up defaults resolve: {e:?}"));
            assert_eq!(param_value(&gate_up_wide, "GATHERED"), 1, "{label} choice GATHERED");
            assert_eq!(param_value(&gate_up_wide, "MATRIX"), 1, "{label} choice MATRIX");
            assert_eq!(param_value(&gate_up_wide, "ROWS"), 1, "{label} choice ROWS");

            let down_wide = magnitude_kernels::routed_down::Entry::contract_default_params(
                BackendName::Metal,
                Some(dev),
                &[("A", bf16), ("EDW", w), ("R", bf16)],
                &[
                    ("M", 4),
                    ("H", 2304),
                    ("E", 128),
                    ("K", 8),
                    ("F", 1152),
                    ("XS", 0),
                    ("TR", 0),
                    ("DS", 0),
                    ("DR", 0),
                ],
            )
            .unwrap_or_else(|e| panic!("Metal {label} routed_down defaults resolve: {e:?}"));
            assert_eq!(param_value(&down_wide, "GATHERED"), 1, "{label} summed GATHERED");
            assert_eq!(
                param_value(&down_wide, "MATRIX"),
                expected_summed_matrix,
                "{label} summed MATRIX"
            );
            assert_eq!(param_value(&down_wide, "LANES"), 8, "{label} summed LANES");
            assert_eq!(param_value(&down_wide, "ROWS"), 2, "{label} summed ROWS");
        }
    }
}

#[test]
fn cuda_routed_gather_ksplit_defaults() {
    let bf16 = Element::bf16();
    let cuda_5090 = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[("units", 170)],
    };
    let cuda_spark = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[("units", 48)],
    };

    // Inkling 2 Mini (H=2304, F=1152, K=8, SHARED=0):
    // - M=1 keeps KSPLIT=4 (gate_up) / KSPLIT=2 (down) to fill 170 SMs.
    // - Gathered verify (6 * (K + SHARED) = 48 active experts) defaults to GATHER_KSPLIT=1
    //   on both RTX 5090 (units=170) and Spark (units=48).
    let gate_up_dims = [
        ("M", 8),
        ("H", 2304),
        ("E", 128),
        ("K", 8),
        ("F", 1152),
        ("GS", 0),
        ("GR", 0),
        ("US", 0),
        ("UR", 0),
        ("XS", 0),
        ("TR", 0),
        ("LB", 0),
        ("RHT", 0),
    ];
    let gate_up_5090 = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_5090),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &gate_up_dims,
    )
    .expect("CUDA routed_gate_up Inkling 5090 defaults resolve");
    assert_eq!(param_value(&gate_up_5090, "KSPLIT"), 4);
    assert_eq!(param_value(&gate_up_5090, "GATHER_KSPLIT"), 1);

    let gate_up_spark = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_spark),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &gate_up_dims,
    )
    .expect("CUDA routed_gate_up Inkling Spark defaults resolve");
    assert_eq!(param_value(&gate_up_spark, "GATHER_KSPLIT"), 1);

    let down_dims = [
        ("M", 8),
        ("H", 2304),
        ("E", 128),
        ("K", 8),
        ("F", 1152),
        ("XS", 0),
        ("TR", 0),
        ("DS", 0),
        ("DR", 0),
    ];
    let down_5090 = magnitude_kernels::routed_down::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_5090),
        &[("A", bf16), ("EDW", bf16), ("R", bf16)],
        &down_dims,
    )
    .expect("CUDA routed_down Inkling 5090 defaults resolve");
    assert_eq!(param_value(&down_5090, "KSPLIT"), 2);
    assert_eq!(param_value(&down_5090, "GATHER_KSPLIT"), 1);

    let down_spark = magnitude_kernels::routed_down::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_spark),
        &[("A", bf16), ("EDW", bf16), ("R", bf16)],
        &down_dims,
    )
    .expect("CUDA routed_down Inkling Spark defaults resolve");
    assert_eq!(param_value(&down_spark, "GATHER_KSPLIT"), 1);

    // Small N / tiny K still analytically splits to GATHER_KSPLIT=4 on wide SMs.
    let small_5090 = magnitude_kernels::routed_gate_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_5090),
        &[("A", bf16), ("EGW", bf16), ("EUW", bf16)],
        &[
            ("M", 8),
            ("H", 2048),
            ("E", 16),
            ("K", 2),
            ("F", 256),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("XS", 0),
            ("TR", 0),
            ("LB", 0),
            ("RHT", 0),
        ],
    )
    .expect("CUDA routed_gate_up small defaults resolve");
    assert_eq!(param_value(&small_5090, "GATHER_KSPLIT"), 4);
}

#[test]
fn cpu_gated_delta_chunk_rows_default_respects_worker_parallelism() {
    let f32_el = Element::f32();
    let cpu_16 = OverrideDevice {
        backend: BackendName::Cpu,
        overrides: &[("units", 16)],
    };
    let elements = &[("A", f32_el), ("RN", f32_el)];

    // Low-head (NV=8, B=1 on 16 workers): stays at ROWS=64 to keep 16 groups
    // (full worker utilization and 32 KiB per-group scratch).
    let low_head = magnitude_kernels::gated_delta_chunk::Entry::contract_default_params(
        BackendName::Cpu,
        Some(&cpu_16),
        elements,
        &[
            ("M", 512),
            ("B", 1),
            ("S", 4),
            ("NK", 4),
            ("NV", 8),
            ("W", 128),
            ("C", 4),
            ("T", 0),
        ],
    )
    .expect("CPU gated_delta_chunk NV=8 defaults resolve");
    assert_eq!(param_value(&low_head, "ROWS"), 64);

    // High-head (NV=32, B=1 on 16 workers): promotes to ROWS=128 since 32 heads
    // already saturate all 16 workers and halve redundant per-chunk WY setup.
    let high_head = magnitude_kernels::gated_delta_chunk::Entry::contract_default_params(
        BackendName::Cpu,
        Some(&cpu_16),
        elements,
        &[
            ("M", 512),
            ("B", 1),
            ("S", 4),
            ("NK", 16),
            ("NV", 32),
            ("W", 128),
            ("C", 4),
            ("T", 0),
        ],
    )
    .expect("CPU gated_delta_chunk NV=32 defaults resolve");
    assert_eq!(param_value(&high_head, "ROWS"), 128);
}

#[test]
fn vulkan_ordered_gemm_admitted_on_16kib_matrix_target() {
    let bf16 = seismic::Element::bf16();
    let vulkan_16k_matrix = OverrideDevice {
        backend: BackendName::Vulkan,
        overrides: &[
            ("units", 28),
            ("shared_bytes_per_group", 16384),
            ("max_group_threads", 1024),
            ("matrix", 1),
        ],
    };

    // Ordered dense launch (`routed_route`, ORDERED_ALL == 1) pins 64x128 tile
    // params but runs `ordered_gemm` (9,216 B shared memory), so a 16 KiB
    // matrix target must admit it instead of rejecting on GEMM_REGION (27,648 B).
    let ordered = magnitude_kernels::routed_route::Entry::contract_default_params(
        BackendName::Vulkan,
        Some(&vulkan_16k_matrix),
        &[("A", bf16), ("NW", bf16), ("RW", bf16), ("SRW", bf16)],
        &[
            ("M", 512),
            ("H", 2048),
            ("PT", 1),
            ("NM", 2048),
            ("E", 256),
            ("K", 8),
            ("ES", 0),
        ],
    )
    .expect("16 KiB matrix Vulkan target must admit ordered GEMM (routed_route)");
    assert!(param_value(&ordered, "SIMDGROUPS") >= 2);

    // Unordered dense launch (`project_rows`, ORDERED_ANY == 0) on a 64 KiB
    // matrix target promotes to 128x128 / 64x32 wide-K (36,864 B <= 65,536 B).
    let vulkan_64k_matrix = OverrideDevice {
        backend: BackendName::Vulkan,
        overrides: &[
            ("units", 28),
            ("shared_bytes_per_group", 65536),
            ("max_group_threads", 1024),
            ("matrix", 1),
        ],
    };
    let wide = magnitude_kernels::project_rows::Entry::contract_default_params(
        BackendName::Vulkan,
        Some(&vulkan_64k_matrix),
        &[("A", bf16), ("W", bf16), ("Y", bf16)],
        &[("M", 512), ("G", 1), ("K", 2048), ("N", 2048), ("WS", 0), ("WB", 0)],
    )
    .expect("64 KiB matrix Vulkan target promotes dense GEMM to 128x128 / 64x32");
    assert_eq!(param_value(&wide, "TILE_M"), 128);
    assert_eq!(param_value(&wide, "TILE_N"), 128);
    assert_eq!(param_value(&wide, "SUB_M"), 64);
    assert_eq!(param_value(&wide, "SUB_N"), 32);
}

#[test]
fn canonical_decode_defaults_avoid_reg_spill_and_multi_trap() {
    let bf16 = seismic::Element::bf16();
    let cuda_100k = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[
            ("units", 170),
            ("shared_bytes_per_group", 101376),
            ("max_group_threads", 1024),
        ],
    };
    let cuda_48k = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[
            ("units", 24),
            ("shared_bytes_per_group", 49152),
            ("max_group_threads", 1024),
        ],
    };
    let k8v4_statics = &[
        ("KV", 2),
        ("G", 8),
        ("P", 32),
        ("S", 192),
        ("I", 256),
        ("U", 0),
        ("F", 1),
        ("NQ", 1),
        ("N", 1),
        ("NV", 0),
        ("KC", 64),
        ("KP", 16),
        ("VC", 32),
        ("VP", 16),
        ("SK", 0),
        ("RA", 0),
        ("RT", 0),
        ("RO", 0),
        ("VK", 0),
    ];

    // CUDA k8v4 (G=8, W=256): high-SMEM GPUs use WARPS=2, COLUMNS=4, QREG=0,
    // PARTS=96 (no 255-reg spill); 48 KiB GPUs still fall back to WARPS=1.
    let cuda_k8v4 = magnitude_kernels::attention_decode_k8v4::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_100k),
        &[("A", bf16)],
        k8v4_statics,
    )
    .expect("CUDA 100 KiB attention_decode_k8v4 defaults resolve");
    assert_eq!(param_value(&cuda_k8v4, "MATRIX"), 1);
    assert_eq!(param_value(&cuda_k8v4, "WARPS"), 2);
    assert_eq!(param_value(&cuda_k8v4, "COLUMNS"), 4);
    assert_eq!(param_value(&cuda_k8v4, "QREG"), 0);
    assert_eq!(param_value(&cuda_k8v4, "PARTS"), 96);

    let floor_k8v4 = magnitude_kernels::attention_decode_k8v4::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_48k),
        &[("A", bf16)],
        k8v4_statics,
    )
    .expect("CUDA 48 KiB attention_decode_k8v4 defaults resolve");
    assert_eq!(param_value(&floor_k8v4, "MATRIX"), 1);
    assert_eq!(param_value(&floor_k8v4, "WARPS"), 1);
    assert_eq!(param_value(&floor_k8v4, "COLUMNS"), 4);
    assert_eq!(param_value(&floor_k8v4, "QREG"), 0);

    // CUDA dense attention_decode (W=128 DFlash2): uses MATRIX=0 vector form
    // rather than register-spilling MATRIX=1 defaults; W=256 dense uses
    // MATRIX=1 with WARPS=2, COLUMNS=4, QREG=0. Both follow `KV * PARTS >=
    // 2 * device.units` (`PARTS=192` at `KV=2, units=170`).
    let dflash_dense = magnitude_kernels::attention_decode::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_100k),
        &[("A", bf16)],
        &[
            ("KV", 2),
            ("G", 8),
            ("P", 64),
            ("S", 0),
            ("I", 128),
            ("U", 0),
            ("F", 1),
            ("NQ", 1),
            ("N", 1),
            ("NV", 0),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
            ("KR", 0),
            ("AB", 0),
            ("KS", 0),
        ],
    )
    .expect("CUDA W=128 attention_decode defaults resolve");
    assert_eq!(param_value(&dflash_dense, "MATRIX"), 0);
    assert_eq!(param_value(&dflash_dense, "WARPS"), 4);
    assert_eq!(param_value(&dflash_dense, "PARTS"), 192);

    let wide_dense = magnitude_kernels::attention_decode::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&cuda_100k),
        &[("A", bf16)],
        &[
            ("KV", 2),
            ("G", 8),
            ("P", 32),
            ("S", 192),
            ("I", 256),
            ("U", 0),
            ("F", 1),
            ("NQ", 1),
            ("N", 1),
            ("NV", 0),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
            ("KR", 0),
            ("AB", 0),
            ("KS", 0),
        ],
    )
    .expect("CUDA W=256 attention_decode defaults resolve");
    assert_eq!(param_value(&wide_dense, "MATRIX"), 1);
    assert_eq!(param_value(&wide_dense, "WARPS"), 2);
    assert_eq!(param_value(&wide_dense, "COLUMNS"), 4);
    assert_eq!(param_value(&wide_dense, "QREG"), 0);
    assert_eq!(param_value(&wide_dense, "PARTS"), 192);

    // Metal k8v4 (G=8, W=256): defaults TOKENS=2 with MATRIX=1 so M>=2 verify
    // skips `partial_multi` and packs 2 rows per TG; wide G=16 keeps TOKENS=1.
    let metal_20u = OverrideDevice {
        backend: BackendName::Metal,
        overrides: &[("units", 20), ("shared_bytes_per_group", 32768), ("max_group_threads", 1024)],
    };
    let metal_k8v4 = magnitude_kernels::attention_decode_k8v4::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_20u),
        &[("A", bf16)],
        k8v4_statics,
    )
    .expect("Metal G=8 W=256 attention_decode_k8v4 defaults resolve");
    assert_eq!(param_value(&metal_k8v4, "MATRIX"), 1);
    assert_eq!(param_value(&metal_k8v4, "TOKENS"), 2);
    assert_eq!(param_value(&metal_k8v4, "HEAD_BAND"), 0);

    let metal_k8v4_g16 = magnitude_kernels::attention_decode_k8v4::Entry::contract_default_params(
        BackendName::Metal,
        Some(&metal_20u),
        &[("A", bf16)],
        &[
            ("KV", 4),
            ("G", 16),
            ("P", 64),
            ("S", 0),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 0),
            ("N", 0),
            ("NV", 0),
            ("KC", 32),
            ("KP", 8),
            ("VC", 16),
            ("VP", 8),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
        ],
    )
    .expect("Metal G=16 W=128 attention_decode_k8v4 defaults resolve");
    assert_eq!(param_value(&metal_k8v4_g16, "MATRIX"), 1);
    assert_eq!(param_value(&metal_k8v4_g16, "TOKENS"), 1);
    assert_eq!(param_value(&metal_k8v4_g16, "HEAD_BAND"), 0);
}

#[test]
fn cuda_shared_row_respects_device_smem_limit() {
    let bf16 = Element::bf16();
    let f32_el = Element::f32();
    let nvfp4a4 = Element::stored("nvfp4g16a4", seismic::Layout::Mma16).unwrap();
    let iq1s = Element::stored("iq1s", seismic::Layout::Mma16).unwrap();

    let cuda_48k = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[
            ("units", 28),
            ("shared_bytes_per_group", 49152),
            ("shared_bytes_per_unit", 49152),
            ("max_group_threads", 1024),
            ("fp4_mma", 0),
        ],
    };
    let cuda_64k = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[
            ("units", 40),
            ("shared_bytes_per_group", 65536),
            ("shared_bytes_per_unit", 65536),
            ("max_group_threads", 1024),
            ("fp4_mma", 0),
        ],
    };
    let cuda_5090 = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[
            ("units", 170),
            ("shared_bytes_per_group", 101376),
            ("shared_bytes_per_unit", 102400),
            ("max_group_threads", 1024),
            ("fp4_mma", 1),
        ],
    };

    fn inspect_launches<E: EntryContract>(
        device: &OverrideDevice,
        elements: &[(&str, Element)],
        dims: &[(&str, u64)],
    ) -> (Vec<(String, u64)>, u64) {
        let imp = seismic::generated::native_implementation_at::<E>(BackendName::Cuda, elements)
            .expect("bundle decodes")
            .expect("CUDA implementation present");
        let on_dev = imp.at_device(device);
        let params = E::contract_default_params(BackendName::Cuda, Some(device), elements, dims)
            .expect("defaults resolve");
        let sizing = E::contract_sizing(BackendName::Cuda, Some(device), elements, dims, &params)
            .expect("sizing resolves");
        let dim_lookup = |name: &str| dims.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
        let param_lookup = |name: &str| params.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
        let mut active = Vec::new();
        for launch in &on_dev.launches {
            let is_active = match &launch.when {
                None => true,
                Some(cond) => cond.holds(&dim_lookup, &param_lookup).expect("when evaluates"),
            };
            if is_active {
                let shared = launch
                    .shared_bytes
                    .evaluate(&dim_lookup, &param_lookup)
                    .expect("shared_bytes evaluates");
                active.push((launch.kernel.clone(), shared));
            }
        }
        (active, sizing.active_launches)
    }

    // 1. Ergo-DSpark-BF16 exact fc.weight shape: K=40960, N=8192, M=1 on RTX 5090 (101376 B)
    //    and on 48 KiB / 64 KiB GPUs: dynamic shared_bytes MUST be 0, and BF16 plain skips stage.
    let ergo_dims = [("M", 1), ("G", 1), ("K", 40960), ("N", 8192), ("WS", 0), ("WB", 0), ("RHT", 0)];
    let bf16_elems = [("A", bf16), ("W", bf16), ("Y", bf16)];
    for (label, dev) in [("48k", &cuda_48k), ("64k", &cuda_64k), ("5090", &cuda_5090)] {
        let (launches, count) =
            inspect_launches::<magnitude_kernels::project_rows::Entry>(dev, &bf16_elems, &ergo_dims);
        assert_eq!(count, 1, "project_rows BF16 K=40960 M=1 ({label}): plain skips stage");
        assert_eq!(
            launches,
            vec![("project_rows_gemv".to_owned(), 0)],
            "project_rows BF16 K=40960 M=1 ({label}): zero dynamic SMEM fallback"
        );
    }

    // 2. Wide NVFP4 W4A4 weight (OPERANDS=1, unbiased -> 4 B/pair):
    //    K=40960 fits in shared_row (81920 + 9216 = 91136 <= 101376), while K=49152
    //    (98304 + 9216 = 107520 > 101376) emits stage + zero-SMEM gemv at M=1.
    let nvfp4_40k_dims = [("M", 1), ("G", 1), ("K", 40960), ("N", 8192), ("WS", 1), ("WB", 0), ("RHT", 0)];
    let nvfp4_48k_dims = [("M", 1), ("G", 1), ("K", 49152), ("N", 8192), ("WS", 1), ("WB", 0), ("RHT", 0)];
    let nvfp4_elems = [("A", bf16), ("W", nvfp4a4), ("Y", bf16)];
    let (launches_40k, count_40k) =
        inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_5090, &nvfp4_elems, &nvfp4_40k_dims);
    assert_eq!(count_40k, 1, "project_rows NVFP4 W4A4 K=40960 M=1: unbiased 4 B/pair fits in shared_row");
    assert_eq!(launches_40k, vec![("project_rows_gemv".to_owned(), 81920)]);
    let (launches, count) =
        inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_5090, &nvfp4_elems, &nvfp4_48k_dims);
    assert_eq!(count, 2, "project_rows NVFP4 W4A4 K=49152 M=1: emits stage + gemv");
    assert_eq!(
        launches,
        vec![
            ("project_rows_stage".to_owned(), 0),
            ("project_rows_gemv".to_owned(), 0),
        ]
    );

    // 3. Moderate K=16384 BF16 (unbiased plain -> 4 B/pair, capped by HALF_SM_SHARED=51200):
    //    fits on RTX 5090 (shared_row = 32768 B, total 41984 <= 51200), falls back to 0 on 48 KiB GPU
    //    (41984 > 24576). Biased q4g32 (5 B/pair) keeps 40960 B on RTX 5090.
    let k16k_dims = [("M", 1), ("G", 1), ("K", 16384), ("N", 8192), ("WS", 0), ("WB", 0), ("RHT", 0)];
    let (l_5090, _) =
        inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_5090, &bf16_elems, &k16k_dims);
    assert_eq!(l_5090, vec![("project_rows_gemv".to_owned(), 32768)]);
    let (l_48k, _) =
        inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_48k, &bf16_elems, &k16k_dims);
    assert_eq!(l_48k, vec![("project_rows_gemv".to_owned(), 0)]);
    let q4g32 = Element::stored("q4g32", seismic::Layout::Mma16).unwrap();
    let q4g32_elems = [("A", bf16), ("W", q4g32), ("Y", bf16)];
    let (l_q4g32, _) =
        inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_5090, &q4g32_elems, &k16k_dims);
    assert_eq!(l_q4g32, vec![("project_rows_gemv".to_owned(), 40960)]);

    // 4. Grid weight (iq1s, 16 KiB static table) at K=32768 on RTX 5090:
    //    65536 + 9216 + 16384 = 91136 > 51200 -> must fall back to 0 dynamic SMEM!
    let k32k_dims = [("M", 1), ("G", 1), ("K", 32768), ("N", 8192), ("WS", 0), ("WB", 0), ("RHT", 0)];
    let iq1s_elems = [("A", bf16), ("W", iq1s), ("Y", bf16)];
    let (l_iq1s, _) =
        inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_5090, &iq1s_elems, &k32k_dims);
    assert_eq!(l_iq1s, vec![("project_rows_gemv".to_owned(), 0)]);

    // 5. RMS prologue (dense_up, unbiased -> 4 B/pair): K=40960 fits in shared_row (91136 <= 101376),
    //    while K=49152 (107520 > 101376) emits stage + zero-SMEM gemv.
    let up_dims_48k = [
        ("M", 1),
        ("O", 1),
        ("H", 49152),
        ("PT", 1),
        ("NM", 49152),
        ("F", 8192),
        ("US", 0),
    ];
    let up_elems = [("NW", f32_el), ("UW", bf16), ("A", bf16)];
    let (l_up, up_count) =
        inspect_launches::<magnitude_kernels::dense_up::Entry>(&cuda_5090, &up_elems, &up_dims_48k);
    assert_eq!(up_count, 2, "dense_up K=49152 M=1: emits stage + gemv");
    assert_eq!(
        l_up,
        vec![("dense_up_stage".to_owned(), 0), ("dense_up_gemv".to_owned(), 0)]
    );

    // 6. Muse-Glimmer ffn_down shape (K=19968, N=6656, M=1, unbiased plain Trellis el4p4):
    //    39936 + 9216 + 8192 = 57344 > 51200 (HALF_SM_SHARED) -> skips shared_row (0 dynamic SMEM)
    //    so multi-CTA SM occupancy is preserved instead of collapsing to 1 CTA/SM.
    let el4p4 = Element::stored("el4p4", seismic::Layout::Mma16).unwrap();
    let glimmer_dims = [("M", 1), ("G", 1), ("K", 19968), ("N", 6656), ("WS", 0), ("WB", 0), ("RHT", 0)];
    let glimmer_elems = [("A", bf16), ("W", el4p4), ("Y", bf16)];
    let (l_glimmer, glimmer_count) =
        inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_5090, &glimmer_elems, &glimmer_dims);
    assert_eq!(glimmer_count, 1, "project_rows el4p4 K=19968 M=1: plain skips stage");
    assert_eq!(
        l_glimmer,
        vec![("project_rows_gemv".to_owned(), 0)],
        "project_rows el4p4 K=19968 M=1: skips shared_row to keep >=2 CTAs/SM"
    );
    let glimmer_rht_dims = [("M", 1), ("G", 1), ("K", 19968), ("N", 6656), ("WS", 0), ("WB", 0), ("RHT", 1)];
    let (l_glimmer_rht, glimmer_rht_count) =
        inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_5090, &glimmer_elems, &glimmer_rht_dims);
    assert_eq!(
        glimmer_rht_count, 2,
        "project_rows el4p4 K=19968 M=1 RHT=1: emits rht_stage when shared_row is skipped for HALF_SM_SHARED"
    );
    assert_eq!(
        l_glimmer_rht,
        vec![
            ("project_rows_rht_stage".to_owned(), 0),
            ("project_rows_gemv".to_owned(), 0),
        ],
        "project_rows el4p4 K=19968 M=1 RHT=1: rht_stage must precede zero-SMEM gemv"
    );

    // 7. Routed gather_choice (readout_project_rows I=1) at D=40960 on RTX 5090:
    let gather_dims_40k = [
        ("O", 1),
        ("V", 8192),
        ("D", 40960),
        ("S", 64),
        ("I", 1),
        ("WS", 0),
        ("RHT", 0),
        ("COARSE", 0),
    ];
    let gather_elems = [("A", bf16), ("OW", bf16)];
    let (l_gather, _) = inspect_launches::<magnitude_kernels::readout_project_rows::Entry>(
        &cuda_5090,
        &gather_elems,
        &gather_dims_40k,
    );
    assert_eq!(l_gather, vec![("readout_project_rows_gather_choice".to_owned(), 0)]);

    // 8. Exact deduplicated IQ2/IQ3/IQ1 table reserves on SM 12.0 (102,400 B/SM, HALF_SM_SHARED=51,200 B):
    //    - Muse-Glimmer ffn_down shape (K=19968, N=6656, unbiased plain):
    //      * iq3xxs (2 KiB) and iq2xs (2 KiB): 39936 + 9216 + 2048 = 51200 <= 51200 -> fits shared_row!
    //      * iq3s (4 KiB) and iq2s (8 KiB): 53248 / 57344 > 51200 -> skips shared_row (0 B) for >=2 CTAs/SM.
    let iq3xxs = Element::stored("iq3xxs", seismic::Layout::Mma16).unwrap();
    let iq3s = Element::stored("iq3s", seismic::Layout::Mma16).unwrap();
    let iq2xs = Element::stored("iq2xs", seismic::Layout::Mma16).unwrap();
    let iq2s = Element::stored("iq2s", seismic::Layout::Mma16).unwrap();
    let iq1m = Element::stored("iq1m", seismic::Layout::Mma16).unwrap();
    let q3k = Element::stored("q3k", seismic::Layout::Mma16).unwrap();

    for (label, w, expected_smem) in [
        ("iq3xxs", iq3xxs, 39936u64),
        ("iq2xs", iq2xs, 39936u64),
        ("iq3s", iq3s, 0u64),
        ("iq2s", iq2s, 0u64),
    ] {
        let elems = [("A", bf16), ("W", w), ("Y", bf16)];
        let (launches, count) =
            inspect_launches::<magnitude_kernels::project_rows::Entry>(&cuda_5090, &elems, &glimmer_dims);
        assert_eq!(count, 1, "project_rows {label} K=19968 M=1: plain skips stage");
        assert_eq!(
            launches,
            vec![("project_rows_gemv".to_owned(), expected_smem)],
            "project_rows {label} K=19968 M=1: exact table reserve"
        );
    }

    //    - Deduplicated paired `dense_expand` (rms, H=40960, limit=101376):
    //      * homogeneous (iq3xxs, iq3xxs): 81920 + 9216 + 2048 = 93184 <= 101376 -> fits shared_row
    //      * homogeneous (iq2xs, iq2xs):   81920 + 9216 + 2048 = 93184 <= 101376 -> fits shared_row
    //      * homogeneous (iq1m, iq1m):     81920 + 9216 + 4096 = 95232 <= 101376 -> fits shared_row
    //      * mixed (iq1m, q3k): raw 16 KiB block_points<IQ1S>: 81920 + 9216 + 16384 = 107520 > 101376 -> stage + 0 B
    let expand_40k = [
        ("M", 1),
        ("O", 1),
        ("H", 40960),
        ("PT", 1),
        ("NM", 40960),
        ("F", 6656),
        ("GS", 0),
        ("US", 0),
        ("GB", 0),
        ("UB", 0),
        ("LB", 0),
        ("RHT", 0),
    ];
    for (label, gw, uw) in [("iq3xxs", iq3xxs, iq3xxs), ("iq2xs", iq2xs, iq2xs), ("iq1m", iq1m, iq1m)] {
        let elems = [("NW", f32_el), ("GW", gw), ("UW", uw), ("A", bf16)];
        let (launches, count) =
            inspect_launches::<magnitude_kernels::dense_expand::Entry>(&cuda_5090, &elems, &expand_40k);
        assert_eq!(count, 1, "dense_expand ({label}, {label}) H=40960 M=1: deduplicated table fits shared_row");
        assert_eq!(launches, vec![("dense_expand_gemv".to_owned(), 81920)]);
    }
    let mixed_iq1m_elems = [("NW", f32_el), ("GW", iq1m), ("UW", q3k), ("A", bf16)];
    let (l_mixed_iq1m, c_mixed_iq1m) =
        inspect_launches::<magnitude_kernels::dense_expand::Entry>(&cuda_5090, &mixed_iq1m_elems, &expand_40k);
    assert_eq!(c_mixed_iq1m, 2, "dense_expand (iq1m, q3k) H=40960 M=1: mixed pair uses 16 KiB raw IQ1S table -> stage + gemv");
    assert_eq!(
        l_mixed_iq1m,
        vec![("dense_expand_stage".to_owned(), 0), ("dense_expand_gemv".to_owned(), 0)]
    );

    //    - Deduplicated segmented `attention_project` (rms, D=40960, 3 active Q/K/V segments, limit=101376):
    //      * (iq3xxs, iq3xxs, iq3xxs): 81920 + 9216 + 2048 = 93184 <= 101376 -> 1 launch (shared_row)
    //      * (iq2s, iq2s, iq2s):       81920 + 9216 + 8192 = 99328 <= 101376 -> 1 launch (shared_row)
    let attn_40k = [
        ("M", 1),
        ("D", 40960),
        ("PT", 1),
        ("NM", 40960),
        ("Q", 4096),
        ("GR", 0),
        ("K", 1024),
        ("V", 1024),
        ("IQ", 0),
        ("IK", 0),
        ("QS", 0),
        ("GS", 0),
        ("KS", 0),
        ("VS", 0),
        ("QB", 0),
        ("GB", 0),
        ("KB", 0),
        ("VB", 0),
        ("IQB", 0),
        ("IKB", 0),
        ("RHT", 0),
    ];
    for (label, w) in [("iq3xxs", iq3xxs), ("iq2s", iq2s)] {
        let elems = [
            ("A", bf16),
            ("Y", bf16),
            ("IY", bf16),
            ("NW", f32_el),
            ("QW", w),
            ("GW", bf16),
            ("KW", w),
            ("VW", w),
            ("IQW", bf16),
            ("IKW", bf16),
        ];
        let (launches, count) =
            inspect_launches::<magnitude_kernels::attention_project::Entry>(&cuda_5090, &elems, &attn_40k);
        assert_eq!(count, 1, "attention_project ({label}) D=40960 M=1: deduplicated table fits shared_row");
        assert_eq!(launches, vec![("attention_project_gemv".to_owned(), 81920)]);
    }

    //    - Muse-Glimmer `dense_expand` (H=6656): M=1 uses 13,312 B shared_row, M=4 (DFlash2 verify) uses 0 B.
    let glimmer_expand_m1 = [
        ("M", 1), ("O", 1), ("H", 6656), ("PT", 1), ("NM", 6656), ("F", 19968),
        ("GS", 0), ("US", 0), ("GB", 0), ("UB", 0), ("LB", 0), ("RHT", 0),
    ];
    let glimmer_expand_m4 = [
        ("M", 4), ("O", 4), ("H", 6656), ("PT", 1), ("NM", 6656), ("F", 19968),
        ("GS", 0), ("US", 0), ("GB", 0), ("UB", 0), ("LB", 0), ("RHT", 0),
    ];
    let glimmer_iq3_elems = [("NW", f32_el), ("GW", iq3xxs), ("UW", iq3xxs), ("A", bf16)];
    let (l_m1, c_m1) =
        inspect_launches::<magnitude_kernels::dense_expand::Entry>(&cuda_5090, &glimmer_iq3_elems, &glimmer_expand_m1);
    assert_eq!(c_m1, 1);
    assert_eq!(l_m1, vec![("dense_expand_gemv".to_owned(), 13312)]);
    let (l_m4, c_m4) =
        inspect_launches::<magnitude_kernels::dense_expand::Entry>(&cuda_5090, &glimmer_iq3_elems, &glimmer_expand_m4);
    assert_eq!(c_m4, 2);
    assert_eq!(
        l_m4,
        vec![("dense_expand_stage".to_owned(), 0), ("dense_expand_gemv".to_owned(), 0)]
    );
}

#[test]
fn cuda_routed_experts_nvfp4g16_defaults_int8_off_on_fp4_mma_only() {
    let bf16 = Element::bf16();
    let nvfp4 = Element::stored("nvfp4g16", seismic::Layout::Mma16).unwrap();
    let q4k = Element::stored("q4k", seismic::Layout::Mma16).unwrap();

    let sm120 = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[
            ("units", 48),
            ("shared_bytes_per_group", 101376),
            ("shared_bytes_per_unit", 102400),
            ("max_group_threads", 1024),
            ("fp4_mma", 1),
        ],
    };
    let sm89 = OverrideDevice {
        backend: BackendName::Cuda,
        overrides: &[
            ("units", 48),
            ("shared_bytes_per_group", 101376),
            ("shared_bytes_per_unit", 102400),
            ("max_group_threads", 1024),
            ("fp4_mma", 0),
        ],
    };

    let param_of = |params: &[(&str, u64)], name: &str| {
        params.iter().find(|(k, _)| *k == name).map(|(_, v)| *v)
    };
    let experts_dims = [
        ("H", 2048),
        ("F", 1024),
        ("E", 64),
        ("XS", 0),
        ("GS", 64),
        ("GR", 1),
        ("US", 64),
        ("UR", 1),
        ("DS", 0),
        ("DR", 0),
        ("LB", 0),
        ("CD", 1),
        ("RHT", 0),
        ("M", 512),
        ("B", 64),
        ("T", 64),
    ];

    // SM120/SM121 (fp4_mma=1): routed_experts [nvfp4g16@mma16] defaults to INT8=0, OPERAND=0.
    let nvfp4_elems = [("A", bf16), ("EGW", nvfp4), ("EUW", nvfp4), ("EDW", nvfp4)];
    let sm120_nvfp4 = magnitude_kernels::routed_experts::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&sm120),
        &nvfp4_elems,
        &experts_dims,
    )
    .expect("SM120 nvfp4g16 defaults");
    assert_eq!(param_of(&sm120_nvfp4, "INT8"), Some(0), "SM120 nvfp4g16 must default INT8=0");
    assert_eq!(param_of(&sm120_nvfp4, "OPERAND"), Some(0), "SM120 nvfp4g16 must default OPERAND=0");

    // INT8=1 remains admitted in the search space (not pruned).
    let imp = seismic::generated::native_implementation_at::<magnitude_kernels::routed_experts::Entry>(
        BackendName::Cuda,
        &nvfp4_elems,
    )
    .expect("bundle decodes")
    .expect("CUDA implementation present");
    let on_sm120 = imp.at_device(&sm120);
    let static_dims = [("H", 2048), ("F", 1024), ("GS", 64), ("GR", 1), ("US", 64), ("UR", 1), ("DS", 0), ("DR", 0), ("LB", 0), ("CD", 1), ("RHT", 0)];
    let statics = static_dims
        .iter()
        .fold(seismic::NativeSpecialization::new(), |spec, &(k, v)| {
            spec.with_static(k, v)
        });
    let int8_on = on_sm120
        .default_specialization(&statics)
        .expect("default spec")
        .with_param("INT8", 1);
    assert!(
        on_sm120.admits(&int8_on).is_ok(),
        "INT8=1 must remain admitted in the search space for nvfp4g16"
    );

    // SM86/SM89 (fp4_mma=0): routed_experts [nvfp4g16@mma16] keeps INT8=1 default.
    let sm89_nvfp4 = magnitude_kernels::routed_experts::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&sm89),
        &nvfp4_elems,
        &experts_dims,
    )
    .expect("SM89 nvfp4g16 defaults");
    assert_eq!(param_of(&sm89_nvfp4, "INT8"), Some(1), "SM89 nvfp4g16 must keep INT8=1");

    // Non-direct-scale formats (e.g. q4k@mma16) keep INT8=1 on SM120/SM121.
    let q4k_elems = [("A", bf16), ("EGW", q4k), ("EUW", q4k), ("EDW", q4k)];
    let sm120_q4k = magnitude_kernels::routed_experts::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&sm120),
        &q4k_elems,
        &experts_dims,
    )
    .expect("SM120 q4k defaults");
    assert_eq!(param_of(&sm120_q4k, "INT8"), Some(1), "SM120 q4k must keep INT8=1");

    // Single-expansion routed_experts_up [nvfp4g16@mma16] follows the same rule.
    let up_dims = [
        ("H", 2048),
        ("F", 1024),
        ("E", 64),
        ("XS", 0),
        ("US", 64),
        ("UR", 1),
        ("DS", 0),
        ("DR", 0),
        ("CD", 1),
        ("RHT", 0),
        ("M", 512),
        ("B", 64),
        ("T", 64),
    ];
    let up_elems = [("A", bf16), ("EUW", nvfp4), ("EDW", nvfp4)];
    let sm120_up = magnitude_kernels::routed_experts_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&sm120),
        &up_elems,
        &up_dims,
    )
    .expect("SM120 routed_experts_up defaults");
    assert_eq!(param_of(&sm120_up, "INT8"), Some(0), "SM120 routed_experts_up nvfp4g16 must default INT8=0");
    let sm89_up = magnitude_kernels::routed_experts_up::Entry::contract_default_params(
        BackendName::Cuda,
        Some(&sm89),
        &up_elems,
        &up_dims,
    )
    .expect("SM89 routed_experts_up defaults");
    assert_eq!(param_of(&sm89_up, "INT8"), Some(1), "SM89 routed_experts_up nvfp4g16 must keep INT8=1");
}
