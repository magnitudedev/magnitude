//! Exact monomorphization of checked templates into one entry-owned semantic
//! program and expression arena.

#[cfg(test)]
mod source_check_tests {
    use crate::checked::{SourceFile, SourceSet, check_source};
    use crate::entry::{ElementBindings, SemanticNodeView};
    use crate::expr::{AnyExpr, NodeView};

    #[test]
    fn slice_axes_retain_checked_omission_premises_in_their_source_scope() {
        use crate::entry::{SliceAxis, ViewTransform};
        // Every slice of the first source is proved in its loop scope, so no
        // axis carries a runtime check; the second source proves nothing.
        for (source, expects_omission) in [
            (
                "fn run[N](dst: &mut tensor[N] f32):\n    for i in 0..N:\n        dst[i:i+1] = zeros_like(dst[i:i+1])\n",
                true,
            ),
            (
                "fn run(dst: &tensor[4] f32, lo: i32, hi: i32):\n    let view = dst[lo:hi]\n",
                false,
            ),
        ] {
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: "slice-premise.seismic".into(),
                text: source.into(),
            }]))
            .unwrap();
            let entry = module
                .entry(
                    module.entry_named("run").unwrap(),
                    &ElementBindings::default(),
                )
                .unwrap();
            let program = entry.program();
            let function = program.function(program.family(program.root()).reference().function());
            let mut regions = vec![function.root()];
            let mut omitted = false;
            let mut checked = false;
            while let Some(region) = regions.pop() {
                for (_, node) in function.nodes(region) {
                    match node.view() {
                        SemanticNodeView::Loop { body, .. } => regions.push(body),
                        SemanticNodeView::If {
                            then, otherwise, ..
                        } => regions.extend([then, otherwise]),
                        SemanticNodeView::View {
                            transform: ViewTransform::Slice { axes },
                            ..
                        } => {
                            for axis in axes {
                                if let SliceAxis::Range {
                                    check_start,
                                    check_order,
                                    check_end,
                                    ..
                                } = axis
                                {
                                    omitted |= !check_start && !check_order && !check_end;
                                    checked |= *check_start && *check_order && *check_end;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(omitted, expects_omission, "{source}");
            assert_eq!(
                checked, !expects_omission,
                "runtime slice checks must remain attached to their actual operands: {source}"
            );
        }
    }

    #[test]
    fn runtime_bounds_elision_uses_established_branch_facts() {
        for (source, needs_check) in [
            (
                "fn run(x: &tensor[4] f32, i: i32) -> f32:\n    let mut result = 0.0\n    if i >= 0 and i < 4:\n        result = x[i]\n    return result\n",
                false,
            ),
            (
                "fn run(x: &tensor[4] f32, i: i32) -> f32:\n    return x[i]\n",
                true,
            ),
        ] {
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: "runtime-bounds.seismic".into(),
                text: source.into(),
            }]))
            .unwrap();
            let entry = module
                .entry(
                    module.entry_named("run").unwrap(),
                    &ElementBindings::default(),
                )
                .unwrap();
            let program = entry.program();
            let function = program.function(program.family(program.root()).reference().function());
            let mut regions = vec![function.root()];
            let mut checks = 0;
            while let Some(region) = regions.pop() {
                for (_, node) in function.nodes(region) {
                    match node.view() {
                        SemanticNodeView::If {
                            then, otherwise, ..
                        } => regions.extend([then, otherwise]),
                        SemanticNodeView::Loop { body, .. } => regions.push(body),
                        SemanticNodeView::Check { .. } => checks += 1,
                        _ => {}
                    }
                }
            }
            assert_eq!(checks != 0, needs_check, "{source}");
        }
        let invalid = check_source(SourceSet::new(vec![SourceFile {
            path: "invalid-static-bounds.seismic".into(),
            text: "fn run(x: &tensor[4] f32) -> f32:\n    return x[4]\n".into(),
        }]));
        assert!(
            invalid.is_err(),
            "static invalid index must not become a runtime continuation"
        );
    }

    #[test]
    fn invocation_known_operation_checks_follow_prior_writes() {
        for expression in ["42 / divisor", "dst[divisor]", "42 / (divisor + 1)"] {
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: "source-check.seismic".into(),
                text: format!(
                    "fn run(dst: &mut tensor[1] i32, divisor: i32) -> i32:\n    dst[0] = 7\n    return {expression}\n"
                ),
            }]))
            .unwrap();
            let entry = module
                .entry(
                    module.entry_named("run").unwrap(),
                    &ElementBindings::default(),
                )
                .unwrap();
            assert!(
                matches!(
                    entry
                        .arena()
                        .view(AnyExpr::Bool(entry.domain().predicate().node())),
                    NodeView::BoolConst(true)
                ),
                "{expression}: an implicit operation check narrowed entry admission"
            );
            let program = entry.program();
            let function = program.function(program.family(program.root()).reference().function());
            let nodes = function.nodes(function.root()).collect::<Vec<_>>();
            let write = nodes
                .iter()
                .position(|(_, node)| matches!(node.view(), SemanticNodeView::ElementWrite { .. }))
                .expect("source write is present");
            let failures = nodes
                .iter()
                .enumerate()
                .filter_map(|(ordinal, (_, node))| {
                    matches!(
                        node.view(),
                        SemanticNodeView::Check { .. }
                            | SemanticNodeView::Primitive {
                                primitive: crate::intrinsics::PrimitiveId::Binary(
                                    crate::syntax::ast::BinaryOp::Div
                                ),
                                ..
                            }
                    )
                    .then_some(ordinal)
                })
                .collect::<Vec<_>>();
            assert!(
                !failures.is_empty(),
                "{expression}: source failure operation disappeared"
            );
            assert!(
                failures.iter().all(|failure| *failure > write),
                "{expression}: source failure moved before the write"
            );
            let mut interpreter = crate::interp::Interpreter::new(&entry);
            let dst = interpreter.add_tensor(crate::interp::TensorData::dense(
                crate::types::DType::I32,
                vec![1],
                vec![0.0],
            ));
            let divisor = if expression == "42 / (divisor + 1)" {
                -1
            } else if expression == "dst[divisor]" {
                1
            } else {
                0
            };
            let outcome = interpreter.run(&[
                crate::interp::Arg::Tensor(dst),
                crate::interp::Arg::Scalar(crate::reference_math::ReferenceScalar::I32(divisor)),
            ]);
            let outcome = outcome.expect("source stop is a completed invocation");
            let crate::failure::SourceTermination::Failed(failure) = outcome.termination() else {
                panic!("source operation must fail at execution");
            };
            let expected = if expression == "dst[divisor]" {
                crate::failure::SourceFailureCause::Check(crate::entry::CheckReason::IndexBound)
            } else {
                crate::failure::SourceFailureCause::Scalar(
                    crate::reference_math::ScalarFailure::IntegerDivisionByZero,
                )
            };
            assert_eq!(failure.cause, expected);
            assert_eq!(outcome.results().len(), 0);
            assert_eq!(
                outcome.inputs().next().unwrap().tensor().read(0).unwrap(),
                7.0
            );
            assert!(function.nodes(function.root()).any(|(id, node)| {
                node.events()
                    .iter()
                    .any(|e| matches!(e.kind(), crate::entry::SemanticEventKind::MayFail))
                    && crate::failure::SourceFailure::at(function, id, failure.cause.clone())
                        == *failure
            }));
        }
    }

    #[test]
    fn operation_failures_participate_in_the_actual_event_predecessor_chain() {
        use crate::entry::SemanticEventKind;
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "failure-events.seismic".into(),
            text: r#"fn quotient(divisor: i32) -> i32:
    return 42 / divisor

fn scalar(dst: &mut tensor[1] i32, divisor: i32):
    dst[0] = 7
    let unused = 42 / divisor
    dst[0] = 9

fn helper(dst: &mut tensor[1] i32, divisor: i32):
    dst[0] = 7
    let unused = quotient(divisor)
    dst[0] = 9

fn tensor_case(dst: &mut tensor[1] i32, src: &tensor[2] i32):
    dst[0] = 7
    let unused = src / src
    dst[0] = 9

fn bound(dst: &mut tensor[1] i32, index: i32):
    dst[0] = 7
    let unused = dst[index]
    dst[0] = 9
"#
            .into(),
        }]))
        .unwrap();
        for name in ["scalar", "helper", "tensor_case", "bound"] {
            let entry = module
                .entry(
                    module.entry_named(name).unwrap(),
                    &ElementBindings::default(),
                )
                .unwrap();
            let program = entry.program();
            let function = program.function(program.family(program.root()).reference().function());
            let events = function
                .nodes(function.root())
                .flat_map(|(_, node)| node.events())
                .collect::<Vec<_>>();
            let failure = events
                .iter()
                .position(|e| matches!(e.kind(), SemanticEventKind::MayFail))
                .expect("source operation owns its failure event");
            let first_write = events
                .iter()
                .position(|e| matches!(e.kind(), SemanticEventKind::Write(_)))
                .unwrap();
            let last_write = events
                .iter()
                .rposition(|e| matches!(e.kind(), SemanticEventKind::Write(_)))
                .unwrap();
            assert!(
                first_write < failure && failure < last_write,
                "{name}: failure must stay between the writes"
            );
            assert!(events[failure].place().is_none());
            assert!(events[failure].representation().is_none());
            for adjacent in events.windows(2) {
                assert!(
                    adjacent[1]
                        .ordering_dependencies()
                        .contains(&adjacent[0].id()),
                    "{name}: source effect lost its predecessor"
                );
            }
        }
    }

    #[test]
    fn explicit_parameter_bounds_remain_entry_preconditions() {
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "bounded-parameter.seismic".into(),
            text: "fn run(i: index[4]) -> index[4]:\n    return i\n".into(),
        }]))
        .unwrap();
        let entry = module
            .entry(
                module.entry_named("run").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        assert!(!matches!(
            entry
                .arena()
                .view(AnyExpr::Bool(entry.domain().predicate().node())),
            NodeView::BoolConst(true)
        ));
    }
}

#[cfg(test)]
mod result_schema_tests {
    use super::*;
    use crate::checked::{SourceFile, SourceSet, check_source};
    use crate::interp::{Arg, Interpreter, OutcomeValue, TensorData};
    use crate::reference_math::ReferenceScalar;

    fn module(source: &str) -> crate::checked::CheckedModule {
        check_source(SourceSet::new(vec![SourceFile {
            path: "result-schema.seismic".into(),
            text: source.into(),
        }]))
        .unwrap()
    }

    #[test]
    fn integer_min_max_evaluates_effectful_operands_once() {
        let module = module(
            "fn bump(x: &mut tensor[1] f32) -> index[1]:\n    x[0] = x[0] + 1.0\n    return index[1](0)\n\nfn probe(x: &mut tensor[1] f32) -> i32:\n    return i32(min(bump(x), max(bump(x), bump(x))))\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let mut interpreter = Interpreter::new(&entry);
        let input = interpreter.add_tensor(TensorData::dense(DType::F32, vec![1], vec![0.0]));
        let outcome = interpreter.run(&[Arg::Tensor(input)]).unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(0))
        ));
        assert_eq!(
            outcome.inputs().next().unwrap().tensor().read(0).unwrap(),
            3.0
        );
    }

    #[test]
    fn mixed_quantity_min_max_preserves_word_wrapping_before_comparison() {
        let module = module(
            "fn mixed[N](x: i32) -> i32:\n    return max(N, x)\n\nfn probe() -> i32:\n    return mixed[N=4294967295](i32(0))\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let interpreter = Interpreter::new(&entry);
        let outcome = interpreter.run(&[]).unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(0))
        ));
    }

    #[test]
    fn word_max_preserves_nonnegative_range_proof_and_actual_value() {
        let module = module(
            "fn probe(x: i32) -> i32:\n    let mut total = i32(0)\n    for i in 0..max(x, i32(0)):\n        total = total + i32(1)\n    return total\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        for (input, expected) in [(-1, 0), (2, 2)] {
            let interpreter = Interpreter::new(&entry);
            let outcome = interpreter
                .run(&[Arg::Scalar(ReferenceScalar::I32(input))])
                .unwrap();
            assert!(
                matches!(outcome.results().next().unwrap().value(), OutcomeValue::Scalar(ReferenceScalar::I32(value)) if value == expected)
            );
        }
    }

    /// A1 §2.3.6 (1): a `T` element read carries the binding's decoded
    /// dtype, and one exact `Cast(F32)` gives the checked `f32` value.
    #[test]
    fn generic_element_read_decodes_then_widens_exactly() {
        let module = module("fn probe(x: &tensor[2] T) -> f32:\n    return x[1]\n");
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let bindings = ElementBindings::new().bind("T", crate::registry::dense(dtype));
            let entry = module
                .entry(module.entry_named("probe").unwrap(), &bindings)
                .unwrap();
            let program = entry.program();
            let function = program.function(program.family(program.root()).reference().function());
            let nodes = function.nodes(function.root()).collect::<Vec<_>>();
            let read = nodes
                .iter()
                .find_map(|(_, node)| match node.view() {
                    SemanticNodeView::ElementRead { output, .. } => Some(output),
                    _ => None,
                })
                .expect("the element read is present");
            assert_eq!(function.value(read).ty, SemanticType::Scalar(dtype));
            let widened = nodes.iter().find_map(|(_, node)| match node.view() {
                SemanticNodeView::Primitive {
                    primitive: PrimitiveId::Cast(DType::F32),
                    inputs,
                    output,
                } if inputs == [read] => Some(output),
                _ => None,
            });
            assert_eq!(widened.is_some(), dtype != DType::F32, "{dtype:?}");
            let mut interpreter = Interpreter::new(&entry);
            let x = interpreter.add_tensor(TensorData::dense(dtype, vec![2], vec![0.0, 1.5]));
            let outcome = interpreter.run(&[Arg::Tensor(x)]).unwrap();
            assert!(matches!(
                outcome.results().next().unwrap().value(),
                OutcomeValue::Scalar(ReferenceScalar::F32(bits)) if f32::from_bits(bits) == 1.5
            ));
        }
    }

    #[test]
    fn declared_result_paths_survive_semantic_leaf_flattening() {
        let module = module(
            "fn probe(x: &tensor[1] f32, pair: (f32, range[4])) -> (tensor[1] f32, (f32, range[4])):\n    return (to_owned(x), pair)\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let paths = entry
            .schema()
            .results()
            .iter()
            .map(|result| result.path.clone())
            .collect::<Vec<_>>();
        assert_eq!(paths, vec![vec![0], vec![1, 0], vec![1, 1]]);
    }

    #[test]
    fn declared_result_geometry_does_not_capture_body_runtime_values() {
        let module = module(
            "fn probe(x: &tensor[2,3] f32) -> tensor[2,3] f32:\n    let mut y = to_owned(x)\n    for i in 0..2:\n        y = reshape(y.T, (2,3))\n    return y\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let ResultKind::Tensor { axes, .. } = &entry.schema().results()[0].kind else {
            panic!("tensor result")
        };
        for axis in axes {
            assert!(entry.arena().free_symbols(AnyExpr::Nat(*axis)).is_empty());
        }
    }

    #[test]
    fn return_rounding_is_an_ordered_semantic_producer() {
        let module = module(
            "fn scalar(x: f32) -> f16:\n    return x\n\nfn tensor(x: &tensor[2] f32) -> tensor[2] f16:\n    return to_owned(x)\n",
        );
        for (name, expected) in [
            ("scalar", SemanticType::Scalar(DType::F16)),
            (
                "tensor",
                SemanticType::Tensor(TensorSemantics {
                    representation: crate::registry::dense(DType::F16),
                    axes: vec![],
                    storage: TensorStorage::Computed,
                }),
            ),
        ] {
            let entry = module
                .entry(
                    module.entry_named(name).unwrap(),
                    &ElementBindings::default(),
                )
                .unwrap();
            let candidate = entry
                .program()
                .family(entry.program().root())
                .candidates()
                .iter()
                .find(|candidate| candidate.numerical == NumericalRole::Reference)
                .unwrap();
            let function = entry.program().function(candidate.function);
            let result = function.results()[0];
            match (&function.value(result).ty, &expected) {
                (SemanticType::Scalar(actual), SemanticType::Scalar(expected)) => {
                    assert_eq!(actual, expected)
                }
                (SemanticType::Tensor(actual), SemanticType::Tensor(expected)) => {
                    assert_eq!(actual.representation, expected.representation)
                }
                _ => panic!("return conversion changed value category"),
            }
            assert!(matches!(
                function.value(result).origin,
                ValueOrigin::Node(_)
            ));
        }
    }

    #[test]
    fn declared_shape_error_and_concrete_conversion_error_keep_return_position() {
        let shape_source =
            "fn probe(x: &tensor[2] f32) -> tensor[3] f32:\n    return to_owned(x)\n";
        let errors = check_source(SourceSet::new(vec![SourceFile {
            path: "bad-result-shape.seismic".into(),
            text: shape_source.into(),
        }]))
        .unwrap_err();
        let error = &errors.diagnostics().items()[0];
        assert_eq!(error.location.path, "bad-result-shape.seismic");
        assert!(error.location.span.start >= shape_source.find("to_owned(x)").unwrap() as u32);

        let conversion_source =
            "fn probe(x: &tensor[1] U) -> tensor[1] T:\n    return to_owned(x)\n";
        let module = module(conversion_source);
        let bindings = ElementBindings::new()
            .bind("U", crate::registry::dense(DType::I32))
            .bind("T", crate::registry::dense(DType::F32));
        let errors = module
            .entry(module.entry_named("probe").unwrap(), &bindings)
            .unwrap_err();
        let error = &errors.diagnostics().items()[0];
        assert!(
            error
                .message
                .contains("no defined source installation conversion")
        );
        assert!(error.location.span.start >= conversion_source.find("to_owned(x)").unwrap() as u32);
    }

    #[test]
    fn scalar_installations_and_compound_assignment_preserve_rounding_order() {
        let module = module(
            "fn assigned(x: f32) -> f16:\n    let mut y = f16(0.0)\n    y = x\n    return y\n\nfn called(x: f32) -> f16:\n    return helper(x)\n\nfn helper(x: f16) -> f16:\n    return x\n\nfn added(x: f32) -> f16:\n    let mut y = f16(1.0)\n    y += x\n    return y\n\nfn element_added(x: f32) -> tensor[1] f16:\n    let mut y = tensor[1] f16\n    y[0] = f16(1.0)\n    y[0] += x\n    return y\n",
        );
        let input = ReferenceScalar::F32(0x3a00_0800);
        for name in ["assigned", "called", "added"] {
            let entry = module
                .entry(
                    module.entry_named(name).unwrap(),
                    &ElementBindings::default(),
                )
                .unwrap();
            let outcome = Interpreter::new(&entry).run(&[Arg::Scalar(input)]).unwrap();
            let OutcomeValue::Scalar(ReferenceScalar::F16(bits)) =
                outcome.results().next().unwrap().value()
            else {
                panic!("{name} did not return f16")
            };
            assert_eq!(
                bits,
                if name == "added" { 0x3c01 } else { 0x1000 },
                "{name}"
            );
        }
        let entry = module
            .entry(
                module.entry_named("element_added").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let outcome = Interpreter::new(&entry).run(&[Arg::Scalar(input)]).unwrap();
        let result = outcome.results().next().unwrap();
        let OutcomeValue::Tensor(tensor) = result.value() else {
            panic!("tensor result")
        };
        assert_eq!(
            tensor.canonical_bytes().unwrap().unwrap(),
            &0x3c01u16.to_le_bytes()
        );
    }

    /// The first diagnostic the checker reports for `source`, a `Type` one.
    fn type_error(source: &str) -> String {
        let errors = check_source(SourceSet::new(vec![SourceFile {
            path: "result-schema.seismic".into(),
            text: source.into(),
        }]))
        .unwrap_err();
        let first = &errors.diagnostics().items()[0];
        assert_eq!(first.rule, crate::checked::DiagnosticRule::Type);
        first.message.clone()
    }

    #[test]
    fn tensor_assignment_keeps_the_declared_type_and_store_installs_the_destination_element_type() {
        // L23 (a): a reassigned local keeps its declared element; the
        // conversion is written explicitly.
        assert_eq!(
            type_error(
                "fn assigned(x: &tensor[2] f32) -> tensor[2] f16:\n    let mut y = tensor[2] f16\n    y = to_owned(x)\n    return y\n"
            ),
            "`y` has type tensor[2] f16 but the value has type tensor[2] f32"
        );
        let module = module(
            "fn assigned(x: &tensor[2] f32) -> tensor[2] f16:\n    let mut y = tensor[2] f16\n    y = f16(x)\n    return y\n\nfn stored(x: &tensor[2] f32) -> tensor[2] f16:\n    let mut y = tensor[2] f16\n    y[0:2] = to_owned(x)\n    return y\n",
        );
        for name in ["assigned", "stored"] {
            let entry = module
                .entry(
                    module.entry_named(name).unwrap(),
                    &ElementBindings::default(),
                )
                .unwrap();
            let mut interpreter = Interpreter::new(&entry);
            let input =
                interpreter.add_tensor(TensorData::dense(DType::F32, vec![2], vec![1.0006, 2.0]));
            let outcome = interpreter.run(&[Arg::Tensor(input)]).unwrap();
            let result = outcome.results().next().unwrap();
            let OutcomeValue::Tensor(tensor) = result.value() else {
                panic!("{name} result")
            };
            assert_eq!(
                tensor.canonical_bytes().unwrap().unwrap(),
                [0x3c01u16, 0x4000]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>(),
                "{name}"
            );
        }
    }

    #[test]
    fn generic_tensor_installations_resolve_at_specialization() {
        let module = module("fn probe(x: tensor[64] U) -> tensor[64] T:\n    return x\n");
        let entry_id = module.entry_named("probe").unwrap();
        let packed = crate::registry::representation("q4g64").unwrap();
        let same_packed = ElementBindings::new().bind("U", packed).bind("T", packed);
        module
            .entry(entry_id, &same_packed)
            .expect("equal packed representations install identically");
        let dense_floats = ElementBindings::new()
            .bind("U", crate::registry::dense(DType::F32))
            .bind("T", crate::registry::dense(DType::F16));
        let entry = module
            .entry(entry_id, &dense_floats)
            .expect("dense float conversion is defined");
        let body = entry.program().function(
            entry
                .program()
                .family(entry.program().root())
                .reference()
                .function(),
        );
        assert!(body.nodes(body.root()).any(|(_, node)| matches!(
            node.view(),
            SemanticNodeView::Elementwise {
                primitive: PrimitiveId::Cast(DType::F16),
                ..
            }
        )));
        let invalid = ElementBindings::new()
            .bind("U", packed)
            .bind("T", crate::registry::dense(DType::F32));
        let error = module.entry(entry_id, &invalid).unwrap_err();
        assert!(error.diagnostics().items().iter().any(|item| {
            item.message
                .contains("no defined source installation conversion")
        }));
    }

    #[test]
    fn packed_storage_takes_only_whole_records_of_its_representation() {
        use crate::registry::{Layout, representation, storage};
        let source = "\
fn copied(dst: &mut tensor[2, 32, 256] U, src: &tensor[32, 256] V):
    dst[1, :, :] = src

fn repacked(dst: &mut tensor[2, 32, 256] U, src: &tensor[32, 256] E):
    dst[1, :, :] = repack[U = U](src)

fn element(dst: &mut tensor[2, 32, 256] U, src: &tensor[32, 256] U):
    dst[1, 0, :] = src[0, :]

fn partial(dst: &mut tensor[2, 32, 256] U, src: &tensor[16, 256] U):
    dst[1, 0:16, :] = src
";
        let module = module(source);
        let q4k = storage("q4k", Layout::Rows32).unwrap();
        let q5k = storage("q5k", Layout::Rows32).unwrap();
        let gguf = representation("gguf_q4_k").unwrap();
        let build = |name: &str, bindings: ElementBindings| {
            module.entry(module.entry_named(name).unwrap(), &bindings)
        };
        let copied = build("copied", ElementBindings::new().bind("U", q4k).bind("V", q4k))
            .expect("a whole-record copy of the same representation");
        // The reference copies the record's encoded bytes.
        let crate::registry::RepresentationKind::PackedRows(layout) =
            &crate::registry::representation_info(q4k).kind
        else {
            panic!("q4k@rows32 is a row layout")
        };
        let record = layout.bytes(&[32, 256]).unwrap() as usize;
        let stored = (0..record).map(|byte| (byte * 7 + 3) as u8).collect::<Vec<_>>();
        let mut interpreter = Interpreter::new(&copied);
        let dst = interpreter.add_tensor(TensorData::encoded(q4k, vec![2, 32, 256], vec![0; 2 * record]).unwrap());
        let src = interpreter.add_tensor(TensorData::encoded(q4k, vec![32, 256], stored.clone()).unwrap());
        let outcome = interpreter.run(&[Arg::Tensor(dst), Arg::Tensor(src)]).unwrap();
        let written = outcome
            .inputs()
            .find(|input| input.ordinal() == 0)
            .unwrap()
            .tensor()
            .canonical_bytes()
            .unwrap()
            .unwrap()
            .to_vec();
        assert_eq!(written[..record], vec![0; record][..], "record 0 untouched");
        assert_eq!(written[record..], stored[..], "record 1 copied");
        build("repacked", ElementBindings::new().bind("U", q4k).bind("E", gguf))
            .expect("a whole-record repack into the representation");
        let rule = crate::registry::store_rule(q4k).admits(false).unwrap_err();
        for (name, bindings) in [
            ("element", ElementBindings::new().bind("U", q4k)),
            ("partial", ElementBindings::new().bind("U", q4k)),
            ("copied", ElementBindings::new().bind("U", q4k).bind("V", q5k)),
        ] {
            let error = build(name, bindings).unwrap_err();
            assert!(
                error.diagnostics().items().iter().any(|item| {
                    item.rule == crate::checked::DiagnosticRule::Type && item.message == rule
                }),
                "{name}: {error:?}"
            );
        }
    }

    /// A packed store takes any contiguous run of whole records (a range of
    /// a leading axis, then whole axes), and a concrete packed destination
    /// takes a value of an element parameter that binds to its own
    /// representation: the value's rule is decided where lowering binds it.
    #[test]
    fn packed_storage_takes_runs_of_whole_records_and_generic_values() {
        use crate::registry::representation;
        let source = "\
fn every(dst: &mut tensor[2, 32, 256] U, src: &tensor[2, 32, 256] U):
    dst[:, :, :] = src

fn run(dst: &mut tensor[3, 32, 256] U, src: &tensor[2, 32, 256] U):
    dst[1:3, :, :] = src

fn nested(dst: &mut tensor[2, 3, 32, 256] U, src: &tensor[2, 32, 256] U):
    dst[1, 0:2] = src

fn generic(dst: &mut tensor[2, 32, 256] q4k, src: &tensor[32, 256] V):
    dst[1, :, :] = src

fn strided(dst: &mut tensor[2, 2, 32, 256] U, src: &tensor[2, 32, 256] U):
    dst[:, 1, :, :] = src
";
        let module = module(source);
        let q4k = representation("q4k").unwrap();
        let q5k = representation("q5k").unwrap();
        let build = |name: &str, bindings: ElementBindings| {
            module.entry(module.entry_named(name).unwrap(), &bindings)
        };
        let record = crate::registry::canonical_bytes(q4k, &[32, 256]).unwrap() as usize;
        for (name, extents, written) in [
            ("every", vec![2, 32, 256], 0..2),
            ("run", vec![3, 32, 256], 1..3),
            ("nested", vec![2, 3, 32, 256], 3..5),
        ] {
            let entry = build(name, ElementBindings::new().bind("U", q4k)).expect(name);
            let records = extents[..extents.len() - 2].iter().product::<usize>();
            let stored = (0..2 * record).map(|byte| (byte * 7 + 3) as u8).collect::<Vec<_>>();
            let mut interpreter = Interpreter::new(&entry);
            let dst = interpreter
                .add_tensor(TensorData::encoded(q4k, extents, vec![0; records * record]).unwrap());
            let src = interpreter
                .add_tensor(TensorData::encoded(q4k, vec![2, 32, 256], stored.clone()).unwrap());
            let outcome = interpreter.run(&[Arg::Tensor(dst), Arg::Tensor(src)]).unwrap();
            let bytes = outcome
                .inputs()
                .find(|input| input.ordinal() == 0)
                .unwrap()
                .tensor()
                .canonical_bytes()
                .unwrap()
                .unwrap()
                .to_vec();
            let mut expected = vec![0; records * record];
            expected[written.start * record..written.end * record].copy_from_slice(&stored);
            assert_eq!(bytes, expected, "{name}");
        }
        build("generic", ElementBindings::new().bind("V", q4k))
            .expect("a whole-record copy of the destination's representation");
        let rule = crate::registry::store_rule(q4k).admits_value(Some(q5k)).unwrap_err();
        let error = build("generic", ElementBindings::new().bind("V", q5k)).unwrap_err();
        assert!(
            error.diagnostics().items().iter().any(|item| item.message == rule),
            "{error:?}"
        );
        let rule = crate::registry::store_rule(q4k).admits(false).unwrap_err();
        let error = build("strided", ElementBindings::new().bind("U", q4k)).unwrap_err();
        assert!(
            error.diagnostics().items().iter().any(|item| item.message == rule),
            "{error:?}"
        );
    }

    /// `repack` between two dense float representations is the element
    /// conversion `import_dense` makes (F32, then rounded into the
    /// destination); a dense source into packed storage stays refused at
    /// binding, as no exact conversion is registered for it.
    #[test]
    fn repack_between_dense_floats_converts_each_element() {
        use crate::registry::{Layout, dense, storage};
        let source = "\
fn repacked(dst: &mut tensor[2, 4, 8] U, src: &tensor[4, 8] E):
    dst[1, :, :] = repack[U = U](src)
";
        let module = module(source);
        let entry = |bindings: &ElementBindings| module.entry(module.entry_named("repacked").unwrap(), bindings);
        let values = (0..32).map(|index| (index as f64 - 15.5) * 0.375).collect::<Vec<_>>();
        for (from, to) in [(DType::BF16, DType::BF16), (DType::BF16, DType::F32), (DType::F32, DType::BF16)] {
            let logical = entry(&ElementBindings::new().bind("U", dense(to)).bind("E", dense(from)))
                .unwrap_or_else(|error| panic!("{from:?} -> {to:?}: {error:?}"));
            let mut interpreter = Interpreter::new(&logical);
            let dst = interpreter.add_tensor(TensorData::dense(to, vec![2, 4, 8], vec![0.0; 64]));
            let src = interpreter.add_tensor(TensorData::dense(from, vec![4, 8], values.clone()));
            let outcome = interpreter.run(&[Arg::Tensor(dst), Arg::Tensor(src)]).unwrap();
            let input = outcome.inputs().find(|input| input.ordinal() == 0).unwrap();
            let written = input.tensor();
            for index in 0..64 {
                let expected = if index < 32 { 0.0 } else { values[index - 32] };
                assert_eq!(written.read(index).unwrap(), expected, "{from:?} -> {to:?} element {index}");
            }
        }
        let q4k = storage("q4k", Layout::Rows32).unwrap();
        assert!(entry(&ElementBindings::new().bind("U", q4k).bind("E", dense(DType::BF16))).is_err());
    }

    #[test]
    fn generic_assignment_store_and_explicit_cast_use_concrete_rules() {
        // L23 (a): a reassigned `T` local takes only a `T` value, whatever
        // the bindings; storing a `U` value into it is the installation.
        assert_eq!(
            type_error(
                "fn assigned(x: tensor[64] T, y: tensor[64] U) -> tensor[64] T:\n    let mut z = x\n    z = y\n    return z\n"
            ),
            "`z` has type tensor[64] T but the value has type tensor[64] U"
        );
        let source = "fn assigned(x: tensor[64] T, y: tensor[64] T) -> tensor[64] T:\n    let mut z = x\n    z = y\n    return z\n\nfn stored(x: tensor[64] T, y: tensor[64] U) -> tensor[64] T:\n    let mut z = x\n    z[0:64] = y\n    return z\n\nfn casted(x: &tensor[64] U) -> tensor[64] f16:\n    return f16(x)\n\nfn decoded(x: &tensor[64] U) -> tensor[64] f32:\n    return f32(x)\n";
        let module = module(source);
        let packed = crate::registry::representation("q4g64").unwrap();
        let dense = ElementBindings::new()
            .bind("T", crate::registry::dense(DType::F16))
            .bind("U", crate::registry::dense(DType::F32));
        module
            .entry(module.entry_named("stored").unwrap(), &dense)
            .expect("dense float installation");
        let dense_t = ElementBindings::new().bind("T", crate::registry::dense(DType::F16));
        module
            .entry(module.entry_named("assigned").unwrap(), &dense_t)
            .expect("dense whole assignment");
        let packed_t = ElementBindings::new().bind("T", packed);
        module
            .entry(module.entry_named("assigned").unwrap(), &packed_t)
            .expect("equal packed whole assignment");
        let same_packed = ElementBindings::new().bind("T", packed).bind("U", packed);
        let error = module
            .entry(module.entry_named("stored").unwrap(), &same_packed)
            .unwrap_err();
        assert!(
            error
                .diagnostics()
                .items()
                .iter()
                .any(|item| item.message.contains("decode-only"))
        );
        let mixed = ElementBindings::new()
            .bind("T", crate::registry::dense(DType::F32))
            .bind("U", packed);
        let error = module
            .entry(module.entry_named("stored").unwrap(), &mixed)
            .unwrap_err();
        assert!(error.diagnostics().items().iter().any(|item| {
            item.message
                .contains("no defined source installation conversion")
        }));
        let bound = ElementBindings::new().bind("U", packed);
        let error = module
            .entry(module.entry_named("casted").unwrap(), &bound)
            .unwrap_err();
        assert!(
            error
                .diagnostics()
                .items()
                .iter()
                .any(|item| item.message.contains("packed values decode with `f32(v)`"))
        );
        module
            .entry(module.entry_named("decoded").unwrap(), &bound)
            .expect("f32 packed decode is source-defined");
    }

    #[test]
    fn compound_integer_quantity_projects_to_source_word_first() {
        let module = module(
            "fn probe(x: index[10000000000]) -> i32:\n    let mut y = i32(1)\n    y += x\n    return y\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let outcome = Interpreter::new(&entry)
            .run(&[Arg::Index(4_294_967_297u64.into())])
            .unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(2))
        ));
    }

    #[test]
    fn generic_packed_compound_target_has_no_implicit_encoding() {
        // `y += y` is `y = y + y`, whose value is decoded `f32`: L23 (a)
        // rejects it for every binding of `U`, so no encoding is implied.
        assert_eq!(
            type_error(
                "fn probe(x: tensor[64] U) -> tensor[64] U:\n    let mut y = x\n    y += y\n    return y\n"
            ),
            "`y` has type tensor[64] U but the value has type tensor[64] f32"
        );
        // The explicit store installs into `U`: defined for a dense float
        // binding, never an encoding into packed storage.
        let module = module(
            "fn probe(x: tensor[64] U) -> tensor[64] U:\n    let mut y = x\n    y[:] = y + y\n    return y\n",
        );
        let entry = module.entry_named("probe").unwrap();
        module
            .entry(
                entry,
                &ElementBindings::new().bind("U", crate::registry::dense(DType::F16)),
            )
            .expect("dense float store installation");
        let packed = crate::registry::representation("q4g64").unwrap();
        let error = module
            .entry(entry, &ElementBindings::new().bind("U", packed))
            .unwrap_err();
        assert!(
            error
                .diagnostics()
                .items()
                .iter()
                .any(|item| item.message.contains("decode-only")),
            "{error:?}"
        );
    }

    #[test]
    fn mixed_narrow_float_compound_promotes_but_equal_f16_stays_f16() {
        let module = module(
            "fn mixed(x: bf16) -> f16:\n    let mut y = f16(1.0)\n    y += x\n    return y\n\nfn equal(x: f16) -> f16:\n    let mut y = f16(1.0)\n    y += x\n    return y\n",
        );
        for (name, argument, expected) in [
            ("mixed", ReferenceScalar::BF16(0x3a01), 0x3c01),
            ("equal", ReferenceScalar::F16(0x1000), 0x3c00),
        ] {
            let entry = module
                .entry(
                    module.entry_named(name).unwrap(),
                    &ElementBindings::default(),
                )
                .unwrap();
            let outcome = Interpreter::new(&entry)
                .run(&[Arg::Scalar(argument)])
                .unwrap();
            assert!(
                matches!(outcome.results().next().unwrap().value(),
                OutcomeValue::Scalar(ReferenceScalar::F16(bits)) if bits == expected),
                "{name}"
            );
        }
    }

    #[test]
    fn named_call_arguments_install_against_canonical_formals() {
        let module = module(
            "fn helper(a: f16, b: f32) -> f16:\n    return a\n\nfn probe(x: f32, y: f32) -> f16:\n    return helper(b=y, a=x)\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let outcome = Interpreter::new(&entry)
            .run(&[
                Arg::Scalar(ReferenceScalar::F32(0x3a00_0800)),
                Arg::Scalar(ReferenceScalar::F32(0x4000_0000)),
            ])
            .unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::F16(0x1000))
        ));
    }

    #[test]
    fn nested_helper_dimension_comes_from_the_actual_sliced_argument() {
        let module = module(
            "fn seed[M,K](x: &tensor[M,K] i32) -> i32:\n    return i32(M)\n\nfn probe(input: &tensor[8,2] i32, visible: &tensor[2] i32) -> i32:\n    let lo = visible[0]\n    let hi = visible[1]\n    let mut result = 0\n    if hi > lo:\n        result = seed(input[lo:hi,:])\n    return result\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let mut interpreter = Interpreter::new(&entry);
        let input =
            interpreter.add_tensor(TensorData::dense(DType::I32, vec![8, 2], vec![0.0; 16]));
        let visible =
            interpreter.add_tensor(TensorData::dense(DType::I32, vec![2], vec![1.0, 4.0]));
        let outcome = interpreter
            .run(&[Arg::Tensor(input), Arg::Tensor(visible)])
            .unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(3))
        ));
    }

    #[test]
    fn nested_helper_compound_dimension_inverts_actual_sliced_extent() {
        let module = module(
            "fn seed[M,K](x: &tensor[M+1,K] i32) -> i32:\n    return i32(M)\n\nfn probe(input: &tensor[8,2] i32, visible: &tensor[2] i32) -> i32:\n    let lo = visible[0]\n    return seed(input[lo:lo+3,:])\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let mut interpreter = Interpreter::new(&entry);
        let input =
            interpreter.add_tensor(TensorData::dense(DType::I32, vec![8, 2], vec![0.0; 16]));
        let visible =
            interpreter.add_tensor(TensorData::dense(DType::I32, vec![2], vec![1.0, 4.0]));
        let outcome = interpreter
            .run(&[Arg::Tensor(input), Arg::Tensor(visible)])
            .unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(2))
        ));
    }

    #[test]
    fn nested_helper_compound_dimension_uses_exact_division() {
        let module = module(
            "fn seed[M](x: &tensor[2*M+1] i32) -> i32:\n    return i32(M)\n\nfn probe(input: &tensor[8] i32, visible: &tensor[1] i32) -> i32:\n    let lo = visible[0]\n    return seed(input[lo:lo+5])\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let mut interpreter = Interpreter::new(&entry);
        let input = interpreter.add_tensor(TensorData::dense(DType::I32, vec![8], vec![0.0; 8]));
        let visible = interpreter.add_tensor(TensorData::dense(DType::I32, vec![1], vec![1.0]));
        let outcome = interpreter
            .run(&[Arg::Tensor(input), Arg::Tensor(visible)])
            .unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(2))
        ));
    }

    #[test]
    fn fixed_width_word_slice_checks_wrapped_endpoint_before_view() {
        let module = module(
            "fn probe(input: &tensor[8] i32, lo: i32) -> i32:\n    let view = input[lo:lo+3]\n    return i32(extent(view,0))\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let run = |lo: i32| {
            let mut interpreter = Interpreter::new(&entry);
            let input =
                interpreter.add_tensor(TensorData::dense(DType::I32, vec![8], vec![0.0; 8]));
            interpreter
                .run(&[Arg::Tensor(input), Arg::Scalar(ReferenceScalar::I32(lo))])
                .unwrap()
        };
        let ok = run(1);
        assert!(matches!(
            ok.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(3))
        ));
        assert!(matches!(
            run(i32::MAX).termination(),
            crate::failure::SourceTermination::Failed(_)
        ));
    }

    #[test]
    fn explicit_helper_dimension_uses_its_reached_source_value() {
        let module = module(
            "fn seed[N](x: &tensor[N] i32) -> i32:\n    return i32(N)\n\nfn probe(input: &tensor[4] i32) -> i32:\n    return seed[N=extent(input,0)](input)\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let mut interpreter = Interpreter::new(&entry);
        let input = interpreter.add_tensor(TensorData::dense(DType::I32, vec![4], vec![0.0; 4]));
        let outcome = interpreter.run(&[Arg::Tensor(input)]).unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(4))
        ));
    }

    #[test]
    fn explicit_recipe_and_product_seed_have_one_call_owned_inference_plan() {
        let module = module(
            "fn split[N, G, MODE](x: &tensor[N*G] i32) -> i32:\n    return i32(N) + i32(MODE)\n\nfn probe(input: &tensor[4] i32) -> i32:\n    return split[G=2, MODE=3](input)\n",
        );
        // Private dimensions have an explicit call binding, never an implicit
        // external value or a guessed inversion of the ambiguous product.
        assert!(
            module
                .entry(
                    module.entry_named("split").unwrap(),
                    &ElementBindings::default()
                )
                .is_err()
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let mut interpreter = Interpreter::new(&entry);
        let input = interpreter.add_tensor(TensorData::dense(DType::I32, vec![4], vec![0.0; 4]));
        let outcome = interpreter.run(&[Arg::Tensor(input)]).unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(5))
        ));
    }

    #[test]
    fn helper_call_requires_every_unobservable_recipe_binding() {
        let source = "fn private[N, MODE](x: &tensor[N] i32) -> i32:\n    return i32(MODE)\n\nfn probe(input: &tensor[4] i32) -> i32:\n    return private(input)\n";
        assert!(
            check_source(SourceSet::new(vec![SourceFile {
                path: "missing-recipe-binding.seismic".into(),
                text: source.into()
            }]))
            .is_err()
        );
    }

    #[test]
    fn zero_extent_cannot_infer_negative_helper_dimension() {
        let source = "fn seed[M](x: &tensor[M+1] i32) -> i32:\n    return i32(M)\n\nfn probe(input: &tensor[4] i32) -> i32:\n    return seed(input[0:0])\n";
        assert!(
            check_source(SourceSet::new(vec![SourceFile {
                path: "negative-call-shape.seismic".into(),
                text: source.into(),
            }]))
            .is_err()
        );
    }

    #[test]
    fn zero_admitting_helper_dimension_accepts_empty_actual_view() {
        let module = module(
            "fn seed[M](x: &tensor[M] i32) -> i32 where M >= 0:\n    return i32(M)\n\nfn probe(input: &tensor[4] i32) -> i32:\n    return seed(input[0:0])\n",
        );
        let entry = module
            .entry(
                module.entry_named("probe").unwrap(),
                &ElementBindings::default(),
            )
            .unwrap();
        let mut interpreter = Interpreter::new(&entry);
        let input = interpreter.add_tensor(TensorData::dense(DType::I32, vec![4], vec![0.0; 4]));
        let outcome = interpreter.run(&[Arg::Tensor(input)]).unwrap();
        assert!(matches!(
            outcome.results().next().unwrap().value(),
            OutcomeValue::Scalar(ReferenceScalar::I32(0))
        ));
    }

    /// A dimension a disjunction names zero (`V == 0` in one branch) admits
    /// the zero shape, as `V >= 0` does; the domain still refuses what no
    /// branch admits.
    #[test]
    fn a_dimension_named_zero_in_a_disjunction_admits_the_zero_shape() {
        let module = module(
            "fn probe[V, S](x: &tensor[V] i32, y: &tensor[S] i32) -> i32 where (V > 0 and S > 0) or (V == 0 and S == 0):\n    return i32(V) + i32(S)\n",
        );
        let entry = module
            .entry(module.entry_named("probe").unwrap(), &ElementBindings::default())
            .unwrap();
        let run = |v: usize, s: usize| {
            let mut interpreter = Interpreter::new(&entry);
            let x = interpreter.add_tensor(TensorData::dense(DType::I32, vec![v], vec![0.0; v]));
            let y = interpreter.add_tensor(TensorData::dense(DType::I32, vec![s], vec![0.0; s]));
            interpreter
                .run(&[Arg::Tensor(x), Arg::Tensor(y)])
                .map(|outcome| matches!(outcome.results().next().unwrap().value(), OutcomeValue::Scalar(ReferenceScalar::I32(sum)) if sum == (v + s) as i32))
        };
        assert_eq!(run(0, 0).ok(), Some(true), "the zero shape is admitted");
        assert_eq!(run(2, 3).ok(), Some(true));
        assert!(run(0, 3).is_err(), "a shape no branch admits is refused");
    }
}

use super::{dimensions, ir, xfer};
use crate::checked::{SourceDiagnostic, internals::Module};
use crate::entry::*;
use crate::expr::{
    AnyExpr, BoolExpr, CmpOp, ExprArena, IntExpr, NodeView, ScalarArgument, ScalarComponent,
    SymbolId, SymbolSort, TargetPredicate,
};
use crate::ids::*;
use crate::intrinsics::PrimitiveId;
use crate::reference_math::ReferenceScalar;
use crate::syntax::ast::BinaryOp;
use crate::types::{DType, Elem, ValueType};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub(crate) fn build_entry(
    module: &Module,
    entry: EntryId,
    bindings: &ElementBindings,
) -> Result<LogicalEntry, SourceDiagnostic> {
    let info = &module.entries[entry.index()];
    let family_ordinal = module.entry_families[entry.index()];
    let source_family = &module.families[family_ordinal];
    let contract = &module.definitions[source_family.contract.index()];
    let element_bindings = validate_elements(module, info, bindings)?;

    let program_id = ProgramId::fresh();
    let schema_id = CallSchema::fresh_id();
    let mut arena = ExprArena::new();
    let mut dimensions = Vec::new();
    let mut shape_values = Vec::new();
    for dimension in &contract.dimensions {
        let id = CallSchema::dimension_id(schema_id, dimensions.len());
        let (symbol, value) = arena.call_dimension(id);
        dimensions.push(Dimension {
            id,
            name: dimension.name.clone(),
            symbol,
            admits_zero: dimension.admits_zero,
        });
        shape_values.push(arena.int_from_nat(value));
    }

    let mut builder = Builder::new(program_id, schema_id, arena);
    let root_candidates = family_definitions(source_family)
        .into_iter()
        .map(|definition| CandidateSpec {
            definition,
            shape_args: shape_values.clone(),
            elements: element_bindings.clone(),
            // EntryDomain is exactly the root contract's precondition. Once
            // invocation validates that domain, the sealed portable contract
            // is universally applicable. Alternatives retain their own
            // structural target predicates.
            call_site_proved: definition == source_family.contract,
        })
        .collect();
    let root = instantiate_family(&mut builder, module, family_ordinal, root_candidates, false)?;

    let root_function = builder.families[root.index()]
        .as_ref()
        .and_then(|family| {
            family
                .candidates()
                .iter()
                .find(|candidate| candidate.numerical == NumericalRole::Reference)
        })
        .map(|candidate| candidate.function)
        .unwrap_or_else(|| panic!("checked entry family has no portable reference body"));
    let root_semantic = builder.functions[root_function.index()]
        .as_ref()
        .unwrap_or_else(|| panic!("root function slot was not populated"));

    let (parameters, aliases, domain_terms) = build_schema_parameters(
        &mut builder.arena,
        schema_id,
        root_semantic,
        &shape_values,
        &element_bindings,
    );
    let results = build_schema_results(
        &mut builder.arena,
        contract,
        &shape_values,
        &element_bindings,
        root_semantic,
    );
    let dimension_inference =
        build_dimension_inference_plan(&builder.arena, &dimensions, &parameters)
            .map_err(|message| source_error(module, contract.file, contract.span, message))?;
    let schema = CallSchema::new(
        &builder.arena,
        schema_id,
        dimensions,
        dimension_inference,
        parameters,
        results,
        aliases,
        info.records.clone(),
    );
    let mut terms = domain_terms;
    for (dimension, value) in contract.dimensions.iter().zip(&shape_values) {
        if !dimension.admits_zero {
            let one = builder.arena.int(1);
            terms.push(builder.arena.int_cmp(CmpOp::Ge, *value, one));
        }
    }
    terms.extend(predicate_terms(&mut builder.arena, contract, &shape_values));
    let predicate = builder.arena.all(&terms);
    let totality = builder.arena.side_conditions(AnyExpr::Bool(predicate));
    let predicate = builder.arena.and(predicate, totality);
    let domain = EntryDomain::new(&builder.arena, predicate);

    let families = builder
        .families
        .into_iter()
        .map(|family| family.unwrap_or_else(|| panic!("semantic family slot was not populated")))
        .collect();
    let functions = builder
        .functions
        .into_iter()
        .map(|function| {
            function.unwrap_or_else(|| panic!("semantic function slot was not populated"))
        })
        .collect();
    let subject = std::sync::Arc::new(crate::entry::CheckedProgramSubject::new(
        module.sources.clone(),
        element_bindings.into_iter().collect(),
    ));
    let program = SemanticProgram::new(crate::entry::internals::Program::new(
        program_id, subject, root, families, functions,
    ));
    Ok(LogicalEntry::new(
        info.stable,
        module.semantic_hash,
        schema,
        domain,
        builder.arena,
        program,
    ))
}

/// Build the one deterministic dimension solve plan for an external call.
/// All input axes are observations. In source order, repeatedly choose the
/// first axis expression containing exactly one unresolved dimension and
/// isolate that dimension through exact inverse operations. Other observed
/// axes may stand in for identical subexpressions, which permits deterministic
/// elimination such as observing both `N*G` and `2*N + N*G`.
fn build_dimension_inference_plan(
    arena: &ExprArena,
    dimensions: &[Dimension],
    parameters: &[Parameter],
) -> Result<DimensionInferencePlan, String> {
    let observations = parameters
        .iter()
        .flat_map(|parameter| match &parameter.kind {
            ParameterKind::Tensor { axes, .. } => axes.iter().copied().collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect::<Vec<_>>();
    let dimension_specs = dimensions
        .iter()
        .map(|dimension| {
            (
                dimension.name.as_str(),
                dimension.symbol,
                dimension.admits_zero,
            )
        })
        .collect::<Vec<_>>();
    let observation_nodes = observations
        .iter()
        .copied()
        .map(AnyExpr::Nat)
        .collect::<Vec<_>>();
    let order = super::dimensions::dimension_inference_order(arena, &dimension_specs, &observation_nodes)
        .map_err(|underdetermined| {
            format!(
                "external entry dimensions {} are underdetermined or require a nonlinear/invocation-dependent inversion; every dimension must be uniquely derivable from input tensor extents",
                underdetermined.iter().map(|name| format!("`{name}`")).collect::<Vec<_>>().join(", ")
            )
        })?;
    let steps = order
        .into_iter()
        .map(|(dimension, observation, operations)| {
            let operations = operations
                .into_iter()
                .map(|operation| operation.map(final_known))
                .collect();
            (dimension, observation, operations)
        })
        .collect();

    Ok(DimensionInferencePlan::new(observations, steps))
}

fn final_known(known: super::dimensions::InferenceKnown) -> DimensionInferenceKnown {
    match known {
        super::dimensions::InferenceKnown::Observation(observation) => {
            DimensionInferenceKnown::Observation(observation)
        }
        super::dimensions::InferenceKnown::Expression(AnyExpr::Nat(expression)) => {
            DimensionInferenceKnown::Nat(expression)
        }
        super::dimensions::InferenceKnown::Expression(AnyExpr::Int(expression)) => {
            DimensionInferenceKnown::Int(expression)
        }
        super::dimensions::InferenceKnown::Expression(_) => {
            panic!("dimension inference produced a non-integer known expression")
        }
    }
}

fn validate_elements(
    module: &Module,
    info: &crate::checked::EntryInfo,
    supplied: &ElementBindings,
) -> Result<BTreeMap<String, RepresentationId>, SourceDiagnostic> {
    let error = |message: String| {
        SourceDiagnostic::new(
            &module.sources.files()[0],
            crate::span::Span::default(),
            crate::checked::DiagnosticRule::Type,
            message,
        )
    };
    let expected: BTreeSet<_> = info.element_parameters.iter().cloned().collect();
    let actual: BTreeSet<_> = supplied.iter().map(|(name, _)| name.to_owned()).collect();
    if expected != actual {
        let missing: Vec<_> = expected.difference(&actual).cloned().collect();
        let extra: Vec<_> = actual.difference(&expected).cloned().collect();
        return Err(error(format!(
            "element bindings do not match the entry parameters; missing: {missing:?}; extra: {extra:?}"
        )));
    }
    info.element_domain
        .hold(supplied)
        .map_err(|violation| error(format!("entry `{}`: {violation}", info.name)))?;
    Ok(supplied
        .iter()
        .map(|(name, representation)| (name.to_owned(), representation))
        .collect())
}

fn family_definitions(family: &ir::Family) -> Vec<FunctionId> {
    family
        .bodies
        .iter()
        .chain(&family.lowerings)
        .copied()
        .collect()
}

#[derive(Clone)]
struct CandidateSpec {
    definition: FunctionId,
    shape_args: Vec<IntExpr>,
    elements: BTreeMap<String, RepresentationId>,
    /// Nested calls have already proved their contract precondition in the
    /// caller. Root candidates retain their structural applicability.
    call_site_proved: bool,
}

struct Builder {
    program: ProgramId,
    schema: SchemaId,
    arena: ExprArena,
    families: Vec<Option<Family>>,
    functions: Vec<Option<SemanticFunction>>,
}

impl Builder {
    fn new(program: ProgramId, schema: SchemaId, arena: ExprArena) -> Self {
        Self {
            program,
            schema,
            arena,
            families: Vec::new(),
            functions: Vec::new(),
        }
    }
    fn reserve_family(&mut self) -> FamilyId {
        let id = FamilyId::new(
            self.program,
            u32::try_from(self.families.len()).expect("entry has more than u32::MAX families"),
        );
        self.families.push(None);
        id
    }
    fn reserve_function(&mut self) -> FunctionId {
        let id = FunctionId::new(
            self.program,
            u32::try_from(self.functions.len()).expect("entry has more than u32::MAX functions"),
        );
        self.functions.push(None);
        id
    }
}

fn instantiate_family(
    builder: &mut Builder,
    module: &Module,
    source_family: usize,
    specs: Vec<CandidateSpec>,
    capture_dimensions: bool,
) -> Result<FamilyId, SourceDiagnostic> {
    let id = builder.reserve_family();
    let family = &module.families[source_family];
    let mut candidates = Vec::new();
    let mut reference_assigned = false;
    for spec in specs {
        let definition = &module.definitions[spec.definition.index()];
        let Some(elements) = specialize_elements(definition, &spec.elements) else {
            continue;
        };
        let applicability = if spec.call_site_proved {
            let yes = builder.arena.bool(true);
            TargetPredicate::new(&builder.arena, yes)
                .unwrap_or_else(|_| panic!("constant applicability was rejected"))
        } else {
            let Some(applicability) = applicability(builder, definition, &spec.shape_args) else {
                // A specialized alternative whose predicate depends on a
                // loop/data value cannot participate in target planning.
                // The portable contract remains available; source may guard
                // and call a separately named helper explicitly.
                continue;
            };
            applicability
        };
        let function = instantiate_function(
            builder,
            module,
            spec.definition.index(),
            spec.shape_args,
            elements,
            capture_dimensions,
        )?;
        let kind = match definition.kind {
            ir::DefKind::Body => CandidateKind::Portable,
            ir::DefKind::Lower { target } => CandidateKind::Lowering { backend: target },
        };
        let numerical = if spec.definition == family.contract {
            assert!(
                matches!(definition.kind, ir::DefKind::Body),
                "checked family contract is not a portable body"
            );
            assert!(
                !reference_assigned,
                "family has more than one reference body"
            );
            reference_assigned = true;
            NumericalRole::Reference
        } else {
            NumericalRole::Alternative
        };
        candidates.push(Candidate {
            function,
            kind,
            requires: definition.requires.clone(),
            applicability,
            numerical,
        });
    }
    if candidates.is_empty() {
        return Err(source_error(
            module,
            module.definitions[family.contract.index()].file,
            module.definitions[family.contract.index()].span,
            "no implementation applies to these element bindings",
        ));
    }
    if !reference_assigned {
        return Err(source_error(
            module,
            module.definitions[family.contract.index()].file,
            module.definitions[family.contract.index()].span,
            "no portable reference implementation applies to these element bindings",
        ));
    }
    builder.families[id.index()] = Some(Family::new(family.name.clone(), candidates));
    Ok(id)
}

fn specialize_elements(
    definition: &ir::Definition,
    inherited: &BTreeMap<String, RepresentationId>,
) -> Option<BTreeMap<String, RepresentationId>> {
    let mut out = inherited.clone();
    for (name, element) in &definition.elem_bindings {
        let concrete = match element {
            Elem::Dtype(dtype) => crate::registry::dense(*dtype),
            Elem::Repr(representation) => *representation,
            Elem::Param(parameter) => *out.get(parameter)?,
        };
        if out.get(name).is_some_and(|existing| *existing != concrete) {
            return None;
        }
        out.insert(name.clone(), concrete);
    }
    Some(out)
}

fn applicability(
    builder: &mut Builder,
    definition: &ir::Definition,
    shapes: &[IntExpr],
) -> Option<TargetPredicate> {
    let mut terms = Vec::new();
    for (ordinal, dimension) in definition.dimensions.iter().enumerate() {
        let lower = builder.arena.int(if dimension.admits_zero { 0 } else { 1 });
        terms.push(builder.arena.int_cmp(CmpOp::Ge, shapes[ordinal], lower));
    }
    for conjunct in &definition.predicates {
        if let ir::Predicate::Boolean(predicate) = conjunct.predicate {
            terms.push(transfer_template_bool(
                &mut builder.arena,
                definition,
                shapes,
                predicate,
            ));
            continue;
        }
        let expression = transfer_template_int(
            &mut builder.arena,
            definition,
            shapes,
            conjunct.predicate.expression(),
        );
        let zero = builder.arena.int(0);
        terms.push(match conjunct.predicate {
            ir::Predicate::NonNegative(_) => builder.arena.int_cmp(CmpOp::Ge, expression, zero),
            ir::Predicate::Zero(_) => builder.arena.int_cmp(CmpOp::Eq, expression, zero),
            ir::Predicate::NonZero(_) => builder.arena.int_cmp(CmpOp::Ne, expression, zero),
            ir::Predicate::Boolean(_) => unreachable!("boolean predicate handled above"),
        });
    }
    let predicate = builder.arena.all(&terms);
    TargetPredicate::new(&builder.arena, predicate).ok()
}

fn transfer_template_bool(
    arena: &mut ExprArena,
    definition: &ir::Definition,
    shapes: &[IntExpr],
    expression: BoolExpr,
) -> BoolExpr {
    let mut map = |symbol: SymbolId, _: &mut ExprArena| {
        let ordinal = definition
            .dimensions
            .iter()
            .position(|dimension| dimension.symbol == symbol)
            .expect("template predicate symbol names a dimension");
        AnyExpr::Int(shapes[ordinal])
    };
    xfer::transfer_bool(&definition.arena, expression, arena, &mut map)
}

fn transfer_template_int(
    arena: &mut ExprArena,
    definition: &ir::Definition,
    shapes: &[IntExpr],
    expression: IntExpr,
) -> IntExpr {
    let mut map = |symbol: SymbolId, _: &mut ExprArena| {
        let ordinal = definition
            .dimensions
            .iter()
            .position(|dimension| dimension.symbol == symbol)
            .unwrap_or_else(|| panic!("template expression mentions a non-dimension symbol"));
        AnyExpr::Int(shapes[ordinal])
    };
    xfer::transfer_int(&definition.arena, expression, arena, &mut map)
}

fn source_error(
    module: &Module,
    file: usize,
    span: crate::span::Span,
    message: impl Into<String>,
) -> SourceDiagnostic {
    SourceDiagnostic::new(
        &module.sources.files()[file],
        span,
        crate::checked::DiagnosticRule::Type,
        message.into(),
    )
}

fn build_schema_parameters(
    arena: &mut ExprArena,
    schema: SchemaId,
    function: &SemanticFunction,
    _shapes: &[IntExpr],
    _elements: &BTreeMap<String, RepresentationId>,
) -> (Vec<Parameter>, Vec<AliasRule>, Vec<BoolExpr>) {
    let mut parameters = Vec::new();
    let mut domain = Vec::new();
    for (ordinal, semantic) in function.parameters().iter().enumerate() {
        let FunctionParameterOrigin::Source {
            ordinal: source,
            path,
        } = &semantic.origin
        else {
            panic!("public entry schema contains a captured helper dimension")
        };
        let id = CallSchema::parameter_id(schema, ordinal);
        let ty = function.value(semantic.value).ty.clone();
        let kind = match ty {
            SemanticType::Tensor(tensor) => ParameterKind::Tensor {
                access: match semantic.access {
                    ParameterAccess::Tensor(access) => access,
                    ParameterAccess::Scalar => {
                        panic!("checked tensor parameter has scalar access")
                    }
                },
                representation: tensor.representation,
                axes: tensor.axes,
            },
            SemanticType::Scalar(dtype) => {
                let symbol = arena.call_scalar(
                    ScalarArgument {
                        parameter: id,
                        component: ScalarComponent::Value,
                    },
                    scalar_sort(dtype),
                );
                ParameterKind::Scalar { dtype, symbol }
            }
            SemanticType::Index { bound } => {
                let symbol = arena.call_scalar(
                    ScalarArgument {
                        parameter: id,
                        component: ScalarComponent::Value,
                    },
                    SymbolSort::Nat,
                );
                let value = arena.nat_symbol(symbol);
                domain.push(arena.nat_cmp(CmpOp::Lt, value, bound));
                ParameterKind::Index { bound, symbol }
            }
            SemanticType::Range { bound } => {
                let start = arena.call_scalar(
                    ScalarArgument {
                        parameter: id,
                        component: ScalarComponent::RangeStart,
                    },
                    SymbolSort::Nat,
                );
                let end = arena.call_scalar(
                    ScalarArgument {
                        parameter: id,
                        component: ScalarComponent::RangeEnd,
                    },
                    SymbolSort::Nat,
                );
                let start_value = arena.nat_symbol(start);
                let end_value = arena.nat_symbol(end);
                domain.push(arena.nat_cmp(CmpOp::Ge, end_value, start_value));
                domain.push(arena.nat_cmp(CmpOp::Le, end_value, bound));
                ParameterKind::Range { bound, start, end }
            }
            SemanticType::Integer
            | SemanticType::Tuple(_)
            | SemanticType::Opaque { .. }
            | SemanticType::Void => {
                panic!("unsupported checked entry parameter escaped signature checking")
            }
        };
        parameters.push(Parameter {
            id,
            source: *source,
            path: path.clone(),
            name: semantic.name.clone(),
            kind,
            value: semantic.value,
            binding: semantic.binding,
        });
    }
    // Tensor pairs are disjoint whenever either side is written
    // (`TensorAccess::writer`); pairs neither writes may overlap.
    let mut aliases = Vec::new();
    for left in 0..parameters.len() {
        for right in left + 1..parameters.len() {
            // Each tensor parameter's: whether it is written.
            let written = |parameter: &Parameter| match &parameter.kind {
                ParameterKind::Tensor { access, .. } => Some(access.writer().is_some()),
                _ => None,
            };
            if let (Some(left_written), Some(right_written)) =
                (written(&parameters[left]), written(&parameters[right]))
            {
                aliases.push(if left_written || right_written {
                    AliasRule::Disjoint(parameters[left].id, parameters[right].id)
                } else {
                    AliasRule::MayOverlap(parameters[left].id, parameters[right].id)
                });
            }
        }
    }
    (parameters, aliases, domain)
}

fn scalar_sort(dtype: DType) -> SymbolSort {
    // ABI scalar symbols retain the source word sort. Geometry projects the
    // actual word through IntFromScalar instead of relabeling it as Int/Nat.
    SymbolSort::Scalar(dtype)
}

fn build_schema_results(
    arena: &mut ExprArena,
    definition: &ir::Definition,
    shapes: &[IntExpr],
    elements: &BTreeMap<String, RepresentationId>,
    function: &SemanticFunction,
) -> Vec<ResultLeaf> {
    let declared = super::result_leaves(&definition.result);
    assert_eq!(
        declared.len(),
        function.results().len(),
        "checked result leaf count changed during semantic lowering"
    );
    declared.into_iter().zip(function.results().iter().copied()).map(|((path, ty), value)| {
        let kind = match ty {
            ValueType::Tensor(tensor) => {
                let representation = match &tensor.elem {
                    Elem::Dtype(dtype) => crate::registry::dense(*dtype),
                    Elem::Repr(representation) => *representation,
                    Elem::Param(name) => *elements.get(name).expect("entry result element parameter was not bound"),
                };
                let axes = tensor.axes.iter().map(|axis| {
                    let expression = transfer_template_int(arena, definition, shapes, *axis);
                    arena.nat_from_int(expression)
                }).collect::<Vec<_>>();
                let SemanticType::Tensor(actual) = &function.value(value).ty else {
                    panic!("checked tensor result has a non-tensor semantic producer")
                };
                assert_eq!(actual.representation, representation, "return conversion changed declared representation");
                assert_eq!(actual.axes.len(), axes.len(), "return conversion changed declared rank");
                ResultKind::Tensor { representation, axes }
            }
            ValueType::Scalar(dtype) => {
                assert!(matches!(function.value(value).ty, SemanticType::Scalar(actual) if actual == *dtype), "return conversion changed declared scalar dtype");
                ResultKind::Scalar(*dtype)
            }
            ValueType::Index { bound } => {
                assert!(matches!(function.value(value).ty, SemanticType::Index { .. }), "checked index result has a non-index semantic producer");
                let expression = transfer_template_int(arena, definition, shapes, *bound);
                ResultKind::Index { bound: arena.nat_from_int(expression) }
            }
            ValueType::Range { bound } => {
                assert!(matches!(function.value(value).ty, SemanticType::Range { .. }), "checked range result has a non-range semantic producer");
                let expression = transfer_template_int(arena, definition, shapes, *bound);
                ResultKind::Range { bound: arena.nat_from_int(expression) }
            }
            _ => unreachable!("result leaves contain only public value types"),
        };
        ResultLeaf { path, kind, value }
    }).collect()
}

fn predicate_terms(
    arena: &mut ExprArena,
    definition: &ir::Definition,
    shapes: &[IntExpr],
) -> Vec<BoolExpr> {
    definition
        .predicates
        .iter()
        .map(|conjunct| {
            if let ir::Predicate::Boolean(predicate) = conjunct.predicate {
                return transfer_template_bool(arena, definition, shapes, predicate);
            }
            let expression =
                transfer_template_int(arena, definition, shapes, conjunct.predicate.expression());
            let zero = arena.int(0);
            match conjunct.predicate {
                ir::Predicate::NonNegative(_) => arena.int_cmp(CmpOp::Ge, expression, zero),
                ir::Predicate::Zero(_) => arena.int_cmp(CmpOp::Eq, expression, zero),
                ir::Predicate::NonZero(_) => arena.int_cmp(CmpOp::Ne, expression, zero),
                ir::Predicate::Boolean(_) => unreachable!("boolean predicate handled above"),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Checked-template -> entry-owned semantic program
// ---------------------------------------------------------------------------

fn instantiate_function(
    builder: &mut Builder,
    module: &Module,
    source: usize,
    shapes: Vec<IntExpr>,
    elements: BTreeMap<String, RepresentationId>,
    capture_dimensions: bool,
) -> Result<FunctionId, SourceDiagnostic> {
    let definition = &module.definitions[source];
    let id = builder.reserve_function();
    let source_definition = u64::try_from(source).expect("source definition ordinal exceeds u64");
    let mut lowering = FunctionLowering::new(
        builder,
        module,
        definition,
        source_definition,
        id,
        shapes,
        elements,
        capture_dimensions,
    );
    let function = lowering.lower()?;
    drop(lowering);
    builder.functions[id.index()] = Some(function);
    Ok(id)
}

struct RegionWork {
    kind: RegionKind,
    parameters: Vec<SemanticValueId>,
    results: Vec<SemanticValueId>,
    nodes: Vec<SemanticNode>,
    initialization: Option<crate::initialization::LoopInitialization>,
}

/// An assignment address evaluated once before its RHS. This is transient
/// lowering state, not a second source or semantic representation.
enum PreparedAssignment {
    Local {
        place: super::ownership::LocalPlace,
        ty: SemanticType,
    },
    Tuple {
        targets: Vec<PreparedAssignment>,
        ty: SemanticType,
    },
    Element {
        root: super::ownership::LocalPlace,
        // A tensor value is a captured descriptor of shared backing, not a
        // snapshot of its contents. RHS calls/atomics mutate that same backing.
        base: SemanticValueId,
        inputs: Vec<SemanticValueId>,
        slice_axes: Vec<SliceAxis>,
        participants: Option<ParticipantDomain>,
        ty: SemanticType,
    },
}

impl PreparedAssignment {
    fn ty(&self) -> &SemanticType {
        match self {
            Self::Local { ty, .. } | Self::Tuple { ty, .. } | Self::Element { ty, .. } => ty,
        }
    }
}

struct FunctionLowering<'a, 'm> {
    builder: &'a mut Builder,
    module: &'m Module,
    definition: &'m ir::Definition,
    source_definition: u64,
    id: FunctionId,
    shapes: Vec<IntExpr>,
    capture_dimensions: bool,
    elements: BTreeMap<String, RepresentationId>,
    values: Vec<ValueInfo>,
    regions: Vec<Option<RegionWork>>,
    locals: Vec<Option<SemanticValueId>>,
    /// Evaluated formals remain immutable when their source local is reassigned.
    formals: Vec<SemanticValueId>,
    symbols: HashMap<SymbolId, AnyExpr>,
    runtime_values: HashMap<SemanticValueId, AnyExpr>,
    parameters: Vec<FunctionParameter>,
    parallel_depth: u32,
    parallel_participants: Vec<BinderId>,
    participant_bindings: HashMap<ir::LocalId, BinderId>,
    last_event: HashMap<RegionId, Vec<SemanticEventId>>,
}

impl<'a, 'm> FunctionLowering<'a, 'm> {
    fn new(
        builder: &'a mut Builder,
        module: &'m Module,
        definition: &'m ir::Definition,
        source_definition: u64,
        id: FunctionId,
        shapes: Vec<IntExpr>,
        elements: BTreeMap<String, RepresentationId>,
        capture_dimensions: bool,
    ) -> Self {
        let mut symbols = HashMap::new();
        for (dimension, value) in definition.dimensions.iter().zip(&shapes) {
            symbols.insert(dimension.symbol, AnyExpr::Int(*value));
        }
        Self {
            builder,
            module,
            definition,
            source_definition,
            id,
            shapes,
            capture_dimensions,
            elements,
            values: Vec::new(),
            regions: Vec::new(),
            locals: vec![None; definition.body.locals.len()],
            formals: Vec::new(),
            symbols,
            runtime_values: HashMap::new(),
            parameters: Vec::new(),
            parallel_depth: 0,
            parallel_participants: Vec::new(),
            participant_bindings: HashMap::new(),
            last_event: HashMap::new(),
        }
    }

    fn lower(&mut self) -> Result<SemanticFunction, SourceDiagnostic> {
        let root = self.reserve_region(RegionKind::Root);
        if self.capture_dimensions {
            let dimensions = self.definition.dimensions.clone();
            for (ordinal, dimension) in dimensions.iter().enumerate() {
                let value = self.value(
                    SemanticType::Integer,
                    ValueOrigin::Parameter,
                    self.definition.span,
                );
                self.parameters.push(FunctionParameter {
                    origin: FunctionParameterOrigin::ShapeDimension {
                        ordinal: u32::try_from(ordinal)
                            .expect("function has more than u32::MAX dimensions"),
                    },
                    name: dimension.name.clone(),
                    value,
                    access: ParameterAccess::Scalar,
                    binding: crate::entry::PortBinding::Ordinary,
                });
                let actual = self.runtime_int(value);
                // A propagated private recipe remains an exact value even
                // when this helper also receives a shape ABI parameter.
                let closed = self
                    .builder
                    .arena
                    .compile_int(self.shapes[ordinal])
                    .evaluate(&crate::expr::compiled::InvocationValues::new())
                    .is_ok();
                if !closed {
                    self.shapes[ordinal] = actual;
                    self.symbols.insert(dimension.symbol, actual.into());
                }
            }
        }
        let mut pending_slab_rows: Vec<(usize, u32)> = Vec::new();
        for (source, parameter) in self.definition.params.clone().into_iter().enumerate() {
            let ty = self.semantic_type(&parameter.ty);
            let port_binding = match parameter.binding {
                ir::ParamBinding::Ordinary => crate::entry::PortBinding::Ordinary,
                ir::ParamBinding::Awaited => crate::entry::PortBinding::Awaited,
                ir::ParamBinding::Slab { rows_per_slab } => {
                    if let Some(rows_source) = rows_per_slab {
                        pending_slab_rows.push((self.parameters.len(), rows_source));
                    }
                    crate::entry::PortBinding::Slab {
                        rows_per_slab: None,
                    }
                }
            };
            let value = self.lower_parameter(
                root,
                u32::try_from(source).expect("function has more than u32::MAX parameters"),
                &parameter.name,
                &[],
                ty,
                &parameter.ownership,
                port_binding,
                parameter.span,
            )?;
            self.locals[parameter.local.index()] = Some(value);
            let source_value = self.definition.body.locals[parameter.local.index()]
                .value
                .clone();
            self.bind_source_product(root, &source_value, value, parameter.span);
        }
        for (param_idx, rows_source) in pending_slab_rows {
            let rows_leaf_ordinal = self
                .parameters
                .iter()
                .position(|p| {
                    matches!(
                        &p.origin,
                        FunctionParameterOrigin::Source { ordinal, path }
                            if *ordinal == rows_source && path.is_empty()
                    )
                })
                .expect("checked slab rows parameter must lower to a top-level leaf parameter");
            let rows_param_id = CallSchema::parameter_id(self.builder.schema, rows_leaf_ordinal);
            self.parameters[param_idx].binding = crate::entry::PortBinding::Slab {
                rows_per_slab: Some(rows_param_id),
            };
        }
        self.formals = self
            .parameters
            .iter()
            .map(|parameter| parameter.value)
            .collect();
        let definition = self.definition;
        let body = &definition.body;
        self.lower_block(root, &body.root)?;
        let mut results = Vec::new();
        for value in &body.result {
            let value = self.lower_expr(root, value)?;
            self.flatten_value(root, value, &mut results);
        }
        let declared = super::result_leaves(&self.definition.result)
            .into_iter()
            .map(|(_, ty)| ty.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            results.len(),
            declared.len(),
            "checked return changed its declared leaf count"
        );
        let results = results
            .into_iter()
            .zip(declared)
            .map(|(value, ty)| {
                let expected = self.semantic_type(&ty);
                self.install_value(root, value, &expected, self.values[value.index()].span)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let regions = std::mem::take(&mut self.regions)
            .into_iter()
            .map(|region| {
                let region =
                    region.unwrap_or_else(|| panic!("semantic region slot was not populated"));
                Region::new(
                    region.kind,
                    region.parameters,
                    region.results,
                    region.nodes,
                    region.initialization,
                )
            })
            .collect();
        let parameters = std::mem::take(&mut self.parameters);
        let leaves = parameters
            .iter()
            .enumerate()
            .filter_map(|(ordinal, p)| {
                let FunctionParameterOrigin::Source {
                    ordinal: source,
                    path,
                } = &p.origin
                else {
                    return None;
                };
                Some((
                    *source as usize,
                    path.iter().map(|p| *p as usize).collect(),
                    ordinal,
                ))
            })
            .collect::<Vec<_>>();
        // A shape dimension is a semantic parameter too: the contract's
        // dimension symbol is that parameter's value, so an application binds
        // it from the call's actual dimension argument like any integer.
        let dimensions = parameters
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p.origin, FunctionParameterOrigin::ShapeDimension { .. }))
            .map(|(ordinal, p)| {
                let value = self.runtime_int(p.value);
                let crate::expr::NodeView::Symbol(symbol) =
                    self.builder.arena.view(AnyExpr::Int(value))
                else {
                    unreachable!("a shape dimension parameter is its runtime value")
                };
                (symbol, ordinal)
            })
            .collect::<Vec<_>>();
        let symbols = &self.symbols;
        let mut initialization = self.definition.initialization.remap(
            &self.definition.arena,
            &mut self.builder.arena,
            &leaves,
            &mut |symbol, _| {
                *symbols
                    .get(&symbol)
                    .expect("closed initialization symbol is a shape or formal parameter")
            },
        );
        for (symbol, ordinal) in dimensions {
            initialization.bind_integer_parameter(symbol, ordinal);
        }
        let values = std::mem::take(&mut self.values);
        Ok(SemanticFunction::new(
            crate::entry::internals::Function::new(
                self.id,
                self.definition.stable,
                self.source_definition,
                self.definition.name.clone(),
                self.definition.span,
                parameters,
                results,
                root,
                regions,
                values,
                initialization,
            ),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_parameter(
        &mut self,
        root: RegionId,
        source: u32,
        name: &str,
        path: &[u32],
        ty: SemanticType,
        ownership: &ir::Ownership,
        binding: crate::entry::PortBinding,
        span: crate::span::Span,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        if let SemanticType::Tuple(items) = &ty {
            let mut inputs = Vec::with_capacity(items.len());
            for (ordinal, item) in items.iter().cloned().enumerate() {
                let mut child = path.to_vec();
                child.push(u32::try_from(ordinal).expect("tuple has more than u32::MAX items"));
                let ir::Ownership::Tuple(parts) = ownership else {
                    panic!("checked tuple parameter lost ownership")
                };
                inputs.push(self.lower_parameter(
                    root,
                    source,
                    name,
                    &child,
                    item,
                    &parts[ordinal],
                    binding,
                    span,
                )?);
            }
            return Ok(self.emit(root, NodeKind::TuplePack, inputs, vec![ty], span)[0]);
        }
        let leaf_access = match ownership {
            ir::Ownership::Owned => ParameterAccess::Tensor(TensorAccess::Owned),
            ir::Ownership::Shared => ParameterAccess::Tensor(TensorAccess::Shared),
            ir::Ownership::Exclusive => ParameterAccess::Tensor(TensorAccess::Mutable),
            ir::Ownership::Host { write } => {
                ParameterAccess::Tensor(TensorAccess::Host { write: *write })
            }
            ir::Ownership::Value => ParameterAccess::Scalar,
            ir::Ownership::Tuple(_) => panic!("non-tuple parameter has tuple ownership"),
        };
        let mut ty = ty;
        if let SemanticType::Tensor(tensor) = &mut ty {
            let ParameterAccess::Tensor(access) = leaf_access else {
                panic!("checked tensor parameter has scalar access");
            };
            if access == TensorAccess::Mutable
                && !crate::registry::record_writable(tensor.representation)
            {
                return Err(SourceDiagnostic::new(
                    &self.module.sources.files()[self.definition.file],
                    span,
                    crate::checked::DiagnosticRule::Type,
                    format!(
                        "representation `{}` is decode-only and cannot bind a mutable tensor parameter",
                        crate::registry::representation_info(tensor.representation).name
                    ),
                ));
            }
            tensor.storage = TensorStorage::Parameter(access);
        }
        let value = self.value(ty, ValueOrigin::Parameter, span);
        let mut leaf_name = name.to_owned();
        for ordinal in path {
            leaf_name.push('_');
            leaf_name.push_str(&ordinal.to_string());
        }
        self.parameters.push(FunctionParameter {
            origin: FunctionParameterOrigin::Source {
                ordinal: source,
                path: path.to_vec(),
            },
            name: leaf_name,
            value,
            access: leaf_access,
            binding,
        });
        Ok(value)
    }

    fn reserve_region(&mut self, kind: RegionKind) -> RegionId {
        let id = RegionId::new(
            self.id,
            u32::try_from(self.regions.len()).expect("function has more than u32::MAX regions"),
        );
        self.regions.push(Some(RegionWork {
            kind,
            parameters: Vec::new(),
            results: Vec::new(),
            nodes: Vec::new(),
            initialization: None,
        }));
        id
    }

    fn value(
        &mut self,
        ty: SemanticType,
        origin: ValueOrigin,
        span: crate::span::Span,
    ) -> SemanticValueId {
        let id = SemanticValueId::new(
            self.id,
            u32::try_from(self.values.len()).expect("function has more than u32::MAX values"),
        );
        self.values.push(ValueInfo { ty, origin, span });
        id
    }

    fn region_parameter(
        &mut self,
        region: RegionId,
        ty: SemanticType,
        span: crate::span::Span,
    ) -> SemanticValueId {
        let value = self.value(ty, ValueOrigin::RegionParameter(region), span);
        self.region_mut(region).parameters.push(value);
        value
    }

    fn region_mut(&mut self, id: RegionId) -> &mut RegionWork {
        assert_eq!(
            id.function(),
            self.id,
            "region belongs to another semantic function"
        );
        self.regions[id.index()]
            .as_mut()
            .unwrap_or_else(|| panic!("semantic region slot is absent"))
    }

    fn emit(
        &mut self,
        region: RegionId,
        kind: NodeKind,
        inputs: Vec<SemanticValueId>,
        output_types: Vec<SemanticType>,
        span: crate::span::Span,
    ) -> Vec<SemanticValueId> {
        let ordinal = self.region_mut(region).nodes.len();
        let node = NodeId::new(
            region,
            u32::try_from(ordinal).expect("region has more than u32::MAX nodes"),
        );
        let outputs = output_types
            .into_iter()
            .map(|ty| self.value(ty, ValueOrigin::Node(node), span))
            .collect::<Vec<_>>();
        let events = self.semantic_events(node, &kind, &inputs, &outputs);
        self.region_mut(region).nodes.push(SemanticNode::new(
            kind,
            inputs,
            outputs.clone(),
            events,
            span,
        ));
        outputs
    }

    fn participant_domain(&self) -> ParticipantDomain {
        if self.parallel_participants.is_empty() {
            ParticipantDomain::Single
        } else {
            ParticipantDomain::Parallel(self.parallel_participants.clone().into_boxed_slice())
        }
    }

    fn tensor_representation(&self, value: SemanticValueId) -> Option<RepresentationId> {
        match &self.values[value.index()].ty {
            SemanticType::Tensor(tensor) => Some(tensor.representation),
            _ => None,
        }
    }

    fn semantic_events(
        &mut self,
        node: NodeId,
        kind: &NodeKind,
        inputs: &[SemanticValueId],
        outputs: &[SemanticValueId],
    ) -> Vec<SemanticEvent> {
        let participants = self.participant_domain();
        let mut specs = Vec::new();
        let mut may_fail = match kind {
            NodeKind::Check { .. } => true,
            NodeKind::Primitive(primitive) | NodeKind::Elementwise(primitive) => {
                matches!(
                    primitive,
                    PrimitiveId::Binary(
                        crate::syntax::ast::BinaryOp::Div | crate::syntax::ast::BinaryOp::Rem
                    )
                ) && outputs
                    .iter()
                    .any(|id| matches!(self.values[id.index()].ty, SemanticType::Integer))
                    || semantic_scalar_recipe(
                        primitive,
                        inputs.iter().map(|id| &self.values[id.index()].ty),
                    )
                    .is_some_and(|recipe| !recipe.failures().is_empty())
            }
            _ => false,
        };
        match kind {
            NodeKind::Atomic { op, capability } => {
                let place = *inputs
                    .first()
                    .unwrap_or_else(|| panic!("checked atomic has no write place"));
                let representation = self
                    .tensor_representation(place)
                    .unwrap_or_else(|| panic!("checked atomic place is not a tensor"));
                let dtype = crate::registry::representation_info(representation).decoded;
                let outcome = match op {
                    crate::intrinsics::AtomicOp::Add
                        if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) =>
                    {
                        AssociationOutcome::Reassociated { accumulator: dtype }
                    }
                    crate::intrinsics::AtomicOp::Add
                    | crate::intrinsics::AtomicOp::Max
                    | crate::intrinsics::AtomicOp::Min
                    | crate::intrinsics::AtomicOp::LoadAcquireU64
                    | crate::intrinsics::AtomicOp::StoreReleaseU64
                    | crate::intrinsics::AtomicOp::AwaitSlot => AssociationOutcome::Exact,
                };
                assert_eq!(capability.place(), place);
                assert_eq!(capability.outcome(), outcome);
                let id = SemanticEventId::new(node, 0);
                let event = SemanticEvent::checked(
                    id,
                    Some(place),
                    capability.indices().to_vec(),
                    SemanticEventKind::AtomicRmw {
                        op: *op,
                        capability: capability.clone(),
                    },
                    Some(representation),
                    capability.participants().clone(),
                    self.last_event
                        .get(&node.region())
                        .cloned()
                        .unwrap_or_default(),
                    VisibilityScope::Command,
                    match outcome {
                        AssociationOutcome::Exact => NumericalOutcome::Deterministic,
                        outcome => NumericalOutcome::AllowedAssociation(outcome),
                    },
                );
                self.last_event.insert(node.region(), vec![id]);
                let mut events = vec![event];
                if matches!(
                    op,
                    crate::intrinsics::AtomicOp::LoadAcquireU64
                        | crate::intrinsics::AtomicOp::StoreReleaseU64
                        | crate::intrinsics::AtomicOp::AwaitSlot
                ) {
                    let fail_id = SemanticEventId::new(node, 1);
                    events.push(SemanticEvent::checked(
                        fail_id,
                        None,
                        Vec::new(),
                        SemanticEventKind::MayFail,
                        None,
                        capability.participants().clone(),
                        vec![id],
                        VisibilityScope::Participant,
                        NumericalOutcome::Deterministic,
                    ));
                    self.last_event.insert(node.region(), vec![fail_id]);
                }
                return events;
            }
            NodeKind::If { then, otherwise } => {
                // Child operations own their events. Control nodes never
                // duplicate those events as a second semantic authority.
                let mut terminal = self.last_event.get(then).cloned().unwrap_or_default();
                for event in self.last_event.get(otherwise).into_iter().flatten() {
                    if !terminal.contains(event) {
                        terminal.push(*event);
                    }
                }
                self.last_event.insert(node.region(), terminal);
            }
            NodeKind::Loop { body, .. } => {
                // Include the pre-loop predecessor for the zero-visit path
                // and the body terminal for every nonempty execution.
                let mut terminal = self
                    .last_event
                    .get(&node.region())
                    .cloned()
                    .unwrap_or_default();
                for event in self.last_event.get(body).into_iter().flatten() {
                    if !terminal.contains(event) {
                        terminal.push(*event);
                    }
                }
                self.last_event.insert(node.region(), terminal);
            }
            NodeKind::Alloc | NodeKind::Fill { .. } => {
                for output in outputs {
                    if let Some(representation) = self.tensor_representation(*output) {
                        specs.push((
                            Some(*output),
                            SemanticEventKind::Write(None),
                            Some(representation),
                            VisibilityScope::Participant,
                            NumericalOutcome::Deterministic,
                        ));
                    }
                }
            }
            NodeKind::Primitive(_)
            | NodeKind::View(_)
            | NodeKind::Check { .. }
            | NodeKind::TuplePack
            | NodeKind::TupleGet { .. }
            | NodeKind::Extent { .. } => {}
            NodeKind::Intrinsic(intrinsic) => {
                let signature = crate::registry::intrinsic_signature(*intrinsic);
                let reads =
                    signature
                        .arguments
                        .iter()
                        .enumerate()
                        .filter_map(|(ordinal, argument)| {
                            matches!(
                                argument.category,
                                crate::registry::OperandCategory::Readable { .. }
                                    | crate::registry::OperandCategory::Writable { .. }
                            )
                            .then_some(inputs[ordinal])
                        });
                let writes = signature.effects.writes.iter().map(|ordinal| {
                    inputs[usize::try_from(*ordinal).expect("intrinsic write index exceeds usize")]
                });
                Self::push_access_specs(self, &mut specs, reads, writes);
                Self::push_owned_output_specs(self, &mut specs, outputs);
            }
            NodeKind::Elementwise(_) => {
                let reads = inputs
                    .iter()
                    .copied()
                    .filter(|value| self.tensor_representation(*value).is_some())
                    .collect::<Vec<_>>();
                Self::push_access_specs(self, &mut specs, reads, std::iter::empty());
            }
            NodeKind::Reduce { .. } | NodeKind::ElementRead => {
                Self::push_access_specs(
                    self,
                    &mut specs,
                    inputs.first().copied(),
                    std::iter::empty(),
                );
            }
            NodeKind::Call { family } => {
                let reference = self.builder.families[family.index()]
                    .as_ref()
                    .and_then(|family| {
                        family
                            .candidates()
                            .iter()
                            .find(|candidate| candidate.numerical == NumericalRole::Reference)
                    })
                    .map(|candidate| candidate.function)
                    .unwrap_or_else(|| panic!("checked call family has no reference function"));
                let function = self.builder.functions[reference.index()]
                    .as_ref()
                    .unwrap_or_else(|| panic!("checked call reference function is absent"));
                may_fail = function.has_failure_events();
                let reads = function
                    .parameters()
                    .iter()
                    .zip(inputs)
                    .filter_map(|(parameter, input)| {
                        matches!(
                            parameter.access,
                            ParameterAccess::Tensor(
                                TensorAccess::Shared
                                    | TensorAccess::Owned
                                    | TensorAccess::Mutable
                            )
                        )
                        .then_some(*input)
                    })
                    .collect::<Vec<_>>();
                let writes = function
                    .parameters()
                    .iter()
                    .zip(inputs)
                    .filter_map(|(parameter, input)| {
                        (parameter.access == ParameterAccess::Tensor(TensorAccess::Mutable))
                            .then_some(*input)
                    })
                    .collect::<Vec<_>>();
                Self::push_access_specs(self, &mut specs, reads, writes);
                Self::push_owned_output_specs(self, &mut specs, outputs);
            }
            NodeKind::Copy | NodeKind::RepresentationConvert { .. } => {
                Self::push_access_specs(
                    self,
                    &mut specs,
                    inputs.first().copied(),
                    std::iter::empty(),
                );
                Self::push_owned_output_specs(self, &mut specs, outputs);
            }
            NodeKind::ElementWrite { authority } => {
                let place = *inputs
                    .first()
                    .unwrap_or_else(|| panic!("checked element write has no place"));
                Self::push_access_specs(self, &mut specs, [place], std::iter::empty());
                let representation = self
                    .tensor_representation(place)
                    .unwrap_or_else(|| panic!("checked element write place is not a tensor"));
                if let Some(authority) = authority {
                    assert_eq!(
                        &participants,
                        authority.participants(),
                        "checked write authority participant domain changed during monomorphization"
                    );
                }
                specs.push((
                    Some(place),
                    SemanticEventKind::Write(authority.clone()),
                    Some(representation),
                    VisibilityScope::Participant,
                    NumericalOutcome::Deterministic,
                ));
            }
            NodeKind::Store { authority } => {
                let destination = *inputs
                    .first()
                    .unwrap_or_else(|| panic!("checked store has no destination"));
                let source = *inputs
                    .get(1)
                    .unwrap_or_else(|| panic!("checked store has no source"));
                Self::push_access_specs(
                    self,
                    &mut specs,
                    [destination, source],
                    std::iter::empty(),
                );
                let representation = self
                    .tensor_representation(destination)
                    .unwrap_or_else(|| panic!("checked store destination is not a tensor"));
                if let Some(authority) = authority {
                    assert_eq!(
                        &participants,
                        authority.participants(),
                        "checked store authority participant domain changed during monomorphization"
                    );
                }
                specs.push((
                    Some(destination),
                    SemanticEventKind::Write(authority.clone()),
                    Some(representation),
                    VisibilityScope::Participant,
                    NumericalOutcome::Deterministic,
                ));
            }
        }
        if may_fail {
            specs.push((
                None,
                SemanticEventKind::MayFail,
                None,
                VisibilityScope::Participant,
                NumericalOutcome::Deterministic,
            ));
        }
        let mut prior = self
            .last_event
            .get(&node.region())
            .cloned()
            .unwrap_or_default();
        let mut events = Vec::with_capacity(specs.len());
        let location_indices = match kind {
            NodeKind::ElementRead => inputs[1..].to_vec(),
            NodeKind::ElementWrite { .. } => inputs[1..inputs.len() - 1].to_vec(),
            _ => Vec::new(),
        };
        for (ordinal, (place, access, representation, visibility, numerical)) in
            specs.into_iter().enumerate()
        {
            let id = SemanticEventId::new(
                node,
                u32::try_from(ordinal).expect("node has more than u32::MAX semantic events"),
            );
            let dependencies = prior.clone();
            events.push(SemanticEvent::checked(
                id,
                place,
                location_indices.clone(),
                access,
                representation,
                participants.clone(),
                dependencies,
                visibility,
                numerical,
            ));
            prior = vec![id];
        }
        if !events.is_empty() {
            self.last_event.insert(node.region(), prior);
        }
        events
    }

    fn push_access_specs(
        &mut self,
        specs: &mut Vec<(
            Option<SemanticValueId>,
            SemanticEventKind,
            Option<RepresentationId>,
            VisibilityScope,
            NumericalOutcome,
        )>,
        reads: impl IntoIterator<Item = SemanticValueId>,
        writes: impl IntoIterator<Item = SemanticValueId>,
    ) {
        for place in reads {
            if let Some(representation) = self.tensor_representation(place) {
                specs.push((
                    Some(place),
                    SemanticEventKind::Read,
                    Some(representation),
                    VisibilityScope::Participant,
                    NumericalOutcome::Deterministic,
                ));
            }
        }
        for place in writes {
            let representation = self
                .tensor_representation(place)
                .unwrap_or_else(|| panic!("checked write place is not a tensor"));
            specs.push((
                Some(place),
                SemanticEventKind::Write(None),
                Some(representation),
                VisibilityScope::Participant,
                NumericalOutcome::Deterministic,
            ));
        }
    }

    fn push_owned_output_specs(
        &self,
        specs: &mut Vec<(
            Option<SemanticValueId>,
            SemanticEventKind,
            Option<RepresentationId>,
            VisibilityScope,
            NumericalOutcome,
        )>,
        outputs: &[SemanticValueId],
    ) {
        for output in outputs {
            if let Some(representation) = self.tensor_representation(*output) {
                specs.push((
                    Some(*output),
                    SemanticEventKind::Write(None),
                    Some(representation),
                    VisibilityScope::Participant,
                    NumericalOutcome::Deterministic,
                ));
            }
        }
    }

    fn semantic_type(&mut self, ty: &ValueType) -> SemanticType {
        match ty {
            ValueType::Scalar(dtype) => SemanticType::Scalar(*dtype),
            ValueType::Integer => SemanticType::Integer,
            ValueType::Index { bound } => {
                let bound = self.transfer_int(*bound);
                SemanticType::Index {
                    bound: self.builder.arena.nat_from_int(bound),
                }
            }
            ValueType::Range { bound } => {
                let bound = self.transfer_int(*bound);
                SemanticType::Range {
                    bound: self.builder.arena.nat_from_int(bound),
                }
            }
            ValueType::Tensor(tensor) => {
                let representation = self.resolve_elem(&tensor.elem);
                let axes = tensor
                    .axes
                    .iter()
                    .map(|axis| {
                        let axis = self.transfer_int(*axis);
                        self.builder.arena.nat_from_int(axis)
                    })
                    .collect();
                SemanticType::Tensor(TensorSemantics {
                    representation,
                    axes,
                    storage: TensorStorage::Computed,
                })
            }
            ValueType::Tuple(items) => {
                SemanticType::Tuple(items.iter().map(|item| self.semantic_type(item)).collect())
            }
            ValueType::Opaque { capability, name } => SemanticType::Opaque {
                capability: *capability,
                name,
            },
            ValueType::Void => SemanticType::Void,
        }
    }

    fn resolve_elem(&self, elem: &Elem) -> RepresentationId {
        match elem {
            Elem::Dtype(dtype) => crate::registry::dense(*dtype),
            Elem::Repr(representation) => *representation,
            Elem::Param(name) => *self.elements.get(name).unwrap_or_else(|| {
                panic!(
                    "unbound element parameter `{name}` while monomorphizing `{}`",
                    self.definition.name
                )
            }),
        }
    }

    fn transfer_int(&mut self, expression: IntExpr) -> IntExpr {
        let symbols = &self.symbols;
        let mut map = |symbol: SymbolId, _: &mut ExprArena| {
            *symbols
                .get(&symbol)
                .unwrap_or_else(|| panic!("checked expression contains an unbound body symbol"))
        };
        let transferred = xfer::transfer_int(
            &self.definition.arena,
            expression,
            &mut self.builder.arena,
            &mut map,
        );
        for symbol in self.builder.arena.free_symbols(transferred.into()) {
            if let crate::expr::SymbolKind::RuntimeValue(value) =
                self.builder.arena.symbol_kind(symbol)
            {
                assert_eq!(
                    value.function(),
                    self.id,
                    "semantic expression captured a runtime value from another function"
                );
            }
        }
        transferred
    }

    fn runtime_int(&mut self, value: SemanticValueId) -> IntExpr {
        // A constant word is its own mathematical value; it is never
        // observed at run time, so it names no runtime symbol.
        if let Some(constant) = self.constant_word(value) {
            return self.builder.arena.int_exact(constant);
        }
        if let Some(expression) = self.runtime_values.get(&value).copied() {
            return match expression {
                AnyExpr::Int(expression) => expression,
                AnyExpr::Scalar(expression) => {
                    self.builder.arena.int_from_scalar_value(expression)
                }
                _ => panic!("a typed non-integral source result cannot become a quantity"),
            };
        }
        if let SemanticType::Scalar(dtype @ (DType::I32 | DType::U32 | DType::U64)) =
            self.values[value.index()].ty
        {
            // Observe the already evaluated word, including its wrapping and
            // signed interpretation, rather than replaying its arithmetic.
            let (_, scalar) = self.builder.arena.runtime_scalar_value(value, dtype);
            self.runtime_values.insert(value, AnyExpr::Scalar(scalar));
            return self.builder.arena.int_from_scalar_value(scalar);
        }
        let (_, expression) = self.builder.arena.runtime_value(value);
        self.runtime_values.insert(value, expression.into());
        expression
    }

    /// The value of a word produced by a `Constant` primitive.
    fn constant_word(&self, value: SemanticValueId) -> Option<crate::expr::BigInt> {
        let ValueOrigin::Node(node) = self.values[value.index()].origin else {
            return None;
        };
        let work = self.regions[node.region().index()].as_ref()?;
        let SemanticNodeView::Primitive {
            primitive: PrimitiveId::Constant(constant),
            ..
        } = work.nodes[node.ordinal()].view()
        else {
            return None;
        };
        match *constant {
            ReferenceScalar::I32(constant) => Some(constant.into()),
            ReferenceScalar::U32(constant) => Some(constant.into()),
            ReferenceScalar::U64(constant) => Some(constant.into()),
            _ => None,
        }
    }

    /// Publish this source occurrence's actual result, preserving its checked
    /// interpretation. The symbolic recipe does not execute a second time.
    fn bind_source_value(&mut self, symbol: SymbolId, value: SemanticValueId) {
        let expression = match self.definition.arena.symbol_sort(symbol) {
            crate::expr::SymbolSort::Int | crate::expr::SymbolSort::Nat => {
                AnyExpr::Int(self.runtime_int(value))
            }
            crate::expr::SymbolSort::Scalar(dtype) => {
                assert!(
                    matches!(self.values[value.index()].ty, SemanticType::Scalar(actual) if actual == dtype),
                    "source scalar publication changed its checked dtype"
                );
                if let Some(expression) = self.runtime_values.get(&value) {
                    let AnyExpr::Scalar(_) = expression else {
                        panic!("a source scalar publication changed its interpretation")
                    };
                    *expression
                } else {
                    let (_, scalar) = self.builder.arena.runtime_scalar_value(value, dtype);
                    let expression = AnyExpr::Scalar(scalar);
                    self.runtime_values.insert(value, expression);
                    expression
                }
            }
        };
        self.symbols.insert(symbol, expression);
    }

    fn bind_source_product(
        &mut self,
        region: RegionId,
        source: &ir::SourceValue,
        value: SemanticValueId,
        span: crate::span::Span,
    ) {
        for (path, symbol) in source.leaf_bindings() {
            let mut current = value;
            for projection in path {
                let (kind, ty) = match projection {
                    ir::SourceProjection::Tuple(index) => {
                        let SemanticType::Tuple(parts) = &self.values[current.index()].ty else {
                            panic!("source publication lost its checked tuple path")
                        };
                        (
                            NodeKind::TupleGet {
                                index: u32::try_from(index).expect("tuple path exceeds u32::MAX"),
                            },
                            parts[index].clone(),
                        )
                    }
                    ir::SourceProjection::RangeStart | ir::SourceProjection::RangeEnd => {
                        assert!(matches!(
                            self.values[current.index()].ty,
                            SemanticType::Range { .. }
                        ));
                        (
                            NodeKind::Primitive(
                                if matches!(projection, ir::SourceProjection::RangeStart) {
                                    PrimitiveId::RangeStart
                                } else {
                                    PrimitiveId::RangeEnd
                                },
                            ),
                            SemanticType::Integer,
                        )
                    }
                };
                current = self.emit(region, kind, vec![current], vec![ty], span)[0];
            }
            self.bind_source_value(symbol, current);
        }
        // A published word whose exact meaning is an opaque source quantity
        // (a data read) denotes that quantity: checked types may state it.
        if let ir::SourceValue::Scalar(ir::SourceScalar::Word { meaning, .. }) = source {
            if let NodeView::Symbol(quantity) = self.definition.arena.view(AnyExpr::Int(*meaning)) {
                if !self.symbols.contains_key(&quantity) {
                    self.bind_source_value(quantity, value);
                }
            }
        }
    }

    /// A1 §2.3.6 (1): the element read of a tensor yields its representation's
    /// decoded dtype. Where the checked value is another dtype (an element
    /// parameter reads as `f32`), one exact `Cast` to it follows, and that
    /// cast's value is what the checked expression denotes.
    fn element_read(
        &mut self,
        region: RegionId,
        kind: NodeKind,
        inputs: Vec<SemanticValueId>,
        checked: SemanticType,
        span: crate::span::Span,
    ) -> SemanticValueId {
        let representation = self
            .tensor_representation(inputs[0])
            .unwrap_or_else(|| panic!("checked element read base is not a tensor"));
        let decoded =
            SemanticType::Scalar(crate::registry::representation_info(representation).decoded);
        let read = self.emit(region, kind, inputs, vec![decoded.clone()], span)[0];
        if decoded == checked {
            return read;
        }
        let SemanticType::Scalar(dtype) = checked else {
            panic!("checked element read is not a scalar")
        };
        self.emit(
            region,
            NodeKind::Primitive(PrimitiveId::Cast(dtype)),
            vec![read],
            vec![checked],
            span,
        )[0]
    }

    /// Install an already evaluated value at a source-owned destination.
    /// Generic elements have been resolved here, so the operation either has
    /// its concrete source meaning or receives a source specialization error.
    fn install_value(
        &mut self,
        region: RegionId,
        value: SemanticValueId,
        expected: &SemanticType,
        span: crate::span::Span,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        let actual = self.values[value.index()].ty.clone();
        if &actual == expected {
            return Ok(value);
        }
        let module = self.module;
        let file = self.definition.file;
        let unsupported = || {
            source_error(
                module,
                file,
                span,
                "this element binding has no defined source installation conversion",
            )
        };
        match (expected, actual) {
            (SemanticType::Scalar(target), SemanticType::Scalar(source)) if source == *target => {
                Ok(value)
            }
            (SemanticType::Scalar(target), SemanticType::Scalar(source))
                if source.is_float() && target.is_float() =>
            {
                Ok(self.emit(
                    region,
                    NodeKind::Primitive(PrimitiveId::Cast(*target)),
                    vec![value],
                    vec![SemanticType::Scalar(*target)],
                    span,
                )[0])
            }
            (SemanticType::Tensor(target), SemanticType::Tensor(source)) => {
                if source.axes.len() != target.axes.len() {
                    return Err(unsupported());
                }
                if source.representation == target.representation {
                    return Ok(value);
                }
                let source_dtype =
                    match crate::registry::representation_info(source.representation).kind {
                        crate::registry::RepresentationKind::Dense(dtype) => Some(dtype),
                        _ => None,
                    };
                let target_dtype =
                    match crate::registry::representation_info(target.representation).kind {
                        crate::registry::RepresentationKind::Dense(dtype) => Some(dtype),
                        _ => None,
                    };
                match (source_dtype, target_dtype) {
                    (Some(from), Some(to)) if from.is_float() && to.is_float() => Ok(self.emit(
                        region,
                        NodeKind::Elementwise(PrimitiveId::Cast(to)),
                        vec![value],
                        vec![SemanticType::Tensor(TensorSemantics {
                            representation: target.representation,
                            axes: source.axes,
                            storage: TensorStorage::Computed,
                        })],
                        span,
                    )[0]),
                    _ => Err(unsupported()),
                }
            }
            (SemanticType::Tuple(target), SemanticType::Tuple(source))
                if target.len() == source.len() =>
            {
                let mut converted = Vec::with_capacity(target.len());
                for (index, (target, source)) in target.iter().zip(source).enumerate() {
                    let component = self.emit(
                        region,
                        NodeKind::TupleGet {
                            index: index as u32,
                        },
                        vec![value],
                        vec![source],
                        span,
                    )[0];
                    converted.push(self.install_value(region, component, target, span)?);
                }
                Ok(self.emit(
                    region,
                    NodeKind::TuplePack,
                    converted,
                    vec![SemanticType::Tuple(target.clone())],
                    span,
                )[0])
            }
            (SemanticType::Index { .. }, SemanticType::Index { .. })
            | (SemanticType::Range { .. }, SemanticType::Range { .. })
            | (SemanticType::Integer, SemanticType::Integer)
            | (SemanticType::Void, SemanticType::Void) => Ok(value),
            _ => Err(unsupported()),
        }
    }

    fn lower_block(&mut self, region: RegionId, block: &ir::Block) -> Result<(), SourceDiagnostic> {
        for statement in &block.statements {
            self.lower_stmt(region, statement)?;
        }
        Ok(())
    }

    /// The result leaves of one evaluated result value, in canonical order.
    fn flatten_value(
        &mut self,
        region: RegionId,
        value: SemanticValueId,
        output: &mut Vec<SemanticValueId>,
    ) {
        let ty = self.values[value.index()].ty.clone();
        match ty {
            SemanticType::Tuple(items) => {
                for (index, item) in items.into_iter().enumerate() {
                    let projected = self.emit(
                        region,
                        NodeKind::TupleGet {
                            index: u32::try_from(index)
                                .expect("tuple has more than u32::MAX items"),
                        },
                        vec![value],
                        vec![item],
                        self.values[value.index()].span,
                    )[0];
                    self.flatten_value(region, projected, output);
                }
            }
            SemanticType::Void => {}
            _ => output.push(value),
        }
    }

    fn lower_stmt(
        &mut self,
        region: RegionId,
        statement: &ir::Stmt,
    ) -> Result<(), SourceDiagnostic> {
        match statement {
            ir::Stmt::Let {
                pattern,
                value,
                value_bindings,
            } => {
                let span = value.span;
                let value = self.lower_expr(region, value)?;
                self.bind_pattern(region, pattern, value, span)?;
                for (local, source) in value_bindings {
                    self.bind_source_product(region, source, self.local(*local), span);
                }
            }
            ir::Stmt::Assign {
                place,
                value,
                value_bindings,
                authorities,
            } => {
                fn contains_element(place: &ir::Place, region: &ir::Place) -> bool {
                    match place {
                        ir::Place::Local(_) => false,
                        ir::Place::Element { .. } => place == region,
                        ir::Place::Tuple(places) => {
                            places.iter().any(|place| contains_element(place, region))
                        }
                    }
                }
                // The checker issues capabilities only for participants that
                // share the destination storage. A tensor allocated inside a
                // parallel iteration is private to that participant and needs
                // no authority for it, even when the write is nested in loops.
                // Preserve that checked ownership decision instead of inferring
                // sharing from this lowering's parallel nesting depth.
                for (index, authority) in authorities.iter().enumerate() {
                    assert!(
                        contains_element(place, authority.region()),
                        "checked write authority names a different destination"
                    );
                    assert!(
                        !authorities[..index]
                            .iter()
                            .any(|earlier| earlier.region() == authority.region()),
                        "checked write authority is duplicated"
                    );
                }
                let span = value.span;
                let target = self.prepare_assignment(region, place, authorities, span)?;
                let value = self.lower_expr(region, value)?;
                self.assign(region, target, value, span)?;
                for (local, source) in value_bindings {
                    let value = self.local(*local);
                    self.bind_source_product(region, source, value, span);
                }
            }
            ir::Stmt::Evaluate(expression) => {
                self.lower_expr(region, expression)?;
            }
            ir::Stmt::If {
                condition,
                then_body,
                else_body,
                capture_bindings,
                join_bindings,
            } => self.lower_if(
                region,
                condition,
                then_body,
                else_body,
                capture_bindings,
                join_bindings,
            )?,
            ir::Stmt::Loop {
                kind,
                binder,
                start,
                end,
                body,
                value_versions,
                initialization,
                // Loop independence is not yet part of the entry graph.
                separation: _,
            } => self.lower_loop(
                region,
                *kind,
                *binder,
                start,
                end,
                body,
                value_versions,
                initialization,
            )?,
        }
        Ok(())
    }

    fn bind_pattern(
        &mut self,
        region: RegionId,
        pattern: &ir::Pattern,
        value: SemanticValueId,
        span: crate::span::Span,
    ) -> Result<(), SourceDiagnostic> {
        match pattern {
            ir::Pattern::Local(local) => {
                self.locals[local.index()] = Some(value);
            }
            ir::Pattern::Tuple(patterns) => {
                let SemanticType::Tuple(items) = self.values[value.index()].ty.clone() else {
                    panic!("checked tuple pattern received a non-tuple value")
                };
                assert_eq!(
                    patterns.len(),
                    items.len(),
                    "checked tuple pattern arity changed during monomorphization"
                );
                for (index, (pattern, ty)) in patterns.iter().zip(items).enumerate() {
                    let component = self.emit(
                        region,
                        NodeKind::TupleGet {
                            index: u32::try_from(index)
                                .expect("tuple has more than u32::MAX items"),
                        },
                        vec![value],
                        vec![ty],
                        span,
                    )[0];
                    self.bind_pattern(region, pattern, component, span)?;
                }
            }
        }
        Ok(())
    }

    fn local_place(
        &mut self,
        region: RegionId,
        place: &super::ownership::LocalPlace,
        span: crate::span::Span,
    ) -> SemanticValueId {
        let mut value = self.local(place.local);
        for index in &place.path {
            let SemanticType::Tuple(parts) = &self.values[value.index()].ty else {
                panic!("checked local projection is not a tuple")
            };
            let ty = parts[*index].clone();
            value = self.emit(
                region,
                NodeKind::TupleGet {
                    index: *index as u32,
                },
                vec![value],
                vec![ty],
                span,
            )[0];
        }
        value
    }
    fn replace_local_place(
        &mut self,
        region: RegionId,
        place: &super::ownership::LocalPlace,
        value: SemanticValueId,
        span: crate::span::Span,
    ) {
        fn replace(
            builder: &mut FunctionLowering<'_, '_>,
            region: RegionId,
            old: SemanticValueId,
            path: &[usize],
            value: SemanticValueId,
            span: crate::span::Span,
        ) -> SemanticValueId {
            let Some((index, rest)) = path.split_first() else {
                return value;
            };
            let ty = builder.values[old.index()].ty.clone();
            let SemanticType::Tuple(parts) = &ty else {
                panic!("checked local replacement is not a tuple")
            };
            let mut items = Vec::with_capacity(parts.len());
            for (ordinal, part) in parts.iter().enumerate() {
                let current = builder.emit(
                    region,
                    NodeKind::TupleGet {
                        index: ordinal as u32,
                    },
                    vec![old],
                    vec![part.clone()],
                    span,
                )[0];
                items.push(if ordinal == *index {
                    replace(builder, region, current, rest, value, span)
                } else {
                    current
                });
            }
            builder.emit(region, NodeKind::TuplePack, items, vec![ty], span)[0]
        }
        let old = self.local(place.local);
        let updated = replace(self, region, old, &place.path, value, span);
        self.locals[place.local.index()] = Some(updated);
    }

    fn prepare_assignment(
        &mut self,
        region: RegionId,
        place: &ir::Place,
        authorities: &[ir::ExclusiveWriteCapability],
        span: crate::span::Span,
    ) -> Result<PreparedAssignment, SourceDiagnostic> {
        Ok(match place {
            ir::Place::Local(local) => {
                // A local target is an address, not a read or move of its old
                // contents. Inspect its type without emitting TupleGet nodes.
                let mut ty = &self.values[self.local(local.local).index()].ty;
                for index in &local.path {
                    let SemanticType::Tuple(parts) = ty else {
                        panic!("checked local assignment path is not a tuple")
                    };
                    ty = &parts[*index];
                }
                PreparedAssignment::Local {
                    place: local.clone(),
                    ty: ty.clone(),
                }
            }
            ir::Place::Tuple(places) => {
                let mut targets = Vec::with_capacity(places.len());
                for place in places {
                    targets.push(self.prepare_assignment(region, place, authorities, span)?);
                }
                let ty =
                    SemanticType::Tuple(targets.iter().map(|target| target.ty().clone()).collect());
                PreparedAssignment::Tuple { targets, ty }
            }
            ir::Place::Element { root, indices } => {
                let supplied =
                    authorities
                        .iter()
                        .find(|authority| authority.region() == place)
                        .map(|authority| {
                            authority
                                .participants()
                                .iter()
                                .map(|participant| {
                                    *self.participant_bindings.get(participant).unwrap_or_else(|| {
                                    panic!("checked write authority names an inactive participant")
                                })
                                })
                                .collect::<Vec<_>>()
                        });
                let base = self.local_place(region, root, span);
                let semantic_participants = supplied.map(|supplied| {
                    assert!(!supplied.is_empty());
                    assert!(
                        supplied
                            .iter()
                            .all(|participant| self.parallel_participants.contains(participant))
                    );
                    let participants = ParticipantDomain::Parallel(supplied.into_boxed_slice());
                    participants
                });
                if let SemanticType::Tensor(tensor) = &self.values[base.index()].ty {
                    // The selection the representation's store rule takes
                    // (`registry::store_rule`); `assign` checks the value.
                    if let Err(refusal) = crate::registry::store_rule(tensor.representation)
                        .admits(ir::whole_records(indices, tensor.axes.len()))
                    {
                        return Err(SourceDiagnostic::new(
                            &self.module.sources.files()[self.definition.file],
                            span,
                            crate::checked::DiagnosticRule::Type,
                            refusal,
                        ));
                    }
                }
                let mut inputs = vec![base];
                let mut slice_axes = Vec::with_capacity(indices.len());
                let mut selected_axes = Vec::new();
                for (axis, index) in indices.iter().enumerate() {
                    match index {
                        ir::Index::Point {
                            value: point,
                            runtime_check,
                        } => {
                            let point = self.lower_expr(region, point)?;
                            if *runtime_check {
                                self.emit_point_check(region, base, axis, point, span);
                            }
                            inputs.push(point);
                            slice_axes.push(SliceAxis::Point {
                                value: ScalarRef::Value(point),
                                runtime_check: *runtime_check,
                            });
                        }
                        ir::Index::Range {
                            start,
                            end,
                            check_start,
                            check_order,
                            check_end,
                            check_width,
                        } => {
                            let start_value = match start {
                                Some(start) => Some(self.lower_expr(region, start)?),
                                None => None,
                            };
                            let end_value = match end {
                                Some(end) => Some(self.lower_expr(region, end)?),
                                None => None,
                            };
                            self.emit_range_checks(
                                region,
                                base,
                                axis,
                                start_value,
                                end_value,
                                (*check_start, *check_order, *check_end),
                                span,
                            );
                            let lo = start_value
                                .map(|value| self.runtime_int(value))
                                .unwrap_or_else(|| self.builder.arena.int(0));
                            let hi = end_value
                                .map(|value| self.runtime_int(value))
                                .unwrap_or_else(|| {
                                    let SemanticType::Tensor(tensor) =
                                        &self.values[base.index()].ty
                                    else {
                                        panic!("checked assignment base is not a tensor")
                                    };
                                    self.builder.arena.int_from_nat(tensor.axes[axis])
                                });
                            let width = self.builder.arena.int_sub(hi, lo);
                            selected_axes.push(self.builder.arena.nat_from_int(width));
                            if *check_width {
                                let nominal =
                                    super::expr::static_width(&self.definition.arena, start, end)
                                        .expect("checked L24 target omitted its nominal width");
                                self.emit_range_width_check(
                                    region,
                                    base,
                                    axis,
                                    start_value,
                                    end_value,
                                    nominal,
                                    span,
                                );
                            }
                            if let Some(start) = start_value {
                                inputs.push(start);
                            }
                            if let Some(end) = end_value {
                                inputs.push(end);
                            }
                            slice_axes.push(if start_value.is_none() && end_value.is_none() {
                                SliceAxis::Full
                            } else {
                                SliceAxis::Range {
                                    start: start_value.map(ScalarRef::Value),
                                    end: end_value.map(ScalarRef::Value),
                                    check_start: *check_start,
                                    check_order: *check_order,
                                    check_end: *check_end,
                                }
                            });
                        }
                        ir::Index::Full => {
                            let SemanticType::Tensor(tensor) = &self.values[base.index()].ty else {
                                panic!("checked assignment base is not a tensor")
                            };
                            selected_axes.push(tensor.axes[axis]);
                            slice_axes.push(SliceAxis::Full);
                        }
                    }
                }
                let SemanticType::Tensor(tensor) = &self.values[base.index()].ty else {
                    panic!("checked assignment base is not a tensor")
                };
                selected_axes.extend(tensor.axes[indices.len()..].iter().copied());
                let ty = if selected_axes.is_empty() {
                    SemanticType::Scalar(
                        crate::registry::representation_info(tensor.representation).decoded,
                    )
                } else {
                    SemanticType::Tensor(TensorSemantics {
                        representation: tensor.representation,
                        axes: selected_axes,
                        storage: TensorStorage::Computed,
                    })
                };
                PreparedAssignment::Element {
                    root: root.clone(),
                    base,
                    inputs,
                    slice_axes,
                    participants: semantic_participants,
                    ty,
                }
            }
        })
    }

    fn assign(
        &mut self,
        region: RegionId,
        target: PreparedAssignment,
        value: SemanticValueId,
        span: crate::span::Span,
    ) -> Result<(), SourceDiagnostic> {
        match target {
            PreparedAssignment::Local { place, ty } => {
                let value = self.install_value(region, value, &ty, span)?;
                self.replace_local_place(region, &place, value, span);
            }
            PreparedAssignment::Tuple { targets, ty } => {
                // Convert the complete RHS before installing any tuple leaf.
                let value = self.install_value(region, value, &ty, span)?;
                let SemanticType::Tuple(items) = self.values[value.index()].ty.clone() else {
                    panic!("checked tuple assignment received a non-tuple value")
                };
                assert_eq!(
                    targets.len(),
                    items.len(),
                    "checked tuple assignment arity changed"
                );
                for (index, (target, ty)) in targets.into_iter().zip(items).enumerate() {
                    let component = self.emit(
                        region,
                        NodeKind::TupleGet {
                            index: u32::try_from(index)
                                .expect("tuple has more than u32::MAX items"),
                        },
                        vec![value],
                        vec![ty],
                        span,
                    )[0];
                    self.assign(region, target, component, span)?;
                }
            }
            PreparedAssignment::Element {
                root,
                base,
                mut inputs,
                mut slice_axes,
                participants: semantic_participants,
                ty,
            } => {
                // The value the representation's store rule takes
                // (`prepare_assignment` admitted the selection).
                if let SemanticType::Tensor(target) = &ty {
                    let stored = match &self.values[value.index()].ty {
                        SemanticType::Tensor(stored) => Some(stored.representation),
                        _ => None,
                    };
                    if let Err(refusal) =
                        crate::registry::store_rule(target.representation).admits_value(stored)
                    {
                        return Err(SourceDiagnostic::new(
                            &self.module.sources.files()[self.definition.file],
                            span,
                            crate::checked::DiagnosticRule::Type,
                            refusal,
                        ));
                    }
                }
                let stored_value = self.install_value(region, value, &ty, span)?;
                let tensor_store = matches!(
                    self.values[stored_value.index()].ty,
                    SemanticType::Tensor(_)
                );
                let (kind, store_inputs) = if tensor_store {
                    let base_tensor = match &self.values[base.index()].ty {
                        SemanticType::Tensor(tensor) => tensor.clone(),
                        _ => panic!("checked store base is not a tensor"),
                    };
                    slice_axes.extend(
                        (slice_axes.len()..base_tensor.axes.len()).map(|_| SliceAxis::Full),
                    );
                    let transform = ViewTransform::Slice { axes: slice_axes };
                    let stored_tensor = match &self.values[stored_value.index()].ty {
                        SemanticType::Tensor(tensor) => tensor,
                        _ => unreachable!(),
                    };
                    let destination = self.emit(
                        region,
                        NodeKind::View(transform.clone()),
                        inputs,
                        vec![SemanticType::Tensor(TensorSemantics {
                            representation: base_tensor.representation,
                            axes: stored_tensor.axes.clone(),
                            storage: TensorStorage::View { base, transform },
                        })],
                        span,
                    )[0];
                    (
                        NodeKind::Store {
                            authority: semantic_participants.map(|participants| {
                                ExclusiveWriteCapability::checked(
                                    destination,
                                    Vec::new(),
                                    participants,
                                )
                            }),
                        },
                        vec![destination, stored_value],
                    )
                } else {
                    let semantic_indices = inputs[1..].to_vec();
                    inputs.push(stored_value);
                    (
                        NodeKind::ElementWrite {
                            authority: semantic_participants.map(|participants| {
                                ExclusiveWriteCapability::checked(
                                    base,
                                    semantic_indices,
                                    participants,
                                )
                            }),
                        },
                        inputs,
                    )
                };
                let ty = self.values[base.index()].ty.clone();
                let updated = self.emit(region, kind, store_inputs, vec![ty], span)[0];
                self.replace_local_place(region, &root, updated, span);
            }
        }
        Ok(())
    }

    fn local(&self, local: ir::LocalId) -> SemanticValueId {
        self.locals[local.index()]
            .unwrap_or_else(|| panic!("checked local used before semantic definition"))
    }

    fn primitive_kind(&self, primitive: &PrimitiveId, output: &SemanticType) -> NodeKind {
        match primitive {
            PrimitiveId::TuplePack => NodeKind::TuplePack,
            PrimitiveId::TupleGet(index) => NodeKind::TupleGet { index: *index },
            PrimitiveId::TensorAlloc => NodeKind::Alloc,
            PrimitiveId::Fill(value) => NodeKind::Fill { value: *value },
            PrimitiveId::Copy => NodeKind::Copy,
            PrimitiveId::RepresentationConvert(_) => {
                panic!("representation conversion is resolved during entry construction")
            }
            PrimitiveId::Operands => {
                panic!("an operand recipe is resolved to its constant during entry construction")
            }
            PrimitiveId::SliceView { .. } | PrimitiveId::Transpose | PrimitiveId::Reshape => {
                panic!("view primitives require their structural transform")
            }
            PrimitiveId::ElementRead { .. } => NodeKind::ElementRead,
            PrimitiveId::Atomic { .. } => {
                panic!("checked atomic primitive lacks its identity-bound authority")
            }
            PrimitiveId::Reduce {
                op,
                axis,
                unordered,
                ..
            } => NodeKind::Reduce {
                op: *op,
                axis: *axis,
                unordered: *unordered,
            },
            PrimitiveId::Extent { axis } => NodeKind::Extent { axis: *axis },
            PrimitiveId::Constant(_)
            | PrimitiveId::Symbolic(_)
            | PrimitiveId::RangeMake
            | PrimitiveId::RangeStart
            | PrimitiveId::RangeEnd
            | PrimitiveId::Unary(_)
            | PrimitiveId::Binary(_)
            | PrimitiveId::Cast(_)
            | PrimitiveId::QuantizedComponentRead { .. }
            | PrimitiveId::Bitcast(_)
            | PrimitiveId::Math(_)
            | PrimitiveId::Select => {
                if matches!(output, SemanticType::Tensor(_)) {
                    NodeKind::Elementwise(primitive.clone())
                } else {
                    NodeKind::Primitive(primitive.clone())
                }
            }
        }
    }

    fn scalar_constant(
        &mut self,
        region: RegionId,
        value: i64,
        span: crate::span::Span,
    ) -> SemanticValueId {
        self.emit(
            region,
            NodeKind::Primitive(PrimitiveId::Constant(ReferenceScalar::I32(
                i32::try_from(value).expect("source i32 constant exceeds its width"),
            ))),
            Vec::new(),
            vec![SemanticType::Scalar(DType::I32)],
            span,
        )[0]
    }

    fn extent_value(
        &mut self,
        region: RegionId,
        base: SemanticValueId,
        axis: usize,
        span: crate::span::Span,
    ) -> SemanticValueId {
        self.emit(
            region,
            NodeKind::Extent {
                axis: u32::try_from(axis).expect("tensor rank exceeds u32::MAX"),
            },
            vec![base],
            vec![SemanticType::Integer],
            span,
        )[0]
    }

    fn comparison(
        &mut self,
        region: RegionId,
        op: BinaryOp,
        left: SemanticValueId,
        right: SemanticValueId,
        span: crate::span::Span,
    ) -> SemanticValueId {
        // These predicates are generated access/shape checks, not authored
        // word arithmetic. Compare mathematical observations of the actual
        // evaluated endpoints against the actual descriptor extent.
        let mut quantity = |value: SemanticValueId| {
            if matches!(self.values[value.index()].ty, SemanticType::Integer) {
                value
            } else {
                let expression = self.runtime_int(value);
                self.emit(
                    region,
                    NodeKind::Primitive(PrimitiveId::Symbolic(expression)),
                    Vec::new(),
                    vec![SemanticType::Integer],
                    span,
                )[0]
            }
        };
        let left = quantity(left);
        let right = quantity(right);
        self.emit(
            region,
            NodeKind::Primitive(PrimitiveId::Binary(op)),
            vec![left, right],
            vec![SemanticType::Scalar(DType::Bool)],
            span,
        )[0]
    }

    /// An operation check remains a source event even when its predicate is
    /// invocation-known: rejecting earlier would discard preceding effects.
    fn check(
        &mut self,
        region: RegionId,
        condition: SemanticValueId,
        reason: CheckReason,
        span: crate::span::Span,
    ) {
        self.emit(
            region,
            NodeKind::Check { reason },
            vec![condition],
            Vec::new(),
            span,
        );
    }

    /// The region parameter whose storage a tensor value aliases. This
    /// follows only identity-preserving view and mutation nodes; computed
    /// tensors never inherit an alias merely because they read a parameter.
    fn region_storage_origin(
        &self,
        region: RegionId,
        value: SemanticValueId,
        seen: &mut BTreeSet<SemanticValueId>,
    ) -> Option<usize> {
        if !seen.insert(value) {
            return None;
        }
        let work = self.regions[region.index()].as_ref()?;
        if let Some(ordinal) = work
            .parameters
            .iter()
            .position(|parameter| *parameter == value)
        {
            return Some(ordinal);
        }
        let ValueOrigin::Node(node) = self.values[value.index()].origin else {
            return None;
        };
        if node.region() != region {
            return None;
        }
        let aliased = match work.nodes[node.ordinal()].view() {
            SemanticNodeView::View { base, .. } => base,
            SemanticNodeView::ElementWrite { place, .. }
            | SemanticNodeView::Atomic { place, .. } => place,
            SemanticNodeView::Store { destination, .. } => destination,
            SemanticNodeView::Loop { carries, .. } => carries
                .iter()
                .find(|carry| carry.result == value)
                .map(|carry| carry.initial)?,
            _ => return None,
        };
        self.region_storage_origin(region, aliased, seen)
    }

    /// A mutation may replace the contents token while retaining the complete
    /// tensor descriptor. Sharing only a backing is insufficient: transpose,
    /// slice and reshape change the value transported across a control join.
    fn region_descriptor_origin(
        &self,
        region: RegionId,
        value: SemanticValueId,
        seen: &mut BTreeSet<SemanticValueId>,
    ) -> Option<usize> {
        if !seen.insert(value) {
            return None;
        }
        let work = self.regions[region.index()].as_ref()?;
        if let Some(ordinal) = work
            .parameters
            .iter()
            .position(|parameter| *parameter == value)
        {
            return Some(ordinal);
        }
        let ValueOrigin::Node(node) = self.values[value.index()].origin else {
            return None;
        };
        if node.region() != region {
            return None;
        }
        let unchanged = match work.nodes[node.ordinal()].view() {
            SemanticNodeView::View {
                base,
                transform: ViewTransform::Identity,
                ..
            } => base,
            SemanticNodeView::ElementWrite { place, .. }
            | SemanticNodeView::Atomic { place, .. } => place,
            SemanticNodeView::Store { destination, .. } => {
                match &self.values[destination.index()].ty {
                    SemanticType::Tensor(TensorSemantics {
                        storage: TensorStorage::View { base, .. },
                        ..
                    }) => *base,
                    _ => panic!("store result requires its explicit destination view"),
                }
            }
            _ => return None,
        };
        self.region_descriptor_origin(region, unchanged, seen)
    }

    fn emit_point_check(
        &mut self,
        region: RegionId,
        base: SemanticValueId,
        axis: usize,
        point: SemanticValueId,
        span: crate::span::Span,
    ) {
        let zero = self.scalar_constant(region, 0, span);
        let extent = self.extent_value(region, base, axis, span);
        let lower = self.comparison(region, BinaryOp::Ge, point, zero, span);
        self.check(region, lower, CheckReason::IndexBound, span);
        let upper = self.comparison(region, BinaryOp::Lt, point, extent, span);
        self.check(region, upper, CheckReason::IndexBound, span);
    }

    fn emit_range_checks(
        &mut self,
        region: RegionId,
        base: SemanticValueId,
        axis: usize,
        start: Option<SemanticValueId>,
        end: Option<SemanticValueId>,
        enabled: (bool, bool, bool),
        span: crate::span::Span,
    ) {
        if !enabled.0 && !enabled.1 && !enabled.2 {
            return;
        }
        let zero = self.scalar_constant(region, 0, span);
        let extent = self.extent_value(region, base, axis, span);
        let start = start.unwrap_or(zero);
        let end = end.unwrap_or(extent);
        if enabled.0 {
            let condition = self.comparison(region, BinaryOp::Ge, start, zero, span);
            self.check(region, condition, CheckReason::IndexBound, span);
        }
        if enabled.1 {
            let condition = self.comparison(region, BinaryOp::Le, start, end, span);
            self.check(region, condition, CheckReason::RangeOrder, span);
        }
        if enabled.2 {
            let condition = self.comparison(region, BinaryOp::Le, end, extent, span);
            self.check(region, condition, CheckReason::IndexBound, span);
        }
    }

    /// L24 compares the declared mathematical width with the realized source
    /// endpoints. Keep both as quantities: casting the nominal width to a word
    /// would make a wrapped width silently satisfy this contract.
    fn emit_range_width_check(
        &mut self,
        region: RegionId,
        base: SemanticValueId,
        axis: usize,
        start: Option<SemanticValueId>,
        end: Option<SemanticValueId>,
        nominal_width: IntExpr,
        span: crate::span::Span,
    ) {
        let lo = start
            .map(|value| self.runtime_int(value))
            .unwrap_or_else(|| self.builder.arena.int(0));
        let hi = match end {
            Some(value) => self.runtime_int(value),
            None => {
                let SemanticType::Tensor(tensor) = &self.values[base.index()].ty else {
                    panic!("checked slice width has a non-tensor base")
                };
                self.builder.arena.int_from_nat(tensor.axes[axis])
            }
        };
        let realized = self.builder.arena.int_sub(hi, lo);
        let nominal = self.transfer_int(nominal_width);
        let mut quantity = |expression| {
            self.emit(
                region,
                NodeKind::Primitive(PrimitiveId::Symbolic(expression)),
                Vec::new(),
                vec![SemanticType::Integer],
                span,
            )[0]
        };
        let realized = quantity(realized);
        let nominal = quantity(nominal);
        let equality = self.comparison(region, BinaryOp::Eq, realized, nominal, span);
        self.check(
            region,
            equality,
            CheckReason::Custom("slice width differs from its declared quantity".into()),
            span,
        );
    }

    /// The semantic value of one expression. The functions on its recursion
    /// hold only the recursion's own locals, so a level's frame stays within
    /// what MAX_NESTING levels are budgeted (`seismic_threads::PROGRAM_BYTES`).
    fn lower_expr(
        &mut self,
        region: RegionId,
        expression: &ir::Expr,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        let value = match &expression.kind {
            ir::ExprKind::Local(local) => Ok(self.local(*local)),
            ir::ExprKind::Literal(literal) => {
                let ty = self.semantic_type(&expression.ty);
                Ok(self.emit(
                    region,
                    NodeKind::Primitive(PrimitiveId::Constant(*literal)),
                    Vec::new(),
                    vec![ty],
                    expression.span,
                )[0])
            }
            ir::ExprKind::Dimension(ordinal) => {
                let symbolic = self.shapes
                    [usize::try_from(*ordinal).expect("dimension ordinal does not fit usize")];
                let ty = self.semantic_type(&expression.ty);
                Ok(self.emit(
                    region,
                    NodeKind::Primitive(PrimitiveId::Symbolic(symbolic)),
                    Vec::new(),
                    vec![ty],
                    expression.span,
                )[0])
            }
            ir::ExprKind::PlaneView { base, plane } => {
                let base = self.lower_expr(region, base)?;
                let mut ty = self.semantic_type(&expression.ty);
                if let SemanticType::Tensor(tensor) = &mut ty {
                    tensor.storage = TensorStorage::View {
                        base,
                        transform: ViewTransform::Plane { plane: *plane },
                    };
                }
                Ok(self.emit(
                    region,
                    NodeKind::View(ViewTransform::Plane { plane: *plane }),
                    vec![base],
                    vec![ty],
                    expression.span,
                )[0])
            }
            // The failure proof is not yet carried by semantic nodes.
            ir::ExprKind::Primitive {
                id,
                operands,
                failure: _,
            } => self.lower_primitive(region, id, operands, expression),
            ir::ExprKind::Atomic {
                op,
                place,
                indices,
                value,
                authority,
            } => self.lower_atomic(region, op, place, indices, value.as_deref(), authority, expression),
            ir::ExprKind::Intrinsic { overload, args } => {
                self.lower_intrinsic(region, overload, args, expression)
            }
            ir::ExprKind::Call { call, args } => self.lower_call(region, call, args, expression),
            ir::ExprKind::IndexPosition(word) => {
                let word = self.lower_expr(region, word)?;
                let exact = self.runtime_int(word);
                Ok(self.loop_index(region, word, exact, expression.span))
            }
        }?;
        // Publication belongs to the source occurrence, independently of how
        // its exact meaning is represented or simplified by the checker.
        self.bind_source_product(region, &expression.value, value, expression.span);
        Ok(value)
    }

    /// An atomic read-modify-write of one checked element.
    #[allow(clippy::too_many_arguments)]
    fn lower_atomic(
        &mut self,
        region: RegionId,
        op: &crate::intrinsics::AtomicOp,
        place: &super::ownership::LocalPlace,
        indices: &[ir::Index],
        value: Option<&ir::Expr>,
        authority: &ir::AtomicCapability,
        expression: &ir::Expr,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        let ir::Place::Element {
            root: expected_root,
            indices: expected_indices,
        } = authority.region()
        else {
            panic!("checked atomic authority is not bound to an element region")
        };
        assert_eq!(
            expected_indices, indices,
            "checked atomic authority names a different element"
        );
        let actual = self.local_place(region, place, expression.span);
        let expected = self.local_place(region, expected_root, expression.span);
        if self.region_storage_origin(region, actual, &mut BTreeSet::new())
            != self.region_storage_origin(region, expected, &mut BTreeSet::new())
            && actual != expected
        {
            panic!("checked atomic authority is bound to different storage")
        }
        let checked_participants = authority
            .participants()
            .iter()
            .map(|participant| {
                *self
                    .participant_bindings
                    .get(participant)
                    .unwrap_or_else(|| {
                        panic!("checked atomic authority names an inactive participant")
                    })
            })
            .collect::<Vec<_>>();
        assert!(
            checked_participants
                .iter()
                .all(|participant| self.parallel_participants.contains(participant))
        );
        let semantic_order = match (op, authority.order()) {
            (
                crate::intrinsics::AtomicOp::LoadAcquireU64
                | crate::intrinsics::AtomicOp::AwaitSlot,
                ir::CheckedAtomicOrder::Acquire,
            ) => AtomicMemoryOrder::Acquire,
            (crate::intrinsics::AtomicOp::StoreReleaseU64, ir::CheckedAtomicOrder::Release) => {
                AtomicMemoryOrder::Release
            }
            (
                crate::intrinsics::AtomicOp::Add
                | crate::intrinsics::AtomicOp::Max
                | crate::intrinsics::AtomicOp::Min,
                ir::CheckedAtomicOrder::Relaxed,
            ) => AtomicMemoryOrder::Relaxed,
            _ => panic!("checked atomic memory order does not match operation"),
        };
        match authority.scope() {
            ir::CheckedAtomicScope::Participant => {
                assert!(checked_participants.is_empty())
            }
            ir::CheckedAtomicScope::Participants(participants) => {
                let scope = participants
                    .iter()
                    .map(|participant| {
                        *self
                            .participant_bindings
                            .get(participant)
                            .unwrap_or_else(|| {
                                panic!("checked atomic scope names an inactive participant")
                            })
                    })
                    .collect::<Vec<_>>();
                assert_eq!(scope, checked_participants);
            }
        }
        assert!(matches!(
            authority.publication(),
            ir::CheckedAtomicPublication::CommandCompletion
        ));
        let representation = match &self.values[actual.index()].ty {
            SemanticType::Tensor(tensor) => tensor.representation,
            _ => panic!("checked atomic place is not a tensor"),
        };
        let dtype = crate::registry::representation_info(representation).decoded;
        let semantic_outcome = match authority.outcome() {
            ir::CheckedAssociationOutcome::Exact => AssociationOutcome::Exact,
            ir::CheckedAssociationOutcome::Reassociated { accumulator } => {
                assert_eq!(accumulator, dtype);
                AssociationOutcome::Reassociated { accumulator }
            }
        };
        let expected_outcome = match op {
            crate::intrinsics::AtomicOp::Add if dtype.is_float() => {
                AssociationOutcome::Reassociated { accumulator: dtype }
            }
            crate::intrinsics::AtomicOp::Add
            | crate::intrinsics::AtomicOp::Max
            | crate::intrinsics::AtomicOp::Min
            | crate::intrinsics::AtomicOp::LoadAcquireU64
            | crate::intrinsics::AtomicOp::StoreReleaseU64
            | crate::intrinsics::AtomicOp::AwaitSlot => AssociationOutcome::Exact,
        };
        assert_eq!(semantic_outcome, expected_outcome);
        let participants = if checked_participants.is_empty() {
            ParticipantDomain::Single
        } else {
            ParticipantDomain::Parallel(checked_participants.into_boxed_slice())
        };
        let mut inputs = vec![actual];
        let mut semantic_indices = Vec::with_capacity(indices.len());
        for (axis, index) in indices.iter().enumerate() {
            let ir::Index::Point {
                value: point,
                runtime_check,
            } = index
            else {
                panic!("checked atomic place selects a range")
            };
            let point = self.lower_expr(region, point)?;
            if *runtime_check {
                self.emit_point_check(region, actual, axis, point, expression.span);
            }
            semantic_indices.push(point);
            inputs.push(point);
        }
        let capability = AtomicCapability::checked_with_order(
            actual,
            semantic_indices,
            participants,
            semantic_order,
            semantic_outcome,
        );
        if let Some(value) = value {
            inputs.push(self.lower_expr(region, value)?);
        }
        let ty = self.semantic_type(&expression.ty);
        Ok(self.emit(
            region,
            NodeKind::Atomic {
                op: *op,
                capability,
            },
            inputs,
            vec![ty],
            expression.span,
        )[0])
    }

    /// An intrinsic call: its arguments are lowered, then its node is built.
    fn lower_intrinsic(
        &mut self,
        region: RegionId,
        overload: &ir::IntrinsicOverload,
        args: &[ir::Expr],
        expression: &ir::Expr,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        let mut inputs = Vec::new();
        for argument in args {
            inputs.push(self.lower_expr(region, argument)?);
        }
        self.intrinsic_node(region, overload, inputs, expression)
    }

    /// The node of an intrinsic whose arguments are lowered.
    fn intrinsic_node(
        &mut self,
        region: RegionId,
        overload: &ir::IntrinsicOverload,
        inputs: Vec<SemanticValueId>,
        expression: &ir::Expr,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        let id = self.resolve_intrinsic(overload, &inputs, expression.span)?;
        let signature = crate::registry::intrinsic_signature(id);
        match signature.execution {
            crate::registry::IntrinsicExecution::WithinEnclosingParallel
                if self.parallel_depth == 0 =>
            {
                return Err(SourceDiagnostic::new(
                    &self.module.sources.files()[self.definition.file],
                    expression.span,
                    crate::checked::DiagnosticRule::Type,
                    format!(
                        "intrinsic `{}` requires an enclosing parallel loop",
                        signature.name
                    ),
                ));
            }
            crate::registry::IntrinsicExecution::WholeTensor { .. }
                if self.parallel_depth != 0 =>
            {
                return Err(SourceDiagnostic::new(
                    &self.module.sources.files()[self.definition.file],
                    expression.span,
                    crate::checked::DiagnosticRule::Type,
                    format!(
                        "whole-tensor intrinsic `{}` cannot be nested in a parallel loop",
                        signature.name
                    ),
                ));
            }
            crate::registry::IntrinsicExecution::WithinEnclosingParallel
            | crate::registry::IntrinsicExecution::WholeTensor { .. } => {}
        }
        let ty = self.semantic_type(&expression.ty);
        Ok(self.emit(
            region,
            NodeKind::Intrinsic(id),
            inputs,
            vec![ty],
            expression.span,
        )[0])
    }

    /// The one row of a checked intrinsic overload whose operand categories
    /// admit the specialized operands.
    fn resolve_intrinsic(
        &self,
        overload: &ir::IntrinsicOverload,
        inputs: &[SemanticValueId],
        span: crate::span::Span,
    ) -> Result<IntrinsicId, SourceDiagnostic> {
        use crate::registry::OperandCategory;
        let admits = |category: &OperandCategory, ty: &SemanticType| match (category, ty) {
            (
                OperandCategory::Scalar(expected) | OperandCategory::Constant(expected),
                SemanticType::Scalar(actual),
            ) => expected == actual,
            (
                OperandCategory::Readable {
                    representation,
                    rank,
                }
                | OperandCategory::Writable {
                    representation,
                    rank,
                },
                SemanticType::Tensor(tensor),
            ) => {
                tensor.representation == *representation
                    && u32::try_from(tensor.axes.len()).ok() == Some(*rank)
            }
            (
                OperandCategory::Opaque { capability, name },
                SemanticType::Opaque {
                    capability: actual,
                    name: actual_name,
                },
            ) => capability == actual && name == actual_name,
            _ => false,
        };
        let mut rows = overload.rows.iter().copied().filter(|row| {
            let signature = crate::registry::intrinsic_signature(*row);
            signature.arguments.len() == inputs.len()
                && signature
                    .arguments
                    .iter()
                    .zip(inputs)
                    .all(|(argument, input)| {
                        admits(&argument.category, &self.values[input.index()].ty)
                    })
        });
        let Some(row) = rows.next() else {
            return Err(SourceDiagnostic::new(
                &self.module.sources.files()[self.definition.file],
                span,
                crate::checked::DiagnosticRule::Type,
                format!(
                    "no row of checked intrinsic `{}` admits its specialized operands",
                    overload.name
                ),
            ));
        };
        assert!(
            rows.next().is_none(),
            "more than one row of checked intrinsic `{}` admits its specialized operands",
            overload.name
        );
        Ok(row)
    }

    /// A primitive: its operands are lowered, then its node is built.
    fn lower_primitive(
        &mut self,
        region: RegionId,
        primitive: &PrimitiveId,
        operands: &[ir::Expr],
        expression: &ir::Expr,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        let mut inputs = Vec::new();
        for operand in operands {
            inputs.push(self.lower_expr(region, operand)?);
        }
        self.primitive_node(region, primitive, inputs, expression)
    }

    /// The node of a primitive whose operands are lowered.
    fn primitive_node(
        &mut self,
        region: RegionId,
        primitive: &PrimitiveId,
        inputs: Vec<SemanticValueId>,
        expression: &ir::Expr,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        // Exact quantity min/max evaluates its actual operands before creating
        // the symbolic value. No source call, check, or dynamic symbol binding
        // is erased by the quantity representation.
        if matches!(expression.ty, ValueType::Integer) {
            if let PrimitiveId::Math(
                op @ (crate::intrinsics::MathOp::Min | crate::intrinsics::MathOp::Max),
            ) = primitive
            {
                let [lhs, rhs] = inputs.as_slice() else {
                    panic!("checked integer min/max has wrong arity");
                };
                let lhs = self.runtime_int(*lhs);
                let rhs = self.runtime_int(*rhs);
                let exact = if *op == crate::intrinsics::MathOp::Min {
                    self.builder.arena.int_min(lhs, rhs)
                } else {
                    self.builder.arena.int_max(lhs, rhs)
                };
                return Ok(self.emit(
                    region,
                    NodeKind::Primitive(PrimitiveId::Symbolic(exact)),
                    Vec::new(),
                    vec![SemanticType::Integer],
                    expression.span,
                )[0]);
            }
        }
        let transferred;
        let primitive = if let PrimitiveId::Symbolic(expression) = primitive {
            transferred = PrimitiveId::Symbolic(self.transfer_int(*expression));
            &transferred
        } else {
            primitive
        };
        let mut ty = if let PrimitiveId::SliceView { indices } = primitive {
            let base = inputs[0];
            let SemanticType::Tensor(base_tensor) = self.values[base.index()].ty.clone() else {
                panic!("checked slice base is not a tensor")
            };
            let representation = match &expression.ty {
                ValueType::Tensor(tensor) => self.resolve_elem(&tensor.elem),
                _ => panic!("checked slice result is not a tensor"),
            };
            let mut operand = 1usize;
            let mut axes = Vec::new();
            for (axis, index) in indices.iter().enumerate() {
                let (start, end) = match *index {
                    crate::intrinsics::IndexSlot::Point { .. } => {
                        operand += 1;
                        continue;
                    }
                    crate::intrinsics::IndexSlot::Range { start, end, .. } => (start, end),
                    // The whole axis: a range with no operands.
                    crate::intrinsics::IndexSlot::Full => (false, false),
                };
                let start = if start {
                    let value = self.runtime_int(inputs[operand]);
                    operand += 1;
                    value
                } else {
                    self.builder.arena.int(0)
                };
                let end = if end {
                    let value = self.runtime_int(inputs[operand]);
                    operand += 1;
                    value
                } else {
                    self.builder.arena.int_from_nat(base_tensor.axes[axis])
                };
                let width = self.builder.arena.int_sub(end, start);
                axes.push(self.builder.arena.nat_from_int(width));
            }
            axes.extend(base_tensor.axes[indices.len()..].iter().copied());
            if let ValueType::Tensor(source_tensor) = &expression.ty {
                for (source_axis, semantic_axis) in source_tensor.axes.iter().zip(&axes) {
                    if let NodeView::Symbol(symbol) =
                        self.definition.arena.view(AnyExpr::Int(*source_axis))
                    {
                        if !self.symbols.contains_key(&symbol) {
                            let semantic_axis = self.builder.arena.int_from_nat(*semantic_axis);
                            self.symbols.insert(symbol, semantic_axis.into());
                        }
                    }
                }
            }
            SemanticType::Tensor(TensorSemantics {
                representation,
                axes,
                storage: TensorStorage::Computed,
            })
        } else if matches!(primitive, PrimitiveId::Fill(_)) {
            let ValueType::Tensor(source_tensor) = &expression.ty else {
                panic!("checked fill has a non-tensor result")
            };
            let SemanticType::Tensor(like) = &self.values[inputs[0].index()].ty else {
                panic!("checked fill shape source is not a tensor")
            };
            SemanticType::Tensor(TensorSemantics {
                representation: self.resolve_elem(&source_tensor.elem),
                axes: like.axes.clone(),
                storage: TensorStorage::Computed,
            })
        } else if matches!(primitive, PrimitiveId::TensorAlloc | PrimitiveId::Reshape) {
            // Tensor construction and reshape get their logical axes from the
            // already evaluated source operands. The checked type supplies
            // element/representation meaning; its formulas are proofs, not
            // a second way to compute these extent values.
            let ValueType::Tensor(source_tensor) = &expression.ty else {
                panic!("checked tensor constructor has a non-tensor result")
            };
            let representation = self.resolve_elem(&source_tensor.elem);
            let extents = if matches!(primitive, PrimitiveId::Reshape) {
                &inputs[1..]
            } else {
                inputs.as_slice()
            };
            let axes = extents
                .iter()
                .map(|value| {
                    let value = self.runtime_int(*value);
                    self.builder.arena.nat_from_int(value)
                })
                .collect();
            SemanticType::Tensor(TensorSemantics {
                representation,
                axes,
                storage: TensorStorage::Computed,
            })
        } else {
            self.semantic_type(&expression.ty)
        };
        if let PrimitiveId::Cast(dtype) = primitive {
            if let Some(input) = inputs.first() {
                if let SemanticType::Tensor(source) = &self.values[input.index()].ty {
                    let source_info = crate::registry::representation_info(source.representation);
                    let permitted = match &source_info.kind {
                        crate::registry::RepresentationKind::Dense(from) => {
                            from.is_numeric() && dtype.is_numeric()
                        }
                        crate::registry::RepresentationKind::Packed(_)
                        | crate::registry::RepresentationKind::PackedRows(_) => {
                            *dtype == DType::F32
                                && crate::registry::decode_recipe(source.representation, *dtype)
                                    .is_some()
                        }
                        crate::registry::RepresentationKind::External(_) => false,
                    };
                    if !permitted {
                        return Err(source_error(
                            self.module,
                            self.definition.file,
                            expression.span,
                            format!(
                                "cannot convert `{}` to `{}` elements; packed values decode with `f32(v)`",
                                source_info.name,
                                dtype.name()
                            ),
                        ));
                    }
                }
            }
        }
        if matches!(primitive, PrimitiveId::TensorAlloc) {
            if let SemanticType::Tensor(tensor) = &ty {
                if crate::registry::representation_info(tensor.representation).access
                    != crate::registry::RepresentationAccess::ReadWrite
                {
                    return Err(SourceDiagnostic::new(
                        &self.module.sources.files()[self.definition.file],
                        expression.span,
                        crate::checked::DiagnosticRule::Type,
                        format!(
                            "representation `{}` is decode-only and cannot be allocated as writable logical storage",
                            crate::registry::representation_info(tensor.representation).name
                        ),
                    ));
                }
            }
        }
        if matches!(primitive, PrimitiveId::Operands) {
            let SemanticType::Tensor(tensor) = &self.values[inputs[0].index()].ty else {
                unreachable!("checked operand recipe input is a tensor")
            };
            let code = crate::registry::representation_info(tensor.representation)
                .operands
                .code();
            return Ok(self.scalar_constant(
                region,
                i64::try_from(code).expect("an operand recipe code is small"),
                expression.span,
            ));
        }
        if matches!(primitive, PrimitiveId::RepresentationConvert(_)) {
            let (input, lead) = match inputs.as_slice() {
                [input] => (*input, None),
                [input, lead] => (*input, Some(*lead)),
                _ => panic!("checked representation conversion has wrong arity"),
            };
            let SemanticType::Tensor(source) = &self.values[input.index()].ty else {
                panic!("checked representation conversion source is not a tensor")
            };
            let SemanticType::Tensor(destination) = &mut ty else {
                panic!("checked representation conversion result is not a tensor")
            };
            // Between dense floats: the element conversion.
            if let Some(dtype) =
                crate::registry::dense_conversion(source.representation, destination.representation)
            {
                destination.storage = TensorStorage::Computed;
                return Ok(self.emit(
                    region,
                    NodeKind::Elementwise(PrimitiveId::Cast(dtype)),
                    vec![input],
                    vec![ty],
                    expression.span,
                )[0]);
            }
            let Some(conversion) = crate::registry::representation_conversion(
                source.representation,
                destination.representation,
            ) else {
                return Err(SourceDiagnostic::new(
                    &self.module.sources.files()[self.definition.file],
                    expression.span,
                    crate::checked::DiagnosticRule::Type,
                    format!(
                        "no exact representation conversion is registered from `{}` to `{}`",
                        crate::registry::representation_info(source.representation).name,
                        crate::registry::representation_info(destination.representation).name,
                    ),
                ));
            };
            destination.storage = TensorStorage::Owned;
            let mut node_inputs = vec![input];
            if let Some(lead) = lead {
                node_inputs.push(lead);
            }
            return Ok(self.emit(
                region,
                NodeKind::RepresentationConvert {
                    conversion: conversion.id,
                },
                node_inputs,
                vec![ty],
                expression.span,
            )[0]);
        }
        if let PrimitiveId::QuantizedComponentRead { component, .. } = primitive {
            let SemanticType::Tensor(tensor) = &self.values[inputs[0].index()].ty else {
                unreachable!("checked component input is a tensor")
            };
            let supported = crate::registry::decode_recipe(tensor.representation, DType::F32)
                .and_then(|recipe| recipe.component(*component))
                .is_some();
            if !supported {
                return Err(SourceDiagnostic::new(
                    &self.module.sources.files()[self.definition.file],
                    expression.span,
                    crate::checked::DiagnosticRule::Type,
                    format!(
                        "representation `{}` has no quantized {} role",
                        crate::registry::representation_info(tensor.representation).name,
                        component.name()
                    ),
                ));
            }
        }
        match primitive {
            PrimitiveId::ElementRead { checks }
            | PrimitiveId::QuantizedComponentRead { checks, .. } => {
                let base = inputs[0];
                for (axis, check) in checks.iter().enumerate() {
                    if *check {
                        self.emit_point_check(
                            region,
                            base,
                            axis,
                            inputs[axis + 1],
                            expression.span,
                        );
                    }
                }
            }
            PrimitiveId::SliceView { indices } => {
                let base = inputs[0];
                let mut operand = 1;
                let mut output_axis = 0;
                let nominal_axes = &expression
                    .ty
                    .shaped()
                    .expect("checked slice result is not shaped")
                    .axes;
                for (axis, slot) in indices.iter().enumerate() {
                    match slot {
                        crate::intrinsics::IndexSlot::Point { check } => {
                            if *check {
                                self.emit_point_check(
                                    region,
                                    base,
                                    axis,
                                    inputs[operand],
                                    expression.span,
                                );
                            }
                            operand += 1;
                        }
                        // The whole axis: no operands and no checks.
                        crate::intrinsics::IndexSlot::Full => {
                            output_axis += 1;
                        }
                        crate::intrinsics::IndexSlot::Range {
                            start,
                            end,
                            check_start,
                            check_order,
                            check_end,
                            check_width,
                        } => {
                            let start_value = if *start {
                                let value = inputs[operand];
                                operand += 1;
                                Some(value)
                            } else {
                                None
                            };
                            let end_value = if *end {
                                let value = inputs[operand];
                                operand += 1;
                                Some(value)
                            } else {
                                None
                            };
                            self.emit_range_checks(
                                region,
                                base,
                                axis,
                                start_value,
                                end_value,
                                (*check_start, *check_order, *check_end),
                                expression.span,
                            );
                            if *check_width {
                                self.emit_range_width_check(
                                    region,
                                    base,
                                    axis,
                                    start_value,
                                    end_value,
                                    nominal_axes[output_axis],
                                    expression.span,
                                );
                            }
                            output_axis += 1;
                        }
                    }
                }
            }
            PrimitiveId::Reduce {
                op:
                    crate::intrinsics::ReduceOp::Max
                    | crate::intrinsics::ReduceOp::Min
                    | crate::intrinsics::ReduceOp::Argmax,
                axis,
                ..
            } => {
                let extent = self.extent_value(region, inputs[0], *axis as usize, expression.span);
                let zero = self.scalar_constant(region, 0, expression.span);
                let nonempty = self.comparison(region, BinaryOp::Gt, extent, zero, expression.span);
                self.check(
                    region,
                    nonempty,
                    CheckReason::Custom("reduction axis must be nonempty".to_owned()),
                    expression.span,
                );
            }
            PrimitiveId::Constant(_)
            | PrimitiveId::Symbolic(_)
            | PrimitiveId::TuplePack
            | PrimitiveId::TupleGet(_)
            | PrimitiveId::RangeMake
            | PrimitiveId::RangeStart
            | PrimitiveId::RangeEnd
            | PrimitiveId::Unary(_)
            | PrimitiveId::Binary(_)
            | PrimitiveId::Cast(_)
            | PrimitiveId::Bitcast(_)
            | PrimitiveId::Math(_)
            | PrimitiveId::Select
            | PrimitiveId::TensorAlloc
            | PrimitiveId::Fill(_)
            | PrimitiveId::Copy
            | PrimitiveId::RepresentationConvert(_)
            | PrimitiveId::Transpose
            | PrimitiveId::Reshape
            | PrimitiveId::Extent { .. }
            | PrimitiveId::Operands
            | PrimitiveId::Atomic { .. }
            | PrimitiveId::Reduce {
                op: crate::intrinsics::ReduceOp::Sum,
                ..
            } => {}
        }
        let kind = match primitive {
            PrimitiveId::SliceView { indices } => {
                let base = inputs[0];
                let mut scalars = inputs[1..].iter().copied();
                let mut axes = Vec::with_capacity(indices.len());
                for index in indices {
                    match index {
                        crate::intrinsics::IndexSlot::Point { check } => {
                            axes.push(SliceAxis::Point {
                                value: ScalarRef::Value(
                                    scalars.next().expect("checked slice omitted point operand"),
                                ),
                                runtime_check: *check,
                            })
                        }
                        crate::intrinsics::IndexSlot::Full => axes.push(SliceAxis::Full),
                        crate::intrinsics::IndexSlot::Range {
                            start,
                            end,
                            check_start,
                            check_order,
                            check_end,
                            check_width: _,
                        } => {
                            let start = start.then(|| {
                                ScalarRef::Value(
                                    scalars.next().expect("checked slice omitted range start"),
                                )
                            });
                            let end = end.then(|| {
                                ScalarRef::Value(
                                    scalars.next().expect("checked slice omitted range end"),
                                )
                            });
                            if start.is_none() && end.is_none() {
                                axes.push(SliceAxis::Full);
                            } else {
                                axes.push(SliceAxis::Range {
                                    check_start: *check_start,
                                    check_order: *check_order,
                                    check_end: *check_end,
                                    start,
                                    end,
                                });
                            }
                        }
                    }
                }
                let transform = ViewTransform::Slice { axes };
                if let SemanticType::Tensor(tensor) = &mut ty {
                    tensor.storage = TensorStorage::View {
                        base,
                        transform: transform.clone(),
                    };
                }
                NodeKind::View(transform)
            }
            PrimitiveId::Transpose => {
                let base = inputs[0];
                let rank = match &self.values[base.index()].ty {
                    SemanticType::Tensor(t) => t.axes.len(),
                    _ => 0,
                };
                let transform = ViewTransform::Transpose {
                    permutation: (0..rank).rev().map(|i| i as u32).collect(),
                };
                if let SemanticType::Tensor(tensor) = &mut ty {
                    tensor.storage = TensorStorage::View {
                        base,
                        transform: transform.clone(),
                    };
                }
                NodeKind::View(transform)
            }
            PrimitiveId::Reshape => {
                let base = inputs[0];
                let axes = match &ty {
                    SemanticType::Tensor(t) => t.axes.clone(),
                    _ => Vec::new(),
                };
                let transform = ViewTransform::Reshape { axes };
                if let SemanticType::Tensor(tensor) = &mut ty {
                    tensor.storage = TensorStorage::View {
                        base,
                        transform: transform.clone(),
                    };
                }
                NodeKind::View(transform)
            }
            PrimitiveId::TensorAlloc
            | PrimitiveId::Fill(_)
            | PrimitiveId::Copy
            | PrimitiveId::RepresentationConvert(_) => {
                if let SemanticType::Tensor(tensor) = &mut ty {
                    tensor.storage = TensorStorage::Owned;
                }
                self.primitive_kind(primitive, &ty)
            }
            PrimitiveId::ElementRead { .. } | PrimitiveId::Reduce { .. } => {
                self.primitive_kind(primitive, &ty)
            }
            PrimitiveId::Atomic { .. } => {
                panic!("checked atomic primitive bypassed its authority-bearing node")
            }
            PrimitiveId::Operands => {
                unreachable!("an operand recipe returned its constant above")
            }
            PrimitiveId::Constant(_)
            | PrimitiveId::Symbolic(_)
            | PrimitiveId::TuplePack
            | PrimitiveId::TupleGet(_)
            | PrimitiveId::RangeMake
            | PrimitiveId::RangeStart
            | PrimitiveId::RangeEnd
            | PrimitiveId::Unary(_)
            | PrimitiveId::Binary(_)
            | PrimitiveId::Cast(_)
            | PrimitiveId::QuantizedComponentRead { .. }
            | PrimitiveId::Bitcast(_)
            | PrimitiveId::Math(_)
            | PrimitiveId::Select
            | PrimitiveId::Extent { .. } => self.primitive_kind(primitive, &ty),
        };
        // The slice's selected source coordinates are retained in its typed
        // transform. Other constructors keep their evaluated shape operands
        // as ordinary node dependencies.
        let node_inputs = if matches!(primitive, PrimitiveId::SliceView { .. }) {
            vec![inputs[0]]
        } else {
            inputs
        };
        let value = if matches!(primitive, PrimitiveId::ElementRead { .. }) {
            self.element_read(region, kind, node_inputs, ty, expression.span)
        } else {
            self.emit(region, kind, node_inputs, vec![ty], expression.span)[0]
        };
        Ok(value)
    }

    /// A call: its seeds and arguments are evaluated, then its node is built.
    fn lower_call(
        &mut self,
        region: RegionId,
        call: &ir::Call,
        args: &[ir::Expr],
        expression: &ir::Expr,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        // Seeds precede ordinary arguments in source order. A seed's exact
        // quantity is projected from the one value just evaluated; its
        // authored arithmetic is never replayed.
        let mut seeds = HashMap::with_capacity(call.seeds.len());
        for (dimension, seed) in &call.seeds {
            let value = self.lower_expr(region, seed)?;
            let value = if matches!(self.values[value.index()].ty, SemanticType::Integer) {
                value
            } else {
                let exact = self.runtime_int(value);
                self.emit(
                    region,
                    NodeKind::Primitive(PrimitiveId::Symbolic(exact)),
                    Vec::new(),
                    vec![SemanticType::Integer],
                    seed.span,
                )[0]
            };
            seeds.insert(*dimension, value);
        }
        let mut evaluated = Vec::with_capacity(args.len());
        for argument in args {
            evaluated.push(self.lower_expr(region, argument)?);
        }
        self.call_node(region, call, args, expression, seeds, evaluated)
    }

    /// The call node of a call whose seeds and arguments are evaluated.
    fn call_node(
        &mut self,
        region: RegionId,
        call: &ir::Call,
        args: &[ir::Expr],
        expression: &ir::Expr,
        seeds: HashMap<u32, SemanticValueId>,
        evaluated: Vec<SemanticValueId>,
    ) -> Result<SemanticValueId, SourceDiagnostic> {
        let order = &call.arg_order;
        let source_family = &self.module.families[call.family.index()];
        let contract = &self.module.definitions[source_family.contract.index()];
        // L16: replay the family's dimension plan from the evaluated
        // arguments. The checker proved every exact division.
        let mut captured_shapes: Vec<Option<SemanticValueId>> =
            vec![None; contract.dimensions.len()];
        for (dimension, value) in &seeds {
            captured_shapes[*dimension as usize] = Some(*value);
        }
        let plan = dimensions::plan_dimensions_with_seeds(
            &contract.arena,
            &contract.dimensions,
            &contract
                .params
                .iter()
                .map(|parameter| &parameter.ty)
                .collect::<Vec<_>>(),
            &call
                .seeds
                .iter()
                .map(|(dimension, _)| *dimension)
                .collect::<Vec<_>>(),
        )
        .expect("the checker planned this call's dimensions from the same contract");
        for step in plan.steps() {
            let ordinal = step.dimension as usize;
            if captured_shapes[ordinal].is_some() {
                continue;
            }
            let span = args[order[step.observation.parameter as usize]].span;
            let observed_value =
                self.observe_axis(region, &evaluated, order, &step.observation, span);
            if step.operations.is_empty() {
                captured_shapes[ordinal] = Some(observed_value);
                continue;
            }
            let mut value = self.runtime_int(observed_value);
            for operation in &step.operations {
                let known = match operation.operand() {
                    dimensions::Known::Observation(axis) => {
                        let observed = self.observe_axis(region, &evaluated, order, axis, span);
                        self.runtime_int(observed)
                    }
                    dimensions::Known::Dimension(dimension) => {
                        let solved = captured_shapes[*dimension as usize]
                            .expect("dimension plan uses a dimension before its step");
                        self.runtime_int(solved)
                    }
                    dimensions::Known::Constant(constant) => self.builder.arena.int(*constant),
                    dimensions::Known::Expression(expression) => {
                        let mut known = HashMap::new();
                        for (dimension, solved) in contract.dimensions.iter().zip(&captured_shapes)
                        {
                            if let Some(solved) = solved {
                                known.insert(dimension.symbol, self.runtime_int(*solved));
                            }
                        }
                        let mut map = |symbol: SymbolId, _: &mut ExprArena| {
                            AnyExpr::Int(*known.get(&symbol).expect(
                                "dimension plan expression uses a dimension before its step",
                            ))
                        };
                        xfer::transfer_int(
                            &contract.arena,
                            *expression,
                            &mut self.builder.arena,
                            &mut map,
                        )
                    }
                };
                value = match operation {
                    InferenceOp::Add(_) => self.builder.arena.int_add(value, known),
                    InferenceOp::Subtract(_) => self.builder.arena.int_sub(value, known),
                    InferenceOp::ReverseSubtract(_) => self.builder.arena.int_sub(known, value),
                    InferenceOp::DivideExact(_) => self.builder.arena.int_div(value, known),
                };
            }
            captured_shapes[ordinal] = Some(
                self.emit(
                    region,
                    NodeKind::Primitive(PrimitiveId::Symbolic(value)),
                    Vec::new(),
                    vec![SemanticType::Integer],
                    span,
                )[0],
            );
        }
        let captured_shapes = captured_shapes
            .into_iter()
            .map(|value| value.expect("the family dimension plan solves every dimension"))
            .collect::<Vec<_>>();
        // Every member shares the family's dimension ordinals.
        let shape_args = call
            .dimensions
            .iter()
            .map(|shape| self.transfer_int(*shape))
            .collect::<Vec<_>>();
        let mut specs = Vec::new();
        for candidate in &call.candidates {
            if !candidate
                .requires_elems
                .iter()
                .all(|(caller_parameter, required)| {
                    self.elements.get(caller_parameter).copied()
                        == Some(self.resolve_elem(required))
                })
            {
                continue;
            }
            let mut elements = self.elements.clone();
            for (name, elem) in &candidate.elem_args {
                elements.insert(name.clone(), self.resolve_elem(elem));
            }
            specs.push(CandidateSpec {
                definition: candidate.definition,
                shape_args: shape_args.clone(),
                elements,
                // The checker proved the contract's precondition at this call.
                call_site_proved: candidate.definition == source_family.contract,
            });
        }
        let family =
            instantiate_family(self.builder, self.module, call.family.index(), specs, true)?;
        let reference = self.builder.families[family.index()]
            .as_ref()
            .expect("instantiated call family")
            .candidates()
            .iter()
            .find(|candidate| candidate.numerical == NumericalRole::Reference)
            .expect("instantiated call family has a reference")
            .function;
        let formal_leaves = self.builder.functions[reference.index()]
            .as_ref()
            .expect("instantiated reference function")
            .parameters()
            .iter()
            .map(|parameter| {
                (
                    parameter.origin.clone(),
                    self.builder.functions[reference.index()]
                        .as_ref()
                        .unwrap()
                        .value(parameter.value)
                        .ty
                        .clone(),
                )
            })
            .collect::<Vec<_>>();
        let mut inputs = Vec::new();
        for (origin, expected) in formal_leaves {
            match origin {
                FunctionParameterOrigin::ShapeDimension { ordinal } => {
                    inputs.push(captured_shapes[ordinal as usize]);
                }
                FunctionParameterOrigin::Source { ordinal, path } => {
                    let source = ordinal as usize;
                    let mut value = evaluated[order[source]];
                    let argument_span = args[order[source]].span;
                    for index in path {
                        let SemanticType::Tuple(parts) = &self.values[value.index()].ty else {
                            panic!("checked call argument lost its tuple structure")
                        };
                        let ty = parts[index as usize].clone();
                        value = self.emit(
                            region,
                            NodeKind::TupleGet { index },
                            vec![value],
                            vec![ty],
                            argument_span,
                        )[0];
                    }
                    inputs.push(self.install_value(region, value, &expected, argument_span)?);
                }
            }
        }
        let ty = self.semantic_type(&expression.ty);
        let mut leaf_types = Vec::new();
        Self::flatten_call_type(&ty, &mut leaf_types);
        let leaves = self.emit(
            region,
            NodeKind::Call { family },
            inputs,
            leaf_types,
            expression.span,
        );
        let mut leaves = leaves.into_iter();
        let value = self.reconstruct_call_value(region, &ty, &mut leaves, expression.span);
        assert!(
            leaves.next().is_none(),
            "checked call result reconstruction left an unbound contract leaf"
        );
        Ok(value)
    }

    /// The extent of one observed axis of an evaluated call argument.
    fn observe_axis(
        &mut self,
        region: RegionId,
        evaluated: &[SemanticValueId],
        order: &[usize],
        observation: &dimensions::ObservedAxis,
        span: crate::span::Span,
    ) -> SemanticValueId {
        let mut tensor = evaluated[order[observation.parameter as usize]];
        for &index in &observation.path {
            let SemanticType::Tuple(parts) = &self.values[tensor.index()].ty else {
                panic!("checked axis observation lost its tuple path")
            };
            let ty = parts[index as usize].clone();
            tensor = self.emit(
                region,
                NodeKind::TupleGet { index },
                vec![tensor],
                vec![ty],
                span,
            )[0];
        }
        self.emit(
            region,
            NodeKind::Extent {
                axis: observation.axis,
            },
            vec![tensor],
            vec![SemanticType::Integer],
            span,
        )[0]
    }

    fn flatten_call_argument(
        &mut self,
        region: RegionId,
        value: SemanticValueId,
        ty: &SemanticType,
        leaves: &mut Vec<SemanticValueId>,
        span: crate::span::Span,
    ) {
        match ty {
            SemanticType::Tuple(items) => {
                for (index, item) in items.iter().enumerate() {
                    let component = self.emit(
                        region,
                        NodeKind::TupleGet {
                            index: u32::try_from(index)
                                .expect("tuple has more than u32::MAX items"),
                        },
                        vec![value],
                        vec![item.clone()],
                        span,
                    )[0];
                    self.flatten_call_argument(region, component, item, leaves, span);
                }
            }
            SemanticType::Void => {}
            _ => leaves.push(value),
        }
    }

    /// Function contracts and Call nodes carry results in canonical leaf
    /// order. Tuples are source structure, reconstructed explicitly after the
    /// call so implementation splicing never has to rediscover a result tree.
    fn flatten_call_type(ty: &SemanticType, leaves: &mut Vec<SemanticType>) {
        match ty {
            SemanticType::Tuple(items) => {
                for item in items {
                    Self::flatten_call_type(item, leaves);
                }
            }
            SemanticType::Void => {}
            leaf => leaves.push(leaf.clone()),
        }
    }

    fn reconstruct_call_value(
        &mut self,
        region: RegionId,
        ty: &SemanticType,
        leaves: &mut impl Iterator<Item = SemanticValueId>,
        span: crate::span::Span,
    ) -> SemanticValueId {
        match ty {
            SemanticType::Tuple(items) => {
                let inputs = items
                    .iter()
                    .map(|item| self.reconstruct_call_value(region, item, leaves, span))
                    .collect();
                self.emit(region, NodeKind::TuplePack, inputs, vec![ty.clone()], span)[0]
            }
            SemanticType::Void => self.emit(
                region,
                NodeKind::TuplePack,
                Vec::new(),
                vec![SemanticType::Tuple(Vec::new())],
                span,
            )[0],
            _ => leaves
                .next()
                .unwrap_or_else(|| panic!("checked call contract omitted a result leaf")),
        }
    }

    fn region_parameter_tree(
        &mut self,
        region: RegionId,
        ty: &SemanticType,
        span: crate::span::Span,
        leaves: &mut Vec<SemanticValueId>,
    ) -> SemanticValueId {
        match ty {
            SemanticType::Tuple(items) => {
                let inputs = items
                    .iter()
                    .map(|item| self.region_parameter_tree(region, item, span, leaves))
                    .collect();
                self.emit(region, NodeKind::TuplePack, inputs, vec![ty.clone()], span)[0]
            }
            SemanticType::Void => self.emit(
                region,
                NodeKind::TuplePack,
                Vec::new(),
                vec![SemanticType::Tuple(Vec::new())],
                span,
            )[0],
            leaf => {
                let value = self.region_parameter(region, leaf.clone(), span);
                leaves.push(value);
                value
            }
        }
    }

    /// Evaluate only closed scalar source expressions. Private recipe values
    /// flow through ordinary helper dimensions; data/loop values remain unknown.
    /// Use the language scalar recipe, never host casts or floating arithmetic.
    fn constant_scalar(&mut self, expression: &ir::Expr) -> Option<ReferenceScalar> {
        match &expression.kind {
            ir::ExprKind::Literal(value) => Some(*value),
            ir::ExprKind::Dimension(ordinal) => {
                let value = self.shapes[*ordinal as usize];
                let value = self
                    .builder
                    .arena
                    .compile_int(value)
                    .evaluate_i64(&crate::expr::compiled::InvocationValues::new())
                    .ok()?;
                Some(ReferenceScalar::I32(i32::try_from(value).ok()?))
            }
            ir::ExprKind::Primitive {
                id: PrimitiveId::Constant(value),
                ..
            } => Some(*value),
            // The `i32` value of a symbolic integer whose symbols are all
            // bound to closed values here.
            ir::ExprKind::Primitive {
                id: PrimitiveId::Symbolic(value),
                ..
            } => {
                if !self
                    .definition
                    .arena
                    .free_symbols(AnyExpr::Int(*value))
                    .iter()
                    .all(|symbol| self.symbols.contains_key(symbol))
                {
                    return None;
                }
                let value = self.transfer_int(*value);
                let value = self
                    .builder
                    .arena
                    .compile_int(value)
                    .evaluate_i64(&crate::expr::compiled::InvocationValues::new())
                    .ok()?;
                Some(ReferenceScalar::I32(i32::try_from(value).ok()?))
            }
            // A known operand that decides a conjunction or disjunction
            // decides it whatever the other operand's value.
            ir::ExprKind::Primitive {
                id: PrimitiveId::Binary(op @ (BinaryOp::And | BinaryOp::Or)),
                operands,
                ..
            } => {
                let decisive = ReferenceScalar::Bool(*op == BinaryOp::Or);
                let inputs = operands
                    .iter()
                    .map(|operand| self.constant_scalar(operand))
                    .collect::<Vec<_>>();
                if inputs.contains(&Some(decisive)) {
                    return Some(decisive);
                }
                let inputs = inputs.into_iter().collect::<Option<Vec<_>>>()?;
                let operation =
                    crate::reference_math::scalar_operation(&PrimitiveId::Binary(*op))?;
                let types = inputs.iter().map(|input| input.dtype()).collect::<Vec<_>>();
                let recipe = crate::reference_math::scalar_recipe(operation, &types);
                crate::reference_math::evaluate(&recipe, &inputs).ok()
            }
            ir::ExprKind::Primitive { id, operands, .. } => {
                let operation = crate::reference_math::scalar_operation(id)?;
                let inputs = operands
                    .iter()
                    .map(|operand| self.constant_scalar(operand))
                    .collect::<Option<Vec<_>>>()?;
                let types = inputs.iter().map(|input| input.dtype()).collect::<Vec<_>>();
                let recipe = crate::reference_math::scalar_recipe(operation, &types);
                crate::reference_math::evaluate(&recipe, &inputs).ok()
            }
            _ => None,
        }
    }

    fn lower_if(
        &mut self,
        parent_region: RegionId,
        condition: &ir::Expr,
        then_body: &ir::Block,
        else_body: &ir::Block,
        capture_bindings: &[(ir::LocalId, ir::SourceValue)],
        join_bindings: &[(ir::LocalId, ir::SourceValue)],
    ) -> Result<(), SourceDiagnostic> {
        if let Some(ReferenceScalar::Bool(taken)) = self.constant_scalar(condition) {
            // Inactive recipe branches do not exist in this bound computation.
            // The active branch still passes every ordinary representation-role,
            // ownership, and semantic lowering check.
            let parent_symbols = self.symbols.clone();
            for (local, symbol) in capture_bindings {
                let value = self.local(*local);
                self.bind_source_product(parent_region, symbol, value, condition.span);
            }
            self.lower_block(parent_region, if taken { then_body } else { else_body })?;
            self.symbols = parent_symbols;
            for (local, symbol) in join_bindings {
                let value = self.local(*local);
                self.bind_source_product(parent_region, symbol, value, condition.span);
            }
            return Ok(());
        }
        let condition_value = self.lower_expr(parent_region, condition)?;
        let before = self.locals.clone();

        let then_region = self.reserve_region(RegionKind::Then);
        let else_region = self.reserve_region(RegionKind::Else);
        let predecessor = self
            .last_event
            .get(&parent_region)
            .cloned()
            .unwrap_or_default();
        self.last_event.insert(then_region, predecessor.clone());
        self.last_event.insert(else_region, predecessor);
        let mut captures = Vec::new();
        let mut then_locals = before.clone();
        let mut else_locals = before.clone();
        for (ordinal, value) in before.iter().copied().enumerate() {
            let Some(value) = value else { continue };
            let ty = self.values[value.index()].ty.clone();
            let span = self.definition.body.locals[ordinal].span;
            let mut parent_leaves = Vec::new();
            self.flatten_call_argument(parent_region, value, &ty, &mut parent_leaves, span);
            let mut then_leaves = Vec::new();
            let then_parameter =
                self.region_parameter_tree(then_region, &ty, span, &mut then_leaves);
            let mut else_leaves = Vec::new();
            let else_parameter =
                self.region_parameter_tree(else_region, &ty, span, &mut else_leaves);
            assert_eq!(parent_leaves.len(), then_leaves.len());
            assert_eq!(parent_leaves.len(), else_leaves.len());
            then_locals[ordinal] = Some(then_parameter);
            else_locals[ordinal] = Some(else_parameter);
            captures.push((
                ordinal,
                value,
                ty,
                parent_leaves,
                then_parameter,
                else_parameter,
            ));
        }
        let parent_formals = self.formals.clone();
        let mut captured_values = captures
            .iter()
            .flat_map(|(_, _, _, leaves, _, _)| leaves.iter().copied())
            .collect::<Vec<_>>();
        let mut then_formals = Vec::with_capacity(parent_formals.len());
        let mut else_formals = Vec::with_capacity(parent_formals.len());
        for value in &parent_formals {
            let ordinal = if let Some(ordinal) =
                captured_values.iter().position(|capture| capture == value)
            {
                ordinal
            } else {
                let ty = self.values[value.index()].ty.clone();
                let span = self.values[value.index()].span;
                self.region_parameter(then_region, ty.clone(), span);
                self.region_parameter(else_region, ty, span);
                captured_values.push(*value);
                captured_values.len() - 1
            };
            then_formals.push(self.region_mut(then_region).parameters[ordinal]);
            else_formals.push(self.region_mut(else_region).parameters[ordinal]);
        }
        let parent_symbols = self.symbols.clone();
        for (local, symbol) in capture_bindings {
            let parameter =
                then_locals[local.index()].expect("checked branch capture has no then parameter");
            self.bind_source_product(then_region, symbol, parameter, condition.span);
        }
        self.formals = then_formals;
        self.locals = then_locals;
        self.lower_block(then_region, then_body)?;
        let then_after = self.locals.clone();

        self.symbols = parent_symbols.clone();
        for (local, symbol) in capture_bindings {
            let parameter =
                else_locals[local.index()].expect("checked branch capture has no else parameter");
            self.bind_source_product(else_region, symbol, parameter, condition.span);
        }
        self.formals = else_formals;
        self.locals = else_locals;
        self.lower_block(else_region, else_body)?;
        let else_after = self.locals.clone();
        self.symbols = parent_symbols;
        self.formals = parent_formals;

        let mut changed = Vec::new();
        for (ordinal, _, ty, _, then_parameter, else_parameter) in &captures {
            let then_value = then_after[*ordinal];
            let else_value = else_after[*ordinal];
            if then_value != Some(*then_parameter) || else_value != Some(*else_parameter) {
                let then_value =
                    then_value.unwrap_or_else(|| panic!("checked branch loses a live local"));
                let else_value =
                    else_value.unwrap_or_else(|| panic!("checked branch loses a live local"));
                if matches!(ty, SemanticType::Tensor(_)) {
                    let then_origin = self.region_descriptor_origin(
                        then_region,
                        then_value,
                        &mut BTreeSet::new(),
                    );
                    let else_origin = self.region_descriptor_origin(
                        else_region,
                        else_value,
                        &mut BTreeSet::new(),
                    );
                    if then_origin.is_some()
                        && then_origin
                            == self.region_descriptor_origin(
                                then_region,
                                *then_parameter,
                                &mut BTreeSet::new(),
                            )
                        && else_origin.is_some()
                        && else_origin
                            == self.region_descriptor_origin(
                                else_region,
                                *else_parameter,
                                &mut BTreeSet::new(),
                            )
                    {
                        // Both arms mutate the captured storage in place. The
                        // child semantic events carry the mutation; no tensor
                        // SSA value must cross the control-flow join.
                        continue;
                    }
                }
                changed.push((*ordinal, then_value, else_value));
            }
        }
        let mut then_results = Vec::new();
        let mut else_results = Vec::new();
        let mut output_types = Vec::new();
        for (_, then_value, else_value) in &changed {
            let ty = self.values[then_value.index()].ty.clone();
            self.flatten_call_argument(
                then_region,
                *then_value,
                &ty,
                &mut then_results,
                condition.span,
            );
            self.flatten_call_argument(
                else_region,
                *else_value,
                &ty,
                &mut else_results,
                condition.span,
            );
            Self::flatten_call_type(&ty, &mut output_types);
        }
        self.region_mut(then_region).results = then_results;
        self.region_mut(else_region).results = else_results;
        self.locals = before;
        let mut inputs = vec![condition_value];
        inputs.extend(captured_values);
        let outputs = self.emit(
            parent_region,
            NodeKind::If {
                then: then_region,
                otherwise: else_region,
            },
            inputs,
            output_types,
            condition.span,
        );
        let mut outputs = outputs.into_iter();
        for (ordinal, then_value, _) in changed {
            let ty = self.values[then_value.index()].ty.clone();
            let value =
                self.reconstruct_call_value(parent_region, &ty, &mut outputs, condition.span);
            self.locals[ordinal] = Some(value);
        }
        for (local, symbol) in join_bindings {
            let value = self.local(*local);
            self.bind_source_product(parent_region, symbol, value, condition.span);
        }
        assert!(
            outputs.next().is_none(),
            "branch join left an unbound result leaf"
        );
        Ok(())
    }

    fn lower_loop(
        &mut self,
        parent_region: RegionId,
        kind: ir::LoopKind,
        binder: ir::LocalId,
        start: &ir::Expr,
        end: &ir::Expr,
        body: &ir::Block,
        value_versions: &[(ir::LocalId, ir::SourceValue, ir::SourceValue)],
        initialization: &crate::initialization::LoopInitialization,
    ) -> Result<(), SourceDiagnostic> {
        if matches!((self.constant_scalar(start), self.constant_scalar(end)),
            (Some(ReferenceScalar::I32(start)), Some(ReferenceScalar::I32(end))) if start >= end)
        {
            for (local, _, exit) in value_versions {
                let value = self.local(*local);
                self.bind_source_product(parent_region, exit, value, end.span);
            }
            return Ok(());
        }
        let start_value = self.lower_expr(parent_region, start)?;
        let end_value = self.lower_expr(parent_region, end)?;
        // Scheduling consumes the values that source execution actually
        // produced. Checked symbolic formulas establish bounds, but a typed
        // word expression may have wrapped before reaching this loop.
        let start_expression = self.runtime_int(start_value);
        let end_expression = self.runtime_int(end_value);
        let start_value = self.loop_index(parent_region, start_value, start_expression, start.span);
        let end_value = self.loop_index(parent_region, end_value, end_expression, end.span);
        let before = self.locals.clone();
        let parent_symbols = self.symbols.clone();
        let body_region = self.reserve_region(RegionKind::Root);
        let predecessor = self
            .last_event
            .get(&parent_region)
            .cloned()
            .unwrap_or_default();
        self.last_event.insert(body_region, predecessor);
        let binder_source = self.definition.body.locals[binder.index()].clone();
        let binder_ty = self.semantic_type(&binder_source.ty);
        let binder_value = self.region_parameter(body_region, binder_ty, binder_source.span);
        let (expression_binder, binder_symbol, binder_int) = self.builder.arena.loop_binder();
        for (path, source_symbol) in binder_source.value.leaf_bindings() {
            assert!(path.is_empty(), "loop binder must be a scalar source value");
            self.symbols.insert(source_symbol, binder_int.into());
        }
        let mut child = before.clone();
        child[binder.index()] = Some(binder_value);
        let mut captures = Vec::new();
        for (ordinal, value) in before.iter().copied().enumerate() {
            if ordinal == binder.index() {
                continue;
            }
            if let Some(value) = value {
                let ty = self.values[value.index()].ty.clone();
                let span = self.definition.body.locals[ordinal].span;
                let mut parent_leaves = Vec::new();
                self.flatten_call_argument(parent_region, value, &ty, &mut parent_leaves, span);
                let mut parameter_leaves = Vec::new();
                let parameter =
                    self.region_parameter_tree(body_region, &ty, span, &mut parameter_leaves);
                assert_eq!(parent_leaves.len(), parameter_leaves.len());
                child[ordinal] = Some(parameter);
                captures.push((
                    ordinal,
                    value,
                    ty,
                    parent_leaves,
                    parameter,
                    parameter_leaves,
                ));
            }
        }
        for (local, header, _) in value_versions {
            let parameter =
                child[local.index()].expect("checked loop capture has no body parameter");
            self.bind_source_product(body_region, header, parameter, start.span);
        }
        fn leaf_paths(ty: &SemanticType, path: &mut Vec<usize>, result: &mut Vec<Vec<usize>>) {
            match ty {
                SemanticType::Tuple(parts) => {
                    for (index, part) in parts.iter().enumerate() {
                        path.push(index);
                        leaf_paths(part, path, result);
                        path.pop();
                    }
                }
                SemanticType::Void => {}
                _ => result.push(path.clone()),
            }
        }
        let path_offset = self.definition.params.len();
        let mut transfer_leaves = vec![(path_offset + binder.index(), Vec::new(), 0)];
        let mut captured_values = captures
            .iter()
            .flat_map(|(_, _, _, values, _, _)| values.iter().copied())
            .collect::<Vec<_>>();
        let mut ordinal = 1;
        for (local, _, ty, _, _, parameters) in &captures {
            let mut paths = Vec::new();
            leaf_paths(ty, &mut Vec::new(), &mut paths);
            assert_eq!(paths.len(), parameters.len());
            for path in paths {
                transfer_leaves.push((path_offset + *local, path, ordinal));
                ordinal += 1;
            }
        }
        // A source formal may have been reassigned before this loop. Its
        // original value remains an actual capture when the retained transfer
        // refers to it; never substitute the current local for that value.
        let original_parameters = self.parameters.clone();
        let parent_formals = self.formals.clone();
        let mut child_formals = Vec::with_capacity(parent_formals.len());
        for (parameter, value) in original_parameters.into_iter().zip(&parent_formals) {
            let ordinal =
                if let Some(index) = captured_values.iter().position(|capture| capture == value) {
                    index + 1
                } else {
                    let ty = self.values[value.index()].ty.clone();
                    let span = self.values[value.index()].span;
                    self.region_parameter(body_region, ty, span);
                    captured_values.push(*value);
                    captured_values.len()
                };
            child_formals.push(self.region_mut(body_region).parameters[ordinal]);
            if let FunctionParameterOrigin::Source {
                ordinal: source,
                path,
            } = parameter.origin
            {
                transfer_leaves.push((
                    source as usize,
                    path.iter().map(|p| *p as usize).collect(),
                    ordinal,
                ));
            }
        }
        let symbols = &self.symbols;
        let transferred_initialization = initialization.remap(
            &self.definition.arena,
            &mut self.builder.arena,
            &transfer_leaves,
            &mut |symbol, _| {
                *symbols
                    .get(&symbol)
                    .expect("loop transfer symbol belongs to its checked scope")
            },
        );
        self.region_mut(body_region).initialization = Some(transferred_initialization);
        self.region_mut(body_region).kind = RegionKind::LoopBody {
            binder: BinderId::new(body_region, 0),
            expression_binder,
            binder_symbol,
            binder_value,
        };
        self.formals = child_formals;
        self.locals = child;
        let parallel = matches!(kind, ir::LoopKind::Independent);
        if parallel {
            self.parallel_depth = self
                .parallel_depth
                .checked_add(1)
                .unwrap_or_else(|| panic!("parallel loop nesting exceeds u32::MAX"));
            let participant = BinderId::new(body_region, 0);
            self.parallel_participants.push(participant);
            assert!(
                self.participant_bindings
                    .insert(binder, participant)
                    .is_none()
            );
        }
        let lowered = self.lower_block(body_region, body);
        if parallel {
            let popped = self
                .parallel_participants
                .pop()
                .unwrap_or_else(|| panic!("parallel participant stack is unbalanced"));
            assert_eq!(popped, BinderId::new(body_region, 0));
            assert_eq!(
                self.participant_bindings.remove(&binder),
                Some(BinderId::new(body_region, 0))
            );
            self.parallel_depth -= 1;
        }
        lowered?;
        self.symbols = parent_symbols;
        let after = self.locals.clone();
        self.formals = parent_formals;
        let mut carries = Vec::new();
        let mut output_types = Vec::new();
        let mut yielded = Vec::new();
        let all_capture_values = captured_values;
        let mut final_leaf_sources = Vec::new();
        self.locals = before;
        for (ordinal, _, ty, initial_leaves, _parameter, parameter_leaves) in &captures {
            let next = after[*ordinal].unwrap_or_else(|| panic!("checked loop loses a live local"));
            let mut next_leaves = Vec::new();
            self.flatten_call_argument(
                body_region,
                next,
                ty,
                &mut next_leaves,
                self.definition.body.locals[*ordinal].span,
            );
            assert_eq!(next_leaves.len(), parameter_leaves.len());
            let mut source_indices = Vec::with_capacity(next_leaves.len());
            for ((initial, parameter), next) in
                initial_leaves.iter().zip(parameter_leaves).zip(next_leaves)
            {
                if next == *parameter {
                    source_indices.push(None);
                    continue;
                }
                // Element/store updates change the contents of a place, not
                // the tensor value identifying that place. This holds for both
                // ordered and parallel loops; only actual value rebinding is
                // represented by a loop carry. Leaf write events retain the
                // mutation ordering and authority.
                let next_storage =
                    self.region_descriptor_origin(body_region, next, &mut BTreeSet::new());
                let parameter_storage =
                    self.region_descriptor_origin(body_region, *parameter, &mut BTreeSet::new());
                let aliases_parameter_storage =
                    matches!(self.values[next.index()].ty, SemanticType::Tensor(_))
                        && next_storage.is_some()
                        && next_storage == parameter_storage;
                if aliases_parameter_storage {
                    source_indices.push(None);
                    continue;
                }
                if parallel {
                    return Err(SourceDiagnostic::new(
                        &self.module.sources.files()[self.definition.file],
                        self.definition.body.locals[*ordinal].span,
                        crate::checked::DiagnosticRule::Type,
                        "a `parallel for` body cannot carry reassigned state; use an explicit reduction or write through a disjoint tensor view".to_owned(),
                    ));
                }
                let result = SemanticValueId::new(
                    self.id,
                    u32::try_from(self.values.len() + output_types.len())
                        .expect("function has more than u32::MAX values"),
                );
                carries.push(Carry {
                    initial: *initial,
                    parameter: *parameter,
                    yielded: next,
                    result,
                });
                yielded.push(next);
                output_types.push(self.values[next.index()].ty.clone());
                source_indices.push(Some(output_types.len() - 1));
            }
            final_leaf_sources.push((*ordinal, ty.clone(), initial_leaves.clone(), source_indices));
        }
        self.region_mut(body_region).results = yielded;
        let mut inputs = vec![start_value, end_value];
        inputs.extend(all_capture_values.iter().copied());
        let semantic_kind = match kind {
            ir::LoopKind::Ordered => LoopKind::Ordered,
            ir::LoopKind::Independent => LoopKind::Parallel,
        };
        let outputs = self.emit(
            parent_region,
            NodeKind::Loop {
                kind: semantic_kind,
                body: body_region,
                carries: carries.clone(),
            },
            inputs,
            output_types,
            start.span,
        );
        for (carry, output) in carries.iter().zip(&outputs) {
            assert_eq!(
                carry.result, *output,
                "loop carry result allocation diverged from node outputs"
            );
        }
        for (ordinal, ty, initial, sources) in final_leaf_sources {
            let leaves = sources
                .into_iter()
                .enumerate()
                .map(|(leaf, source)| source.map_or(initial[leaf], |output| outputs[output]))
                .collect::<Vec<_>>();
            let mut leaves = leaves.into_iter();
            let value = self.reconstruct_call_value(parent_region, &ty, &mut leaves, start.span);
            assert!(
                leaves.next().is_none(),
                "loop join left an unbound result leaf"
            );
            self.locals[ordinal] = Some(value);
        }
        for (local, _, exit) in value_versions {
            let value = self.local(*local);
            self.bind_source_product(parent_region, exit, value, end.span);
        }
        Ok(())
    }

    /// Crosses the checked scalar/index boundary for loop scheduling.
    ///
    /// A semantic loop is scheduled over the non-negative index domain. The
    /// source endpoint may be a mathematical quantity or a typed word; its
    /// actual semantic SSA value is the only valid input to this conversion.
    fn loop_index(
        &mut self,
        region: RegionId,
        scalar: SemanticValueId,
        expression: IntExpr,
        span: crate::span::Span,
    ) -> SemanticValueId {
        let value = self.builder.arena.nat_from_int(expression);
        let one = self.builder.arena.nat(1);
        let bound = self.builder.arena.nat_add(value, one);
        self.emit(
            region,
            NodeKind::Primitive(PrimitiveId::Symbolic(expression)),
            vec![scalar],
            vec![SemanticType::Index { bound }],
            span,
        )[0]
    }
}

