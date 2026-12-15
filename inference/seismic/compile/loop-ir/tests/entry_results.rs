//! Exercise the public return path through the checked language and the IR interpreter.

use std::collections::HashSet;

use seismic_lang::precision::{ObservableTarget, PrecisionContract};
use seismic_lang::program::{check_module, monomorphize_entry, parse_module, StagedBindings};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_loop_ir::compute::interp::eval_computation;
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_loop_ir::compute::to_loop_ir::lower_computation_to_loop_ir;
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::compute::ViewDecl;
use seismic_loop_ir::{InterpArg, InterpTensor, RegionParam, StorageAccess, SymExpr, TensorRole};

fn check_results(
    entry_name: &str,
    source: &str,
    mut args: Vec<InterpArg>,
    expected: &[(&[u32], InterpTensor)],
) {
    let ast = parse_module(source).expect("parse entry");
    let checked = check_module(source, &ast).expect("check entry");
    let mono = monomorphize_entry(
        &checked,
        entry_name,
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .expect("specialize entry");
    let lifted = lift_monomorphized_entry(&mono).expect("lift entry");
    let program = &lifted.program;
    verify_computation(program).expect("verify entry");

    assert_eq!(mono.entry.schema.results.len(), expected.len());
    assert_eq!(lifted.result_tensors.len(), expected.len());
    assert_eq!(program.params.len(), args.len() + expected.len());
    // All tensor producers in these cases feed entry results directly. Each
    // producer can write its destination without retaining any local storage.
    assert!(program.body.local_scratches.is_empty());
    assert!(!program.views.iter().any(|decl| matches!(
        decl,
        ViewDecl::Physical {
            role: TensorRole::Scratch,
            ..
        }
    )));
    let mut storage: HashSet<_> = program
        .views
        .iter()
        .filter_map(|decl| match decl {
            ViewDecl::Physical {
                view,
                role: TensorRole::Input | TensorRole::InOut,
                ..
            } => Some(view.storage),
            _ => None,
        })
        .collect();
    for (i, (path, value)) in expected.iter().enumerate() {
        let id = lifted.result_tensors[i];
        assert_eq!(mono.entry.schema.results[i].path.as_slice(), *path);
        assert_eq!(
            program.provenance.tensor_writes[&id.0],
            [ObservableTarget::ResultLeaf(path.to_vec())]
        );
        assert_eq!(program.params[args.len()], RegionParam::Tensor(id));
        let view = program
            .views
            .iter()
            .find_map(|decl| match decl {
                ViewDecl::Physical {
                    id: tensor,
                    view,
                    role: TensorRole::Output,
                    ..
                } if *tensor == id => Some(view),
                _ => None,
            })
            .expect("each result has a physical output view");
        assert!(
            storage.insert(view.storage),
            "result storage aliases another port"
        );
        assert_eq!(view.repr, value.repr);
        assert_eq!(view.access, StorageAccess::DeviceReadWrite);
        assert_eq!(view.extents.len(), value.shape.len());
        for (extent, &size) in view.extents.iter().zip(&value.shape) {
            match extent {
                SymExpr::Const(n) => assert_eq!(usize::try_from(*n).unwrap(), size),
                SymExpr::Param(id) => {
                    let arg = program.params.iter().zip(&args).find_map(|(param, arg)| {
                        matches!(param, RegionParam::Scalar(param_id, _) if param_id == id)
                            .then_some(arg)
                    });
                    assert!(
                        matches!(arg, Some(InterpArg::Scalar(ReferenceScalar::I32(n)))
                        if usize::try_from(*n).ok() == Some(size))
                    );
                }
                _ => panic!("expected a constant or dimension parameter, got {extent:?}"),
            }
        }
        // Every expected element is nonzero, so a missing store fails the comparison.
        args.push(InterpArg::Tensor(InterpTensor::zeros(
            view.repr,
            value.shape.clone(),
        )));
    }

    let outcome = eval_computation(program, &args);
    let lowered = lower_computation_to_loop_ir(program).expect("lower result stores");
    assert_eq!(lowered.params, program.params);
    let executed = seismic_loop_ir::interp::eval_program(&lowered, &args);
    for (id, (path, value)) in lifted.result_tensors.iter().zip(expected) {
        assert_eq!(&outcome.tensors[id], value, "result at {path:?}");
        assert_eq!(
            &executed.tensors[id.0 as usize], value,
            "lowered result at {path:?}"
        );
    }
}

fn float(value: f32) -> InterpArg {
    InterpArg::Scalar(ReferenceScalar::F32(value.to_bits()))
}

#[test]
fn affine_result_from_parallel_tail_or_explicit_return() {
    for body in [
        "par for i in 0..3 { x[i] * scale + 1.0 }",
        "let y: [3] f32 = par for i in 0..3 { x[i] * scale + 1.0 }; return y;",
    ] {
        check_results(
            "sample",
            &format!("fn sample(x: &[3] f32, scale: f32) -> [3] f32 {{ {body} }}"),
            vec![
                float(2.0),
                InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[-2.0, 0.0, 4.5])),
            ],
            &[(&[0], InterpTensor::from_f32(vec![3], &[-3.0, 1.0, 10.0]))],
        );
    }
}

#[test]
fn mixed_tuple_writes_each_leaf_to_its_declared_destination() {
    check_results(
        "sample",
        "fn sample(a: f32, b: i32) -> (f32, [3] f32, i32) {
            let y: [3] f32 = par for i in 0..3 { a + f32(i) };
            (a * 2.0, y, b)
        }",
        vec![float(4.0), InterpArg::Scalar(ReferenceScalar::I32(-19))],
        &[
            (&[0], InterpTensor::from_f32(vec![1], &[8.0])),
            (&[1], InterpTensor::from_f32(vec![3], &[4.0, 5.0, 6.0])),
            (&[2], InterpTensor::from_i32(vec![1], &[-19])),
        ],
    );
}

#[test]
fn forwarding_a_tuple_preserves_nested_result_paths() {
    check_results(
        "sample",
        "fn sample(pair: (f32, i32)) -> (i32, (f32, i32)) { (17, pair) }",
        vec![float(-3.5), InterpArg::Scalar(ReferenceScalar::I32(-41))],
        &[
            (&[0], InterpTensor::from_i32(vec![1], &[17])),
            (&[1, 0], InterpTensor::from_f32(vec![1], &[-3.5])),
            (&[1, 1], InterpTensor::from_i32(vec![1], &[-41])),
        ],
    );
}

#[test]
fn scalar_return_is_an_observable_store() {
    check_results(
        "sample",
        "fn sample(x: f32) -> f32 { return x * x; }",
        vec![float(-1.5)],
        &[(&[0], InterpTensor::from_f32(vec![1], &[2.25]))],
    );
}

#[test]
fn rank_two_helper_writes_its_parallel_result_in_row_major_order() {
    check_results(
        "sample",
        "fn grid(base: f32) -> [2, 3] f32 {
            par for (row, col) in (0..2, 0..3) { base + 10.0 * f32(row) + f32(col) }
        }
        fn sample(seed: f32) -> [2, 3] f32 { grid(seed) }",
        vec![float(4.0)],
        &[(
            &[0],
            InterpTensor::from_f32(vec![2, 3], &[4.0, 5.0, 6.0, 14.0, 15.0, 16.0]),
        )],
    );
}

#[test]
fn destructured_helper_tensors_follow_return_order() {
    check_results(
        "sample",
        "fn vector(base: f32) -> [2] f32 {
            par for i in 0..2 { base + f32(i) }
        }
        fn pair(a: f32, b: f32) -> ([2] f32, [2] f32) {
            (vector(a), vector(b))
        }
        fn sample(seed: f32) -> ([2] f32, [2] f32) {
            let (left, right) = pair(seed, seed + 8.0);
            (right, left)
        }",
        vec![float(2.0)],
        &[
            (&[0], InterpTensor::from_f32(vec![2], &[10.0, 11.0])),
            (&[1], InterpTensor::from_f32(vec![2], &[2.0, 3.0])),
        ],
    );
}

#[test]
fn returned_range_unpacks_start_then_end() {
    check_results(
        "sample",
        "fn sample(span: Range<19>) -> Range<19> { span }",
        vec![InterpArg::Scalar(ReferenceScalar::U64((17_u64 << 32) | 3))],
        &[(&[0], InterpTensor::from_u32(vec![2], &[3, 17]))],
    );
}

#[test]
fn consume_forwards_the_mutated_owned_tensor() {
    check_results(
        "consume",
        "fn consume<dim N>(x: [N] f32) -> [N] f32 {
            par for i in 0..N { x[i] = x[i] + 1.0; }
            x
        }",
        vec![
            InterpArg::Scalar(ReferenceScalar::I32(3)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![3], &[-4.0, 1.0, 3.5])),
        ],
        &[(&[0], InterpTensor::from_f32(vec![3], &[-3.0, 2.0, 4.5]))],
    );
}

#[test]
fn repeated_tensor_results_have_distinct_storage() {
    check_results(
        "sample",
        "fn sample(seed: f32) -> ([2] f32, [2] f32) {
            let y: [2] f32 = par for i in 0..2 { seed + f32(i) };
            (y, y)
        }",
        vec![float(5.0)],
        &[
            (&[0], InterpTensor::from_f32(vec![2], &[5.0, 6.0])),
            (&[1], InterpTensor::from_f32(vec![2], &[5.0, 6.0])),
        ],
    );
}

#[test]
fn range_constructor_preserves_both_endpoints_in_local_tensor_and_split_returns() {
    use seismic_lang::{registry, types::DType};
    check_results(
        "sample",
        "fn sample(count: u32) -> ([2] Range<32>, Range<32>, Range<32>, u32, u32, u32) {
            let spans: [2] Range<32> = par for i in 0..2 { range(u32(i), count) };
            let (left, right) = spans[1].split_at(4u32);
            (spans, left, right, right.start, left.end, right.len())
        }",
        vec![InterpArg::Scalar(ReferenceScalar::U32(17))],
        &[
            (
                &[0],
                InterpTensor::from_scalars(
                    registry::dense(DType::U64),
                    vec![2],
                    vec![
                        ReferenceScalar::U64(17_u64 << 32),
                        ReferenceScalar::U64((17_u64 << 32) | 1),
                    ],
                ),
            ),
            (&[1], InterpTensor::from_u32(vec![2], &[1, 5])),
            (&[2], InterpTensor::from_u32(vec![2], &[5, 17])),
            (&[3], InterpTensor::from_u32(vec![1], &[5])),
            (&[4], InterpTensor::from_u32(vec![1], &[5])),
            (&[5], InterpTensor::from_u32(vec![1], &[12])),
        ],
    );
}

#[test]
fn range_result_through_helper_returns_endpoints_not_length() {
    check_results(
        "sample",
        "fn split(count: u32) -> (Range<32>, Range<32>) { range(3, count).split_at(2u32) }
         fn sample(count: u32) -> (Range<32>, Range<32>) { split(count) }",
        vec![InterpArg::Scalar(ReferenceScalar::U32(14))],
        &[
            (&[0], InterpTensor::from_u32(vec![2], &[3, 5])),
            (&[1], InterpTensor::from_u32(vec![2], &[5, 14])),
        ],
    );
}

#[test]
fn helper_tuple_contains_a_direct_tensor_comprehension() {
    check_results(
        "sample",
        "fn both(x: f32) -> ([2] f32, f32) {
            (par for i in 0..2 { x + f32(i) }, x)
        }
        fn sample(x: f32) -> (f32, [2] f32) {
            let (values, scalar) = both(x);
            (scalar, values)
        }",
        vec![float(9.0)],
        &[
            (&[0], InterpTensor::from_f32(vec![1], &[9.0])),
            (&[1], InterpTensor::from_f32(vec![2], &[9.0, 10.0])),
        ],
    );
}

#[test]
fn tensor_result_must_cover_each_axis_exactly() {
    use seismic_loop_ir::compute::lift::LiftError;
    for body in [
        "par for i in 0..4 { f32(i) }",
        "let y: [3] f32 = par for i in 0..2 { f32(i) }; y",
        "par for i in 1..4 { f32(i) }",
    ] {
        let source = format!("fn sample() -> [3] f32 {{ {body} }}");
        let ast = parse_module(&source).unwrap();
        let checked = check_module(&source, &ast).unwrap();
        let mono = monomorphize_entry(
            &checked,
            "sample",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .unwrap();
        assert!(matches!(
            lift_monomorphized_entry(&mono),
            Err(LiftError::UnsupportedExpr { context, .. })
                if context == "parallel tensor result"
        ));
    }
}

#[test]
fn empty_field_consumes_no_port_and_optional_indices_preserve_absence() {
    check_results(
        "sample",
        "fn sample() -> ((), Option<Index<7>>, Option<Index<7>>) { ((), Some(4), None) }",
        vec![],
        &[
            (&[1], InterpTensor::from_u32(vec![1], &[4])),
            (&[2], InterpTensor::from_u32(vec![1], &[u32::MAX])),
        ],
    );
}

#[test]
fn refined_conversions_reject_before_storage_or_internal_consumption() {
    use seismic_loop_ir::interp::{eval_program_bounded, InterpBudget, InterpError};
    use ReferenceScalar::{I32, U32, U64};

    let check = |src: &str, valid, invalid, code| {
        let ast = parse_module(src).expect(src);
        let checked = check_module(src, &ast).expect(src);
        let mono = monomorphize_entry(
            &checked,
            "sample",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .expect(src);
        let lifted = lift_monomorphized_entry(&mono).expect(src);
        verify_computation(&lifted.program).expect(src);
        let lowered = lower_computation_to_loop_ir(&lifted.program).expect(src);
        let run = |value| {
            let mut budget = InterpBudget {
                remaining_work: 4096,
                remaining_bytes: 4096,
            };
            let mut args = vec![None; lowered.params.len()];
            args[0] = Some(InterpArg::Scalar(value));
            for (arg, param) in args.iter_mut().zip(&lowered.params) {
                if let RegionParam::Tensor(id) = param {
                    if lowered.tensors[id.0 as usize].role == TensorRole::InOut {
                        *arg = Some(InterpArg::Tensor(InterpTensor::from_u32(vec![1], &[0])));
                    }
                }
            }
            eval_program_bounded(&lowered, &args, &mut budget).map(|_| ())
        };
        assert_eq!(run(valid), Ok(()), "{src}");
        let fault = run(invalid);
        assert!(
            matches!(fault, Err(InterpError::CheckFailed(site)) if site & 0xff == code),
            "{src} produced {fault:?}"
        );
    };

    check(
        "fn sample(x: Option<Index<3>>) -> Option<Index<3>> {
            if let Some(i) = x { Some(i) } else { Some(3u32) }
        }",
        I32(1),
        I32(-1),
        2,
    );
    check(
        "fn sample(x: Option<Index<3>>) -> Option<Index<3>> {
            if let Some(i) = x { Some(3u32) } else { None }
        }",
        I32(-1),
        I32(1),
        2,
    );
    check(
        "fn sample(i: Index<8>) -> Index<2> { i }",
        U32(1),
        U32(6),
        2,
    );
    check(
        "fn sample(x: u64) -> Index<2> { x }",
        U64(1),
        U64(1 << 32),
        2,
    );
    check(
        "fn sample(x: u64) -> Option<Index<2>> { Some(x) }",
        U64(1),
        U64(0xffff_ffff),
        2,
    );
    check(
        "fn sample(x: Option<Index<4>>) -> u32 { x.unwrap() }",
        I32(2),
        I32(-1),
        1,
    );
    check(
        "fn sample(x: u64) -> Range<8> { range(0, x) }",
        U64(8),
        U64(1 << 32),
        3,
    );
    check(
        "fn sample(x: u32) -> Range<8> { range(2, x) }",
        U32(2),
        U32(1),
        3,
    );
    check(
        "fn sample(x: u32) -> Range<8> { range(2, x) }",
        U32(8),
        U32(9),
        3,
    );
    check(
        "fn sample(x: u64, out: &mut [1] Index<4>) { out[0] = x; out[0] = 0; }",
        U64(3),
        U64(1 << 32),
        2,
    );
    check(
        "fn sample(x: u64) -> [1] Index<4> { par for i in 0..1 { x } }",
        U64(3),
        U64(1 << 32),
        2,
    );
    check(
        "fn narrow(x: u64) -> Index<4> { x }
           fn sample(x: u64) -> u32 { u32(narrow(x)) }",
        U64(3),
        U64(1 << 32),
        2,
    );
    check(
        "fn use_index(x: Index<4>) -> u32 { u32(x) }
           fn sample(x: u64) -> u32 { use_index(x) }",
        U64(3),
        U64(1 << 32),
        2,
    );
    check(
        "fn sample(x: u64) -> Index<4> { if x == 0u64 { 1u32 } else { x } }",
        U64(0),
        U64(1 << 32),
        2,
    );
    check(
        "fn sample(x: u64) -> Index<4> {
            let i: Index<4> = 0;
            if x > 0u64 { i = 1; }
            i = x;
            i
        }",
        U64(2),
        U64(1 << 32),
        2,
    );
    check(
        "fn sample(x: u64) -> Index<4> {
            let i: Index<4> = 0;
            for j in 0..2 { i = x; }
            i
        }",
        U64(2),
        U64(1 << 32),
        2,
    );
    check(
        "fn sample(x: u64) -> u32 {
            let (i, j): (Index<4>, u32) = (x, 1u32);
            j
        }",
        U64(2),
        U64(1 << 32),
        2,
    );
    check(
        "fn sample(x: u64) -> u32 { let i: Index<4> = x; u32(i) }",
        U64(3),
        U64(1 << 32),
        2,
    );
}

#[test]
fn refined_widening_needs_no_dynamic_check() {
    use seismic_loop_ir::compute::Statement;
    let src = "fn sample(x: Index<2>) -> Index<8> { x }";
    let ast = parse_module(src).unwrap();
    let checked = check_module(src, &ast).unwrap();
    let mono = monomorphize_entry(
        &checked,
        "sample",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .unwrap();
    let lifted = lift_monomorphized_entry(&mono).unwrap();
    assert!(!lifted
        .program
        .body
        .stmts
        .iter()
        .any(|(_, stmt)| matches!(stmt, Statement::Check { .. })));
}

#[test]
fn refined_helper_uses_the_argument_bound_across_optional_joins() {
    // The caller's V has no relation to the helper's V. An explicit
    // instantiation, however, must still check its narrower argument.
    let sites = |call: &str| {
        let src = format!(
            "exact fn selected<dim V>(x: Option<Index<V>>) -> Option<Index<V>> {{
                if let Some(i) = x {{ Some(i) }} else {{ None }}
            }}
            fn sample<dim V, dim X>(tokens: &[V] Option<Index<X>>, out: &mut [V] Option<Index<X>>) {{
                par for row in 0..V {{
                    out[row] = {call}(tokens[row]);
                }}
            }}"
        );
        let ast = parse_module(&src).unwrap();
        let checked = check_module(&src, &ast).unwrap();
        let mono = monomorphize_entry(
            &checked,
            "sample",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        verify_computation(&lifted.program).unwrap();
        lifted.check_sites.len()
    };
    assert_eq!(sites("selected"), 0);
    assert_ne!(sites("selected<2>"), 0);
}

#[test]
fn refined_selection_only_transports_the_yielded_candidate() {
    let lift = |index| {
        let src = format!(
            "fn sample<dim V>(x: &[V] f32, out: &mut [1] Option<Index<V>>) {{
            let top = reduce(TopK<1, LowestIndex, CanonicalPosZero, ExcludeNaN>) for i in 0..V {{
                (x[i], {index})
            }};
            out[0] = top[0].index;
        }}"
        );
        let ast = parse_module(&src).unwrap();
        let checked = check_module(&src, &ast).unwrap();
        let mono = monomorphize_entry(
            &checked,
            "sample",
            StagedBindings::default(),
            PrecisionContract::Exact,
        )
        .unwrap();
        let lifted = lift_monomorphized_entry(&mono).unwrap();
        verify_computation(&lifted.program).unwrap();
        lifted.check_sites.len()
    };
    assert_eq!(lift("i"), 0);
    assert_ne!(lift("i + 1"), 0);
}

#[test]
fn refined_rank_one_copy_checks_each_source_word_before_narrowing() {
    use seismic_lang::{registry, types::DType};
    use seismic_loop_ir::interp::{eval_program_bounded, InterpBudget, InterpError};
    let src = "fn sample(x: [2] u64) -> [2] Index<3> { x }";
    let ast = parse_module(src).unwrap();
    let checked = check_module(src, &ast).unwrap();
    let mono = monomorphize_entry(
        &checked,
        "sample",
        StagedBindings::default(),
        PrecisionContract::Exact,
    )
    .unwrap();
    let lifted = lift_monomorphized_entry(&mono).unwrap();
    verify_computation(&lifted.program).unwrap();
    let lowered = lower_computation_to_loop_ir(&lifted.program).unwrap();
    let run = |last| {
        let mut budget = InterpBudget {
            remaining_work: 4096,
            remaining_bytes: 4096,
        };
        let t = InterpTensor::from_scalars(
            registry::dense(DType::U64),
            vec![2],
            vec![ReferenceScalar::U64(1), ReferenceScalar::U64(last)],
        );
        eval_program_bounded(&lowered, &[Some(InterpArg::Tensor(t)), None], &mut budget)
    };
    let outcome = run(2).unwrap();
    let output = lifted.result_tensors[0].0 as usize;
    assert_eq!(
        outcome.tensors[output],
        InterpTensor::from_u32(vec![2], &[1, 2])
    );
    assert!(matches!(run(1 << 32), Err(InterpError::CheckFailed(code)) if code & 255 == 2));
}

#[test]
fn helper_refinement_matches_mathematical_source_before_erasure() {
    use seismic_loop_ir::interp::{eval_program_bounded, InterpBudget, InterpError};
    use ReferenceScalar::{I32, U32, U64};

    for n in 0..=8 {
        for (ty, wrap, ret, inputs) in [
            (
                "u64",
                "Some(x)",
                "Option<Index<K>>",
                (0..=10)
                    .chain([u32::MAX as u64, 1 << 32, (1 << 32) + n])
                    .map(|x| (U64(x), Some(x)))
                    .collect::<Vec<_>>(),
            ),
            (
                "i32",
                "x",
                "Index<K>",
                (-1..=10).map(|x| (I32(x), Some(x as u64))).collect(),
            ),
            (
                "Index<8>",
                "x",
                "Index<K>",
                (0..8).map(|x| (U32(x), Some(x as u64))).collect(),
            ),
            (
                "Option<Index<8>>",
                "x",
                "Option<Index<K>>",
                (-1..8)
                    .map(|x| (I32(x), (x != -1).then_some(x as u64)))
                    .collect(),
            ),
        ] {
            // Only the intermediate result is narrow. The outer return
            // cannot detect an invalid value lost during inlining.
            let outer = ret.replace("<K>", "<32>");
            let src = format!(
                "fn inner<dim K>(x:{ty})->{ret} {{ {wrap} }}
                fn sample(x:{ty})->{outer} {{inner<{n}>(x)}}"
            );
            let ast = parse_module(&src).expect(&src);
            let checked = check_module(&src, &ast).expect(&src);
            let mono = monomorphize_entry(
                &checked,
                "sample",
                StagedBindings::default(),
                PrecisionContract::Exact,
            )
            .expect(&src);
            let lifted = lift_monomorphized_entry(&mono).expect(&src);
            verify_computation(&lifted.program).expect(&src);
            let lowered = lower_computation_to_loop_ir(&lifted.program).expect(&src);
            for (value, source) in inputs {
                let mut args = vec![None; lowered.params.len()];
                args[0] = Some(InterpArg::Scalar(value));
                let mut budget = InterpBudget {
                    remaining_work: 4096,
                    remaining_bytes: 4096,
                };
                let actual = eval_program_bounded(&lowered, &args, &mut budget);
                if source.is_none_or(|i| i < n) {
                    assert!(actual.is_ok(), "{src}, {value:?}: {:?}", actual.err());
                } else {
                    assert!(
                        matches!(actual,Err(InterpError::CheckFailed(site)) if site & 255 == 2),
                        "{src}, {value:?}: {:?}",
                        actual.err()
                    );
                }
            }
        }
    }
}

#[test]
fn helper_optional_view_is_a_borrow_only_when_present() {
    check_results(
        "sample",
        "fn first<dim K>(x: Option<&[K] f32>) -> f32 where x.is_none() || K > 0 {
            if let Some(v) = x { v[0] } else { 2.0 }
        }
        fn sample(x:&[1] f32) -> f32 { first(Some(x)) + first(None) }",
        vec![InterpArg::Tensor(InterpTensor::from_f32(vec![1], &[3.0]))],
        &[(&[0], InterpTensor::from_f32(vec![1], &[5.0]))],
    );
}
