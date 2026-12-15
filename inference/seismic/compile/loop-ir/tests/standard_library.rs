//! Specialized standard kernels must lift and verify under the same precision
//! policy as user code. Interpret boundaries where the storage recipe matters.

use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{
    check_module, monomorphize_entry, parse_module, CheckedProgram, StagedBindings, StagedParam,
};
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::registry::representation;
use seismic_loop_ir::compute::interp::eval_computation;
use seismic_loop_ir::compute::lift::{lift_monomorphized_entry, LiftedKernelEntry};
use seismic_loop_ir::compute::verify::verify_computation;
use seismic_loop_ir::{InterpArg, InterpTensor, RegionParam};

fn checked_modules() -> impl Iterator<Item = CheckedProgram> {
    seismic_std::KERNEL_SOURCES
        .iter()
        .map(|(_, src)| check_module(src, &parse_module(src).unwrap()).unwrap())
}

fn lift(module: &CheckedProgram, name: &str, reprs: &[(&str, &str)]) -> LiftedKernelEntry {
    let mut bindings = StagedBindings::default();
    for param in module.entries()[name].staged_params() {
        if let StagedParam::Repr { name, .. } = param {
            let repr = reprs
                .iter()
                .find_map(|(param, repr)| (*param == name).then_some(*repr))
                .unwrap_or("f32");
            bindings
                .reprs
                .insert(name.clone(), representation(repr).unwrap());
        }
    }
    let entry = monomorphize_entry(module, name, bindings, PrecisionContract::Exact).unwrap();
    let lifted =
        lift_monomorphized_entry(&entry).unwrap_or_else(|err| panic!("{name} {reprs:?}: {err}"));
    verify_computation(&lifted.program).unwrap_or_else(|err| panic!("{name} {reprs:?}: {err:?}"));
    lifted
}

fn standard_entry(name: &str, reprs: &[(&str, &str)]) -> LiftedKernelEntry {
    let module = checked_modules()
        .find(|module| module.entries().contains_key(name))
        .unwrap();
    lift(&module, name, reprs)
}

#[test]
fn embedded_kernels_lift() {
    for module in checked_modules() {
        for name in module.entries().keys() {
            lift(&module, name, &[]);
        }
    }
}

#[test]
fn standard_linear_preserves_bias_and_drops_unused_preparation() {
    for (name, expected) in [
        ("linear", [5.0, 2.0, 0.0, -6.0]),
        ("linear_bias", [5.5, 1.0, 0.5, -7.0]),
    ] {
        let lifted = standard_entry(name, &[]);
        let program = &lifted.program;
        assert!(program.body.local_scratches.is_empty());
        let mut args = vec![InterpArg::Scalar(ReferenceScalar::I32(2)); 3];
        args.push(InterpArg::Tensor(InterpTensor::from_f32(
            vec![2, 2],
            &[1., 2., 2., -1.],
        )));
        args.push(InterpArg::Tensor(InterpTensor::from_f32(
            vec![2, 2],
            &[1., 2., -2., 2.],
        )));
        if name == "linear_bias" {
            args.push(InterpArg::Tensor(InterpTensor::from_f32(
                vec![2],
                &[0.5, -1.],
            )));
        }
        args.push(InterpArg::Tensor(InterpTensor::from_f32(
            vec![2, 2],
            &[0.; 4],
        )));
        let RegionParam::Tensor(output) = program.params.last().unwrap() else {
            panic!()
        };
        let result = eval_computation(program, &args);
        assert_eq!(
            result.tensors[output],
            InterpTensor::from_f32(vec![2, 2], &expected)
        );
    }
}

#[test]
fn standard_linear_stages_only_the_weights_requiring_prepared_rows() {
    for (weight, prepares) in [
        ("q4g64", false),
        ("nvfp4g16", false),
        ("nvfp4g16a4", true),
        ("nvfp4g16a4f", true),
        ("mxfp8g32a8", true),
    ] {
        let lifted = standard_entry("linear", &[("T", "bf16"), ("U", weight)]);
        assert_eq!(
            !lifted.program.body.local_scratches.is_empty(),
            prepares,
            "{weight}"
        );
    }
}

#[test]
fn prepared_tiles_keep_group_scales_and_partial_blocks_independent() {
    let lifted = standard_entry("prepared_tiles", &[]);
    // The large final row would zero out the first NVFP4 block if the
    // global scale were accidentally shared across rows or groups.
    let tile = |first: f32| {
        let mut values = Vec::new();
        for factor in [1., 2., 4., 8., 16., 16_777_216.] {
            let mut row = [0.; 17];
            row[0] = first * factor;
            row[1] = 6. * factor;
            row[16] = -0.75 * factor;
            values.extend(row);
        }
        InterpTensor::from_f32(vec![2, 3, 17], &values)
    };
    // 0.390625 is exactly halfway between two E4M3 numbers. The E2M1
    // grid with a unit scale rounds it up to 0.5.
    for (recipe, first) in [(0, 0.390625), (1, 0.5), (2, 0.5), (3, 0.375)] {
        let int = |v| InterpArg::Scalar(ReferenceScalar::I32(v));
        let args = [
            // init_builder_from_logical_entry binds scalar ports before
            // dimensions, then input views and returned tensors.
            int(recipe), int(2), int(3), int(17),
            InterpArg::Tensor(tile(0.390625)),
            InterpArg::Tensor(InterpTensor::zeros(representation("f32").unwrap(), vec![2, 3, 17])),
        ];
        let result = eval_computation(&lifted.program, &args);
        assert_eq!(result.tensors[&lifted.result_tensors[0]], tile(first), "recipe {recipe}");
    }
}

#[test]
fn operand_quantization_preserves_exact_grid_points_and_partial_blocks() {
    let f32_repr = representation("f32").unwrap();
    for name in ["nvfp4_row", "nvfp4_fouroversix_mae_row", "mxfp8_row"] {
        let lifted = standard_entry(name, &[]);
        let input = InterpTensor::from_f32(vec![7], &[1., 0.5, 3., 2., 6., -4., 1.5]);
        let args = [
            InterpArg::Scalar(ReferenceScalar::I32(7)),
            InterpArg::Tensor(input.clone()),
            InterpArg::Tensor(InterpTensor::zeros(f32_repr, vec![7])),
        ];
        let RegionParam::Tensor(output) = lifted.program.params.last().unwrap() else {
            panic!()
        };
        let result = eval_computation(&lifted.program, &args);
        assert_eq!(result.tensors[output], input, "{name}");

        if name == "mxfp8_row" {
            // One ULP over 448 doubles the MX power-of-two scale. The second
            // value then rounds to zero at the E4M3 subnormal halfway point.
            let args = [
                InterpArg::Scalar(ReferenceScalar::I32(2)),
                InterpArg::Tensor(InterpTensor::from_f32(
                    vec![2],
                    &[448.0f32.next_up(), 0.001953125],
                )),
                InterpArg::Tensor(InterpTensor::zeros(f32_repr, vec![2])),
            ];
            let result = eval_computation(&lifted.program, &args);
            assert_eq!(
                result.tensors[output],
                InterpTensor::from_f32(vec![2], &[448., 0.])
            );
        }
    }
}

#[test]
fn standard_argmax_keeps_the_first_index_for_ties_and_an_initial_nan() {
    let lifted = standard_entry("argmax_row", &[]);
    let RegionParam::Tensor(output) = lifted.program.params.last().unwrap() else {
        panic!()
    };
    for (row, expected) in [
        ([1., 3., 3., 2.], 1),
        ([f32::NAN, 3., 5., 2.], 0),
        ([1., f32::NAN, 4., 3.], 2),
    ] {
        let args = [
            InterpArg::Scalar(ReferenceScalar::I32(4)),
            InterpArg::Tensor(InterpTensor::from_f32(vec![1, 4], &row)),
            InterpArg::Tensor(InterpTensor::from_i32(vec![1], &[-1])),
        ];
        let result = eval_computation(&lifted.program, &args);
        assert_eq!(
            result.tensors[output],
            InterpTensor::from_i32(vec![1], &[expected]),
            "{row:?}"
        );
    }
}
