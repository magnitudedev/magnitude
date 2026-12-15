//! Two-input projections in the floor fixtures bind weights at 0 and
//! activations at 1. Contract order is A, B regardless of buffer order.
use seismic_loop_ir::TensorId;
use seismic_operand::{DType, DecodePlacement, ExecutableOperandRecipe, OperandFormat, OperandView};

pub fn projection(
    activation: DType,
    weight: ExecutableOperandRecipe,
) -> Vec<(TensorId, ExecutableOperandRecipe)> {
    let name = match activation {
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::F32 => "f32",
        _ => panic!("unexpected projection activation {activation:?}"),
    };
    let a = ExecutableOperandRecipe::try_new(
        OperandFormat::from_registry_name(name).unwrap(),
        OperandView::ScalarDecoded(activation),
        None,
        DecodePlacement::InRegister,
        None,
        None,
        vec![],
        false,
    ).expect("dense projection activation");
    vec![(TensorId(1), a), (TensorId(0), weight)]
}
