//! Evaluate the checked, monomorphized body of a generated entry on the host.
//! Dimensions are the symbols from its schema. Runtime arguments are bound
//! by parameter identity so absent optionals cannot shift a later argument.
#![allow(dead_code)]
use seismic::Element;
use seismic::kernel::KernelEntry;
use seismic_lang::{
    program::{check_module, monomorphize_entry, parse_module},
    reference_math::ReferenceScalar,
    registry,
    types::DType,
};
use seismic_loop_ir::{
    InterpArg, InterpTensor, RegionParam, SymExpr,
    compute::{interp::eval_computation, lift::lift_monomorphized_entry},
};
use std::collections::BTreeMap;

pub fn floats(shape: impl Into<Vec<usize>>, values: &[f32]) -> InterpArg {
    InterpArg::Tensor(InterpTensor::from_f32(shape.into(), values))
}
pub fn signed(shape: impl Into<Vec<usize>>, values: &[i32]) -> InterpArg {
    InterpArg::Tensor(InterpTensor::from_i32(shape.into(), values))
}
pub fn unsigned(shape: impl Into<Vec<usize>>, values: &[i32]) -> InterpArg {
    InterpArg::Tensor(InterpTensor::from_u32(
        shape.into(),
        &values
            .iter()
            .map(|&n| u32::try_from(n).unwrap())
            .collect::<Vec<_>>(),
    ))
}
pub fn activation(element: Element, shape: impl Into<Vec<usize>>, values: &[f32]) -> InterpArg {
    if element == Element::f32() {
        return floats(shape, values);
    }
    if element == Element::f16() {
        return InterpArg::Tensor(InterpTensor::from_scalars(
            registry::dense(DType::F16),
            shape.into(),
            values
                .iter()
                .map(|&x| ReferenceScalar::F16(registry::f16_bits(x)))
                .collect(),
        ));
    }
    assert_eq!(element, Element::bf16());
    InterpArg::Tensor(InterpTensor::from_scalars(
        registry::dense(DType::BF16),
        shape.into(),
        values
            .iter()
            .map(|&x| ReferenceScalar::BF16((registry::bf16_round(x).to_bits() >> 16) as u16))
            .collect(),
    ))
}
pub fn ranges(shape: impl Into<Vec<usize>>, flat: &[i32]) -> InterpArg {
    let shape = shape.into();
    assert_eq!(flat.len(), shape.iter().product::<usize>() * 2);
    let values = flat
        .chunks_exact(2)
        .map(|pair| {
            assert!(pair[0] >= 0 && pair[1] >= pair[0]);
            ReferenceScalar::U64(pair[0] as u64 | ((pair[1] as u64) << 32))
        })
        .collect();
    InterpArg::Tensor(InterpTensor::from_scalars(
        registry::dense(DType::U64),
        shape,
        values,
    ))
}
pub fn f32_arg(v: f32) -> InterpArg {
    InterpArg::Scalar(ReferenceScalar::F32(v.to_bits()))
}
pub fn i32_arg(v: i32) -> InterpArg {
    InterpArg::Scalar(ReferenceScalar::I32(v))
}
pub fn u32_arg(v: u32) -> InterpArg {
    InterpArg::Scalar(ReferenceScalar::U32(v))
}
pub fn zeros(dtype: DType, shape: impl Into<Vec<usize>>) -> InterpArg {
    InterpArg::Tensor(InterpTensor::zeros(registry::dense(dtype), shape.into()))
}
pub fn read_words(t: &InterpTensor) -> Vec<i32> {
    if t.dtype == DType::U64 {
        return t
            .data
            .iter()
            .flat_map(|x| [x.bits() as i32, (x.bits() >> 32) as i32])
            .collect();
    }
    assert!(matches!(t.dtype, DType::I32 | DType::U32));
    t.data.iter().map(|x| x.bits() as i32).collect()
}
pub fn read_floats(t: &InterpTensor) -> Vec<f32> {
    t.data
        .iter()
        .map(|x| match *x {
            ReferenceScalar::F32(v) => f32::from_bits(v),
            ReferenceScalar::F16(v) => registry::f16_to_f32(v),
            ReferenceScalar::BF16(v) => f32::from_bits(u32::from(v) << 16),
            other => panic!("not a floating activation {other:?}"),
        })
        .collect()
}
pub type Args = Vec<(&'static str, InterpArg)>;
pub type Results = BTreeMap<&'static str, InterpTensor>;
pub fn portable<E: KernelEntry>(
    spec: &E::Spec,
    dims: &[(&str, usize)],
    args: Args,
    outputs: &[&'static str],
) -> Results {
    let program = check_module(E::SOURCE_MODULE, &parse_module(E::SOURCE_MODULE).unwrap()).unwrap();
    let mono = monomorphize_entry(
        &program,
        E::ENTRY_NAME,
        E::encode_spec(spec),
        E::spec_precision(spec).clone(),
    )
    .unwrap();
    let lifted = lift_monomorphized_entry(&mono).unwrap();
    let mut tensors = BTreeMap::new();
    let mut scalars = BTreeMap::new();
    let params = &mono.entry.schema.parameters;
    let args: BTreeMap<_, _> = args.into_iter().collect();
    for p in params.iter().filter(|p| p.present) {
        let a = &args[p.name.as_str()];
        if let Some(id) = lifted.param_tensors.get(&p.id) {
            tensors.insert(*id, a.clone());
        }
        if let Some(id) = lifted.param_scalars.get(&p.id) {
            scalars.insert(*id, a.clone());
        }
    }
    for d in &mono.entry.schema.dimensions {
        let SymExpr::Param(id) = lifted.symbols[&d.symbol] else {
            panic!("dimension must be a parameter")
        };
        let &(_, v) = dims
            .iter()
            .find(|(n, _)| *n == d.name)
            .unwrap_or_else(|| panic!("missing {}", d.name));
        scalars.insert(id, i32_arg(v.try_into().unwrap()));
    }
    let bound = lifted
        .program
        .params
        .iter()
        .map(|p| match p {
            RegionParam::Tensor(id) => tensors.remove(id).unwrap(),
            RegionParam::Scalar(id, _) => scalars
                .remove(id)
                .unwrap_or_else(|| panic!("unbound scalar {id:?} of {}", E::ENTRY_NAME)),
        })
        .collect::<Vec<_>>();
    let mut observed = eval_computation(&lifted.program, &bound);
    outputs
        .iter()
        .map(|&name| {
            let p = params.iter().find(|p| p.name == name).unwrap();
            (
                name,
                observed
                    .tensors
                    .remove(&lifted.param_tensors[&p.id])
                    .unwrap(),
            )
        })
        .collect()
}

/// Pick a specialization only when every row in the test is in its served domain.
pub fn row_regime(rows: usize) -> seismic::kernel::RowRegime {
    use seismic::kernel::RowRegime;
    [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill]
        .into_iter()
        .find(|r| r.served_row_range().unwrap().contains(&(rows as u64)))
        .unwrap_or(RowRegime::General)
}
