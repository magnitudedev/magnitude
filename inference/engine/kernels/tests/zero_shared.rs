//! A non-owner rank has no shared projection rows. Plain routing and its
//! coefficient remain live when the shared product has zero elements.
#[path = "common/evaluate.rs"]
mod evaluate;

use evaluate::{f32_arg, floats, portable, read_floats, read_words, zeros};
use magnitude_kernels::entries::{route_shared, routed_route_shared};
use seismic::{Element, PrecisionContract, kernel::KernelEntry};
use seismic_lang::types::DType;
use seismic_runtime::execution::compile::EntryContract;

fn check<E: KernelEntry>(spec: &E::Spec, stacked: bool) {
    let mut shapes: Vec<(&str, &[u64])> = vec![
        ("residual", if stacked { &[2, 1, 2] } else { &[2, 2] }),
        ("router", &[2, 2]),
        ("shared_router", &[2]),
        ("shared_gate", &[0, 2]),
        ("shared_up", &[0, 2]),
        ("normalized", &[2, 2]),
        ("routes", &[2, 1]),
        ("scores", &[2, 1]),
        ("coefficient", &[2]),
        ("shared_product", &[2, 0]),
    ];
    if stacked {
        shapes.push(("keys", &[2, 2]));
    }
    let contract = EntryContract::new(
        E::SOURCE_MODULE,
        E::ENTRY_NAME,
        &E::encode_spec(spec),
        &PrecisionContract::Exact,
    )
    .unwrap();
    let bound = contract.resolve_shapes(&shapes, &[]).unwrap();
    assert_eq!(bound.known_dims["S"], 0);
    let dims = bound
        .known_dims
        .iter()
        .map(|(name, &n)| (name.as_str(), n as usize))
        .collect::<Vec<_>>();
    let rows = [1., 0., 0., 1.];
    let args = vec![
        (
            "residual",
            floats(if stacked { vec![2, 1, 2] } else { vec![2, 2] }, &rows),
        ),
        ("router", floats([2, 2], &rows)),
        ("shared_router", floats([2], &[0., 0.])),
        ("shared_gate", floats([0, 2], &[])),
        ("shared_up", floats([0, 2], &[])),
        ("eps", f32_arg(1e-5)),
        ("routes", zeros(DType::U32, [2, 1])),
        ("scores", zeros(DType::F32, [2, 1])),
        ("normalized", zeros(DType::F32, [2, 2])),
        ("coefficient", zeros(DType::F32, [2])),
        ("shared_product", zeros(DType::F32, [2, 0])),
        ("keys", zeros(DType::F32, [2, 2])),
    ];
    let result = portable::<E>(
        spec,
        &dims,
        args,
        &[
            "routes",
            "scores",
            "normalized",
            "coefficient",
            "shared_product",
        ],
    );
    assert_eq!(read_words(&result["routes"]), [0, 1]);
    assert_eq!(read_floats(&result["scores"]), [1., 1.]);
    assert_eq!(read_floats(&result["normalized"]), rows);
    assert_eq!(read_floats(&result["coefficient"]), [0.5, 0.5]);
    assert!(read_floats(&result["shared_product"]).is_empty());
}

#[test]
fn plain_router_preserves_selection_with_zero_shared_width() {
    let f = Element::f32();
    check::<route_shared::Entry>(
        &route_shared::Spec {
            k: 1,
            normalize: true,
            a: f,
            nw: f,
            rw: f,
            srw: f,
            sgw: f,
            suw: f,
            has_norm: false,
            has_expert_scale: false,
            precision: PrecisionContract::Exact,
        },
        true,
    );
    check::<routed_route_shared::Entry>(
        &routed_route_shared::Spec {
            k: 1,
            normalize: true,
            a: f,
            nw: f,
            rw: f,
            srw: f,
            sgw: f,
            suw: f,
            has_norm: false,
            has_expert_scale: false,
            precision: PrecisionContract::Exact,
        },
        false,
    );
}
