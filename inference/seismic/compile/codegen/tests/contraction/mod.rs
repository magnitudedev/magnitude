//! Source fixtures shared by integration tests that inspect real contraction choices.

use seismic_lang::ids::RepresentationId;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{StagedBindings, check_module, monomorphize_entry, parse_module};
use seismic_loop_ir::compute::{Computation, lift::lift_monomorphized_entry};

/// Give each externally visible view an ABI ordinal before selecting a
/// particular lowering. Scratch is allocated by the selected realization.
pub fn external_ports(program: &Computation) -> Vec<seismic_schedule::planning::EntryPortBinding> {
    use seismic_loop_ir::{compute::ViewDecl, TensorRole};
    use seismic_schedule::planning::{EntryPortBinding, RegionPortTarget};
    program.views.iter().filter_map(|view| match view {
        ViewDecl::Physical { id, role, .. } if *role != TensorRole::Scratch => {
            let name = format!("arg_{}", id.0);
            Some(EntryPortBinding {
                local_tensor: *id,
                port_name: name.clone(),
                target: RegionPortTarget::External { name, is_mut: *role != TensorRole::Input },
            })
        }
        _ => None,
    }).collect()
}

pub fn lift(
    source: &str,
    entry: &str,
    bindings: StagedBindings,
    precision: PrecisionContract,
) -> Computation {
    let ast = parse_module(source).expect("parse test program");
    let checked = check_module(source, &ast).expect("check test program");
    let mono = monomorphize_entry(&checked, entry, bindings, precision).expect("instantiate");
    lift_monomorphized_entry(&mono).expect("lift").program
}

/// A symbolic dimension is left to the dispatch ABI. Static sizes exercise
/// tail handling and alignment without a runtime assumption about the extent.
pub fn linear(
    [m, n, k]: [&str; 3],
    x: RepresentationId,
    w: RepresentationId,
    y: RepresentationId,
    precision: PrecisionContract,
) -> Computation {
    let dims: String = [m, n, k]
        .into_iter()
        .filter(|d| matches!(*d, "M" | "N" | "K"))
        .map(|d| format!("dim {d}, "))
        .collect();
    let source = format!(r#"
fn linear<{dims}A: Float, W: Numeric, Y: Float>(
    x: &[{m}, {k}] A,
    w: &[{n}, {k}] W,
    y: &mut [{m}, {n}] Y,
) {{
    par for (row, col) in (0..{m}, 0..{n}) {{
        let acc: f32 = contract for t in 0..{k} {{ (x[row, t], w[col, t]) }};
        y[row, col] = Y(acc);
    }}
}}
"#);
    let mut bindings = StagedBindings::default();
    bindings.reprs.insert("A".into(), x);
    bindings.reprs.insert("W".into(), w);
    bindings.reprs.insert("Y".into(), y);
    lift(&source, "linear", bindings, precision)
}
