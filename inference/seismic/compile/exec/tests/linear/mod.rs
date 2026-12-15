use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::{StagedBindings, check_module, monomorphize_entry, parse_module};
use seismic_loop_ir::compute::lift::lift_monomorphized_entry;
use seismic_operand::DeviceSpec;
use seismic_schedule::{CompiledArtifact, ScheduleProgramOptions};
use std::sync::Arc;

/// The direct-launch tests share a typed contraction with the dimensions M, N, K.
pub fn inspect(
    x: seismic_lang::ids::RepresentationId,
    w: seismic_lang::ids::RepresentationId,
    precision: PrecisionContract,
    device: &DeviceSpec,
    [m, n, k]: [usize; 3],
) -> (Arc<CompiledArtifact>, seismic_loop_ir::LoopProgram, seismic_codegen::lower::LoweringContext) {
    let source = format!(r#"
fn linear<A: Float, W: Numeric>(
    x: &[{m}, {k}] A, weight: &[{n}, {k}] W, y: &mut [{m}, {n}] f32,
) {{
    par for (row, col) in (0..{m}, 0..{n}) {{
        let value: f32 = contract for t in 0..{k} {{ (x[row, t], weight[col, t]) }};
        y[row, col] = value;
    }}
}}
"#);
    let ast = parse_module(&source).expect("parse linear");
    let checked = check_module(&source, &ast).expect("check linear");
    let mut bindings = StagedBindings::default();
    bindings.reprs.insert("A".into(), x);
    bindings.reprs.insert("W".into(), w);
    let mono = monomorphize_entry(&checked, "linear", bindings, precision.clone())
        .expect("instantiate linear");
    let lifted = lift_monomorphized_entry(&mono).expect("lift linear");
    let options = ScheduleProgramOptions::for_device(device)
        .with_precision(precision)
        .with_row_range(m as u64..m as u64 + 1);
    let (artifact, lowered, _, context) =
        seismic_runtime::execution::compile::inspect_program(&lifted.program, device, &options)
            .expect("compile linear");
    (artifact, lowered.program, context)
}
