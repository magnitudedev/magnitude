//! Prepare ordinary engine entries against physical or offline target capabilities.
//! Tests using this module exercise real scheduling, lowering and binary validation.
#![allow(dead_code)]

use seismic::kernel::{
    DeviceSpec, KernelEntry, PreparedCompiledKernel, RowRegime, StagedBindings,
};
use seismic::{BackendName, PrecisionContract};
use seismic_runtime::execution::compile_for_device_with_regime;
use seismic_runtime::compile_bridge::{
    cuda_device_spec_from_props, metal_device_spec_from_props, vulkan_device_spec_from_props,
    x86_64_baseline_device_spec,
};
use std::sync::Arc;

pub fn floor(backend: BackendName) -> DeviceSpec {
    match backend {
        BackendName::Cuda => cuda_device_spec_from_props(None, Some((8, 0))),
        BackendName::Metal => metal_device_spec_from_props(None, false),
        BackendName::Vulkan => vulkan_device_spec_from_props(None),
        BackendName::Cpu => x86_64_baseline_device_spec(None),
    }
}

pub fn compile(
    target: &DeviceSpec,
    source: &str,
    name: &str,
    bindings: &StagedBindings,
    precision: PrecisionContract,
    regime: RowRegime,
) -> PreparedCompiledKernel {
    let program = compile_for_device_with_regime(source, name, bindings, precision, target, regime)
        .unwrap_or_else(|error| {
            panic!(
                "{name} for {:?} with {bindings:?}: {error}",
                target.dialect_floor()
            )
        });
    validate(target, name, &program);
    program
}

pub(super) fn validate(target: &DeviceSpec, name: &str, program: &PreparedCompiledKernel) {
    seismic::fixtures::formation::validate(target, name, program);
    if program.target() == BackendName::Vulkan {
        for (i, kernel) in program.lowered_kernels().iter().enumerate() {
            let words = kernel.payload.as_spirv_words().expect("Vulkan emits SPIR-V");
            seismic_vulkan::formation::validate(words)
                .unwrap_or_else(|error| panic!("{name} launch {i}: {error}"));
        }
    }
}

pub fn prepare<E: KernelEntry>(target: &DeviceSpec, spec: &E::Spec) -> PreparedCompiledKernel {
    compile(
        target,
        E::SOURCE_MODULE,
        E::ENTRY_NAME,
        &E::encode_spec(spec),
        E::spec_precision(spec).clone(),
        RowRegime::General,
    )
}

pub fn vulkan<E: KernelEntry>(spec: &E::Spec) -> Arc<PreparedCompiledKernel> {
    Arc::new(prepare::<E>(&floor(BackendName::Vulkan), spec))
}

use seismic::Element;
use seismic_lang::program::{
    check_module, parse_module, CheckedKernelEntry, CheckedProgram, ConstTy, ConstValue, ReprBound,
    StagedParam,
};

pub fn corpus() -> impl Iterator<Item = (&'static str, CheckedProgram)> {
    magnitude_kernels::entries::SOURCE_MODULES
        .iter()
        .map(|&(path, source)| {
            let ast = parse_module(source).unwrap_or_else(|e| panic!("{path}: {e:?}"));
            (
                source,
                check_module(source, &ast).unwrap_or_else(|e| panic!("{path}: {e:?}")),
            )
        })
}

/// Choose actual staged values, leaving inference-time dimensions symbolic.
/// Explicit requests below override the values under test.
pub fn base(entry: &CheckedKernelEntry) -> StagedBindings {
    let mut b = StagedBindings::default();
    for param in entry.staged_params() {
        match param {
            StagedParam::Dim { .. } => {}
            StagedParam::Const {
                name,
                ty,
                optional,
                default,
                ..
            } => {
                if *optional {
                    continue;
                }
                let v = default.clone().unwrap_or_else(|| match ty {
                    ConstTy::Bool => ConstValue::Bool(false),
                    ConstTy::I32 => ConstValue::I32(4),
                    ConstTy::U32 => ConstValue::U32(4),
                    ConstTy::U64 => ConstValue::U64(4),
                    ConstTy::F32Bits => ConstValue::from_f32(1.),
                    ConstTy::Enum { name, .. } => ConstValue::EnumVariant {
                        enum_name: name.clone(),
                        ordinal: 0,
                    },
                });
                b.consts.insert(name.clone(), v);
            }
            StagedParam::Repr { name, bound } => {
                let id = match bound {
                    ReprBound::Exact(id) => *id,
                    ReprBound::QuantizedOnly => Element::named("gguf_q8_0").unwrap().id(),
                    _ => Element::f16().id(),
                };
                b.reprs.insert(name.clone(), id);
            }
        }
    }
    for name in entry.optional_ports() {
        let present = matches!(
            (entry.decl().name.as_str(), name.as_str()),
            (
                "attention_project",
                "query_weight"
                    | "query_out"
                    | "key_weight"
                    | "key_out"
                    | "value_weight"
                    | "value_out"
            ) | ("attention_append" | "attention_kv", "fresh_v" | "history_v")
        );
        b.optional_ports.insert(name.clone(), present);
    }
    b
}

pub fn bindings<E: KernelEntry>() -> StagedBindings {
    let source = E::SOURCE_MODULE;
    let module = check_module(source, &parse_module(source).unwrap()).unwrap();
    base(&module.entries()[E::ENTRY_NAME])
}

pub fn form<E: KernelEntry>(
    target: &DeviceSpec,
    bindings: &StagedBindings,
    regime: RowRegime,
) -> PreparedCompiledKernel {
    compile(
        target,
        E::SOURCE_MODULE,
        E::ENTRY_NAME,
        bindings,
        PrecisionContract::default(),
        regime,
    )
}

pub fn constrained_vulkan(threads: u32, smem: u32) -> DeviceSpec {
    let (id, caps, mut limits, dialect, hierarchy) = floor(BackendName::Vulkan).into_parts();
    limits.max_threads_per_cta = threads;
    limits.max_local_size = limits.max_local_size.map(|axis| axis.min(threads));
    limits.max_smem_bytes_per_cta = smem;
    limits.max_static_smem_bytes_per_cta = smem;
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap()
}

/// A device with a fixed wave size and an optional, explicitly enumerated
/// cooperative matrix instruction. A large workgroup limit alone cannot
/// authorize that instruction.
pub fn vulkan_profile(threads: u32, smem: u32, width: u32, matrix: bool) -> DeviceSpec {
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
        SubgroupContract,
    };
    let (id, mut caps, limits, dialect, hierarchy) = constrained_vulkan(threads, smem).into_parts();
    caps.subgroup = SubgroupContract::GuaranteedFixed(width);
    caps.matrix_atoms.clear();
    if matrix {
        caps.matrix_atoms.push(MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(width),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        });
    }
    DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap()
}

/// Complete dimension facts for an offline plan. Zero is significant for
/// absent optional ports and for a fully rotary attention head.
pub fn shape_bindings<E: KernelEntry>(spec: &E::Spec, dims: &[(&str, u32)]) -> StagedBindings {
    let mut b = E::encode_spec(spec);
    for &(name, value) in dims {
        assert!(
            b.known_dims.insert(name.into(), value).is_none(),
            "duplicate {name}"
        );
    }
    b
}

pub struct SelectedWorkspace {
    pub program: PreparedCompiledKernel,
    pub padded_bytes: u64,
    pub sizing_time: std::time::Duration,
}

/// Check geometry and size the selected dispatch without constructing its
/// physical tensors. Compilation precedes the timed scratch query.
pub fn selected_workspace<E: KernelEntry>(
    target: &DeviceSpec,
    spec: &E::Spec,
    row_dimension: &str,
    dims: &[(&str, u32)],
    ports: &[(&str, &[u32])],
) -> SelectedWorkspace {
    use seismic_runtime::execution::eval_sym_expr;
    use seismic_schedule::DispatchGrid;
    use std::collections::HashMap;

    let bindings = shape_bindings::<E>(spec, dims);
    let name = E::ENTRY_NAME;
    // A regime's representative can be quite different from the geometry
    // under test. A singleton row range also covers large prefill batches
    // beyond the built-in Prefill range.
    let rows = u64::from(bindings.known_dims[row_dimension]);
    let precision = E::spec_precision(spec).clone();
    let options = seismic_schedule::ScheduleProgramOptions::for_device(target)
        .with_precision(precision.clone())
        .with_row_range(rows..rows + 1);
    let program = seismic_runtime::execution::compile_for_device_with_options(
        E::SOURCE_MODULE,
        name,
        &bindings,
        precision,
        target,
        &options,
    )
    .unwrap_or_else(|e| panic!("{name} at {dims:?} for {:?}: {e}", target.dialect_floor()));
    validate(target, name, &program);
    let layout = program.dispatch_layout();
    assert!(
        !layout.launches.is_empty(),
        "{name} requires physical launches"
    );
    let vals = layout
        .inferred_dim_params
        .iter()
        .chain(&layout.explicit_dim_params)
        .map(|d| (d.val_id, i64::from(bindings.known_dims[&d.name])))
        .chain(layout.elided_dim_vals.iter().map(|&v| (v, 0)))
        .collect::<HashMap<_, _>>();
    let mut extents = HashMap::new();
    for tensor in &layout.tensor_params {
        for (axis, expr) in tensor.extents.iter().enumerate() {
            let extent = eval_sym_expr(expr, &vals, &extents)
                .unwrap_or_else(|e| panic!("{name} {}[{axis}]: {e}", tensor.name));
            assert!(extent >= 0, "{name} {}[{axis}] = {extent}", tensor.name);
            extents.insert((tensor.tensor_id, axis), extent);
        }
    }
    for &(port, shape) in ports {
        let tensor = layout
            .tensor_params
            .iter()
            .find(|t| t.name == port)
            .unwrap_or_else(|| panic!("{name} missing {port}"));
        assert_eq!(tensor.extents.len(), shape.len(), "{name} {port} rank");
        for (axis, &dim) in shape.iter().enumerate() {
            assert_eq!(
                extents[&(tensor.tensor_id, axis)],
                i64::from(dim),
                "{name} {port}[{axis}]"
            );
        }
    }
    for launch in &layout.launches {
        let grid = match &launch.grid {
            DispatchGrid::Direct(grid) => grid,
            DispatchGrid::Indirect { max_grid, .. } => max_grid,
        };
        for (axis, expr) in grid.iter().enumerate() {
            let groups = eval_sym_expr(expr, &vals, &extents).unwrap();
            let limit = i64::from(target.limits().max_grid_dim[axis]);
            assert!(
                (1..=limit).contains(&groups),
                "{name} grid[{axis}]={groups} vs limit {limit}"
            );
        }
    }
    let start = std::time::Instant::now();
    let padded_bytes = layout
        .scratch_padded_bytes(&vals, &extents)
        .unwrap_or_else(|e| panic!("{name} at {dims:?}: {e}"));
    let sizing_time = start.elapsed();
    eprintln!("{name} at {dims:?}: {padded_bytes} B in {sizing_time:?}");
    SelectedWorkspace {
        program,
        padded_bytes,
        sizing_time,
    }
}
