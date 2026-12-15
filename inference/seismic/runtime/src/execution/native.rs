//! An explicitly selected user shader implements an entire checked entry.
//! It uses normal device formation, binding, launch validation and retirement.
//! Its body is opaque to Seismic and carries no optimizer or precision proof.
use std::collections::BTreeSet;
use std::fmt::Write;
use std::sync::Arc;

use seismic_codegen::{lower::LoweringContext, DirectLaunchAbi};
use seismic_lang::native_name::native_macro;
use seismic_lang::program::{
    native::NativeDeclaration, result_port_name, CheckedProgram, StagedBindings,
};
use seismic_lang::registry::{representation_info, BackendName};
use seismic_loop_ir::compute::lift::lower_nat_expr;
use seismic_loop_ir::compute::to_loop_ir::{
    lower_computation_to_loop_ir_with_meta, LoweredComputation,
};
use seismic_loop_ir::SymExpr;
use seismic_native_target::{ProgramEntry, ProgramSource};
use seismic_schedule::planning::{ComposedRegion, ProtocolGraph};
use seismic_schedule::{CompiledArtifact, PlanBuilder, ScheduleProgramOptions};
use sha2::{Digest, Sha256};

use super::compile::{self, CompilationError, FormedCompiledKernel, LiftedRegionEntry};
use super::dispatch::device_index_cache;
use super::ValidatedIndexCache;
use super::{DeviceSpec, PreparedCompiledKernel};
use crate::compile_bridge::{
    backend_name_from_device_spec, CompileBridgeError, FormationTarget,
    LoweredKernelSource, ProgramPayload,
};

pub fn form_for_device(
    device: &Arc<crate::api::device::DeviceInner>,
    program: &CheckedProgram,
    entry_name: &str,
    expanded_source: &str,
    bindings: &StagedBindings,
) -> Result<FormedCompiledKernel, CompilationError> {
    let prepared = prepare(
        program,
        entry_name,
        expanded_source,
        bindings,
        device.device_spec(),
        device_index_cache(device),
    )?;
    compile::form_prepared(FormationTarget::Opened(device), prepared)
}

fn prepare(
    program: &CheckedProgram,
    entry_name: &str,
    expanded_source: &str,
    bindings: &StagedBindings,
    target: &DeviceSpec,
    index_cache: Arc<ValidatedIndexCache>,
) -> Result<PreparedCompiledKernel, CompilationError> {
    let backend = backend_name_from_device_spec(target);
    let invalid = |reason: &str| CompilationError::UnsupportedTarget {
        backend,
        reason: reason.into(),
    };
    let dialect = match backend {
        BackendName::Metal => Dialect::Metal,
        BackendName::Cuda => Dialect::Cuda,
        _ => {
            return Err(invalid(
                "explicit native source requires a Metal or CUDA target",
            ));
        }
    };
    let declaration = program
        .native()
        .get(&(entry_name.to_owned(), backend))
        .ok_or_else(|| invalid("no native declaration for this entry and backend"))?;
    let entry = &program.entries()[entry_name];
    if entry.exact_floors().whole_entry || !entry.exact_floors().exact_targets.is_empty() {
        return Err(invalid(
            "opaque native source cannot certify exact observables",
        ));
    }
    let options = ScheduleProgramOptions::for_device(target);
    let authored = AuthoredEntry {
        dialect,
        program,
        declaration,
        expanded_source,
    };
    compile::prepare_entry(
        compile::EntrySource::Authored(authored),
        entry_name,
        bindings,
        options.precision.clone(),
        target,
        &options,
        index_cache,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dialect {
    Metal,
    Cuda,
}

#[derive(Clone, Copy)]
pub(crate) struct AuthoredEntry<'a> {
    dialect: Dialect,
    pub(crate) program: &'a CheckedProgram,
    declaration: &'a NativeDeclaration,
    expanded_source: &'a str,
}

impl AuthoredEntry<'_> {
    pub(crate) fn hash_into(self, h: &mut Sha256) {
        h.update(b"seismic.authored-entry\0");
        h.update((self.expanded_source.len() as u64).to_le_bytes());
        h.update(self.expanded_source.as_bytes());
    }

    pub(crate) fn realize(
        self,
        composed: &ComposedRegion,
        entry: &LiftedRegionEntry,
        target: &DeviceSpec,
    ) -> Result<(CompiledArtifact, LoweredComputation, ProtocolGraph), CompilationError> {
        let invalid = |reason: String| CompilationError::UnsupportedTarget {
            backend: backend_name_from_device_spec(target),
            reason,
        };
        if !entry.lifted.check_sites.is_empty() {
            return Err(invalid(
                "opaque native source cannot report conditional language failures".into(),
            ));
        }
        let protocol =
            compile::checked_protocol(&composed.program).map_err(CompilationError::Schedule)?;
        if !protocol.nodes.is_empty() || !composed.program.lease_params.is_empty() {
            return Err(invalid(
                "native declarations cannot implement protocol actions".into(),
            ));
        }
        let lowered = lower_computation_to_loop_ir_with_meta(&composed.program)
            .map_err(|e| invalid(format!("cannot lower native entry ABI: {e:?}")))?;
        if lowered
            .program
            .tensors
            .iter()
            .any(|t| t.role == seismic_loop_ir::TensorRole::Scratch)
        {
            return Err(invalid(
                "native declarations cannot bind compiler-private scratch".into(),
            ));
        }
        let remap = &composed.instances[0].val_remap;
        let axis = |n| {
            lower_nat_expr(n, &entry.mono_entry.arena, &entry.lifted.symbols)
                .map(|e| compile::remap_sym_expr(&e, remap))
                .map_err(CompilationError::Lift)
        };
        let mut launches = Vec::with_capacity(self.declaration.launches.len());
        for launch in &self.declaration.launches {
            let [x, y, z] = launch.groups;
            launches.push((launch, [axis(x)?, axis(y)?, axis(z)?]));
        }
        let artifact = PlanBuilder::authored_entry(&lowered.program, target.clone(), launches)
            .map_err(invalid)?;
        Ok((artifact, lowered, protocol))
    }

    /// Macro values refer to the physical binding map produced by region
    /// formation. Neither declaration order nor a source tensor id is a slot.
    pub(crate) fn emit(
        self,
        name: &str,
        composed: &ComposedRegion,
        entry: &LiftedRegionEntry,
        ctx: &LoweringContext,
        abi: DirectLaunchAbi,
    ) -> Result<Vec<LoweredKernelSource>, CompilationError> {
        let error = |detail| {
            CompilationError::Codegen(CompileBridgeError::AbiMismatch {
                entry_name: name.to_owned(),
                detail,
            })
        };
        let mut text = match self.dialect {
            Dialect::Metal => String::from("#include <metal_stdlib>\nusing namespace metal;\n"),
            Dialect::Cuda => cuda_parameters(abi, ctx),
        };
        let mut names = BTreeSet::new();
        let mut define = |key: String, value: String| {
            let key = key.to_ascii_uppercase();
            if !names.insert(key.clone()) {
                return Err(error(format!("ambiguous native ABI macro SEISMIC_{key}")));
            }
            writeln!(text, "#define SEISMIC_{key} {value}").expect("append to shader text");
            Ok(())
        };
        define("BUFFER_WORDS".into(), abi.buffer_count.to_string())?;
        let buffer = |port: &str| {
            composed
                .external_tensors
                .get(port)
                .and_then(|tid| ctx.abi.tensor_ordinals.get(tid))
                .map(usize::to_string)
                .ok_or_else(|| error(format!("{port} has no direct buffer")))
        };
        let remap = &composed.instances[0].val_remap;
        let word = |id| {
            remap
                .get(&id)
                .and_then(|v| ctx.abi.param_words.get(v))
                .map(|i| format!("(seismic_words[{i}])"))
                .ok_or_else(|| error(format!("missing word for {id:?}")))
        };
        // Authored element helpers select storage from the same concrete
        // representation that was bound during monomorphization.
        for (name, &repr) in &entry.bindings.reprs {
            let kind = native_macro(representation_info(repr).representation);
            define(format!("ELEMENT_{name}_REPRESENTATION_{kind}"), "1".into())?;
        }
        for p in entry
            .mono_entry
            .schema
            .parameters
            .iter()
            .filter(|p| p.present)
        {
            if let Some(&id) = entry.lifted.param_scalars.get(&p.id) {
                define(format!("PARAM_{}", p.name), word(id)?)?;
            } else {
                define(format!("BUFFER_{}", p.name), buffer(&p.name)?)?;
            }
        }
        for i in 0..entry.lifted.result_tensors.len() {
            define(format!("RESULT_{i}_BUFFER"), buffer(&result_port_name(i))?)?;
        }
        for d in &entry.mono_entry.schema.dimensions {
            let value = match entry.lifted.symbols.get(&d.symbol) {
                Some(SymExpr::Param(id)) => word(*id)?,
                Some(SymExpr::Const(n)) => format!("{n}ul"),
                _ => return Err(error(format!("dimension {} has no direct word", d.name))),
            };
            define(format!("DIM_{}", d.name), value)?;
        }
        text.push_str(self.expanded_source);
        Ok(self
            .declaration
            .launches
            .iter()
            .map(|launch| {
                let payload = ProgramPayload::Text(text.clone());
                let source_digest = LoweredKernelSource::compute_source_digest(
                    &payload,
                    None,
                    None,
                    launch.shared_bytes,
                    false,
                    self.dialect == Dialect::Metal,
                    Default::default(),
                );
                LoweredKernelSource {
                    barrier_sites: None,
                    source: ProgramSource {
                        text: text.clone(),
                        entries: vec![ProgramEntry {
                            symbol: launch.kernel.clone(),
                            group_size: Some(launch.group_extent),
                            constants: vec![],
                        }],
                    },
                    payload,
                    source_digest,
                    spirv_words: None,
                    cpu_c_source: None,
                    static_smem_bytes: 0,
                    dynamic_smem_bytes: launch.shared_bytes,
                    disable_fmad: false,
                    require_safe_math: self.dialect == Dialect::Metal,
                    subgroup_mode: Default::default(),
                    used_origin_aligned_16b: Default::default(),
                }
            })
            .collect())
    }
}

/// Same argument order as CUDA direct dispatch. The final pointer is reserved
/// by that ABI. Returned leaves use their own bound buffers, including scalars.
fn cuda_parameters(abi: DirectLaunchAbi, ctx: &LoweringContext) -> String {
    use seismic_loop_ir::StorageAccess;
    let mut writable = vec![false; abi.buffer_count];
    for (&tensor, &ordinal) in &ctx.abi.tensor_ordinals {
        writable[ordinal] |= matches!(
            ctx.index.tensor_access(tensor),
            Some(StorageAccess::DeviceReadWrite | StorageAccess::Slab { writable: true })
        );
    }
    let mut params = String::new();
    for (index, writable) in writable.into_iter().enumerate() {
        let qualifier = if writable { "" } else { "const " };
        write!(params, "{qualifier}unsigned char *seismic_buffer_{index}, ").unwrap();
    }
    format!(
        "struct seismic_words_t {{ unsigned long long w[{}]; }};\n\
         #define seismic_words (seismic_words_value.w)\n\
         #define SEISMIC_PTR_(index) seismic_buffer_##index\n\
         #define SEISMIC_PTR(index) SEISMIC_PTR_(index)\n\
         #define SEISMIC_KERNEL_PARAMS {params}seismic_words_t seismic_words_value, unsigned long long *seismic_scalar_results\n",
        abi.word_count.max(1)
    )
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::eval_sym_expr;
    use super::*;
    use crate::compile_bridge::{cuda_device_spec_from_props, metal_device_spec_from_props};
    use seismic_lang::program::{check_module, parse_module};
    use seismic_schedule::DispatchGrid;
    use std::collections::HashMap;

    const SOURCE: &str = r#"
        fn native_add<dim N>(x: &[N] f32) -> [N] f32 {
            par for i in 0..N { x[i] + 1.0 }
        }
        native native_add for metal from "add.metal" {
            launch add_kernel {
                threadgroups(ceil_div(N, 32), 1, 1);
                threads_per_threadgroup(32, 1, 1);
            }
        }
        native native_add for cuda from "add.cu" {
            launch add_kernel {
                threadgroups(ceil_div(N, 64), 1, 1);
                threads_per_threadgroup(64, 1, 1);
            }
        }
    "#;

    #[test]
    fn authored_launch_cannot_erase_an_unused_failing_expression() {
        let source = SOURCE.replace("x: &[N] f32", "x: &[N] f32, d: i32")
            .replace("par for i", "let unused = 42 / d; par for i");
        let program = check_module(&source, &parse_module(&source).unwrap()).unwrap();
        let result = prepare(
            &program, "native_add", "", &StagedBindings::default(),
            &metal_device_spec_from_props(None, false), Arc::new(ValidatedIndexCache::new()),
        );
        assert!(matches!(result, Err(CompilationError::UnsupportedTarget { reason, .. })
            if reason.contains("conditional language failures")));
    }

    #[test]
    fn authored_element_selection_tracks_checked_specialization() {
        let source = include_str!("../../../examples/native/elementwise.seismic");
        let program = check_module(source, &parse_module(source).unwrap()).unwrap();
        let target = metal_device_spec_from_props(None, false);
        for name in ["f16", "bf16", "f32"] {
            let mut bindings = StagedBindings::default();
            bindings.reprs.insert(
                "E".into(),
                seismic_lang::registry::representation(name).unwrap(),
            );
            let prepared = prepare(
                &program,
                "read_first",
                include_str!("../../../examples/native/metal/read_first.metal"),
                &bindings,
                &target,
                Arc::new(ValidatedIndexCache::new()),
            )
            .unwrap();
            let source = &prepared.lowered_kernels()[0].source.text;
            let marker = format!(
                "#define SEISMIC_ELEMENT_E_REPRESENTATION_{} 1",
                name.to_ascii_uppercase()
            );
            assert_eq!(
                source
                    .lines()
                    .filter(|line| line.starts_with("#define SEISMIC_ELEMENT_E_REPRESENTATION_"))
                    .collect::<Vec<_>>(),
                [marker.as_str()]
            );
        }
    }

    #[test]
    fn authored_launch_uses_shared_abi_and_asset_identity() {
        let program = check_module(SOURCE, &parse_module(SOURCE).unwrap()).unwrap();
        let prepare_asset = |source: &str, spec: &DeviceSpec| {
            prepare(
                &program,
                "native_add",
                source,
                &StagedBindings::default(),
                spec,
                Arc::new(ValidatedIndexCache::new()),
            )
            .unwrap()
        };
        let metal = metal_device_spec_from_props(None, false);
        let body = r#"kernel void add_kernel(
            device const float *x [[buffer(SEISMIC_BUFFER_X)]],
            device float *out [[buffer(SEISMIC_RESULT_0_BUFFER)]],
            constant ulong *seismic_words [[buffer(SEISMIC_BUFFER_WORDS)]],
            uint i [[thread_position_in_grid]]) {
            if (i < SEISMIC_DIM_N) out[i] = x[i] + 1.0;
        }"#;
        let original = prepare_asset(body, &metal);
        let changed = prepare_asset(&body.replace("1.0", "2.0"), &metal);
        let cuda = prepare_asset(
            r#"extern "C" __global__ void add_kernel(SEISMIC_KERNEL_PARAMS) {
                auto x = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_X));
                auto out = reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_RESULT_0_BUFFER));
                unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < SEISMIC_DIM_N) out[i] = x[i] + 1.0f;
            }"#,
            &cuda_device_spec_from_props(None, Some((8, 0))),
        );
        for (prepared, width) in [(&original, 32), (&cuda, 64)] {
            assert!(prepared.artifact().is_authored());
            let layout = prepared.dispatch_layout();
            assert_eq!(layout.launches.len(), 1);
            assert_eq!(layout.launches[0].block, [width, 1, 1]);
            let DispatchGrid::Direct(axes) = &layout.launches[0].grid else {
                panic!("expected direct launch")
            };
            let x = layout.tensor_params.iter().find(|t| t.name == "x").unwrap();
            let y = layout
                .tensor_params
                .iter()
                .find(|t| t.name == result_port_name(0))
                .unwrap();
            let SymExpr::Param(n) = x.extents[0] else {
                panic!("expected input dimension")
            };
            let word = layout
                .param_words
                .iter()
                .find(|(v, _, _)| *v == n)
                .unwrap()
                .2;
            let grid_x =
                eval_sym_expr(&axes[0], &HashMap::from([(n, 65)]), &HashMap::new()).unwrap();
            assert_eq!(grid_x, 65_u32.div_ceil(width) as i64);
            let source = &prepared.lowered_kernels()[0].source;
            assert_eq!(source.entries[0].symbol, "add_kernel");
            assert!(source
                .text
                .contains(&format!("#define SEISMIC_BUFFER_X {}\n", x.buffer_ordinal)));
            assert!(source.text.contains(&format!(
                "#define SEISMIC_RESULT_0_BUFFER {}\n",
                y.buffer_ordinal
            )));
            assert!(source.text.contains(&format!(
                "#define SEISMIC_BUFFER_WORDS {}\n",
                layout.buffer_count
            )));
            assert!(source
                .text
                .contains(&format!("#define SEISMIC_DIM_N (seismic_words[{word}])")));
        }
        assert!(cuda.lowered_kernels()[0]
            .source
            .text
            .contains("#define SEISMIC_KERNEL_PARAMS"));
        assert_ne!(
            original.lowered_kernels()[0].source_digest,
            changed.lowered_kernels()[0].source_digest
        );
        let old = original.dispatch_layout().manifest.as_ref().unwrap();
        let new = changed.dispatch_layout().manifest.as_ref().unwrap();
        assert_ne!(old.compile_equiv_digest, new.compile_equiv_digest);
        assert_eq!(old.graph_compat_digest, new.graph_compat_digest);
    }
}
