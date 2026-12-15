//! Read-only observations of the actual selected launch sequence.
//! Protocol operations remain in the step graph and do not consume emission slots.

use crate::compile_bridge::LoweredKernelSource;
use crate::execution::{
    compile::{compile_for_device_with_options, CompilationError},
    dispatch::{eval_sym_expr, ExecutableManifest},
    PreparedCompiledKernel,
};
use seismic_lang::precision::PrecisionContract;
use seismic_lang::program::StagedBindings;
use seismic_loop_ir::SymExpr;
use seismic_operand::{
    DeviceSpec, ExecutableOperandRecipe, MatrixAtomSpec, MatrixScaleSupport, OperandView,
};
pub use seismic_schedule::ResourceResidency;
use seismic_schedule::{
    DispatchGrid, OnlineSoftmaxSplitRole, ScheduleProgramOptions, ScheduledKernel,
    ScheduledNodeKind, SplitReduceRole, StepNode,
};
use seismic_topology::BackendName;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A single specialization, stopping before native formation and submission.
pub struct Inspection(PreparedCompiledKernel);

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub batch_m: u32,
    pub exact: bool,
    pub admit_i8: bool,
}

pub fn compile(
    source: &str,
    entry: &str,
    bindings: &StagedBindings,
    target: &DeviceSpec,
    request: Options,
) -> Result<Inspection, CompilationError> {
    let batch_m = u64::from(request.batch_m);
    let mut options = ScheduleProgramOptions::for_device(target)
        .with_row_range(batch_m..batch_m + 1)
        .with_admit_quantized_act_i8(request.admit_i8);
    if request.exact {
        options = options.with_precision(PrecisionContract::Exact);
    }
    compile_for_device_with_options(
        source,
        entry,
        bindings,
        options.precision.clone(),
        target,
        &options,
    )
    .map(Inspection)
}

impl Inspection {
    pub fn entry_name(&self) -> &str {
        self.0.entry_name()
    }
    pub fn target(&self) -> BackendName {
        self.0.target()
    }
    pub fn admit(&self) -> String {
        format!("{:?}", self.0.artifact().precision())
    }
    pub fn manifest(&self) -> Option<&ExecutableManifest> {
        self.0.dispatch_layout().manifest.as_ref()
    }
    pub fn protocol_steps(&self) -> impl Iterator<Item = String> + '_ {
        self.0
            .protocol_graph()
            .nodes
            .iter()
            .map(|s| format!("{:?}", s.op))
    }
    pub fn launches(&self) -> impl ExactSizeIterator<Item = Launch<'_>> {
        self.0.launches()
    }
}

/// The program, dispatch and scheduled kernel share a single ordinal. Only
/// the owning prepared selection can construct that association.
#[derive(Clone, Copy)]
pub struct Launch<'a> {
    prepared: &'a PreparedCompiledKernel,
    kernel: &'a ScheduledKernel,
    index: usize,
}

impl PreparedCompiledKernel {
    pub fn launches(&self) -> impl ExactSizeIterator<Item = Launch<'_>> {
        let mut kernels =
            self.artifact()
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|node| match node {
                    StepNode::Kernel(kernel) => Some(kernel),
                    _ => None,
                });
        let count = self.lowered_kernels().len();
        assert_eq!(self.dispatch_layout().launches.len(), count);
        assert_eq!(kernels.clone().count(), count);
        (0..count).map(move |index| Launch {
            prepared: self,
            kernel: kernels.next().expect("checked launch count"),
            index,
        })
    }
}

impl<'a> Launch<'a> {
    pub fn ordinal(self) -> usize {
        self.index
    }
    pub fn is_authored(self) -> bool {
        self.prepared.artifact().is_authored()
    }
    pub fn target(self) -> &'a DeviceSpec {
        self.prepared.artifact().target()
    }
    pub(crate) fn kernel(self) -> &'a ScheduledKernel {
        self.kernel
    }
    pub(crate) fn source(self) -> &'a LoweredKernelSource {
        &self.prepared.lowered_kernels()[self.index]
    }
    pub fn text(self) -> &'a str {
        &self.source().source.text
    }
    pub fn cpu_c_source(self) -> Option<&'a str> {
        self.source()
            .cpu_c_source
            .as_ref()
            .map(|c| c.c_source.as_str())
    }
    pub fn spirv_words(self) -> Option<&'a [u32]> {
        self.source().spirv_words.as_deref()
    }
    pub fn resources(self) -> Option<ResourceResidency> {
        let [x, y, z] = self.kernel.block();
        self.kernel
            .budget()
            .residency(x.saturating_mul(y).saturating_mul(z), self.target())
    }
    pub fn plan(self) -> LaunchPlan {
        let index = self.index;
        let kernel = self.kernel();
        let dispatch = &self.prepared.dispatch_layout().launches[index];
        let resolved_grid = resolve_grid(&dispatch.grid, self.prepared);
        let dynamic_smem_bytes = dispatch.dynamic_smem_bytes;
        let mut kinds = Vec::new();
        let mut hardware_paths = Vec::new();
        let mut tiles = Vec::new();
        let mut contractions = Vec::new();

        if let Some(split) = kernel.online_softmax_split() {
            let role = match split.role {
                OnlineSoftmaxSplitRole::Partial => "Partial",
                OnlineSoftmaxSplitRole::Merge => "Merge",
            };
            hardware_paths.push(format!("SplitKv({role})"));
        }
        if let Some(sr) = kernel.split_reduce() {
            let role = match sr.role {
                SplitReduceRole::Partial => "Partial",
                SplitReduceRole::Merge => "Merge",
            };
            hardware_paths.push(format!(
                "SplitReduce({role},P={})",
                format_sym_expr(&sr.partitions)
            ));
        }
        if kernel.multi_row_warp_mapping().is_some() {
            hardware_paths.push("Mrw".to_string());
        }

        for node in &kernel.graph().nodes {
            match &node.kind {
                ScheduledNodeKind::ControlOrScalar { .. } => {
                    kinds.push("ControlOrScalar".to_string());
                }
                ScheduledNodeKind::ExactOrderedParallelOut {
                    parallel_output_axes,
                    ..
                } => {
                    kinds.push(format!(
                        "ExactOrderedParallelOut(axes={})",
                        parallel_output_axes.len()
                    ));
                    if !hardware_paths
                        .iter()
                        .any(|p| p == "ExactOrderedParallelOut")
                    {
                        hardware_paths.push("ExactOrderedParallelOut".to_string());
                    }
                }
                ScheduledNodeKind::Contract {
                    recipes,
                    tile_m,
                    tile_n,
                    tile_k,
                    stages,
                    use_cp_async,
                    streaming_loads,
                    smem_swizzle,
                    ..
                } => {
                    kinds.push("Contract".to_string());
                    tiles.push(TileReport {
                        tile_m: *tile_m,
                        tile_n: *tile_n,
                        tile_k: *tile_k,
                        stages: *stages,
                        use_cp_async: *use_cp_async,
                        streaming_loads: *streaming_loads,
                        smem_swizzle: smem_swizzle.is_some(),
                    });
                    let path_tag = classify_contract_path(recipes, kernel);
                    if !hardware_paths.contains(&path_tag) {
                        hardware_paths.push(path_tag);
                    }
                    contractions.push(build_contraction_trace(recipes));
                }
                ScheduledNodeKind::PartitionedReduce { merge, .. } => {
                    let parts = format_sym_expr(&merge.partitions);
                    kinds.push(format!("PartitionedReduce(parts={parts})"));
                    if kernel.online_softmax_split().is_none() && kernel.split_reduce().is_none() {
                        if kernel.flash_attention_mma().is_some() {
                            hardware_paths.push("FlashAttention".to_string());
                        } else {
                            hardware_paths.push("PartitionedReduce".to_string());
                        }
                    }
                }
                ScheduledNodeKind::ChunkedWy { chunk_size, .. } => {
                    kinds.push(format!("ChunkedWy(C={chunk_size})"));
                    hardware_paths.push(format!("Wy(C={chunk_size})"));
                }
                ScheduledNodeKind::MatrixChunkedWy { spec } => {
                    let spec = &spec.phases.tile;
                    kinds.push(format!(
                        "MatrixChunkedWy(C={},BV={},W<={})",
                        spec.chunk_c, spec.bv, spec.w_cap
                    ));
                    hardware_paths.push(format!("MatrixWy(C={},BV={})", spec.chunk_c, spec.bv));
                }
                ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                    kinds.push(format!("PreQuantizeActI8(g={})", spec.group_elems));
                    hardware_paths.push("PreQuantizeActI8".to_string());
                }
            }
        }

        if hardware_paths.is_empty() {
            hardware_paths.push("Scalar".to_string());
        }

        let grid = format_dispatch_grid(kernel.grid());
        let is_grid_collapsed = resolved_grid == Some([1, 1, 1]);

        let mrw = kernel.multi_row_warp_mapping().map(|m| MrwReport {
            tile_m: m.tile_m,
            tile_n: m.tile_n,
            rows_per_warp: m.rows_per_warp,
            subgroup_size: m.subgroup_size,
            segments: m.segments.len(),
        });
        let split_kv = kernel.online_softmax_split().map(|s| SplitKvReport {
            role: format!("{:?}", s.role),
            split_count: format_sym_expr(&s.split_count),
            exp_base: format!("{:?}", s.exp_base),
        });
        let split_reduce = kernel.split_reduce().map(|s| SplitReduceReport {
            role: format!("{:?}", s.role),
            partitions: format_sym_expr(&s.partitions),
            state_len: s.state_len,
        });

        let budget = kernel.budget();
        let block = kernel.block();
        LaunchPlan {
            index,
            kinds,
            hardware_paths,
            grid,
            resolved_grid,
            is_grid_collapsed,
            block,
            shared_bytes: budget.smem_bytes,
            dynamic_smem_bytes,
            regs_per_thread: budget.regs_per_thread,
            min_ctas_per_sm: budget.min_ctas_per_sm,
            required_subgroup_size: budget.required_subgroup_size,
            tiles,
            mrw,
            split_kv,
            split_reduce,
            prequant_acts: kernel.prequant_acts().len(),
            contractions,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LaunchPlan {
    pub index: usize,
    pub kinds: Vec<String>,
    pub hardware_paths: Vec<String>,
    pub grid: String,
    pub resolved_grid: Option<[u64; 3]>,
    pub is_grid_collapsed: bool,
    pub block: [u32; 3],
    pub shared_bytes: u32,
    pub dynamic_smem_bytes: u32,
    pub regs_per_thread: u32,
    pub min_ctas_per_sm: u32,
    pub required_subgroup_size: Option<u32>,
    pub tiles: Vec<TileReport>,
    pub mrw: Option<MrwReport>,
    pub split_kv: Option<SplitKvReport>,
    pub split_reduce: Option<SplitReduceReport>,
    pub prequant_acts: usize,
    pub contractions: Vec<ContractionTraceReport>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TileReport {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u8,
    pub use_cp_async: bool,
    pub streaming_loads: bool,
    pub smem_swizzle: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MrwReport {
    pub tile_m: u32,
    pub tile_n: u32,
    pub rows_per_warp: u32,
    pub subgroup_size: u32,
    pub segments: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitKvReport {
    pub role: String,
    pub split_count: String,
    pub exp_base: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitReduceReport {
    pub role: String,
    pub partitions: String,
    pub state_len: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContractionTraceReport {
    pub chosen_recipes: Vec<RecipeSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecipeSummary {
    pub tensor_id: u32,
    pub format: String,
    pub view: String,
    pub placement: String,
    pub mma: Option<String>,
    pub fold: Option<String>,
    pub bind_requirements: Vec<String>,
    pub exact_legal: bool,
}

fn classify_contract_path(
    recipes: &[(seismic_loop_ir::TensorId, ExecutableOperandRecipe)],
    kernel: &ScheduledKernel,
) -> String {
    if let Some(atom) = recipes.iter().find_map(|(_, r)| recipe_matrix_atom(r)) {
        return format!("Mma({})", format_matrix_atom(&atom));
    }
    if kernel.multi_row_warp_mapping().is_some() {
        if let Some((_, r)) = recipes
            .iter()
            .find(|(_, r)| !matches!(r.view(), OperandView::ScalarDecoded(_)))
        {
            return format!("Mrw({})", format_view(r.view()));
        }
        return "Mrw".to_string();
    }
    if let Some((_, r)) = recipes
        .iter()
        .find(|(_, r)| !matches!(r.view(), OperandView::ScalarDecoded(_)))
    {
        return format!("Contract({})", format_view(r.view()));
    }
    "ScalarContract".to_string()
}

fn build_contraction_trace(
    recipes: &[(seismic_loop_ir::TensorId, ExecutableOperandRecipe)],
) -> ContractionTraceReport {
    let chosen_recipes: Vec<RecipeSummary> = recipes
        .iter()
        .map(|(tid, r)| RecipeSummary {
            tensor_id: tid.0,
            format: r.format().name().to_string(),
            view: format_view(r.view()),
            placement: format!("{:?}", r.placement()),
            mma: recipe_matrix_atom(r).as_ref().map(format_matrix_atom),
            fold: r.fold().map(|f| {
                format!(
                    "g={}{}{}",
                    f.group_elems,
                    if f.has_min_bias { "+min" } else { "" },
                    if f.has_external_tensor_scale {
                        "+tscale"
                    } else {
                        ""
                    }
                )
            }),
            bind_requirements: r
                .bind_requirements()
                .iter()
                .map(|b| format!("{b:?}"))
                .collect(),
            exact_legal: r.exact_legal(),
        })
        .collect();

    ContractionTraceReport { chosen_recipes }
}

fn recipe_matrix_atom(recipe: &ExecutableOperandRecipe) -> Option<MatrixAtomSpec> {
    recipe
        .matrix_atom_contract()
        .map(|contract| contract.atom.clone())
        .or_else(|| recipe.mma().cloned())
}

fn format_matrix_atom(spec: &MatrixAtomSpec) -> String {
    let scale = match spec.scale_support {
        MatrixScaleSupport::None => "",
        MatrixScaleSupport::BlockScaled { .. } => " [blk]",
    };
    let sat = if spec.saturating_accumulation {
        " [sat]"
    } else {
        ""
    };
    format!(
        "{}x{}x{} {:?}x{:?}->{:?}{scale}{sat}",
        spec.m, spec.n, spec.k, spec.a, spec.b, spec.acc
    )
}

fn format_view(view: OperandView) -> String {
    match view {
        OperandView::DirectNative(elem) => format!("DirectNative({elem:?})"),
        OperandView::SwarPacked {
            bits,
            target,
            needs_prmt,
            ..
        } => format!(
            "SwarPacked({bits}b->{target:?}{})",
            if needs_prmt { "+prmt" } else { "" }
        ),
        OperandView::NativeUnpack { from, to } => format!("NativeUnpack({from:?}->{to:?})"),
        OperandView::QuantizeActivationNvFp4 => "QuantizeActivationNvFp4".into(),
        OperandView::QuantizeActivationI8 => "QuantizeActivationI8".into(),
        OperandView::ExactSignedI8 { code_multiplier } => {
            format!("ExactSignedI8(x{code_multiplier})")
        }
        OperandView::PackedLanes { lanes, carrier } => {
            format!("PackedLanes({lanes}x{carrier:?})")
        }
        OperandView::ScalarDecoded(dt) => format!("ScalarDecoded({dt:?})"),
    }
}

fn format_dispatch_grid(grid: &DispatchGrid) -> String {
    match grid {
        DispatchGrid::Direct([x, y, z]) => format!(
            "Direct([{}, {}, {}])",
            format_sym_expr(x),
            format_sym_expr(y),
            format_sym_expr(z)
        ),
        DispatchGrid::Indirect {
            command_tensor,
            max_grid: [x, y, z],
            ..
        } => format!(
            "Indirect(cmd=t{}, max=[{}, {}, {}])",
            command_tensor.0,
            format_sym_expr(x),
            format_sym_expr(y),
            format_sym_expr(z)
        ),
    }
}

fn format_sym_expr(expr: &SymExpr) -> String {
    match expr {
        SymExpr::Const(v) => v.to_string(),
        SymExpr::Param(v) => format!("p{}", v.0),
        SymExpr::Axis(a) => format!("ax{}", a.0),
        SymExpr::Extent { tensor, axis } => format!("t{}.d{axis}", tensor.0),
        SymExpr::Add(a, b) => format!("({} + {})", format_sym_expr(a), format_sym_expr(b)),
        SymExpr::Sub(a, b) => format!("({} - {})", format_sym_expr(a), format_sym_expr(b)),
        SymExpr::Mul(a, b) => format!("({} * {})", format_sym_expr(a), format_sym_expr(b)),
        SymExpr::FloorDiv(a, b) => {
            format!("floor({} / {})", format_sym_expr(a), format_sym_expr(b))
        }
        SymExpr::CeilDiv(a, b) => {
            format!("ceil({} / {})", format_sym_expr(a), format_sym_expr(b))
        }
        SymExpr::Max(a, b) => format!("max({}, {})", format_sym_expr(a), format_sym_expr(b)),
        SymExpr::Min(a, b) => format!("min({}, {})", format_sym_expr(a), format_sym_expr(b)),
    }
}

/// An indirect command or an unbound runtime extent has no static dispatch count.
fn resolve_grid(grid: &DispatchGrid, compiled: &PreparedCompiledKernel) -> Option<[u64; 3]> {
    let DispatchGrid::Direct([x, y, z]) = grid else {
        return None;
    };
    let dims = &compiled.bindings().known_dims;
    let layout = compiled.dispatch_layout();
    let mut vals = HashMap::new();
    for dim in &layout.explicit_dim_params {
        if let Some(n) = dims.get(&dim.name) {
            vals.insert(dim.val_id, i64::from(*n));
        }
    }
    let mut extents = HashMap::new();
    for extent in &layout.all_tensor_extents {
        if let Ok(value) = eval_sym_expr(&extent.expr, &vals, &extents) {
            extents.insert((extent.tensor_id, extent.axis), value);
        }
    }
    let eval = |expr| u64::try_from(eval_sym_expr(expr, &vals, &extents).ok()?).ok();
    Some([eval(x)?, eval(y)?, eval(z)?])
}
