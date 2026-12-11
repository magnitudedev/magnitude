//! What a device's recorded graphs hold ([`GraphCost::Chunked`]): the
//! driver's command memory per launch, measured once per device in a
//! process, and the argument chunks the backend packs their blocks into
//! ([`seismic_native_target::graph_cost::argument_bytes`]).
//!
//! The command memory is measured as the graphs' own is
//! (`DirectGraphBuilder::instantiate`): the growth of the device heap's
//! usage across recording that no block explains, here over [`LAUNCHES`]
//! launches of an empty pipeline recorded into one graph, each as a
//! sealed submission's launch is.

use crate::device::{Device, ARGUMENT_CHUNK_BYTES};
use crate::direct::{argument_block_bytes, DirectGraphBuilder, DirectLaunch};
use crate::direct_module::{DirectModule, DirectSpirvEntry};
use crate::VulkanPrograms;
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::graph_cost::GraphCost;
use seismic_native_target::ProgramEntry;
use std::collections::BTreeMap;
use std::sync::Mutex;

/// The launches the command memory is measured over: as many as a chunk
/// holds of the least argument block, so their blocks fill a whole chunk.
const LAUNCHES: u64 = ARGUMENT_CHUNK_BYTES / argument_block_bytes(0, 0);

/// What a device's recorded graphs are charged at before [`graph_cost`]
/// measured its command memory: a bound above what devices measured so far
/// took (those measured took none a launch), beside the backend's own
/// argument chunks, so what is planned at it still fits once the device's
/// own cost is read.
pub const UNMEASURED: GraphCost = GraphCost::Chunked { launch: 1 << 10, chunk: ARGUMENT_CHUNK_BYTES };

/// Minimal valid SPIR-V 1.6 empty compute shader with specialization constants
/// `SpecId` 0, 1, 2 bound to `BuiltIn WorkgroupSize`.
pub(crate) fn empty_compute_spirv() -> Vec<u32> {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_CAPABILITY: u32 = 17;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_DECORATE: u32 = 71;
    const OP_LABEL: u32 = 248;
    const OP_RETURN: u32 = 253;

    // IDs:
    // 1 = void, 2 = fn() -> void, 3 = main, 4 = entry label,
    // 5 = u32, 6 = v3u32, 7 = sx, 8 = sy, 9 = sz, 10 = WorkgroupSize
    let w = |op: u32, count: u32| (count << 16) | op;
    vec![
        // Header: magic, version 1.6, generator 0, bound 11, schema 0
        SPIRV_MAGIC,
        SPIRV_VERSION_1_6,
        0,
        11,
        0,
        // OpCapability Shader (1)
        w(OP_CAPABILITY, 2),
        1,
        // OpMemoryModel Logical (0) GLSL450 (1)
        w(OP_MEMORY_MODEL, 3),
        0,
        1,
        // OpEntryPoint GLCompute (5) %3 "main"
        w(OP_ENTRY_POINT, 5),
        5,
        3,
        u32::from_le_bytes(*b"main"),
        0,
        // OpDecorate %7 SpecId (1) 0
        w(OP_DECORATE, 4),
        7,
        1,
        0,
        // OpDecorate %8 SpecId (1) 1
        w(OP_DECORATE, 4),
        8,
        1,
        1,
        // OpDecorate %9 SpecId (1) 2
        w(OP_DECORATE, 4),
        9,
        1,
        2,
        // OpDecorate %10 BuiltIn (11) WorkgroupSize (25)
        w(OP_DECORATE, 4),
        10,
        11,
        25,
        // Types & constants
        w(OP_TYPE_VOID, 2),
        1,
        w(OP_TYPE_FUNCTION, 3),
        2,
        1,
        w(OP_TYPE_INT, 4),
        5,
        32,
        0,
        w(OP_TYPE_VECTOR, 4),
        6,
        5,
        3,
        w(OP_SPEC_CONSTANT, 4),
        5,
        7,
        1,
        w(OP_SPEC_CONSTANT, 4),
        5,
        8,
        1,
        w(OP_SPEC_CONSTANT, 4),
        5,
        9,
        1,
        w(OP_SPEC_CONSTANT_COMPOSITE, 6),
        6,
        10,
        7,
        8,
        9,
        // Function %3 = main() { return; }
        w(OP_FUNCTION, 5),
        1,
        3,
        0,
        2,
        w(OP_LABEL, 2),
        4,
        w(OP_RETURN, 1),
        w(OP_FUNCTION_END, 1),
    ]
}

/// What graphs recorded on `device` hold, measured on its first call in
/// the process and kept for the device after.
pub fn graph_cost(device: &Device, _programs: &VulkanPrograms) -> Result<GraphCost, ExecutionError> {
    static COSTS: Mutex<BTreeMap<[u8; 16], GraphCost>> = Mutex::new(BTreeMap::new());
    let mut costs = COSTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let uuid = device.info().uuid;
    if let Some(cost) = costs.get(&uuid) {
        return Ok(*cost);
    }
    let cost = measure(device)?;
    costs.insert(uuid, cost);
    Ok(cost)
}

fn measure(device: &Device) -> Result<GraphCost, ExecutionError> {
    let entry = ProgramEntry {
        symbol: "main".into(),
        group_size: Some([1, 1, 1]),
        constants: Vec::new(),
    };
    let words = empty_compute_spirv();
    let (module, _) = DirectModule::compile_entries(
        device,
        &[DirectSpirvEntry {
            words: &words,
            entry: &entry,
            reads_subgroups: false,
        }],
    )
    .map_err(|error| {
        ExecutionError::SubmissionFailed(format!("measuring the graphs' command memory: {error}"))
    })?;
    let launch = DirectLaunch {
        module: &module,
        function: 0,
        buffers: &[],
        words: &[],
        scalar_results: None,
        groups: [1, 1, 1],
        grid: None,
    };
    let mut builder = DirectGraphBuilder::new(device)?;
    for _ in 0..LAUNCHES {
        builder.launch(&launch)?;
    }
    let graph = builder.instantiate()?;
    Ok(GraphCost::Chunked {
        launch: graph.command_bytes().div_ceil(LAUNCHES),
        chunk: ARGUMENT_CHUNK_BYTES,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_compute_spirv_validates() {
        let words = empty_compute_spirv();
        crate::formation::validate(&words).expect("empty compute SPIR-V validates");
    }
}
