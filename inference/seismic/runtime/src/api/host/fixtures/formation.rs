//! Cross-backend checks on emitted launches. Binary format validation
//! remains with the backend-specific controls.
use crate::execution::{DeviceSpec, PreparedCompiledKernel};

pub fn validate(target: &DeviceSpec, name: &str, program: &PreparedCompiledKernel) {
    assert_eq!(program.entry_name(), name);
    assert!(
        !program.artifact().is_authored(),
        "{name} bypassed scheduling"
    );
    assert_eq!(
        program.artifact().target().legality_key(),
        target.legality_key()
    );
    let graph = program.artifact().step_graph();
    graph.verify_acyclic().unwrap();
    let scheduled = graph
        .nodes()
        .iter()
        .filter_map(|node| match node {
            seismic_schedule::StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        scheduled.len(),
        program.lowered_kernels().len(),
        "{name} scheduled vs emitted launches"
    );
    let launches = program.launches();
    assert_eq!(launches.len(), scheduled.len());
    for (i, (launch, kernel)) in launches.zip(program.lowered_kernels()).enumerate() {
        assert_eq!(launch.ordinal(), i);
        if let Some(text) = kernel.payload.as_text() {
            assert_eq!(launch.text(), text);
        }
        assert_eq!(launch.spirv_words(), kernel.payload.as_spirv_words());
        let step = scheduled[i];
        let block = step.block();
        let threads = block
            .iter()
            .copied()
            .try_fold(1u32, u32::checked_mul)
            .unwrap();
        let limits = target.limits();
        assert!(
            threads > 0 && threads <= limits.max_threads_per_cta,
            "{name} launch {i} block {block:?}"
        );
        for (axis, limit) in block.into_iter().zip(limits.max_local_size) {
            assert!(axis <= limit, "{name} launch {i} block {block:?}");
        }
        // Compiler-managed targets can prove one legal group without
        // advertising a per-SM residency ceiling.
        seismic_schedule::check_resource_budget(step.budget(), threads, target)
            .unwrap_or_else(|error| panic!("{name} launch {i} block {block:?}: {error}"));
        assert!(
            kernel.dynamic_smem_bytes <= target.limits().max_smem_bytes_per_cta,
            "{name} launch {i} exceeds shared memory"
        );
    }
}
