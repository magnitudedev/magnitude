use seismic_runtime::execution::ComposedStepGraph;

// Negative control (H2/admission): an unadmitted `ComposedStepGraph` cannot
// bypass admission to execute directly (execution requires an `AdmittedStep`).
fn execute_without_admission(graph: ComposedStepGraph) {
    let _ = graph.execute();
}

fn main() {
    let _ = execute_without_admission;
}
