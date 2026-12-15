//! Execution identity of the selected regions, independent of caller bindings.

use super::FusedStepPlan;

impl FusedStepPlan {
    /// After independently selecting and pricing both requests, can the
    /// installed generation execute the new winner unchanged? No prices or
    /// invocation bindings are shared by this comparison.
    pub fn same_execution(&self, other: &Self) -> bool {
        let a = &self.region_plan;
        let b = &other.region_plan;
        self.graph.selected_opening().is_some()
            && self.graph.selected_opening() == other.graph.selected_opening()
            && self.graph.producer_digest() == other.graph.producer_digest()
            && self.graph.same_declarations(&other.graph)
            && self.region_step_nodes == other.region_step_nodes
            && self.reduction_nodes == other.reduction_nodes
            && self.unfused_operator_count == other.unfused_operator_count
            && a.logical_scratch_slots == b.logical_scratch_slots
            && a.partition_plan().regions == b.partition_plan().regions
            && a.partition_plan().scratch_backings == b.partition_plan().scratch_backings
            && a.regions.len() == b.regions.len()
            && a.regions.iter().zip(&b.regions).all(|(x, y)| {
                x.region_idx == y.region_idx
                    && x.entry_names == y.entry_names
                    && x.cache_key == y.cache_key
                    && x.entry_identities == y.entry_identities
                    && std::sync::Arc::ptr_eq(&x.formed, &y.formed)
            })
    }

    /// Project the selected code at the requested capture boundary. Reload
    /// compares the candidate with the capture mode of the installed graph.
    pub fn selected_code_digest(&self, captured: bool) -> [u8; 32] {
        if captured == self.graph.is_graph_captured() {
            return self.graph.producer_digest();
        }
        let regions = &self.region_plan.regions;
        assert_eq!(regions.len(), self.region_step_nodes.len());
        let launches = regions
            .iter()
            .zip(&self.region_step_nodes)
            .map(|(region, &node)| (node, &*region.formed));
        self.graph.compiled_code_digest(launches, captured)
    }
}
