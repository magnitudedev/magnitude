use seismic_operand::DeviceSpec;

/// Select a family on the real staged source and emit the complete entry.
/// The history is a supplied workload coordinate, never a storage capacity.
/// Without it the launch may be inspected, but no price can be certified.
pub(super) fn inspect_decode(
    source: &str,
    bindings: &seismic_lang::program::StagedBindings,
    precision: &seismic_lang::precision::PrecisionContract,
    device: &DeviceSpec,
    tokens: Option<u32>,
    accepts: impl Fn(
        &seismic_schedule::planning::providers::reduce_attention::DecodeAttentionConfig,
    ) -> bool,
) -> Result<
    seismic_runtime::execution::PreparedCompiledKernel,
    seismic_runtime::execution::compile::CompilationError,
> {
    use seismic_runtime::execution::{compile::inspect_selected_entry, RowRegime};
    use seismic_schedule::planning::{
        build_plan_graph_from_composed_for_device_spec,
        partition::visit_plan_graph_products,
        providers::{ReduceAttentionPayload, TypedOpExecutionPayload},
        EntryInstanceId,
    };
    inspect_selected_entry(
        source,
        "attention_kv",
        bindings,
        precision,
        device,
        RowRegime::Decode,
        |composed, opts| {
            let batch = opts.effective_batch_m(1);
            assert_eq!(batch, 1);
            let mut graph = build_plan_graph_from_composed_for_device_spec(
                composed,
                device,
                Some(batch),
                Some(opts),
                None,
                None,
            )
            .unwrap();
            if let Some(n) = tokens {
                graph.history_tokens.insert(EntryInstanceId(0), n.into());
            }
            // Only one coupled group owns this fold. Keep every other group
            // fixed and avoid materializing the full Cartesian product.
            let mut selected = None;
            visit_plan_graph_products(
                &graph,
                &composed.program,
                false,
                device,
                opts.admit_quantized_act_i8,
                None,
                |recipe| {
                    for group in 0..recipe.group_choices().count() {
                        for index in 0..recipe.group_variants(group).count() {
                            let alt = recipe.with_choice(group, index).materialize();
                            if alt.launch_units.iter().any(|unit| {
                                let TypedOpExecutionPayload::ReduceAttention(
                                    ReduceAttentionPayload::DecodeSplitKv(cfg),
                                ) = &unit.payload
                                else {
                                    return false;
                                };
                                if tokens.is_none() {
                                    assert!(
                                        unit.launch_payload.physical_spec.is_symbolic(),
                                        "decode without a served history must remain unpriced"
                                    );
                                }
                                accepts(cfg)
                            }) {
                                selected = Some(alt);
                                return Ok(true);
                            }
                        }
                    }
                    Ok(true)
                },
            )
            .unwrap();
            selected
                .expect("no matching decode implementation")
                .into_execution(0, vec![0])
        },
    )
}
