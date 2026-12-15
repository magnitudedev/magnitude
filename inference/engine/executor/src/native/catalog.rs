//! Typed kernels prepared from the embedded source for a particular device.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::Arc;

use magnitude_kernels::entries;
use seismic::kernel::{CompilationError, KernelEntry, CompiledKernel, RowRegime};
use seismic::{Device, PrecisionContract};

/// Typed contracts cached by entry, spec and regime on a single opening.
/// The kernel selects a dynamic image only after its arguments are bound.
pub struct TargetCatalog {
    /// Winners warmed before weight import. Transferred into the decoder.
    pub(crate) regions: seismic::kernel::FormedRegionCompileCache,
    device: Device,
    precision: PrecisionContract,
    prepare_regimes: Vec<RowRegime>,
    buckets: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
    prepared_total: usize,
    eager_images: usize,
}

impl std::fmt::Debug for TargetCatalog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TargetCatalog")
            .field("backend", &self.device.backend())
            .field("prepare_regimes", &self.prepare_regimes)
            .field("entry_types", &self.buckets.len())
            .field("prepared_total", &self.prepared_total)
            .field("eager_images", &self.eager_images)
            .finish()
    }
}

impl TargetCatalog {
    /// Create a fresh kernel catalog bound to `device`.
    pub fn new(device: Device) -> Result<Self, CompilationError> {
        Ok(Self {
            regions: Default::default(),
            device,
            precision: PrecisionContract::Exact,
            prepare_regimes: vec![RowRegime::General],
            buckets: HashMap::new(),
            prepared_total: 0,
            eager_images: 0,
        })
    }

    /// Configure the [`RowRegime`] set prepared by [`Self::prepare`] and all
    /// `prepare_*` convenience methods (e.g. `[Decode, Verify, Prefill]`).
    pub fn set_prepare_regimes(&mut self, regimes: &[RowRegime]) {
        self.prepare_regimes = if regimes.is_empty() {
            vec![RowRegime::General]
        } else {
            regimes.to_vec()
        };
    }

    /// Configured [`RowRegime`] set prepared by [`Self::prepare`].
    pub fn prepare_regimes(&self) -> &[RowRegime] {
        &self.prepare_regimes
    }

    /// Precision contract used when preparing this catalog's kernels.
    pub fn precision(&self) -> &PrecisionContract {
        &self.precision
    }

    /// Record the precision contract used when preparing this catalog's kernels.
    pub fn set_precision(&mut self, precision: PrecisionContract) {
        self.precision = precision;
    }

    /// Create the device and precision context for demand-driven formation.
    pub fn with_precision(
        device: Device,
        precision: PrecisionContract,
    ) -> Result<Self, CompilationError> {
        let mut catalog = Self::new(device)?;
        catalog.set_precision(precision);
        Ok(catalog)
    }

    /// Move the warmed regions into the decoder. Independently prepared
    /// auxiliary kernels are retained by the programs that use them.
    pub(crate) fn into_decoder(self) -> (Device, PrecisionContract, seismic::kernel::FormedRegionCompileCache) {
        (self.device, self.precision, self.regions)
    }

    /// Opened [`Device`] this catalog prepares kernels for.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Eager images retained directly by catalog contracts. Specializations
    /// selected during a dynamic bind belong to the execution cache.
    pub fn eager_image_count(&self) -> usize {
        self.eager_images
    }

    /// Number of distinct (entry, spec, regime) contracts in this catalog.
    pub fn prepared_count(&self) -> usize {
        self.prepared_total
    }

    /// Prepare (or return the cached) [`CompiledKernel<E>`] for `(spec, regime)` via
    /// [`Device::prepare_kernel_with_regime`].
    pub fn prepare_with_regime<E>(
        &mut self,
        spec: &E::Spec,
        regime: RowRegime,
    ) -> Result<Arc<CompiledKernel<E>>, CompilationError>
    where
        E: KernelEntry + Send + Sync + 'static,
        E::Spec: Send + Sync + 'static,
    {
        let type_id = TypeId::of::<E>();
        let key = (spec.clone(), regime);
        if let Some(bucket) = self.buckets.get(&type_id) {
            let map = bucket
                .downcast_ref::<HashMap<(E::Spec, RowRegime), Arc<CompiledKernel<E>>>>()
                .expect("TargetCatalog bucket type invariant");
            if let Some(existing) = map.get(&key) {
                return Ok(Arc::clone(existing));
            }
        }

        let compiled = Arc::new(self.device.prepare_kernel_with_regime::<E>(spec, regime)?);
        let bucket = self
            .buckets
            .entry(type_id)
            .or_insert_with(|| Box::new(HashMap::<(E::Spec, RowRegime), Arc<CompiledKernel<E>>>::new()));
        let map = bucket
            .downcast_mut::<HashMap<(E::Spec, RowRegime), Arc<CompiledKernel<E>>>>()
            .expect("TargetCatalog bucket type invariant");
        map.insert(key, Arc::clone(&compiled));
        self.prepared_total += 1;
        self.eager_images += usize::from(compiled.formed().is_some());
        Ok(compiled)
    }

    /// Prepare (or return the cached) [`CompiledKernel<E>`] for `spec` across all
    /// configured [`Self::prepare_regimes`] (defaulting to `[RowRegime::General]`).
    pub fn prepare<E>(&mut self, spec: &E::Spec) -> Result<Arc<CompiledKernel<E>>, CompilationError>
    where
        E: KernelEntry + Send + Sync + 'static,
        E::Spec: Send + Sync + 'static,
    {
        let regimes = self.prepare_regimes.clone();
        let mut first: Option<Arc<CompiledKernel<E>>> = None;
        for regime in regimes {
            let k = self.prepare_with_regime::<E>(spec, regime)?;
            if first.is_none() {
                first = Some(k);
            }
        }
        Ok(first.expect("prepare_regimes is always non-empty"))
    }

    /// Look up the exact typed entry and regime for an auxiliary program.
    pub fn get_with_regime<E>(
        &self,
        spec: &E::Spec,
        regime: RowRegime,
    ) -> Option<&Arc<CompiledKernel<E>>>
    where
        E: KernelEntry + Send + Sync + 'static,
        E::Spec: Send + Sync + 'static,
    {
        let bucket = self.buckets.get(&TypeId::of::<E>())?;
        let map = bucket
            .downcast_ref::<HashMap<(E::Spec, RowRegime), Arc<CompiledKernel<E>>>>()
            .expect("TargetCatalog bucket type invariant");
        map.get(&(spec.clone(), regime))
    }

    /// Look up a previously prepared [`CompiledKernel<E>`] for `(spec, regime)`,
    /// falling back to [`RowRegime::General`] when the catalog was populated
    /// without per-regime specialization.
    pub fn get_for_regime<E>(
        &self,
        spec: &E::Spec,
        regime: RowRegime,
    ) -> Option<&Arc<CompiledKernel<E>>>
    where
        E: KernelEntry + Send + Sync + 'static,
        E::Spec: Send + Sync + 'static,
    {
        let bucket = self.buckets.get(&TypeId::of::<E>())?;
        let map = bucket
            .downcast_ref::<HashMap<(E::Spec, RowRegime), Arc<CompiledKernel<E>>>>()
            .expect("TargetCatalog bucket type invariant");
        map.get(&(spec.clone(), regime))
            .or_else(|| map.get(&(spec.clone(), RowRegime::General)))
    }

    /// Look up a previously prepared [`CompiledKernel<E>`] without compiling
    /// (prefers [`RowRegime::General`], then [`RowRegime::Decode`]).
    pub fn get<E>(&self, spec: &E::Spec) -> Option<&Arc<CompiledKernel<E>>>
    where
        E: KernelEntry + Send + Sync + 'static,
        E::Spec: Send + Sync + 'static,
    {
        self.get_with_regime::<E>(spec, RowRegime::General)
            .or_else(|| self.get_with_regime::<E>(spec, RowRegime::Decode))
    }

    // -----------------------------------------------------------------------
    // Entry & Conditioning (Wave 1)
    // -----------------------------------------------------------------------

    pub fn prepare_embedding_rows(
        &mut self,
        spec: &entries::embedding_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::embedding_rows::Entry>>, CompilationError> {
        self.prepare::<entries::embedding_rows::Entry>(spec)
    }

    pub fn prepare_conditioning_overlay(
        &mut self,
        spec: &entries::conditioning_overlay::Spec,
    ) -> Result<Arc<CompiledKernel<entries::conditioning_overlay::Entry>>, CompilationError> {
        self.prepare::<entries::conditioning_overlay::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // Norm / Residual / SublayerTail (Wave 1 & 2)
    // -----------------------------------------------------------------------

    pub fn prepare_post_norm_residual(
        &mut self,
        spec: &entries::post_norm_residual::Spec,
    ) -> Result<Arc<CompiledKernel<entries::post_norm_residual::Entry>>, CompilationError> {
        self.prepare::<entries::post_norm_residual::Entry>(spec)
    }

    pub fn prepare_gated_post_norm_residual(
        &mut self,
        spec: &entries::gated_post_norm_residual::Spec,
    ) -> Result<Arc<CompiledKernel<entries::gated_post_norm_residual::Entry>>, CompilationError> {
        self.prepare::<entries::gated_post_norm_residual::Entry>(spec)
    }

    pub fn prepare_moe_tail(
        &mut self,
        spec: &entries::moe_tail::Spec,
    ) -> Result<Arc<CompiledKernel<entries::moe_tail::Entry>>, CompilationError> {
        self.prepare::<entries::moe_tail::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // ShortConv Mixer (Wave 1)
    // -----------------------------------------------------------------------

    pub fn prepare_short_conv_project(
        &mut self,
        spec: &entries::short_conv_project::Spec,
    ) -> Result<Arc<CompiledKernel<entries::short_conv_project::Entry>>, CompilationError> {
        self.prepare::<entries::short_conv_project::Entry>(spec)
    }

    pub fn prepare_short_conv_rows(
        &mut self,
        spec: &entries::short_conv_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::short_conv_rows::Entry>>, CompilationError> {
        self.prepare::<entries::short_conv_rows::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // Dense FFN & Projections (Wave 1 & 2)
    // -----------------------------------------------------------------------

    pub fn prepare_dense_expand(
        &mut self,
        spec: &entries::dense_expand::Spec,
    ) -> Result<Arc<CompiledKernel<entries::dense_expand::Entry>>, CompilationError> {
        self.prepare::<entries::dense_expand::Entry>(spec)
    }

    pub fn prepare_dense_output(
        &mut self,
        spec: &entries::dense_output::Spec,
    ) -> Result<Arc<CompiledKernel<entries::dense_output::Entry>>, CompilationError> {
        self.prepare::<entries::dense_output::Entry>(spec)
    }

    pub fn prepare_dense_up(
        &mut self,
        spec: &entries::dense_up::Spec,
    ) -> Result<Arc<CompiledKernel<entries::dense_up::Entry>>, CompilationError> {
        self.prepare::<entries::dense_up::Entry>(spec)
    }

    pub fn prepare_project_rows(
        &mut self,
        spec: &entries::project_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::project_rows::Entry>>, CompilationError> {
        self.prepare::<entries::project_rows::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // Attention Mixer (Wave 1)
    // -----------------------------------------------------------------------

    pub fn prepare_attention_project(
        &mut self,
        spec: &entries::attention_project::Spec,
    ) -> Result<Arc<CompiledKernel<entries::attention_project::Entry>>, CompilationError> {
        self.prepare::<entries::attention_project::Entry>(spec)
    }

    pub fn prepare_attention_kv(
        &mut self,
        spec: &entries::attention_kv::Spec,
    ) -> Result<Arc<CompiledKernel<entries::attention_kv::Entry>>, CompilationError> {
        self.prepare::<entries::attention_kv::Entry>(spec)
    }

    pub fn prepare_attention_append(
        &mut self,
        spec: &entries::attention_append::Spec,
    ) -> Result<Arc<CompiledKernel<entries::attention_append::Entry>>, CompilationError> {
        self.prepare::<entries::attention_append::Entry>(spec)
    }

    pub fn prepare_attention_output(
        &mut self,
        spec: &entries::attention_output::Spec,
    ) -> Result<Arc<CompiledKernel<entries::attention_output::Entry>>, CompilationError> {
        self.prepare::<entries::attention_output::Entry>(spec)
    }

    pub fn prepare_pool_rows(
        &mut self,
        spec: &entries::pool_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::pool_rows::Entry>>, CompilationError> {
        self.prepare::<entries::pool_rows::Entry>(spec)
    }

    pub fn prepare_indexer_score(
        &mut self,
        spec: &entries::indexer_score::Spec,
    ) -> Result<Arc<CompiledKernel<entries::indexer_score::Entry>>, CompilationError> {
        self.prepare::<entries::indexer_score::Entry>(spec)
    }

    pub fn prepare_rows_topk(
        &mut self,
        spec: &entries::rows_topk::Spec,
    ) -> Result<Arc<CompiledKernel<entries::rows_topk::Entry>>, CompilationError> {
        self.prepare::<entries::rows_topk::Entry>(spec)
    }

    pub fn prepare_unit_reads(
        &mut self,
        spec: &entries::unit_reads::Spec,
    ) -> Result<Arc<CompiledKernel<entries::unit_reads::Entry>>, CompilationError> {
        self.prepare::<entries::unit_reads::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // Recurrent / Gated Delta Mixer (Wave 2)
    // -----------------------------------------------------------------------

    pub fn prepare_gated_delta_project(
        &mut self,
        spec: &entries::gated_delta_project::Spec,
    ) -> Result<Arc<CompiledKernel<entries::gated_delta_project::Entry>>, CompilationError> {
        self.prepare::<entries::gated_delta_project::Entry>(spec)
    }

    pub fn prepare_gated_delta(
        &mut self,
        spec: &entries::gated_delta::Spec,
    ) -> Result<Arc<CompiledKernel<entries::gated_delta::Entry>>, CompilationError> {
        self.prepare::<entries::gated_delta::Entry>(spec)
    }

    pub fn prepare_kimi_delta(
        &mut self,
        spec: &entries::kimi_delta::Spec,
    ) -> Result<Arc<CompiledKernel<entries::kimi_delta::Entry>>, CompilationError> {
        self.prepare::<entries::kimi_delta::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // Routed & GeneralRouted MoE + Streamed Bank (Wave 3)
    // -----------------------------------------------------------------------

    pub fn prepare_routed_route(
        &mut self,
        spec: &entries::routed_route::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_route::Entry>>, CompilationError> {
        self.prepare::<entries::routed_route::Entry>(spec)
    }

    pub fn prepare_routed_route_shared(
        &mut self,
        spec: &entries::routed_route_shared::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_route_shared::Entry>>, CompilationError> {
        self.prepare::<entries::routed_route_shared::Entry>(spec)
    }

    pub fn prepare_routed_route_streamed(
        &mut self,
        spec: &entries::routed_route_streamed::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_route_streamed::Entry>>, CompilationError> {
        self.prepare::<entries::routed_route_streamed::Entry>(spec)
    }

    pub fn prepare_routed_select(
        &mut self,
        spec: &entries::routed_select::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_select::Entry>>, CompilationError> {
        self.prepare::<entries::routed_select::Entry>(spec)
    }

    pub fn prepare_routed_select_streamed(
        &mut self,
        spec: &entries::routed_select_streamed::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_select_streamed::Entry>>, CompilationError> {
        self.prepare::<entries::routed_select_streamed::Entry>(spec)
    }

    pub fn prepare_routed_group(
        &mut self,
        spec: &entries::routed_group::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_group::Entry>>, CompilationError> {
        self.prepare::<entries::routed_group::Entry>(spec)
    }

    pub fn prepare_routed_expand(
        &mut self,
        spec: &entries::routed_expand::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_expand::Entry>>, CompilationError> {
        self.prepare::<entries::routed_expand::Entry>(spec)
    }

    pub fn prepare_routed_gate_up(
        &mut self,
        spec: &entries::routed_gate_up::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_gate_up::Entry>>, CompilationError> {
        self.prepare::<entries::routed_gate_up::Entry>(spec)
    }

    pub fn prepare_routed_gate_up_part(
        &mut self,
        spec: &entries::routed_gate_up_part::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_gate_up_part::Entry>>, CompilationError> {
        self.prepare::<entries::routed_gate_up_part::Entry>(spec)
    }

    pub fn prepare_routed_up(
        &mut self,
        spec: &entries::routed_up::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_up::Entry>>, CompilationError> {
        self.prepare::<entries::routed_up::Entry>(spec)
    }

    pub fn prepare_routed_up_part(
        &mut self,
        spec: &entries::routed_up_part::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_up_part::Entry>>, CompilationError> {
        self.prepare::<entries::routed_up_part::Entry>(spec)
    }

    pub fn prepare_routed_experts(
        &mut self,
        spec: &entries::routed_experts::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_experts::Entry>>, CompilationError> {
        self.prepare::<entries::routed_experts::Entry>(spec)
    }

    pub fn prepare_routed_experts_up(
        &mut self,
        spec: &entries::routed_experts_up::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_experts_up::Entry>>, CompilationError> {
        self.prepare::<entries::routed_experts_up::Entry>(spec)
    }

    pub fn prepare_routed_output(
        &mut self,
        spec: &entries::routed_output::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_output::Entry>>, CompilationError> {
        self.prepare::<entries::routed_output::Entry>(spec)
    }

    pub fn prepare_routed_output_project(
        &mut self,
        spec: &entries::routed_output_project::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_output_project::Entry>>, CompilationError> {
        self.prepare::<entries::routed_output_project::Entry>(spec)
    }

    pub fn prepare_routed_output_sited(
        &mut self,
        spec: &entries::routed_output_sited::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_output_sited::Entry>>, CompilationError> {
        self.prepare::<entries::routed_output_sited::Entry>(spec)
    }

    pub fn prepare_routed_output_streamed(
        &mut self,
        spec: &entries::routed_output_streamed::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_output_streamed::Entry>>, CompilationError> {
        self.prepare::<entries::routed_output_streamed::Entry>(spec)
    }

    pub fn prepare_routed_combine(
        &mut self,
        spec: &entries::routed_combine::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_combine::Entry>>, CompilationError> {
        self.prepare::<entries::routed_combine::Entry>(spec)
    }

    pub fn prepare_routed_down(
        &mut self,
        spec: &entries::routed_down::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_down::Entry>>, CompilationError> {
        self.prepare::<entries::routed_down::Entry>(spec)
    }

    pub fn prepare_routed_down_project(
        &mut self,
        spec: &entries::routed_down_project::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_down_project::Entry>>, CompilationError> {
        self.prepare::<entries::routed_down_project::Entry>(spec)
    }

    pub fn prepare_routed_down_sited(
        &mut self,
        spec: &entries::routed_down_sited::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_down_sited::Entry>>, CompilationError> {
        self.prepare::<entries::routed_down_sited::Entry>(spec)
    }

    pub fn prepare_routed_down_norm_combine(
        &mut self,
        spec: &entries::routed_down_norm_combine::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_down_norm_combine::Entry>>, CompilationError> {
        self.prepare::<entries::routed_down_norm_combine::Entry>(spec)
    }

    pub fn prepare_routed_expert_norm(
        &mut self,
        spec: &entries::routed_expert_norm::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_expert_norm::Entry>>, CompilationError> {
        self.prepare::<entries::routed_expert_norm::Entry>(spec)
    }

    pub fn prepare_routed_scatter(
        &mut self,
        spec: &entries::routed_scatter::Spec,
    ) -> Result<Arc<CompiledKernel<entries::routed_scatter::Entry>>, CompilationError> {
        self.prepare::<entries::routed_scatter::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // NGram (Wave 3)
    // -----------------------------------------------------------------------

    pub fn prepare_ngram_rows(
        &mut self,
        spec: &entries::ngram_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::ngram_rows::Entry>>, CompilationError> {
        self.prepare::<entries::ngram_rows::Entry>(spec)
    }

    pub fn prepare_stored_rows(
        &mut self,
        spec: &entries::stored_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::stored_rows::Entry>>, CompilationError> {
        self.prepare::<entries::stored_rows::Entry>(spec)
    }

    pub fn prepare_ngram_gate(
        &mut self,
        spec: &entries::ngram_gate::Spec,
    ) -> Result<Arc<CompiledKernel<entries::ngram_gate::Entry>>, CompilationError> {
        self.prepare::<entries::ngram_gate::Entry>(spec)
    }

    pub fn prepare_ngram_add(
        &mut self,
        spec: &entries::ngram_add::Spec,
    ) -> Result<Arc<CompiledKernel<entries::ngram_add::Entry>>, CompilationError> {
        self.prepare::<entries::ngram_add::Entry>(spec)
    }

    pub fn prepare_ngram_inject(
        &mut self,
        spec: &entries::ngram_inject::Spec,
    ) -> Result<Arc<CompiledKernel<entries::ngram_inject::Entry>>, CompilationError> {
        self.prepare::<entries::ngram_inject::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // Hyper-Connection Streams (Wave 3)
    // -----------------------------------------------------------------------

    pub fn prepare_repeat_rows(
        &mut self,
        spec: &entries::repeat_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::repeat_rows::Entry>>, CompilationError> {
        self.prepare::<entries::repeat_rows::Entry>(spec)
    }

    pub fn prepare_stream_mix_down(
        &mut self,
        spec: &entries::stream_mix_down::Spec,
    ) -> Result<Arc<CompiledKernel<entries::stream_mix_down::Entry>>, CompilationError> {
        self.prepare::<entries::stream_mix_down::Entry>(spec)
    }

    pub fn prepare_stream_mix_up(
        &mut self,
        spec: &entries::stream_mix_up::Spec,
    ) -> Result<Arc<CompiledKernel<entries::stream_mix_up::Entry>>, CompilationError> {
        self.prepare::<entries::stream_mix_up::Entry>(spec)
    }

    pub fn prepare_stream_mix_sinkhorn(
        &mut self,
        spec: &entries::stream_mix_sinkhorn::Spec,
    ) -> Result<Arc<CompiledKernel<entries::stream_mix_sinkhorn::Entry>>, CompilationError> {
        self.prepare::<entries::stream_mix_sinkhorn::Entry>(spec)
    }

    pub fn prepare_stream_collapse(
        &mut self,
        spec: &entries::stream_collapse::Spec,
    ) -> Result<Arc<CompiledKernel<entries::stream_collapse::Entry>>, CompilationError> {
        self.prepare::<entries::stream_collapse::Entry>(spec)
    }

    pub fn prepare_stream_join(
        &mut self,
        spec: &entries::stream_join::Spec,
    ) -> Result<Arc<CompiledKernel<entries::stream_join::Entry>>, CompilationError> {
        self.prepare::<entries::stream_join::Entry>(spec)
    }

    // -----------------------------------------------------------------------
    // Readout & Sampling (Wave 1)
    // -----------------------------------------------------------------------

    pub fn prepare_readout_features(
        &mut self,
        spec: &entries::readout_features_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::readout_features_rows::Entry>>, CompilationError> {
        self.prepare::<entries::readout_features_rows::Entry>(spec)
    }

    pub fn prepare_readout_head(
        &mut self,
        spec: &entries::readout_head_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::readout_head_rows::Entry>>, CompilationError> {
        self.prepare::<entries::readout_head_rows::Entry>(spec)
    }

    pub fn prepare_readout_selected(
        &mut self,
        spec: &entries::readout_selected_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::readout_selected_rows::Entry>>, CompilationError> {
        self.prepare::<entries::readout_selected_rows::Entry>(spec)
    }

    pub fn prepare_readout_top(
        &mut self,
        spec: &entries::readout_top_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::readout_top_rows::Entry>>, CompilationError> {
        self.prepare::<entries::readout_top_rows::Entry>(spec)
    }

    pub fn prepare_readout_refine(
        &mut self,
        spec: &entries::readout_refine_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::readout_refine_rows::Entry>>, CompilationError> {
        self.prepare::<entries::readout_refine_rows::Entry>(spec)
    }

    pub fn prepare_readout_exact(
        &mut self,
        spec: &entries::readout_exact_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::readout_exact_rows::Entry>>, CompilationError> {
        self.prepare::<entries::readout_exact_rows::Entry>(spec)
    }

    pub fn prepare_readout_planes(
        &mut self,
        spec: &entries::readout_planes_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::readout_planes_rows::Entry>>, CompilationError> {
        self.prepare::<entries::readout_planes_rows::Entry>(spec)
    }

    pub fn prepare_sample_rows(
        &mut self,
        spec: &entries::sample_rows::Spec,
    ) -> Result<Arc<CompiledKernel<entries::sample_rows::Entry>>, CompilationError> {
        self.prepare::<entries::sample_rows::Entry>(spec)
    }
}
