//! Bind one slot of a mesh advance to the rank's physical history and banks.
//! The coordinator keeps the transaction and its claims through completion.

use std::{ops::Range, sync::Arc};

use magnitude_batching::Demand;
use magnitude_state::{
    MeshOwnedAdvance, MeshScratchBank, MeshStateStore, OwnedAdvanceBindings, OwnedStateAdvance,
    StateStore,
};

use crate::StateResourcePlan;
use crate::domain::{SlotAppends, bidirectional_reads, row_histories};
pub(super) use crate::programs::decoder::OwnedOverlays;
use crate::programs::decoder::state::StateBackingIdentity;
use crate::programs::decoder::{
    DomainTablePack, RankInputs, ReadoutSelection, RecurrentBankStep, RowClass, StateBindings,
    StepLaunchMetadata, StepPlanKey, TokenInput,
};

/// The advance already owns the live plane and arena views. Rebind only
/// when their backing changes, using the decoder's own identity comparison.
#[derive(Default)]
pub(super) struct RankStateCache(Option<(StateBackingIdentity, Arc<StateBindings>)>);

impl RankStateCache {
    fn bind(
        &mut self,
        plan: &StateResourcePlan,
        store: &StateStore,
        bindings: OwnedAdvanceBindings<'_>,
    ) -> Result<Arc<StateBindings>, String> {
        let banks = store.recurrent_bank_count().map_err(|e| e.to_string())?;
        let slab_banks = u32::try_from(store.bank_slab_banks().max(1))
            .map_err(|_| "recurrent banks per slab exceed u32")?;
        if let Some((identity, state)) = &self.0 {
            if identity.matches_store_parts(
                bindings.history, bindings.recurrent, store.component_specs(), banks, slab_banks,
            ) {
                return Ok(Arc::clone(state));
            }
        }
        let state = Arc::new(StateBindings::from_store_parts(
            plan,
            bindings.history.to_vec(),
            bindings.recurrent,
            store.component_specs(),
            banks,
            slab_banks,
        )?);
        self.0 = Some((
            StateBackingIdentity::from_bindings(&state),
            Arc::clone(&state),
        ));
        Ok(state)
    }
}

/// Only host tokens cross to the worker. Device-selected tokens carry a
/// thread-local output lease, so construct `TokenInput` on the worker.
pub(super) struct RankLaunch {
    state: Arc<StateBindings>,
    inputs: RankInputs,
    plan_key: StepPlanKey,
    tokens: Vec<i32>,
    positions: Vec<[i32; 4]>,
    history_domains: Vec<DomainTablePack>,
    bank: Option<RecurrentBankStep>,
    out_rows: Vec<i32>,
    feature_rows: Vec<i32>,
}

impl RankLaunch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        cache: &mut RankStateCache,
        mesh: &MeshStateStore,
        advance: &MeshOwnedAdvance,
        rank: usize,
        plan: &StateResourcePlan,
        decoder: &magnitude_family_contracts::Decoder,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        out_rows: usize,
        feature_rows: usize,
        demand: Demand,
        ngram_max_context: usize,
        overlays: OwnedOverlays,
    ) -> Result<Self, String> {
        let mut rows = RankRows::bind(cache, mesh, advance, rank, plan, tokens, coords)?;
        if !overlays.slices().is_empty() {
            rows.bidirectional = bidirectional_reads(rows.store, decoder)?;
        }
        let appends = SlotAppends::of(rows.store, rows.advance);
        let inputs = RankInputs {
            fault: None,
            preceding: advance
                .recent_ngram_tokens(ngram_max_context)
                .iter()
                .map(|&t| (t != magnitude_state::BLOCKED_NGRAM_TOKEN).then_some(t))
                .collect(),
            overlays,
            router_probe: None,
        };
        rows.launch(
            &appends,
            0..tokens.len(),
            rows.bank,
            out_rows,
            feature_rows,
            demand,
            inputs,
        )
    }

    /// Two equal prefill launches with a single commit. The second reads
    /// the first's KV destinations as stored history and resumes from its
    /// scratch bank. Only the second publishes a readout.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_split(
        cache: &mut RankStateCache,
        mesh: &MeshStateStore,
        advance: &MeshOwnedAdvance,
        rank: usize,
        plan: &StateResourcePlan,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        demand: Demand,
        scratch: Option<&MeshScratchBank>,
        ngram_max_context: usize,
    ) -> Result<[Self; 2], String> {
        let rows = RankRows::bind(cache, mesh, advance, rank, plan, tokens, coords)?;
        let half = tokens.len() / 2;
        assert_eq!(2 * half, tokens.len(), "split prefill needs equal halves");
        assert_eq!(rows.advance.bindings().stop, tokens.len(), "split verify");
        let (first, second) = match rows.bank {
            Some(route) => {
                let bank = scratch
                    .and_then(|lease| lease.bank_index(rank))
                    .expect("recurrent split prefill has a scratch bank on every rank");
                let bank = i32::try_from(bank).map_err(|_| "scratch bank exceeds i32")?;
                let stop = route.stop / 2;
                (
                    Some(RecurrentBankStep {
                        following_bank: bank,
                        stop,
                        ..route
                    }),
                    Some(RecurrentBankStep {
                        bank,
                        previous_tape: 0,
                        stop,
                        ..route
                    }),
                )
            }
            None => (None, None),
        };
        let appends = SlotAppends::every_domain(rows.store, rows.advance);
        let previous: Vec<Option<u64>> = advance
            .recent_ngram_tokens(ngram_max_context)
            .iter()
            .map(|&t| (t != magnitude_state::BLOCKED_NGRAM_TOKEN).then_some(t))
            .collect();
        let continued: Vec<Option<u64>> = advance
            .recent_ngram_tokens(ngram_max_context.saturating_sub(half))
            .iter()
            .map(|&t| (t != magnitude_state::BLOCKED_NGRAM_TOKEN).then_some(t))
            .chain(
                tokens[half.saturating_sub(ngram_max_context)..half]
                    .iter()
                    .map(|&t| Some(t as u64)),
            )
            .collect();
        Ok([
            rows.launch(
                &appends,
                0..half,
                first,
                0,
                0,
                Demand::NONE,
                RankInputs {
                    preceding: previous,
                    ..Default::default()
                },
            )?,
            rows.launch(
                &appends,
                half..tokens.len(),
                second,
                1,
                0,
                demand,
                RankInputs {
                    preceding: continued,
                    ..Default::default()
                },
            )?,
        ])
    }

    pub(super) fn plan_key(&self) -> StepPlanKey {
        self.plan_key
    }

    pub(super) fn overlay_count(&self) -> usize {
        self.inputs.overlays.slices().len()
    }

    pub(super) fn set_router_probe(&mut self, probe: Option<super::RouterProbeConfig>) {
        self.inputs.router_probe = probe;
    }

    pub(super) fn into_parts(self) -> (StepLaunchMetadata, Arc<StateBindings>, RankInputs) {
        let rows = self.tokens.len();
        let metadata = StepLaunchMetadata {
            plan_key: self.plan_key,
            row_class: self.plan_key.row_class,
            actual_rows: rows,
            actual_slots: 1,
            tokens: TokenInput::Host(self.tokens),
            positions: self.positions,
            row_slots: vec![0; rows],
            slot_segments: vec![[0, rows as i32]],
            history_domains: self.history_domains,
            recurrent_banks: self.bank.into_iter().collect(),
            // The decoder defaults to a greedy draw for every output row.
            readout: ReadoutSelection {
                demand: self.plan_key.demand(),
                out_rows: self.out_rows,
                feature_rows: self.feature_rows,
                ..Default::default()
            },
        };
        (metadata, self.state, self.inputs)
    }
}

struct RankRows<'a> {
    store: &'a StateStore,
    advance: &'a OwnedStateAdvance,
    state: Arc<StateBindings>,
    tokens: &'a [i32],
    coords: Option<&'a [[i32; 3]]>,
    bank: Option<RecurrentBankStep>,
    bidirectional: Vec<bool>,
}

impl<'a> RankRows<'a> {
    fn bind(
        cache: &mut RankStateCache,
        mesh: &'a MeshStateStore,
        advance: &'a MeshOwnedAdvance,
        rank: usize,
        plan: &StateResourcePlan,
        tokens: &'a [i32],
        coords: Option<&'a [[i32; 3]]>,
    ) -> Result<Self, String> {
        let store = mesh.rank_store(rank);
        let advance = advance.rank(rank).expect("mesh advance covers every rank");
        assert!(
            advance.belongs_to(store),
            "rank advance belongs to another store"
        );
        assert_eq!(
            advance.rows(),
            tokens.len(),
            "rank advance differs from launch"
        );
        let bindings = advance.bindings();
        let bank = if store.has_recurrent_components() {
            Some(RecurrentBankStep {
                slot_index: 0,
                bank: i32::try_from(bindings.previous_bank)
                    .map_err(|_| "previous bank exceeds i32")?,
                previous_tape: i32::try_from(bindings.previous_tape)
                    .map_err(|_| "previous tape exceeds i32")?,
                following_bank: i32::try_from(bindings.following_bank)
                    .map_err(|_| "following bank exceeds i32")?,
                stop: i32::try_from(bindings.stop).map_err(|_| "committed rows exceed i32")?,
            })
        } else {
            None
        };
        Ok(Self {
            store,
            advance,
            state: cache.bind(plan, store, bindings)?,
            tokens,
            coords,
            bank,
            bidirectional: Vec::new(),
        })
    }

    fn launch(
        &self,
        appends: &SlotAppends,
        pass: Range<usize>,
        bank: Option<RecurrentBankStep>,
        out_rows: usize,
        feature_rows: usize,
        demand: Demand,
        inputs: RankInputs,
    ) -> Result<RankLaunch, String> {
        let rows = pass.len();
        let end = i32::try_from(rows).map_err(|_| "mesh launch exceeds i32 rows")?;
        let mut positions = Vec::with_capacity(rows);
        let mut history_domains: Vec<_> = (0..self.store.history_reads().len())
            .map(|domain| DomainTablePack::with_capacity(domain, rows))
            .collect();
        let mut segments = 1;
        for (offset, index) in pass.clone().enumerate() {
            let [x, y, z] = match self.coords {
                Some(coords) => coords[index],
                None => {
                    let pos = i32::try_from(self.advance.position() + index)
                        .map_err(|_| "mesh token position exceeds i32")?;
                    [pos; 3]
                }
            };
            positions.push([x, y, z, 0]);
            let span_end = inputs
                .overlays
                .slices()
                .iter()
                .find(|span| span.rows.contains(&index))
                .map(|span| span.rows.end);
            let histories = row_histories(
                self.store,
                self.advance,
                appends,
                index,
                pass.start,
                span_end,
                &self.bidirectional,
            )?;
            for (domain, history) in history_domains.iter_mut().zip(histories) {
                segments = segments.max(history.visible.len());
                domain.push_row(
                    history.destination,
                    &history.visible,
                    [
                        history.fresh_start,
                        history.bidirectional_end.unwrap_or(offset as i32 + 1),
                    ],
                );
            }
        }
        let out_rows = if demand.computes_logits() || demand.contains(Demand::SELECT) {
            assert!(out_rows == 1 || out_rows == rows);
            (end - out_rows as i32..end).collect()
        } else {
            Vec::new()
        };
        let feature_rows = if demand.computes_features() {
            assert!(feature_rows == 1 || feature_rows == rows);
            (end - feature_rows as i32..end).collect()
        } else {
            Vec::new()
        };
        Ok(RankLaunch {
            state: Arc::clone(&self.state),
            inputs,
            plan_key: StepPlanKey::new(RowClass::from_shape(rows, segments), demand),
            tokens: self.tokens[pass].to_vec(),
            positions,
            history_domains,
            bank,
            out_rows,
            feature_rows,
        })
    }
}
