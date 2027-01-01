//! Out-of-executor speculative drafting (`ExternalDrafter`).
//!
//! Connects a drafter running outside `magnitude-executor` (for example on
//! Apple Neural Engine via CoreML, WebNN, or another dedicated accelerator) to
//! [`Generation`](crate::Generation) without adding backend code or VRAM head
//! state to `magnitude-executor` or `seismic`.
//!
//! Because [`ExternalDraftMethod`] declares `MethodRequirements { head: false, .. }`,
//! the target executor keeps 100% of device memory for the target model while
//! still supplying target residual features via [`FeatureReader`] whenever
//! [`ExternalDrafter::wants_target_features`] returns `true`.

use crate::method::{
    DevicePriming, Method, MethodCheckpoint, MethodCheckpointError, MethodChoice, MethodEffects,
    MethodRequirements, MethodState, Propose, Verification,
};
use magnitude_executor::{
    Demand, FeatureReader, FeatureRef, FeatureRows, FeatureSpan, Operation, Outcome, RequestId,
    SelectSpec, TokenId,
};
use std::sync::Arc;

/// Pluggable speculative drafter running outside `magnitude-executor`.
pub trait ExternalDrafter: Send + Sync {
    /// Stable identifier embedded into the method's identity string.
    fn identity(&self) -> &str;

    /// Whether this drafter consumes target residual features
    /// (`Demand::FEATURES`), e.g. fused target hidden taps for a DFlash-style
    /// off-GPU drafter.
    ///
    /// Returning `false` lets token-only drafters run with zero target feature
    /// extraction overhead during prefill and verification.
    fn wants_target_features(&self) -> bool {
        false
    }

    /// Create an independent request-local drafting session.
    fn create_session(&self) -> Result<Box<dyn ExternalDraftSession>, String>;
}

/// Request-local state owned by one [`ExternalDrafter`] generation.
pub trait ExternalDraftSession: Send {
    /// Clone request-local session state for fallible generation transitions.
    fn fork(&self) -> Box<dyn ExternalDraftSession>;

    /// Observe a committed prompt chunk and optional target features.
    fn prime(
        &mut self,
        tokens: &[TokenId],
        next: Option<TokenId>,
        features: Option<&FeatureRows>,
    ) -> Result<(), String>;

    /// Propose up to `max_proposals` speculative tokens after the latest
    /// committed token. Returning an empty vec falls back to plain decoding
    /// for the current round.
    fn propose(&mut self, max_proposals: usize) -> Result<Vec<TokenId>, String>;

    /// Observe a completed verification round: `accepted_drafts` were accepted
    /// from the prior proposal, followed by the target's `bonus` token (and
    /// optional target features for the committed rows).
    fn observe(
        &mut self,
        accepted_drafts: &[TokenId],
        bonus: TokenId,
        features: Option<&FeatureRows>,
    ) -> Result<(), String>;

    /// Release request-local state when the generation is evicted.
    fn evict(&mut self);

    /// Approximate host memory (in bytes) reclaimable on eviction.
    fn reclaimable(&self) -> u64 {
        0
    }
}

/// [`Method`] adapter connecting any [`ExternalDrafter`] to
/// [`Generation`](crate::Generation) via [`Propose::Tokens`] with zero
/// `magnitude-executor` head work.
pub struct ExternalDraftMethod {
    identity: String,
    proposals: usize,
    drafter: Arc<dyn ExternalDrafter>,
}

impl ExternalDraftMethod {
    pub fn new(drafter: Arc<dyn ExternalDrafter>, proposals: usize) -> Result<Self, String> {
        let name = drafter.identity();
        if name.is_empty() || proposals == 0 || proposals > u8::MAX as usize {
            return Err(
                "external drafter identity and proposal width must be nonempty and bounded".into(),
            );
        }
        Ok(Self {
            identity: format!("external:{name}:{proposals}"),
            proposals,
            drafter,
        })
    }

    pub fn drafter(&self) -> &Arc<dyn ExternalDrafter> {
        &self.drafter
    }
}

impl Method for ExternalDraftMethod {
    fn identity(&self) -> &str {
        &self.identity
    }

    fn capability(&self) -> MethodChoice {
        MethodChoice::External {
            proposals: self.proposals as u8,
        }
    }

    fn requires(&self) -> MethodRequirements {
        let feature_demand = if self.drafter.wants_target_features() {
            Demand::FEATURES
        } else {
            Demand::NONE
        };
        MethodRequirements {
            prefill_demand: feature_demand,
            closing_demand: Demand::NONE,
            verify_demand: feature_demand,
            head: false,
        }
    }

    fn embeds_prompt_tokens(&self) -> bool {
        !self.drafter.wants_target_features()
    }

    fn proposals(&self) -> usize {
        self.proposals
    }

    fn supports_checkpoints(&self) -> bool {
        false
    }

    fn create(
        &self,
        checkpoint: Option<&MethodCheckpoint>,
    ) -> Result<Box<dyn MethodState>, String> {
        if checkpoint.is_some() {
            return Err("external drafter does not support checkpoint restoration".into());
        }
        let session = self.drafter.create_session()?;
        Ok(Box::new(ExternalDraftState {
            session,
            proposals: self.proposals,
            wants_features: self.drafter.wants_target_features(),
        }))
    }
}

struct ExternalDraftState {
    session: Box<dyn ExternalDraftSession>,
    proposals: usize,
    wants_features: bool,
}

impl ExternalDraftState {
    fn read_features(
        &self,
        features: Option<FeatureRef>,
        count: usize,
        reader: &mut dyn FeatureReader,
    ) -> Result<Option<FeatureRows>, String> {
        if !self.wants_features || count == 0 {
            return Ok(None);
        }
        let Some(feature_ref) = features else {
            return Ok(None);
        };
        let span = FeatureSpan::new(feature_ref, 0, count).map_err(|e| e.to_string())?;
        reader.read(&span).map(Some)
    }
}

impl MethodState for ExternalDraftState {
    fn fork_transition(&self) -> Box<dyn MethodState> {
        Box::new(Self {
            session: self.session.fork(),
            proposals: self.proposals,
            wants_features: self.wants_features,
        })
    }

    fn device_priming(&self) -> Option<DevicePriming> {
        None
    }

    fn prime(
        &mut self,
        _request: RequestId,
        tokens: &[TokenId],
        next: Option<TokenId>,
        features: Option<FeatureRef>,
        _draft_from: usize,
        _primed: Option<usize>,
        reader: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        let rows = self.read_features(features, tokens.len(), reader)?;
        self.session.prime(tokens, next, rows.as_ref())?;
        Ok(MethodEffects::default())
    }

    fn propose(&mut self, _request: RequestId, selects: &[SelectSpec]) -> Propose {
        let limit = selects.len().min(self.proposals);
        if limit == 0 {
            return Propose::empty();
        }
        match self.session.propose(limit) {
            Ok(mut acceptable) => {
                acceptable.truncate(limit);
                Propose::Tokens {
                    acceptable,
                    front: Vec::new(),
                }
            }
            Err(_) => Propose::empty(),
        }
    }

    fn observe(
        &mut self,
        _request: RequestId,
        verification: Verification<'_>,
        reader: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        let accepted_count = verification.accepted.min(verification.inputs.len());
        let accepted_drafts = if accepted_count > 1 {
            &verification.inputs[1..accepted_count]
        } else {
            &[]
        };
        let rows = self.read_features(verification.features, accepted_count, reader)?;
        self.session
            .observe(accepted_drafts, verification.next, rows.as_ref())?;
        Ok(MethodEffects::default())
    }

    fn reconcile(&mut self, _operation: &Operation, _outcome: Outcome) -> Result<(), String> {
        Err("external drafter cannot receive executor head operations".into())
    }

    fn checkpoint(&self) -> Result<MethodCheckpoint, MethodCheckpointError> {
        Err(MethodCheckpointError::Unsupported)
    }

    fn evict(&mut self) {
        self.session.evict();
    }

    fn reclaimable(&self) -> u64 {
        self.session.reclaimable()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Generation, InputLayout, Options, Sampling, Shaping};
    use std::collections::BTreeSet;

    #[derive(Clone)]
    struct MockSession {
        history: Vec<TokenId>,
        seen_features: usize,
    }

    impl ExternalDraftSession for MockSession {
        fn fork(&self) -> Box<dyn ExternalDraftSession> {
            Box::new(self.clone())
        }

        fn prime(
            &mut self,
            tokens: &[TokenId],
            next: Option<TokenId>,
            features: Option<&FeatureRows>,
        ) -> Result<(), String> {
            self.history.extend_from_slice(tokens);
            if let Some(tok) = next {
                self.history.push(tok);
            }
            if let Some(f) = features {
                self.seen_features += f.rows();
            }
            Ok(())
        }

        fn propose(&mut self, max_proposals: usize) -> Result<Vec<TokenId>, String> {
            let last = self.history.last().copied().unwrap_or(TokenId(0)).0;
            Ok((1..=max_proposals as u32)
                .map(|delta| TokenId(last + delta))
                .collect())
        }

        fn observe(
            &mut self,
            accepted_drafts: &[TokenId],
            bonus: TokenId,
            features: Option<&FeatureRows>,
        ) -> Result<(), String> {
            self.history.extend_from_slice(accepted_drafts);
            self.history.push(bonus);
            if let Some(f) = features {
                self.seen_features += f.rows();
            }
            Ok(())
        }

        fn evict(&mut self) {
            self.history.clear();
        }

        fn reclaimable(&self) -> u64 {
            (self.history.len() * std::mem::size_of::<TokenId>()) as u64
        }
    }

    struct MockDrafter {
        wants_features: bool,
    }

    impl ExternalDrafter for MockDrafter {
        fn identity(&self) -> &str {
            "mock-ane"
        }

        fn wants_target_features(&self) -> bool {
            self.wants_features
        }

        fn create_session(&self) -> Result<Box<dyn ExternalDraftSession>, String> {
            Ok(Box::new(MockSession {
                history: Vec::new(),
                seen_features: 0,
            }))
        }
    }

    struct DummyReader;
    impl FeatureReader for DummyReader {
        fn read(&mut self, span: &FeatureSpan) -> Result<FeatureRows, String> {
            let bytes = vec![0u8; span.count * 8];
            FeatureRows::new(bytes.into(), span.count).map_err(|e| e.to_string())
        }
    }

    #[test]
    fn external_method_uses_no_executor_head_and_respects_feature_demand() {
        let token_only = ExternalDraftMethod::new(
            Arc::new(MockDrafter {
                wants_features: false,
            }),
            4,
        )
        .unwrap();
        assert_eq!(token_only.identity(), "external:mock-ane:4");
        assert_eq!(token_only.capability(), MethodChoice::External { proposals: 4 });
        assert!(!token_only.supports_checkpoints());
        assert!(token_only.embeds_prompt_tokens());
        assert_eq!(
            token_only.requires(),
            MethodRequirements {
                prefill_demand: Demand::NONE,
                closing_demand: Demand::NONE,
                verify_demand: Demand::NONE,
                head: false,
            }
        );

        let with_features = ExternalDraftMethod::new(
            Arc::new(MockDrafter {
                wants_features: true,
            }),
            8,
        )
        .unwrap();
        assert!(!with_features.embeds_prompt_tokens());
        assert_eq!(
            with_features.requires(),
            MethodRequirements {
                prefill_demand: Demand::FEATURES,
                closing_demand: Demand::NONE,
                verify_demand: Demand::FEATURES,
                head: false,
            }
        );
    }

    #[test]
    fn external_drafter_lifecycle_proposes_tokens_and_tracks_checkpoint() {
        let method = ExternalDraftMethod::new(
            Arc::new(MockDrafter {
                wants_features: false,
            }),
            3,
        )
        .unwrap();
        let mut state = method.create(None).unwrap();
        let mut reader = DummyReader;

        let effects = state
            .prime(
                RequestId(1),
                &[TokenId(10), TokenId(11)],
                Some(TokenId(12)),
                None,
                2,
                None,
                &mut reader,
            )
            .unwrap();
        assert!(effects.operations.is_empty());

        let greedy_spec = |position| SelectSpec {
            sampling: Sampling::Greedy,
            seed: 0,
            position,
            domain: 0,
            mask: None,
            shaping: Shaping::default(),
            history: None,
        };
        let selects = vec![greedy_spec(1), greedy_spec(2), greedy_spec(3)];
        match state.propose(RequestId(1), &selects) {
            Propose::Tokens { acceptable, front } => {
                assert_eq!(acceptable, vec![TokenId(13), TokenId(14), TokenId(15)]);
                assert!(front.is_empty());
            }
            other => panic!("expected Propose::Tokens, got {other:?}"),
        }

        // Suppose 2 of 3 drafts accepted (13, 14) + bonus token 20
        let obs = state
            .observe(
                RequestId(1),
                Verification {
                    inputs: &[TokenId(12), TokenId(13), TokenId(14), TokenId(15)],
                    accepted: 3, // anchor 12 + drafts 13, 14
                    next: TokenId(20),
                    features: None,
                },
                &mut reader,
            )
            .unwrap();
        assert!(obs.operations.is_empty());
        assert_eq!(state.checkpoint(), Err(MethodCheckpointError::Unsupported));
        assert!(method.create(Some(&MethodCheckpoint::Plain)).is_err());

        // Next proposal anchors on bonus token 20 -> 21, 22, 23
        match state.propose(RequestId(1), &selects) {
            Propose::Tokens { acceptable, .. } => {
                assert_eq!(acceptable, vec![TokenId(21), TokenId(22), TokenId(23)]);
            }
            other => panic!("expected Propose::Tokens, got {other:?}"),
        }
    }

    #[test]
    fn generation_with_external_drafter_runs_without_head_or_checkpoints() {
        let method = Arc::new(
            ExternalDraftMethod::new(
                Arc::new(MockDrafter {
                    wants_features: false,
                }),
                3,
            )
            .unwrap(),
        );
        let generation = Generation::new_with_method(
            vec![TokenId(10), TokenId(11)],
            InputLayout::new(2, vec![]).unwrap(),
            Options {
                max_tokens: 8,
                output_capacity: 8,
                context_limit: 32,
                vocabulary: 100,
                stop_tokens: BTreeSet::new(),
                suppressed_tokens: BTreeSet::new(),
                sampling: Sampling::Greedy,
                shaping: Shaping {
                    temperature: 0.0,
                    ..Default::default()
                },
                seed: 0,
                forced_quantum: 0,
                method: MethodChoice::External { proposals: 3 },
                end_of_generation: crate::EndOfGeneration::Stop,
                reasoning_budget: None,
            },
            None,
            method,
        )
        .unwrap();

        assert_eq!(
            generation.method_choice(),
            MethodChoice::External { proposals: 3 }
        );
        assert!(!generation.supports_prefix_checkpoints());
    }
}
