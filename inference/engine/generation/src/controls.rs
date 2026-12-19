//! Request-local generation controls that restrict selection independently of
//! any output grammar: end-of-generation suppression and the hard reasoning
//! budget. Both compose with the request's grammar constraint as one
//! [`Constraint`], so every selection path (prefill completion, forced runs,
//! proposals and verification) observes them without a second mechanism.
use crate::{Constraint, TokenId};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, sync::Arc};

/// Whether the model's end-of-generation tokens terminate the request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndOfGeneration {
    /// A selected stop token finishes the request.
    #[default]
    Stop,
    /// Stop tokens are never selected; the request ends at its token or
    /// context limit (`ignore_eos`).
    Suppress,
}

/// An engine-enforced cap on reasoning tokens. Reasoning is delimited by the
/// template's start and end tag token sequences; once `tokens` reasoning
/// tokens have been accepted without the model closing reasoning itself, the
/// end sequence is forced. There is no automatic mapping from reasoning effort
/// to a budget: a budget exists only when the caller requested one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningBudget {
    pub tokens: u32,
    pub start: Vec<TokenId>,
    pub end: Vec<TokenId>,
    /// The prompt already opened reasoning (the generation prefix ends with the
    /// start tag), so counting begins with the first generated token.
    pub open: bool,
}

impl ReasoningBudget {
    pub fn validate(&self, vocabulary: usize) -> Result<(), String> {
        if self.tokens == 0
            || self.start.is_empty()
            || self.end.is_empty()
            || self
                .start
                .iter()
                .chain(&self.end)
                .any(|token| token.0 as usize >= vocabulary)
        {
            return Err("reasoning budget requires positive tokens and in-vocabulary tags".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Reasoning has not started; the start tag may still open it.
    Before,
    /// Reasoning is open with this many counted tokens.
    Reasoning(u32),
    /// The budget is spent; this many end-tag tokens were already forced.
    Closing(usize),
    /// Reasoning closed; the budget no longer restricts selection.
    After,
}

#[derive(Clone)]
struct Budget {
    spec: Arc<ReasoningBudget>,
    phase: Phase,
    /// Recent tokens, bounded by the longest tag, for tag recognition.
    recent: Vec<TokenId>,
}

impl Budget {
    fn new(spec: ReasoningBudget) -> Self {
        let phase = if spec.open {
            Phase::Reasoning(0)
        } else {
            Phase::Before
        };
        Self {
            spec: Arc::new(spec),
            phase,
            recent: Vec::new(),
        }
    }

    fn forced_token(&self) -> Option<TokenId> {
        match self.phase {
            Phase::Closing(index) => Some(self.spec.end[index]),
            _ => None,
        }
    }

    fn accept(&mut self, token: TokenId) -> Result<(), String> {
        let window = self.spec.start.len().max(self.spec.end.len());
        self.recent.push(token);
        if self.recent.len() > window {
            self.recent.remove(0);
        }
        self.phase = match self.phase {
            Phase::Before if self.recent.ends_with(&self.spec.start) => {
                self.recent.clear();
                Phase::Reasoning(0)
            }
            Phase::Before => Phase::Before,
            Phase::Reasoning(_) if self.recent.ends_with(&self.spec.end) => Phase::After,
            Phase::Reasoning(count) => {
                let count = count + 1;
                if count >= self.spec.tokens {
                    // A partially emitted end tag is completed, not restarted.
                    let started = (1..self.spec.end.len())
                        .rev()
                        .find(|length| self.recent.ends_with(&self.spec.end[..*length]))
                        .unwrap_or(0);
                    Phase::Closing(started)
                } else {
                    Phase::Reasoning(count)
                }
            }
            Phase::Closing(index) => {
                if token != self.spec.end[index] {
                    return Err("token violates forced reasoning closure".into());
                }
                if index + 1 == self.spec.end.len() {
                    Phase::After
                } else {
                    Phase::Closing(index + 1)
                }
            }
            Phase::After => Phase::After,
        };
        Ok(())
    }

    /// Tokens of an inner forced run that the budget still admits unchanged.
    fn admits(&self, tokens: &[TokenId]) -> usize {
        let mut preview = self.clone();
        for (index, token) in tokens.iter().enumerate() {
            if preview.forced_token().is_some() || preview.accept(*token).is_err() {
                return index;
            }
        }
        tokens.len()
    }
}

/// The request's grammar (if any) composed with its generation controls.
pub(crate) struct Controlled {
    inner: Option<Box<dyn Constraint>>,
    suppressed: Option<Arc<BTreeSet<TokenId>>>,
    budget: Option<Budget>,
    vocabulary: usize,
    position: usize,
}

impl Controlled {
    /// `None` when no control restricts selection, leaving the grammar as is.
    pub(crate) fn compose(
        inner: Option<Box<dyn Constraint>>,
        end_of_generation: EndOfGeneration,
        stop_tokens: &BTreeSet<TokenId>,
        never: &BTreeSet<TokenId>,
        budget: Option<&ReasoningBudget>,
        vocabulary: usize,
    ) -> Result<Option<Box<dyn Constraint>>, String> {
        // The tokens selection excludes: the model's never-selected tokens,
        // plus its stop tokens when end of generation is suppressed.
        let suppressed: BTreeSet<TokenId> = match end_of_generation {
            EndOfGeneration::Suppress => never.union(stop_tokens).copied().collect(),
            EndOfGeneration::Stop => never.clone(),
        };
        if suppressed.is_empty() && budget.is_none() {
            return Ok(inner);
        }
        if let Some(budget) = budget {
            budget.validate(vocabulary)?;
            if budget.end.iter().any(|token| suppressed.contains(token)) {
                return Err("reasoning end tag cannot use a suppressed token".into());
            }
        }
        let position = inner.as_ref().map_or(0, |inner| inner.position());
        Ok(Some(Box::new(Self {
            inner,
            suppressed: (!suppressed.is_empty()).then(|| Arc::new(suppressed)),
            budget: budget.cloned().map(Budget::new),
            vocabulary,
            position,
        })))
    }
}

fn single(vocabulary: usize, token: TokenId) -> Arc<[u32]> {
    let mut mask = vec![0u32; vocabulary.div_ceil(32)];
    mask[token.0 as usize / 32] |= 1 << (token.0 % 32);
    mask.into()
}

impl Constraint for Controlled {
    fn position(&self) -> usize {
        self.position
    }

    fn fork(&self) -> Box<dyn Constraint> {
        Box::new(Self {
            inner: self.inner.as_ref().map(|inner| inner.fork()),
            suppressed: self.suppressed.clone(),
            budget: self.budget.clone(),
            vocabulary: self.vocabulary,
            position: self.position,
        })
    }

    fn stage(&self, tokens: &[TokenId]) -> Result<Box<dyn Constraint>, String> {
        if let Some(suppressed) = &self.suppressed {
            if tokens.iter().any(|token| suppressed.contains(token)) {
                return Err("suppressed token was selected".into());
            }
        }
        let mut budget = self.budget.clone();
        if let Some(budget) = budget.as_mut() {
            for token in tokens {
                budget.accept(*token)?;
            }
        }
        let inner = self
            .inner
            .as_ref()
            .map(|inner| inner.stage(tokens))
            .transpose()?;
        Ok(Box::new(Self {
            inner,
            suppressed: self.suppressed.clone(),
            budget,
            vocabulary: self.vocabulary,
            position: self.position + tokens.len(),
        }))
    }

    fn forced(&self, limit: usize) -> Result<Vec<TokenId>, String> {
        if limit == 0 {
            return Err("forced-token allowance must be positive".into());
        }
        if let Some(budget) = &self.budget {
            if let Phase::Closing(index) = budget.phase {
                let closing = &budget.spec.end[index..];
                let count = closing.len().min(limit);
                let Some(inner) = &self.inner else {
                    return Ok(closing[..count].to_vec());
                };
                let mut admitted = Vec::with_capacity(count);
                let mut current: Option<Box<dyn Constraint>> = None;
                for &token in &closing[..count] {
                    let state = current.as_deref().unwrap_or(inner.as_ref());
                    match state.stage(&[token]) {
                        Ok(next) => {
                            admitted.push(token);
                            current = Some(next);
                        }
                        Err(_) => break,
                    }
                }
                return Ok(admitted);
            }
        }
        let Some(inner) = &self.inner else {
            return Ok(Vec::new());
        };
        let mut forced = inner.forced(limit)?;
        if let Some(suppressed) = &self.suppressed {
            if let Some(end) = forced.iter().position(|token| suppressed.contains(token)) {
                forced.truncate(end);
            }
        }
        if let Some(budget) = &self.budget {
            forced.truncate(budget.admits(&forced));
        }
        Ok(forced)
    }

    fn selection_mask(&self) -> Result<Option<Arc<[u32]>>, String> {
        // A budget continues tracking accepted tokens even when it currently
        // allows the entire projection. Check again for every preview row:
        // a speculative step can cross into or out of forced closure.
        if self.inner.is_none()
            && self.suppressed.is_none()
            && self.budget.as_ref().and_then(Budget::forced_token).is_none()
        {
            return Ok(None);
        }
        self.mask().map(Some)
    }

    fn mask(&self) -> Result<Arc<[u32]>, String> {
        if let Some(token) = self.budget.as_ref().and_then(Budget::forced_token) {
            if let Some(inner) = &self.inner {
                let inner_mask = inner.mask()?;
                let word = token.0 as usize / 32;
                let bit = 1u32 << (token.0 % 32);
                if inner_mask.get(word).is_none_or(|bits| *bits & bit == 0) {
                    return Ok(vec![0u32; self.vocabulary.div_ceil(32)].into());
                }
            }
            return Ok(single(self.vocabulary, token));
        }
        let mut mask = match &self.inner {
            Some(inner) => inner.mask()?.to_vec(),
            None => {
                let mut mask = vec![u32::MAX; self.vocabulary.div_ceil(32)];
                if self.vocabulary % 32 != 0 {
                    *mask.last_mut().unwrap() = (1u32 << (self.vocabulary % 32)) - 1;
                }
                mask
            }
        };
        if let Some(suppressed) = &self.suppressed {
            for token in suppressed.iter() {
                if let Some(word) = mask.get_mut(token.0 as usize / 32) {
                    *word &= !(1 << (token.0 % 32));
                }
            }
        }
        Ok(mask.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allowed(mask: &[u32]) -> Vec<u32> {
        (0..mask.len() as u32 * 32)
            .filter(|id| mask[*id as usize / 32] & (1 << (id % 32)) != 0)
            .collect()
    }

    fn budget(tokens: u32, open: bool) -> ReasoningBudget {
        ReasoningBudget {
            tokens,
            start: vec![TokenId(10)],
            end: vec![TokenId(11), TokenId(12)],
            open,
        }
    }

    fn controlled(
        end_of_generation: EndOfGeneration,
        budget: Option<ReasoningBudget>,
    ) -> Box<dyn Constraint> {
        Controlled::compose(
            None,
            end_of_generation,
            &BTreeSet::from([TokenId(13)]),
            &BTreeSet::new(),
            budget.as_ref(),
            14,
        )
        .unwrap()
        .unwrap()
    }

    #[test]
    fn mesh_selection_mask_tracks_512_budget_and_forced_closure() {
        let state = controlled(EndOfGeneration::Stop, Some(budget(512, true)));
        let state = state.stage(&[TokenId(1); 511]).unwrap();
        assert!(state.selection_mask().unwrap().is_none());
        assert_eq!(allowed(&state.mask().unwrap()).len(), 14);

        // One MTP proposal straddles both forced end tokens.
        let rows = crate::verification_selects(
            511, &[], &[TokenId(1), TokenId(11), TokenId(12)], Some(state.as_ref()),
            crate::Sampling::Greedy,
            crate::Shaping { temperature: 0.0, top_k: 40, top_p: 0.95, ..Default::default() },
            42,
        ).unwrap();
        let enabled = std::env::var_os("MAGNITUDE_MESH_GPU_SAMPLE").as_deref() == Some(std::ffi::OsStr::new("1"));
        assert_eq!(rows[0].is_raw_greedy(), enabled);
        assert_eq!(allowed(rows[1].mask.as_deref().unwrap()), vec![11]);
        assert_eq!(allowed(rows[2].mask.as_deref().unwrap()), vec![12]);
        assert_eq!(rows[3].is_raw_greedy(), enabled);
        assert_eq!(state.position(), 511);
        let closing = state.stage(&[TokenId(1)]).unwrap();
        assert!(closing.stage(&[TokenId(2)]).is_err());
        let after = closing.stage(&[TokenId(11), TokenId(12)]).unwrap();
        assert!(after.selection_mask().unwrap().is_none());
    }

    #[test]
    fn mesh_selection_mask_preserves_suppression_grammar_and_sampling() {
        let suppressed = Controlled::compose(
            None, EndOfGeneration::Suppress, &BTreeSet::from([TokenId(13)]),
            &BTreeSet::from([TokenId(7)]), Some(&budget(512, true)), 14,
        ).unwrap().unwrap();
        let kept = suppressed.selection_mask().unwrap().unwrap();
        assert_eq!(kept, suppressed.mask().unwrap());
        assert!(!allowed(&kept).contains(&7) && !allowed(&kept).contains(&13));

        let inner = AllowSet {
            allowed: BTreeSet::from([TokenId(1)]), vocabulary: 14, position: 0,
        };
        let grammar = Controlled::compose(
            Some(Box::new(inner)), EndOfGeneration::Stop, &BTreeSet::new(),
            &BTreeSet::new(), Some(&budget(1, true)), 14,
        ).unwrap().unwrap();
        assert_eq!(allowed(&grammar.selection_mask().unwrap().unwrap()), vec![1]);
        let conflict = grammar.stage(&[TokenId(1)]).unwrap();
        assert!(allowed(&conflict.selection_mask().unwrap().unwrap()).is_empty());

        let open = controlled(EndOfGeneration::Stop, Some(budget(512, true)));
        for (sampling, shaping) in [
            (crate::Sampling::Categorical, crate::Shaping::default()),
            (crate::Sampling::Greedy, crate::Shaping {
                temperature: 0.0, repetition_penalty: 1.1, ..Default::default()
            }),
        ] {
            let mask = crate::shaping::mask_for_spec(Some(open.as_ref()), sampling, shaping);
            assert_eq!(mask.unwrap().unwrap(), open.mask().unwrap());
        }
    }

    #[test]
    fn uncontrolled_requests_keep_their_grammar_untouched() {
        assert!(Controlled::compose(
            None,
            EndOfGeneration::Stop,
            &BTreeSet::from([TokenId(13)]),
            &BTreeSet::new(),
            None,
            14
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn never_selected_tokens_are_masked_whether_or_not_generation_can_end() {
        for end_of_generation in [EndOfGeneration::Stop, EndOfGeneration::Suppress] {
            let state = Controlled::compose(
                None,
                end_of_generation,
                &BTreeSet::from([TokenId(13)]),
                &BTreeSet::from([TokenId(3), TokenId(7)]),
                None,
                14,
            )
            .unwrap()
            .unwrap();
            let mut expected: Vec<u32> = (0..14).filter(|id| ![3, 7].contains(id)).collect();
            if end_of_generation == EndOfGeneration::Suppress {
                expected.retain(|id| *id != 13);
            }
            assert_eq!(allowed(&state.mask().unwrap()), expected);
            assert!(state.stage(&[TokenId(7)]).is_err());
        }
    }

    #[test]
    fn suppression_removes_only_stop_tokens_from_selection() {
        let state = controlled(EndOfGeneration::Suppress, None);
        assert_eq!(allowed(&state.mask().unwrap()), (0..13).collect::<Vec<_>>());
        assert!(state.stage(&[TokenId(13)]).is_err());
        assert_eq!(state.stage(&[TokenId(1)]).unwrap().position(), 1);
    }

    #[test]
    fn spent_open_budget_forces_the_end_tag_then_releases_selection() {
        let mut state = controlled(EndOfGeneration::Stop, Some(budget(2, true)));
        state = state.stage(&[TokenId(1)]).unwrap();
        assert_eq!(allowed(&state.mask().unwrap()).len(), 14);
        state = state.stage(&[TokenId(2)]).unwrap();
        assert_eq!(allowed(&state.mask().unwrap()), vec![11]);
        assert_eq!(state.forced(8).unwrap(), vec![TokenId(11), TokenId(12)]);
        assert!(state.stage(&[TokenId(3)]).is_err());
        state = state.stage(&[TokenId(11), TokenId(12)]).unwrap();
        assert_eq!(allowed(&state.mask().unwrap()).len(), 14);
        assert_eq!(state.position(), 4);
    }

    #[test]
    fn budget_counts_only_after_the_model_opens_reasoning() {
        let mut state = controlled(EndOfGeneration::Stop, Some(budget(1, false)));
        state = state.stage(&[TokenId(1), TokenId(2)]).unwrap();
        assert_eq!(allowed(&state.mask().unwrap()).len(), 14);
        state = state.stage(&[TokenId(10), TokenId(4)]).unwrap();
        assert_eq!(allowed(&state.mask().unwrap()), vec![11]);
    }

    #[test]
    fn model_closing_reasoning_within_budget_ends_the_restriction() {
        let mut state = controlled(EndOfGeneration::Stop, Some(budget(3, true)));
        state = state
            .stage(&[TokenId(1), TokenId(11), TokenId(12), TokenId(5), TokenId(6)])
            .unwrap();
        assert_eq!(allowed(&state.mask().unwrap()).len(), 14);
    }

    #[test]
    fn a_partially_emitted_end_tag_is_completed_when_the_budget_runs_out() {
        let mut state = controlled(EndOfGeneration::Stop, Some(budget(2, true)));
        state = state.stage(&[TokenId(1), TokenId(11)]).unwrap();
        assert_eq!(allowed(&state.mask().unwrap()), vec![12]);
    }

    #[test]
    fn overlapping_start_and_end_tags_do_not_prematurely_close_reasoning() {
        // Start tag [10, 11] overlaps end tag [11, 12]: emitting 12 right after
        // the start tag must count as a reasoning token, not close reasoning.
        let overlapping = ReasoningBudget {
            tokens: 2,
            start: vec![TokenId(10), TokenId(11)],
            end: vec![TokenId(11), TokenId(12)],
            open: false,
        };
        let mut state = controlled(EndOfGeneration::Stop, Some(overlapping));
        state = state.stage(&[TokenId(10), TokenId(11), TokenId(12)]).unwrap();
        assert_eq!(allowed(&state.mask().unwrap()).len(), 14);
        // One more reasoning token spends the budget and forces [11, 12].
        state = state.stage(&[TokenId(4)]).unwrap();
        assert_eq!(allowed(&state.mask().unwrap()), vec![11]);
        assert_eq!(state.forced(4).unwrap(), vec![TokenId(11), TokenId(12)]);
    }

    #[derive(Clone)]
    struct AllowSet {
        allowed: BTreeSet<TokenId>,
        vocabulary: usize,
        position: usize,
    }

    impl Constraint for AllowSet {
        fn position(&self) -> usize {
            self.position
        }
        fn fork(&self) -> Box<dyn Constraint> {
            Box::new(self.clone())
        }
        fn stage(&self, tokens: &[TokenId]) -> Result<Box<dyn Constraint>, String> {
            if tokens.iter().any(|token| !self.allowed.contains(token)) {
                return Err("token rejected by inner constraint".into());
            }
            Ok(Box::new(Self {
                position: self.position + tokens.len(),
                ..self.clone()
            }))
        }
        fn forced(&self, _limit: usize) -> Result<Vec<TokenId>, String> {
            Ok(Vec::new())
        }
        fn mask(&self) -> Result<Arc<[u32]>, String> {
            let mut mask = vec![0u32; self.vocabulary.div_ceil(32)];
            for token in &self.allowed {
                mask[token.0 as usize / 32] |= 1 << (token.0 % 32);
            }
            Ok(mask.into())
        }
    }

    #[test]
    fn closing_budget_intersects_forced_tokens_and_mask_with_inner_constraint() {
        let compose = |allowed_tokens: &[u32]| {
            let inner = AllowSet {
                allowed: allowed_tokens.iter().copied().map(TokenId).collect(),
                vocabulary: 14,
                position: 0,
            };
            Controlled::compose(
                Some(Box::new(inner)),
                EndOfGeneration::Stop,
                &BTreeSet::from([TokenId(13)]),
                &BTreeSet::new(),
                Some(&budget(1, true)),
                14,
            )
            .unwrap()
            .unwrap()
        };

        // Inner admits the entire end tag [11, 12].
        let state = compose(&[1, 11, 12]).stage(&[TokenId(1)]).unwrap();
        assert_eq!(state.forced(8).unwrap(), vec![TokenId(11), TokenId(12)]);
        assert_eq!(allowed(&state.mask().unwrap()), vec![11]);

        // Inner admits only the first end-tag token 11, rejecting 12.
        let state = compose(&[1, 11]).stage(&[TokenId(1)]).unwrap();
        assert_eq!(state.forced(8).unwrap(), vec![TokenId(11)]);
        assert_eq!(allowed(&state.mask().unwrap()), vec![11]);
        let state = state.stage(&[TokenId(11)]).unwrap();
        assert!(state.forced(8).unwrap().is_empty());
        assert!(allowed(&state.mask().unwrap()).is_empty());

        // Inner rejects the first end-tag token 11 outright.
        let state = compose(&[1, 2]).stage(&[TokenId(1)]).unwrap();
        assert!(state.forced(8).unwrap().is_empty());
        assert!(allowed(&state.mask().unwrap()).is_empty());
    }
}
