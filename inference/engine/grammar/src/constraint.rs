//! Per-request grammar state for generation.
use crate::{
    markers::Markers,
    vocabulary::{allowed, binding, check, mask, Masked, TokenTable},
    GrammarError, TokenId,
};
use llguidance::Matcher;
use magnitude_generation::Constraint;
use std::{cell::RefCell, sync::Arc};

/// Per-step matcher work counters from the most recent mask computation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MatchStats {
    pub slices_applied: usize,
    pub trie_nodes_walked: usize,
}

/// A bound grammar at an accepted position. Staging and forking copy the
/// parser state and share the request's lexer, which only caches DFA states.
pub struct GrammarConstraint {
    matcher: RefCell<Matcher>,
    markers: Arc<Markers>,
    cached_mask: RefCell<Option<Masked>>,
    last_mask: RefCell<Option<Masked>>,
    cached_forced: RefCell<Option<Arc<[TokenId]>>>,
    table: Arc<dyn TokenTable>,
    usable: Arc<[u32]>,
    projection: usize,
    position: usize,
    terminal: bool,
}

impl GrammarConstraint {
    pub(crate) fn new(
        matcher: Matcher,
        markers: Arc<Markers>,
        mask: Masked,
        table: Arc<dyn TokenTable>,
        usable: Arc<[u32]>,
        projection: usize,
    ) -> Self {
        Self {
            matcher: RefCell::new(matcher),
            markers,
            cached_mask: RefCell::new(Some(mask.clone())),
            last_mask: RefCell::new(Some(mask)),
            cached_forced: RefCell::new(None),
            table,
            usable,
            projection,
            position: 0,
            terminal: false,
        }
    }
    pub fn fork(&self) -> Self {
        Self {
            matcher: RefCell::new(self.matcher.borrow().clone()),
            markers: self.markers.clone(),
            cached_mask: RefCell::new(self.cached_mask.borrow().clone()),
            last_mask: RefCell::new(self.last_mask.borrow().clone()),
            cached_forced: RefCell::new(self.cached_forced.borrow().clone()),
            table: self.table.clone(),
            usable: self.usable.clone(),
            projection: self.projection,
            position: self.position,
            terminal: self.terminal,
        }
    }
    pub fn accepting(&self) -> Result<bool, GrammarError> {
        self.matcher
            .borrow_mut()
            .is_accepting()
            .map_err(|error| GrammarError::Binding(error.to_string()))
    }
    pub fn stopped(&self) -> bool {
        self.terminal
    }
    /// Work counters from the matcher's most recent mask computation.
    pub fn last_step_stats(&self) -> Result<MatchStats, GrammarError> {
        let matcher = self.matcher.borrow();
        let stats = matcher
            .last_step_stats()
            .map_err(|error| GrammarError::Binding(error.to_string()))?;
        Ok(MatchStats {
            slices_applied: stats.slices_applied,
            trie_nodes_walked: stats.trie_nodes_walked,
        })
    }
    fn compute_current_masked(&self) -> Result<Masked, GrammarError> {
        if let Some(masked) = self.cached_mask.borrow().as_ref() {
            return Ok(masked.clone());
        }
        let hint = self.last_mask.borrow().clone();
        let masked = mask(
            &mut self.matcher.borrow_mut(),
            &self.markers,
            &self.usable,
            self.projection,
            hint.as_ref(),
        )?;
        *self.cached_mask.borrow_mut() = Some(masked.clone());
        *self.last_mask.borrow_mut() = Some(masked.clone());
        Ok(masked)
    }
    pub fn advance(&self, tokens: &[TokenId]) -> Result<Self, GrammarError> {
        let violation = |message: &str| Err(GrammarError::Violation(message.into()));
        if self.terminal || tokens.is_empty() {
            return violation("a transition needs tokens and a live matcher");
        }
        if tokens
            .iter()
            .any(|token| token.0 as usize >= self.table.len() || !allowed(&self.usable, *token))
        {
            return violation("the transition contains unusable tokens");
        }
        let stops = self.table.stop_tokens();
        if tokens[..tokens.len() - 1]
            .iter()
            .any(|token| stops.contains(token))
        {
            return violation("the transition continues after a stop token");
        }
        let terminal = stops.contains(tokens.last().unwrap());
        let content = &tokens[..tokens.len() - usize::from(terminal)];
        let mut matcher = self.matcher.borrow().clone();
        if !content.is_empty() {
            let ids = content.iter().map(|token| token.0).collect::<Vec<_>>();
            let accepted = matcher
                .try_consume_tokens(&ids)
                .map_err(|error| GrammarError::Binding(error.to_string()))?;
            if accepted != ids.len() {
                return violation("the tokens violate the grammar");
            }
        }
        if terminal {
            let stop = *tokens.last().unwrap();
            let accepting = matcher
                .is_accepting()
                .map_err(|error| GrammarError::Binding(error.to_string()))?;
            if !accepting {
                return violation("the grammar does not end here");
            }
            // A finite grammar can stop as soon as its last content token is
            // consumed. Its mask still admits the engine's stop token, but
            // llguidance rejects another consume on that parser.
            if !matcher.is_stopped() {
                matcher
                    .consume_token(stop.0)
                    .map_err(|error| GrammarError::Binding(error.to_string()))?;
            }
        }
        check(&matcher)?;
        let last_mask = self
            .cached_mask
            .borrow()
            .clone()
            .or_else(|| self.last_mask.borrow().clone());
        Ok(Self {
            matcher: RefCell::new(matcher),
            markers: self.markers.clone(),
            cached_mask: RefCell::new(None),
            last_mask: RefCell::new(last_mask),
            cached_forced: RefCell::new(None),
            table: self.table.clone(),
            usable: self.usable.clone(),
            projection: self.projection,
            position: self.position + tokens.len(),
            terminal,
        })
    }
}

pub(crate) struct RollbackGuard<'a> {
    pub(crate) matcher: &'a mut Matcher,
    consumed: usize,
}

impl<'a> RollbackGuard<'a> {
    pub(crate) fn new(matcher: &'a mut Matcher) -> Self {
        Self {
            matcher,
            consumed: 0,
        }
    }
    pub(crate) fn consume(&mut self, tokens: &[u32]) -> Result<bool, GrammarError> {
        let accepted = self.matcher.try_consume_tokens(tokens).map_err(binding)?;
        self.consumed += accepted;
        check(self.matcher)?;
        Ok(accepted == tokens.len())
    }
}

impl Drop for RollbackGuard<'_> {
    fn drop(&mut self) {
        if self.consumed > 0 && !self.matcher.is_error() {
            self.matcher
                .rollback(self.consumed)
                .expect("llguidance rollback must succeed for compiled Lark grammars");
        }
    }
}

impl Constraint for GrammarConstraint {
    fn fork(&self) -> Box<dyn Constraint> {
        Box::new(GrammarConstraint::fork(self))
    }
    fn position(&self) -> usize {
        self.position
    }
    fn stage(&self, tokens: &[TokenId]) -> Result<Box<dyn Constraint>, String> {
        Ok(Box::new(self.advance(tokens).map_err(|e| e.to_string())?))
    }
    fn forced(&self, limit: usize) -> Result<Vec<TokenId>, String> {
        if limit == 0 {
            return Err("forced-token allowance must be positive".into());
        }
        if self.terminal {
            return Ok(Vec::new());
        }
        if let Some(cached) = self.cached_forced.borrow().as_ref() {
            return Ok(cached[..cached.len().min(limit)].to_vec());
        }
        let mut matcher = self.matcher.borrow_mut();
        let forced = matcher.compute_ff_tokens();
        check(&matcher).map_err(|e| e.to_string())?;
        let stops = self.table.stop_tokens();
        let cached: Arc<[TokenId]> = forced
            .into_iter()
            .map(TokenId)
            .take_while(|token| !stops.contains(token))
            .collect::<Vec<_>>()
            .into();
        let result = cached[..cached.len().min(limit)].to_vec();
        *self.cached_forced.borrow_mut() = Some(cached);
        Ok(result)
    }
    fn mask(&self) -> Result<Arc<[u32]>, String> {
        Ok(self
            .compute_current_masked()
            .map_err(|e| e.to_string())?
            .bits)
    }
    fn preview_masks(&self, proposal: &[TokenId]) -> Result<Vec<Option<Arc<[u32]>>>, String> {
        let mut out = Vec::with_capacity(proposal.len() + 1);
        let mut current = self.compute_current_masked().map_err(|e| e.to_string())?;
        out.push(current.as_option());
        if proposal.is_empty() {
            return Ok(out);
        }
        if self.terminal {
            out.resize(proposal.len() + 1, current.as_option());
            return Ok(out);
        }
        let mut matcher_ref = self.matcher.borrow_mut();
        let mut guard = RollbackGuard::new(&mut matcher_ref);
        let stops = self.table.stop_tokens();
        let mut terminal = false;
        for &token in proposal {
            if terminal || token.0 as usize >= self.table.len() || !allowed(&self.usable, token) {
                out.resize(proposal.len() + 1, current.as_option());
                break;
            }
            if stops.contains(&token) {
                let accepting = guard
                    .matcher
                    .is_accepting()
                    .map_err(|error| GrammarError::Binding(error.to_string()).to_string())?;
                if !accepting {
                    out.resize(proposal.len() + 1, current.as_option());
                    break;
                }
                if !guard.matcher.is_stopped() {
                    guard
                        .matcher
                        .consume_token(token.0)
                        .map_err(|error| GrammarError::Binding(error.to_string()).to_string())?;
                    guard.consumed += 1;
                }
                check(guard.matcher).map_err(|e| e.to_string())?;
                terminal = true;
            } else {
                if !guard.consume(&[token.0]).map_err(|e| e.to_string())? {
                    out.resize(proposal.len() + 1, current.as_option());
                    break;
                }
            }
            current = mask(
                guard.matcher,
                &self.markers,
                &self.usable,
                self.projection,
                Some(&current),
            )
            .map_err(|e| e.to_string())?;
            out.push(current.as_option());
        }
        drop(guard);
        Ok(out)
    }
}
