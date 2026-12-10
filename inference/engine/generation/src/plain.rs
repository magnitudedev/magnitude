use crate::method::{
    Method, MethodCheckpoint, MethodCheckpointError, MethodChoice, MethodEffects,
    MethodRequirements, MethodState, Propose, Verification,
};
use std::sync::Arc;
use magnitude_executor::{
    Demand, FeatureReader, FeatureRef, Operation, Outcome, RequestId, SelectSpec, TokenId,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct Plain;


/// A plain-selection method that also publishes every accepted row's target
/// features. This is the experimental ownership path for codec-token audio:
/// generation stays plain, while each output token carries the hidden row
/// that selected it.
pub struct FeaturePublishing {
    inner: Arc<dyn Method>,
}

impl FeaturePublishing {
    pub fn new(inner: Arc<dyn Method>) -> Result<Self, String> {
        if inner.capability() != MethodChoice::Plain {
            return Err("feature publication currently wraps only plain generation".into());
        }
        Ok(Self { inner })
    }
}

impl Method for FeaturePublishing {
    fn priming_requires_successor(&self) -> bool {
        self.inner.priming_requires_successor()
    }

    fn identity(&self) -> &str {
        self.inner.identity()
    }

    fn capability(&self) -> MethodChoice {
        self.inner.capability()
    }

    fn requires(&self) -> MethodRequirements {
        let mut requirements = self.inner.requires();
        requirements.prefill_demand |= Demand::FEATURES;
        requirements.closing_demand |= Demand::FEATURES;
        requirements.verify_demand |= Demand::FEATURES;
        requirements
    }

    fn publishes_target_features(&self) -> bool {
        true
    }

    fn embeds_prompt_tokens(&self) -> bool {
        self.inner.embeds_prompt_tokens()
    }

    fn proposals(&self) -> usize {
        self.inner.proposals()
    }

    fn max_verify_proposals(&self) -> usize {
        self.inner.max_verify_proposals()
    }

    fn create(
        &self,
        checkpoint: Option<&MethodCheckpoint>,
    ) -> Result<Box<dyn MethodState>, String> {
        self.inner.create(checkpoint)
    }

    fn decodes_two_rows(&self) -> bool {
        self.inner.decodes_two_rows()
    }

    fn observe_streamed_prior(&self, prior: Option<magnitude_executor::StreamedVerifyPrior>) {
        self.inner.observe_streamed_prior(prior)
    }

    fn observe_launch_prices(&self, prices: Option<magnitude_cost_model::LaunchPrices>) {
        self.inner.observe_launch_prices(prices)
    }
}

impl Method for Plain {
    fn identity(&self) -> &str {
        "plain"
    }

    fn capability(&self) -> MethodChoice {
        MethodChoice::Plain
    }

    fn requires(&self) -> MethodRequirements {
        MethodRequirements {
            prefill_demand: Demand::NONE,
            closing_demand: Demand::NONE,
            verify_demand: Demand::NONE,
            head: false,
        }
    }

    fn embeds_prompt_tokens(&self) -> bool {
        false
    }

    fn proposals(&self) -> usize {
        0
    }

    fn create(
        &self,
        checkpoint: Option<&MethodCheckpoint>,
    ) -> Result<Box<dyn MethodState>, String> {
        match checkpoint {
            None | Some(MethodCheckpoint::Plain) => Ok(Box::new(PlainState)),
            Some(MethodCheckpoint::Mtp(_) | MethodCheckpoint::DFlash(_)) => {
                Err("a drafter checkpoint cannot restore plain state".into())
            }
        }
    }
}

#[derive(Clone)]
struct PlainState;

impl MethodState for PlainState {
    fn fork_transition(&self) -> Box<dyn MethodState> {
        Box::new(self.clone())
    }

    fn priming_position(&self) -> Option<usize> {
        None
    }

    fn prime(
        &mut self,
        _: RequestId,
        _: &[TokenId],
        _: Option<TokenId>,
        _: Option<FeatureRef>,
        _: usize,
        _: Option<usize>,
        _: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        Ok(MethodEffects::default())
    }

    fn propose(&mut self, _: RequestId, _: &[SelectSpec]) -> Propose {
        Propose::empty()
    }

    fn observe(
        &mut self,
        _: RequestId,
        _: Verification<'_>,
        _: &mut dyn FeatureReader,
    ) -> Result<MethodEffects, String> {
        Ok(MethodEffects::default())
    }

    fn reconcile(&mut self, _: &Operation, _: Outcome) -> Result<(), String> {
        Err("plain generation cannot receive method operations".into())
    }

    fn checkpoint(&self) -> Result<MethodCheckpoint, MethodCheckpointError> {
        Ok(MethodCheckpoint::Plain)
    }

    fn evict(&mut self) {}

    fn reclaimable(&self) -> u64 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_has_no_head_work_or_state() {
        let plain = Plain;
        assert_eq!(plain.identity(), "plain");
        assert_eq!(plain.proposals(), 0);
        assert!(!plain.decodes_two_rows(), "plain decode runs no front pass");
        assert_eq!(
            plain.requires(),
            MethodRequirements {
                prefill_demand: Demand::NONE,
                closing_demand: Demand::NONE,
                verify_demand: Demand::NONE,
                head: false,
            }
        );
        let mut state = plain.create(None).unwrap();
        let select = SelectSpec {
            sampling: magnitude_executor::Sampling::Greedy,
            seed: 0,
            position: 0,
            domain: 0,
            mask: None,
            shaping: magnitude_executor::Shaping::default(),
            history: None,
        };
        assert_eq!(
            state.propose(RequestId(1), &[select]),
            Propose::empty()
        );
        assert_eq!(state.checkpoint().unwrap(), MethodCheckpoint::Plain);
        assert_eq!(state.reclaimable(), 0);
    }
}
