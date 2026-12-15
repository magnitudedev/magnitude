//! The declared routing experiment used for a cold bank quote. This is
//! conditional on the supplied scenario. Observed layers use LiveDecode,
//! including its joint request counts, without blending in this experiment.
use crate::RoutingScenario;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissModel {
    experts: u64,
    choices: u64,
}

impl RoutingScenario {
    pub fn misses(self, experts: u64, choices: u64) -> MissModel {
        assert!(
            0 < choices && choices <= experts,
            "{choices} chosen of {experts} experts"
        );
        match self {
            Self::IndependentUniformTopK => MissModel { experts, choices },
        }
    }
}

impl MissModel {
    /// Exchangeability gives every expert the same inclusion probability,
    /// including in a union of multiple rows. No rank histogram is implied.
    pub fn misses(&self, share: f64) -> f64 {
        assert!((0. ..=1.).contains(&share), "invalid bank share {share}");
        1. - share
    }

    pub fn misses_for(&self, share: f64, rows: f64) -> f64 {
        assert!(rows.is_finite() && rows >= 0.);
        if rows == 0. {
            0.
        } else {
            self.misses(share)
        }
    }

    pub(crate) fn holding_curve(&self, rows: f64) -> (f64, Vec<f64>) {
        let misses = (0..=self.experts)
            .map(|held| self.misses_for(held as f64 / self.experts as f64, rows))
            .collect();
        (self.routed(rows), misses)
    }

    /// A request occurs unless all k distinct selections are held.
    /// P(all held) = C(H,k)/C(E,k), evaluated without factorials. A
    /// fractional holding denotes a mixture of adjacent whole capacities.
    pub fn requests(&self, share: f64) -> f64 {
        assert!((0. ..=1.).contains(&share), "invalid bank share {share}");
        let held = share * self.experts as f64;
        let full = held.floor() as u64;
        let at = |h: u64| {
            if h < self.choices {
                return 1.;
            }
            if h >= self.experts {
                return 0.;
            }
            // Sum disjoint first-miss events, avoiding 1 - near_one.
            let mut hit = 1.;
            let mut miss = 0.;
            for i in 0..self.choices {
                miss += hit * ((self.experts - h) as f64 / (self.experts - i) as f64);
                hit *= (h - i) as f64 / (self.experts - i) as f64;
            }
            miss.min(1.)
        };
        let first = at(full);
        if held.fract() == 0. {
            first
        } else {
            first + held.fract() * (at(full + 1) - first)
        }
    }

    pub fn routed(&self, rows: f64) -> f64 {
        seismic_measure::pricing::expert_union_for_rows(self.experts, self.choices, rows)
    }

    pub fn marginal_hits(&self, slot: u64, rows: f64) -> f64 {
        if slot >= self.experts {
            0.
        } else {
            self.routed(rows) / self.experts as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_held_permutation_matches_independent_subset_enumeration() {
        for e in 1u32..=6 {
            for k in 1..=e {
                let model = RoutingScenario::IndependentUniformTopK.misses(e.into(), k.into());
                let choices: Vec<_> = (1..1u32 << e).filter(|v| v.count_ones() == k).collect();
                for held in 0..1u32 << e {
                    let share = held.count_ones() as f64 / e as f64;
                    let misses = choices.iter().filter(|&&r| r & !held != 0).count();
                    let pairs = choices
                        .iter()
                        .flat_map(|&a| choices.iter().map(move |&b| a | b));
                    let (mut union, mut cold) = (0, 0);
                    for u in pairs {
                        union += u.count_ones();
                        cold += (u & !held).count_ones();
                    }
                    assert!(
                        (model.requests(share) - misses as f64 / choices.len() as f64).abs()
                            < 1e-12
                    );
                    assert!(
                        (model.routed(2.) - union as f64 / choices.len().pow(2) as f64).abs()
                            < 1e-12
                    );
                    assert!(
                        (model.misses_for(share, 2.) - cold as f64 / union as f64).abs() < 1e-12
                    );
                }
            }
        }
    }

    #[test]
    fn prepared_holding_curve_preserves_fractional_slots_and_tails() {
        for experts in [49, 128, 384] {
            let model = RoutingScenario::IndependentUniformTopK.misses(experts, 6);
            for rows in [1., 2., 19., 1024.] {
                let (routed, curve) = model.holding_curve(rows);
                assert_eq!(routed.to_bits(), model.routed(rows).to_bits());
                for (i, miss) in curve.into_iter().enumerate() {
                    let share = i as f64 / experts as f64;
                    assert_eq!(miss.to_bits(), model.misses_for(share, rows).to_bits());
                }
            }
        }
        let model = RoutingScenario::IndependentUniformTopK.misses(4, 2);
        assert_eq!(model.routed(0.), 0.);
        assert_eq!(model.misses_for(0., 0.), 0.);
        assert!((model.requests(0.625) - 2. / 3.).abs() < 1e-12);
    }
}
