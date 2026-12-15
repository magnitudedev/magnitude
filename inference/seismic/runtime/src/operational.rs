//! Direct device replay observations. They never populate memory tier rates
//! or authorize a synthetic execution. Only a measured completion supplies
//! an observation. The caller owns semantic and private-output validation.
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};

/// A request is fixed within one live device opening. The request digest
/// includes bindings, aliasing, contents and replay conditions. The program
/// digest distinguishes formed executable and physical launch sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct ReplayScope {
    pub(crate) opening: u64,
    pub(crate) request: [u8; 32],
    pub(crate) program: [u8; 32],
    /// Arm-local destination and scratch identities, including offsets.
    pub(crate) bindings: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ReplayObservation {
    scope: ReplayScope,
    device_ns: f64,
    completion: u64,
}

impl ReplayScope {
    pub(crate) fn observe(self, device_ns: f64) -> Result<ReplayObservation, String> {
        if !device_ns.is_finite() || device_ns <= 0. {
            return Err("device replay requires a positive finite duration".into());
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let completion = NEXT
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("exhausted device replay completion sequence");
        Ok(ReplayObservation {
            scope: self,
            device_ns,
            completion,
        })
    }

    fn check_pair([a, b]: [Self; 2]) -> Result<(), String> {
        if a.opening != b.opening || a.request != b.request {
            return Err("different device opening or bound replay request".into());
        }
        if a.program == b.program {
            return Err("both replay arms refer to the same program".into());
        }
        Ok(())
    }
}

impl ReplayObservation {
    pub fn scope(&self) -> ReplayScope {
        self.scope
    }
    pub fn device_ns(&self) -> f64 {
        self.device_ns
    }

    pub fn pair([a, b]: [&Self; 2]) -> Result<(), String> {
        ReplayScope::check_pair([a.scope, b.scope])
    }

    /// Compare the supplied pair only. The caller allocates error across
    /// comparisons and clocks before collecting measurements. A pair with
    /// no resolved direction has no winner. Each block must be ABBA or BAAB.
    pub fn order(
        pair: [ReplayScope; 2],
        rounds: impl IntoIterator<Item = [Self; 4]>,
        tail_error: f64,
    ) -> Result<Option<ReplayScope>, String> {
        ReplayScope::check_pair(pair)?;
        if !(0. < tail_error && tail_error < 1.) {
            return Err("invalid paired replay error allocation".into());
        }
        let mut deltas = Vec::new();
        let mut last = None;
        for block in rounds {
            let first = usize::from(block[0].scope == pair[1]);
            let second = 1 - first;
            for (sample, side) in block.iter().zip([first, second, second, first]) {
                if sample.scope != pair[side] || last.is_some_and(|n| sample.completion <= n) {
                    return Err(
                        "wrong replay scope, repeated completion or invalid block order".into(),
                    );
                }
                last = Some(sample.completion);
            }
            let [a, b, c, d] = block.map(|x| x.device_ns / 1e9);
            let difference = (b + c) / 2. - (a + d) / 2.;
            deltas.push(if first == 0 { difference } else { -difference });
        }
        if deltas.is_empty() {
            return Ok(None);
        }
        Ok(
            match seismic_measure::Timing::of(&deltas, tail_error).interval {
                Some((lo, _)) if lo > 0. => Some(pair[0]),
                Some((_, hi)) if hi < 0. => Some(pair[1]),
                _ => None,
            },
        )
    }
}

#[test]
fn operational_replay_requires_matched_distinct_ordered_evidence() {
    let a = ReplayScope {
        opening: 1,
        request: [2; 32],
        program: [3; 32],
        bindings: [7; 32],
    };
    let b = ReplayScope {
        program: [4; 32],
        bindings: [8; 32],
        ..a
    };
    let pair = [a, b];
    let order = |rounds: Vec<_>| ReplayObservation::order(pair, rounds, 0.05);
    assert_eq!(order(vec![]).unwrap(), None);
    for invalid in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(a.observe(invalid).is_err());
    }
    for other in [
        a,
        ReplayScope {
            bindings: [9; 32],
            ..a
        },
        ReplayScope { opening: 2, ..b },
        ReplayScope {
            request: [0; 32],
            ..b
        },
    ] {
        assert!(
            ReplayObservation::pair([&a.observe(1.).unwrap(), &other.observe(2.).unwrap()])
                .is_err()
        );
    }
    let rounds = |ta, tb| {
        (0..32)
            .map(|i| {
                let sequence = if i % 2 == 0 {
                    [a, b, b, a]
                } else {
                    [b, a, a, b]
                };
                sequence.map(|scope| scope.observe(if scope == a { ta } else { tb }).unwrap())
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(order(rounds(1., 2.)).unwrap(), Some(a));
    assert_eq!(order(rounds(2., 1.)).unwrap(), Some(b));
    assert_eq!(order(rounds(1., 1.)).unwrap(), None);
    let block = rounds(1., 2.)[0];
    assert!(order(vec![block, block]).is_err());
    let mut wrong = rounds(1., 2.);
    wrong[3][1] = ReplayScope {
        request: [5; 32],
        ..a
    }
    .observe(1.)
    .unwrap();
    assert!(order(wrong).is_err());
}
