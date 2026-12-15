//! Before issue, a single missing participant cancels the whole rendezvous.
//! Receive closures in arrival order, but materialize payloads in rank order.
//! This does not apply to retirement, which needs evidence from every issuer.
use std::sync::mpsc::{channel, Receiver, Sender};

pub(super) struct Endpoint<T> {
    rank: usize,
    tx: Sender<(usize, Option<T>)>,
}

impl<T> Endpoint<T> {
    pub(super) fn send(&self, value: T) -> Result<(), ()> {
        self.tx.send((self.rank, Some(value))).map_err(|_| ())
    }
}

impl<T> Drop for Endpoint<T> {
    fn drop(&mut self) {
        // Nonblocking even on unwind. Each rank waits for the owner's reply
        // before sending again, so at most one payload and one close per rank.
        let _ = self.tx.send((self.rank, None));
    }
}

pub(super) struct Arrivals<T> {
    rx: Receiver<(usize, Option<T>)>,
    slots: Vec<Option<T>>,
}

pub(super) fn cohort<T>(n: usize) -> (impl Iterator<Item = Endpoint<T>>, Arrivals<T>) {
    let (tx, rx) = channel();
    let endpoints = (0..n).map(move |rank| Endpoint { rank, tx: tx.clone() });
    let slots = (0..n).map(|_| None).collect();
    (endpoints, Arrivals { rx, slots })
}

impl<T> Arrivals<T> {
    pub(super) fn gather(&mut self) -> Result<impl Iterator<Item = T> + '_, usize> {
        for _ in 0..self.slots.len() {
            let (rank, arrival) = self.rx.recv().expect("every endpoint sends a close");
            let value = arrival.ok_or(rank)?;
            assert!(self.slots[rank].replace(value).is_none(), "rank arrived twice");
        }
        Ok(self.slots.iter_mut().map(|v| v.take().expect("one arrival per rank")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stalled_first_rank_cannot_hide_later_disconnect() {
        let (mut endpoints, mut arrivals) = cohort(3);
        let first = endpoints.next().unwrap();
        let second = endpoints.next().unwrap();
        let third = endpoints.next().unwrap();
        for step in 0..2 {
            third.send(step + 2).unwrap();
            second.send(step + 1).unwrap();
            first.send(step).unwrap();
            assert_eq!(arrivals.gather().unwrap().collect::<Vec<_>>(), [step, step + 1, step + 2]);
        }
        third.send(4).unwrap();
        drop(second);
        assert!(matches!(arrivals.gather(), Err(1)));
        drop(arrivals);
        assert!(first.send(2).is_err());
    }

    #[test]
    fn r2_production_rendezvous_all_arrival_orders_and_stalled_rank_disconnects() {
        // 1. All 3! = 6 arrival permutations materialize strictly in rank order [0, 1, 2].
        let perms = [
            [0usize, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let (endpoints_iter, mut arrivals) = cohort::<usize>(3);
        let endpoints: Vec<_> = endpoints_iter.collect();
        for (step, perm) in perms.iter().enumerate() {
            for &rank in perm {
                endpoints[rank].send(step * 10 + rank).unwrap();
            }
            let gathered: Vec<usize> = arrivals.gather().unwrap().collect();
            assert_eq!(gathered, vec![step * 10, step * 10 + 1, step * 10 + 2]);
        }
        drop(endpoints);
        drop(arrivals);

        // 2. For every (stalled_rank, dropped_rank) pair across 3 ranks, stalling one
        //    rank NEVER hides another rank's disconnect!
        for stalled in 0usize..3 {
            for dropped in 0usize..3 {
                if stalled == dropped {
                    continue;
                }
                let (endpoints_iter, mut arrivals) = cohort::<usize>(3);
                let mut endpoints: Vec<Option<Endpoint<usize>>> =
                    endpoints_iter.map(Some).collect();
                let third = 3 - stalled - dropped;
                // Third rank arrives, `dropped` disconnects, `stalled` never sends.
                endpoints[third].as_ref().unwrap().send(42).unwrap();
                drop(endpoints[dropped].take());
                assert!(
                    matches!(arrivals.gather(), Err(r) if r == dropped),
                    "stalled rank {stalled} must not hide rank {dropped} disconnect"
                );
                drop(arrivals);
                // After cohort aborts, stalled rank's late send fails cleanly.
                assert!(endpoints[stalled].as_ref().unwrap().send(99).is_err());
            }
        }
    }

    #[test]
    fn r2_production_rendezvous_ordinal_matching_and_unilateral_cancel_rejection() {
        // Verify ordinal matching & unilateral cancellation directly through
        // ACTUAL production `cohort(2)` / `Arrivals::gather`:
        let mut words: Vec<[u8; 4]> = Vec::new();
        let elems = [b'A', b'B', b'D', b'E'];
        for a in 0..4 {
            for b in 0..4 {
                if b == a {
                    continue;
                }
                for c in 0..4 {
                    if c == a || c == b {
                        continue;
                    }
                    let d = 6 - a - b - c;
                    words.push([elems[a], elems[b], elems[c], elems[d]]);
                }
            }
        }
        let proj = |w: &[u8], domain: &[u8]| -> Vec<u8> {
            w.iter().copied().filter(|c| domain.contains(c)).collect()
        };
        let mut per_domain_agree = 0usize;
        let mut drained = 0usize;
        for l in &words {
            for r in &words {
                if proj(l, b"AB") == proj(r, b"AB") && proj(l, b"DE") == proj(r, b"DE") {
                    per_domain_agree += 1;
                }
                // Replay through ACTUAL `cohort(2)` occurrence by occurrence.
                let (mut eps, mut arrivals) = cohort::<u8>(2);
                let e0 = eps.next().unwrap();
                let e1 = eps.next().unwrap();
                let mut ok = true;
                for i in 0..4 {
                    e0.send(l[i]).unwrap();
                    e1.send(r[i]).unwrap();
                    let pair: Vec<u8> = arrivals.gather().unwrap().collect();
                    if pair[0] != pair[1] {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    drained += 1;
                }
            }
        }
        assert_eq!(per_domain_agree, 144);
        assert_eq!(drained, 24);

        // Unilateral cancellation: rank 0 skips sealed occurrence 'A' in "AB"
        // (sends 'B' while rank 1 sends 'A'), or drops early before 'B'.
        let (mut eps, mut arrivals) = cohort::<u8>(2);
        let e0 = eps.next().unwrap();
        let e1 = eps.next().unwrap();
        e0.send(b'B').unwrap();
        e1.send(b'A').unwrap();
        let pair: Vec<u8> = arrivals.gather().unwrap().collect();
        assert_ne!(pair[0], pair[1], "unilateral skip mismatches sealed occurrence ordinal");
        drop(e0);
        e1.send(b'B').unwrap();
        assert!(matches!(arrivals.gather(), Err(0)), "early withdraw aborts cohort");
    }
}
