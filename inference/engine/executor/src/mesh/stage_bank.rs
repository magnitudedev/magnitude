type StageBankStep = (Option<crate::experts::ExpertStep>, Option<crate::experts::ChainServing>);

// Validate the advances on the calling thread before taking any routing
// record. The worker only needs the bank and the two classification words.
struct CheckedStageBank<'a> {
    rank: usize,
    bank: &'a ExpertBank,
    route: crate::experts::StepRoute,
    work: crate::operation::LaunchWork,
    tokens: &'a [i32],
    layout: LaneRows,
    lanes: [(u64, usize); MESH_WIDTH],
}

impl CheckedStageBank<'_> {
    fn acquire(&self) -> Result<early_bank::Ticket, String> {
        early_bank::open(self.bank, self.route, self.work)
            .map_err(|error| format!("rank {} stage bank.begin: {error}", self.rank))
    }

    fn bind(self, (step, serving): early_bank::Ticket) -> StageBankStep {
        let rows = self.tokens.iter().enumerate().map(|(index, &token)| {
            let (lane, offset) = self.layout.owner(index);
            let (request, position) = self.lanes[lane];
            crate::experts::DecodeRow {
                request: crate::operation::RequestId(request),
                position: (position + offset) as u64,
                ahead: None,
                token: Some(crate::operation::TokenId(token as u32)),
            }
        });
        (Some(step.decoding(rows, 0)), Some(serving))
    }
}

fn check_stage_bank<'a>(
    rank: &'a ShardedRank,
    launch_work: crate::operation::LaunchWork,
    tokens: &'a [i32],
    advance: &magnitude_state::MeshOwnedAdvance,
    satellites: &[magnitude_state::MeshOwnedAdvance],
    widths: &[usize],
) -> Result<Option<CheckedStageBank<'a>>, String> {
    let (route, work) = bank_step_classification(tokens.len(), launch_work);
    if satellites.is_empty()
        || widths.len() != satellites.len() + 1
        || !valid_mesh_widths(widths, tokens.len(), MESH_VERIFY_ROWS, MESH_VERIFY_ROWS)
        || route != crate::experts::StepRoute::Decode
        || tokens.iter().any(|&token| token < 0)
    {
        return Err(format!("rank {} invalid packed stage decode rows", rank.rank));
    }
    let Some(bank) = &rank.bank else {
        return Ok(None);
    };
    if !bank.all_whole_published() && tokens.len() as u64 > bank.plan().decode_rows() {
        return Err(format!("rank {} stage rows exceed expert bank capacity", rank.rank));
    }
    let layout = LaneRows::checked(widths.iter().copied(), tokens.len())
        .ok_or_else(|| format!("rank {} invalid stage lane layout", rank.rank))?;
    // Check every lane before acquiring the routing record. Mesh advances
    // have matching logical positions across ranks but separate local state.
    let mut lanes = [(0u64, 0usize); MESH_WIDTH];
    for (lane, request) in std::iter::once(advance).chain(satellites).enumerate() {
        let local = request.rank(rank.rank)
            .ok_or_else(|| format!("rank {} missing stage advance for lane {lane}", rank.rank))?;
        if local.rows() != widths[lane] || local.position().checked_add(widths[lane]).is_none() {
            return Err(format!("rank {} stage advance mismatch for lane {lane}", rank.rank));
        }
        lanes[lane] = (request.request_id(), local.position());
    }
    Ok(Some(CheckedStageBank { rank: rank.rank, bank, route, work, tokens, layout, lanes }))
}

/// Start one rank-local packed target step. No peer or collective is touched.
fn open_stage_bank(
    rank: &ShardedRank,
    launch_work: crate::operation::LaunchWork,
    tokens: &[i32],
    advance: &magnitude_state::MeshOwnedAdvance,
    satellites: &[magnitude_state::MeshOwnedAdvance],
    widths: &[usize],
) -> Result<StageBankStep, String> {
    let Some(plan) = check_stage_bank(rank, launch_work, tokens, advance, satellites, widths)? else {
        return Ok((None, None));
    };
    let ticket = plan.acquire()?;
    Ok(plan.bind(ticket))
}

/// Only after successful GPU completion for this rank, including all readers
/// of the step's routing record. Drain before completing the step, since the
/// reactor can still own demand landings after the compute stream finishes.
/// A failed or uncertain GPU submission must use the caller's refusal and
/// quarantine path instead. Never begin the next group after an error.
fn finish_stage_bank(
    rank: &ShardedRank,
    step: &mut Option<crate::experts::ExpertStep>,
    serving: &mut Option<crate::experts::ChainServing>,
) -> Result<(), String> {
    let Some(active) = step.take() else {
        drop(serving.take());
        return Ok(());
    };
    let result = match rank.bank.as_ref() {
        Some(bank) => bank.drain_decode_reactor(),
        None => Err("active expert step without a bank".to_owned()),
    };
    let result = match result {
        Ok(()) => active.complete()
            .map_err(|error| format!("rank {} stage expert completion: {error}", rank.rank)),
        Err(error) => {
            let mut reason = format!("rank {} stage reactor drain: {error}", rank.rank);
            if let Err(refusal) = active.refuse() {
                reason.push_str(&format!(", step refusal: {refusal}"));
            }
            Err(reason)
        }
    };
    drop(serving.take());
    result
}

// Only the host's bank.begin may move across Bridge0. The caller owns all
// tensors and both copies, and binds the routing record after both succeed.
mod bank1_overlap {
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    pub(super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_BANK1_OVERLAP").as_deref()
            == Some(std::ffi::OsStr::new("1")))
    }

    pub(super) fn admissible(
        producer: usize, packed: bool, elapsed_ms: f64,
        independent: bool, idle: bool, fenced: bool,
    ) -> bool {
        // The stage clock starts AFTER draft_window(0.012). Never shorten
        // that opportunity for the idle bank, or wait here to reach it.
        producer == 0 && packed && elapsed_ms >= 12.0 && independent && idle && fenced
    }

    fn timed<T>(job: impl FnOnce() -> T) -> (Instant, Instant, T) {
        let start = Instant::now();
        let result = job();
        (start, Instant::now(), result)
    }

    fn intersection(a: (Instant, Instant), b: (Instant, Instant)) -> Duration {
        a.1.min(b.1).saturating_duration_since(a.0.max(b.0))
    }

    // A successful ticket is consumed once, even if the auxiliary tensor
    // fails after the primary activation reached the destination. A refused
    // begin may already have released its own record; never retry it here.
    pub(super) fn join<S: Send, T>(
        rows: usize, round: u64,
        acquire: impl FnOnce() -> Result<S, String> + Send,
        bridge: impl FnOnce() -> Result<T, String>,
        refuse: impl FnOnce(S) -> Result<(), String>,
    ) -> Result<(T, S, Duration), String> {
        let start = Instant::now();
        let ((a, b, opened), (c, d, copied)) = seismic_threads::pool::join(
            move || timed(acquire), || timed(bridge),
        );
        let wall = start.elapsed();
        let transfer = d.duration_since(c);
        let result = match (opened, copied) {
            (Ok(ticket), Ok(activation)) => Ok((activation, ticket, transfer)),
            (Err(reason), Ok(_)) => Err(reason),
            (Err(reason), Err(copy)) => Err(format!("{copy}, {reason}")),
            (Ok(ticket), Err(copy)) => match refuse(ticket) {
                Ok(()) => Err(copy),
                Err(reason) => Err(format!("{copy}, rank 1 bank refusal: {reason}")),
            },
        };
        if round <= 3 || round % 64 == 1 || result.is_err() {
            eprintln!(
                "mesh-bank1-overlap round={round} rows={rows} begin_us={} bridge_us={} overlap_us={} joined_us={} exposed_us={} ok={}",
                b.duration_since(a).as_micros(), transfer.as_micros(),
                intersection((a,b), (c,d)).as_micros(), wall.as_micros(),
                wall.saturating_sub(transfer).as_micros(), result.is_ok(),
            );
        }
        result
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn mesh_r21_bank1_overlap_requires_fenced_idle_peer_and_expired_window() {
            assert!(admissible(0, true, 12.0, true, true, true));
            assert!(!admissible(1, true, 19.0, true, true, true));
            assert!(!admissible(0, false, 19.0, true, true, true));
            assert!(!admissible(0, true, 11.99, true, true, true));
            assert!(!admissible(0, true, 19.0, false, true, true));
            assert!(!admissible(0, true, 19.0, true, false, true));
            assert!(!admissible(0, true, 19.0, true, true, false));
        }

        #[test]
        fn mesh_r21_bank1_overlap_retains_both_errors_and_refuses_only_owned_ticket() {
            for bank_ok in [false, true] {
                for bridge_ok in [false, true] {
                    let mut refused = Vec::new();
                    // Non-Send graph state must stay on the caller.
                    let copies = std::rc::Rc::new(std::cell::Cell::new(0usize));
                    let answer = join(16, 1,
                        || bank_ok.then_some(71).ok_or_else(|| "begin failed".to_owned()),
                        || {
                            copies.set(copies.get() + 1);
                            bridge_ok.then(|| copies.clone()).ok_or_else(|| "pre failed".to_owned())
                        },
                        |ticket| { refused.push(ticket); Err("refusal failed".to_owned()) },
                    );
                    assert_eq!(copies.get(), 1);
                    assert_eq!(refused.len(), usize::from(bank_ok && !bridge_ok));
                    assert_eq!(answer.is_ok(), bank_ok && bridge_ok);
                    match answer {
                        Ok((output, ticket, _)) => {
                            assert!(std::rc::Rc::ptr_eq(&output, &copies));
                            assert_eq!(ticket, 71);
                        }
                        Err(error) => {
                            assert_eq!(error.contains("begin failed"), !bank_ok);
                            assert_eq!(error.contains("pre failed"), !bridge_ok);
                            assert_eq!(error.contains("refusal failed"), bank_ok && !bridge_ok);
                        }
                    }
                }
            }
        }

        #[test]
        fn mesh_r21_bank1_overlap_failed_primary_refuses_once_without_retry() {
            let mut calls = 0;
            let answer = join(14, 4, || Ok(17), || Err::<(), _>("read".to_owned()),
                |ticket| { assert_eq!(ticket, 17); calls += 1; Ok(()) });
            assert_eq!(answer.unwrap_err(), "read");
            assert_eq!(calls, 1);
        }

        #[test]
        fn mesh_r21_bank1_overlap_counts_intersection_only() {
            let base = Instant::now();
            let at = |n| base + Duration::from_micros(n);
            assert_eq!(intersection((at(1), at(8)), (at(5), at(10))), Duration::from_micros(3));
            assert_eq!(intersection((at(2), at(5)), (at(0), at(9))), Duration::from_micros(3));
            assert_eq!(intersection((at(9), at(10)), (at(0), at(7))), Duration::ZERO);
        }
    }
}
