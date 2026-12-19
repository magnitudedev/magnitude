//! A packed verifier needs one expert flight per bank, independent of the
//! token/control upload. Prepare bank zero on the generic work pool while
//! the caller issues that upload on the distinct persistent rank pool.
//! No decoding, execution, router accounting or KV commit until both join.
use super::ShardedRank;
use crate::experts::{ChainServing, ExpertBank, ExpertStep, StepRoute};
use crate::operation::LaunchWork;
use crate::programs::Chain;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub(super) type Ticket = (ExpertStep, ChainServing);

pub(super) fn candidate(
    ranks: &[ShardedRank],
    rows: usize,
    route: StepRoute,
    work: LaunchWork,
) -> Option<Arc<ExpertBank>> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_EARLY_BANK").as_deref()
        == Some(std::ffi::OsStr::new("1"))) || !matches!(rows, 14 | 16)
        || route != StepRoute::Decode || work != LaunchWork::Generation {
        return None;
    }
    let [a, b] = ranks else { return None };
    let (left, right) = (a.bank.as_ref()?, b.bank.as_ref()?);
    if a.rank != 0 || b.rank != 1 || a.bar.is_some() || b.bar.is_some()
        || Arc::ptr_eq(left, right)
        || left.plan().decode_rows().min(right.plan().decode_rows()) < rows as u64
        || a.definition.draft.as_ref().is_some_and(|draft| draft.taps.iter().any(|tap|
            matches!(tap, magnitude_family_contracts::TapPoint::Sublayer(_))))
    {
        return None;
    }
    Some(Arc::clone(left))
}

pub(super) fn open(bank: &ExpertBank, route: StepRoute, work: LaunchWork) -> Result<Ticket, String> {
    let (steps, _, serving) = bank.begin(Chain::one(()), |_| route, |_| work)
        .map_err(|(error, _)| error)?;
    Ok((steps.into_iter().next().expect("single bank step").1, serving))
}

fn reconcile<T>(
    acquired: Result<T, String>,
    transfer: Result<(), String>,
    refuse: impl FnOnce(T) -> Result<(), String>,
) -> Result<T, String> {
    match (acquired, transfer) {
        (Ok(ticket), Ok(())) => Ok(ticket),
        (Err(err), Ok(())) => Err(format!("rank 0 bank.begin: {err}")),
        (Err(err), Err(upload)) => Err(format!("rank 0 bank.begin: {err}, upload: {upload}")),
        (Ok(ticket), Err(upload)) => match refuse(ticket) {
            Ok(()) => Err(upload),
            Err(err) => Err(format!("{upload}, rank 0 bank refusal: {err}")),
        },
    }
}

pub(super) fn overlap(
    bank: Arc<ExpertBank>,
    rows: usize,
    round: u64,
    transfer: impl FnOnce() -> Result<(), String>,
) -> Result<Ticket, String> {
    let start = Instant::now();
    let ((ticket, begin), (written, upload)) = seismic_threads::pool::join(
        move || {
            let t = Instant::now();
            let res = open(&bank, StepRoute::Decode, LaunchWork::Generation);
            (res, t.elapsed())
        },
        || {
            let t = Instant::now();
            let res = transfer();
            (res, t.elapsed())
        },
    );
    let wall = start.elapsed();
    // A failed transfer cannot leave a bank owned by an aborted wave.
    let result = reconcile(ticket, written, |(step, _)| step.refuse().map_err(|e| e.to_string()));
    if round <= 2 || round % 64 == 1 || result.is_err() {
        eprintln!("mesh-early-bank round={round} rows={rows} begin_us={} transfer_us={} joined_us={} ok={}",
            begin.as_micros(), upload.as_micros(), wall.as_micros(), result.is_ok());
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mesh_r18_open_and_transfer_have_a_single_owner() {
        for acquired in [true, false] {
            for transferred in [true, false] {
                let mut refused = 0;
                let a = if acquired { Ok(11) } else { Err("open".to_owned()) };
                let b = if transferred { Ok(()) } else { Err("write".to_owned()) };
                let answer = reconcile(a,b,|v| { assert_eq!(v,11); refused += 1; Ok(()) });
                assert_eq!(refused, i32::from(acquired && !transferred));
                assert_eq!(answer.is_ok(), acquired && transferred);
                if let Err(reasons) = answer {
                    assert_eq!(reasons.contains("open"), !acquired);
                    assert_eq!(reasons.contains("write"), !transferred);
                }
            }
        }
    }
    #[test]
    fn mesh_r18_failed_refusal_keeps_both_causes() {
        let result = reconcile(Ok(7),Err("upload".into()),|_| Err("refused".into()));
        let e = result.unwrap_err();
        assert!(e.contains("upload") && e.contains("refused"));
    }
    #[test]
    fn mesh_r18_ticket_is_owned_and_pool_transfer_can_borrow() {
        fn send<T:Send>(){}
        send::<Ticket>();
        let mut controls=0usize;
        let (bank, write) = seismic_threads::pool::join(|| Ok(8), || { controls+=1; Ok(()) });
        assert_eq!(reconcile(bank,write,|_| Err("unexpected".into())),Ok(8));
        assert_eq!(controls,1);
    }
}
