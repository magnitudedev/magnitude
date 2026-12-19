// Pass the distance to the next checkpoint or prompt end.
// As in clamped_sharded_round_allowance, normalize the service limit at the caller.
pub(super) fn mesh_prompt_cap(remaining: usize, service_cap: usize, waiting_decode: usize) -> usize {
    assert!(service_cap > 0, "positive normalized prefill allowance required");
    let limit = if waiting_decode == 0 {
        service_cap
    } else {
        let target = if waiting_decode >= 2 { 128usize } else { 256usize };
        target.max(service_cap.div_ceil(4)).min(service_cap)
    };
    if remaining <= limit && remaining > 64 && remaining % 64 == 1 {
        return remaining - 1;
    }
    remaining.max(1).min(limit)
}
