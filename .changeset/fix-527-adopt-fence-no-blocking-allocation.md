---
"@magnitudedev/cli": patch
---

Fix `expert-requests` panic (`AdoptFence::wait called inside a no-blocking-allocation scope`) on streamed MoE models right after host-tier memory release (`holding=Host`) (#527):

- Replace blocking `HostOverflow::copy_from_tier` and `HostOverflow::copy_to_tier` (which called `Records::hold` -> `Tensor::wait_adopted` inside `residency::lock` / `NoBlockingAllocationGuard`) with non-blocking `try_copy_from_tier` and `try_copy_to_tier` backed by `Records::try_hold`.
- Update `Residency::capture_to_overflow` to skip unsettled slabs cleanly, `Prefetch::read_ahead` to release unsettled claims without removing the overflow entry, and `Decode::resume` to fall through to the asynchronous landing path whose worker thread safely awaits `AdoptFence` outside `NoBlockingAllocationGuard`.
- Eliminate remaining `Records::hold` calls inside `NoBlockingAllocationGuard` in `Prefetch::demand` (`t.staging.tensor(...)`) and `ExpertSource::request` / `request_per_tensor` (`try_hold` returning `Err` if unsettled).
