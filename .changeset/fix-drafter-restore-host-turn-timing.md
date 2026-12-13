---
"@magnitudedev/cli": patch
---

Prevent one-time optional-component restore, import, park, and capacity-relief latency from being charged into speculative drafter or target launch timing (`draft_ms` / `verify_ms` / `plain_ms` / `VerifyTurns`):

- Track a monotonic `lifecycle_epoch` on `OptionalSlotInner` across every heavy optional-component transition (host-RAM park/restore, fresh bind, or unload) and guard both `HostTurn::service_start` and `VerifyTurns::launched` on it, while interrupting any open host/verify turn at entry to `ExecutorDomain::bind_component` and excluding `MemoryStep::relieve_capacity_step` wall time via `owner_worked`.
- Fixes a regression where restoring a runtime-yielded parked DFlash2 drafter head from host RAM (~386 ms PCIe copy) leaked into the first re-probe round's `draft_ms`, causing `DraftController` to immediately abandon neural drafting and re-yield the drafter for the remainder of the request.
