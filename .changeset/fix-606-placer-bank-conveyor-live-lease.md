---
"@magnitudedev/cli": patch
---

Fix unified-memory (`Placer::Bank`) live-record overwrite during prompt-group host-record leasing (#606):
- Introduce `LeaseBarrier` in `HostRecords::lease_records` (`Resolution::BeforeStamp`) so lent `Host::Kept` records still mapped to any live GPU step (earlier steps `< serving.group.first()` or live steps in/around `serving.group` during mid-group `claim_scratch` lease extensions) are unmapped from `serving.group.first()` onward and transitioned into `Host::Pending { ready_at }` rather than immediately entering `Host::Claimed` (preventing conveyor `pread`s or scratch converts from overwriting live bank bytes), while suppressing CPU `memcpy` relocation whenever live readers remain or `!may_evict`, and draining `Host::Pending` cleanly to `Host::Ready` / `Host::Claimed` once `Steps::frontier()` reaches `ready_at`.
- Preserve the `compute_lease_records` compact-lease fixed-point bound by checking `mapped_hit` for `serving.group.first()`, suppressing non-lent victim eviction on partial leases, preferring already-leased / `Host::Ready` slots in compact scratch assignment, and restricting prompt-end seeding to `SeedMode::FreeOnly` when unleased `Host::Kept` residents remain inside `0..seeded_from`.
