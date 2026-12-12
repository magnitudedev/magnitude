---
"@magnitudedev/cli": patch
---

Improve streamed MoE host-RAM utilization, SSD bandwidth efficiency, and speculative drafter stability on discrete CUDA/Vulkan GPUs (#460, #413, #377):

- Add a ledger-accounted pageable RAM overflow cache (`HostOverflow`, `CacheKind::Table` reclaiming synchronously before pinned `HostTier`) for host RAM headroom beyond the driver's pinned aperture (Windows WDDM 50% `SharedSystemMemory` and Vulkan 50% GTT caps): captures evicted `HostTier` experts before unmapping, idle-warms remaining lacked experts round-robin across layers without clogging `HostTier`'s empty prefill-seeding slots, skips NVMe demand reads when overflow-resident, and restores converted expert payloads directly into `HostTier` (~35 µs, 0 SSD bytes) while maintaining strict `VRAM ⊥ HostTier ⊥ HostOverflow` disjointness.
- Charge speculative replacement risk `(1 - p_eff)` on full-tier carryover prefetch evictions (`carryover_path_cost`) even when `!drive_contended` and require carryover admissions against `Kept::Banked` victims to clear `path_cost`, cutting wasted carryover SSD reads and host CPU conversion contention by ~58% while speeding up steady-state streamed decode.
- Distribute full-tier background cover (`cover_order`) round-robin across layers (`lacking_round_robin`) and record cover landings via `landed_prompt` (`count_move = false`) so zero-token cover landings never distort decode turnover `τ_1`.
- Fix `evaluate_drafter_yield` Trigger B (`counterfactual_predicted_plain_tps`) so memory-rent counterfactual trials never extrapolate from an uncalibrated `t_model_with < t_draft_tok` prior for negligible `+1 slot` bank growth and persist reverted rejections across `structural_regime_epoch` (instead of `bank_regime_epoch`, which bumped on every park/restore and immediately re-triggered the rejected park).
