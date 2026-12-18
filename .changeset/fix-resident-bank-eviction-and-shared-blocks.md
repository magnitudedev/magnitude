---
"@magnitudedev/cli": patch
---

Fix RTX 5090 / discrete GPU resident-bank eviction regression and shared-block VRAM stranding:
- Cap per-owner CUDA/Vulkan shared blocks (`SHARED_BLOCK_CAP_BYTES = 128 MiB`) in `seismic-compiler::blocks` (`block_bytes`) so small (`<= 32 MiB`) weights whose ledger entry also holds large dedicated (`> 32 MiB`) tensors can no longer open oversized `512 MiB` / `1 GiB` shared blocks and permanently strand hundreds of MiB of dead VRAM on `CommittedKind::Device` (`compute_bytes`), and align `Packing::stranded_bytes()` with `Packing::free_bytes()` so planner and runtime match across all per-owner blocks.
- Protect 100%-resident elastic expert banks (`all_whole_published()`, `RunStage::Resident`) in `ExecutorDomain::fitting_prefill_rows`, `smaller_prefill_rows`, and `claim_group_class`: exclude `CacheKind::Bank` and bound against `Estimate::admission_reserve_ceiling()` (`bank_hold_ceiling()` on discrete GPUs, `budget()` on unified/host stores) via `Ledger::claim_within_reserve_excluding_bank` (`AdmitBudget::Reserve`) so shrinkable prefill row overshoots trigger `ShrinkPrefill` / `Split` cleanly instead of evicting the whole bank into SSD streaming.
- Release undersized warm `IdleClass` in `ExecutorDomain::open_group_capped` before claiming whenever upgrading `places` (`held_places < chunks`) or `prefill_arena` (`held_arena < needed_chunks_arena`), preventing `old + new` double-counting and spurious bank eviction on `1 -> N` place upgrades.
