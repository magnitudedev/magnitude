---
"@magnitudedev/cli": patch
---

Fix Vulkan streamed MoE scratch prefill deadlock on longer prompts (Issue #676): isolate exchange table lanes (`ScratchTable`, `FileTable`, `SiteTable`) to 128-byte cache lines (`SLOT_CACHE_LINE_WORDS = 32`), raise Vulkan block suballocation alignment to 256 bytes so adjacent host-shared buffers (`RoundList`, control tables) never false-share CPU/GPU cache lines, skip redundant GPU `SLOT_REQUEST` writes in `routed_round` on boundary-parked Vulkan when already stamped by the host, and lease a full round of conveyor records when extending partial unified-memory leases in `Scratch::claim_scratch`.
