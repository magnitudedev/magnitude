---
"@magnitudedev/cli": patch
---

Run elastic streamed MoE expert banks at full resident speed whenever all experts fit in memory, and allow Auto context selection to choose higher context windows when short prompts run at resident speed:
- Rehome displaced experts back into their home slots at idle boundaries using zero-copy slab pointer swaps (with hazard-free wave copies for lent slots) and range-sliced bounded expert reloads, switching execution to the resident fast path without streaming overhead or mid-decode disk stalls.
- Align assessment and runtime elastic reserve budgets, gate prefill row promotion under tight VRAM, and calibrate streamed-vs-resident cache valuation so models stay at full resident speed on short prompts and recover cleanly after long prompts or external GPU/RAM pressure spikes.
