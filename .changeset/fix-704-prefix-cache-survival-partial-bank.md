---
"@magnitudedev/cli": patch
---

Prevent silent KV prefix-cache eviction on tight-VRAM streamed MoE models during sustained multi-turn decoding by decoupling partial-bank valuation from cumulative lifetime decode steps, protecting matched prefixes from self-eviction on resume, and eliminating double-counting of already-resident prefix slabs (#704)
