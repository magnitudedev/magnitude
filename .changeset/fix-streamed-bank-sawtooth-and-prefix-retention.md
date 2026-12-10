---
"@magnitudedev/cli": patch
---

Eliminate per-request streamed expert-bank sawtooth, speculative block-slack capacity refusals, and multi-turn KV prefix cache wipes under tight VRAM by charging speculative shared-block slack strictly from unclaimed memory, pricing bank reuse against observed decode steps and per-prompt prefix horizons, and decaying unhit cold prefixes via Bayesian expected tokens.
