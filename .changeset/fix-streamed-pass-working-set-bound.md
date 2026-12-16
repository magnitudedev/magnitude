---
"@magnitudedev/cli": patch
---

Allow streamed MoE prompt passes to scale beyond the 16-32 launch tile floor on high-memory hosts (such as 128-512 GB Apple Silicon systems) whenever the prompt working set stays within 30% of serving room, retains at least 70% of settled bank slots, and satisfies `2 * evicted_bytes <= unresident_bytes` (#645).
