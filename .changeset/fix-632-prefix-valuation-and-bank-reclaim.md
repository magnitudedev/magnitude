---
"@magnitudedev/cli": patch
---

Fix deep-context prefix cache thrash where short leaf checkpoints, optimistic resident prefill priors, and unchecked idle bank reclaim loops could evict active conversation KV caches right after turn end (#632).
