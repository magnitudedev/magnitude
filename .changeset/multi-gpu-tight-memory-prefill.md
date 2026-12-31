---
"@magnitudedev/cli": patch
---

Fix multi-GPU requests with an MTP drafter failing when GPU memory is tight: the drafter's largest weights now load first, and a prompt round refused memory is retried with fewer tokens.
