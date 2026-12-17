---
"@magnitudedev/cli": patch
---

Fix scheduler memory-reread deadlocks where `InFlight -> Idle` transitions inside the 250 ms reread window could park arriving requests permanently on `admission_waits`, and add pass-aligned periodic prefix checkpoints for hybrid recurrent, sliding-window, and drafter-coupled paths so long single-message prompts reuse cached prefixes across turns without splitting streamed MoE prompt-group passes (#660, #532).
