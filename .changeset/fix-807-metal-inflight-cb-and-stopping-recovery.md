---
"@magnitudedev/cli": patch
---

Bound in-flight Metal command buffers (`MAX_IN_FLIGHT_COMMAND_BUFFERS`), release `HoldQueue` state lock before `MTLCommandBuffer::commit()` so exit quiescence cannot deadlock, and autonomously poll `RetirementFailed` workers in `ModelResidency::run` so instances recover from stuck `"Stopping"` and reap zombies without waiting for incoming requests (#807).
