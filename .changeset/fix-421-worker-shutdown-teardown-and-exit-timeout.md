---
"@magnitudedev/cli": patch
---

Prevent inference workers from running blocking Vulkan/GPU userspace teardown or disk cache flushes after answering `Unloaded`, and separate the residency controller's pre-answer shutdown timeout from its post-answer OS process exit bound so large model unloads do not trip false `worker_unresponsive` force-kills ([#421](https://github.com/magnitudedev/magnitude/issues/421)).
