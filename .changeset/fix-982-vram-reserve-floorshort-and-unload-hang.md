---
"@magnitudedev/cli": patch
---

Preserve Linux discrete CUDA's elastic VRAM cushion when `--vram-reserve` is configured so first-prefill driver spikes do not falsely unload the model, and immediately fail in-flight requests on memory-pressure unload so clients never hang waiting on a stopped worker ([#982](https://github.com/magnitudedev/magnitude/issues/982)).
