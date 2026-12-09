---
"@magnitudedev/cli": patch
---

Fix a Windows WDDM CUDA load-time panic ("a graph is recorded only with no device work queued") by retiring stream-level state with `cuStreamSynchronize` in `Device::drain`, after `cuGraphUpload` in `DirectGraphBuilder::instantiate`, and during graph cost calibration (#427).
