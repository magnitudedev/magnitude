---
"@magnitudedev/cli": patch
---

Fix CPU kernel qualification for multi-stream hyper-connection models (including Qwen3.8 Flash Next with MTP drafter) by deriving readout partial counts and progressive code depth from the authoritative domain `InputForm` and `ProgressiveReadoutKernels` instead of backend specialization statics (#359). Also fix Desktop Usage viewer compositor/DOM spikes and blank-window persistence: consolidate Usage loading skeletons to a single animated layer and replace 368 per-cell tooltip roots with a single shared tooltip on an LTR CSS grid, add React error boundaries at the app root and Settings modal, route Electron renderer console/preload/GPU/unresponsive events into `desktop.log`, and immediately recreate wedged or GPU-lost desktop windows on tray reopen (#357).

author: @thrgreenwald
