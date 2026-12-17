---
"@magnitudedev/cli": patch
---

Evaluate the full descending windowed-bank ladder during execution fit assessment instead of stopping at the smallest window, fixing false `model_does_not_fit` refusals on CUDA and Vulkan GPUs where intermediate window sizes fit within VRAM even when both endpoints exceed it (#658).
