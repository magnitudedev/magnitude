---
"@magnitudedev/cli": patch
---

Bound unscored (`B = 0`) selected-read `attention_prefill` tuning contexts to `(top + 1) * block - 1` tokens and partition prefill workload demand between unscored and scored (`B > 0` WorkList) units, preventing Vulkan RADV GPU hangs from tuning unselected `attention_prefill` at impossible 65K/1M contexts on selected-attention models like GLM-5.3-Flash (#648).
