---
"@magnitudedev/cli": patch
---

Cap Vulkan compute workgroups to 512 threads on all Qualcomm Adreno driver modes (including Wave32) to prevent 1024-thread stalls (#688).
