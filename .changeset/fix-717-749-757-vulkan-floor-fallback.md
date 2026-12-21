---
"@magnitudedev/cli": patch
---

Disqualify Vulkan GPUs that fail mandatory floor probes (`compute_numerics`, `logical_subgroup_ops`) during discovery and live first-boot probing, reporting them as `Unavailable` with their exact diagnostic reason and automatically falling back to a healthy peer GPU or host CPU instead of leaving the broken GPU active and failing every model load with `device_unavailable` (`#717`, `#749`, `#757`).
