---
"@magnitudedev/cli": patch
---

Attribute host-memory allocation and admission refusals (`RefusalReading::Host` and host `claim_units` shortfalls) on discrete GPUs to `ResourceKind::HostStaging` instead of `ResourceKind::DeviceMemory`, and route `claim_group_class` synchronous reclaim to the refusing store so host pinned-memory refusals reclaim host-tier expert blocks instead of repeatedly draining GPU VRAM expert slots (#194).

author: @thrgreenwald
