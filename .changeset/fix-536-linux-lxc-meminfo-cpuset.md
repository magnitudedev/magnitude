---
"@magnitudedev/cli": patch
---

Fix startup `SIGABRT` and model-load `sched_setaffinity` (`EINVAL`) failures on Linux containers (such as Proxmox/Debian LXC with `lxcfs` and non-contiguous or dynamically rebalanced `cpuset`s): detect virtualized `/proc/meminfo` mounts (e.g. `fuse.lxcfs`) so unvirtualized host-wide `KReclaimable`/CMA/zoneinfo counters never inflate container memory supply past `MemTotal`, enforce `supply <= total` by construction across Linux memory sampling, preserve non-contiguous `sched_getaffinity` CPU IDs when `lxcfs` virtualizes `/sys/devices/system/cpu/online`, refresh live allowed CPUs before opening expert/storage workers, and degrade gracefully if a dynamic `cpuset` rebalance rejects `sched_setaffinity` (#536).
