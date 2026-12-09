---
"@magnitudedev/cli": patch
---

Fix model loads aborting inside LXC containers (Proxmox) where `lxcfs` serves `/proc/pressure` and refuses PSI triggers with `EINVAL`: a FUSE-served PSI file whose trigger is refused is now left unwatched like other refused triggers (#418).
