---
"@magnitudedev/cli": patch
---

Fix mid-submit transient capacity refusals (`has_issue_failure` after clean prefix drain and Vulkan `transient_refusals` after `Device::ended`) falsely marking GPU drain as failed and permanently aborting `StoredTable` instances, and normalize unified-memory capacity refusals away from `HostStaging` before formatting refusal or abort diagnostics (#961, #954, #355).
