---
"@magnitudedev/cli": patch
---

Allow Windows update-directory recovery (`magnitude_recover_update_directory`) to retire legacy inherited `updates/` directories containing `outcome.json` or `unattended-hold.json` (and legacy elevated `BUILTIN\Administrators`-owned inherited caches with trusted `{user, SYSTEM, Administrators}` ACLs) while keeping strict user-owned protected-ACL validation intact for active private directories.
