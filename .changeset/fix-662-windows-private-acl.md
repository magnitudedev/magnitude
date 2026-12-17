---
"@magnitudedev/cli": patch
---

Include Windows trusted OS principals (`NT AUTHORITY\SYSTEM` and `BUILTIN\Administrators`) in Magnitude's protected private directory and file ACLs (and automatically upgrade legacy user-only directories in place), preventing antivirus minifilter drivers such as Kaspersky from blocking renames with `EPERM` / access denied while keeping non-privileged local users excluded.
