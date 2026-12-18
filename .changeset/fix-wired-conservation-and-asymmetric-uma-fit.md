---
"@magnitudedev/cli": patch
---

Fix macOS wired-memory physical conservation bound (`immediate_used - (wired_own - unwired) - stored` instead of `others`, and reconcile `deferred_own` against raw `others_wired` before clamping) and fix asymmetric BIOS-split UMA `fit_assessment_demands` reporting the full UMA domain when OS RAM fits.
