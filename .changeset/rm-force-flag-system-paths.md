---
"@magnitudedev/cli": patch
---

Classify force-deleting system paths as forbidden for every spelling of `rm`'s force flag. Short-option clusters such as `-Rf`, `-rfv` and `-fR`, and the long `--force`, now match like `-rf`, so `rm -Rf /` is denied instead of only reaching the mass-destructive tier.
