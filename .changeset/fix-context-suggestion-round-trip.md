---
"@magnitudedev/cli": patch
---

Suggest context lengths as arguments that select the listed rung: `models context`, `models pull --context`, and model status hints now spell a `131000`-token rung as `131000` instead of the rounded display form `131K`, which parsed as `134144`.
