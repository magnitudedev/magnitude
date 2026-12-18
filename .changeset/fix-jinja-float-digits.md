---
"@magnitudedev/cli": patch
---

Fix floats losing digits when a chat template renders them: a tool call's arguments or a tool definition holding `126.9779692` or `1234567.89` reached the model as `126.978` or `1.23457e+06`.
