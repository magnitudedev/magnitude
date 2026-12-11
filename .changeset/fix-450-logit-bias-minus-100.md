---
"@magnitudedev/cli": patch
---

Apply the OpenAI `logit_bias` field of chat completions so a token mapped to `-100` is never selected, and reject any other bias value, a non-numeric token id, or a token id outside the model's vocabulary with a 400 instead of silently ignoring the field (#450).
