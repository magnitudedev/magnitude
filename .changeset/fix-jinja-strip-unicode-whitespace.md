---
"@magnitudedev/cli": patch
---

Fix chat templates that trim message text keeping Unicode whitespace at its edges: a message that opens with an ideographic space (U+3000) or ends with a no-break space (U+00A0) reached the model with it, where the model's own template removes it.
