---
"@magnitudedev/cli": patch
---

Support unary minus in Jinja operand positions (including after keywords such as `else` and `not`) so chat templates using expressions like `... if condition else -1` parse and render cleanly (#955).
