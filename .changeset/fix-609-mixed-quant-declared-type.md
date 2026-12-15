---
"@magnitudedev/cli": patch
---

Keep a mixed GGUF's declared file type beside its weights type (`IQ4_NL (declared IQ3_S)`) instead of dropping it when the body's main tensor type differs (#609).
