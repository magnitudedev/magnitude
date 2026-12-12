---
"@magnitudedev/cli": patch
---

Bound concurrent inference protocol requests to 16 across the Chat Completions, Responses, and Anthropic routes, shedding excess load before its body is read with the retryable `503 overloaded` refusal (`Retry-After: 1`) instead of buffering up to 32 MiB per unbounded request ([#434](https://github.com/magnitudedev/magnitude/issues/434)).
