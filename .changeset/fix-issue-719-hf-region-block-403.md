---
"@magnitudedev/cli": patch
---

Fix Hugging Face HTTP 403 refusals for non-gated repositories (such as models blocked in your region) wrongly prompting "Sign in to Hugging Face" or "Accept terms" (#719):
- Classify Hugging Face HTTP 401/403 refusals through a single shared helper (`hugging_face::classify_hub_access_refusal`) across preview, header reads, search shape probes, catalog bundle builds, and downloads, prompting for sign-in or terms acceptance only for HTTP 401 or `X-Error-Code: GatedRepo` refusals.
- Surface the Hub's refusal reason (`x-error-message`, e.g. `"This model is not available in your region."`) — or a non-gated HTTP 403 refusal message when the header is absent — across `InventoryError` (`hugging_face_access_refused`), `DownloadFailure::SourceAccessRefused`, ACN (`ModelSourceUnavailable` with `reason: "Refused"`), CLI, and web UI.
