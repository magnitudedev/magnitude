---
"@magnitudedev/cli": patch
---

Fix Hugging Face candidate projector/drafter/context threading and drafter/fit UX across ACN, CLI, and Desktop:
- Thread resolved vision projectors, active/preselected drafters, and selected context windows into native candidate targets for both `listDrafterCandidates` and `listContextRungs` (and `NotInstalled` added models) so Explore and CLI previews match post-install assessment.
- Propagate `withheldReason: "DoesNotFit"` on drafter candidates through ACN, block blind selection of unfitting drafters with a clear warning in Desktop/client-common, show honest `"Doesn't fit · <method>"` verdicts in CLI drafter listings, and explain withheld compatible drafters on `magnitude models drafter <id> auto`.
- Surface `tightFitContextTokens` hints in `modelVersionNotRunnableMessage`, show drafter withheld/pending status honestly in Desktop Your Models and Explore cards (fixing false `attached: true` fallback), and offer inline recovery actions (`Use <context>` / `Turn off drafter`) when a model does not fit.
