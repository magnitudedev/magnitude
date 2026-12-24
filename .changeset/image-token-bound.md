---
"@magnitudedev/cli": patch
---

Add `magnitude models image-tokens` to bound the tokens one image takes for a model, resizing larger images down within it. Gemma 4 takes the largest of its image processor's budgets (70–1120 tokens) that fits the limit; its prefill launches hold the whole image, and a load that cannot is refused rather than served a smaller image.
