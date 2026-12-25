---
"@magnitudedev/cli": patch
---

Scale the native Jinja chat-template execution step budget with conversation input size (up to a 100M-step safety ceiling) and streamline loop execution so long agent tool-call transcripts (200–600+ tool calls on templates like Muse Glimmer 1.5, DeepSeek V3.2, Inkling 2, and Gemma 4) render cleanly and rapidly without hitting the flat 2,000,000-step limit (#873, #878).
