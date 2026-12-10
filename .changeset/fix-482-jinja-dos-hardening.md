---
"@magnitudedev/cli": patch
---

Harden the native Jinja chat-template parser, runtime, and value operations against denial-of-service crashes (`SIGFPE`, `SIGSEGV`, `SIGABRT`, and unbounded memory/CPU exhaustion) from crafted `tokenizer.chat_template` metadata in GGUF files at model-inspection and render time (#482).
