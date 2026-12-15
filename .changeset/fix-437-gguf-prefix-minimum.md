---
"@magnitudedev/cli": patch
---

Ask a growing GGUF header prefix only for the bytes it still needs: a read ending inside a fixed-width field counted the whole field again, so `Prefix::minimum` could exceed the bytes left in a valid file and a remote header read could refuse it as truncated ([#437](https://github.com/magnitudedev/magnitude/issues/437)).
