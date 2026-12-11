---
"@magnitudedev/cli": patch
---

A corrupt trailing record in a stored JSONL file is now reported as an error rather than a warning, naming the file and how many bytes were discarded. A record can be lost after an unclean shutdown or a disk fault, and a warning buried in the log made that look like the app forgetting something ([#443](https://github.com/magnitudedev/magnitude/issues/443)).
