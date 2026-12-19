---
"@magnitudedev/cli": patch
---

Fix web page extraction matching literal backslashes instead of character classes and line breaks, so whitespace is collapsed, list markers, numbered headings and inline style hints are recognized, and table text is separated by real newlines.
