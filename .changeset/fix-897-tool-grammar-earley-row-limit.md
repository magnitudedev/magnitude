---
"@magnitudedev/cli": patch
---

Fix tool-grammar binding failures on large or deeply nested tool schemas (such as Muse-Glimmer-1.5 hitting the 2000-item Earley row limit) with loop-factored right-oriented Lark rendering and Repeat tail sharing (#897).
