---
"@magnitudedev/cli": patch
---

Stop watching a model location that names a whole volume. On Windows the watcher polls, so a location set to a drive root walked the entire volume every two seconds, and the walk logged a warning for every directory it could not read (`$RECYCLE.BIN`, `System Volume Information`) on every poll. Such a location is now rescanned periodically instead, like one whose watch could not start, and the reason is logged once ([#502](https://github.com/magnitudedev/magnitude/issues/502)).
