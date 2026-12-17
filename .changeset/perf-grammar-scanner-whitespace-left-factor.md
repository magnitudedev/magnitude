---
"@magnitudedev/cli": patch
---

Eliminate remaining `llguidance` full-trie mask fallbacks and whitespace `bias_cache` thrashing during tool-enabled generation:
- Absorb redundant adjacent nullable subsets (such as trailing `space` after greedy wildcard scanners) in `magnitude-grammar`'s `Terms::seq` and left-factor shared prefixes in `Terms::alt` so `derivre`'s `SlicedBiasComputer` hits on post-`</think>` free text and code instead of falling back to full-vocabulary trie walks.
- Remove redundant trailing/surrounding `space` around greedy `until`/`until_one_of` scanners across `qwen3-coder.cpp`, `deepseek.cpp`, `gigachat-v3.cpp`, and `minicpm5.cpp`, and drop subsumed superstring delimiters in `gbnf_excluding_grammar` (`peg-parser.cpp`, recorded as provenance patch `0046`).
