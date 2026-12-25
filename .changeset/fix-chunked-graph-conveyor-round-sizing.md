---
"@magnitudedev/cli": patch
---

Size streamed MoE bank convert rounds (`round_records`) on `GraphCost::Chunked` backends via the closed-form memory cost minimizer `ceil(sqrt(2 * L * chunk * widest / ((1 + is_unified) * record_bytes)))` independently of `decode_rows`, eliminating >1 GiB of Vulkan Plain chunked recorded-graph overhead on small-expert MoEs without inflating `W_min` on wide-expert MoEs, and clamp all backends to `widest.div_ceil(u8::MAX)` so `BankPart::RoundList` u8 indexing never overflows.
