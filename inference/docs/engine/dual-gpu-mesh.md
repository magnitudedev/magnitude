# Experimental two-GPU mesh execution

The R45 experiment targets concurrent text requests on two CUDA devices with
streamed MoE weights. The aim is to avoid moving the same experts repeatedly
when several requests need them during one decode step.

## Execution

- A contiguous stage owns its layers, expert records and recurrent history.
  The stage schedule transfers intermediate rows between devices and keeps
  a request's verification rows together.
- The worker packs compatible requests into a bounded verify batch. Each
  request keeps its own proposal length, sampling state and completion.
- A retained MTP prefix pairs the target checkpoint, head checkpoint and
  method state. Reuse requires compatible positions. A mismatched pair
  falls back to fresh prefill.
- The optional per-layer residency index uses a bit set for up to 65,536
  expert IDs. Larger sets retain the ordered tree. Both forms enumerate
  local IDs in ascending order so victim selection sees the same tie order.

## Reproducing the experiment

The [original R45 profile](https://github.com/CatchCatOoO/magnitude-forfavor/blob/f78685f73abd11f645eed124aafa6b97251109a7/reproduce/profile.json)
records the complete process environment and request settings for the
0.3.36-based build. Set the environment before launching a fresh process.
Use a matching CLI, native runtime and inference binary. Model ID, paths,
device selection and memory limits belong to the host running the trial.

| Environment variable | What setting it to `1` selects |
| --- | --- |
| `MAGNITUDE_MESH_STAGES` | Contiguous decoder stages |
| `MAGNITUDE_MESH_STAGE_DUAL` | Paired submission for compatible five-request verification batches |
| `MAGNITUDE_MESH_BATCH` | Cross-request batching |
| `MAGNITUDE_MESH_MTP` | Batched draft and target verification with a compatible head |
| `MAGNITUDE_MESH_HEAD_PREFIX` | Paired target and head checkpoints |
| `MAGNITUDE_MESH_FIVE_CONTEXTS` | Capacity planning for five independent histories |
| `MAGNITUDE_MESH_INDEXED_RESIDENCY` | Indexed expert membership for eligible layers |

These are experimental settings. The complete profile includes other gates.
Check the selected layout and drafter in the running service. Five reserved
histories do not guarantee that simultaneous cold prefill will fit in RAM.

## Interpreting the measurements

Historical client tests used two RTX 4090s, Qwen3.8 Flash Next IQ3_S, a
shared Q8_0 MTP head and a 512-token thinking budget. The Windows client
counted visible text with the model tokenizer. The common interval starts
when the last stream first produces text and ends when the first stream
finishes producing text. Whole-batch throughput includes the initial wait.

In four warm five-request rounds, R40 delivered 211.32 visible tokens/s
during overlap and R45 delivered 220.91. Whole-batch rates were 152.82 and
157.27 tokens/s. R40 completed all 20 answers. Three R45 answers hit the
4,096-token output limit. The prompts were 124–126 tokens long.
In the three paired rounds where both builds completed every answer, the
rates were 209.97 and 215.26 tokens/s. Total elapsed time in these rounds
was essentially unchanged at 281.50 and 281.74 seconds.

An independent repeat of R45 gave 188.36 tokens/s over three rounds
including the first round, with 14 of 15 answers complete. Five independent
126,976-token prompts plus 4,096 tokens of generation capacity per request
produced no visible text in over 782 seconds. The client withdrew the
requests as memory approached the 63.96 GB limit. All five subsequent
4,096-token retrieval requests succeeded without restarting the service.

These are historical client observations on the original implementation.
They do not establish a speedup on current main. Use an alternating
`mrig ab` comparison on the same host before drawing that conclusion.
