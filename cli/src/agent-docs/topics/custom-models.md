# Custom models

Magnitude runs any GGUF whose model family the engine has kernels for, not only the models it recommends:
other quantizations, finetunes, merges, and abliterated or uncensored versions. Models come from
two places:

- **Hugging Face, through Magnitude.** `models pull owner/repo[:QUANT]` downloads into Magnitude's
  own store. `models hide` hides it from selection without deleting its files; `models rm` deletes that copy.
- **Found on this computer.** The Hugging Face cache, LM Studio, the llama.cpp cache, Ollama, and
  folders you add are scanned for GGUFs. These files belong to their apps; `models hide` hides a
  found model without touching its files, and so does `models rm` for a found model. Any hidden model
  stays on disk, can still be used when referenced explicitly by ID, and is restored with `models unhide`.

Model IDs are `hf:<owner>/<repo>/<file>` for a model added from Hugging Face or found in the Hugging
Face cache, and `local:<name>-<quant>:<hash>` otherwise, such as
`local:gemma-4-12b-instruct-q8_0:41ad09c2e7f3`. Only the hash identifies a `local:` model; the name
part is for reading and may change. Each copy's ID comes from that copy alone.

## Find and add a model

```text
magnitude models search "Qwen3.6 35B-A3B"
magnitude models show HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive
magnitude models pull HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive:Q4_K_P
magnitude models show <model-id>
magnitude models load <model-id>
```

`models search` lists repositories with the base model each derives from (fine-tune, merge, adapter
or quant of it), the recommended quant with its size, estimated speed and placement on this
computer, and downloads. Results whose architecture Magnitude doesn't run follow in their own table
with the architecture and the reason. `models show <model-id>` of a recommended model lists its other
quants and prints the search that finds other versions.

`models show` with a huggingface.co link, `owner/repo`, or `owner/repo:QUANT` changes nothing. It
lists every version with its bit width, size, estimated speed, served context, placement, and the
engine's verdict for this computer (`Fits`, `Too large`, or `Unsupported:` with the reason), marks
the recommended version and any version already on this computer, then shows where the chosen
version's bytes go (device memory, host RAM, read from disk) and its speed at each assessed context
depth, the drafter choices, and the exact command to download.

`models pull` with no quant picks the recommended version and says so. It pins the repository's
current commit and prints the model ID. If that version is already on this computer, only the
drafter downloads. A version Magnitude can't run is refused with the reason; one that needs more
memory than this computer can provide is refused unless you pass `--force`. A gated repository
says what it needs: run `magnitude hf login` to sign in, or accept the model's terms on
its Hugging Face page (some models also need the author's approval), then try again. A recommended model's ID downloads or updates that model. A custom model ID updates
that model: an added model to its repository's newer commit, and any model to a newer revision of
its recommended model's drafter.

## Drafters

Every model that runs gets the best drafter known to work with it. Only drafters Magnitude can
stand behind are chosen automatically, and the first one the engine binds, in this order, is
preselected:

1. a separate drafter in the model's own repository, or its folder for a local file;
2. the drafter trained for the matching recommended model;
3. MTP heads built into the model;
4. no drafter.

Within one source, methods go LiLiCorr, DFlash2, DSpark, DFlash, a separate MTP file, then built-in MTP heads,
and ties go to the smaller download. Magnitude never searches Hugging Face for drafters. A drafter
you name is checked like the others but is never chosen automatically.

`--drafter` on `models pull`, and `models drafter <model-id> <drafter>`, take:

- `auto`: the preselected drafter (the default);
- `none`: no drafter;
- `built-in`: MTP heads inside the model;
- a recommended model's ID, which uses that model's drafter;
- a Hugging Face file (a huggingface.co link, `owner/repo/path.gguf`, `hf:owner/repo/path.gguf`, or
  `owner/repo:path.gguf`) or a local GGUF path.

A drafter the engine rejects for the model is refused with the reason. One whose lineage doesn't
match is allowed and marked untested. You can change or turn off the drafter on any installed model,
including recommended models (`models drafter <model-id> auto|none|<ref>`). `models show <model-id>` shows the drafter in use and every choice
with its label, its verdict, and the argument that selects it. A found or added model whose
recommended drafter isn't on this computer shows "Faster with a drafter · Add"; `models drafter
<model-id> auto` downloads only the drafter. A drafter whose bytes are already in any location, another
app's included, is used where it is and never downloaded. When a recommended model's drafter gets a new revision,
`models list` shows Update for every model using it; `models pull <model-id>` downloads it.

## Context window

By default, every model uses `auto`: the largest fitting context rung of at least 32K on this
computer (`32K, 48K, 64K, 96K, 128K, 192K, 256K, 384K, 512K, 768K, 1M`, plus the model's exact
native limit).

You can inspect all assessed rungs (including smaller rungs down to 4K for tight quants or faster
MoE residency) or pin a specific rung per model:

```text
magnitude models context <model-id>
magnitude models context <model-id> 48k
magnitude models context <model-id> auto
magnitude models pull <owner/repo:QUANT> --context 24k
```

`models pull --context <size>` assesses fit at that context size and saves it with the model so
tight quants that fit below 32K can be downloaded without `--force`. Changing context on an idle
loaded model unloads it immediately and loads at the new size on the next request; an active
generation is never interrupted.

## What's on this computer

`models list` lists recommended models on this computer and every custom model with its quant, size,
estimated speed, served context (marked when below the model's own), source (Magnitude, HF cache,
LM Studio, llama.cpp, Ollama, or folder) and status, then counts the models that can't run in
Magnitude and hidden models, and ends with the assessment progress. `--hidden` includes hidden models
marked `Hidden`, and `--all` lists both: models that can't run with a plain reason, such as "No kernels for the deepseek4 architecture" or "Uses IQ1_M
weights, which Magnitude doesn't support yet", and hidden models marked `Hidden`. `models show <model-id>`
of a model that can't run shows where it is and why. `models unhide` shows a hidden model again.

`models folders list` shows the automatic locations and your own folders, each directory with its
status: Found, Off, Not found, or Can't read. A directory Magnitude can't read is followed by what
to do, such as giving your account read access to a system Ollama service's folder or setting
`OLLAMA_MODELS` to a folder you can read. `models folders add <path>` watches a folder: GGUFs added
later appear and deleted ones disappear. `models folders remove <path>` stops watching it.
`models folders disable <location>` stops scanning an automatic location and `models folders enable
<location>` scans it again, where the location is `huggingface-cache`, `lm-studio`, `llama-cpp`, or
`ollama`; this applies to every directory of that location and never touches its files.
