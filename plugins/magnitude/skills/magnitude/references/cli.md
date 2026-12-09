# Magnitude CLI reference

Source of truth: `magnitude docs cli` and https://docs.magnitude.dev/reference.

Running `magnitude` without a subcommand prints help and exits. No npm package is required.

```text
magnitude update [check|status|download|install|discard]
magnitude app open
magnitude serve
magnitude status
magnitude hardware
magnitude devices list
magnitude devices set <auto | device-numbers...>
magnitude models list [--all]
magnitude models recommend [--country <code>] [--limit <count>]
magnitude models search <query> [--limit <count>] [--more <cursor>]
magnitude models show <model-id | owner/repo[:QUANT] | huggingface-url>
magnitude models pull <model-id | owner/repo[:QUANT] | huggingface-url> [--drafter auto|none|<drafter>] [--force] [--only projector|drafter]
magnitude models cancel|rm <model-id>
magnitude models load <model-id>
magnitude models stop [model-id]
magnitude models drafter <model-id> <auto | none | drafter>
magnitude models context <model-id> [auto | <size>]
magnitude models hide|unhide <model-id>
magnitude models folders list
magnitude models folders add|remove <path>
magnitude models folders enable|disable <huggingface-cache | lm-studio | llama-cpp | ollama>
magnitude models families
magnitude connections list
magnitude connections connect <harness> [--set-model <model-id>] [--install-skill]
magnitude connections sync [harness]
magnitude connections remove <harness>
magnitude hf login|status|logout
magnitude docs [topic-id]
```

Model, hardware, and connection setup commands require a running Desktop or `magnitude serve`; they
do not start one. `magnitude status` and `magnitude docs` do not start the service.

Every `hardware`, `models`, and `hf` command accepts `--json`. Errors stay on stderr with a nonzero
exit; with `--json`, an error is `{"error": {"message": "...", "code": "..."}}`.

Config lives in `~/.magnitude/config.json` (see https://docs.magnitude.dev/reference/configuration-file).
