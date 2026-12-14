"""Our engine: a ``magnitude-engine`` binary serving the catalog target with its drafter.

By default the binary is this tree's build; any other (for example origin's) is measured the
same way over HTTP and recorded by its bytes and declared source build.

Prompts are counted, and sessions sized, host-only by the engine's own serving render path
(``magnitude-harness render``, run by the runner for every GGUF engine). The engine tunes on its first load under the run's budget
and appends its tuning trace to the run directory's ``tuning.jsonl``. It serves from the
kernel cache ``cache_dir`` when given (`mrig bench` gives each run a fresh one, priced by the
machine's measurement before the engine starts), so later launches of the run reuse its stored
tuning unless the run tunes afresh.
"""

import asyncio
import json
import os

import httpx

from ..models import file_hash
from ..record import DRAFT_WIDTH_TRACE, TUNING_TRACE
from .base import Adapter

OUTPUT_CAPACITY = 256
HOST_BACKING_TIMEOUT_SECONDS = 120.0
HOST_BACKING_POLL_SECONDS = 0.25


class Native(Adapter):
    #: The benchmark's cache policy is disabled: no request reuses a retained prefix.
    extensions = {"cache_prompt": False}

    def __init__(self, *args):
        super().__init__(*args)
        self.magnitude = self.options.magnitude
        self.launches = 0

    @property
    def drafting(self) -> str | None:
        if not self.options.drafting:
            return None
        drafter = self.acquisition.drafter
        return self.magnitude.method or (drafter.method if drafter is not None else None)

    def environment(self) -> dict:
        """A drafting engine traces the widths its controller chooses each round into its log."""
        env = super().environment()
        if self.drafting is not None:
            env[DRAFT_WIDTH_TRACE] = "1"
        return env

    async def prepare(self):
        binary = self.magnitude.binary
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"magnitude-engine is unavailable: {binary}")
        cache = self.magnitude.cache_dir
        self.identity = {
            "adapter": "magnitude",
            "binary": str(binary),
            "binary_sha256": file_hash(binary),
            "binary_bytes": binary.stat().st_size,
            "kernel_cache": None if cache is None else str(cache),
            "drafting": self.drafting,
            "options": self.magnitude.model_dump(mode="json"),
        }

    def verify(self):
        super().verify()
        if file_hash(self.magnitude.binary) != self.identity["binary_sha256"]:
            raise ValueError("magnitude-engine changed after preparation")

    async def memory_observation(self, engine):
        async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
            response = await client.get(engine.endpoint + "/v1/memory")
            response.raise_for_status()
            return response.json()

    def expert_bank(self, observation):
        """The engine's census of its bank (`census.serving.experts`); None for a load without one."""
        return observation["census"]["serving"]["experts"]

    async def wait_ready(self, engine):
        """Wait for initial background host-tier backing to settle before warmup/timed requests.

        Normal users get instant load because host-tier backing runs asynchronously and yields to
        incoming requests. The benchmark harness fires warmup immediately after `/health`, which
        would otherwise preempt backing at 0 host slots and measure unbacked disk streaming.
        """
        async with asyncio.timeout(HOST_BACKING_TIMEOUT_SECONDS):
            while True:
                if engine.process.returncode is not None:
                    raise RuntimeError(
                        f"engine exited while awaiting host backing; see {engine.log}"
                    )
                try:
                    observation = await self.memory_observation(engine)
                except httpx.HTTPError:
                    if engine.process.returncode is not None:
                        raise RuntimeError(
                            f"engine exited while awaiting host backing; see {engine.log}"
                        ) from None
                    raise
                experts = self.expert_bank(observation)
                host = experts.get("host") if isinstance(experts, dict) else None
                if not (isinstance(host, dict) and host.get("backing") is True):
                    return
                await asyncio.sleep(HOST_BACKING_POLL_SECONDS)

    def generation(self) -> list[str]:
        """The catalog drafter, or plain decoding when drafting is off or none is declared."""
        drafter = self.acquisition.drafter
        if self.drafting is None or (drafter is None and self.magnitude.method is None):
            return ["--method", "plain"]
        if self.magnitude.method is not None:
            arguments = ["--method", self.magnitude.method]
            if drafter is not None and drafter.method == self.magnitude.method and not self.acquisition.embedded_drafter:
                arguments += ["--draft", str(drafter.path)]
        elif self.acquisition.embedded_drafter:
            arguments = ["--method", drafter.method]
        else:
            arguments = ["--method", drafter.method, "--draft", str(drafter.path)]
        if self.magnitude.mtp_proposals is not None:
            arguments += ["--mtp-proposals", str(self.magnitude.mtp_proposals)]
        if self.magnitude.draft_budget is not None:
            arguments += ["--draft-budget", self.magnitude.draft_budget]
        return arguments

    def tuning(self) -> list[str]:
        """The run's tuning budget and trace, each only when requested; only the run's first
        launch tunes afresh."""
        arguments = []
        if self.magnitude.tuning_trace:
            arguments += ["--tuning-trace", str(self.store.path / TUNING_TRACE)]
        if self.magnitude.tuning_seconds is not None:
            arguments += ["--tuning-budget", str(self.magnitude.tuning_seconds)]
        if self.magnitude.fresh_tuning and self.launches == 0:
            arguments += ["--fresh-tuning"]
        return arguments

    def argv(self, port, context, parallel, directory):
        magnitude = self.magnitude
        shards = (
            self.acquisition.target_shards
            if self.artifact.path == self.acquisition.target
            else (self.artifact.path,)
        )
        arguments = [
            str(magnitude.binary),
            *(arg for path in shards for arg in ("--model", str(path))),
            *(
                ["--projector", str(self.acquisition.projector.path)]
                if self.options.vision and self.acquisition.projector is not None
                else ["--no-projector"]
            ),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model",
            self.served_model(),
            "--context-tokens",
            str(context),
            "--device",
            magnitude.device,
            *(["--cache-dir", str(magnitude.cache_dir)] if magnitude.cache_dir is not None else []),
            "--output-capacity",
            str(OUTPUT_CAPACITY),
            *(
                ["--prefill-tokens", str(magnitude.prefill_tokens)]
                if magnitude.prefill_tokens is not None
                else []
            ),
            *self.generation(),
            *self.tuning(),
        ]
        if magnitude.alpha is not None:
            profile = self.store.path / "numerical-profile.json"
            profile.write_text(json.dumps({"alpha": magnitude.alpha}))
            arguments += ["--numerical-profile", str(profile)]
        self.launches += 1
        return arguments

    def verify_ready(self, data, context, parallel):
        if data.get("ready") is not True or data.get("model") != self.served_model():
            raise ValueError(f"magnitude readiness identity mismatch: {data}")
        if type(data.get("context_tokens")) is not int or data["context_tokens"] != context:
            raise ValueError(f"magnitude readiness context mismatch: {data}")
        if type(data.get("vocabulary")) is not int or data["vocabulary"] <= 0:
            raise ValueError(f"magnitude readiness vocabulary missing: {data}")
        # What the load decodes with, as its resolved policy states it: the method must be the
        # catalog drafter's the run launched (`plain` when the run drafts nothing), so a drafter
        # the engine could not admit never measures target-only decoding as drafting. Its budget
        # policy (adaptive, fixed) is the engine's to choose and is kept with the readiness.
        served = data["drafting"]["method"]
        expected = self.drafting or "plain"
        if served != expected:
            raise ValueError(f"magnitude serves {served!r} decoding but the run drafts with {expected!r}: {data}")
