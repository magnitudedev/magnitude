"""Measure an entry in a model or compare two admitted plans on an isolated fixture.

The harness attributes each timed launch to its entry and ordinal. The trace
also records compiled artifacts and driver resource statistics. A single entry
may have several specializations, so entry timing is never assigned to a
particular artifact on the strength of a name match.

Under --challenge, one harness process forms two admitted implementations of
the same problem. It checks both against the full reference before timing
counterbalanced blocks. Each sample is one complete block, with separate
host and device observations. The artifact and dispatch identities, action lists,
raw readings and paired intervals are recorded in challenge.json. Repeat
--challenge to interleave shapes on the same device. Each shape then has
its own subdirectory and share of the family error budget.
"""

import argparse
import json
import random
import secrets

from .. import selectors, templates
from ..engine import Step, Weights
from ..step_profile import launch_name
from . import Answer, Instrument, JobResult, Measure, Plan, harness, lacking


def configure(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=selectors.model, help="catalog model to run with --template")
    mode.add_argument("--challenge", action="append", metavar="MxGxKxN",
                      help="pair two resident project_rows plans, repeat to interleave shapes on one build")
    parser.add_argument("--challenge-seed", metavar="HEX",
                        help="share a schedule across --challenge runs using 32 lowercase hex digits")
    parser.add_argument("--template", type=templates.name, help="request for --model, e.g. repeat:4k")
    parser.add_argument("--samples", type=int, default=15,
                        help="attributed decode steps or paired challenge blocks (default 15)")


def _schedule(shapes: int, samples: int, seed: str) -> list[list[list]]:
    """Balance shape positions over each complete cycle. Randomize each crossover independently."""
    rng = random.Random(seed)
    rounds = []
    while len(rounds) < samples:
        permutation = rng.sample(range(shapes), shapes)
        for offset in range(min(shapes, samples - len(rounds))):
            visits = permutation[offset:] + permutation[:offset]
            rounds.append([[index, bool(rng.getrandbits(1))] for index in visits])
    return rounds


def plan(arguments, source, host) -> Plan:
    if arguments.samples < 1:
        raise SystemExit("kernel: --samples must be positive")
    if arguments.challenge is not None:
        if arguments.template is not None or hasattr(arguments, "base"):
            raise SystemExit("kernel: --challenge uses a single build and no template")
        if arguments.entry != "project_rows" or arguments.backend == "cpu":
            raise SystemExit("kernel: --challenge needs --entry project_rows and a GPU backend")
        shapes = arguments.challenge
        for shape in shapes:
            parts = shape.split("x")
            if len(parts) != 4 or not all(s.isascii() and s.isdigit() and not s.startswith("0") for s in parts):
                raise SystemExit("kernel: expected --challenge MxGxKxN with positive decimal dimensions")
            k = int(parts[2])
            if k % 32 or 49 * k > 2**24:
                raise SystemExit("kernel: challenge K must be divisible by 32 with 49*K <= 2^24")
        if len(set(shapes)) != len(shapes):
            raise SystemExit("kernel: duplicate challenge shape")
        seed = arguments.challenge_seed
        if seed is None:
            seed = secrets.token_hex(16)
        elif len(seed) != 32 or any(c not in "0123456789abcdef" for c in seed):
            raise SystemExit("kernel: --challenge-seed requires 32 lowercase hex digits")
        order = _schedule(len(shapes), arguments.samples, seed)
        job = Step("challenge", (
            harness.EXECUTABLE, "challenge", "--entry", arguments.entry,
            *(item for shape in shapes for item in ("--shape", shape)),
            "--output", "{run_dir}", "--build-identity", "{build_file}", "--device", arguments.backend,
            "--seed", seed, "--order", json.dumps(order, separators=(",", ":")),
        ))
        return Plan(builds=(harness.BUILD,), jobs=(("kernel", job),), device="timed")
    if arguments.challenge_seed is not None:
        raise SystemExit("kernel: --challenge-seed requires --challenge")
    if arguments.template is None:
        raise SystemExit("kernel: --model requires --template")
    template = templates.file(arguments.template, 1)
    job = Step("time", (
        harness.EXECUTABLE, "time",
        "--artifacts", "{artifacts}", "--template", templates.argument(template),
        "--output", "{run_dir}", "--build-identity", "{build_file}",
        "--cache-dir", "{engine_cache}/kernels", "--device", arguments.backend,
        "--concurrency", "1", "--warm", "2", "--steps", "2", "--prefill-samples", "2",
        "--prefill-attribution", "--attribution-steps", str(arguments.samples),
    ))
    return Plan(builds=(harness.BUILD,), jobs=(("kernel", job),), device="timed",
                acquires=Weights(arguments.model), files=(template,))


def _resources(result: JobResult, entry: str) -> list[str]:
    path = result.directory / "tuning.jsonl"
    if not path.is_file():
        return []
    seen, lines = set(), []
    for raw in path.read_text().splitlines():
        record = json.loads(raw)
        for kernel in record.get("kernels", []):
            key = record["rank"], kernel["artifact"]
            if kernel["entry"] != entry or key in seen:
                continue
            seen.add(key)
            lines.append(f"  rank {key[0]} · artifact {key[1]} · {kernel['precision']}")
            for index, launch in enumerate(kernel["launches"]):
                stats = [f"{stat['name']}={next(iter(stat['value'].values()))}" for stat in launch["statistics"]]
                if launch["threads"] is not None:
                    stats.insert(0, f"threads={launch['threads']}")
                if stats:
                    lines.append(f"    launch {index} · {', '.join(stats)}")
    return lines


def _challenge(arguments, result: JobResult) -> Answer:
    if result.code:
        return Answer((f"harness challenge exited {result.code}", *result.output()[-15:]), False)
    shapes = arguments.challenge
    multiple = len(shapes) > 1
    lines, measures = [], {}
    schedule = result.directory / "schedule.json"
    build_file = result.directory / "build.json"
    if not schedule.is_file() or not build_file.is_file():
        return Answer(("missing challenge schedule or build identity",), False)
    plan = json.loads(schedule.read_text())
    build = json.loads(build_file.read_text())
    dimensions = [list(map(int, shape.split("x"))) for shape in shapes]
    if (plan.get("shapes") != dimensions or not plan.get("seed") or plan.get("error_rate") != 0.05
            or (arguments.challenge_seed is not None and plan["seed"] != arguments.challenge_seed)
            or plan.get("rounds") != _schedule(len(shapes), arguments.samples, plan["seed"])):
        return Answer(("inconsistent challenge schedule",), False)
    for index, shape in enumerate(shapes):
        directory = result.directory / shape if multiple else result.directory
        path = directory / "challenge.json"
        if not path.is_file():
            return Answer((f"missing challenge for {shape}",), False)
        data = json.loads(path.read_text())
        first = [int(dict(visits)[index]) for visits in plan["rounds"]]
        if (data.get("shape_index") != index or data.get("error_rate") != plan["error_rate"] / len(shapes)
                or data.get("build") != build or data.get("order_bits") != "".join(map(str, first))
                or [r.get("first") for r in data.get("rounds", [])] != first):
            return Answer((f"inconsistent block record for {shape}",), False)
        result_shape = _comparison(arguments, data, shape)
        if not result_shape.ok:
            return result_shape
        lines.extend(result_shape.lines)
        prefix = f"{shape} " if multiple else ""
        measures.update({prefix + key: value for key, value in result_shape.measures.items()})
    return Answer(tuple(lines), True, measures)


def _comparison(arguments, data: dict, label: str) -> Answer:
    shape = list(map(int, label.split("x")))
    m, g, _, n = shape
    if (data.get("entry") != arguments.entry or data.get("backend") != arguments.backend
            or data.get("shape") != shape or data.get("verified_output_elements") != m * g * n
            or len(data.get("rounds", [])) != arguments.samples):
        return Answer(("incomplete challenge or a different workload",), False)
    plans = [data["selected"], data["challenger"]]
    if not data.get("reference_sha256") or any(
            plan.get(key) != data["reference_sha256"] for plan in plans
            for key in ("direct_sha256", "replay_sha256", "final_sha256")):
        return Answer((f"incomplete or mismatched output witnesses for {label}",), False)
    shared_artifact = plans[0]["artifact"] == plans[1]["artifact"]
    if shared_artifact:
        # Older receipts have no sealed dispatch witness. Price, display
        # labels and per-run identifiers cannot establish distinct execution.
        dispatches = [plan.get("dispatch_digest") for plan in plans]
        if any(not isinstance(d, list) or len(d) != 32 or
               any(type(b) is not int or not 0 <= b <= 255 for b in d) for d in dispatches):
            return Answer(("shared artifact without complete dispatch identities",), False)
        if dispatches[0] == dispatches[1]:
            return Answer(("both plans formed the same executable",), False)
    a, b = (plan["predicted_us"] for plan in plans)
    proof = data.get("order_for_shared_rates")
    if a is not None and b is not None:
        prediction = "tie" if a == b else "selected" if a < b else "challenger"
        claim = f"prediction {prediction}"
    elif proof is not None:
        prediction, relation = {
            "NoSlower": ("selected", "≤"), "NoFaster": ("challenger", "≥"), "Equivalent": ("tie", "="),
        }[proof["order"]]
        claim = (f"conditional model order selected {relation} challenger for every positive shared "
                 f"{proof['shared_rate']} · absolute duration unknown")
    else:
        prediction, claim = None, "prediction unranked"
    lines = [f"{arguments.entry} {label} · resident · {m*g*n} outputs checked"
             f" · {arguments.samples} paired blocks · {claim}"]
    for role, plan in zip(("selected", "challenger"), plans):
        price = plan["predicted_us"]
        estimate = "unknown" if price is None else f"{price:.3f} µs"
        missing = ", ".join(plan.get("missing_rates", ()))
        count = len(plan.get("issued", plan["launches"]))
        basis = "issued" if "issued" in plan else "formed"
        dispatch = f" · dispatch {bytes(plan['dispatch_digest']).hex()}" if shared_artifact else ""
        lines.append(f"{role} {plan['artifact']}{dispatch} · {count} {basis} {'launch' if count == 1 else 'launches'}"
                     f" · predicted {estimate}" + (f" · missing {missing}" if missing else ""))
    measures = {}
    for clock in ("device", "host"):
        summary = data[f"{clock}_s"]
        observed = summary["faster"]
        verdict = "unresolved"
        if prediction is not None and observed != "unresolved":
            if prediction == "tie":
                verdict = "predicted tie contradicted"
            elif prediction == observed:
                verdict = "consistent with conditional order" if proof else "agrees"
            else:
                verdict = "reversed"
        ranking = f" · ranking {verdict}" if clock == "device" else ""
        lines.append(f"{clock} · faster {observed}{ranking}"
                     f" · selected excess over faster median {summary['selected_excess']:.2%}")
        for side in ("selected", "challenger", "challenger_minus_selected"):
            timing = summary[side]
            median = timing["median"] * 1e6
            interval = timing["interval"]
            detail = "interval unresolved"
            if interval is not None:
                lo, hi = (x * 1e6 for x in interval)
                detail = f"[{lo:.3f}, {hi:.3f}]"
                measures[f"{clock} {side}"] = Measure(median, "µs", max(median-lo, hi-median), True)
            lines.append(f"  {side} {median:.3f} µs {detail}")
    lines.append("No independent physical bound for this fixture. Full plans and raw readings in challenge.json.")
    return Answer(tuple(lines), True, measures)


def answer(arguments, results: dict[str, JobResult]) -> Answer:
    result = results["kernel"]
    if getattr(arguments, "challenge", None) is not None:
        return _challenge(arguments, result)
    path = result.directory / "result.json"
    if result.code != 0 or not path.is_file():
        return Answer((f"harness time exited {result.code}", *result.output()[-15:]), False)
    cells = json.loads(path.read_text()).get("measurements", {}).get("speed", [])
    lines, measures = [], {}
    for cell in cells:
        phase = cell["phase"]
        attribution = cell.get("detail", {}).get("attribution") or {}
        for row in attribution.get("kernels", attribution.get("entries", [])):
            if row["entry"].partition("#")[0] != arguments.entry:
                continue
            name = launch_name(row)
            if missing := lacking(row, "mean_launch_us", "timed_per_step", "device_ms_per_step"):
                return Answer((f"{phase} {name}: missing {', '.join(missing)}",), False)
            if row["mean_launch_us"] is None or row["timed_per_step"] <= 0:
                lines.append(f"{phase} {name} · no timed launch")
                continue
            label = f"{phase} {name}"
            mean, deviation = row["mean_launch_us"], row.get("launch_stddev_us")
            spread = "" if deviation is None else f" · SD {deviation:.3f} µs"
            lines.append(f"{label} · mean {mean:.3f} µs/launch{spread}"
                         f" · {row['timed_per_step']:.2f} timed/step · {row['device_ms_per_step']:.4f} ms/step")
            if label in measures:
                return Answer((*lines, f"ambiguous physical launch identity · {label}"), False)
            measures[label] = Measure(mean, "µs", deviation, lower_is_better=True)
    lines.extend(_resources(result, arguments.entry))
    if not measures:
        lines.append(f"no device timing for {arguments.entry} in this workload")
    return Answer(tuple(lines), bool(measures), measures)


INSTRUMENT = Instrument(
    name="kernel",
    kind="speed",
    question="How long does this entry take in a model or against an admitted challenger?",
    observable="time of a compiled entry",
    selectors=("backend", "host", "build", "entry", "purpose", "estimate"),
    configure=configure,
    plan=plan,
    answer=answer,
    comparable=True,
)
