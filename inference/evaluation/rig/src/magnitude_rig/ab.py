"""`mrig ab INSTRUMENT --base A --candidate B`: is B better or worse than A, by that instrument?

Both builds are synchronized and built on one host, then measured under one hold. An
instrument with its own pairing (`kl`) decides its jobs and its judgement. A measuring
instrument runs in `--rounds` alternating rounds, base first on even rounds and candidate first
on odd ones, so drift such as heat affects both alike; each measure's side value is the median
over its rounds, and its noise the larger of the widest interval any round reported and half
the spread across rounds. A change counts only beyond both sides' noise; anything smaller is
reported as below what the instrument resolved, never as a difference.
"""

import argparse
import statistics
from collections.abc import Callable

from . import engine, selectors, sources
from .instruments import REGISTRY, Answer, Instrument, JobResult, Measure
from .results import answer_fetched, perform

SIDES = ("base", "candidate")
SHOWN = 12


def configure(parser: argparse.ArgumentParser) -> None:
    instruments = parser.add_subparsers(dest="instrument", required=True, metavar="INSTRUMENT")
    for name, instrument in REGISTRY.items():
        if not (instrument.comparable or instrument.pairing):
            continue
        command = instruments.add_parser(name, help=instrument.question)
        selectors.add(command, tuple(s for s in instrument.selectors if s != "build"))
        command.add_argument("--base", type=selectors.build, required=True, help="a git ref, or worktree")
        command.add_argument("--candidate", type=selectors.build, default=sources.WORKTREE,
                             help="worktree (default) or a git ref")
        if instrument.pairing is None:
            command.add_argument("--rounds", type=int, default=3, help="alternating rounds (default 3)")
        instrument.configure(command)
        command.set_defaults(handler=lambda arguments, i=instrument: run(i, arguments))


def _option_value(argv: tuple[str, ...], flag: str) -> str | None:
    for index, token in enumerate(argv):
        if token == flag and index + 1 < len(argv):
            return argv[index + 1]
    return None


def _with_dependencies(raw_jobs: list[tuple[str, str, engine.Step]], *, stop_side: bool) -> tuple[engine.Job, ...]:
    """Attach prerequisite job dependencies (tuning record -> replay, resident -> streamed)
    and side short-circuiting so the host runner never repeats a failed prerequisite or side."""
    tuning_producers: dict[str, str] = {}
    seen: set[str] = set()
    built: list[engine.Job] = []
    for side, name, step in raw_jobs:
        requires: list[str] = []
        replay = _option_value(step.argv, "--tuning-replay")
        if replay is not None and replay in tuning_producers and tuning_producers[replay] not in requires:
            requires.append(tuning_producers[replay])
        resident = _option_value(step.argv, "--resident-decode")
        if resident is not None and resident.startswith("{runs}/") and resident.endswith("/result.json"):
            producer = resident.removeprefix("{runs}/").removesuffix("/result.json")
            if producer in seen and producer not in requires:
                requires.append(producer)
        record = _option_value(step.argv, "--tuning-record")
        if record is not None:
            tuning_producers[record] = name
        seen.add(name)
        built.append(engine.Job(side, name, step, stop_side_on_failure=stop_side, requires=tuple(requires)))
    return tuple(built)


def _jobs(instrument: Instrument, arguments, plans: dict) -> tuple[engine.Job, ...]:
    if instrument.pairing is not None:
        return _with_dependencies(list(instrument.pairing.jobs(arguments, *SIDES)), stop_side=False)
    raw = []
    for index in range(arguments.rounds):
        for side in SIDES if index % 2 == 0 else SIDES[::-1]:
            steps = instrument.alternate(arguments, side, index) if instrument.alternate else plans[side].jobs
            for name, step in steps:
                raw.append((side, f"{side}-r{index}-{name}", step))
    return _with_dependencies(raw, stop_side=True)


def run(instrument: Instrument, arguments) -> int:
    if instrument.pairing is not None:
        answer = lambda results: instrument.pairing.answer(arguments, results)
    else:
        answer = lambda results: compare(instrument, arguments, results)
    if arguments.answering is not None:  # a collected run: from its fetched results, no source
        return answer_fetched(arguments, answer, arguments.answering)
    if arguments.base == arguments.candidate:
        raise SystemExit("ab: the base and the candidate are the same source")
    with sources.opened(arguments.base) as base, sources.opened(arguments.candidate) as candidate:
        return _run(instrument, arguments, {"base": base, "candidate": candidate}, answer)


def _run(instrument: Instrument, arguments, resolved: dict[str, sources.Source],
         answer: Callable[[dict[str, JobResult]], Answer]) -> int:
    def work(host: str) -> engine.Work:
        plans = {side: instrument.plan(arguments, resolved[side], host) for side in SIDES}
        first = plans["base"]
        return engine.Work(
            sides=tuple(engine.Side(side, resolved[side], plans[side].builds) for side in SIDES),
            jobs=_jobs(instrument, arguments, plans),
            device=first.device,
            acquires=first.acquires,
            files=first.files,
        )

    request = engine.Request(
        instrument=f"ab-{instrument.name}",
        purpose=arguments.purpose,
        estimate=arguments.estimate,
        backend=arguments.backend,
        work=work,
        host=arguments.host,
    )
    return perform(arguments, request, answer)


def _format_comparison_rows(rounds: dict[str, list[dict[str, Measure]]]) -> tuple[list[str], bool]:
    names = [name for name in rounds["base"][0] if all(name in measures for side in SIDES for measures in rounds[side])]
    rows = []
    for name in names:
        values = {side: [measures[name] for measures in rounds[side]] for side in SIDES}
        sample = values["base"][0]
        median = {side: statistics.median(m.value for m in values[side]) for side in SIDES}
        noise = {side: _noise(values[side]) for side in SIDES}
        delta = median["candidate"] - median["base"]
        tolerance = noise["base"] + noise["candidate"]
        if abs(delta) <= tolerance:
            verdict = "below resolution"
        else:
            verdict = "better" if (delta < 0) == sample.lower_is_better else "worse"
        relative = delta / median["base"] if median["base"] else 0.0
        rows.append((name, sample.unit, median, tolerance, delta, relative, verdict))
    rows.sort(key=lambda row: (row[0] != next(iter(names), None), -abs(row[4]) / (row[3] or 1e-12)))
    lines = []
    for name, unit, median, tolerance, delta, relative, verdict in rows[:SHOWN]:
        lines.append(
            f"  {name[:46]:<47}{median['base']:>10.3f} → {median['candidate']:<10.3f}{unit:<3}"
            f"{100 * relative:+6.1f}% (±{tolerance:.3f})  {verdict}"
        )
    if len(rows) > SHOWN:
        lines.append(f"  … {len(rows) - SHOWN} more measures, all in the job results")
    return lines, any(row[6] == "worse" for row in rows)


def _format_preserved_side(side: str, ok_indices: list[int], total_rounds: int,
                           side_rounds: list[dict[str, Measure]]) -> list[str]:
    names = [name for name in side_rounds[0] if all(name in measures for measures in side_rounds)]
    tag = ", ".join(f"r{i}" for i in ok_indices)
    lines = [f"{side} preserved ({len(side_rounds)}/{total_rounds} rounds: {tag}):"]
    for name in names[:SHOWN]:
        values = [measures[name] for measures in side_rounds]
        sample = values[0]
        median = statistics.median(m.value for m in values)
        noise = _noise(values)
        lines.append(f"  {name[:46]:<47}{median:>10.3f} {sample.unit:<3} (±{noise:.3f})")
    if len(names) > SHOWN:
        lines.append(f"  … {len(names) - SHOWN} more measures, all in the job results")
    return lines


def compare(instrument: Instrument, arguments, results: dict[str, JobResult]) -> Answer:
    rounds: dict[str, list[dict[str, Measure]]] = {side: [] for side in SIDES}
    ok_indices: dict[str, list[int]] = {side: [] for side in SIDES}
    failures: dict[str, list[tuple[int, tuple[str, ...]]]] = {side: [] for side in SIDES}
    missing: dict[str, list[int]] = {side: [] for side in SIDES}
    for index in range(arguments.rounds):
        for side in SIDES:
            prefix = f"{side}-r{index}-"  # `_jobs`'s names
            round_results = {name.removeprefix(prefix): result for name, result in results.items()
                             if name.startswith(prefix)}
            if not round_results:
                missing[side].append(index)
                continue
            answer = instrument.answer(arguments, round_results)
            if not answer.ok:
                failures[side].append((index, tuple(answer.lines)))
                continue
            rounds[side].append(answer.measures)
            ok_indices[side].append(index)

    partial = any(failures[side] or missing[side] for side in SIDES)
    if not partial:
        rows_lines, worse = _format_comparison_rows(rounds)
        lines = [f"{arguments.base} → {arguments.candidate} · {arguments.rounds} alternating rounds", *rows_lines]
        return Answer(tuple(lines), not worse)

    lines = [
        f"{arguments.base} → {arguments.candidate} · partial "
        f"({len(ok_indices['base'])}/{arguments.rounds} base, "
        f"{len(ok_indices['candidate'])}/{arguments.rounds} candidate rounds succeeded)"
    ]
    if rounds["base"] and rounds["candidate"]:
        rows_lines, _ = _format_comparison_rows(rounds)
        lines.extend(rows_lines)
    else:
        for side in SIDES:
            if rounds[side]:
                lines.extend(_format_preserved_side(side, ok_indices[side], arguments.rounds, rounds[side]))

    for side in SIDES:
        # Deduplicate identical failure outputs across rounds (e.g. archived runs that repeated a failure).
        grouped: list[tuple[list[int], tuple[str, ...]]] = []
        for idx, flines in failures[side]:
            for indices, existing in grouped:
                if existing == flines:
                    indices.append(idx)
                    break
            else:
                grouped.append(([idx], flines))
        for indices, flines in grouped:
            if len(indices) == 1:
                lines.append(f"{side} round {indices[0]}:")
            else:
                lines.append(f"{side} rounds {', '.join(map(str, indices))}:")
            lines.extend(flines)
        if missing[side]:
            label = f"round {missing[side][0]}" if len(missing[side]) == 1 else f"rounds {', '.join(map(str, missing[side]))}"
            lines.append(f"{side} {label}: skipped / not run")
    return Answer(tuple(lines), False)


def _noise(measures: list[Measure]) -> float:
    widest = max((m.resolution or 0.0) for m in measures)
    values = [m.value for m in measures]
    return max(widest, (max(values) - min(values)) / 2)
