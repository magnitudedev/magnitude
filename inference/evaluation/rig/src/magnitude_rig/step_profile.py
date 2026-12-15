"""The same measured step profile for a new run and for offline inspection."""

import argparse
import math
import re
from collections import Counter, defaultdict

TOP = 12
PHASES = ("plan", "compile", "rebind", "encode", "submit", "sync_wait")
WORK = ("accessed_bytes", "flops", "achieved_gb_s", "achieved_tflop_s", "compulsory_bytes",
        "compulsory_flops", "floor_us", "floor_fraction", "reference_gb_s", "reference_tflop_s",
        "reference_us", "reference_fraction")


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive count")
    return n


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _fmt(value) -> str:
    return f"{value:.5g}" if _number(value) else "—"


def _host(traces, units: int, label: str) -> list[str]:
    """Subtract nested spans once. Threads run concurrently with each other and the device."""
    if not traces:
        return [f"  {label} host stages and cache reasons unavailable"]
    ns, calls, events = Counter(), Counter(), Counter()
    wall = clipped = 0
    for trace in traces:
        wall += trace["wall_ns"]
        stacks = {}
        # Each thread appends at entry. Even exact ties have the parent first.
        for span in trace["spans"]:
            clipped += int(span["clipped"])
            start, duration, phase = span["start_ns"], span["elapsed_ns"], span["phase"]
            stack = stacks.setdefault(span["thread"], [])
            while stack and stack[-1][0] <= start:
                stack.pop()
            if phase not in PHASES or min(start, duration) < 0 or start + duration > trace["wall_ns"]:
                raise ValueError(f"invalid host span {span}")
            if stack:
                end, parent = stack[-1]
                if start + duration > end:
                    raise ValueError(f"crossing host spans on thread {span['thread']}")
                ns[parent] -= duration
            stack.append((start + duration, phase))
            ns[phase] += duration
            calls[phase] += 1
        for event in trace["events"]:
            cache, outcome, reason = event["cache"], event["outcome"], event["reason"]
            if not (cache and outcome and reason):
                raise ValueError("missing cache name, outcome or reason")
            # Preserve the full reason for every miss, rejection and compilation.
            events[cache, outcome, "" if outcome in {"live", "loaded", "hit", "execute", "submit"} else reason] += 1
    lines = [
        f"  {label} host · {wall / 1e6 / units:.4f} ms/unit elapsed · "
        "exclusive worker ms/unit (calls total), overlaps device · "
        + " · ".join(f"{p} {ns[p] / 1e6 / units:.4f} ({calls[p]})" for p in PHASES),
    ]
    if clipped:
        lines.append(f"  {label} · {clipped} spans clipped at the end of the capture")
    if not events:
        lines.append(f"  {label} cache · no events observed")
    for (cache, outcome, reason), count in events.most_common():
        lines.append(f"  {label} cache · {cache} {outcome} ×{count}" + (f" · {reason}" if reason else ""))
    return lines


def launch_name(row: dict) -> str:
    """Keep distinct specializations of the same entry and launch identifiable."""
    name = row["entry"]
    if "launch" not in row:
        return name
    name += f"#{row['launch']}"
    if row.get("program") is not None:
        name += f" · program {row['program']}"
    if row.get("algorithm"):
        name += f" · {row['algorithm']}"
    if row.get("grid"):
        name += f" · grid {row['grid']} block {row['block']}"
    if row.get("indirect_envelope"):
        name += " (indirect envelope)"
    return name


def _selection(attribution: dict, selection: str | None):
    """Derive per-kernel selection provenance strictly from `execution.decisions`
    and `execution.programs`. Never fabricate `'price-authorized'` when decision
    provenance is missing or unranked."""
    receipts = [r["execution"] for r in _runs(attribution) if r.get("execution")]
    programs = {p["id"]: p for receipt in receipts for p in receipt.get("programs", ())}
    decisions = {d["id"]: d.get("ranking", "unknown") for receipt in receipts for d in receipt.get("decisions", ())}

    def status(kernel):
        if kernel.get("algorithm") == "authored":
            return "authored"
        program = programs.get(kernel.get("program"))
        if not program:
            return "selection provenance unavailable"
        if "authored_program" in program.get("obligations", ()):
            return "authored"
        ranks = {decisions.get(c["decision"], "unknown") for c in program.get("choices", ())}
        if selection == "optimized":
            if not ranks:
                return "unranked"
            return "/".join(sorted(ranks))
        if "unresolved" in ranks:
            ranks.remove("unresolved")
            ranks.add("unranked")
        return "feasible " + ("/".join(sorted(ranks)) or "unranked")

    by_entry = defaultdict(set)
    for kernel in attribution.get("kernels", []):
        by_entry[kernel["entry"]].add(status(kernel))

    def describe(row):
        if "launch" in row:
            return status(row)
        return ", ".join(sorted(by_entry[row["entry"]])) or "selection unavailable"

    return describe


def _ranked(rows: list[dict], kind: str, top: int, selection) -> list[str]:
    if not rows:
        return [f"  {kind} timing, work and floor unavailable"]
    timed = sorted((r for r in rows if _number(r.get("device_ms_per_step"))),
                   key=lambda r: -r["device_ms_per_step"])
    counts = Counter(r.get("status", "unclassified") for r in rows)
    lines = [f"  {kind} · top {min(top, len(timed))} of {len(rows)} · "
             + ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))]
    if not timed:
        lines.append("    no measured device durations")
        return lines
    lines.append("    rank  ms/unit   share   launches/unit   status   name")
    lines.append("          work across attributed launches · bytes / FLOP · GB/s / TFLOP/s")
    gaps = {}
    for i, row in enumerate(timed[:top], 1):
        name = launch_name(row)
        share = f"{row['share']:.1%}" if _number(row.get("share")) else "—"
        lines.append(f"    {row.get('rank', i):>4} {row['device_ms_per_step']:>9.4f} {share:>7} "
                     f"{_fmt(row.get('launches_per_step')):>12}   {row.get('status', 'legacy')}   {name}"
                     f" · {selection(row)}")
        if any(k in row for k in WORK):
            b, f, gb, tf, cb, cf, floor, fraction, rg, rt, ref, ratio = (_fmt(row.get(k)) for k in WORK)
            evidence = tuple(row.get("work_gaps") or ())
            note = f" [{gaps.setdefault(evidence, len(gaps) + 1)}]" if evidence else ""
            bound = f"{floor} µs ({fraction}× measured)" if floor != "—" else "unavailable"
            lines.append(f"          work {b} / {f} · achieved {gb} / {tf} · compulsory {cb} / {cf}"
                         f" · floor {bound}{note}")
            if "empirical_roofline_us" in row:
                lines.append(f"          observed peak {_fmt(row.get('observed_peak_read_gb_s'))} GB/s "
                             f"({_fmt(row.get('bandwidth_fraction'))}× achieved/peak) · "
                             f"{_fmt(row.get('observed_peak_pipe_tflop_s'))} TFLOP/s "
                             f"({_fmt(row.get('compute_fraction'))}× achieved/peak) · empirical roofline "
                             f"{_fmt(row['empirical_roofline_us'])} µs "
                             f"({_fmt(row.get('empirical_roofline_fraction'))}× measured)")
            if any(row.get(key) is not None for key in WORK[-4:]):
                lines.append(f"          empirical reference {rg} / {rt} · {ref} µs ({ratio}× measured)"
                             f" · compulsory {_fmt(row.get('compulsory_reference_us'))} µs "
                             f"({_fmt(row.get('compulsory_reference_fraction'))}× measured)")
        elif i == 1:
            lines.append("          work, achieved rates and floor unavailable")
    for evidence, number in gaps.items():
        lines.append(f"    [{number}] " + ", ".join(evidence))
    return lines


def _runs(attribution: dict) -> list[dict]:
    """Single-pass receipts live at the top level, repeated runs each own a receipt."""
    replay = attribution.get("replay", [])
    return replay if len(replay) > 1 else [attribution]


def _comparison(record: dict) -> str:
    comparison = record["comparison"]
    if (comparison["status"] not in {"matched", "different", "unverified"}
            or not isinstance(comparison["reasons"], list)
            or (comparison["status"] == "matched") != (not comparison["reasons"])):
        raise ValueError("invalid primary and attribution comparison")
    return comparison["status"]


def _replay(detail: dict) -> None:
    attribution = detail["attribution"]
    remaining = attribution["steps"]
    statuses = set()
    for run in attribution["replay"]:
        count = min(remaining, len(detail["steps"]))
        if (not count or run["first_step"] != 0 or run["steps"] != count
                or run["warm"] != detail["warm_steps"]):
            raise ValueError("replay does not cover the requested decode prefix")
        remaining -= count
        status = _comparison(run)
        statuses.add(status)
        actual, expected = run["selected_sha256"], run["measured_selected_sha256"]
        if not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in (actual, expected)):
            raise ValueError("invalid decode replay token digest")
        if actual != expected and status != "different":
            raise ValueError("decode replay token mismatch was not reported")
        if count == len(detail["steps"]) and expected != detail["selected_sha256"]:
            raise ValueError("replay prefix does not identify the measured decode")
    if remaining:
        raise ValueError("missing decode replay steps")
    overall = next(s for s in ("different", "unverified", "matched") if s in statuses)
    if overall != _comparison(attribution):
        raise ValueError("inconsistent decode replay status")


def _check(detail: dict, phase: str, experiment: bool, requested: int | None) -> None:
    prefill = phase == "prefill"
    expected = "feasible_experiment" if experiment else "optimized"
    if detail["selection"] != expected:
        raise ValueError(f"expected {expected} selection")
    if len(detail["host"]) != (len(detail["samples_ms"]) if prefill else 1) or not detail["host"]:
        raise ValueError("missing measured host windows")
    if not prefill and len(detail["warm_host"]) != detail["warm_steps"]:
        raise ValueError("missing warmup host trace")
    extra = [detail["cold_host"]] if prefill else detail["warm_host"]
    for trace in [*extra, *detail["host"]]:
        if not _number(trace["wall_ns"]):
            raise ValueError("invalid host wall clock")
        if any(not event.get("reason") for event in trace["events"]):
            raise ValueError("cache decision without a reason")
    # Lookahead can move a submission into an adjacent step, so require coverage
    # over a whole measured window. Compilation need not run on a cache hit.
    for trace in detail["host"]:
        phases = {s["phase"] for s in trace["spans"] if s["elapsed_ns"] > 0}
        missing = {"plan", "rebind", "encode"} - phases
        if missing:
            raise ValueError("host profiling absent · no positive phase spans for " + ", ".join(sorted(missing)))
        decisions = [e for e in trace["events"] if e["outcome"] not in ("execute", "submit")]
        if not decisions:
            raise ValueError("cache profiling unsupported or no cache decisions recorded")
    graphs = (detail if prefill else detail["window"])["graphs"]
    if not _number(graphs["launches"]) or not graphs["launches"]:
        raise ValueError("primary launch count unsupported or no dispatches observed")
    expected_graph_units = (
        len(detail["samples_ms"]) if prefill else max(len(detail["steps"]) - 1, 1)
    )
    if graphs["units"] != expected_graph_units:
        raise ValueError("graph count does not cover the measured units")
    if any(not _number(graphs[key]) for key in ("recorded", "updated", "replayed")):
        raise ValueError("invalid graph counters")
    a = detail["attribution"]
    if a["scope"] != ("separate_prefill" if prefill else "replayed_decode_prefix"):
        raise ValueError("attribution scope does not match phase")
    target = 1 if prefill else requested
    if a["steps"] < 1 or (target is not None and a["steps"] != target):
        raise ValueError("wrong number of attribution steps")
    if prefill:
        _comparison(a)
    else:
        _replay(detail)
    if experiment:
        for run in _runs(a):
            receipt = run["execution"]
            if (receipt["objective"] != "feasible_step_experiment" or not receipt["programs"]
                    or not receipt["steps"] or receipt["opening"] != detail["execution"]["opening"]):
                raise ValueError("missing or mismatched attribution execution receipt")
    if not _number(a["graph_replays_per_step"]) or not a["status"]:
        raise ValueError("missing attribution graph counters or status")
    for kind in ("entries", "kernels"):
        if not a[kind] or not any(row["timed_per_step"] > 0 and _number(row["device_ms_per_step"])
                                  and row["device_ms_per_step"] > 0 for row in a[kind]):
            raise ValueError(f"no timed {kind} · launch timing unsupported or no positive device intervals")
        for row in a[kind]:
            if not row["entry"] or (kind == "kernels" and not _number(row["launch"])):
                raise ValueError(f"missing identity in {kind}")
            timed = row["timed_per_step"] > 0
            if (not 0 <= row["timed_per_step"] <= row["active_per_step"] <= row["launches_per_step"]
                    or timed != _number(row["device_ms_per_step"]) or timed != _number(row["rank"])
                    or timed != (row["status"] in ("timed", "partial"))):
                raise ValueError(f"inconsistent {kind} timing")
            for key in WORK:
                if not _number(row[key]) and not (row[key] is None and row["work_gaps"]):
                    raise ValueError(f"invalid {kind} {key}")


def validate(measurements: dict, requested: int | None = None) -> bool:
    """Validate current records. Historical records predate the host and attribution scopes."""
    experiment = "experiment" in measurements
    data = measurements.get("experiment", measurements)
    cells = data["cells" if experiment else "speed"]
    current = "host" in data.get("load", {}) or any(
        "selection" in c["detail"] or "host" in c["detail"]
        or "scope" in (c["detail"].get("attribution") or {}) for c in cells)
    if current:
        if sorted(c["phase"] for c in cells) != ["decode", "prefill"]:
            raise ValueError("expected a measured prefill and decode")
        if not data["load"]["host"]:
            raise ValueError("missing load host trace")
        for cell in cells:
            try:
                _check(cell["detail"], cell["phase"], experiment, requested)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{cell['phase']} · {error}") from error
    return current


def report(label: str, measurements: dict, top: int = TOP) -> list[str]:
    """Render the captured counters without reconstructing unobserved events."""
    current = validate(measurements)
    experiment = "experiment" in measurements
    data = measurements.get("experiment", measurements)
    cells = data["cells" if experiment else "speed"]
    lines = [f"=== Step profile [{label}] · " + (
        "feasible experiment, no optimized claim" if experiment else "optimized" if current else "selection unavailable"
    ) + " ==="]
    load = data.get("load", {}).get("host")
    lines += _host([load] if load else [], 1, "load")
    for cell in cells:
        phase, detail = cell["phase"], cell["detail"]
        prefill = phase == "prefill"
        units = (
            len(detail.get("samples_ms", ()))
            if prefill
            else max(len(detail.get("steps", ())) - 1, 1)
        ) or 1
        unit = "prefill" if prefill else "step"
        ms = detail.get("median_ms")
        tokens = detail.get("rows") if prefill else detail.get("tokens_per_step", cell.get("concurrency"))
        rate = 1000 * tokens / ms if _number(tokens) and _number(ms) and ms else None
        lines.append(f"  {phase} · {_fmt(ms)} ms/{unit} · {_fmt(rate)} tok/s · — means unavailable")
        decisions = (detail.get("execution") or {}).get("decisions") or []
        rankings = Counter(d.get("ranking", "unknown") for d in decisions)
        ranking = ", ".join(f"{n} {status}" for status, n in sorted(rankings.items()))
        lines.append("  plan ranking · " + (ranking or "provenance unavailable"))
        if prefill:
            cold = detail.get("cold_host")
            lines += _host([cold] if cold else [], 1, "cold")
        elif warm := detail.get("warm_host"):
            lines += _host(warm, len(warm), "warmup")
        lines += _host(detail.get("host"), units, "measured")
        step = detail.get("median_step") or {}
        window = detail.get("window") or {}
        lines.append("  submission timing · median ms/step · " + " · ".join(
            f"{name} {_fmt(step.get(key))}" for name, key in (
                ("before encode", "host_before_first_encode_ms"), ("encode", "host_encode_ms"),
                ("submit span", "host_submit_span_ms"), ("finish", "host_finish_ms"),
                ("device busy", "device_busy_ms"), ("device span", "device_span_ms"))))
        if not prefill:
            lines.append(f"  decode window ms/step · busy {_fmt(window.get('device_busy_ms_per_step'))}"
                         f" · idle {_fmt(window.get('device_idle_ms_per_step'))}")
        graphs = (detail if prefill else window).get("graphs") or {}
        lines.append(f"  measured graphs · {_fmt(graphs.get('units'))} units · " + " · ".join(
            f"{key} {_fmt(graphs.get(key))}" for key in ("launches", "recorded", "updated", "replayed")))
        a = detail.get("attribution") or {}
        lines.append(f"  separate attribution · {_fmt(a.get('steps'))} units · {a.get('status', 'status unavailable')}"
                     f" · listed/active/timed per unit {_fmt(a.get('launches_per_step'))}/"
                     f"{_fmt(a.get('active_per_step'))}/{_fmt(a.get('timed_per_step'))}"
                     f" · graph replays/unit {_fmt(a.get('graph_replays_per_step'))}")
        comparison = a.get("comparison") or {}
        lines.append("  attribution vs primary · " + comparison.get("status", "unverified")
                     + "".join(f" · {reason}" for reason in comparison.get("reasons", [])))
        for i, run in enumerate(a.get("replay", []), 1):
            lines.append(f"  decode replay {i} · {run['warm']} warm · first {run['steps']} steps"
                         f" · {run['comparison']['status']} · selections {run['selected_sha256'][:12]}"
                         f" vs measured {run['measured_selected_sha256'][:12]}")
        selection = _selection(a, detail.get("selection"))
        lines += _ranked(a.get("entries") or [], "operations" if current else "legacy entries", top, selection)
        lines += _ranked(a.get("kernels") or [], "kernels", top, selection)
    return lines
