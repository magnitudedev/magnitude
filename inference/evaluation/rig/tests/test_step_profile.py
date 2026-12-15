"""Step reporting, including recipes for inspecting old runs without touching a host."""

import json

import pytest

from magnitude_rig import cli, step_profile
from magnitude_rig.instruments import step


def trace():
    def span(phase, start, length, thread=1):
        return dict(phase=phase, start_ns=start * 1000000, elapsed_ns=length * 1000000,
                    thread=thread, clipped=False)
    return {
        "wall_ns": 10000000,
        "spans": [span("plan", 0, 10), span("compile", 1, 5), span("sync_wait", 1, 5, 2),
                  span("rebind", 6, 3), span("encode", 6, 3)],
        "events": [{"cache": "row_plan", "outcome": "miss", "reason": "changed state geometry"}],
    }


def profile(experiment):
    receipt = {"objective": "feasible_step_experiment", "programs": [{"id": 2, "choices": [{"decision": 4}]}],
               "decisions": [{"id": 4, "ranking": "unresolved"}], "steps": [{"calls": [2]}], "opening": 1}
    work = dict.fromkeys(step_profile.WORK)
    work.update(accessed_bytes=20_000_000, achieved_gb_s=10.0,
                work_gaps=["no certified service envelope"])
    row = dict(entry="slow", status="timed", timed_per_step=1, active_per_step=1,
               launches_per_step=1, rank=1, share=1, device_ms_per_step=2, **work)
    idle = dict(row, entry="unused", status="inactive", timed_per_step=0, active_per_step=0,
                device_ms_per_step=None, rank=None, share=0)
    entries = [idle, row]
    graphs = {"recorded": 2, "updated": 0, "replayed": 4, "units": 1, "launches": 23}
    cells = []
    for phase, scope in (("prefill", "separate_prefill"), ("decode", "replayed_decode_prefix")):
        a = dict(scope=scope, steps=1, graph_replays_per_step=0, status="timed", entries=list(entries), comparison={"status": "different", "reasons": ["geometry changed"]},
                 kernels=[dict(e, launch=3, program=2, artifact="artifact") for e in entries])
        d = dict(host=[trace()], attribution=a, median_ms=10, selection="optimized")
        if phase == "prefill":
            d.update(samples_ms=[10], cold_host=trace(), graphs=graphs, rows=8)
        else:
            a["replay"] = [dict(first_step=0, steps=1, warm=0, selected_sha256="a" * 64,
                                measured_selected_sha256="a" * 64, comparison=a["comparison"])]
            d.update(steps=[{}, {"interval_ms": 10}], warm_host=[], warm_steps=0, selected_sha256="b"*64,
                     window={"graphs": dict(graphs, units=1)}, tokens_per_step=1)
        if experiment:
            d.update(execution=receipt, selection="feasible_experiment")
            a["execution"] = receipt
        cells.append({"phase": phase, "detail": d})
    load = {"host": trace()}
    return {"experiment": {"cells": cells, "load": load}} if experiment else {"speed": cells, "load": load}


@pytest.mark.parametrize("experiment", [True, False])
def test_measured_profile_is_also_the_offline_profile(tmp_path, monkeypatch, capsys, experiment):
    measured = profile(experiment)
    (tmp_path / "result.json").write_text(json.dumps({"measurements": measured}))
    monkeypatch.setattr(cli, "_collect", lambda *a, **k: pytest.fail("inspection contacted a host"))
    assert cli.main(["inspect", str(tmp_path), "--top", "1"]) == 0
    output = capsys.readouterr().out
    assert output.strip() == "\n".join(step_profile.report(tmp_path.name, measured, 1))
    assert "plan 2.0000" in output and "compile 5.0000" in output and "sync_wait 5.0000" in output
    assert "row_plan miss ×1 · changed state geometry" in output
    assert "replayed 4" in output and "graph replays/unit 0" in output
    assert "different · geometry changed" in output
    assert "slow#3" in output and "1 inactive" in output and "unused" not in output
    assert "achieved 10 / —" in output and "no certified service envelope" in output
    assert ("1 unresolved" in output) == experiment
    assert output.count("feasible unranked" if experiment else "selection provenance unavailable") == 4
    assert "price-authorized" not in output


def test_experiment_archive_does_not_substitute_graph_records_for_replay():
    measured = {"experiment": {"cells": [{"phase": "decode", "detail": {
        "steps": [{}, {}], "median_ms": 7, "window": {"graphs": {"recorded": 1}},
    }}]}}
    result = "\n".join(step_profile.report("archive", measured))
    assert "replayed —" in result and "kernels timing, work and floor unavailable" in result
    assert "host stages and cache reasons unavailable" in result


def test_step_requires_both_attribution_passes_and_fails_on_partial_records():
    args = cli.parser().parse_args(["step", "--backend", "cuda", "--purpose", "p", "--estimate", "2m",
                                    "--model", "qwen3.5-4b:gguf:q4", "--template", "repeat:4k",
                                    "--feasible-experiment", "--attribution", "0"])
    with pytest.raises(SystemExit, match="positive"):
        step.plan(args, None, "alpha")
    args.attribution = 1
    argv = step.time(args)
    assert "--prefill-attribution" in argv and argv[argv.index("--attribution-steps") + 1] == "1"
    measured = profile(False)
    with pytest.raises(ValueError, match="number of attribution"):
        step_profile.validate(measured, 3)
    measured["speed"][0]["detail"]["attribution"]["kernels"] = []
    with pytest.raises(ValueError, match="kernels"):
        step_profile.validate(measured, 1)


@pytest.mark.parametrize(("drop", "message"), [
    (lambda d: d["host"][0]["events"].clear(), "cache decisions"),
    (lambda d: d["host"][0]["spans"].clear(), "phase spans"),
    (lambda d: d["window"]["graphs"].update(launches=0), "primary launch count"),
    (lambda d: d["attribution"]["entries"].clear(), "timed entries"),
])
def test_current_decode_cannot_omit_profiling(drop, message):
    measured = profile(True)
    drop(measured["experiment"]["cells"][1]["detail"])
    with pytest.raises(ValueError, match="decode .*" + message):
        step_profile.validate(measured)


def test_kernel_instrument_retains_physical_launch_identity(tmp_path):
    from argparse import Namespace

    from magnitude_rig.instruments import JobResult, kernel

    measured = profile(False)
    for cell in measured["speed"]:
        for row in cell["detail"]["attribution"]["kernels"]:
            row["mean_launch_us"] = 2000
    (tmp_path / "result.json").write_text(json.dumps({"measurements": measured}))
    answer = kernel.answer(Namespace(entry="slow"), {"kernel": JobResult(tmp_path, tmp_path / "log", 0)})
    assert answer.ok and len(answer.measures) == 2
    assert all("slow#3 · program 2" in name for name in answer.measures)


def test_decode_repeats_measured_prefixes_with_separate_receipts():
    measured = profile(True)
    a = measured["experiment"]["cells"][1]["detail"]["attribution"]
    receipt = a.pop("execution")
    first = a["replay"][0]
    a.update(steps=3, replay=[
        dict(first, steps=2, selected_sha256="b"*64, measured_selected_sha256="b"*64, execution=receipt),
        dict(first, execution=receipt),
    ])
    assert step_profile.validate(measured, 3)
    text = "\n".join(step_profile.report("test", measured))
    assert "decode replay 2 · 0 warm · first 1 steps" in text
    assert text.count("feasible unranked") == 4
    a["replay"][1]["execution"] = dict(receipt, opening=2)
    with pytest.raises(ValueError, match="mismatched attribution"):
        step_profile.validate(measured, 3)
    a["replay"][0]["first_step"] = 1
    with pytest.raises(ValueError, match="requested decode prefix"):
        step_profile.validate(measured, 3)


def test_step_answer_renders_entry_tables_and_withholds_unverified_measures(tmp_path):
    from magnitude_rig.instruments import JobResult

    # Case 1: comparison == "different" on a current selection record -> renders entry tables,
    # withholds per-entry Measures, and reports fallback/unresolved decisions explicitly.
    measured = profile(False)
    for cell in measured["speed"]:
        cell["detail"]["execution"] = {
            "programs": [{"id": 2, "choices": [{"decision": 4}]}],
            "decisions": [{"id": 4, "ranking": "unresolved"}],
        }
    (tmp_path / "result.json").write_text(json.dumps({"measurements": measured}))
    args = cli.parser().parse_args([
        "step", "--backend", "cuda", "--purpose", "p", "--estimate", "2m",
        "--model", "qwen3.5-4b:gguf:q4", "--template", "repeat:4k", "--attribution", "1",
    ])
    args.template = type("T", (), {"name": "repeat:4k"})()
    ans = step.answer(args, {"step": JobResult(tmp_path, tmp_path / "log", 0)})
    text = "\n".join(ans.lines)
    assert "slow" in text and "different" in text
    assert "1 unresolved" in text
    assert not any(k.endswith("slow") for k in ans.measures)

    def set_comparison(comp):
        for cell in measured["speed"]:
            attr = cell["detail"]["attribution"]
            attr["comparison"] = comp
            for rep in attr.get("replay", []):
                rep["comparison"] = comp

    # Case 2: comparison == "unverified" -> surfaces "unverified" + reasons and
    # withholds per-entry Measures (fail closed).
    set_comparison({"status": "unverified", "reasons": ["no replay digest"]})
    (tmp_path / "result.json").write_text(json.dumps({"measurements": measured}))
    ans_unverified = step.answer(args, {"step": JobResult(tmp_path, tmp_path / "log", 0)})
    text_unverified = "\n".join(ans_unverified.lines)
    assert "unverified" in text_unverified and "no replay digest" in text_unverified
    assert not any(k.endswith("slow") for k in ans_unverified.measures)

    # Case 3: comparison == "matched" -> publishes per-entry Measures.
    set_comparison({"status": "matched", "reasons": []})
    (tmp_path / "result.json").write_text(json.dumps({"measurements": measured}))
    ans_matched = step.answer(args, {"step": JobResult(tmp_path, tmp_path / "log", 0)})
    assert any(k.endswith("slow") for k in ans_matched.measures)
