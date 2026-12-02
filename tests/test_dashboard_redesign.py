"""2026-12-02 dashboard redesign: the plain-language headline and story, the
budget meter, the glitch scenario (repairs and repeated reads) and the
Results view's read-only loader."""
import json

import pytest

pytest.importorskip("langgraph")

from atf import Registry  # noqa: E402
from atf.dashboard import data, ui  # noqa: E402
from atf.dashboard.scenarios import BY_KEY, build_agent  # noqa: E402
from atf.dashboard.state import Numbers, build_view, headline  # noqa: E402


def go_on(rep):
    return next(o for o in rep.options if o.kind == "continue")


def run(tmp_path, key, budget=None):
    events = []
    sc = BY_KEY[key]
    agent = build_agent(sc, Registry(tmp_path / "r.db"), go_on, events.append, tmp_path / "s.json")
    r = agent.run(sc.task, budget or sc.budget, "sim:demo")
    return r, build_view(events)


def test_glitch_scenario_shows_both_fixes(tmp_path):
    r, v = run(tmp_path, "glitch")
    assert r.outcome == "completed" and (r.tool_repairs, r.repeat_reads) == (1, 1)
    assert (v.repairs, v.repeat_reads) == (1, 1)
    notes = {s.tool: s.notes for s in v.steps}
    assert notes == {"file_reader": ["re-read skipped"], "calculator": ["model glitch repaired"]}
    assert sum("repaired" in c["note"] for c in v.calls) == 1
    assert any("again" in line for line in v.story) and any("malformed" in line for line in v.story)
    assert v.story[-1] == "Wrote the final answer. Done."


def test_other_scenarios_are_unchanged_by_the_note(tmp_path):
    r, v = run(tmp_path, "retry")          # its fake file_reader has no dedupe
    assert r.repeat_reads == 0 and v.repeat_reads == 0


def test_headline_follows_the_run(tmp_path):
    _, v = run(tmp_path, "glitch")
    assert headline(v).startswith(f"Finished with {v.numbers.spent:,} of 5,500 tokens")
    _, v = run(tmp_path, "hardcap")
    assert v.outcome == "stopped_hard_cap" and "blocked it" in headline(v)
    assert "blocked" in v.story[-1].lower()


def test_headline_before_and_during():
    from atf.dashboard.state import View
    assert headline(View()) == "The agent is planning…"
    v = View(numbers=Numbers(1200, 3000, 4000, 40000, 5500, False, [], "", "continue"), budget=5500)
    assert headline(v) == ("Running: 1,200 of 5,500 tokens spent. Expected total about 3,000, "
                           "at most 4,000 in 9 runs out of 10.")


def test_meter_places_every_mark_and_notes_an_offscale_ceiling():
    n = Numbers(2923, 3199, 4212, 41580, 5500, False, [], "", "continue")
    h = ui.meter(n)
    for v in ("2,923", "3,199", "4,212", "5,500"):
        assert f"<b>{v}</b>" in h
    assert "41,580 tokens, is off this scale" in h and "atf-mark ceiling" not in h
    on = ui.meter(Numbers(100, 200, 300, 400, 500, False, [], "", "continue"))
    assert "atf-mark ceiling" in on and "off this scale" not in on


def test_meter_labels_never_share_a_row_when_close():
    h = ui.meter(Numbers(5000, 5050, 5100, 5150, 5200, False, [], "", "continue"))
    import re
    tops = re.findall(r"top:([\d.]+)rem", h)
    assert len(set(tops)) == 3                  # five close labels spread over three rows


def test_story_and_figures_escape_text():
    assert "&lt;b&gt;" in ui.story(["<b>x</b>"])
    f = ui.figures(Numbers(1, 2, 3, 4, 5, False, [], "", "continue"), "Actual")
    assert "Actual" in f and "tokens used, exactly" in f


def test_results_reads_without_writing(tmp_path):
    from atf.batch import append_ledger
    db = tmp_path / "atf.db"
    reg = Registry(db)
    reg.close()
    ledger = tmp_path / "ledger.jsonl"
    entry = {"event": "run", "variant": "file_qa-001", "task_type": "file_qa", "outcome": "completed", "spent": 900,
             "budget": 20000, "expected": 1000, "high": 1500, "ceiling": 9000,
             "high_is_fallback": False, "clean": True, "run_id": "r1", "margin_violations": 0,
             "tool_repairs": 2, "plan_repairs": 1, "repeat_reads": 3, "label": "file_qa"}
    append_ledger(ledger, entry)
    before = db.read_bytes()
    res = data.results(db, ledger, tmp_path / "none.jsonl")
    assert db.read_bytes() == before
    assert res.guarantees.runs == 1 and res.guarantees.over_budget == []
    assert (res.tool_repairs, res.plan_repairs, res.repeat_reads) == (2, 1, 3)
    assert res.runaways == []
    assert data.results(tmp_path / "missing.db", ledger) is None
    json.dumps(res.recalibrating)
