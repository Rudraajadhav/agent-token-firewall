"""Phase 4 dashboard: reducer, pause handshake, scenarios, database guards,
and a page smoke test. Offline: no API calls."""
import hashlib
import time
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("streamlit")

from fakes import FakeProvider  # noqa: E402

from atf.dashboard import data  # noqa: E402
from atf.dashboard.charts import gauge, gauge_top, spend_chart  # noqa: E402
from atf.dashboard.runner import live_work, offline_work, prepare_demo_data, start  # noqa: E402
from atf.dashboard.scenarios import BY_KEY, SCENARIOS, TASK_TYPE  # noqa: E402
from atf.dashboard.state import build_view  # noqa: E402
from atf.fake_llm import make_fake_tool  # noqa: E402
from atf.langgraph_adapter import Event  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


@pytest.fixture(scope="module", autouse=True)
def originals_untouched():
    """No test in this module may change atf_demo.db or atf.db."""
    before = {p: sha(p) for p in data.PROTECTED}
    yield
    assert {p: sha(p) for p in data.PROTECTED} == before


@pytest.fixture
def demo(tmp_path):
    return data.snapshot(data.DEMO_DB, tmp_path), tmp_path / "s.json"


@pytest.fixture
def prepared(tmp_path):
    db = data.snapshot(data.DEMO_DB, tmp_path)
    cache = tmp_path / "s.json"
    prepare_demo_data(db, cache)
    return db, cache


def run_to_end(work, choose=None, timeout=30):
    """Drive a run like the page does: poll, answer pauses with `choose`."""
    h = start(work)
    deadline = time.time() + timeout
    answered = 0
    while not h.done.is_set() or h.poll():
        h.poll()
        view = build_view(h.events)
        if view.pause is not None and answered < len([e for e in h.events if e.kind == "pause"]):
            answered += 1
            option, budget = choose(view.pause) if choose else (
                next(o for o in view.pause.options if o.kind == "stop"), None)
            h.answer(option, budget)
        assert time.time() < deadline, "run did not finish"
        time.sleep(0.01)
    h.poll()
    return h, build_view(h.events)


def pick(kind, tier=None):
    def choose(report):
        opts = [o for o in report.options if o.kind == kind and (tier is None or o.tier == tier)]
        return opts[0], None
    return choose


# ---- database guards -------------------------------------------------------
def test_snapshot_is_a_separate_copy(tmp_path):
    db = data.snapshot(data.DEMO_DB, tmp_path)
    assert db.parent == tmp_path and not data._is_protected(db)
    with pytest.raises(RuntimeError):
        data.open_session_registry(data.DEMO_DB)
    with pytest.raises(RuntimeError):
        data.open_session_registry(data.TEAM_DB)


def test_snapshot_of_missing_source_is_an_empty_registry(tmp_path):
    db = data.snapshot(tmp_path / "nope.db", tmp_path)
    assert data.run_history(db) == []


def test_team_db_snapshot_is_read_only_and_complete(tmp_path):
    if not data.TEAM_DB.exists():
        pytest.skip("no atf.db")
    db = data.snapshot(data.TEAM_DB, tmp_path)
    with data.connect_ro(data.TEAM_DB) as a, data.connect_ro(db) as b:
        for t in ("samples", "calibration", "runs"):
            assert a.execute(f"SELECT COUNT(*) FROM {t}").fetchone() == \
                b.execute(f"SELECT COUNT(*) FROM {t}").fetchone()


# ---- scenarios -------------------------------------------------------------
def test_without_calibration_every_plan_pauses_on_the_ceiling(demo):
    db, cache = demo
    _, view = run_to_end(offline_work(db, BY_KEY["normal"], cache))
    assert view.first.high_is_fallback and view.first.high == view.first.ceiling
    assert view.outcome == "stopped" and view.choices == ["Stop now"]


def test_prepare_demo_data_calibrates_and_is_marked_synthetic(prepared):
    db, _ = prepared
    cal = data.calibration_count(db, TASK_TYPE)
    assert cal.used >= 9 and cal.synthetic == cal.used
    hist = data.run_history(db)
    assert sum(r["data"] == "synthetic (prepared)" for r in hist) == 10
    counts = {(c["tool"], c["metric"]): c for c in data.sample_counts(db)}
    fr = counts[("file_reader", "tool_output_tokens")]
    if data.DEMO_DB.exists():                               # git-ignored: absent in a fresh clone
        assert any(r["data"] == "real" for r in hist)      # the demo db's own runs
        assert 0 < fr["synthetic"] < fr["samples"]          # real demo samples stay unmarked
    else:
        assert all(r["data"] != "real" for r in hist)
        assert fr["synthetic"] == fr["samples"] > 0


def test_normal_passes_silently_once_calibrated(prepared):
    db, cache = prepared
    _, view = run_to_end(offline_work(db, BY_KEY["normal"], cache))
    assert view.outcome == "completed" and not view.choices
    assert not view.first.high_is_fallback and view.first.high <= view.first.budget
    assert all(r.status == "done" for r in view.steps)
    assert data.run_history(db)[0]["data"] == "synthetic (scenario)"


def test_oversized_pauses_with_reason_and_tier_drops_steps(prepared):
    db, cache = prepared
    h, view = run_to_end(offline_work(db, BY_KEY["oversized"], cache), pick("tier"))
    pause = next(e for e in h.events if e.kind == "pause").data["report"]
    assert "tool output 6,000 tokens, truncated" in pause.reason
    assert "retry" not in pause.reason      # 2 calls is this tool's usual: not a retry
    assert view.outcome == "completed" and view.tier > 0
    assert any(r.status.startswith("dropped (tier") for r in view.steps)


def test_retry_loop_is_named_in_the_reason(prepared):
    db, cache = prepared
    h, view = run_to_end(offline_work(db, BY_KEY["retry"], cache))
    pause = next(e for e in h.events if e.kind == "pause").data["report"]
    assert "3 LLM calls vs usually 2, possible retry" in pause.reason
    assert view.outcome == "stopped"


def test_fanout_pauses_before_step_one(prepared):
    db, cache = prepared
    h, view = run_to_end(offline_work(db, BY_KEY["fanout"], cache))
    first_pause = next(i for i, e in enumerate(h.events) if e.kind == "pause")
    assert not any(e.kind == "step_start" for e in h.events[:first_pause])
    assert view.first.high > view.first.budget


def test_answer_directly_is_one_final_call(prepared):
    db, cache = prepared
    _, view = run_to_end(offline_work(db, BY_KEY["direct"], cache))
    assert view.outcome == "completed" and view.steps == []
    assert [c["kind"] for c in view.calls] == ["plan", "final"]


def test_hard_cap_scenario_stops_under_budget_when_always_continuing(prepared):
    db, cache = prepared
    _, view = run_to_end(offline_work(db, BY_KEY["hardcap"], cache), pick("continue"))
    assert view.outcome == "stopped_hard_cap"
    assert view.spend[-1]["spent"] <= BY_KEY["hardcap"].budget


def test_raise_budget_applies_the_new_budget(prepared):
    db, cache = prepared

    def raise_it(report):
        opt = next(o for o in report.options if o.kind == "raise_budget")
        return opt, report.ceiling_total          # the Ceiling guarantees the run can finish
    h, view = run_to_end(offline_work(db, BY_KEY["oversized"], cache), raise_it)
    assert view.outcome == "completed"
    assert view.budget > BY_KEY["oversized"].budget
    assert view.choices[0].startswith("Raise the budget to ")


def test_every_scenario_finishes(prepared):
    db, cache = prepared
    for s in SCENARIOS:
        _, view = run_to_end(offline_work(db, s, cache), pick("continue"))
        assert view.outcome in {"completed", "stopped_hard_cap"}, s.key
        assert view.error is None


def test_cancel_stops_a_paused_run(demo):
    db, cache = demo
    h = start(offline_work(db, BY_KEY["normal"], cache))
    while not any(e.kind == "pause" for e in h.events):
        h.poll()
        time.sleep(0.01)
    h.cancel()
    h.done.wait(10)
    h.poll()
    assert build_view(h.events).outcome == "stopped"


# ---- live mode (driven by the fake provider: no API calls) -----------------
def test_live_mode_writes_only_to_its_snapshot(tmp_path):
    db = data.snapshot(data.TEAM_DB, tmp_path)
    p = FakeProvider([], auto_plan=lambda task: ["file_reader"])
    tools = [make_fake_tool("file_reader", "path", 100)]
    keep = pick("continue")
    work = live_work(db, "Read sales.csv", "file_qa", 20_000, limiter=None,
                     s_cache=tmp_path / "s.json", llm_factory=p.factory, tools=tools)
    _, view = run_to_end(work, keep)
    assert view.outcome == "completed"
    assert data.run_history(db)[0]["run_id"] == view.run_id


# ---- reducer and charts ----------------------------------------------------
def test_spent_is_live_between_checkpoints(prepared):
    db, cache = prepared
    h, view = run_to_end(offline_work(db, BY_KEY["normal"], cache))
    assert view.numbers.spent == view.spend[-1]["spent"]
    assert view.first.spent < view.numbers.spent           # first stays the upfront snapshot


def test_error_event_is_shown():
    view = build_view([Event("error", {"message": "boom"})])
    assert view.error == "boom" and not view.running


def test_charts_build_and_clip_off_scale_values(prepared):
    db, cache = prepared
    _, view = run_to_end(offline_work(db, BY_KEY["fanout"], cache))
    spec = spend_chart(view).to_dict()
    assert spec["layer"]
    assert view.first.ceiling > gauge_top(view.first)         # Ceiling noted, not drawn
    gauge(view, "dark").to_dict()


# ---- page smoke test -------------------------------------------------------
def test_page_renders_simulated_label_and_runs(tmp_path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Simulated scenario" in i.value for i in at.info)
    at.button[0].click().run()                               # Run (Normal scenario)
    for _ in range(100):
        h = at.session_state["handle"]
        if h.done.is_set() or any(e.kind == "pause" for e in h.events + list(h._inbox.queue)):
            break
        time.sleep(0.05)
    at.run()
    assert not at.exception
    assert any("atf-meter" in m.value for m in at.markdown)      # the budget meter
    h = at.session_state["handle"]
    h.cancel()
    h.done.wait(10)


def test_finished_run_compares_actual_with_the_upfront_prediction(prepared):
    db, cache = prepared
    _, view = run_to_end(offline_work(db, BY_KEY["oversized"], cache))   # paused, then stopped
    final = view.final_numbers()
    assert view.actual == view.spend[-1]["spent"] == final.spent
    assert (final.expected, final.high, final.ceiling) == \
        (view.first.expected, view.first.high, view.first.ceiling)
    assert view.numbers.high == view.numbers.spent         # the stop report collapses to Spent ...
    assert final.high > final.spent                        # ... the strip does not
    gauge(view, "light", final).to_dict()


def test_running_view_has_no_actual():
    assert build_view([]).actual is None and build_view([]).final_numbers() is None


# ---- wording ---------------------------------------------------------------
from atf.dashboard.charts import has_clipped  # noqa: E402
from atf.dashboard.state import outcome_caption  # noqa: E402


def test_captions_match_how_the_run_ended(prepared):
    db, cache = prepared
    cases = {
        "normal": (None, "Finished: "),
        "oversized": (pick("tier"), "Finished after switching to Tier 3: "),
        "retry": (None, "Stopped at your choice at "),                  # default answer: stop
        "hardcap": (pick("continue"), "Stopped by the hard cap at "),
    }
    for key, (choose, start_text) in cases.items():
        _, view = run_to_end(offline_work(db, BY_KEY[key], cache), choose)
        text = outcome_caption(view, view.final_numbers())
        assert text.startswith(start_text), (key, text)
        assert f"{view.actual:,}" in text


def test_reasons_use_thousands_separators(prepared):
    db, cache = prepared
    h, _ = run_to_end(offline_work(db, BY_KEY["retry"], cache))
    reason = next(e for e in h.events if e.kind == "pause").data["report"].reason
    used = int(reason.split("used ")[1].split(" tokens")[0].replace(",", ""))
    assert used >= 1000 and f"used {used:,} tokens" in reason      # 1,878, not 1878


def test_triangle_note_only_when_something_is_off_scale(prepared):
    db, cache = prepared
    _, normal = run_to_end(offline_work(db, BY_KEY["normal"], cache))
    _, fanout = run_to_end(offline_work(db, BY_KEY["fanout"], cache))
    assert not has_clipped(normal) and has_clipped(fanout)


def test_no_step_is_left_running_or_pending_after_the_end(prepared):
    db, cache = prepared
    _, cap = run_to_end(offline_work(db, BY_KEY["hardcap"], cache), pick("continue"))
    assert [r.status for r in cap.steps] == ["cut off by the hard cap", "not run"]
    assert outcome_caption(cap, cap.final_numbers()).endswith(
        f"The upfront High was {cap.first.high:,}.")
    _, stop = run_to_end(offline_work(db, BY_KEY["retry"], cache))
    assert [r.status for r in stop.steps] == ["done", "not run"]
