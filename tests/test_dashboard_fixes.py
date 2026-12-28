"""Dashboard fixes of 2026-12-28: one click answers one pause, live runs can be
stopped, and pacing survives a new limiter. Offline: no API calls."""
import time
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("streamlit")

from atf.dashboard import data, runner  # noqa: E402
from atf.dashboard.runner import offline_work, start  # noqa: E402
from atf.dashboard.scenarios import BY_KEY  # noqa: E402
from atf.dashboard.state import headline  # noqa: E402
from atf.ratelimit import RateLimiter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def until(cond, timeout=20):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def paused(h):
    h.poll()
    return h.awaiting_answer


def option(h, kind):
    return next(o for o in h.view().pause.options if o.kind == kind)


@pytest.fixture
def run(tmp_path):
    db = data.snapshot(data.DEMO_DB, tmp_path)
    return start(offline_work(db, BY_KEY["fanout"], tmp_path / "s.json"))


def test_an_answered_pause_disappears_before_the_run_confirms_it(run):
    until(lambda: paused(run))
    assert run.view().pause is not None
    run.answer(option(run, "continue"))        # no poll: the page redraws right away
    assert run.view().pause is None and not run.awaiting_answer
    run.cancel()


def test_a_second_click_never_answers_the_next_pause(run):
    until(lambda: paused(run))
    go = option(run, "continue")
    run.answer(go)
    run.answer(go)                             # double click
    until(lambda: paused(run))                 # the next pause still waits for the user
    time.sleep(0.2)
    run.poll()
    assert run.awaiting_answer and len(run.view().choices) == 1
    run.answer(option(run, "stop"))
    until(run.done.is_set)
    run.poll()
    assert run.view().outcome == "stopped"


def test_cancel_ends_a_moving_run(tmp_path):
    db = data.snapshot(data.DEMO_DB, tmp_path)
    h = runner.RunHandle()
    h.cancel()                                 # before the first call
    work = offline_work(db, BY_KEY["normal"], tmp_path / "s.json")
    with pytest.raises(runner.RunCancelled):
        work(h)


def test_cancel_during_a_rate_limit_wait_is_immediate():
    h = start(lambda h: h.wait(60))
    t = time.time()
    h.cancel()
    until(h.done.is_set)
    h.poll()
    assert time.time() - t < 5 and h.view().outcome == "stopped" and h.view().error is None
    assert headline(h.view()) == "Stopped before the plan was ready."


def test_an_abandoned_pause_stops_by_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "PAUSE_TIMEOUT", 0.1)
    h = start(offline_work(data.snapshot(data.DEMO_DB, tmp_path), BY_KEY["fanout"], tmp_path / "s.json"))
    until(h.done.is_set)
    assert h.result.outcome == "stopped"


def test_a_new_limiter_remembers_the_last_minute(tmp_path):
    state, now = tmp_path / "q.json", [1000.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s
    make = lambda: RateLimiter(state_path=state, clock=lambda: now[0], sleep=sleep)
    first = make()
    first.settle(first.acquire(7_000), 7_000)
    make().acquire(3_000)                      # does not fit in the same minute
    assert slept and 59 < sum(slept) < 62


def test_page_answers_a_pause_with_one_click_and_keeps_dollar_signs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30)
    at.run()
    at.selectbox[0].select("fanout").run()
    next(b for b in at.button if b.label == "Run").click().run()
    until(lambda: paused(at.session_state["handle"]))
    at.run()
    go = [b for b in at.button if b.label.startswith("Continue as planned")]
    assert go and "never more than 5,500" in go[0].label
    go[0].click().run()
    assert not at.exception
    until(lambda: paused(at.session_state["handle"]))
    assert len(at.session_state["handle"].view().choices) == 1
    at.session_state["handle"].cancel()


def test_dollar_amounts_are_not_read_as_maths():
    src = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    body = src[src.index("def plain("):src.index("def kind_name(")]
    ns = {}
    exec("import re\n" + body, ns)
    assert ns["plain"]("$5 and $10") == r"\$5 and \$10"
    assert ns["plain"]("run `echo $HOME`") == "run `echo $HOME`"
    assert ns["plain"]("![x](http://a/b.png)") == "[x](http://a/b.png)"


def test_an_unfinished_simulated_run_is_never_called_real(run, tmp_path):
    until(lambda: paused(run))
    db = next(tmp_path.glob("atf_demo-session-*.db"))
    rows = [r for r in data.run_history(db) if r["task_type"].startswith("sim:")]
    assert rows and all(r["data"] == "synthetic (scenario)" for r in rows)
    run.cancel()


def test_close_meter_labels_each_get_their_own_row():
    import re

    from atf.dashboard import ui
    from atf.dashboard.state import Numbers
    html = ui.meter(Numbers(612, 654, 670, 1_091, 20_000, False, [], "", "continue"))
    tops = re.findall(r'class="atf-label[^>]*top:([\d.]+)rem', html)
    close = tops[:4]                           # spent, typical, 9 in 10, worst case
    assert len(set(close)) == 4
