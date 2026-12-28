"""First-run problems of live mode (found 2026-12-28 on a second computer):
key handling, plain error messages, waits, and paths. Offline: no API calls."""
import json
import re
import sqlite3
from pathlib import Path

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("streamlit")

from fakes import FakeProvider  # noqa: E402

from atf import Caps, Registry  # noqa: E402
from atf import groq_setup as gs  # noqa: E402
from atf.dashboard import data  # noqa: E402
from atf.dashboard.runner import live_work, start  # noqa: E402
from atf.dashboard.state import build_view  # noqa: E402
from atf.demo_tools import demo_tools  # noqa: E402
from atf.fake_llm import make_fake_tool  # noqa: E402
from atf.langgraph_adapter import Event, FirewalledAgent, ProviderAccessError  # noqa: E402
from atf.ratelimit import RateLimiter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
KEY = "gsk_test_not_a_real_key"


class StatusError(Exception):
    def __init__(self, status, text="refused"):
        super().__init__(text)
        self.status_code = status


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv(gs.ENV_VAR, raising=False)


# ---- the key ---------------------------------------------------------------
def test_key_added_after_a_failed_run_is_found_without_restart(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=\n")
    assert gs.find_key(env) is None
    env.write_text(f"GROQ_API_KEY={KEY}\n")
    assert gs.find_key(env) == KEY


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_env_file_saved_by_windows_editors(tmp_path, encoding):
    env = tmp_path / ".env"
    env.write_text(f'GROQ_API_KEY = "{KEY}"\n', encoding=encoding)
    assert gs.find_key(env) == KEY


def test_blank_environment_variable_counts_as_missing(monkeypatch, tmp_path):
    monkeypatch.setenv(gs.ENV_VAR, "  ")
    assert gs.find_key(tmp_path / "none") is None
    with pytest.raises(SystemExit, match="No Groq key"):
        gs.load_key(tmp_path / "none")


def test_wrong_kinds_of_key_are_named():
    assert "No Groq key" in gs.key_problem("")
    assert "xAI" in gs.key_problem("xai-abc")
    assert "gsk_" in gs.key_problem("your_key_here")
    assert gs.key_problem(KEY) is None


# ---- errors ----------------------------------------------------------------
@pytest.mark.parametrize("status,words", [(401, "rejected the key"), (403, "VPN"),
                                          (404, "does not offer"), (429, "free limit")])
def test_errors_are_explained(status, words):
    assert words in gs.explain(StatusError(status))


def test_explain_finds_the_cause_and_keeps_unknown_errors():
    try:
        try:
            raise StatusError(401)
        except StatusError as e:
            raise ProviderAccessError("x") from e
    except ProviderAccessError as e:
        assert "rejected the key" in gs.explain(e)
    assert gs.explain(ValueError("boom")) == "ValueError: boom"


def _agent(tmp_path, factory, on_event=None):
    return FirewalledAgent(Registry(tmp_path / "r.db"), [make_fake_tool("file_reader", "path", 100)],
                           Caps(), llm_factory=factory, s_cache_path=tmp_path / "s.json",
                           sleep=lambda s: None, on_event=on_event)


def _failing_after_setup(tmp_path, error, on_event=None):
    p = FakeProvider([], auto_plan=lambda task: ["file_reader"])
    agent = _agent(tmp_path, p.factory, on_event)
    calls = []

    class Broken:
        def invoke(self, msgs):
            calls.append(1)
            raise error

    agent._planner = lambda max_tokens: Broken()
    return agent, calls


@pytest.mark.parametrize("status", [401, 403, 404])
def test_refused_key_ends_the_run_at_once_and_charges_nothing(tmp_path, status):
    agent, calls = _failing_after_setup(tmp_path, StatusError(status))
    with pytest.raises(ProviderAccessError):
        agent.run("Read sales.csv", 20_000, "file_qa")
    assert len(calls) == 1


def test_other_rejections_are_still_charged_and_now_say_why(tmp_path):
    class APIConnectionError(Exception):
        pass

    events = []
    agent, calls = _failing_after_setup(tmp_path, APIConnectionError("x"), events.append)
    r = agent.run("Read sales.csv", 20_000, "file_qa")
    assert r.outcome == "planning_failed" and len(calls) == 2
    assert r.spent == sum(c.est_input + c.max_output for c in r.calls)      # worst case, as before
    assert "Could not reach" in build_view(events).problem


# ---- waits, limits, cache ----------------------------------------------------
def test_waits_are_shown_then_cleared():
    view = build_view([Event("wait", {"seconds": 42})])
    assert view.waiting == 42 and view.running
    assert build_view([Event("wait", {"seconds": 42}), Event("error", {"message": "x"})]).waiting is None


def test_live_run_reports_pacing_waits(tmp_path, monkeypatch):
    from atf.dashboard import runner
    monkeypatch.setattr(runner.RunHandle, "wait", lambda self, s: None)
    limiter = RateLimiter()
    p = FakeProvider([], auto_plan=lambda task: ["file_reader"])
    db = data.snapshot(data.TEAM_DB, tmp_path)
    h = start(live_work(db, "Read sales.csv", "file_qa", 200_000, limiter, tmp_path / "s.json",
                        llm_factory=p.factory, tools=[make_fake_tool("file_reader", "path", 100)]))
    assert h.done.wait(30)
    limiter.sleep(30)
    h.poll()
    assert any(e.kind == "wait" and e.data["seconds"] == 30 for e in h.events)


def test_pacing_stays_inside_groqs_free_limits():
    lim = RateLimiter()
    assert lim.request_limit <= 10 and lim.daily_requests <= 100


def test_shipped_measurements_cover_the_demo_tools(tmp_path):
    """A first live run must not need any measuring request."""
    def no_calls(max_tokens):
        raise AssertionError("a measurement was missing from seeds/s_cache.json")

    cache = gs.seed_cache(tmp_path / "s.json")
    agent = FirewalledAgent(Registry(tmp_path / "r.db"), demo_tools(), Caps(),
                            llm_factory=no_calls, s_cache_path=cache)
    assert agent.S_exec > 0


def test_seed_cache_never_replaces_local_measurements(tmp_path):
    mine = tmp_path / "s.json"
    mine.write_text('{"a": 1}')
    gs.seed_cache(mine)
    assert json.loads(mine.read_text()) == {"a": 1}


# ---- other computers ---------------------------------------------------------
def test_folder_names_with_url_characters(tmp_path):
    folder = tmp_path / "my #1 folder 100%"
    folder.mkdir()
    db = folder / "x.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE t (n)")
    assert data.connect_ro(db).execute("SELECT count(*) FROM t").fetchone() == (0,)
    assert [p.name for p in tmp_path.iterdir()] == [folder.name]       # no stray file


def test_text_files_are_opened_with_an_encoding():
    """Windows defaults to cp1252, which garbles or rejects UTF-8 text."""
    bad = [f"{f.relative_to(ROOT)}: {line.strip()}"
           for d in ("atf", "dashboard") for f in (ROOT / d).rglob("*.py")
           for line in f.read_text(encoding="utf-8").splitlines()
           if re.search(r"\.read_text\(\)|\.write_text\((?!.*encoding)", line)]
    assert not bad


# ---- the page ------------------------------------------------------------------
def test_live_page_asks_for_a_key_and_unlocks_run(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(gs, "find_key", lambda env=None: None)
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Live (Groq)").run()
    assert not at.exception
    run = lambda: next(b for b in at.button if b.label == "Run")
    assert run().disabled and any("free Groq key" in i.value for i in at.info)
    at.sidebar.text_input[0].set_value("xai-abc").run()
    assert run().disabled and any("xAI" in e.value for e in at.error)
    at.sidebar.text_input[0].set_value(KEY).run()
    assert not at.exception and not run().disabled
