"""Live runaway runner (atf/runaway.py) on the fake provider: it never writes
the source database, logs steps and calls per run, resumes, and the report
summarises it."""
import json

import pytest

pytest.importorskip("langgraph")

from fakes import FakeProvider  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from atf import Caps, Registry  # noqa: E402
from atf.batch import read_ledger  # noqa: E402
from atf.evaluation import render, runaway_summary  # noqa: E402
from atf.langgraph_adapter import FirewalledAgent  # noqa: E402
from atf.runaway import (SCENARIOS, Scenario, run_runaways, variant_id,  # noqa: E402
                         worst_case_tokens)


@tool
def web_search(query: str) -> str:
    """Search."""
    return "result " * 400          # far more than a usual search


@tool
def calculator(expression: str) -> str:
    """Calculate."""
    return "42"


def plan_for(task):
    return ["web_search"] * 5 + ["calculator"] if "average" in task else ["web_search", "calculator"]


TINY = (Scenario("fanout", "t", 3_000, ("Find the average of five cities.",)),
        Scenario("tight", "t", 60_000, ("Find the ratio of two cities.", "Another ratio.")))


def make_agent(tmp_path, reg):
    p = FakeProvider([], auto_plan=plan_for)
    return FirewalledAgent(reg, [web_search, calculator], Caps(), llm_factory=p.factory,
                           s_cache_path=tmp_path / "s.json", sleep=lambda s: None)


@pytest.fixture
def source(tmp_path):
    db = tmp_path / "source.db"
    reg = Registry(db)
    for _ in range(6):
        reg.add_sample("web_search", "tool_output_tokens", 50)
        reg.add_sample("web_search", "llm_output_tokens", 20)
        reg.add_sample("web_search", "calls_per_step", 2)
    reg.close()
    return db


def test_runs_never_write_the_source_and_log_each_run(tmp_path, source):
    before = source.read_bytes()
    agent = make_agent(tmp_path, Registry(tmp_path / "agent.db"))
    ledger = tmp_path / "runaway.jsonl"
    result = run_runaways(agent, source, ledger, scenarios=TINY, log=lambda s: None)
    assert source.read_bytes() == before
    assert result.runs == 3
    entries = read_ledger(ledger)
    assert [e["variant"] for e in entries] == ["runaway:fanout-00", "runaway:tight-00", "runaway:tight-01"]
    for e in entries:
        assert e["spent"] <= e["budget"]
        assert e["label"] == "runaway:" + e["scenario"]
        assert e["call_log"] and e["call_log"][0]["kind"] == "plan"
        assert sum((c["input"] or 0) + (c["output"] or 0) for c in e["call_log"]) <= e["spent"]
    fan = entries[0]
    assert fan["first_warning"]["at"] == "plan"            # six steps on 3,000: High is over budget
    assert fan["first_warning"]["spent"] < fan["budget"]
    assert fan["outcome"] == "stopped_hard_cap"            # it continued until the cap
    assert entries[1]["first_warning"] is None and entries[1]["outcome"] == "completed"
    assert entries[1]["steps"] and entries[1]["steps"][0]["tool"] == "web_search"


def test_every_run_is_priced_from_the_same_snapshot(tmp_path, source):
    agent = make_agent(tmp_path, Registry(tmp_path / "agent.db"))
    ledger = tmp_path / "runaway.jsonl"
    same = (Scenario("tight", "t", 60_000, ("Find the ratio of two cities.",) * 2),)
    run_runaways(agent, source, ledger, scenarios=same, log=lambda s: None)
    a, b = read_ledger(ledger)
    assert a["expected"] == b["expected"]       # run 1's samples never reached run 2


def test_resumes_and_respects_the_token_budget(tmp_path, source):
    agent = make_agent(tmp_path, Registry(tmp_path / "agent.db"))
    ledger = tmp_path / "runaway.jsonl"
    assert run_runaways(agent, source, ledger, scenarios=TINY, max_runs=1, log=lambda s: None).runs == 1
    assert run_runaways(agent, source, ledger, scenarios=TINY, log=lambda s: None).runs == 2
    assert run_runaways(agent, source, ledger, scenarios=TINY, log=lambda s: None).runs == 0

    class Low:
        def tokens_left(self):
            return 10_000
    other = tmp_path / "other.jsonl"
    r = run_runaways(agent, source, other, scenarios=TINY, limiter=Low(), log=lambda s: None)
    assert r.runs == 1 and "daily token budget" in r.stopped_by     # 60,000 does not fit


def test_summary_and_report(tmp_path, source):
    agent = make_agent(tmp_path, Registry(tmp_path / "agent.db"))
    ledger = tmp_path / "runaway.jsonl"
    run_runaways(agent, source, ledger, scenarios=TINY, log=lambda s: None)
    entries = read_ledger(ledger)
    s = {r.scenario: r for r in runaway_summary(entries)}
    assert (s["fanout"].runs, s["fanout"].warned, s["fanout"].warned_at_plan, s["fanout"].over_budget) == (1, 1, 1, 0)
    assert s["tight"].warned == 0 and s["tight"].outcomes == {"completed": 2}
    text = render([], {}, {}, "now", entries)
    assert "### Live runaway runs" in text and "| fanout | 3,000 | 1 | 1 | 1 |" in text
    assert "Not run yet" in render([], {}, {}, "now", [])


def test_the_real_plan():
    assert [s.key for s in SCENARIOS] == ["oversized", "fanout", "tight"]
    assert sum(len(s.tasks) for s in SCENARIOS) == 15
    assert worst_case_tokens() == 165_000 <= 180_000            # fits one day's paced budget
    assert len({variant_id(s, i) for s in SCENARIOS for i in range(len(s.tasks))}) == 15
    assert all("server.log" in t for t in SCENARIOS[0].tasks)
    json.dumps([s.__dict__ for s in SCENARIOS])
