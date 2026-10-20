"""LangGraph adapter, tested offline with a scripted fake chat model."""
import json
import random

import pytest

pytest.importorskip("langgraph")

from fakes import FIXED, PER_MESSAGE, FakeBadRequest, FakeProvider, FakeRateLimit  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402

from atf import Caps, PlanStep, Registry  # noqa: E402
from atf.demo_tools import calculator, make_file_reader, web_search  # noqa: E402
from atf.langgraph_adapter import (CALL_OVERHEAD_SAFETY, DESC_LIMIT,  # noqa: E402
                                   MSG_OVERHEAD_SAFETY, FirewalledAgent, InputCounter,
                                   count_text, margin)

CAPS = Caps(max_output_tokens=100, max_calls_per_step=3, tool_output_limit=60,
            final_max_output_tokens=120, plan_max_output_tokens=200)
# ---- helpers ---------------------------------------------------------------
@tool
def big(query: str) -> str:
    """Return a huge output."""
    return "noise " * 5000


@tool
def small(query: str) -> str:
    """Return a short output."""
    return "result for " + query


@pytest.fixture
def reg(tmp_path):
    r = Registry(tmp_path / "t.db")
    yield r
    r.close()


def make(reg, tmp_path, script, tools=(small, big), caps=CAPS, **kw):
    p = FakeProvider(script)
    sleeps = []
    agent = FirewalledAgent(reg, list(tools), caps, llm_factory=p.factory,
                            s_cache_path=tmp_path / "s.json", sleep=sleeps.append, **kw)
    return agent, p, sleeps


def real_spent(p):
    return sum(i + o for _, _, i, o in p.log)


# ---- tests -----------------------------------------------------------------
def test_normal_run_accounts_every_call(reg, tmp_path):
    script = [("plan", [("small", "look up a", True), ("small", "look up b", True)]),
              ("tool", "small", {"query": "a"}, 30), ("text", "found a", 10),
              ("tool", "small", {"query": "b"}, 30), ("text", "found b", 10),
              ("text", "The answer.", 50)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Find a and b.", budget=50_000, task_type="t")
    assert r.outcome == "completed" and r.answer == "The answer."
    assert r.spent == real_spent(p)                       # provider usage is the truth
    assert r.firewall.planning_spent == p.log[0][2] + p.log[0][3]
    assert [c.kind for c in r.calls] == ["plan"] + ["step"] * 4 + ["final"]
    assert all(c.real_input <= c.est_input for c in r.calls)   # estimate never low
    assert not r.margin_violations
    caps_by_kind = {"plan": 200, "step": 100, "final": 120}
    assert all(mt == caps_by_kind[k] for k, mt, _, _ in p.log)
    assert reg.stats("small") is not None                 # registry fed after the run
    assert not p.script


def test_s_is_measured_once_and_cached(reg, tmp_path):
    _, p1, _ = make(reg, tmp_path, [])
    assert p1.probes > 2          # S (executor, planner) + overhead probes
    _, p2, _ = make(reg, tmp_path, [])
    assert p2.probes == 0


def test_s_matches_provider_overhead(reg, tmp_path):
    agent, p, _ = make(reg, tmp_path, [])
    msgs_overhead = FIXED + 2 * PER_MESSAGE
    from atf.langgraph_adapter import EXECUTOR_SYSTEM
    schemas = sum(count_text(json.dumps(convert_to_openai_tool(t))) for t in (small, big))
    assert agent.S_exec == msgs_overhead + count_text(EXECUTOR_SYSTEM) + schemas


def test_calls_per_step_cap_and_no_dangling_tool_call(reg, tmp_path):
    caps = Caps(max_output_tokens=100, max_calls_per_step=2, tool_output_limit=60,
                final_max_output_tokens=120, plan_max_output_tokens=200)
    script = [("plan", [("small", "keep searching", True)]),
              ("tool", "small", {"query": "1"}, 20), ("tool", "small", {"query": "2"}, 20),
              ("text", "Final.", 20)]          # a third step call would consume this
    agent, p, _ = make(reg, tmp_path, script, caps=caps)
    r = agent.run("Search forever.", budget=50_000, task_type="t")
    assert r.outcome == "completed" and r.answer == "Final."
    assert sum(c.kind == "step" for c in r.calls) == 2
    assert r.firewall.observations[0].calls == 2


def test_tool_output_is_truncated_and_raw_size_logged(reg, tmp_path):
    script = [("plan", [("big", "fetch", True)]), ("tool", "big", {"query": "x"}, 20),
              ("text", "done", 10), ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Fetch the big thing.", budget=50_000, task_type="t")
    obs = r.firewall.observations[0]
    assert obs.raw_tool_output_tokens >= 5000
    # second step call's input grew by at most the limit (+ the AI message and overheads)
    first, second = p.log[1][2], p.log[2][2]
    assert second - first <= CAPS.tool_output_limit + 2 * PER_MESSAGE + 20 + 10


def test_only_the_first_of_parallel_tool_calls_is_kept(reg, tmp_path):
    script = [("plan", [("big", "fetch", True)]),
              ("tools", [("big", {"query": "a"}), ("big", {"query": "b"})], 20),
              ("text", "done", 10), ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Fetch two things.", budget=50_000, task_type="t")
    assert r.outcome == "completed"
    assert 5000 <= r.firewall.observations[0].raw_tool_output_tokens < 10_000
    growth = p.log[2][2] - p.log[1][2]
    assert growth <= CAPS.tool_output_limit + 2 * PER_MESSAGE + 20 + 10


def test_wrong_tool_is_not_executed(reg, tmp_path):
    script = [("plan", [("small", "look", True)]), ("tool", "big", {"query": "x"}, 20),
              ("text", "ok", 10), ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Look.", budget=50_000, task_type="t")
    assert r.firewall.observations[0].raw_tool_output_tokens < 50  # only the stub message


def test_empty_plan_answers_directly(reg, tmp_path):
    agent, p, _ = make(reg, tmp_path, [("plan", []), ("text", "Haiku.", 30)])
    r = agent.run("Write a haiku.", budget=50_000, task_type="t")
    assert r.outcome == "completed" and r.answer == "Haiku."
    assert [c.kind for c in r.calls] == ["plan", "final"]


def test_rejected_call_is_charged_at_worst_case(reg, tmp_path):
    script = [("plan", [("small", "look", True)]), FakeBadRequest("tool_use_failed"),
              ("text", "ok", 10), ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Look.", budget=50_000, task_type="t")
    rejected = [c for c in r.calls if c.error]
    assert len(rejected) == 1 and rejected[0].real_input is None
    assert r.spent == real_spent(p) + rejected[0].est_input + CAPS.max_output_tokens
    assert r.firewall.observations[0].calls == 2              # it used a call slot
    assert r.outcome == "completed"


def test_rate_limit_is_retried_and_not_charged(reg, tmp_path):
    script = [("plan", [("small", "look", True)]), FakeRateLimit("429"),
              ("text", "ok", 10), ("text", "Answer.", 10)]
    agent, p, sleeps = make(reg, tmp_path, script)
    r = agent.run("Look.", budget=50_000, task_type="t")
    assert sleeps == [5]
    assert r.spent == real_spent(p)
    assert not any(c.error for c in r.calls)


def test_replan_goes_through_firewall(reg, tmp_path):
    script = [("plan", [("small", "first try", True), ("small", "never run", True)]),
              ("text", "REPLAN", 5),
              ("plan", [("big", "new approach", False)]),
              ("tool", "big", {"query": "x"}, 10), ("text", "done", 10),
              ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Do it.", budget=50_000, task_type="t")
    assert r.outcome == "completed"
    assert r.firewall.replanned
    assert [c.kind for c in r.calls].count("plan") == 2
    assert [s.step_id for s in r.plan.steps] == [2]          # renumbered after done step 1
    assert sorted(o.step_id for o in r.firewall.observations) == [1, 2]
    assert any("re-planned" in rep.reason for rep in r.reports)
    assert r.spent == real_spent(p)


def test_planning_failure_is_reported(reg, tmp_path):
    agent, p, _ = make(reg, tmp_path, [("plan_bad",), ("plan_bad",)])
    r = agent.run("Do it.", budget=50_000, task_type="t")
    assert r.outcome == "planning_failed"
    assert r.spent == real_spent(p) > 0


def test_planning_is_hard_capped(reg, tmp_path):
    agent, p, _ = make(reg, tmp_path, [])
    r = agent.run("Do it.", budget=300, task_type="t")   # plan input + 200 does not fit
    assert r.outcome == "stopped_hard_cap" and r.spent == 0 and not p.log


def test_pause_to_tier_3_finalizes(reg, tmp_path):
    def pick_tier_3(report):
        return next(o for o in report.options if o.kind == "tier" and o.tier == 3)
    script = [("plan", [("small", "a", True), ("small", "b", True)]), ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script, on_pause=pick_tier_3)
    # No registry data: High falls back to the Ceiling, which exceeds this
    # budget, while Tier 3 (final call only, tight caps) fits.
    r = agent.run("Do two things.", budget=2_000, task_type="t")
    assert r.first_report.decision.value == "pause"
    assert r.outcome == "completed" and r.firewall.tier == 3
    assert [c.kind for c in r.calls] == ["plan", "final"]
    assert p.log[-1][1] == CAPS.tightened(0.5).final_max_output_tokens


def test_default_pause_handler_stops(reg, tmp_path):
    agent, p, _ = make(reg, tmp_path, [("plan", [("small", "a", True)])])
    r = agent.run("Do it.", budget=2_000, task_type="t")
    assert r.outcome == "stopped"


@pytest.mark.parametrize("seed_", range(40))
def test_budget_never_exceeded_with_real_graph(reg, tmp_path, seed_):
    rng = random.Random(seed_)
    n = rng.randint(0, 3)
    script = [("plan", [("big" if rng.random() < .5 else "small", "s", True) for _ in range(n)])]
    for _ in range(n):
        for _ in range(rng.randint(1, 4)):
            script.append(("tool", "big", {"query": "q"}, rng.randint(1, 500)))
        script.append(("text", "ok", rng.randint(1, 500)))
    script.append(("text", "Answer.", rng.randint(1, 500)))
    script += [("text", "spare", 10)] * 20
    keep_going = lambda rep: next(o for o in rep.options if o.kind == "continue")
    agent, p, _ = make(reg, tmp_path, script, on_pause=keep_going)
    budget = rng.randint(400, 4000)
    r = agent.run("Task.", budget=budget, task_type="t")
    assert r.spent <= budget
    assert r.spent == real_spent(p)
    assert not r.margin_violations


def test_overheads_are_measured_from_provider(reg, tmp_path):
    agent, _, _ = make(reg, tmp_path, [])
    # The fake wraps every message in PER_MESSAGE tokens: one reply + one tool
    # result is 2 * PER_MESSAGE; a user message is PER_MESSAGE.
    assert agent.overhead.call == 2 * PER_MESSAGE + CALL_OVERHEAD_SAFETY
    assert agent.overhead.step >= PER_MESSAGE + MSG_OVERHEAD_SAFETY + DESC_LIMIT
    assert agent.overhead.final > PER_MESSAGE


def test_step_description_is_cut(reg, tmp_path):
    long_desc = "investigate " * 500
    script = [("plan", [("small", long_desc, True)]), ("text", "ok", 10), ("text", "A.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Do it.", budget=50_000, task_type="t")
    assert r.outcome == "completed"
    step_input, first_input = p.log[1][2], agent.S_exec + count_text("Do it.")
    assert step_input - first_input <= agent.overhead.step


@pytest.mark.parametrize("seed_", range(60))
def test_ceiling_is_never_below_actual_with_real_graph(reg, tmp_path, seed_):
    rng = random.Random(seed_)
    n = rng.randint(0, 4)
    script = [("plan", [(rng.choice(["big", "small"]), "d " * rng.randint(1, 200), True)
                        for _ in range(n)])]
    for _ in range(n):
        for _ in range(rng.randint(0, 5)):             # may exceed the calls cap
            if rng.random() < .3:
                script.append(("tools", [("big", {"query": "q" * rng.randint(1, 50)}),
                                         ("small", {"query": "r"})], rng.randint(1, 500)))
            else:
                script.append(("tool", rng.choice(["big", "small"]),
                               {"query": "q" * rng.randint(1, 50)}, rng.randint(1, 500)))
        script.append(("text", "word " * rng.randint(1, 80), rng.randint(1, 500)))
    script.append(("text", "Answer " * rng.randint(1, 80), rng.randint(1, 500)))
    script += [("text", "spare", 10)] * 30
    keep_going = lambda rep: next(o for o in rep.options if o.kind == "continue")
    agent, p, _ = make(reg, tmp_path, script, on_pause=keep_going)
    r = agent.run("Task " * rng.randint(1, 30), budget=10**7, task_type="t")
    assert r.outcome == "completed" and r.firewall.tier == 0 and not r.firewall.replanned
    assert r.first_report.ceiling_total >= r.spent


@pytest.mark.parametrize("n_steps", [0, 1, 2, 4])
def test_ceiling_holds_at_the_caps(reg, tmp_path, n_steps):
    """Worst case: every call uses all its calls, max output that is almost all
    visible (little reasoning), and a tool output at the truncation limit.
    Without the overhead terms this run exceeds the Ceiling."""
    long_query = "x " * 90                       # ~90 visible tokens of a 100-token cap
    script = [("plan", [("big", "d " * 300, True) for _ in range(n_steps)])]
    for _ in range(n_steps):
        script += [("tool", "big", {"query": long_query}, 10**6)] * CAPS.max_calls_per_step
    script.append(("text", "y " * 115, 10**6))   # final: ~115 visible of 120
    keep_going = lambda rep: next(o for o in rep.options if o.kind == "continue")
    agent, p, _ = make(reg, tmp_path, script, on_pause=keep_going)
    r = agent.run("Task", budget=10**7, task_type="t")
    assert r.outcome == "completed"
    assert all(c.output == c.max_output for c in r.calls if c.kind != "plan")
    assert r.first_report.ceiling_total >= r.spent
    # and the bound is tight: overhead padding <= 6%, plus the tool schemas the
    # final call leaves out (~100 tokens here)
    assert r.first_report.ceiling_total - r.spent <= 0.06 * r.first_report.ceiling_total + 150


def test_input_counter_uses_last_report_plus_new_messages():
    from langchain_core.messages import HumanMessage
    msgs = [HumanMessage("a"), HumanMessage("b"), HumanMessage("hello there")]
    c = InputCounter(reported=100, seen=2)
    assert c.estimate(msgs) == 100 + count_text("hello there") + margin(1)
    c.update(150, 3)
    assert c.estimate(msgs) == 150 + margin(0)


# ---- demo tools ------------------------------------------------------------
@pytest.mark.parametrize("expr,expected", [("2+2", "4"), ("2340 * 0.17", "397.8"),
                                           ("(1+2)**3", "27"), ("1,000 / 4", "250"),
                                           ("2^10", "1024"), ("-3 % 2", "1")])
def test_calculator(expr, expected):
    assert calculator.invoke({"expression": expr}) == expected


@pytest.mark.parametrize("expr", ["__import__('os')", "1/0", "2**1000", "x + 1", "abs(-1)"])
def test_calculator_rejects_unsafe_or_invalid(expr):
    assert calculator.invoke({"expression": expr}).startswith("Calculator error")


def test_file_reader_sandbox(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.txt").write_text("hello")
    (tmp_path / "secret.txt").write_text("nope")
    fr = make_file_reader(tmp_path / "data")
    assert fr.invoke({"path": "a.txt"}) == "hello"
    assert "outside the data folder" in fr.invoke({"path": "../secret.txt"})
    assert "outside the data folder" in fr.invoke({"path": str(tmp_path / "secret.txt")})
    assert "not found" in fr.invoke({"path": "missing.txt"}) and "a.txt" in fr.invoke({"path": "x"})


def fake_clock(monkeypatch):
    import atf.demo_tools as dt
    now = [1000.0]
    sleeps = []
    monkeypatch.setattr(dt, "_clock", lambda: now[0])
    monkeypatch.setattr(dt, "_sleep", lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)))
    monkeypatch.setattr(dt, "_last_search", [float("-inf")])
    return sleeps


def test_web_search_failure_is_text_after_one_retry(monkeypatch):
    import ddgs
    sleeps = fake_clock(monkeypatch)
    calls = []

    class Boom:
        def text(self, *a, **k):
            calls.append(1)
            raise RuntimeError("offline")
    monkeypatch.setattr(ddgs, "DDGS", Boom)
    assert web_search.invoke({"query": "x"}).startswith("Search failed")
    assert len(calls) == 2 and sleeps[0] == 10.0


def test_web_search_empty_result_is_not_a_failure(monkeypatch):
    import ddgs
    fake_clock(monkeypatch)

    class Empty:
        def text(self, *a, **k):
            raise RuntimeError("No results found.")   # what ddgs raises, by message
    monkeypatch.setattr(ddgs, "DDGS", Empty)
    assert web_search.invoke({"query": "x"}) == "No results."


def test_web_searches_are_spaced(monkeypatch):
    import ddgs
    sleeps = fake_clock(monkeypatch)

    class Ok:
        def text(self, query, max_results):
            return [{"title": query, "body": "b", "href": "h"}]
    monkeypatch.setattr(ddgs, "DDGS", Ok)
    web_search.invoke({"query": "a"})
    web_search.invoke({"query": "b"})
    assert sleeps == [3.0]


def test_adapter_measures_final_system_size_and_typical_step_overhead(reg, tmp_path):
    from atf.langgraph_adapter import EXECUTOR_SYSTEM
    from atf.plan import PlanStep
    agent, _, _ = make(reg, tmp_path, [])
    schemas = sum(count_text(json.dumps(convert_to_openai_tool(t))) for t in (small, big))
    assert agent.S_exec - agent.S_final == schemas            # the final call has no tool schemas
    assert agent.S_final == FIXED + 2 * PER_MESSAGE + count_text(EXECUTOR_SYSTEM)
    step = PlanStep(step_id=1, tool="small", input_description="look up the answer")
    typical = agent.typical_step_overhead(step)
    assert typical == PER_MESSAGE + count_text(agent.step_message(step))   # exact in the fake
    assert typical < agent.overhead.step                       # the bound allows 64-token descriptions
    assert agent.typical_overhead.call <= agent.overhead.call


def test_expected_is_close_to_actual_for_a_typical_run(reg, tmp_path):
    """With the fix, a run that behaves like its history lands near Expected
    (it was ~0.6-0.75 of Expected before)."""
    keep_going = lambda rep: next(o for o in rep.options if o.kind == "continue")
    script_one = [("plan", [("small", "look up a", True), ("small", "look up b", True)]),
                  ("tool", "small", {"query": "a"}, 30), ("text", "found a", 10),
                  ("tool", "small", {"query": "b"}, 30), ("text", "found b", 10),
                  ("text", "The answer.", 50)]
    ratios = []
    for _ in range(4):
        agent, p, _ = make(reg, tmp_path, list(script_one), on_pause=keep_going)
        r = agent.run("Find a and b.", budget=50_000, task_type="t")
        fw = r.firewall
        ratios.append((r.spent - fw.planning_spent) / (r.first_report.expected_total - fw.planning_spent))
    # Residual gap: Expected adds a reply's reasoning tokens to the context, but
    # reasoning is never re-sent. This script's replies are ~70% reasoning, far
    # more than real gpt-oss at low effort, so it is the harsh case.
    assert 0.85 <= ratios[-1] <= 1.1, ratios


def test_rejected_call_is_charged_but_never_a_registry_sample(reg, tmp_path):
    script = [("plan", [("small", "look", True)]), FakeBadRequest("tool_use_failed"),
              ("text", "ok", 10), FakeBadRequest("tool_use_failed"), ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Look.", budget=50_000, task_type="t")
    assert r.outcome == "completed"
    rejected = [c for c in r.calls if c.error]
    assert [c.kind for c in rejected] == ["step", "final"]
    # the budget still sees the worst case ...
    assert r.spent == real_spent(p) + sum(c.est_input + c.max_output for c in rejected)
    # ... the registry never does
    outputs = reg._recent("small", "llm_output_tokens")
    assert CAPS.max_output_tokens not in outputs and len(outputs) == 1
    assert reg._recent("small", "calls_per_step") == [2]         # attempts, incl. the rejected one
    assert reg._recent("__final__", "llm_output_tokens") == [r.calls[-1].output]
    # ... and both rejections are logged separately
    logged = reg.rejected_calls(r.firewall.run_id)
    assert [(x["kind"], x["tool"], x["max_output_tokens"]) for x in logged] == \
        [("step", "small", CAPS.max_output_tokens), ("final", None, CAPS.final_max_output_tokens)]
    assert all("tool_use_failed" in x["error"] for x in logged)


def test_rejected_planner_call_is_logged(reg, tmp_path):
    script = [FakeBadRequest("tool_use_failed"), ("plan", []), ("text", "A.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Do it.", budget=50_000, task_type="t")
    assert r.outcome == "completed"
    assert [x["kind"] for x in reg.rejected_calls(r.firewall.run_id)] == ["plan"]


# ---- 2026-10-19: step-only tool binding, per-tool S, file sizes -------------
@tool
def chatty(query: str) -> str:
    """A tool with a long description, so its schema is much bigger than the
    others: it exists to check that the input estimate follows the schema
    size when consecutive steps bind different tools. Lorem ipsum dolor sit
    amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut
    labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud."""
    return "chatty result"


def test_each_step_binds_only_its_own_tool(reg, tmp_path):
    script = [("plan", [("small", "a", True), ("big", "b", True)]),
              ("tool", "small", {"query": "a"}, 20), ("text", "ok", 10),
              ("tool", "big", {"query": "b"}, 20), ("text", "ok", 10),
              ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Do a then b.", budget=50_000, task_type="t")
    assert r.outcome == "completed"
    assert p.bound == [("small",), ("small",), ("big",), ("big",), ()]   # the final call binds none


def test_each_tool_has_its_own_measured_system_size(reg, tmp_path):
    agent, _, _ = make(reg, tmp_path, [], tools=(small, chatty))
    for t in (small, chatty):
        schema = count_text(json.dumps(convert_to_openai_tool(t)))
        assert agent.S_tool[t.name] - agent.S_final == schema
    assert agent.S_tool["chatty"] > agent.S_tool["small"] + 50


@pytest.mark.parametrize("order", [("chatty", "small", "chatty"), ("small", "chatty", "small")])
def test_estimate_follows_schema_size_when_the_tool_changes(reg, tmp_path, order):
    script = [("plan", [(t, t, True) for t in order])]
    for t in order:
        script += [("tool", t, {"query": "x"}, 20), ("text", "ok", 10)]
    script.append(("text", "Answer.", 10))
    agent, p, _ = make(reg, tmp_path, script, tools=(small, chatty))
    r = agent.run("Use the tools in order.", budget=50_000, task_type="t")
    assert r.outcome == "completed"
    assert not r.margin_violations                                   # never below the real count
    gaps = [c.est_input - c.real_input for c in r.calls if c.kind != "plan"]
    assert max(gaps) <= 32 + 16 * 3 + 5                               # and not wildly above it


def test_file_sizes_are_read_before_the_run_and_kept_per_input(reg, tmp_path):
    from atf.demo_tools import make_file_reader
    data = tmp_path / "data"
    data.mkdir()
    (data / "small.csv").write_text("a,b\n1,2\n")
    (data / "large.csv").write_text("x,y\n" + "\n".join(f"{i},{i * 7}" for i in range(150)))
    reader = make_file_reader(data)
    keep = lambda rep: next(o for o in rep.options if o.kind == "continue")
    roomy = Caps(max_output_tokens=100, max_calls_per_step=3, tool_output_limit=2_000,
                 final_max_output_tokens=120, plan_max_output_tokens=200)
    for _ in range(10):                                              # some history for file_qa
        for metric, value in (("calls_per_step", 2), ("tool_output_tokens", 300),
                              ("llm_output_tokens", 30)):
            reg.add_sample("file_reader", metric, value, "file_qa")
        reg.add_sample("__final__", "llm_output_tokens", 40, "file_qa")

    def run_on(name):
        script = [("plan", [("file_reader", f"Read {name}", True)]),
                  ("tool", "file_reader", {"path": name}, 20), ("text", "ok", 10),
                  ("text", "Answer.", 10)]
        agent, p, _ = make(reg, tmp_path, script, tools=(reader,), on_pause=keep, caps=roomy)
        return agent, agent.run(f"Read {name} and sum it.", budget=50_000, task_type="file_qa")

    size = {n: count_text((data / n).read_text()) for n in ("small.csv", "large.csv")}
    agent, r_small = run_on("small.csv")
    assert agent.tool_output_hint(r_small.plan.steps[0], "") == size["small.csv"]
    _, r_large = run_on("large.csv")
    exp = lambda r: r.first_report.expected_total - r.firewall.planning_spent
    # the file is in the context for the step's second call and the final call
    assert exp(r_large) - exp(r_small) == 2 * (size["large.csv"] - size["small.csv"])
    assert reg.input_size("file_reader", "large.csv") == count_text((data / "large.csv").read_text())
    unnamed = PlanStep(step_id=1, tool="file_reader", input_description="read the file")
    assert agent.tool_output_hint(unnamed, "no file named here") is None


def test_paths_outside_the_data_folder_are_never_sized(reg, tmp_path):
    from atf.demo_tools import make_file_reader
    (tmp_path / "data").mkdir()
    (tmp_path / "secret.txt").write_text("nope " * 100)
    agent, _, _ = make(reg, tmp_path, [], tools=(make_file_reader(tmp_path / "data"),))
    step = PlanStep(step_id=1, tool="file_reader", input_description="Read ../secret.txt")
    assert agent.tool_output_hint(step, "") is None


# ---- 2026-10-21: tool-call counting and the file_reader step hint -----------
def test_steps_report_how_many_calls_ran_a_tool(reg, tmp_path):
    script = [("plan", [("small", "a", True), ("small", "b", True)]),
              ("tool", "small", {"query": "1"}, 20), ("tool", "small", {"query": "2"}, 20),
              ("tool", "small", {"query": "3"}, 20),                       # step 1: cap, no summary
              ("tool", "small", {"query": "4"}, 20), ("text", "ok", 10),   # step 2: 1 tool + summary
              ("text", "Answer.", 10)]
    agent, p, _ = make(reg, tmp_path, script)
    r = agent.run("Do it.", budget=50_000, task_type="t")
    assert [o.tool_calls for o in r.firewall.observations] == [3, 1]
    assert reg._recent("small", "tool_calls_per_step") == [1, 3]


def test_only_tools_with_a_step_hint_get_it(reg, tmp_path):
    from atf.demo_tools import make_file_reader
    reader = make_file_reader(tmp_path)
    agent, _, _ = make(reg, tmp_path, [], tools=(small, reader))
    plain = agent.step_message(PlanStep(step_id=1, tool="small", input_description="look"))
    hinted = agent.step_message(PlanStep(step_id=1, tool="file_reader", input_description="Read a.csv"))
    assert plain == "Step 1: use the small tool to look"                      # unchanged wording
    assert hinted.startswith("Step 1: use the file_reader tool to Read a.csv\n")
    assert "Do not read the same file again" in hinted
    hint_tokens = count_text(hinted) - count_text("Step 1: use the file_reader tool to Read a.csv")
    assert agent.overhead.step >= agent.typical_step_overhead(
        PlanStep(step_id=9999, tool="file_reader", input_description="x" * 400)) > hint_tokens


@pytest.mark.parametrize("n_steps", [1, 3])
def test_ceiling_holds_at_the_caps_with_a_hinted_tool(reg, tmp_path, n_steps):
    from atf.demo_tools import make_file_reader
    data = tmp_path / "d"
    data.mkdir()
    (data / "f.csv").write_text("v\n" + "\n".join(str(i) for i in range(4000)))
    reader = make_file_reader(data)
    script = [("plan", [("file_reader", "Read f.csv " + "d " * 300, True) for _ in range(n_steps)])]
    for _ in range(n_steps):
        script += [("tool", "file_reader", {"path": "f.csv"}, 10**6)] * CAPS.max_calls_per_step
    script.append(("text", "y " * 115, 10**6))
    keep_going = lambda rep: next(o for o in rep.options if o.kind == "continue")
    agent, p, _ = make(reg, tmp_path, script, tools=(reader,), on_pause=keep_going)
    r = agent.run("Read f.csv", budget=10**7, task_type="t")
    assert r.outcome == "completed" and not r.margin_violations
    assert r.first_report.ceiling_total >= r.spent
