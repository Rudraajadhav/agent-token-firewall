"""LangGraph adapter, tested offline with a scripted fake chat model."""
import json
import random

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402

from atf import Caps, Registry  # noqa: E402
from atf.demo_tools import calculator, make_file_reader, web_search  # noqa: E402
from atf.langgraph_adapter import (CALL_OVERHEAD_SAFETY, DESC_LIMIT, EXECUTOR_PROBE,  # noqa: E402
                                   MSG_OVERHEAD_SAFETY, OVERHEAD_SYSTEM, PLANNER_PROBE,
                                   FirewalledAgent, InputCounter, count_message, count_text,
                                   margin)

CAPS = Caps(max_output_tokens=100, max_calls_per_step=3, tool_output_limit=60,
            final_max_output_tokens=120, plan_max_output_tokens=200)
FIXED, PER_MESSAGE = 20, 7   # the fake provider's chat-template overhead


class FakeRateLimit(Exception):
    status_code = 429


class FakeBadRequest(Exception):
    status_code = 400


# ---- fake provider ---------------------------------------------------------
class FakeProvider:
    """Scripted model. Every non-probe call pops the next script item:
    ("plan", [(tool, desc, required), ...]) | ("plan_bad",) |
    ("tool", name, args, out) | ("tools", [(name, args), ...], out) |
    ("text", content, out) | an Exception instance (raised)."""

    def __init__(self, script):
        self.script = list(script)
        self.log = []      # (kind, max_tokens, input_tokens, output_tokens) per answered call
        self.probes = 0
        self.ids = 0

    def factory(self, max_tokens):
        return _Model(self, max_tokens, extra=0, kind="final")

    def input_tokens(self, msgs, extra):
        for i, m in enumerate(msgs):           # Groq-like check: no unanswered tool calls
            if isinstance(m, AIMessage) and m.tool_calls:
                answered = {t.tool_call_id for t in msgs[i + 1:] if isinstance(t, ToolMessage)}
                if any(tc["id"] not in answered for tc in m.tool_calls):
                    raise AssertionError("dangling tool call sent to the provider")
        return FIXED + extra + sum(count_message(m) + PER_MESSAGE for m in msgs)

    def respond(self, model, msgs, structured_schema=None):
        inp = self.input_tokens(msgs, model.extra)
        if msgs[0].content == OVERHEAD_SYSTEM:             # overhead probe conversation
            self.probes += 1
            n_results = sum(isinstance(m, ToolMessage) for m in msgs)
            calls = [("echo", {"text": "alpha"})] if model.extra and n_results < 2 else []
            return self._msg("" if calls else "done", calls, 0, inp, model), None
        if len(msgs) == 2 and msgs[1].content in (EXECUTOR_PROBE, PLANNER_PROBE):
            self.probes += 1
            return self._msg("", [], 1, inp, model), structured_schema
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        kind = item[0]
        if kind in ("plan", "plan_bad"):
            assert structured_schema is not None, "plan item used by a non-planner call"
            if kind == "plan_bad":
                return self._msg("not json", [], 40, inp, model, log="plan"), None
            steps = [{"step_id": i + 1, "tool": t, "input_description": d, "required": r}
                     for i, (t, d, r) in enumerate(item[1])]
            raw = self._msg("", [("AgentPlan", {"steps": steps})], 40, inp, model, log="plan")
            return raw, structured_schema.model_validate({"steps": steps})
        assert structured_schema is None
        calls = {"tool": lambda: [(item[1], item[2])], "tools": lambda: item[1],
                 "text": lambda: []}[kind]()
        return self._msg(item[1] if kind == "text" else "", calls, item[-1], inp, model,
                         log=model.kind), None

    def _msg(self, content, calls, out, inp, model, log=None):
        """Usage like Groq: output_tokens = visible + reasoning, capped at max_tokens.
        The scripted `out` is the total the model wants to produce."""
        tcs = []
        for name, args in calls:
            self.ids += 1
            tcs.append({"name": name, "args": args, "id": f"call_{self.ids}", "type": "tool_call"})
        msg = AIMessage(content, tool_calls=tcs)
        visible = count_message(msg)
        total = min(max(out, visible + 3), model.max_tokens)
        reasoning = max(0, total - visible)
        msg.usage_metadata = {"input_tokens": inp, "output_tokens": total,
                              "total_tokens": inp + total,
                              "output_token_details": {"reasoning": reasoning}}
        msg.response_metadata = {"system_fingerprint": "fp_test"}
        if log:
            self.log.append((log, model.max_tokens, inp, total))
        return msg


class _Model:
    def __init__(self, provider, max_tokens, extra, kind):
        self.p, self.max_tokens, self.extra, self.kind = provider, max_tokens, extra, kind

    def bind_tools(self, tools, **kw):
        extra = sum(count_text(json.dumps(convert_to_openai_tool(t))) for t in tools)
        return _Model(self.p, self.max_tokens, extra, "step")

    def with_structured_output(self, schema, method, include_raw):
        assert method == "function_calling" and include_raw
        return _Structured(self.p, self.max_tokens, schema)

    def invoke(self, msgs):
        return self.p.respond(self, msgs)[0]


class _Structured:
    def __init__(self, provider, max_tokens, schema):
        self.p, self.max_tokens, self.schema = provider, max_tokens, schema
        self.extra = count_text(json.dumps(schema.model_json_schema()))
        self.kind = "plan"

    def invoke(self, msgs):
        raw, parsed = self.p.respond(self, msgs, self.schema)
        err = None if parsed is not None or msgs[1].content == PLANNER_PROBE else ValueError("bad")
        return {"raw": raw, "parsed": parsed, "parsing_error": err}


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


def test_web_search_failure_is_text(monkeypatch):
    import ddgs

    class Boom:
        def text(self, *a, **k):
            raise RuntimeError("offline")
    monkeypatch.setattr(ddgs, "DDGS", Boom)
    assert web_search.invoke({"query": "x"}).startswith("Search failed")
