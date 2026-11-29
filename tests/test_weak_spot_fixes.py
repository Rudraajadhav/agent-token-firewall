"""2026-11-29 fixes: per-input statistics for deterministic tools (file_qa
over-prediction) and repair of the planner's stray-quote JSON defect."""
import pytest

pytest.importorskip("langgraph")

from fakes import FakeBadRequest, FakeProvider  # noqa: E402

from atf import Caps, Plan, PlanStep, Registry, TokenFirewall  # noqa: E402
from atf.demo_tools import calculator, make_file_reader  # noqa: E402
from atf.langgraph_adapter import FirewalledAgent, failed_generation, repair_plan  # noqa: E402
from atf.plan import make_plan_schema  # noqa: E402
from atf.registry import MIN_CONTEXT_SAMPLES  # noqa: E402

# The model output Groq returned with each planner 400 (2026-11-24 batch).
BROKEN = ('{"name": "AgentPlan", "arguments": {"steps":[{"input_description":"Read logs/server.log",'
          '"required":true,"step_id":1,"tool":"file_reader"},{"input_description":"Count WARN lines '
          'for auth service","required":true,"step_id":2,"tool":"calculator"}]"}')


def groq_400(gen: str) -> FakeBadRequest:
    e = FakeBadRequest("Error code: 400 - {'error': {'message': 'Failed to parse tool call arguments as JSON', "
                       f"'type': 'invalid_request_error', 'code': 'tool_use_failed', 'failed_generation': {gen!r}}}}}")
    return e


SCHEMA = make_plan_schema(["file_reader", "calculator"])


# ---- planner repair --------------------------------------------------------
def test_the_real_defect_is_repaired_from_the_error_text_or_body():
    for err in (groq_400(BROKEN), _with_body(BROKEN)):
        plan = repair_plan(err, SCHEMA)
        assert [s.tool for s in plan.steps] == ["file_reader", "calculator"]
        assert plan.steps[1].input_description == "Count WARN lines for auth service"


def _with_body(gen):
    e = FakeBadRequest("400")
    e.body = {"error": {"code": "tool_use_failed", "failed_generation": gen}}
    return e


@pytest.mark.parametrize("gen", [
    BROKEN.replace('"tool":"calculator"', '"tool":"rm_rf"'),     # a tool the agent doesn't have
    '{"name": "AgentPlan", "arguments": {"steps":[{"step_id":1',    # truncated
    "I think the plan is to read the file.",                         # no tool call at all
    "",
])
def test_anything_else_is_not_repaired(gen):
    assert repair_plan(groq_400(gen), SCHEMA) is None


def test_no_error_or_no_generation_gives_nothing():
    assert repair_plan(None, SCHEMA) is None
    assert failed_generation(RuntimeError("Connection error.")) is None


def test_a_repaired_plan_runs_and_the_rejected_call_stays_charged(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.csv").write_text("x,y\n1,2\n")
    p = FakeProvider([groq_400(BROKEN.replace("logs/server.log", "a.csv"))],
                     auto_plan=lambda t: ["file_reader"])
    reg = Registry(tmp_path / "r.db")
    agent = FirewalledAgent(reg, [make_file_reader(data), calculator], Caps(), llm_factory=p.factory,
                            on_pause=lambda rep: next(o for o in rep.options if o.kind == "continue"),
                            s_cache_path=tmp_path / "s.json", sleep=lambda s: None)
    r = agent.run("Read a.csv and add the numbers.", budget=50_000, task_type="t")
    assert r.outcome == "completed" and r.plan_repairs == 1
    first = r.calls[0]
    assert first.kind == "plan" and first.error is not None and first.real_input is None
    assert r.spent >= first.est_input + first.max_output        # charged at worst case
    assert [s.tool for s in r.plan.steps] == ["file_reader", "calculator"]


# ---- per-input statistics ----------------------------------------------------
def fill(reg, key, calls, tool_calls, n=MIN_CONTEXT_SAMPLES, context="file_qa"):
    for _ in range(n):
        reg.add_sample("file_reader", "calls_per_step", calls, context, 1, key)
        reg.add_sample("file_reader", "tool_calls_per_step", tool_calls, context, 1, key)
        reg.add_sample("file_reader", "tool_output_tokens", 1000, context, 1, key)
        reg.add_sample("file_reader", "llm_output_tokens", 30, context, 1, key)


def test_an_input_with_enough_samples_uses_its_own(tmp_path):
    reg = Registry(tmp_path / "r.db")
    fill(reg, "tickets.csv", calls=2, tool_calls=1)
    fill(reg, "sales.csv", calls=3, tool_calls=3, n=10)
    assert reg.stats("file_reader", "file_qa").median["calls_per_step"] == 3      # pooled: sales dominates
    assert reg.stats("file_reader", "file_qa", 1, "tickets.csv").median["calls_per_step"] == 2
    assert reg.stats("file_reader", "file_qa", 1, "tickets.csv").median["tool_calls_per_step"] == 1


def test_an_input_with_too_few_samples_falls_back_to_the_context(tmp_path):
    reg = Registry(tmp_path / "r.db")
    fill(reg, "sales.csv", calls=3, tool_calls=3, n=10)
    fill(reg, "new.csv", calls=2, tool_calls=1, n=MIN_CONTEXT_SAMPLES - 1)
    assert reg.stats("file_reader", "file_qa", 1, "new.csv") == reg.stats("file_reader", "file_qa", 1)


def test_input_pools_stay_inside_their_context(tmp_path):
    reg = Registry(tmp_path / "r.db")
    fill(reg, "tickets.csv", calls=2, tool_calls=1, context="other")
    fill(reg, "sales.csv", calls=3, tool_calls=3, n=10)
    assert reg.stats("file_reader", "file_qa", 1, "tickets.csv").median["calls_per_step"] == 3


def plan_one(tool="file_reader"):
    return Plan(steps=[PlanStep(step_id=1, tool=tool, input_description="read it", required=True)])


def firewall(reg, input_fn):
    return TokenFirewall(reg, Caps(), 100_000, "file_qa", system_tokens=200, task_tokens=20,
                         step_input_fn=input_fn, tool_output_hint_fn=lambda s: 1000)


def test_expected_follows_the_file(tmp_path):
    reg = Registry(tmp_path / "r.db")
    fill(reg, "tickets.csv", calls=2, tool_calls=1)
    fill(reg, "sales.csv", calls=3, tool_calls=3, n=10)
    once = firewall(reg, lambda s: "tickets.csv").on_plan(plan_one()).expected_total
    pooled = firewall(reg, lambda s: None).on_plan(plan_one()).expected_total
    twice = firewall(reg, lambda s: "sales.csv").on_plan(plan_one()).expected_total
    assert once < pooled == twice          # the read-once file is cheaper; sales = the pool


def test_without_an_input_nothing_changes(tmp_path):
    reg = Registry(tmp_path / "r.db")
    fill(reg, "tickets.csv", calls=2, tool_calls=1)
    fill(reg, "sales.csv", calls=3, tool_calls=3, n=10)
    a = TokenFirewall(reg, Caps(), 100_000, "file_qa", system_tokens=200, task_tokens=20,
                      tool_output_hint_fn=lambda s: 1000).on_plan(plan_one())
    b = firewall(reg, lambda s: None).on_plan(plan_one())
    assert (a.expected_total, a.high_total, a.ceiling_total) == (b.expected_total, b.high_total, b.ceiling_total)


def test_finish_writes_samples_under_the_input(tmp_path):
    from atf.firewall import StepObservation
    reg = Registry(tmp_path / "r.db")
    fw = firewall(reg, lambda s: "tickets.csv")
    fw.on_plan(plan_one())
    fw.record_call(300, 30)
    fw.after_step(StepObservation(step_id=1, total_tokens=330, llm_output_tokens=[30],
                                  raw_tool_output_tokens=1000, context_tokens=1030, tool_calls=1))
    fw.finish("stopped")
    rows = reg.conn.execute("SELECT DISTINCT input_key FROM samples WHERE tool = 'file_reader'").fetchall()
    assert rows == [("tickets.csv",)]


def test_adapter_keys_only_files_it_can_size(tmp_path):
    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    (data / "small.csv").write_text("a\n")
    (data / "logs" / "big.log").write_text("line\n" * 400)
    p = FakeProvider([], auto_plan=lambda t: ["file_reader"])
    agent = FirewalledAgent(Registry(tmp_path / "r.db"), [make_file_reader(data), calculator], Caps(),
                            llm_factory=p.factory, s_cache_path=tmp_path / "s.json", sleep=lambda s: None)
    step = lambda tool, desc: PlanStep(step_id=1, tool=tool, input_description=desc, required=True)
    assert agent.step_input_key(step("file_reader", "Read small.csv and logs/big.log"), "") == "logs/big.log"
    assert agent.step_input_key(step("file_reader", "Read it"), "Read small.csv please.") == "small.csv"
    assert agent.step_input_key(step("file_reader", "Read missing.csv"), "") is None
    assert agent.step_input_key(step("calculator", "Compute small.csv"), "") is None
