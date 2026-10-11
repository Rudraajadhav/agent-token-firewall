import math
import random

import pytest
from pydantic import ValidationError

from atf import Caps, Decision, Plan, PlanStep, Registry, TokenFirewall, call_allowed, make_plan_schema, to_plan
from atf.calibration import conformal_k, high_estimate, min_runs_needed
from atf.estimator import MIN_CONFIDENT_SAMPLES as MIN_CONFIDENT
from atf.estimator import StepParams, estimate_ceiling, estimate_expected, simulate
from atf.registry import FINAL
from atf.simulate import ToolBehaviour, run
from atf.tiers import build_tiers, select_tier

CAPS = Caps(max_output_tokens=200, max_calls_per_step=3, tool_output_limit=400,
            final_max_output_tokens=300)


def plan(*tools, optional=()):
    return Plan(steps=[PlanStep(step_id=i + 1, tool=t, input_description="x",
                                required=(i + 1) not in optional) for i, t in enumerate(tools)])


@pytest.fixture
def reg(tmp_path):
    r = Registry(tmp_path / "t.db")
    yield r
    r.close()


def seed(reg, tool, calls=1, tool_out=100, llm_out=50, n=10):
    for _ in range(n):
        reg.add_sample(tool, "calls_per_step", calls)
        reg.add_sample(tool, "tool_output_tokens", tool_out)
        reg.add_sample(tool, "llm_output_tokens", llm_out)


# ---- cost model ------------------------------------------------------------
def test_simulate_matches_hand_calculation():
    # S=10, Q=5. Step 1: 2 calls, t=20, o=7. Final o=3.
    # call 1: (15+0)+7=22, C=27 ; call 2: (15+27)+7=49, C=54 ; final: (15+54)+3=72
    est = simulate([StepParams("a", 2, 20, 7)], S=10, Q=5, C=0, final_output=3)
    assert est.per_step == [71]
    assert est.final_call == 72
    assert est.total == 143


def test_cost_grows_faster_than_steps():
    one = simulate([StepParams("a", 1, 100, 50)], 50, 20, 0, 0).total
    four = simulate([StepParams("a", 1, 100, 50)] * 4, 50, 20, 0, 0).total
    assert four > 4 * one - 3 * (50 + 20)  # context resend makes it super-linear


def test_expected_never_exceeds_ceiling(reg):
    seed(reg, "search", calls=9, tool_out=99999, llm_out=99999)  # larger than caps
    p = plan("search", "search")
    e = estimate_expected(p.steps, CAPS, reg, 50, 20)
    c = estimate_ceiling(p.steps, CAPS, 50, 20)
    assert e.total <= c.total


def test_unknown_tool_uses_ceiling_and_is_low_confidence(reg):
    p = plan("never_seen")
    e = estimate_expected(p.steps, CAPS, reg, 50, 20)
    c = estimate_ceiling(p.steps, CAPS, 50, 20)
    assert e.total == c.total
    assert "never_seen" in e.low_confidence_tools


# ---- registry --------------------------------------------------------------
def test_registry_median_and_p90(reg):
    for v in range(1, 11):  # 1..10
        reg.add_sample("t", "tool_output_tokens", v)
        reg.add_sample("t", "llm_output_tokens", v)
        reg.add_sample("t", "calls_per_step", 1)
    st = reg.stats("t")
    assert st.median["tool_output_tokens"] == 5.5
    assert st.p90["tool_output_tokens"] == 9.0
    assert st.n == 10


def test_registry_rejects_unknown_metric(reg):
    with pytest.raises(ValueError):
        reg.add_sample("t", "cost_dollars", 1)


# ---- calibration -----------------------------------------------------------
def test_conformal_needs_nine_runs():
    assert min_runs_needed(0.9) == 9
    assert conformal_k([1.0] * 8) is None
    assert conformal_k([float(i) for i in range(1, 10)]) == 9.0


def test_conformal_rank():
    ratios = [float(i) for i in range(1, 20)]  # n=19 -> rank ceil(20*0.9)=18
    assert conformal_k(ratios) == 18.0


def test_conformal_coverage_is_about_ninety_percent():
    rng = random.Random(0)
    hits = trials = 0
    for _ in range(2000):
        cal = [rng.lognormvariate(0, 0.3) for _ in range(30)]
        k = conformal_k(cal)
        hits += rng.lognormvariate(0, 0.3) <= k
        trials += 1
    assert 0.88 <= hits / trials <= 0.94


def test_high_is_clamped_and_falls_back():
    assert high_estimate(1000, 1500, 2.0) == (1500, False)
    assert high_estimate(1000, 5000, None) == (5000, True)


# ---- hard cap --------------------------------------------------------------
def test_call_allowed_includes_input_tokens():
    # The doc's "budget - max_tokens" rule would allow this call and overshoot
    # by the input size. Our check includes the input.
    assert not call_allowed(spent=800, input_tokens=300, max_output_tokens=200, budget=1100)
    assert call_allowed(spent=600, input_tokens=300, max_output_tokens=200, budget=1100)


@pytest.mark.parametrize("seed_", range(200))
def test_budget_is_never_exceeded(tmp_path, seed_):
    rng = random.Random(seed_)
    reg = Registry(tmp_path / f"{seed_}.db")
    budget = rng.randint(1500, 20000)
    fw = TokenFirewall(reg, CAPS, budget, "t", system_tokens=150, task_tokens=50)
    wild = {"a": ToolBehaviour(calls=(1, 9), tool_output=(0, 5000), llm_output=(0, 5000))}
    always_continue = lambda r: next(o for o in r.options if o.kind == "continue")
    run(fw, plan(*["a"] * rng.randint(1, 8)), wild, rng, on_pause=always_continue)
    assert fw.spent <= budget
    reg.close()


# ---- tier ladder -----------------------------------------------------------
def test_tiers_are_monotone_and_selection_moves_down():
    p = plan("a", "b", "c", optional=(2, 3))
    tiers = build_tiers(p.steps, CAPS, 100, 50, 0)
    ceilings = [t.ceiling_remaining for t in tiers]
    assert ceilings == sorted(ceilings, reverse=True)
    assert tiers[2].steps == [p.steps[0]]
    assert tiers[3].steps == []
    budget = tiers[2].ceiling_remaining
    assert select_tier(tiers, spent=0, budget=budget).index == 2
    assert select_tier(tiers, spent=0, budget=budget, current=3).index == 3
    assert select_tier(tiers, spent=10**9, budget=budget) is None


# ---- plan schema -----------------------------------------------------------
def test_plan_schema_restricts_tools():
    Schema = make_plan_schema(["search", "calculator"])
    ok = Schema.model_validate({"steps": [{"step_id": 1, "tool": "search",
                                           "input_description": "x", "required": True}]})
    assert to_plan(ok).steps[0].tool == "search"
    with pytest.raises(ValidationError):
        Schema.model_validate({"steps": [{"step_id": 1, "tool": "browser",
                                          "input_description": "x", "required": True}]})


def test_plan_rejects_duplicate_ids():
    with pytest.raises(ValidationError):
        Plan(steps=[PlanStep(step_id=1, tool="a", input_description="x")] * 2)


# ---- end to end ------------------------------------------------------------
def test_runaway_triggers_pause_and_tier_fits(reg):
    seed(reg, "search", calls=1, tool_out=150, llm_out=80)
    for _ in range(10):
        reg.add_sample(FINAL, "llm_output_tokens", 150)
    for r in [1.0, 1.05, 0.95, 1.1, 0.9, 1.0, 1.02, 0.98, 1.08, 1.03]:
        reg.add_ratio("t", "total", r)
        reg.add_ratio("t", "remaining", r)
    p = plan("search", "search", "search", "search", optional=(3, 4))
    fw = TokenFirewall(reg, CAPS, budget=8000, task_type="t", system_tokens=150, task_tokens=50)
    first = fw.on_plan(p)
    assert first.decision is Decision.CONTINUE
    assert first.expected_total <= first.high_total <= first.ceiling_total

    chosen = []
    def pick_tier(report):
        tiers = [o for o in report.options if o.kind == "tier"]
        assert tiers, "a cheaper tier should be offered"
        assert all(o.worst_case_total <= report.budget for o in tiers)
        chosen.append(tiers[0])
        return tiers[0]

    # Step 1 runs away: 3 calls with huge tool output.
    runaway = {"search": ToolBehaviour(calls=(3, 3), tool_output=(3000, 3000), llm_output=(200, 200))}
    outcome = run(fw, p, runaway, random.Random(1), on_pause=pick_tier)
    assert chosen, "the runaway should cause a pause"
    assert fw.spent <= 8000
    assert outcome in {"completed", "stopped_hard_cap"}


def test_replan_reestimates_remaining(reg):
    seed(reg, "search")
    fw = TokenFirewall(reg, CAPS, budget=50000, task_type="t", system_tokens=100, task_tokens=20)
    first = fw.on_plan(plan("search", "search"))
    bigger = fw.on_replan(plan("search", "search", "search", "search"))
    assert bigger.expected_total > first.expected_total
    assert "re-planned" in bigger.reason


# ---- per-metric fallback ---------------------------------------------------
def test_stats_reports_missing_metrics(reg):
    for v in (100, 200, 300):
        reg.add_sample("seeded", "tool_output_tokens", v)
    st = reg.stats("seeded")
    assert st.median == {"tool_output_tokens": 200.0}
    assert st.missing == {"llm_output_tokens", "calls_per_step"}
    assert st.n == 3
    assert reg.stats("never_seen") is None


def test_missing_metrics_fall_back_to_caps_and_stay_low_confidence(reg):
    for _ in range(20):
        reg.add_sample("seeded", "tool_output_tokens", 100)
    p = plan("seeded")
    e = estimate_expected(p.steps, CAPS, reg, 50, 20)
    c = estimate_ceiling(p.steps, CAPS, 50, 20)
    assert "seeded" in e.low_confidence_tools          # still low confidence
    assert e.total < c.total                           # the seeded metric is used ...
    capped = simulate([StepParams("seeded", CAPS.max_calls_per_step, 100, CAPS.max_output_tokens)],
                      50, 20, 0, CAPS.final_max_output_tokens)
    assert e.total == capped.total                     # ... and the rest use their caps


def test_complete_stats_with_enough_samples_are_confident(reg):
    seed(reg, "full", n=MIN_CONFIDENT)
    assert "full" not in estimate_expected(plan("full").steps, CAPS, reg, 50, 20).low_confidence_tools
