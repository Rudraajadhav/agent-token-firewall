"""Empty plans and planning spend (Phase 2 core changes)."""
import random

import pytest
from pydantic import ValidationError

from atf import Caps, HardCapReached, Plan, PlanStep, Registry, TokenFirewall, make_plan_schema, to_plan
from atf.estimator import estimate_ceiling
from atf.registry import FINAL
from atf.simulate import ToolBehaviour, run
from atf.tiers import build_tiers

CAPS = Caps(max_output_tokens=200, max_calls_per_step=3, tool_output_limit=400,
            final_max_output_tokens=300, plan_max_output_tokens=500)
FIXED = {"search": ToolBehaviour(calls=(1, 1), tool_output=(100, 100), llm_output=(50, 50))}


@pytest.fixture
def reg(tmp_path):
    r = Registry(tmp_path / "t.db")
    yield r
    r.close()


def plan(*tools):
    return Plan(steps=[PlanStep(step_id=i + 1, tool=t, input_description="x")
                       for i, t in enumerate(tools)])


def seed(reg, tool="search", n=10):
    for _ in range(n):
        reg.add_sample(tool, "calls_per_step", 1)
        reg.add_sample(tool, "tool_output_tokens", 100)
        reg.add_sample(tool, "llm_output_tokens", 50)
        reg.add_sample(FINAL, "llm_output_tokens", 100)


# ---- empty plan ------------------------------------------------------------
def test_empty_plan_is_valid():
    assert Plan(steps=[]).steps == []
    assert Plan().steps == []


def test_schema_accepts_empty_steps_but_requires_the_field():
    Schema = make_plan_schema(["search"])
    assert to_plan(Schema.model_validate({"steps": []})).steps == []
    with pytest.raises(ValidationError):
        Schema.model_validate({})


def test_without_optional_can_be_empty():
    p = Plan(steps=[PlanStep(step_id=1, tool="a", input_description="x", required=False)])
    assert p.without_optional().steps == []


def test_empty_plan_costs_only_the_final_call(reg):
    fw = TokenFirewall(reg, CAPS, 10_000, "t", system_tokens=100, task_tokens=20)
    r = fw.on_plan(Plan())
    assert r.ceiling_total == 100 + 20 + CAPS.final_max_output_tokens
    out = run(fw, Plan(), {}, random.Random(0), final_output=(80, 80))
    assert out == "completed"
    assert fw.spent == 100 + 20 + 80


def test_empty_plan_tiers_are_monotone():
    tiers = build_tiers([], CAPS, 100, 20, 0)
    ceilings = [t.ceiling_remaining for t in tiers]
    assert ceilings == sorted(ceilings, reverse=True)


# ---- planning spend --------------------------------------------------------
def test_planning_calls_are_hard_capped_before_on_plan(reg):
    fw = TokenFirewall(reg, CAPS, budget=1000, task_type="t", system_tokens=100, task_tokens=20)
    fw.check_call(400, plan=True)          # 0 + 400 + 500 <= 1000
    fw.record_call(400, 300)
    assert fw.spent == 700
    with pytest.raises(HardCapReached):
        fw.check_call(10, plan=True)       # 700 + 10 + 500 > 1000


def test_plan_call_uses_plan_max_output(reg):
    fw = TokenFirewall(reg, CAPS, budget=700, task_type="t", system_tokens=0, task_tokens=0)
    fw.check_call(450)                     # 450 + 200 fits
    with pytest.raises(HardCapReached):
        fw.check_call(450, plan=True)      # 450 + 500 does not
    with pytest.raises(ValueError):
        fw.check_call(1, final=True, plan=True)


def test_planning_spend_counts_in_totals(reg):
    seed(reg)
    a = TokenFirewall(reg, CAPS, 50_000, "t", system_tokens=100, task_tokens=20)
    b = TokenFirewall(reg, CAPS, 50_000, "t", system_tokens=100, task_tokens=20)
    b.check_call(300, plan=True)
    b.record_call(300, 150)
    ra, rb = a.on_plan(plan("search")), b.on_plan(plan("search"))
    assert rb.spent == b.planning_spent == 450
    assert rb.expected_total == ra.expected_total + 450
    assert rb.ceiling_total == ra.ceiling_total + 450


def test_planning_spend_stops_a_plan_that_no_longer_fits(reg):
    fw = TokenFirewall(reg, CAPS, budget=1000, task_type="t", system_tokens=100, task_tokens=20)
    fw.check_call(300, plan=True)
    fw.record_call(300, 450)               # 750 spent; next call needs 120 + 300
    assert fw.on_plan(Plan()).decision.value == "stop"


def test_planning_calls_do_not_switch_to_remaining_ratios(reg):
    seed(reg)
    for _ in range(10):
        reg.add_ratio("t", "total", 1.0)
        reg.add_ratio("t", "remaining", 3.0)
    fw = TokenFirewall(reg, CAPS, 50_000, "t", system_tokens=100, task_tokens=20)
    fw.check_call(300, plan=True)
    fw.record_call(300, 150)
    r = fw.on_plan(plan("search"))
    assert not r.high_is_fallback
    assert r.high_total == r.expected_total  # k from "total" ratios (1.0), not "remaining" (3.0)


def test_calibration_ratio_excludes_planning(reg):
    seed(reg)
    ratios = []
    for planning in (0, 2000):
        fw = TokenFirewall(reg, CAPS, 50_000, "x", system_tokens=100, task_tokens=20)
        if planning:
            fw.check_call(planning // 2, plan=True)
            fw.record_call(planning // 2, planning // 2)
        before = len(reg.ratios("x", "total"))
        run(fw, plan("search", "search"), FIXED, random.Random(0), final_output=(100, 100))
        assert fw.planning_spent == planning
        ratios.append(reg.ratios("x", "total")[0])
        assert len(reg.ratios("x", "total")) == before + 1
    assert ratios[0] == pytest.approx(ratios[1])
    assert ratios[0] == pytest.approx(1.0)  # fixed behaviour matches the seeded medians


def test_replan_calls_are_capped_counted_and_not_calibrated(reg):
    seed(reg)
    fw = TokenFirewall(reg, CAPS, 50_000, "t", system_tokens=100, task_tokens=20)
    fw.on_plan(plan("search"))
    spent = fw.spent
    fw.check_call(500, plan=True)
    fw.record_call(500, 200)
    fw.on_replan(plan("search", "search"))
    assert fw.spent == spent + 700
    assert fw.planning_spent == 0
    fw.finish("completed")
    assert reg.ratios("t", "total") == []  # re-planned runs are not clean


def test_tightened_shrinks_plan_cap():
    assert CAPS.tightened(0.5).plan_max_output_tokens == 250
    assert estimate_ceiling([], CAPS.tightened(0.5), 0, 0).total <= estimate_ceiling([], CAPS, 0, 0).total
