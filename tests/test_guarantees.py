"""Core guarantees, checked on every report of many randomized runs.

The budget and Ceiling guarantees are covered by test_budget_is_never_exceeded
(test_core.py) and test_ceiling_is_never_below_actual_usage (test_overhead.py);
this file covers the ordering of the three numbers and the tier ladder.
"""
import random

import pytest

from atf import Caps, Overhead, Plan, PlanStep, Registry, TokenFirewall
from atf.registry import FINAL
from atf.simulate import ToolBehaviour, run
from atf.tiers import build_tiers

TOOLS = ("a", "b", "c")


def random_caps(rng):
    return Caps(max_output_tokens=rng.randint(1, 600), max_calls_per_step=rng.randint(1, 5),
                tool_output_limit=rng.randint(1, 3000), final_max_output_tokens=rng.randint(1, 600),
                plan_max_output_tokens=rng.randint(1, 1000))


def random_plan(rng, n=None):
    n = rng.randint(0, 7) if n is None else n
    return Plan(steps=[PlanStep(step_id=i + 1, tool=rng.choice(TOOLS), input_description="x",
                                required=rng.random() < 0.6) for i in range(n)])


def seed_registry(reg, rng):
    """Random history, including medians above the caps and ratios on both
    sides of 1 (k < 1 is the case the High floor exists for)."""
    for tool in rng.sample(TOOLS, rng.randint(0, 3)):
        for _ in range(rng.randint(1, 12)):
            reg.add_sample(tool, "calls_per_step", rng.randint(1, 9))
            reg.add_sample(tool, "tool_output_tokens", rng.randint(0, 9000))
            reg.add_sample(tool, "llm_output_tokens", rng.randint(0, 900))
            if rng.random() < 0.5:                # the optional calls-that-ran-a-tool metric
                reg.add_sample(tool, "tool_calls_per_step", rng.randint(0, 9))
    for _ in range(rng.randint(0, 12)):
        reg.add_sample(FINAL, "llm_output_tokens", rng.randint(0, 900))
    for kind in ("total", "remaining"):
        for _ in range(rng.choice([0, 5, 12, 30])):
            reg.add_ratio("t", kind, rng.lognormvariate(rng.uniform(-0.7, 0.4), 0.3))


@pytest.mark.parametrize("seed_", range(150))
def test_expected_le_high_le_ceiling_in_every_report(tmp_path, seed_):
    rng = random.Random(seed_)
    reg = Registry(tmp_path / "r.db")
    seed_registry(reg, rng)
    oh = Overhead(step=rng.randint(0, 90), call=rng.randint(0, 20), final=rng.randint(0, 40))
    S = rng.randint(10, 800)
    fw = TokenFirewall(reg, random_caps(rng), rng.randint(500, 60_000), "t",
                       system_tokens=S, task_tokens=rng.randint(1, 200), overhead=oh,
                       typical_overhead=Overhead(step=rng.randint(0, 150), call=rng.randint(0, 40),
                                                 final=rng.randint(0, 80)),
                       step_overhead_fn=lambda s: rng.randint(-5, 200),   # clamped by the firewall
                       final_system_tokens=rng.randint(1, S),
                       sample_context=rng.choice([None, "t", "other"]),
                       step_system_fn=lambda s, sizes={t: rng.randint(1, 900) for t in TOOLS}: sizes[s.tool],
                       tool_output_hint_fn=lambda s: rng.choice([None, rng.randint(0, 9000)]))
    reports = []
    for name in ("on_plan", "after_step", "on_replan", "choose"):     # record every report
        original = getattr(fw, name)
        setattr(fw, name, lambda *a, _f=original, **k: reports.append(_f(*a, **k)) or reports[-1])

    def on_pause(report):
        options = report.options
        if rng.random() < 0.3 and len(reports) < 6:      # sometimes re-plan mid-run first
            fw.on_replan(random_plan(rng, rng.randint(0, 3)))
        return rng.choice(options)

    behaviour = {t: ToolBehaviour(calls=(1, rng.randint(1, 8)), tool_output=(0, rng.randint(1, 8000)),
                                  llm_output=(0, rng.randint(1, 900))) for t in TOOLS}
    try:
        run(fw, random_plan(rng), behaviour, rng, on_pause=on_pause)
    except ValueError:
        pass          # raise_budget chosen without a new budget: the run ends there
    assert reports
    for r in reports:
        assert r.expected_total <= r.high_total <= r.ceiling_total, r
    reg.close()


@pytest.mark.parametrize("seed_", range(300))
def test_each_cheaper_tier_ceiling_is_never_above_the_one_before(seed_):
    rng = random.Random(seed_)
    plan = random_plan(rng)
    oh = Overhead(step=rng.randint(0, 120), call=rng.randint(0, 30), final=rng.randint(0, 60))
    S = rng.randint(0, 3000)
    tiers = build_tiers(plan.steps, random_caps(rng), S, rng.randint(0, 500),
                        rng.randint(0, 50_000), oh, S_final=rng.randint(0, S))
    assert [t.index for t in tiers] == [0, 1, 2, 3]
    for before, cheaper in zip(tiers, tiers[1:]):
        assert cheaper.ceiling_remaining <= before.ceiling_remaining
