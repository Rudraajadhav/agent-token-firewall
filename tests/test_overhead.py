"""Overhead terms in the cost model: the Ceiling must stay a true upper bound."""
import random

import pytest

from atf import Caps, Overhead, Plan, PlanStep, Registry, TokenFirewall
from atf.estimator import StepParams, simulate
from atf.simulate import ToolBehaviour, run
from atf.tiers import build_tiers

CAPS = Caps(max_output_tokens=200, max_calls_per_step=3, tool_output_limit=400,
            final_max_output_tokens=300, plan_max_output_tokens=500)


def plan(*tools, optional=()):
    return Plan(steps=[PlanStep(step_id=i + 1, tool=t, input_description="x",
                                required=(i + 1) not in optional) for i, t in enumerate(tools)])


def test_simulate_with_overhead_matches_hand_calculation():
    # S=10, Q=5, h_step=4, h_call=3, h_final=2. Step: 2 calls, t=20, o=7. Final o=3.
    # C=4 ; call 1: (15+4)+7=26, C=4+30=34 ; call 2: (15+34)+7=56, C=64
    # C=66 ; final: (15+66)+3=84
    est = simulate([StepParams("a", 2, 20, 7)], S=10, Q=5, C=0, final_output=3,
                   overhead=Overhead(step=4, call=3, final=2))
    assert est.per_step == [82]
    assert est.final_call == 84
    assert est.total == 166


def test_zero_overhead_is_the_phase1_model():
    p = [StepParams("a", 2, 20, 7)]
    assert simulate(p, 10, 5, 0, 3).total == simulate(p, 10, 5, 0, 3, Overhead()).total == 143


def test_overhead_rejects_negative_values():
    with pytest.raises(ValueError):
        Overhead(call=-1)


def test_tiers_stay_monotone_with_overhead():
    oh = Overhead(step=40, call=25, final=30)
    tiers = build_tiers(plan("a", "b", "c", optional=(2,)).steps, CAPS, 100, 50, 0, oh)
    ceilings = [t.ceiling_remaining for t in tiers]
    assert ceilings == sorted(ceilings, reverse=True)
    assert tiers[3].ceiling_remaining == 100 + 50 + 30 + CAPS.tightened(0.5).final_max_output_tokens


def test_overhead_raises_ceiling_and_expected(tmp_path):
    reg = Registry(tmp_path / "r.db")
    base = TokenFirewall(reg, CAPS, 10**6, "t", 100, 20).on_plan(plan("a", "a"))
    more = TokenFirewall(reg, CAPS, 10**6, "t", 100, 20,
                         overhead=Overhead(step=10, call=5, final=7)).on_plan(plan("a", "a"))
    assert more.ceiling_total > base.ceiling_total
    assert more.expected_total > base.expected_total
    reg.close()


def test_decision_rule_counts_next_step_overhead(tmp_path):
    reg = Registry(tmp_path / "r.db")
    # Without overhead the first call (120 + 200) fits 320; with h_step=1 it does not.
    ok = TokenFirewall(reg, CAPS, 320, "t", 100, 20).on_plan(plan("a"))
    stop = TokenFirewall(reg, CAPS, 320, "t", 100, 20, overhead=Overhead(step=1)).on_plan(plan("a"))
    assert "Hard cap" not in ok.reason
    assert stop.decision.value == "stop"
    reg.close()


@pytest.mark.parametrize("seed_", range(200))
def test_ceiling_is_never_below_actual_usage(tmp_path, seed_):
    """At Tier 0 with no re-plan, the Ceiling from on_plan bounds the actual spend."""
    rng = random.Random(seed_)
    reg = Registry(tmp_path / f"{seed_}.db")
    oh = Overhead(step=rng.randint(0, 80), call=rng.randint(0, 40), final=rng.randint(0, 60))
    S = rng.randint(50, 500)
    fw = TokenFirewall(reg, CAPS, 10**7, "t", system_tokens=S,
                       task_tokens=rng.randint(5, 100), overhead=oh,
                       typical_overhead=Overhead(step=rng.randint(0, 100), call=rng.randint(0, 50),
                                                 final=rng.randint(0, 80)),
                       step_overhead_fn=lambda s: rng.randint(0, 120),
                       final_system_tokens=rng.randint(10, S),
                       step_system_fn=lambda s, sizes={"a": rng.randint(10, 600),
                                                       "b": rng.randint(10, 600)}: sizes[s.tool],
                       tool_output_hint_fn=lambda s: rng.choice([None, rng.randint(0, 9000)]))
    planning = rng.randint(0, 2000)
    if planning:
        fw.check_call(planning // 2, plan=True)
        fw.record_call(planning // 2, planning - planning // 2)
    wild = {"a": ToolBehaviour(calls=(1, 9), tool_output=(0, 5000), llm_output=(0, 5000)),
            "b": ToolBehaviour(calls=(1, 2), tool_output=(0, 50), llm_output=(0, 50))}
    p = plan(*[rng.choice("ab") for _ in range(rng.randint(0, 6))])
    first = []
    keep_going = lambda r: next(o for o in r.options if o.kind == "continue")
    original_on_plan = fw.on_plan
    fw.on_plan = lambda pl: first.append(original_on_plan(pl)) or first[0]
    outcome = run(fw, p, wild, rng, on_pause=keep_going, final_output=(0, 5000))
    assert outcome == "completed"
    assert fw.tier == 0 and not fw.replanned
    assert first[0].ceiling_total >= fw.spent
    reg.close()


# ---- Expected uses typical values (the Expected-bias fix) -------------------
def test_expected_adds_tool_output_only_on_calls_that_use_a_tool():
    # 3 calls, t=100, o=10, S+Q=15, no overhead: tool output after calls 1-2 only.
    # c1: 15+10=25, C=110 ; c2: 15+110+10=135, C=220 ; c3: 15+220+10=245, C=230 ; final 15+230+0
    every = simulate([StepParams("a", 3, 100, 10)], 10, 5, 0, 0)
    typical = simulate([StepParams("a", 3, 100, 10, tool_calls=2)], 10, 5, 0, 0)
    assert typical.per_step == [25 + 135 + 245] and typical.final_call == 245
    assert every.total - typical.total == 100       # one fewer tool output, re-sent in the final call


def test_final_call_uses_its_own_system_size():
    a = simulate([], 300, 20, 0, 50)
    b = simulate([], 300, 20, 0, 50, S_final=120)
    assert a.total - b.total == 180


def test_expected_uses_typical_overheads_and_ceiling_the_bounds(tmp_path):
    reg = Registry(tmp_path / "r.db")
    for _ in range(10):
        reg.add_sample("a", "calls_per_step", 2)
        reg.add_sample("a", "tool_output_tokens", 200)
        reg.add_sample("a", "llm_output_tokens", 40)
        reg.add_sample("__final__", "llm_output_tokens", 60)
    bound = Overhead(step=90, call=9, final=30)
    old = TokenFirewall(reg, CAPS, 10**6, "t", 300, 20, overhead=bound).on_plan(plan("a", "a"))
    new = TokenFirewall(reg, CAPS, 10**6, "t", 300, 20, overhead=bound,
                        typical_overhead=Overhead(step=0, call=3, final=25),
                        step_overhead_fn=lambda s: 20,
                        final_system_tokens=110).on_plan(plan("a", "a"))
    assert new.expected_total < old.expected_total                 # typical, not worst case
    assert new.ceiling_total == old.ceiling_total - (300 - 110)    # bounds kept; final call smaller
    assert new.expected_total <= new.high_total <= new.ceiling_total
    reg.close()


def test_typical_values_are_clamped_to_the_bounds(tmp_path):
    reg = Registry(tmp_path / "r.db")
    bound = Overhead(step=10, call=2, final=5)
    fw = TokenFirewall(reg, CAPS, 10**6, "t", 100, 20, overhead=bound,
                       typical_overhead=Overhead(step=50, call=50, final=50),
                       step_overhead_fn=lambda s: 999)
    assert fw.typical_overhead == bound
    assert fw._step_overhead_fn(PlanStep(step_id=1, tool="a", input_description="x")) == 10
    r = fw.on_plan(plan("a"))
    assert r.expected_total <= r.ceiling_total
    reg.close()
