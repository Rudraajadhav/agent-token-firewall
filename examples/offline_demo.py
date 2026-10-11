"""Offline demo: no API keys needed.

1. Builds a registry from 30 normal simulated runs (cold start + calibration).
2. Runs a normal task: the firewall predicts and lets it through.
3. Runs a runaway task (retry loop + oversized tool output): the firewall
   pauses and switches to a cheaper tier, and the budget is never crossed.
"""
import random
import tempfile
from pathlib import Path

from atf import Caps, Decision, Plan, PlanStep, Registry, TokenFirewall
from atf.simulate import ToolBehaviour, run

CAPS = Caps(max_output_tokens=300, max_calls_per_step=3, tool_output_limit=800,
            final_max_output_tokens=400)
S, Q, BUDGET = 400, 60, 12000
PLAN = Plan(steps=[
    PlanStep(step_id=1, tool="web_search", input_description="find sources", required=True),
    PlanStep(step_id=2, tool="web_search", input_description="find more sources", required=False),
    PlanStep(step_id=3, tool="calculator", input_description="compute figures", required=True),
    PlanStep(step_id=4, tool="summarize", input_description="summarize findings", required=False),
])
NORMAL = {
    "web_search": ToolBehaviour(calls=(1, 1), tool_output=(200, 450), llm_output=(60, 140)),
    "calculator": ToolBehaviour(calls=(1, 1), tool_output=(10, 40), llm_output=(30, 70)),
    "summarize": ToolBehaviour(calls=(1, 1), tool_output=(0, 0), llm_output=(150, 260)),
}
RUNAWAY = dict(NORMAL, web_search=ToolBehaviour(calls=(3, 3), tool_output=(4000, 6000),
                                                llm_output=(250, 300)))


def show(title, r):
    print(f"\n{title}: {r.decision.value.upper()}")
    print(f"  spent={r.spent}  expected={r.expected_total}  high={r.high_total}  "
          f"ceiling={r.ceiling_total}  budget={r.budget}")
    if r.high_is_fallback:
        print("  (High fell back to Ceiling: not enough calibration data)")
    if r.reason:
        print(f"  why: {r.reason}")
    for o in r.options:
        extra = f" -> worst case {o.worst_case_total}" if o.worst_case_total else ""
        print(f"    [{o.kind}] {o.label}{extra}")


def main():
    db = Path(tempfile.mkdtemp()) / "demo.db"
    reg = Registry(db)
    rng = random.Random(42)
    for _ in range(30):
        fw = TokenFirewall(reg, CAPS, 10**6, "research", S, Q)
        run(fw, PLAN, NORMAL, rng)
    print(f"Calibrated on 30 runs ({len(reg.ratios('research', 'total'))} total-cost ratios).")

    fw = TokenFirewall(reg, CAPS, BUDGET, "research", S, Q)
    show("Normal run, before execution", fw.on_plan(PLAN))
    outcome = run(fw, PLAN, NORMAL, rng)
    print(f"  outcome={outcome}, actual={fw.spent}")

    fw = TokenFirewall(reg, CAPS, BUDGET, "research", S, Q)
    show("Runaway run, before execution", fw.on_plan(PLAN))

    def user(report):
        show("PAUSE SCREEN", report)
        tiers = [o for o in report.options if o.kind == "tier"]
        choice = tiers[0] if tiers else next(o for o in report.options if o.kind == "stop")
        print(f"  user picks: {choice.label}")
        return choice

    outcome = run(fw, PLAN, RUNAWAY, rng, on_pause=user)
    print(f"\nRunaway outcome={outcome}, actual={fw.spent}, budget={BUDGET}, "
          f"within budget={fw.spent <= BUDGET}")
    reg.close()


if __name__ == "__main__":
    main()
