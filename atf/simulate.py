"""A fake agent that follows the cost model, for tests and offline demos.

It does exactly what the real LangGraph executor must do: check the hard
cap before every call, cap calls per step, truncate tool outputs, cap LLM
outputs, and report real usage after each step. No API calls.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .firewall import Decision, HardCapReached, StepObservation, TokenFirewall
from .plan import Plan


@dataclass
class ToolBehaviour:
    calls: tuple[int, int] = (1, 1)            # min/max LLM calls the step wants
    tool_output: tuple[int, int] = (100, 300)  # raw tool output tokens
    llm_output: tuple[int, int] = (80, 200)    # LLM output tokens the model wants


def run(fw: TokenFirewall, plan: Plan, behaviour: dict[str, ToolBehaviour],
        rng: random.Random, on_pause=None, final_output: tuple[int, int] = (100, 300)) -> str:
    """Execute a plan under the firewall. `on_pause(report)` returns an Option;
    default is to stop. Returns the outcome string."""
    report = fw.on_plan(plan)
    while True:
        if report.decision is Decision.STOP:
            outcome = "stopped_hard_cap" if "Hard cap" in report.reason else "stopped"
            fw.finish(outcome)
            return outcome
        if report.decision is Decision.PAUSE:
            opt = on_pause(report) if on_pause else next(o for o in report.options if o.kind == "stop")
            report = fw.choose(opt)
            continue
        pending = fw._pending()
        if not pending:
            break
        step = pending[0]
        b = behaviour[step.tool]
        want_calls = rng.randint(*b.calls)
        calls = min(want_calls, fw.caps.max_calls_per_step)
        total, outs, raw_tool = 0, [], 0
        C = fw.C + fw.overhead.step
        try:
            for _ in range(calls):
                inp = fw._S_of(step) + fw.Q + C
                fw.check_call(inp)
                o = min(rng.randint(*b.llm_output), fw.caps.max_output_tokens)
                t_raw = rng.randint(*b.tool_output)
                t = min(t_raw, fw.caps.tool_output_limit)
                raw_tool = max(raw_tool, t_raw)
                total += inp + o
                fw.record_call(inp, o)
                C += t + o + fw.overhead.call
                outs.append(o)
        except HardCapReached:
            fw.finish("stopped_hard_cap")
            return "stopped_hard_cap"
        report = fw.after_step(StepObservation(step.step_id, total, outs, raw_tool, C))
    inp = fw.S_final + fw.Q + fw.C + fw.overhead.final
    try:
        fw.check_call(inp, final=True)
    except HardCapReached:
        fw.finish("stopped_hard_cap")
        return "stopped_hard_cap"
    o = min(rng.randint(*final_output), fw.caps.final_max_output_tokens)
    fw.record_call(inp, o)
    fw.record_final(o)
    fw.finish("completed")
    return "completed"
