"""TokenFirewall: Plan Interceptor + Checkpoint Monitor + Logger.

Framework-agnostic core. The LangGraph adapter calls these hooks:

    fw.check_call(input_tokens, plan=True)   # planner call(s): allowed before on_plan
    fw.record_call(input_tokens, output)
    report = fw.on_plan(plan)                # before execution
    fw.check_call(input_tokens)              # before EVERY LLM call (hard cap)
    fw.record_call(input_tokens, output)     # after every LLM call (provider usage)
    report = fw.after_step(observation)      # after every step
    report = fw.on_replan(new_plan)          # if the agent re-plans
    fw.choose(option)                        # user's answer on the pause screen
    fw.record_final(...); fw.finish(...)     # end of run

Planning spend (calls recorded before on_plan) counts toward `spent` and the
hard cap, but not toward calibration: ratios are
(actual - planning) / expected_execution.

No LLM is used anywhere in here: it is arithmetic on registry numbers.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from .calibration import conformal_k, high_estimate
from .config import Caps, call_allowed
from .estimator import NO_OVERHEAD, Overhead, estimate_ceiling, estimate_expected
from .plan import Plan, PlanStep
from .registry import FINAL, Registry
from .tiers import Tier, build_tiers


class Decision(str, Enum):
    CONTINUE = "continue"
    PAUSE = "pause"
    STOP = "stop"


class HardCapReached(RuntimeError):
    """Raised by check_call when the next call could cross the budget."""


@dataclass(frozen=True)
class StepObservation:
    step_id: int
    total_tokens: int               # input + output over all calls in the step (already
                                    # added to spent via record_call)
    llm_output_tokens: list[int]    # one entry per answered LLM call in the step
    raw_tool_output_tokens: int     # before truncation (stored in the registry)
    context_tokens: int             # exact C after the step (truncated outputs included)
    rejected_calls: int = 0         # calls the provider rejected: charged at worst case in
                                    # total_tokens, but their output is unknown, so it is
                                    # never recorded as an llm_output sample
    tool_calls: int | None = None   # calls whose reply ran a tool (returned tool output);
                                    # None = not reported

    @property
    def calls(self) -> int:
        """Call attempts, rejected ones included (each used a call slot)."""
        return len(self.llm_output_tokens) + self.rejected_calls


@dataclass(frozen=True)
class Option:
    kind: str           # "continue" | "tier" | "stop" | "raise_budget"
    label: str
    tier: int | None = None
    worst_case_total: int | None = None
    suggested_budget: int | None = None


@dataclass
class Report:
    decision: Decision
    spent: int
    expected_total: int
    high_total: int
    ceiling_total: int
    budget: int
    high_is_fallback: bool
    low_confidence_tools: list[str]
    reason: str = ""
    options: list[Option] = field(default_factory=list)


class TokenFirewall:
    def __init__(self, registry: Registry, caps: Caps, budget: int, task_type: str,
                 system_tokens: int, task_tokens: int, coverage: float = 0.9,
                 run_id: str | None = None, overhead: Overhead = NO_OVERHEAD,
                 typical_overhead: Overhead | None = None,
                 step_overhead_fn: Callable[[PlanStep], int] | None = None,
                 final_system_tokens: int | None = None,
                 sample_context: str | None = None,
                 step_system_fn: Callable[[PlanStep], int] | None = None,
                 tool_output_hint_fn: Callable[[PlanStep], int | None] | None = None,
                 step_input_fn: Callable[[PlanStep], str | None] | None = None):
        """overhead: the bounds (Ceiling). typical_overhead / step_overhead_fn:
        the typical values (Expected), clamped to the bounds so Expected <=
        Ceiling. final_system_tokens: S of the final call, which is sent
        without tool schemas (default: system_tokens). sample_context: the
        registry context this run reads and writes (default: task_type).
        step_system_fn: a step's own S (default: system_tokens).
        tool_output_hint_fn: a step's known tool output size, or None.
        step_input_fn: a deterministic step's known input (a file path), or
        None; its samples are kept per input and used once there are enough."""
        self.reg, self.base_caps, self.budget = registry, caps, budget
        self.overhead = overhead
        t = typical_overhead or overhead
        self.typical_overhead = Overhead(step=min(t.step, overhead.step),
                                         call=min(t.call, overhead.call),
                                         final=min(t.final, overhead.final))
        self._step_overhead_fn = None if step_overhead_fn is None else \
            (lambda s: min(overhead.step, max(0, step_overhead_fn(s))))
        self.S_final = system_tokens if final_system_tokens is None else final_system_tokens
        self.context = task_type if sample_context is None else sample_context
        self._step_system_fn = step_system_fn
        self._hint_fn = tool_output_hint_fn
        self._input_fn = step_input_fn
        self.task_type, self.S, self.Q, self.q = task_type, system_tokens, task_tokens, coverage
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.spent = 0
        self.C = 0
        self.tier = 0
        self.caps = caps
        self.steps: list[PlanStep] = []
        self.done: set[int] = set()
        self.replanned = False
        self.observations: list[StepObservation] = []
        self.final_output: int | None = None
        self._predicted_step: dict[int, int] = {}
        self._checkpoints: list[tuple[int, int]] = []   # (spent, expected_remaining)
        self.planning_spent = 0                         # spent before on_plan
        self._expected_execution: int | None = None     # Expected at on_plan, planning excluded
        self._tiers: list[Tier] = []
        self._planned = False   # on_plan has run
        self._started = False   # execution has started (planning calls don't count)

    # ---- helpers -------------------------------------------------------
    def _pending(self) -> list[PlanStep]:
        return [s for s in self.steps if s.step_id not in self.done]

    def _project(self, reason: str = "", user_continues: bool = False) -> Report:
        pending = self._pending()
        exp = estimate_expected(pending, self.caps, self.reg, self.S, self.Q, self.C,
                                self.typical_overhead, self.S_final, self._step_overhead_fn,
                                self.context, self._hint_fn, self._step_system_fn,
                                self._occurrence, self._input_key)
        ceil = estimate_ceiling(pending, self.caps, self.S, self.Q, self.C, self.overhead,
                                self.S_final, self._step_system_fn)
        kind = "total" if not self._started else "remaining"
        k = conformal_k(self.reg.ratios(self.task_type, kind), self.q)
        high_rem, fallback = high_estimate(exp.total, ceil.total, k)
        for s, tokens in zip(pending, exp.per_step):
            self._predicted_step[s.step_id] = tokens

        report = Report(
            decision=Decision.CONTINUE, spent=self.spent,
            expected_total=self.spent + exp.total, high_total=self.spent + high_rem,
            ceiling_total=self.spent + ceil.total, budget=self.budget,
            high_is_fallback=fallback, low_confidence_tools=exp.low_confidence_tools,
            reason=reason,
        )
        self._last_expected_remaining = exp.total

        # Decision rule (design doc section 8).
        next_input = (self._S_of(pending[0]) + self.Q + self.C + self.overhead.step if pending
                      else self.S_final + self.Q + self.C + self.overhead.final)
        next_max_out = self.caps.max_output_tokens if pending else self.caps.final_max_output_tokens
        if not call_allowed(self.spent, next_input, next_max_out, self.budget):
            report.decision = Decision.STOP
            report.reason = (reason + " " if reason else "") + "Hard cap: the next call could exceed the budget."
        elif report.high_total <= self.budget or user_continues:
            report.decision = Decision.CONTINUE
        else:
            report.decision = Decision.PAUSE
            report.options = self._options(report)
        return report

    def _options(self, report: Report) -> list[Option]:
        self._tiers = build_tiers(self._pending(), self.caps, self.S, self.Q, self.C, self.overhead,
                                  self.S_final, self._step_system_fn)
        opts = [Option("continue", "Continue as planned (the hard cap still applies)",
                       worst_case_total=report.ceiling_total)]
        for t in self._tiers[1:]:
            worst = self.spent + t.ceiling_remaining
            if worst <= self.budget:
                opts.append(Option("tier", f"Tier {t.index}: {t.name} (cheaper, may be lower quality)",
                                   tier=t.index, worst_case_total=worst))
        opts.append(Option("stop", "Stop now"))
        opts.append(Option("raise_budget", "Raise the budget",
                           suggested_budget=report.high_total))
        return opts

    # ---- hooks ------------------------------------------------------------
    def on_plan(self, plan: Plan) -> Report:
        """Plan Interceptor: estimate the plan before anything runs."""
        self.steps = list(plan.steps)
        self.planning_spent = self.spent
        report = self._project()
        self._planned = True
        self._expected_execution = self._last_expected_remaining
        self.reg.start_run(self.run_id, self.task_type, self.budget,
                           report.expected_total, report.high_total, report.ceiling_total)
        return report

    def check_call(self, input_tokens: int, final: bool = False, plan: bool = False) -> None:
        """Hard cap: call before every LLM call with its exact input size.

        `plan=True` for planner and re-planner calls; they may happen before
        on_plan.
        """
        if final and plan:
            raise ValueError("a call cannot be both final and plan")
        self._started = self._started or self._planned
        if plan:
            max_out = self.caps.plan_max_output_tokens
        else:
            max_out = self.caps.final_max_output_tokens if final else self.caps.max_output_tokens
        if not call_allowed(self.spent, input_tokens, max_out, self.budget):
            raise HardCapReached(
                f"spent={self.spent}, next input={input_tokens}, max output={max_out}, "
                f"budget={self.budget}")

    def record_call(self, input_tokens: int, output_tokens: int) -> None:
        """Add one LLM call's real usage (from the provider) to spent."""
        self._started = self._started or self._planned
        self.spent += input_tokens + output_tokens

    def after_step(self, obs: StepObservation) -> Report:
        """Checkpoint Monitor: update with real usage, re-project, decide."""
        if obs.calls > self.caps.max_calls_per_step:
            raise ValueError("executor made more calls than max_calls_per_step allows")
        self._started = True
        predicted = self._predicted_step.get(obs.step_id, 0)
        self.C = obs.context_tokens
        self.done.add(obs.step_id)
        self.observations.append(obs)

        tool = next((s.tool for s in self.steps if s.step_id == obs.step_id), "?")
        reason = ""
        if predicted and obs.total_tokens > 1.5 * predicted:
            reason = (f"Step {obs.step_id} used {obs.total_tokens:,} tokens "
                      f"vs {predicted:,} expected")
            step = next((s for s in self.steps if s.step_id == obs.step_id), None)
            usual = None if step is None else self._usual_calls(step)
            if usual is not None and obs.calls > usual:
                reason += f" ({obs.calls} LLM calls vs usually {usual:g}, possible retry)"
            if obs.raw_tool_output_tokens > self.caps.tool_output_limit:
                reason += f" (tool output {obs.raw_tool_output_tokens:,} tokens, truncated)"
            reason += "."
        report = self._project(reason)
        if self._pending():
            self._checkpoints.append((self.spent, self._last_expected_remaining))
        self.reg.log_step(self.run_id, obs.step_id, tool, self.tier, predicted,
                          obs.total_tokens, self.spent, report.high_total, report.decision.value)
        return report

    def _occurrence(self, step: PlanStep) -> int:
        """The step's position among the plan's steps using the same tool
        (1 for the first web_search, 2 for the second, ...)."""
        return sum(1 for s in self.steps if s.tool == step.tool and s.step_id <= step.step_id)

    def _input_key(self, step: PlanStep) -> str | None:
        return None if self._input_fn is None else self._input_fn(step)

    def _S_of(self, step: PlanStep) -> int:
        return self.S if self._step_system_fn is None else self._step_system_fn(step)

    def _usual_calls(self, step: PlanStep) -> float | None:
        """Registry median of LLM calls per step for `tool`, or None with no
        data. A step is only called a possible retry when it made more calls
        than this: a normal step can need several (a tool call, then a
        summary). The registry holds earlier runs only, so this run's own
        steps never shift the median it is compared with."""
        st = self.reg.stats(step.tool, self.context, self._occurrence(step), self._input_key(step))
        if st is None:
            return None
        return st.median.get("calls_per_step")

    def on_replan(self, plan: Plan) -> Report:
        """New plan mid-run: re-estimate the remaining cost from the real context."""
        self.replanned = True
        self.steps = [s for s in self.steps if s.step_id in self.done] + \
                     [s for s in plan.steps if s.step_id not in self.done]
        return self._project("The agent re-planned.")

    def choose(self, option: Option, new_budget: int | None = None) -> Report:
        """Apply the user's choice from the pause screen."""
        if option.kind == "continue":
            # Continue until the next checkpoint; the hard cap still applies.
            return self._project("User chose to continue.", user_continues=True)
        if option.kind == "stop":
            return Report(Decision.STOP, self.spent, self.spent, self.spent, self.spent,
                          self.budget, False, [], "Stopped by user.")
        if option.kind == "raise_budget":
            if new_budget is None or new_budget <= self.budget:
                raise ValueError("new_budget must be larger than the current budget")
            self.budget = new_budget
            return self._project("Budget raised.")
        if option.kind == "tier":
            tier = next(t for t in self._tiers if t.index == option.tier)
            if tier.index <= self.tier:
                raise ValueError("tiers only move down")
            self.tier, self.caps = tier.index, tier.caps
            keep = {s.step_id for s in tier.steps}
            self.steps = [s for s in self.steps if s.step_id in self.done or s.step_id in keep]
            return self._project(f"Switched to Tier {tier.index}.")
        raise ValueError(f"unknown option {option.kind!r}")

    def record_final(self, output_tokens: int) -> None:
        """Mark the final-answer call's output size (usage goes via record_call)."""
        self.final_output = output_tokens

    def finish(self, outcome: str) -> None:
        """Log the run and feed the registry (after the run, so each run's
        Expected was computed from a registry that did not contain it)."""
        self.reg.finish_run(self.run_id, self.spent, outcome)
        steps = {s.step_id: s for s in self.steps}
        for o in self.observations:
            step = steps.get(o.step_id)
            if step is None:
                continue
            tool, occ, key = step.tool, self._occurrence(step), self._input_key(step)
            self.reg.add_sample(tool, "calls_per_step", o.calls, self.context, occ, key)
            self.reg.add_sample(tool, "tool_output_tokens", o.raw_tool_output_tokens, self.context, occ, key)
            for out in o.llm_output_tokens:
                self.reg.add_sample(tool, "llm_output_tokens", out, self.context, occ, key)
            if o.tool_calls is not None:
                self.reg.add_sample(tool, "tool_calls_per_step", o.tool_calls, self.context, occ, key)
        if self.final_output is not None:
            self.reg.add_sample(FINAL, "llm_output_tokens", self.final_output, self.context)

        # Calibration ratios only from clean runs: finished, original tier, no re-plan.
        clean = outcome == "completed" and self.tier == 0 and not self.replanned
        if clean and self._expected_execution:
            self.reg.add_ratio(self.task_type, "total",
                               (self.spent - self.planning_spent) / self._expected_execution)
            for spent_then, exp_rem in self._checkpoints:
                if exp_rem > 0:
                    self.reg.add_ratio(self.task_type, "remaining",
                                       (self.spent - spent_then) / exp_rem)
