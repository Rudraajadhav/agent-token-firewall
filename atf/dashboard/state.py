"""Turn adapter events into what the dashboard shows. Pure: no Streamlit.

The page keeps the list of events it has received and calls `build_view`;
everything on screen comes from the returned View.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from ..firewall import Decision, Option, Report
from ..langgraph_adapter import Event


@dataclass
class StepRow:
    step_id: int
    tool: str
    description: str
    required: bool
    status: str = "pending"   # pending | running | done | dropped (tier N) | replaced | not run | stopped | cut off by the hard cap
    predicted: int | None = None     # frozen when the step starts
    actual: int | None = None
    low_confidence: bool = False


@dataclass
class Numbers:
    spent: int
    expected: int
    high: int
    ceiling: int
    budget: int
    high_is_fallback: bool
    low_confidence_tools: list[str]
    reason: str
    decision: str

    @classmethod
    def of(cls, r: Report) -> "Numbers":
        return cls(r.spent, r.expected_total, r.high_total, r.ceiling_total, r.budget,
                   r.high_is_fallback, list(r.low_confidence_tools), r.reason, r.decision.value)


@dataclass
class View:
    steps: list[StepRow] = field(default_factory=list)
    numbers: Numbers | None = None       # latest projection
    first: Numbers | None = None         # the upfront prediction
    spend: list[dict[str, Any]] = field(default_factory=list)        # one point per LLM call
    checkpoints: list[dict[str, Any]] = field(default_factory=list)  # projection after each decision point
    calls: list[dict[str, Any]] = field(default_factory=list)
    pause: Report | None = None
    choices: list[str] = field(default_factory=list)
    outcome: str | None = None
    answer: str | None = None
    run_id: str | None = None
    tier: int = 0
    budget: int | None = None
    error: str | None = None

    @property
    def running(self) -> bool:
        return self.outcome is None and self.error is None

    @property
    def actual(self) -> int | None:
        """Total tokens of a finished run (exact, from provider usage)."""
        return self.numbers.spent if self.outcome is not None and self.numbers else None

    def final_numbers(self) -> Numbers | None:
        """For a finished run: the upfront prediction with Spent = Actual and
        the final budget, so the strip compares actual against what was
        predicted (the last report of a stopped run collapses to Spent)."""
        if self.actual is None or self.first is None:
            return None
        return replace(self.first, spent=self.actual, budget=self.budget or self.first.budget)


def option_label(option: Option) -> str:
    if option.kind == "raise_budget":
        return "Raise the budget"
    return option.label


def _sync_steps(view: View, data: dict[str, Any], change: str | None = None) -> None:
    """Merge the firewall's current plan into the rows: add new steps, mark
    steps that disappeared, and refresh predictions of pending steps."""
    current = {s.step_id: s for s in data["steps"]}
    done = set(data["done"])
    rows = {r.step_id: r for r in view.steps}
    for row in view.steps:
        if row.step_id not in current and row.status in ("pending", "running"):
            row.status = change or "dropped"
    for sid, s in current.items():
        if sid not in rows:
            view.steps.append(StepRow(sid, s.tool, s.input_description, s.required))
    low = set((view.numbers.low_confidence_tools if view.numbers else []))
    for row in view.steps:
        if row.step_id in done:
            row.status = "done"
        if row.status == "pending" and row.step_id in data["predicted"]:
            row.predicted = data["predicted"][row.step_id]
        row.low_confidence = row.tool in low


def _checkpoint(view: View, label: str) -> None:
    n = view.numbers
    view.checkpoints.append({"call": len(view.spend), "label": label, "spent": n.spent,
                             "expected": n.expected, "high": n.high, "ceiling": n.ceiling,
                             "budget": n.budget})


def apply(view: View, event: Event) -> View:
    d = event.data
    view.tier, view.budget = d.get("tier", view.tier), d.get("budget", view.budget)
    kind = event.kind
    if kind in ("plan", "replan", "step", "choice", "pause"):
        view.numbers = Numbers.of(d["report"])
    if kind == "plan":
        view.first = view.numbers
        _sync_steps(view, d)
        _checkpoint(view, "plan")
    elif kind == "replan":
        _sync_steps(view, d, change="replaced")
        _checkpoint(view, "re-plan")
    elif kind == "step_start":
        for row in view.steps:
            if row.step_id == d["step_id"]:
                row.status = "running"
    elif kind == "step":
        obs = d["observation"]
        for row in view.steps:
            if row.step_id == obs.step_id:
                row.actual = obs.total_tokens
        _sync_steps(view, d)
        _checkpoint(view, f"after step {obs.step_id}")
    elif kind == "call":
        c = d["call"]
        if view.numbers is not None:      # Spent is exact and live; projections wait for checkpoints
            view.numbers = replace(view.numbers, spent=d["spent"])
        label = "plan" if c.kind == "plan" else "final" if c.kind == "final" else f"step {c.step_id}"
        view.spend.append({"call": len(view.spend) + 1, "spent": d["spent"], "label": label})
        view.calls.append({
            "call": len(view.calls) + 1, "kind": c.kind, "step": c.step_id,
            "est_input": c.est_input, "real_input": c.real_input,
            "output": c.output, "max_output": c.max_output,
            "margin": None if c.real_input is None else c.est_input - c.real_input,
            "note": c.error or "",
        })
    elif kind == "pause":
        view.pause = d["report"]
    elif kind == "choice":
        view.pause = None
        opt: Option = d["option"]
        text = option_label(opt)
        if opt.kind == "raise_budget":
            text += f" to {d['new_budget']:,}"
        view.choices.append(text)
        tier = f"dropped (tier {d['tier']})" if opt.kind == "tier" else None
        _sync_steps(view, d, change=tier)
        if view.numbers.decision != Decision.STOP.value:
            _checkpoint(view, "after choice")
    elif kind == "finish":
        view.outcome, view.answer, view.run_id = d["outcome"], d["answer"], d["run_id"]
        view.pause = None
        cut = "cut off by the hard cap" if d["outcome"] == "stopped_hard_cap" else "stopped"
        for row in view.steps:            # nothing runs after the end
            if row.status == "running":
                row.status = cut
            elif row.status == "pending":
                row.status = "not run"
    elif kind == "error":
        view.error = d["message"]
    return view


def build_view(events: list[Event]) -> View:
    view = View()
    for e in events:
        apply(view, e)
    return view


def outcome_caption(view: View, n: Numbers) -> str:
    """One sentence on how the run ended, against the upfront prediction."""
    high = f"the upfront High ({n.high:,})"
    if view.outcome == "stopped_hard_cap":
        return (f"Stopped by the hard cap at {n.spent:,} tokens: the next call could have "
                f"crossed the {n.budget:,} budget. The upfront High was {n.high:,}.")
    if view.outcome == "stopped":
        return f"Stopped at your choice at {n.spent:,} tokens of the {n.budget:,} budget."
    how = f"Finished after switching to Tier {view.tier}" if view.tier else "Finished"
    side = "within" if n.spent <= n.high else "above"
    return (f"{how}: {n.spent:,} tokens, {side} {high} and "
            f"{'within' if n.spent <= n.budget else 'over'} the budget ({n.budget:,}).")


OUTCOME_TEXT = {
    "completed": "Completed",
    "stopped": "Stopped",
    "stopped_hard_cap": "Stopped by the hard cap (the next call could have crossed the budget)",
    "planning_failed": "Planning failed",
}
