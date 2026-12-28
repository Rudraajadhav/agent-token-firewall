"""Turn adapter events into what the dashboard shows. Pure: no Streamlit.

The page keeps the list of events it has received and calls `build_view`;
everything on screen comes from the returned View.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from ..firewall import Decision, Option, Report
from ..groq_setup import explain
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
    notes: list[str] = field(default_factory=list)   # repairs, repeated reads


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
    problem: str | None = None    # why planning failed, when the provider said
    waiting: int | None = None    # seconds the run is waiting for the provider's rate limit
    story: list[str] = field(default_factory=list)   # what the firewall did, in plain words
    repairs: int = 0          # rejected model outputs repaired and used
    repeat_reads: int = 0     # repeated reads answered with a short note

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
    view.waiting = d["seconds"] if kind == "wait" else None
    if kind in ("plan", "replan", "step", "choice", "pause"):
        view.numbers = Numbers.of(d["report"])
    if kind == "plan":
        view.first = view.numbers
        _sync_steps(view, d)
        _checkpoint(view, "plan")
        n = view.numbers
        tools = ", ".join(s.tool for s in d["steps"])
        made = (f"Made a plan with {len(d['steps'])} step{'s' * (len(d['steps']) != 1)} ({tools})"
                if d["steps"] else "Decided to answer directly, with no tools")
        view.story.append(f"{made}. Predicted about {n.expected:,} tokens, " + (
            f"and no more than {n.high:,} in 9 runs out of 10." if not n.high_is_fallback else
            f"and at most {n.ceiling:,} (not enough history yet for a tighter bound).")
            + (" That is over the budget, so it paused." if n.decision == Decision.PAUSE.value else ""))
    elif kind == "replan":
        _sync_steps(view, d, change="replaced")
        _checkpoint(view, "re-plan")
        view.story.append(f"The agent asked to re-plan; the new plan has {len(d['steps'])} "
                          f"step{'s' * (len(d['steps']) != 1)} and the projection was redone.")
    elif kind == "step_start":
        for row in view.steps:
            if row.step_id == d["step_id"]:
                row.status = "running"
    elif kind == "step":
        obs = d["observation"]
        row = next((r for r in view.steps if r.step_id == obs.step_id), None)
        if row is not None:
            row.actual = obs.total_tokens
        _sync_steps(view, d)
        _checkpoint(view, f"after step {obs.step_id}")
        tool = f" ({row.tool})" if row else ""
        pred = f", predicted {row.predicted:,}" if row and row.predicted else ""
        n = view.numbers
        view.story.append(f"Step {obs.step_id}{tool} used {obs.total_tokens:,} tokens{pred}. "
                          f"Projected total is now {n.high:,}"
                          + (", over the budget, so it paused." if n.decision == Decision.PAUSE.value
                             else "."))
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
    elif kind == "repair":
        what = d.get("what", "output")
        if view.calls:
            view.calls[-1]["note"] = f"rejected, then repaired and used ({what})"
        view.repairs += 1
        row = next((r for r in view.steps if r.step_id == d.get("step_id")), None)
        if row is not None:
            row.notes.append("model glitch repaired")
        view.story.append(f"The model sent a malformed {what}; the provider rejected it. The "
                          "firewall repaired it and used it. The rejected call still counts at "
                          "its worst-case cost.")
    elif kind == "repeat_read":
        view.repeat_reads += 1
        row = next((r for r in view.steps if r.step_id == d.get("step_id")), None)
        if row is not None and "re-read skipped" not in row.notes:
            row.notes.append("re-read skipped")
        view.story.append(f"The model asked for {d.get('path', 'the same file')} again. It got a "
                          "short note instead of a second copy, so the file is in the "
                          "conversation only once.")
    elif kind == "pause":
        view.pause = d["report"]
    elif kind == "choice":
        view.pause = None
        opt: Option = d["option"]
        text = option_label(opt)
        if opt.kind == "raise_budget":
            text += f" to {d['new_budget']:,}"
        view.choices.append(text)
        view.story.append(f"You chose: {text}.")
        tier = f"dropped (tier {d['tier']})" if opt.kind == "tier" else None
        _sync_steps(view, d, change=tier)
        if view.numbers.decision != Decision.STOP.value:
            _checkpoint(view, "after choice")
    elif kind == "finish":
        view.outcome, view.answer, view.run_id = d["outcome"], d["answer"], d["run_id"]
        view.pause = None
        view.problem = explain(d["error"]) if d.get("error") else None
        view.story.append({"completed": "Wrote the final answer. Done.",
                           "stopped_hard_cap": "Blocked the next call: it could have crossed the "
                                               "budget. The run stopped inside the budget.",
                           "stopped": "Stopped.",
                           "planning_failed": "The agent could not make a valid plan."}
                          .get(d["outcome"], d["outcome"]))
        cut = "cut off by the hard cap" if d["outcome"] == "stopped_hard_cap" else "stopped"
        for row in view.steps:            # nothing runs after the end
            if row.status == "running":
                row.status = cut
            elif row.status == "pending":
                row.status = "not run"
    elif kind == "cancelled":
        view.outcome, view.pause = "stopped", None
        view.story.append("You stopped the run.")
        for row in view.steps:
            if row.status in ("pending", "running"):
                row.status = "stopped" if row.status == "running" else "not run"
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


def headline(view: View) -> str:
    """One plain sentence on where the run stands (the page's lead line)."""
    if view.error:
        return "The run failed before it finished."
    if view.outcome == "planning_failed":
        return "The agent could not make a plan, so nothing ran."
    n = view.numbers
    if n is None and view.outcome == "stopped":
        return "Stopped before the plan was ready."
    if n is None:
        return "The agent is planning…"
    budget = view.budget or n.budget
    if view.outcome == "stopped_hard_cap":
        return (f"Stopped at {n.spent:,} tokens. The next call could have pushed the run past "
                f"its {budget:,} budget, so the firewall blocked it.")
    if view.outcome == "stopped":
        return f"Stopped at your choice after {n.spent:,} of {budget:,} tokens."
    if view.outcome == "completed":
        f = view.final_numbers() or n
        return (f"Finished with {f.spent:,} of {budget:,} tokens. The firewall had predicted about "
                f"{f.expected:,}" + (f", and at most {f.high:,}." if not f.high_is_fallback else "."))
    if view.pause is not None:
        return (f"Paused at {view.pause.spent:,} tokens: this run could cost up to "
                f"{view.pause.high_total:,}, more than its {view.pause.budget:,} budget.")
    return (f"Running: {n.spent:,} of {budget:,} tokens spent. Expected total about "
            f"{n.expected:,}, at most {n.high:,} in 9 runs out of 10.")


OUTCOME_TEXT = {
    "completed": "Completed",
    "stopped": "Stopped",
    "stopped_hard_cap": "Stopped by the hard cap (the next call could have crossed the budget)",
    "planning_failed": "Planning failed",
}
