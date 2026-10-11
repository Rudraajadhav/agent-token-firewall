"""Caps and the hard-cap check.

Caps are the limits enforced in code. Because they are enforced, the
Ceiling computed from them is a true upper bound (design principle 1).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Caps:
    max_output_tokens: int = 512        # max_tokens on every LLM call
    max_calls_per_step: int = 3         # LLM calls allowed inside one step
    tool_output_limit: int = 1500       # tool outputs are truncated to this many tokens
    final_max_output_tokens: int = 512  # max_tokens for the final-answer call
    plan_max_output_tokens: int = 1024  # max_tokens for planner and re-planner calls

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")

    def tightened(self, factor: float) -> "Caps":
        """Return caps scaled down by `factor` (0 < factor <= 1).

        Never returns a cap larger than the current one, so a tier built
        from tightened caps can never have a higher ceiling.
        """
        if not 0 < factor <= 1:
            raise ValueError("factor must be in (0, 1]")
        shrink = lambda v: max(1, min(v, int(v * factor)))
        return Caps(
            max_output_tokens=shrink(self.max_output_tokens),
            max_calls_per_step=shrink(self.max_calls_per_step),
            tool_output_limit=shrink(self.tool_output_limit),
            final_max_output_tokens=shrink(self.final_max_output_tokens),
            plan_max_output_tokens=shrink(self.plan_max_output_tokens),
        )


def call_allowed(spent: int, input_tokens: int, max_output_tokens: int, budget: int) -> bool:
    """Hard cap check, run before EVERY LLM call.

    A call costs its input (S + Q + C, known before the call) plus at most
    max_output_tokens. Allowing the call only if the worst case still fits
    means the running total can never exceed the budget.
    """
    return spent + input_tokens + max_output_tokens <= budget
