"""The tier ladder: cheaper alternatives, built mechanically.

Tier 0: remaining plan, current caps.
Tier 1: same steps, tighter caps.
Tier 2: drop steps with required=False, tighter caps.
Tier 3: finalize now: only the capped final-answer call.

Each tier's ceiling is <= the previous one by construction (tighter caps
never increase any term; fewer steps never add terms). Tiers are cheaper,
not equally good, and the pause screen must say so.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Caps
from .estimator import NO_OVERHEAD, Overhead, estimate_ceiling
from .plan import PlanStep

TIGHT_FACTOR = 0.5
NAMES = {
    0: "Original plan",
    1: "Same steps, tighter limits",
    2: "Required steps only, tighter limits",
    3: "Finalize now from what we have",
}


@dataclass(frozen=True)
class Tier:
    index: int
    name: str
    steps: list[PlanStep]
    caps: Caps
    ceiling_remaining: int


def build_tiers(remaining: list[PlanStep], caps: Caps, S: int, Q: int, C: int,
                overhead: Overhead = NO_OVERHEAD, S_final: int | None = None,
                step_system_fn=None) -> list[Tier]:
    tight = caps.tightened(TIGHT_FACTOR)
    required = [s for s in remaining if s.required]
    specs = [(0, remaining, caps), (1, remaining, tight), (2, required, tight), (3, [], tight)]
    tiers = [Tier(i, NAMES[i], steps, c,
                  estimate_ceiling(steps, c, S, Q, C, overhead, S_final, step_system_fn).total)
             for i, steps, c in specs]
    for a, b in zip(tiers, tiers[1:]):
        assert b.ceiling_remaining <= a.ceiling_remaining, "tier ladder must be monotone"
    return tiers


def select_tier(tiers: list[Tier], spent: int, budget: int, current: int = 0) -> Tier | None:
    """Least-degraded tier (at or below the current one) whose worst case fits.

    Tiers only move down, so repeated selection always terminates.
    Returns None if even Tier 3 cannot fit.
    """
    for t in tiers:
        if t.index >= current and spent + t.ceiling_remaining <= budget:
            return t
    return None
