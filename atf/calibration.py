"""High estimate via split conformal prediction.

For calibration runs i: r_i = actual_i / expected_i, where expected_i must
come from a registry built WITHOUT run i (otherwise the ratios are too
optimistic). With n ratios and coverage q, k is the ceil((n+1)q)-th
smallest ratio, and High = k * Expected.

Claim: about q of new runs finish at or under High, provided they
resemble the calibration runs. Needs n >= 9 for q = 0.9; with less data
we return None and the caller falls back to the Ceiling.
"""
from __future__ import annotations

import math


def conformal_k(ratios: list[float], q: float = 0.9) -> float | None:
    if not 0 < q < 1:
        raise ValueError("q must be in (0, 1)")
    n = len(ratios)
    rank = math.ceil((n + 1) * q)
    if n == 0 or rank > n:
        return None
    return sorted(ratios)[rank - 1]


def min_runs_needed(q: float = 0.9) -> int:
    n = 1
    while math.ceil((n + 1) * q) > n:
        n += 1
    return n


def high_estimate(expected: int, ceiling: int, k: float | None) -> tuple[int, bool]:
    """Return (high, is_fallback).

    High is clamped to the Ceiling: the actual cost can never exceed the
    Ceiling, so clamping never reduces coverage.
    """
    if k is None:
        return ceiling, True
    return min(ceiling, math.ceil(k * expected)), False
