"""Tool Registry and run log, stored in SQLite.

Stores observed token counts per tool so the estimator can use medians
(Expected) and 90th percentiles. Also stores calibration ratios
(actual / expected) used to compute the High estimate, and the
predicted-vs-actual log for every run and step.
"""
from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

METRICS = ("tool_output_tokens", "llm_output_tokens", "calls_per_step")
FINAL = "__final__"  # pseudo-tool for the final-answer call

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool TEXT NOT NULL,
    metric TEXT NOT NULL,
    value INTEGER NOT NULL CHECK (value >= 0),
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples ON samples(tool, metric, id);

CREATE TABLE IF NOT EXISTS calibration (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_type TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('total', 'remaining')),
    ratio REAL NOT NULL CHECK (ratio > 0),
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
    budget INTEGER NOT NULL,
    expected INTEGER, high INTEGER, ceiling INTEGER,
    actual INTEGER, outcome TEXT,
    started_at REAL NOT NULL, finished_at REAL
);

-- Calls the provider rejected (e.g. a malformed tool call). They are charged
-- at their worst case (input + max_tokens) for the budget, but kept out of
-- `samples`: a worst-case charge is not an observed output size.
CREATE TABLE IF NOT EXISTS rejected_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step_id INTEGER,
    kind TEXT NOT NULL,
    tool TEXT,
    input_tokens INTEGER NOT NULL,
    max_output_tokens INTEGER NOT NULL,
    error TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS step_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    step_id INTEGER NOT NULL,
    tool TEXT NOT NULL,
    tier INTEGER NOT NULL,
    predicted_tokens INTEGER NOT NULL,
    actual_tokens INTEGER NOT NULL,
    spent_after INTEGER NOT NULL,
    projected_total INTEGER,
    decision TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


@dataclass(frozen=True)
class ToolStats:
    tool: str
    median: dict[str, float]   # only metrics that have data
    p90: dict[str, float]
    n: int                     # smallest sample count across the metrics that have data
    missing: frozenset[str] = frozenset()   # metrics with no data yet


def _quantile(sorted_vals: list[int], q: float) -> float:
    """Nearest-rank quantile (no interpolation, always an observed value)."""
    idx = max(0, math.ceil(q * len(sorted_vals)) - 1)
    return float(sorted_vals[idx])


def _median(sorted_vals: list[int]) -> float:
    n = len(sorted_vals)
    mid = n // 2
    return float(sorted_vals[mid]) if n % 2 else (sorted_vals[mid - 1] + sorted_vals[mid]) / 2


class Registry:
    def __init__(self, path: str | Path = "atf.db", window: int = 50):
        self.window = window  # use only the most recent N samples per metric
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # ---- samples -------------------------------------------------------
    def add_sample(self, tool: str, metric: str, value: int) -> None:
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
        self.conn.execute(
            "INSERT INTO samples (tool, metric, value, created_at) VALUES (?, ?, ?, ?)",
            (tool, metric, int(value), time.time()),
        )
        self.conn.commit()

    def _recent(self, tool: str, metric: str) -> list[int]:
        rows = self.conn.execute(
            "SELECT value FROM samples WHERE tool = ? AND metric = ? ORDER BY id DESC LIMIT ?",
            (tool, metric, self.window),
        ).fetchall()
        return sorted(r[0] for r in rows)

    def stats(self, tool: str) -> ToolStats | None:
        """Median and p90 per metric that has data; None if no metric has data.

        Metrics without data are listed in `missing`; the estimator uses
        their cap and marks the tool low confidence.
        """
        median, p90, counts, missing = {}, {}, [], set()
        for metric in METRICS:
            if tool == FINAL and metric != "llm_output_tokens":
                median[metric] = p90[metric] = 0.0 if metric == "tool_output_tokens" else 1.0
                continue
            vals = self._recent(tool, metric)
            if not vals:
                missing.add(metric)
                continue
            median[metric] = _median(vals)
            p90[metric] = _quantile(vals, 0.9)
            counts.append(len(vals))
        if not counts:
            return None
        return ToolStats(tool=tool, median=median, p90=p90, n=min(counts),
                         missing=frozenset(missing))

    # ---- calibration ratios -------------------------------------------
    def add_ratio(self, task_type: str, kind: str, ratio: float) -> None:
        self.conn.execute(
            "INSERT INTO calibration (task_type, kind, ratio, created_at) VALUES (?, ?, ?, ?)",
            (task_type, kind, float(ratio), time.time()),
        )
        self.conn.commit()

    def ratios(self, task_type: str, kind: str) -> list[float]:
        rows = self.conn.execute(
            "SELECT ratio FROM calibration WHERE task_type = ? AND kind = ? ORDER BY id DESC LIMIT ?",
            (task_type, kind, self.window),
        ).fetchall()
        return [r[0] for r in rows]

    # ---- run log --------------------------------------------------------
    def start_run(self, run_id: str, task_type: str, budget: int,
                  expected: int, high: int | None, ceiling: int) -> None:
        self.conn.execute(
            "INSERT INTO runs (run_id, task_type, budget, expected, high, ceiling, started_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id) DO UPDATE SET "
            "budget = excluded.budget, expected = excluded.expected, "
            "high = excluded.high, ceiling = excluded.ceiling",
            (run_id, task_type, budget, expected, high, ceiling, time.time()),
        )
        self.conn.commit()

    def log_step(self, run_id: str, step_id: int, tool: str, tier: int, predicted: int,
                 actual: int, spent_after: int, projected_total: int | None, decision: str) -> None:
        self.conn.execute(
            "INSERT INTO step_log (run_id, step_id, tool, tier, predicted_tokens, actual_tokens, "
            "spent_after, projected_total, decision, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, step_id, tool, tier, predicted, actual, spent_after, projected_total,
             decision, time.time()),
        )
        self.conn.commit()

    def log_rejected_call(self, run_id: str, step_id: int | None, kind: str, tool: str | None,
                          input_tokens: int, max_output_tokens: int, error: str | None) -> None:
        self.conn.execute(
            "INSERT INTO rejected_calls (run_id, step_id, kind, tool, input_tokens, "
            "max_output_tokens, error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, step_id, kind, tool, input_tokens, max_output_tokens, error, time.time()),
        )
        self.conn.commit()

    def rejected_calls(self, run_id: str | None = None) -> list[dict]:
        cols = ["run_id", "step_id", "kind", "tool", "input_tokens", "max_output_tokens", "error"]
        sql = f"SELECT {', '.join(cols)} FROM rejected_calls"
        rows = self.conn.execute(sql + " WHERE run_id = ? ORDER BY id" if run_id else sql + " ORDER BY id",
                                 (run_id,) if run_id else ()).fetchall()
        return [dict(zip(cols, r)) for r in rows]

    def finish_run(self, run_id: str, actual: int, outcome: str) -> None:
        self.conn.execute(
            "UPDATE runs SET actual = ?, outcome = ?, finished_at = ? WHERE run_id = ?",
            (actual, outcome, time.time(), run_id),
        )
        self.conn.commit()
