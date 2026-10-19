"""Tool Registry and run log, stored in SQLite.

Stores observed token counts per tool so the estimator can use medians
(Expected) and 90th percentiles. Also stores calibration ratios
(actual / expected) used to compute the High estimate, and the
predicted-vs-actual log for every run and step.

Samples carry a `context` (the task type): the same tool can behave very
differently in different tasks (web_search takes 2 calls per step in
web_fact, 3 in web_calc). `stats(tool, context)` uses the context's own
samples for a metric once it has MIN_CONTEXT_SAMPLES of them, otherwise
all of the tool's samples. Deterministic tools also keep their output size
per input (`tool_inputs`), so a known input is priced exactly.
"""
from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

METRICS = ("tool_output_tokens", "llm_output_tokens", "calls_per_step")
FINAL = "__final__"  # pseudo-tool for the final-answer call
MIN_CONTEXT_SAMPLES = 5  # a context's own samples are used from this many on

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool TEXT NOT NULL,
    metric TEXT NOT NULL,
    value INTEGER NOT NULL CHECK (value >= 0),
    created_at REAL NOT NULL,
    context TEXT                                  -- task type; NULL = seeds / unknown
);
CREATE INDEX IF NOT EXISTS idx_samples ON samples(tool, metric, id);

-- Output size per input for deterministic tools (same input, same output).
CREATE TABLE IF NOT EXISTS tool_inputs (
    tool TEXT NOT NULL,
    input_key TEXT NOT NULL,
    output_tokens INTEGER NOT NULL CHECK (output_tokens >= 0),
    updated_at REAL NOT NULL,
    PRIMARY KEY (tool, input_key)
);

-- Ratios retired by a calibration reset (Expected changed, so they no
-- longer measure the current model). Kept for the record, never used.
CREATE TABLE IF NOT EXISTS calibration_archive (
    id INTEGER PRIMARY KEY,
    task_type TEXT NOT NULL,
    kind TEXT NOT NULL,
    ratio REAL NOT NULL,
    created_at REAL NOT NULL,
    archived_at REAL NOT NULL,
    reason TEXT NOT NULL
);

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
    contextual: frozenset[str] = frozenset()  # metrics computed from the context's own samples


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
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(samples)")}
        if "context" not in cols:             # databases from before 2026-10-19
            self.conn.execute("ALTER TABLE samples ADD COLUMN context TEXT")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_ctx "
                          "ON samples(tool, metric, context, id)")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---- samples -------------------------------------------------------
    def add_sample(self, tool: str, metric: str, value: int, context: str | None = None) -> None:
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
        self.conn.execute(
            "INSERT INTO samples (tool, metric, value, created_at, context) VALUES (?, ?, ?, ?, ?)",
            (tool, metric, int(value), time.time(), context),
        )
        self.conn.commit()

    def _recent(self, tool: str, metric: str, context: str | None = None) -> list[int]:
        """Most recent `window` values; with `context`, only that context's."""
        if context is None:
            sql, args = "SELECT value FROM samples WHERE tool = ? AND metric = ?", (tool, metric)
        else:
            sql = "SELECT value FROM samples WHERE tool = ? AND metric = ? AND context = ?"
            args = (tool, metric, context)
        rows = self.conn.execute(sql + " ORDER BY id DESC LIMIT ?", (*args, self.window)).fetchall()
        return sorted(r[0] for r in rows)

    def stats(self, tool: str, context: str | None = None) -> ToolStats | None:
        """Median and p90 per metric that has data; None if no metric has data.

        With `context`, a metric uses that context's samples once it has
        MIN_CONTEXT_SAMPLES of them, otherwise all of the tool's samples.
        Metrics without data are listed in `missing`; the estimator uses
        their cap and marks the tool low confidence.
        """
        median, p90, counts, missing, contextual = {}, {}, [], set(), set()
        for metric in METRICS:
            if tool == FINAL and metric != "llm_output_tokens":
                median[metric] = p90[metric] = 0.0 if metric == "tool_output_tokens" else 1.0
                continue
            vals = self._recent(tool, metric, context) if context is not None else []
            if len(vals) >= MIN_CONTEXT_SAMPLES:
                contextual.add(metric)
            else:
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
                         missing=frozenset(missing), contextual=frozenset(contextual))

    # ---- per-input sizes of deterministic tools ---------------------------
    def record_input_size(self, tool: str, input_key: str, output_tokens: int) -> None:
        self.conn.execute(
            "INSERT INTO tool_inputs (tool, input_key, output_tokens, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(tool, input_key) DO UPDATE SET output_tokens = excluded.output_tokens, "
            "updated_at = excluded.updated_at",
            (tool, input_key, int(output_tokens), time.time()),
        )
        self.conn.commit()

    def input_size(self, tool: str, input_key: str) -> int | None:
        row = self.conn.execute("SELECT output_tokens FROM tool_inputs WHERE tool = ? AND input_key = ?",
                                (tool, input_key)).fetchone()
        return None if row is None else row[0]

    # ---- calibration reset ---------------------------------------------------
    def archive_calibration(self, before: float, reason: str) -> int:
        """Move every ratio created before `before` (a Unix time) to
        calibration_archive. Returns how many were moved."""
        now = time.time()
        with self.conn:
            moved = self.conn.execute(
                "INSERT INTO calibration_archive (id, task_type, kind, ratio, created_at, archived_at, reason) "
                "SELECT id, task_type, kind, ratio, created_at, ?, ? FROM calibration WHERE created_at < ?",
                (now, reason, before)).rowcount
            self.conn.execute("DELETE FROM calibration WHERE created_at < ?", (before,))
        return moved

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
