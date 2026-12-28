"""Read the evaluation inputs: the ledger and atf.db (opened read-only).

Used by scripts/evaluate.py and the dashboard's Results view. Never writes.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .batch import last_rewarm, read_ledger, run_entries
from .evaluation import WARMUP_PREFIX


def load(db_path: Path, ledger_path: Path):
    """(runs, steps per run id, start of each type's current calibration window)."""
    ledger = read_ledger(ledger_path)
    runs = run_entries(ledger)
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)   # never writes
    conn.row_factory = sqlite3.Row
    try:
        steps: dict[str, list[dict]] = {}
        for r in conn.execute("SELECT run_id, step_id, tool, predicted_tokens, actual_tokens, "
                              "spent_after, projected_total, decision FROM step_log ORDER BY id"):
            steps.setdefault(r["run_id"], []).append(dict(r))
        since = {}
        for t in {e["task_type"] for e in runs}:
            row = conn.execute("SELECT MAX(archived_at) FROM calibration_archive WHERE task_type IN (?, ?)",
                               (t, WARMUP_PREFIX + t)).fetchone()
            since[t] = max(row[0] or 0.0, last_rewarm(ledger, t))
    finally:
        conn.close()
    return runs, steps, since


def previous_resets(db_path: Path, since: dict[str, float]) -> dict[str, float]:
    """Per type, when the calibration window before the current one began:
    the reset before the latest one. Types reset only once are left out."""
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        out = {}
        for t, start in since.items():
            row = conn.execute("SELECT MAX(archived_at) FROM calibration_archive WHERE task_type IN (?, ?) "
                               "AND archived_at < ?", (t, WARMUP_PREFIX + t, start - 1)).fetchone()
            if row[0]:
                out[t] = row[0]
        return out
    finally:
        conn.close()


def load_runaways(path: Path) -> list[dict]:
    return run_entries(read_ledger(path)) if path.exists() else []
