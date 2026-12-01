"""Phase 5 evaluation report.

Reads runs/ledger.jsonl and atf.db (opened read-only) and writes
docs/evaluation.md. Offline: no API calls, nothing written to the database.

    .venv/bin/python scripts/evaluate.py
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atf.batch import last_rewarm, read_ledger, run_entries  # noqa: E402
from atf.evaluation import WARMUP_PREFIX, render  # noqa: E402


def load(db_path: Path, ledger_path: Path):
    ledger = read_ledger(ledger_path)
    runs = run_entries(ledger)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)   # never writes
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
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--ledger", default=str(ROOT / "runs" / "ledger.jsonl"))
    ap.add_argument("--runaway-ledger", default=str(ROOT / "runs" / "runaway.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "evaluation.md"))
    args = ap.parse_args()
    runs, steps, since = load(Path(args.db), Path(args.ledger))
    rl = Path(args.runaway_ledger)
    runaways = run_entries(read_ledger(rl)) if rl.exists() else []
    text = render(runs, steps, since, f"{datetime.now():%Y-%m-%d %H:%M}", runaways,
                  previous_resets(Path(args.db), since))
    Path(args.out).write_text(text)
    print(text)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
