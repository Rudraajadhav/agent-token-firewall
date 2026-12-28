"""Phase 5 evaluation report.

Reads runs/ledger.jsonl and atf.db (opened read-only) and writes
docs/evaluation.md. Offline: no API calls, nothing written to the database.

    .venv/bin/python scripts/evaluate.py
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atf.evaluation import render  # noqa: E402
from atf.evaluation_data import load, load_runaways, previous_resets  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--ledger", default=str(ROOT / "runs" / "ledger.jsonl"))
    ap.add_argument("--runaway-ledger", default=str(ROOT / "runs" / "runaway.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "evaluation.md"))
    args = ap.parse_args()
    runs, steps, since = load(Path(args.db), Path(args.ledger))
    runaways = load_runaways(Path(args.runaway_ledger))
    text = render(runs, steps, since, f"{datetime.now():%Y-%m-%d %H:%M}", runaways,
                  previous_resets(Path(args.db), since))
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
