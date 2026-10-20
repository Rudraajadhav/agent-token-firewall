"""Re-warm file_qa and web_calc after step-only tool binding (2026-10-20).

Step-only binding removed the calculator detours: file and search steps now
take 2 calls, but the 2026-10-17 samples of these two types recorded 3. This
script (run once; it records itself):
1. re-tags those types' samples as `<type>@pre-2026-10-19`. They are kept and
   stay in each tool's shared pool, but no longer count as the type's own
   statistics;
2. appends a `rewarm` event to the ledger, so both types run as warm-up (their
   ratios stay out of calibration) until each has 5 fresh samples of its own
   per metric.

    .venv/bin/python scripts/rewarm_2026_10_20.py --dry-run
    .venv/bin/python scripts/rewarm_2026_10_20.py
"""
import argparse
from pathlib import Path

from atf import Registry
from atf.batch import append_ledger

ROOT = Path(__file__).resolve().parent.parent
NAME = "2026-10-20 re-warm file_qa and web_calc"
TYPES = ("file_qa", "web_calc")
SUFFIX = "@pre-2026-10-19"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--ledger", default=str(ROOT / "runs" / "ledger.jsonl"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    reg = Registry(args.db)
    c = reg.conn
    c.execute("CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY, applied_at REAL NOT NULL)")
    if c.execute("SELECT 1 FROM migrations WHERE name = ?", (NAME,)).fetchone():
        print(f"Already applied: {NAME}. Nothing to do.")
        return
    counts = {t: c.execute("SELECT COUNT(*) FROM samples WHERE context = ?", (t,)).fetchone()[0]
              for t in TYPES}
    print(f"samples to re-tag as '<type>{SUFFIX}': {counts}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return
    import time
    with c:
        for t in TYPES:
            c.execute("UPDATE samples SET context = ? WHERE context = ?", (t + SUFFIX, t))
        c.execute("INSERT INTO migrations (name, applied_at) VALUES (?, ?)", (NAME, time.time()))
    append_ledger(args.ledger, {"event": "rewarm", "types": list(TYPES), "reason": NAME})
    print(f"Done: re-tagged {sum(counts.values())} samples; ledger: rewarm {list(TYPES)}.")
    reg.close()


if __name__ == "__main__":
    main()
