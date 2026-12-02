"""One-time migration for the 2026-12-02 repeat-read note (run once on atf.db).

From 2026-12-02 a second read of the same file in one run returns a short
note instead of a second copy (file_reader metadata `dedupe`). What the agent
sees changes, so the actual cost of runs that re-read a file drops, and
file_qa's calibration ratios no longer describe the agent: archive them.

The registry samples stay: the tool's output size, the calls per step and
the output per call describe the model's own behaviour, which the note does
not change before the re-read happens. direct, web_fact and web_calc never
plan file_reader, so theirs is unchanged. The executor tool-name repair of
the same day changes no prompt and no Expected, so it needs no reset.

    .venv/bin/python scripts/migrate_2026_12_02.py --dry-run
    .venv/bin/python scripts/migrate_2026_12_02.py
"""
import argparse
import collections
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atf import Registry  # noqa: E402
from atf.batch import append_ledger  # noqa: E402

NAME = "2026-12-02 repeat-read note for file_reader"
RESET_TYPES = ["file_qa", "warmup:file_qa"]
REASON = "2026-12-02: a repeated read of the same file returns a short note (file_qa)"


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
    ratios = collections.Counter((t, kind) for t, kind in c.execute(
        f"SELECT task_type, kind FROM calibration WHERE task_type IN ({','.join('?' * len(RESET_TYPES))})",
        RESET_TYPES))
    kept = collections.Counter(t for (t,) in c.execute("SELECT task_type FROM calibration"))
    print(f"ratios to archive: {sum(ratios.values())} {dict(sorted(ratios.items()))}")
    print(f"ratios kept: { {t: n for t, n in kept.items() if t not in RESET_TYPES} }")
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    cutoff = time.time()
    with c:
        c.execute("INSERT INTO migrations (name, applied_at) VALUES (?, ?)", (NAME, cutoff))
    moved = reg.archive_calibration(before=cutoff + 1e-6, reason=REASON, task_types=RESET_TYPES)
    append_ledger(args.ledger, {"event": "calibration_reset", "types": ["file_qa"], "reason": NAME})
    print(f"Done: {moved} ratios archived; ledger: calibration_reset file_qa.")
    reg.close()


if __name__ == "__main__":
    main()
