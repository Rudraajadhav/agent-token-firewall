"""One-time migration for the 2026-10-19 estimator changes (run once on atf.db).

1. Tag existing samples with their task type. `samples` had no run id, but a
   run's samples are written right after its `finish_run`, so a sample
   written within 2 s after a run finished belongs to that run. Seeded
   samples (no run) stay untagged and remain in every tool's shared pool.
2. Archive every calibration ratio: they were measured against the old
   Expected and no longer describe the current estimator. Samples are kept.

    .venv/bin/python scripts/migrate_2026_10_19.py --dry-run
    .venv/bin/python scripts/migrate_2026_10_19.py
"""
import argparse
import collections
import time
from pathlib import Path

from atf import Registry

ROOT = Path(__file__).resolve().parent.parent
NAME = "2026-10-19 sample context + calibration reset"
WINDOW = 2.0   # seconds after finish_run within which a run's samples are written
REASON = ("Expected changed on 2026-10-19 (per-task-type statistics, step-only tool binding "
          "with per-step S, file sizes looked up before the run)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    reg = Registry(args.db)           # adds the new column and tables if missing
    c = reg.conn
    c.execute("CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY, applied_at REAL NOT NULL)")
    if c.execute("SELECT 1 FROM migrations WHERE name = ?", (NAME,)).fetchone():
        print(f"Already applied: {NAME}. Nothing to do.")
        return

    runs = c.execute("SELECT task_type, finished_at FROM runs WHERE finished_at IS NOT NULL "
                     "ORDER BY finished_at").fetchall()
    tags, untagged = {}, 0
    for sid, ts in c.execute("SELECT id, created_at FROM samples WHERE context IS NULL"):
        owner = [t for t, f in runs if 0 <= ts - f < WINDOW]
        if owner:
            tags[sid] = owner[-1].removeprefix("warmup:")
        else:
            untagged += 1
    ratios = collections.Counter((t, k) for t, k in c.execute("SELECT task_type, kind FROM calibration"))

    print(f"samples to tag: {len(tags)} {dict(collections.Counter(tags.values()))}; "
          f"left untagged (seeds / unknown): {untagged}")
    print(f"calibration ratios to archive: {sum(ratios.values())}")
    for (t, k), n in sorted(ratios.items()):
        print(f"  {t:18} {k:9} {n}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    cutoff = time.time()
    with c:
        c.executemany("UPDATE samples SET context = ? WHERE id = ?", [(v, k) for k, v in tags.items()])
        c.execute("INSERT INTO migrations (name, applied_at) VALUES (?, ?)", (NAME, cutoff))
    moved = reg.archive_calibration(before=cutoff + 1e-6, reason=REASON)
    print(f"Done: tagged {len(tags)} samples, archived {moved} ratios.")
    reg.close()


if __name__ == "__main__":
    main()
