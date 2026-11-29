"""One-time migration for the 2026-11-29 per-input statistics (run once on atf.db).

1. Tag file_qa's file_reader samples with the file their run read
   (`input_key`), so a known file's own read behaviour is used once it has
   enough samples. A run writes its samples right after finish_run; each
   sample is matched to the file_qa run that finished within WINDOW seconds
   before it, and keyed by the one file that run's task names. Runs whose task
   names several files are left untagged (their steps may read different files).
2. Archive the calibration ratios of file_qa only: its Expected changes.
   direct, web_fact and web_calc never plan file_reader, so theirs is unchanged.
   The samples themselves still describe the same behaviour: no re-warm.

    .venv/bin/python scripts/migrate_2026_11_29.py --dry-run
    .venv/bin/python scripts/migrate_2026_11_29.py
"""
import argparse
import collections
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atf import Registry  # noqa: E402
from atf.batch import append_ledger, read_ledger, run_entries  # noqa: E402
from atf.langgraph_adapter import _mentioned_paths  # noqa: E402

NAME = "2026-11-29 per-input statistics for file_reader"
WINDOW = 2.0
RESET_TYPES = ["file_qa", "warmup:file_qa"]
REASON = "Expected changed on 2026-11-29 for file_qa (file_reader statistics per file read)"


def plan_keys(reg: Registry, ledger: list[dict]) -> tuple[dict[int, str | None], collections.Counter]:
    """sample id -> input key (None: several files named), plus counts per key."""
    tasks = {e.get("run_id"): e.get("task", "") for e in run_entries(ledger)}
    runs = [(f, rid) for f, rid in reg.conn.execute(
        "SELECT finished_at, run_id FROM runs WHERE finished_at IS NOT NULL "
        "AND task_type IN ('file_qa', 'warmup:file_qa')")]
    keys: dict[int, str | None] = {}
    for sid, ts in reg.conn.execute("SELECT id, created_at FROM samples WHERE tool = 'file_reader' "
                                    "AND context = 'file_qa' AND input_key IS NULL ORDER BY id"):
        owner = [rid for f, rid in runs if 0 <= ts - f < WINDOW]
        if len(owner) != 1 or owner[0] not in tasks:
            raise SystemExit(f"sample {sid}: no single file_qa run in the ledger finished within "
                             f"{WINDOW}s before it ({owner}); refusing to guess")
        paths = _mentioned_paths(tasks[owner[0]])
        keys[sid] = paths[0] if len(paths) == 1 else None
    return keys, collections.Counter(keys.values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--ledger", default=str(ROOT / "runs" / "ledger.jsonl"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    reg = Registry(args.db)            # adds the input_key column if missing
    c = reg.conn
    c.execute("CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY, applied_at REAL NOT NULL)")
    if c.execute("SELECT 1 FROM migrations WHERE name = ?", (NAME,)).fetchone():
        print(f"Already applied: {NAME}. Nothing to do.")
        return
    keys, per_key = plan_keys(reg, read_ledger(args.ledger))
    ratios = collections.Counter((t, kind) for t, kind in c.execute(
        f"SELECT task_type, kind FROM calibration WHERE task_type IN ({','.join('?' * len(RESET_TYPES))})",
        RESET_TYPES))
    kept = collections.Counter(t for (t,) in c.execute("SELECT task_type FROM calibration"))
    print(f"file_reader samples to tag: {len(keys)}; by file: "
          f"{ {k or '(several files, left untagged)': n for k, n in sorted(per_key.items(), key=str)} }")
    print(f"ratios to archive: {sum(ratios.values())} {dict(sorted(ratios.items()))}")
    print(f"ratios kept: { {t: n for t, n in kept.items() if t not in RESET_TYPES} }")
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    cutoff = time.time()
    with c:
        c.executemany("UPDATE samples SET input_key = ? WHERE id = ?",
                      [(k, sid) for sid, k in keys.items() if k is not None])
        c.execute("INSERT INTO migrations (name, applied_at) VALUES (?, ?)", (NAME, cutoff))
    moved = reg.archive_calibration(before=cutoff + 1e-6, reason=REASON, task_types=RESET_TYPES)
    append_ledger(args.ledger, {"event": "calibration_reset", "types": ["file_qa"], "reason": NAME})
    print(f"Done: {sum(k is not None for k in keys.values())} samples tagged, {moved} ratios archived; "
          f"ledger: calibration_reset file_qa.")
    reg.close()


if __name__ == "__main__":
    main()
