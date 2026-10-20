"""One-time migration for the 2026-10-21 estimator changes (run once on atf.db).

1. Split web_calc's own web_search samples by position in the plan. A run
   writes its samples in step order: for each step, calls_per_step, then
   tool_output_tokens, then one llm_output_tokens per call. So within a run,
   each calls_per_step sample starts the next web_search step.
2. Archive the calibration ratios of web_calc and file_qa only (their
   Expected changes). web_fact and direct are unchanged and keep theirs.
3. file_qa's file_reader steps get a new instruction ("do not read the same
   file again"), so its post-2026-10-20 samples describe the old behaviour:
   re-tag them `file_qa@pre-2026-10-21` (kept, still in the tool's shared
   pool) and write a `rewarm` ledger event for file_qa.

    .venv/bin/python scripts/migrate_2026_10_21.py --dry-run
    .venv/bin/python scripts/migrate_2026_10_21.py
"""
import argparse
import collections
import time
from pathlib import Path

from atf import Registry
from atf.batch import append_ledger

ROOT = Path(__file__).resolve().parent.parent
NAME = "2026-10-21 position statistics + tool-call metric + file_reader hint"
WINDOW = 2.0          # a run's samples are written within this many seconds of finish_run
RESET_TYPES = ["web_calc", "file_qa", "warmup:web_calc", "warmup:file_qa"]
REASON = ("Expected changed on 2026-10-21 for web_calc (statistics by position in the plan) and "
          "file_qa (calls that returned tool output; file_reader step instruction)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--ledger", default=str(ROOT / "runs" / "ledger.jsonl"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    reg = Registry(args.db)            # adds the occurrence column if missing
    c = reg.conn
    c.execute("CREATE TABLE IF NOT EXISTS migrations (name TEXT PRIMARY KEY, applied_at REAL NOT NULL)")
    if c.execute("SELECT 1 FROM migrations WHERE name = ?", (NAME,)).fetchone():
        print(f"Already applied: {NAME}. Nothing to do.")
        return

    # 1. positions of web_calc's web_search samples
    finishes = [f for (f,) in c.execute("SELECT finished_at FROM runs WHERE finished_at IS NOT NULL "
                                        "AND task_type IN ('web_calc', 'warmup:web_calc')")]
    by_run: dict[float, list[tuple[int, str]]] = collections.defaultdict(list)
    for sid, metric, ts in c.execute("SELECT id, metric, created_at FROM samples WHERE tool = 'web_search' "
                                     "AND context = 'web_calc' ORDER BY id"):
        owner = [f for f in finishes if 0 <= ts - f < WINDOW]
        if not owner:
            raise SystemExit(f"sample {sid} has no web_calc run within {WINDOW}s; refusing to guess")
        by_run[owner[-1]].append((sid, metric))
    positions: dict[int, int] = {}
    for samples in by_run.values():
        k = 0
        for sid, metric in samples:
            if metric == "calls_per_step":
                k += 1
            positions[sid] = max(k, 1)
    per_pos = collections.Counter(positions.values())

    # 2. ratios to archive; 3. file_qa samples to re-tag
    ratios = collections.Counter((t, kind) for t, kind in c.execute(
        f"SELECT task_type, kind FROM calibration WHERE task_type IN ({','.join('?' * len(RESET_TYPES))})",
        RESET_TYPES))
    file_qa = c.execute("SELECT COUNT(*) FROM samples WHERE context = 'file_qa'").fetchone()[0]
    kept = collections.Counter(t for (t,) in c.execute("SELECT task_type FROM calibration"))

    print(f"web_calc web_search samples by position: {dict(sorted(per_pos.items()))} "
          f"(from {len(by_run)} runs)")
    print(f"ratios to archive: {sum(ratios.values())} {dict(sorted(ratios.items()))}")
    print(f"ratios kept: { {t: n for t, n in kept.items() if t not in RESET_TYPES} }")
    print(f"file_qa samples to re-tag as file_qa@pre-2026-10-21: {file_qa}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return

    cutoff = time.time()
    with c:
        c.executemany("UPDATE samples SET occurrence = ? WHERE id = ?",
                      [(pos, sid) for sid, pos in positions.items()])
        c.execute("UPDATE samples SET context = 'file_qa@pre-2026-10-21' WHERE context = 'file_qa'")
        c.execute("INSERT INTO migrations (name, applied_at) VALUES (?, ?)", (NAME, cutoff))
    moved = reg.archive_calibration(before=cutoff + 1e-6, reason=REASON, task_types=RESET_TYPES)
    append_ledger(args.ledger, {"event": "rewarm", "types": ["file_qa"], "reason": NAME})
    append_ledger(args.ledger, {"event": "calibration_reset", "types": ["web_calc", "file_qa"],
                                "reason": NAME})
    print(f"Done: {len(positions)} positions set, {file_qa} file_qa samples re-tagged, "
          f"{moved} ratios archived; ledger: rewarm file_qa, calibration_reset web_calc + file_qa.")
    reg.close()


if __name__ == "__main__":
    main()
