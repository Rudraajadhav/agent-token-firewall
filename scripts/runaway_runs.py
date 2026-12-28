"""Live runaway runs on Groq (Phase 5, question 4). See atf/runaway.py.

    .venv/bin/python scripts/runaway_runs.py --plan    # what will run, no API calls
    .venv/bin/python scripts/runaway_runs.py           # run (resumable, paced like the batch)

15 runs, about 150 requests. Every run uses a fresh snapshot of atf.db, so
atf.db is never written; results go to runs/runaway.jsonl. Run it on a day
without a batch: it shares the rolling 24 h budget in runs/state.json.
"""
import argparse
import logging
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from atf import Caps, Registry  # noqa: E402
from atf.batch import check_drift  # noqa: E402
from atf.dashboard.data import snapshot  # noqa: E402
from atf.demo_tools import demo_tools  # noqa: E402
from atf.groq_setup import load_key  # noqa: E402
from atf.langgraph_adapter import FirewalledAgent, RateLimitExhausted  # noqa: E402
from atf.ratelimit import RateLimiter, limited_groq_llm  # noqa: E402
from atf.runaway import SCENARIOS, run_runaways, variant_id, worst_case_tokens  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--ledger", default=str(ROOT / "runs" / "runaway.jsonl"))
    ap.add_argument("--batch-ledger", default=str(ROOT / "runs" / "ledger.jsonl"),
                    help="where a drift event is recorded, as in the batch")
    ap.add_argument("--state", default=str(ROOT / "runs" / "state.json"))
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--plan", action="store_true", help="list the runs and stop")
    args = ap.parse_args()

    if args.plan:
        for sc in SCENARIOS:
            print(f"{sc.key} ({sc.task_type}, budget {sc.budget:,}):")
            for i, t in enumerate(sc.tasks):
                print(f"  {variant_id(sc, i)}  {t}")
        print(f"\nAt most {worst_case_tokens():,} tokens if every run used its whole budget.")
        return 0

    load_key(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="  %(levelname)s %(message)s")
    limiter = RateLimiter(state_path=args.state)
    tmp = Path(tempfile.mkdtemp(prefix="atf-runaway-"))
    reg = Registry(snapshot(args.db, tmp))          # replaced by a fresh snapshot for each run
    try:
        agent = FirewalledAgent(reg, demo_tools(), Caps(), llm_factory=limited_groq_llm(limiter),
                                s_cache_path=None)
    except RateLimitExhausted as e:
        print(f"No requests left today ({e}). Run again tomorrow.")
        return 1
    finally:
        reg.close()
    # The same model and measurements as the calibration runs, or nothing runs.
    diffs = check_drift(agent, args.state, args.batch_ledger)
    if diffs:
        print("Measurements changed since the baseline (possible model change):")
        for d in diffs:
            print("  " + d)
        print("Nothing was run. Check with scripts/batch_runs.py --accept-drift first.")
        return 2

    result = run_runaways(agent, args.db, args.ledger, limiter=limiter, max_runs=args.max_runs)
    print(f"\n{result.runs} runs, stopped by: {result.stopped_by}; outcomes {result.outcomes}")
    print(f"last 24 h: {limiter.requests_today()} requests, "
          f"{limiter.tokens_last_24h():,}/{limiter.daily_token_limit:,} tokens")
    print("Next: .venv/bin/python scripts/evaluate.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
