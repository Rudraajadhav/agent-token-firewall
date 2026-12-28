"""Run a day's batch of real agent runs on the Groq free tier, resumably.

    .venv/bin/python scripts/batch_runs.py             # run until the suite or today's quota ends
    .venv/bin/python scripts/batch_runs.py --report    # progress, calibration and coverage only

Each start re-measures S and the overheads (~8 requests) and stops if they
moved by more than 2 tokens since the baseline (a possible silent model
change). Inspect, then re-run with --accept-drift to adopt the new values.
"""
import argparse
import logging
import sys
from pathlib import Path


from atf import Caps, Registry
from atf.batch import check_drift, load_suite, read_ledger, report, run_batch
from atf.demo_tools import demo_tools
from atf.groq_setup import load_key
from atf.langgraph_adapter import FirewalledAgent, RateLimitExhausted
from atf.ratelimit import DEFAULT_DAILY_REQUESTS, RateLimiter, limited_groq_llm

ROOT = Path(__file__).resolve().parent.parent


def continue_on_pause(report):
    # Calibration runs must finish to be useful; the hard cap still applies,
    # and continuing keeps the run at Tier 0, so it still counts as clean.
    return next(o for o in report.options if o.kind == "continue")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(ROOT / "atf.db"))
    ap.add_argument("--suite", default=str(ROOT / "tasks" / "suite.json"))
    ap.add_argument("--ledger", default=str(ROOT / "runs" / "ledger.jsonl"))
    ap.add_argument("--state", default=str(ROOT / "runs" / "state.json"))
    ap.add_argument("--budget", type=int, default=20_000, help="token budget per run")
    ap.add_argument("--max-runs", type=int, default=None)
    ap.add_argument("--daily-requests", type=int, default=DEFAULT_DAILY_REQUESTS)
    ap.add_argument("--accept-drift", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if not args.report:
        load_key(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="  %(levelname)s %(message)s")
    reg = Registry(args.db)
    limiter = RateLimiter(daily_requests=args.daily_requests, state_path=args.state)
    if args.report:
        print(report(read_ledger(args.ledger), reg))
        print(f"last 24 h: {limiter.requests_today()}/{args.daily_requests} requests, "
              f"{limiter.tokens_last_24h():,}/{limiter.daily_token_limit:,} tokens")
        return 0

    try:
        agent = FirewalledAgent(reg, demo_tools(), Caps(), llm_factory=limited_groq_llm(limiter),
                                on_pause=continue_on_pause, s_cache_path=None)
    except RateLimitExhausted as e:
        print(f"No requests left today ({e}). Run again tomorrow.")
        return 1
    diffs = check_drift(agent, args.state, args.ledger, accept=args.accept_drift)
    if diffs:
        print("Measurements changed since the baseline (possible model change):")
        for d in diffs:
            print("  " + d)
        print("Nothing was run. Inspect, then re-run with --accept-drift to adopt the new values.")
        return 2

    result = run_batch(agent, reg, load_suite(args.suite), args.ledger, budget=args.budget,
                       max_runs=args.max_runs, limiter=limiter)
    print(f"\n{result.runs} runs, stopped by: {result.stopped_by}; outcomes {result.outcomes}")
    print(f"last 24 h: {limiter.requests_today()}/{args.daily_requests} requests, "
          f"{limiter.tokens_last_24h():,}/{limiter.daily_token_limit:,} tokens\n")
    print(report(read_ledger(args.ledger), reg))
    reg.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
