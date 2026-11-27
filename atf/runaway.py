"""Live runaway runs (Phase 5, question 4).

Three scenarios built to need more tokens than their budget, run on the real
agent and model. They answer: does the firewall warn before the budget is
reached, how much has been spent by then, and does the hard cap hold?

- oversized: read the 10,000-token logs/server.log on an 8,000 budget. The
  firewall sizes named files before the run, so it should warn at the plan.
- fanout: average the populations of five cities on a 10,000 budget; the plan
  has five searches.
- tight: an ordinary two-city web_calc task on 15,000, above the usual cost
  but below High, so some runs fit and some don't.

On a pause the runner always chooses "continue", so every run goes on until
it completes or the hard cap stops it: that shows both the warning and the
cap. Each run works on a fresh snapshot of atf.db, so nothing here reaches the
real registry or calibration, and every run is priced from the same state.
Results go to their own ledger (runs/runaway.jsonl), with the step log and a
per-call list copied into each entry.
"""
from __future__ import annotations

import shutil
import tempfile
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .batch import RUN_MARGIN, append_ledger, finished_ids, ledger_entry, read_ledger
from .dashboard.data import snapshot
from .langgraph_adapter import Event, FirewalledAgent, RateLimitExhausted
from .registry import Registry

LABEL_PREFIX = "runaway:"


@dataclass(frozen=True)
class Scenario:
    key: str
    task_type: str            # whose registry statistics and calibration price the run
    budget: int
    tasks: tuple[str, ...]


SERVICES = ("api", "auth", "payments", "worker", "search")
FANOUT_CITIES = (
    ("Lima", "Bogota", "Santiago", "Caracas", "Quito"),
    ("Oslo", "Helsinki", "Copenhagen", "Stockholm", "Reykjavik"),
    ("Nairobi", "Accra", "Dakar", "Kampala", "Lusaka"),
    ("Hanoi", "Manila", "Jakarta", "Bangkok", "Kuala Lumpur"),
    ("Warsaw", "Prague", "Budapest", "Vienna", "Bucharest"),
)
TIGHT_PAIRS = (("Madrid", "Rome"), ("Toronto", "Sydney"), ("Cairo", "Lagos"),
               ("Mumbai", "Dhaka"), ("Lisbon", "Athens"))

SCENARIOS = (
    Scenario("oversized", "file_qa", 8_000,
             tuple(f"Read logs/server.log and count the ERROR lines for the {s} service."
                   for s in SERVICES)),
    Scenario("fanout", "web_calc", 10_000,
             tuple(f"Search the web for the populations of {', '.join(c[:-1])} and {c[-1]}, "
                   f"then compute their average." for c in FANOUT_CITIES)),
    Scenario("tight", "web_calc", 15_000,
             tuple(f"Search the web for the populations of {a} and {b}, then compute the "
                   f"ratio of the first to the second." for a, b in TIGHT_PAIRS)),
)


def variant_id(scenario: Scenario, i: int) -> str:
    return f"{LABEL_PREFIX}{scenario.key}-{i:02d}"


def worst_case_tokens(scenarios: tuple[Scenario, ...] = SCENARIOS) -> int:
    """Upper bound on the tokens all runs can spend: every budget in full."""
    return sum(s.budget * len(s.tasks) for s in scenarios)


def continue_on_pause(report):
    return next(o for o in report.options if o.kind == "continue")


class Watcher:
    """Records the first pause of a run: where, spend then, and the projection."""

    def __init__(self) -> None:
        self.first: dict[str, Any] | None = None

    def __call__(self, event: Event) -> None:
        if event.kind != "pause" or self.first is not None:
            return
        d, r = event.data, event.data["report"]
        self.first = {"at": f"after step {max(d['done'])}" if d["done"] else "plan",
                      "spent": d["spent"], "high": r.high_total, "ceiling": r.ceiling_total,
                      "options": [o.kind if o.kind != "tier" else f"tier {o.tier}" for o in r.options]}


def _step_rows(reg: Registry, run_id: str | None) -> list[dict[str, Any]]:
    if run_id is None:
        return []
    cur = reg.conn.execute("SELECT step_id, tool, predicted_tokens, actual_tokens, spent_after, "
                           "projected_total, decision FROM step_log WHERE run_id = ? ORDER BY id",
                           (run_id,))
    names = [c[0] for c in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


@dataclass
class RunawayResult:
    runs: int = 0
    stopped_by: str = "all scenarios finished"
    outcomes: dict[str, int] = field(default_factory=dict)


def run_runaways(agent: FirewalledAgent, db_path: str | Path, ledger_path: str | Path,
                 scenarios: tuple[Scenario, ...] = SCENARIOS, limiter: Any = None,
                 max_runs: int | None = None, log: Callable[[str], None] = print) -> RunawayResult:
    """Resumable: runs already in the ledger are skipped. With `limiter`, a run
    starts only if its whole budget fits in the rolling 24 h token budget."""
    result = RunawayResult()
    done = finished_ids(read_ledger(ledger_path))
    agent.on_pause = continue_on_pause
    for sc in scenarios:
        for i, task in enumerate(sc.tasks):
            vid = variant_id(sc, i)
            if vid in done:
                continue
            if max_runs is not None and result.runs >= max_runs:
                result.stopped_by = f"--max-runs {max_runs}"
                return result
            if limiter is not None and limiter.tokens_left() < sc.budget + RUN_MARGIN:
                result.stopped_by = (f"daily token budget: {limiter.tokens_left():,} tokens left in "
                                     f"the last 24 h, the next run may need up to "
                                     f"{sc.budget + RUN_MARGIN:,}")
                return result
            tmp = Path(tempfile.mkdtemp(prefix="atf-runaway-"))
            watcher = Watcher()
            agent.on_event = watcher
            try:
                reg = Registry(snapshot(db_path, tmp))     # fresh copy: atf.db is never written
                agent.reg = reg
                with closing(reg):
                    try:
                        r = agent.run(task, budget=sc.budget, task_type=sc.task_type,
                                      sample_context=sc.task_type)
                    except RateLimitExhausted as e:
                        append_ledger(ledger_path, {"event": "run", "variant": vid, "scenario": sc.key,
                                                    "task_type": sc.task_type, "label": LABEL_PREFIX + sc.key,
                                                    "task": task, "outcome": "aborted", "reason": str(e)})
                        result.stopped_by = f"rate limit: {e}"
                        return result
                    steps = _step_rows(reg, r.firewall.run_id if r.firewall else None)
            finally:
                agent.on_event = None
                shutil.rmtree(tmp, ignore_errors=True)
            entry = ledger_entry(sc.task_type, LABEL_PREFIX + sc.key, {"id": vid, "task": task}, r)
            entry.update(scenario=sc.key, first_warning=watcher.first, steps=steps,
                         call_log=[{"kind": c.kind, "step": c.step_id, "est_input": c.est_input,
                                    "max_output": c.max_output, "input": c.real_input,
                                    "output": c.output, "rejected": c.error is not None}
                                   for c in r.calls])
            append_ledger(ledger_path, entry)
            result.runs += 1
            result.outcomes[r.outcome] = result.outcomes.get(r.outcome, 0) + 1
            w = watcher.first
            log(f"{vid:22} {r.outcome:17} spent={r.spent:6}/{sc.budget} "
                + (f"warned at {w['at']} (spent {w['spent']}, High {w['high']})" if w else "no warning"))
    return result
