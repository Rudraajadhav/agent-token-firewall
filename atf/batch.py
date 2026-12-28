"""Cold start, step 2 (design doc §12): batches of real agent runs.

- Runs are strictly sequential, so each run's Expected comes from a registry
  that did not contain it (the leakage rule calibration depends on).
- Warm-up runs are labelled `warmup:<type>`, so their ratios (priced from
  an almost empty registry, hence far too small) never enter that type's
  calibration. A type leaves warm-up when every expected tool and the final
  call have all metrics with >= MIN_CONFIDENT_SAMPLES samples *of that
  type's own*, or after `warmup_max` runs. It never goes back on its own; a
  `rewarm` ledger event (written when a type's history is retired, e.g.
  after a behaviour change) starts its warm-up again from that point.
- An append-only JSONL ledger makes batches resumable: every finished run is
  skipped next time; a run aborted by rate limits is retried.
- Each batch starts with a drift check: S and the overheads are re-measured
  and compared with a stored baseline. This is the only way to notice a
  silent model change on Groq.
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .calibration import conformal_k
from .estimator import MIN_CONFIDENT_SAMPLES
from .langgraph_adapter import FirewalledAgent, RateLimitExhausted, RunResult
from .registry import FINAL, Registry

WARMUP_PREFIX = "warmup:"
DRIFT_TOLERANCE = 2   # tokens


# ---- suite and ledger ------------------------------------------------------
def load_suite(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_ledger(path: str | Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def append_ledger(path: str | Path, entry: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), **entry}, ensure_ascii=False) + "\n")


def run_entries(ledger: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in ledger if e.get("event") == "run"]


def finished_ids(ledger: list[dict[str, Any]]) -> set[str]:
    return {e["variant"] for e in run_entries(ledger) if e["outcome"] != "aborted"}


def queue(suite: dict[str, Any], done: set[str]) -> list[tuple[str, dict[str, str]]]:
    """Round-robin over task types, so every batch covers every type."""
    lists = {t: [v for v in spec["variants"] if v["id"] not in done]
             for t, spec in suite["types"].items()}
    out = []
    for i in range(max((len(v) for v in lists.values()), default=0)):
        for t, variants in lists.items():
            if i < len(variants):
                out.append((t, variants[i]))
    return out


# ---- warm-up ---------------------------------------------------------------
def tool_is_warm(reg: Registry, tool: str, context: str | None = None) -> bool:
    """Every metric has MIN_CONFIDENT_SAMPLES samples; with `context`, they
    must be that context's own (not the tool's shared pool)."""
    st = reg.stats(tool, context)
    if st is None or st.missing or st.n < MIN_CONFIDENT_SAMPLES:
        return False
    if context is None:
        return True
    needed = {"llm_output_tokens"} if tool == FINAL else set(st.median)
    return needed <= st.contextual


def last_rewarm(ledger: list[dict[str, Any]], task_type: str) -> float:
    """Time of the latest `rewarm` event for this type (0 if none)."""
    return max((e["ts"] for e in ledger if e.get("event") == "rewarm"
                and task_type in e.get("types", [])), default=0.0)


def label_for(task_type: str, expected_tools: list[str], reg: Registry,
              ledger: list[dict[str, Any]], warmup_max: int) -> str:
    since = last_rewarm(ledger, task_type)
    runs = [e for e in run_entries(ledger) if e["task_type"] == task_type
            and e["outcome"] != "aborted" and (not since or e.get("ts", 0) > since)]
    if any(not e["label"].startswith(WARMUP_PREFIX) for e in runs):
        return task_type                                     # never back to warm-up
    warm = all(tool_is_warm(reg, t, task_type) for t in [*expected_tools, FINAL])
    if warm or len(runs) >= warmup_max:
        return task_type
    return WARMUP_PREFIX + task_type


# ---- drift -----------------------------------------------------------------
def measurements(agent: FirewalledAgent) -> dict[str, int]:
    m = {"S_exec": agent.S_exec, "S_plan": agent.S_plan, "S_final": agent.S_final,
         "overhead_step": agent.overhead.step, "overhead_call": agent.overhead.call,
         "overhead_final": agent.overhead.final,
         "typical_call": agent.typical_overhead.call, "typical_final": agent.typical_overhead.final}
    m.update({f"S_tool:{name}": s for name, s in sorted(agent.S_tool.items())})
    return m


def check_drift(agent: FirewalledAgent, state_path: str | Path, ledger_path: str | Path,
                accept: bool = False) -> list[str]:
    """Compare fresh measurements with the stored baseline. Returns the
    differences beyond DRIFT_TOLERANCE (empty if none or if accepted)."""
    state = json.loads(Path(state_path).read_text(encoding="utf-8")) if Path(state_path).exists() else {}
    now = measurements(agent)
    base = state.get("baseline")
    diffs = [] if base is None else [f"{k}: {base.get(k)} -> {v}" for k, v in now.items()
                                     if base.get(k) is None or abs(v - base[k]) > DRIFT_TOLERANCE]
    if diffs:
        append_ledger(ledger_path, {"event": "drift", "diffs": diffs, "accepted": accept})
    if base is None or accept:
        state["baseline"] = now
        Path(state_path).parent.mkdir(parents=True, exist_ok=True)
        Path(state_path).write_text(json.dumps(state, indent=1), encoding="utf-8")
        return []
    return diffs


# ---- running ---------------------------------------------------------------
def ledger_entry(task_type: str, label: str, variant: dict[str, str], r: RunResult) -> dict[str, Any]:
    f, fw = r.first_report, r.firewall
    measured = [c for c in r.calls if c.real_input is not None]
    return {
        "event": "run", "variant": variant["id"], "task_type": task_type, "label": label,
        "task": variant["task"], "outcome": r.outcome, "spent": r.spent, "budget": r.budget,
        "planning": fw.planning_spent if fw else None,
        "expected": f.expected_total if f else None, "high": f.high_total if f else None,
        "ceiling": f.ceiling_total if f else None,
        "high_is_fallback": f.high_is_fallback if f else None,
        "low_confidence": f.low_confidence_tools if f else None,
        "plan": [s.tool for s in r.plan.steps] if r.plan else None,
        "tier": fw.tier if fw else None, "replanned": fw.replanned if fw else None,
        "clean": bool(fw and r.outcome == "completed" and fw.tier == 0 and not fw.replanned),
        "calls": len(r.calls), "rejected": sum(c.error is not None for c in r.calls),
        "margin_violations": len(r.margin_violations), "plan_repairs": r.plan_repairs,
        "tool_repairs": getattr(r, "tool_repairs", 0), "repeat_reads": getattr(r, "repeat_reads", 0),
        "min_margin": min((c.est_input - c.real_input for c in measured), default=None),
        "run_id": fw.run_id if fw else None, "answer": (r.answer or "")[:300],
    }


@dataclass
class BatchResult:
    runs: int = 0
    stopped_by: str = "suite finished"
    outcomes: dict[str, int] = field(default_factory=dict)


# Extra room per run beyond its budget: the limiter's own per-call estimate
# can differ slightly from the firewall's.
RUN_MARGIN = 2_000


def run_batch(agent: FirewalledAgent, reg: Registry, suite: dict[str, Any],
              ledger_path: str | Path, budget: int = 20_000, max_runs: int | None = None,
              warmup_max: int = 15, log: Callable[[str], None] = print,
              limiter: Any = None) -> BatchResult:
    """A task type's `budget` in the suite overrides `budget`. With `limiter`,
    a run starts only if a whole run fits in the daily token budget. The firewall's hard cap guarantees a run never spends more
    than `budget`, so the batch stops cleanly between runs, never mid-run."""
    result = BatchResult()
    for task_type, variant in queue(suite, finished_ids(read_ledger(ledger_path))):
        if max_runs is not None and result.runs >= max_runs:
            result.stopped_by = f"--max-runs {max_runs}"
            break
        run_budget = suite["types"][task_type].get("budget", budget)
        if limiter is not None and limiter.tokens_left() < run_budget + RUN_MARGIN:
            result.stopped_by = (f"daily token budget: {limiter.tokens_left():,} tokens left in the "
                                 f"last 24 h, a {task_type} run may need up to "
                                 f"{run_budget + RUN_MARGIN:,}")
            break
        label = label_for(task_type, suite["types"][task_type]["expected_tools"], reg,
                          read_ledger(ledger_path), warmup_max)
        try:
            # Warm-up runs keep their own calibration label but feed the task
            # type's registry statistics.
            r = agent.run(variant["task"], budget=run_budget, task_type=label,
                          sample_context=task_type)
        except RateLimitExhausted as e:
            append_ledger(ledger_path, {"event": "run", "variant": variant["id"],
                                        "task_type": task_type, "label": label,
                                        "task": variant["task"], "outcome": "aborted",
                                        "reason": str(e)})
            result.stopped_by = f"rate limit: {e}"
            break
        entry = ledger_entry(task_type, label, variant, r)
        append_ledger(ledger_path, entry)
        result.runs += 1
        result.outcomes[r.outcome] = result.outcomes.get(r.outcome, 0) + 1
        log(f"{variant['id']:13} {label:18} {r.outcome:17} spent={r.spent:6} "
            f"expected={entry['expected']} high={entry['high']}")
    return result


# ---- report ----------------------------------------------------------------
def last_calibration_reset(reg: Registry, task_type: str) -> float:
    """When this type's ratios were last archived (0 if never). Its runs
    before that were priced by an earlier Expected. Resets can be per type."""
    row = reg.conn.execute("SELECT MAX(archived_at) FROM calibration_archive WHERE task_type IN (?, ?)",
                           (task_type, WARMUP_PREFIX + task_type)).fetchone()
    return row[0] or 0.0


def report(ledger: list[dict[str, Any]], reg: Registry, coverage: float = 0.9) -> str:
    """Progress per task type. Accuracy and coverage count only runs priced by
    the current Expected: after the last calibration reset and after the
    type's last re-warm. Run counts cover the whole ledger."""
    runs = run_entries(ledger)
    lines = []
    for task_type in sorted({e["task_type"] for e in runs}):
        mine = [e for e in runs if e["task_type"] == task_type]
        since = max(last_calibration_reset(reg, task_type), last_rewarm(ledger, task_type))
        current = [e for e in mine if e.get("ts", 0) > since]
        warm = [e for e in current if e["label"].startswith(WARMUP_PREFIX)]
        real = [e for e in current if not e["label"].startswith(WARMUP_PREFIX)]
        outcomes: dict[str, int] = {}
        for e in current:
            outcomes[e["outcome"]] = outcomes.get(e["outcome"], 0) + 1
        ratios = reg.ratios(task_type, "total")
        k = conformal_k(ratios, coverage)
        clean = [e for e in real if e.get("clean")]
        calibrated = [e for e in clean if not e["high_is_fallback"]]
        covered = sum(e["spent"] <= e["high"] for e in calibrated)
        errors = [abs(e["spent"] - e["expected"]) / e["spent"] for e in clean if e["spent"]]
        bias = [e["spent"] / e["expected"] for e in clean if e["expected"]]
        when = (f"since {datetime.fromtimestamp(since):%Y-%m-%d %H:%M}" if since else "all time")
        lines += [
            f"{task_type}: {len(current)} runs {when} ({len(warm)} warm-up, {len(real)} calibration; "
            f"{len(mine) - len(current)} earlier runs not counted); outcomes {outcomes}",
            f"  calibration ratios n={len(ratios)}  k={k if k is None else round(k, 3)}  "
            f"(High needs n>=9)",
            f"  coverage: {covered}/{len(calibrated)} clean runs with a calibrated High finished at "
            f"or under it" + ("" if calibrated else " (none yet)"),
            (f"  prediction on {len(errors)} clean runs: median |actual-expected|/actual "
             f"{statistics.median(errors):.0%}, median actual/expected {statistics.median(bias):.2f}")
            if errors else "  prediction error: no clean runs yet",
        ]
    drift = [e for e in ledger if e.get("event") == "drift"]
    if drift:
        lines.append(f"drift events: {len(drift)} (last: {drift[-1]['diffs']})")
    return "\n".join(lines) or "no runs yet"
