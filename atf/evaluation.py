"""Phase 5 evaluation: how well the firewall predicted cost, and how it
compares with a plain reactive cutoff. Pure arithmetic over the run ledger and
the step log; nothing here calls a model or writes the registry.

Inputs (see `scripts/evaluate.py` for loading them read-only):
- `runs`: ledger run entries (`atf.batch.run_entries`);
- `steps`: run_id -> step_log rows in order, each with `spent_after` and
  `projected_total` (the High projection after that step);
- `since`: task_type -> timestamp; runs at or before it were priced by an
  earlier Expected (last calibration reset or re-warm).
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

WARMUP_PREFIX = "warmup:"
BUDGET_LEVELS = (0.5, 0.75, 1.0, 1.5, 2.0)     # replay budgets, as a fraction of actual spend


# ---- selection ---------------------------------------------------------------
def started(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs that reached the planner (an entry without `spent` never started)."""
    return [e for e in runs if "spent" in e]


def current_clean(runs: list[dict[str, Any]], since: dict[str, float]) -> list[dict[str, Any]]:
    """Clean calibration runs priced by the current Expected: completed, Tier 0,
    no re-plan, not warm-up, after the type's last reset or re-warm."""
    return [e for e in started(runs)
            if e.get("clean") and not e["label"].startswith(WARMUP_PREFIX)
            and e.get("ts", 0) > since.get(e["task_type"], 0.0)]


def planned(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs whose planner returned a plan, so they have Expected, High and Ceiling."""
    return [e for e in started(runs) if e.get("high") is not None]


def calibrated(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs whose High came from calibration ratios. Before a type has enough
    ratios, High falls back to the Ceiling (cold start)."""
    return [e for e in planned(runs) if not e["high_is_fallback"]]


def by_type(runs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for e in runs:
        out.setdefault(e["task_type"], []).append(e)
    return dict(sorted(out.items()))


# ---- small statistics --------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def quantiles(xs: list[float]) -> tuple[float, float, float]:
    """(10th percentile, median, 90th percentile), nearest-rank."""
    s = sorted(xs)
    pick = lambda q: s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]
    return (pick(0.1), statistics.median(s), pick(0.9))


# ---- Q1: Expected accuracy ---------------------------------------------------
@dataclass
class Accuracy:
    task_type: str
    n: int
    ratio_p10: float          # actual / Expected
    ratio_median: float
    ratio_p90: float
    abs_error_median: float   # |actual - Expected| / actual
    over: int                 # runs that cost less than Expected (over-predicted)
    under: int


def accuracy(clean: list[dict[str, Any]]) -> list[Accuracy]:
    out = []
    for t, rs in by_type(clean).items():
        rs = [e for e in rs if e["expected"] and e["spent"]]
        if not rs:
            continue
        ratios = [e["spent"] / e["expected"] for e in rs]
        p10, med, p90 = quantiles(ratios)
        out.append(Accuracy(t, len(rs), p10, med, p90,
                            statistics.median(abs(e["spent"] - e["expected"]) / e["spent"] for e in rs),
                            sum(r < 1 for r in ratios), sum(r > 1 for r in ratios)))
    return out


@dataclass
class StepAccuracy:
    task_type: str
    tool: str
    n: int
    ratio_median: float       # actual / predicted step tokens
    abs_error_median: float


def step_accuracy(clean: list[dict[str, Any]], steps: dict[str, list[dict[str, Any]]]) -> list[StepAccuracy]:
    groups: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for e in clean:
        for s in steps.get(e.get("run_id", ""), []):
            if s["predicted_tokens"] and s["actual_tokens"]:
                groups.setdefault((e["task_type"], s["tool"]), []).append(
                    (s["predicted_tokens"], s["actual_tokens"]))
    return [StepAccuracy(t, tool, len(v), statistics.median(a / p for p, a in v),
                         statistics.median(abs(a - p) / a for p, a in v))
            for (t, tool), v in sorted(groups.items())]


def convergence(clean: list[dict[str, Any]], steps: dict[str, list[dict[str, Any]]],
                max_checkpoints: int = 4) -> dict[str, list[tuple[int, float]]]:
    """Median |projection - actual| / actual of the High projection at the plan
    (checkpoint 0) and after each step, per type: (runs, median error)."""
    out: dict[str, list[tuple[int, float]]] = {}
    for t, rs in by_type(clean).items():
        errs: list[list[float]] = [[] for _ in range(max_checkpoints + 1)]
        for e in rs:
            proj = [e["high"]] + [s["projected_total"] for s in steps.get(e.get("run_id", ""), [])
                                  if s["projected_total"] is not None]
            for i, p in enumerate(proj[:max_checkpoints + 1]):
                errs[i].append(abs(p - e["spent"]) / e["spent"])
        out[t] = [(len(x), statistics.median(x)) for x in errs if x]
    return out


# ---- Q2: High coverage -------------------------------------------------------
@dataclass
class Coverage:
    task_type: str
    n: int                    # clean runs with a calibrated High
    covered: int              # actual <= High
    low: float                # 95% Wilson interval of covered / n
    high: float
    width_median: float       # High / Expected
    misses: list[str] = field(default_factory=list)


def coverage(clean: list[dict[str, Any]]) -> list[Coverage]:
    out = []
    for t, rs in by_type(clean).items():
        cal = [e for e in rs if not e["high_is_fallback"]]
        if not cal:
            continue
        cov = sum(e["spent"] <= e["high"] for e in cal)
        lo, hi = wilson(cov, len(cal))
        out.append(Coverage(t, len(cal), cov, lo, hi,
                            statistics.median(e["high"] / e["expected"] for e in cal if e["expected"]),
                            [e["variant"] for e in cal if e["spent"] > e["high"]]))
    return out


# ---- Q3: guarantees ----------------------------------------------------------
@dataclass
class Guarantees:
    runs: int
    over_budget: list[str]           # spent > budget (target: none)
    steps_over_budget: list[str]     # any step's spend > budget
    over_ceiling: list[str]          # clean runs with spent > Ceiling at the plan
    clean_runs: int
    margin_violations: int           # calls whose real input exceeded the estimate checked
    hard_cap_stops: list[str] = field(default_factory=list)   # stopped before crossing


def guarantees(runs: list[dict[str, Any]], steps: dict[str, list[dict[str, Any]]]) -> Guarantees:
    rs = started(runs)
    over_steps = sorted({e["variant"] for e in rs
                         for s in steps.get(e.get("run_id", ""), []) if s["spent_after"] > e["budget"]})
    clean = [e for e in rs if e.get("clean")]
    return Guarantees(len(rs), [e["variant"] for e in rs if e["spent"] > e["budget"]], over_steps,
                      [e["variant"] for e in clean if e["spent"] > e["ceiling"]], len(clean),
                      sum(e.get("margin_violations") or 0 for e in rs),
                      [e["variant"] for e in rs if e["outcome"] == "stopped_hard_cap"])


# ---- Q4 (logged runs): pauses at the real budget -----------------------------
@dataclass
class Pause:
    variant: str
    task_type: str
    at: str                   # "plan" or "step N"
    spent_at_pause: int
    projected: int
    final_spent: int
    budget: int


def pauses(runs: list[dict[str, Any]], steps: dict[str, list[dict[str, Any]]]) -> list[Pause]:
    """The first checkpoint whose High projection exceeded the run's real budget,
    on runs with a calibrated High (cold-start runs: `cold_start_pauses`)."""
    out = []
    for e in calibrated(started(runs)):
        for at, spent, proj in checkpoints(e, steps):
            if proj > e["budget"]:
                out.append(Pause(e["variant"], e["task_type"], at, spent, proj, e["spent"], e["budget"]))
                break
    return out


def cold_start_pauses(runs: list[dict[str, Any]]) -> tuple[int, int]:
    """(runs whose fallback High, the Ceiling, was over budget at the plan; runs
    with a fallback High)."""
    cold = [e for e in planned(runs) if e["high_is_fallback"]]
    return sum(e["high"] > e["budget"] for e in cold), len(cold)


# ---- Q4 (live): deliberate runaways ------------------------------------------
@dataclass
class RunawaySummary:
    scenario: str
    budget: int
    runs: int
    warned: int               # paused while spend was still under the budget
    warned_at_plan: int       # ... before any tool ran
    warned_spend_median: float | None   # spend at the first warning, as a fraction of budget
    outcomes: dict[str, int]
    over_budget: int          # spent > budget (target: 0)
    spent_max: int


def runaway_summary(entries: list[dict[str, Any]]) -> list[RunawaySummary]:
    """Per scenario, from runs/runaway.jsonl (see atf/runaway.py)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in started(entries):
        groups.setdefault(e.get("scenario", "?"), []).append(e)
    out = []
    for key, rs in groups.items():
        warned = [e for e in rs if e.get("first_warning") and e["first_warning"]["spent"] < e["budget"]]
        outcomes: dict[str, int] = {}
        for e in rs:
            outcomes[e["outcome"]] = outcomes.get(e["outcome"], 0) + 1
        out.append(RunawaySummary(
            key, rs[0]["budget"], len(rs), len(warned),
            sum(e["first_warning"]["at"] == "plan" for e in warned),
            statistics.median(e["first_warning"]["spent"] / e["budget"] for e in warned) if warned else None,
            outcomes, sum(e["spent"] > e["budget"] for e in rs), max(e["spent"] for e in rs)))
    return out


# ---- Q5: firewall vs reactive cutoff (step-level replay) ---------------------
def checkpoints(e: dict[str, Any], steps: dict[str, list[dict[str, Any]]]) -> list[tuple[str, int, int]]:
    """(label, spend so far, High projection) at the plan and after each step."""
    cps = [("plan", e.get("planning") or 0, e["high"])]
    cps += [(f"step {s['step_id']}", s["spent_after"], s["projected_total"] or 0)   # None: no projection
            for s in steps.get(e.get("run_id", ""), [])]
    return cps


@dataclass
class Replay:
    level: float
    budget: int
    reactive_stop_spend: int | None   # spend when the cutoff fired (None: finished)
    firewall: str                     # "warned", "hard_cap", "quiet"
    warned_spend: int | None          # spend at the firewall's first warning


def replay(e: dict[str, Any], steps: dict[str, list[dict[str, Any]]], level: float) -> Replay:
    """One run replayed at budget = level x actual spend.

    Reactive cutoff: checks spend after planning, after each step and after the
    final answer, and stops the first time it is over the budget; whatever it
    spent past the budget is overshoot. Checking after each call instead would
    overshoot less, so this per-step baseline is the coarser one.

    Firewall: warns (pauses) at the first checkpoint whose High projection is
    over the budget, if that comes before spend reaches the budget. Otherwise,
    if the run costs more than the budget, the hard cap stops it before the call
    that could cross it: overshoot 0 either way.
    """
    budget = max(1, round(level * e["spent"]))
    timeline = [spent for _, spent, _ in checkpoints(e, steps)] + [e["spent"]]
    stop = next((s for s in timeline if s > budget), None)
    warn = next((spent for _, spent, proj in checkpoints(e, steps)
                 if proj > budget and spent <= budget), None)
    if warn is not None:
        fw = "warned"
    elif e["spent"] > budget:
        fw = "hard_cap"
    else:
        fw = "quiet"
    return Replay(level, budget, stop, fw, warn)


@dataclass
class ReplaySummary:
    level: float
    runs: int
    reactive_finished: int
    reactive_overshoot_median: float      # tokens over budget, among runs it stopped
    reactive_overshoot_max: int
    reactive_overshoot_pct_median: float  # overshoot / budget
    firewall_warned: int
    firewall_hard_cap_only: int
    firewall_quiet: int
    warned_spend_pct_median: float | None  # spend at the first warning / budget


def replay_summary(clean: list[dict[str, Any]], steps: dict[str, list[dict[str, Any]]],
                   levels: tuple[float, ...] = BUDGET_LEVELS) -> list[ReplaySummary]:
    out = []
    for level in levels:
        rp = [replay(e, steps, level) for e in clean if e["spent"]]
        stopped = [r for r in rp if r.reactive_stop_spend is not None]
        over = [r.reactive_stop_spend - r.budget for r in stopped]
        warned = [r for r in rp if r.firewall == "warned"]
        out.append(ReplaySummary(
            level, len(rp), len(rp) - len(stopped),
            statistics.median(over) if over else 0.0, max(over, default=0),
            statistics.median(o / r.budget for o, r in zip(over, stopped)) if over else 0.0,
            len(warned), sum(r.firewall == "hard_cap" for r in rp), sum(r.firewall == "quiet" for r in rp),
            statistics.median(r.warned_spend / r.budget for r in warned) if warned else None))
    return out


# ---- before and after a cost-model change -------------------------------------
@dataclass
class Window:
    runs: int
    ratio_median: float
    abs_error_median: float
    covered: int
    calibrated: int
    width_median: float | None
    false_alarms: dict[float, int]     # replay level -> runs warned with that much to spare


def window(clean: list[dict[str, Any]], steps: dict[str, list[dict[str, Any]]],
           levels: tuple[float, ...] = (1.5, 2.0)) -> Window:
    rs = [e for e in clean if e["expected"] and e["spent"]]
    cal = calibrated(rs)
    return Window(len(rs), statistics.median(e["spent"] / e["expected"] for e in rs),
                  statistics.median(abs(e["spent"] - e["expected"]) / e["spent"] for e in rs),
                  sum(e["spent"] <= e["high"] for e in cal), len(cal),
                  statistics.median(e["high"] / e["expected"] for e in cal) if cal else None,
                  {lv: sum(replay(e, steps, lv).firewall == "warned" for e in cal) for lv in levels})


def before_after(runs: list[dict[str, Any]], steps: dict[str, list[dict[str, Any]]],
                 since: dict[str, float], previous: dict[str, float],
                 min_runs: int = 5) -> dict[str, tuple[Window, Window]]:
    """Per type whose cost model changed: its last window before the change
    (after `previous[t]`, up to `since[t]`) and the current one."""
    out = {}
    for t, prev in sorted(previous.items()):
        rs = [e for e in started(runs) if e["task_type"] == t]
        before = [e for e in current_clean(rs, {t: prev}) if e.get("ts", 0) <= since.get(t, 0.0)]
        after = current_clean(rs, since)
        if len(before) >= min_runs and len(after) >= min_runs:
            out[t] = (window(before, steps), window(after, steps))
    return out


# ---- notes -------------------------------------------------------------------
def planning_failures(runs: list[dict[str, Any]]) -> list[str]:
    """Runs whose planner never returned a valid plan (no prediction was made)."""
    return [e["variant"] for e in started(runs) if e["outcome"] == "planning_failed"]


def unusable_answers(runs: list[dict[str, Any]]) -> list[str]:
    """Completed runs whose answer is the executor's REPLAN marker, not an answer."""
    return [e["variant"] for e in started(runs)
            if e["outcome"] == "completed" and str(e.get("answer", "")).strip().upper() == "REPLAN"]


# ---- report ------------------------------------------------------------------
def _pct(x: float) -> str:
    return f"{x:.0%}"


def _list(xs: list[str]) -> str:
    return ", ".join(xs) if xs else "none"


def render(runs: list[dict[str, Any]], steps: dict[str, list[dict[str, Any]]],
           since: dict[str, float], generated: str,
           runaways: list[dict[str, Any]] | None = None,
           previous: dict[str, float] | None = None) -> str:
    clean = current_clean(runs, since)
    cal = calibrated(clean)
    g = guarantees(runs, steps)
    L = [
        "# Evaluation results",
        "",
        f"Generated {generated} by `scripts/evaluate.py` from `runs/ledger.jsonl` and `atf.db` "
        "(read-only). Method and caveats: `docs/phase5-plan.md`. Model: openai/gpt-oss-20b on Groq.",
        "",
        f"Runs logged: {g.runs}. Clean calibration runs priced by the current cost model "
        f"(question 1): {len(clean)}; of these, with a calibrated High (questions 2 and 5): {len(cal)}.",
        "",
        "## 3. Guarantees (any hit is a bug)",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Runs that spent more than their budget | {len(g.over_budget)} of {g.runs} ({_list(g.over_budget)}) |",
        f"| Steps whose running spend passed the budget | {len(g.steps_over_budget)} |",
        f"| Clean runs that spent more than the Ceiling at the plan | {len(g.over_ceiling)} of {g.clean_runs} ({_list(g.over_ceiling)}) |",
        f"| Calls whose real input exceeded the estimate the hard cap checked | {g.margin_violations} |",
        f"| Runs the hard cap stopped before they could cross the budget | {len(g.hard_cap_stops)} ({_list(g.hard_cap_stops)}) |",
        "",
        "## 1. How accurate is Expected?",
        "",
        "Actual ÷ Expected per run (1.00 = exact; below 1 = over-predicted).",
        "",
        "| Type | Runs | 10th pct | Median | 90th pct | Median error | Over / under |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in accuracy(clean):
        L.append(f"| {a.task_type} | {a.n} | {a.ratio_p10:.2f} | {a.ratio_median:.2f} | "
                 f"{a.ratio_p90:.2f} | {_pct(a.abs_error_median)} | {a.over} / {a.under} |")
    L += ["", "Per step (actual ÷ predicted step tokens):", "",
          "| Type | Tool | Steps | Median ratio | Median error |", "|---|---|---|---|---|"]
    for s in step_accuracy(clean, steps):
        L.append(f"| {s.task_type} | {s.tool} | {s.n} | {s.ratio_median:.2f} | {_pct(s.abs_error_median)} |")
    L += ["", "Gap between the High projection and the final cost, at the plan and after each step "
          "(median |High − actual| ÷ actual; runs in brackets; calibrated runs only). High sits above "
          "Expected on purpose, so the gap at the plan is partly the safety margin:", "",
          "| Type | At plan | After step 1 | After step 2 | After step 3 |", "|---|---|---|---|---|"]
    for t, cps in convergence(cal, steps).items():
        cells = [f"{_pct(err)} ({n})" for n, err in cps] + ["–"] * (4 - len(cps))
        L.append(f"| {t} | " + " | ".join(cells[:4]) + " |")
    L += ["", "## 2. Does High cover about 90% of runs?", "",
          "Each run's High used only ratios from earlier runs, so this is out-of-sample.", "",
          "| Type | Runs | Covered | Coverage | 95% interval | Median High ÷ Expected | Misses |",
          "|---|---|---|---|---|---|---|"]
    tot_n = tot_c = 0
    for c in coverage(clean):
        tot_n, tot_c = tot_n + c.n, tot_c + c.covered
        L.append(f"| {c.task_type} | {c.n} | {c.covered} | {_pct(c.covered / c.n)} | "
                 f"{_pct(c.low)}–{_pct(c.high)} | {c.width_median:.2f} | {_list(c.misses)} |")
    if tot_n:
        lo, hi = wilson(tot_c, tot_n)
        L.append(f"| **all** | {tot_n} | {tot_c} | {_pct(tot_c / tot_n)} | {_pct(lo)}–{_pct(hi)} | | |")
    ps = pauses(runs, steps)
    cold_paused, cold = cold_start_pauses(runs)
    n_cal = len(calibrated(started(runs)))
    L += ["", "## 4. Pauses on normal runs (real budgets)", "",
          "Checkpoints whose High projection went over the run's real budget. Every logged run "
          "finished within budget, so these show how often the firewall interrupts ordinary work; "
          "deliberate runaways are tested separately.", "",
          f"- Cold start (fewer than 9 calibration ratios, so High = Ceiling): {cold_paused} of "
          f"{cold} runs paused at the plan. Expected while a task type is new.",
          f"- Calibrated High: {len(ps)} of {n_cal} runs paused:", ""]
    if ps:
        L += ["| Run | At | Spent then | Projected | Final spend | Budget |", "|---|---|---|---|---|---|"]
        L += [f"| {p.variant} | {p.at} | {p.spent_at_pause:,} | {p.projected:,} | {p.final_spent:,} "
              f"({_pct(p.final_spent / p.budget)} of budget) | {p.budget:,} |" for p in ps]
    rw = runaway_summary(runaways or [])
    L += ["", "### Live runaway runs", ""]
    if rw:
        L += ["Runs built to need more than their budget (`scripts/runaway_runs.py`). On a pause the "
              "runner always continued, so each run went on until it finished or the hard cap "
              "stopped it.", "",
              "| Scenario | Budget | Runs | Warned before the budget | Of these, at the plan | "
              "Spend at first warning (× budget) | Outcomes | Over budget | Most spent |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in rw:
            ws = "–" if r.warned_spend_median is None else f"{r.warned_spend_median:.2f}"
            outs = ", ".join(f"{k} {v}" for k, v in sorted(r.outcomes.items()))
            L.append(f"| {r.scenario} | {r.budget:,} | {r.runs} | {r.warned} | {r.warned_at_plan} | "
                     f"{ws} | {outs} | {r.over_budget} | {r.spent_max:,} |")
    else:
        L.append("Not run yet (`scripts/runaway_runs.py`).")
    L += ["", "## 5. Firewall vs a reactive cutoff (replay)", "",
          "Each clean run with a calibrated High replayed with its budget set to a fraction of what it really cost. "
          "The reactive cutoff checks spend after planning, each step and the final answer; "
          "checking after every call would overshoot less, so read its overshoot as an upper bound. "
          "The firewall never overshoots: it warns at a checkpoint whose High projection exceeds "
          "the budget, or its hard cap stops the run before the call that could cross it.", "",
          "| Budget (× actual) | Runs | Reactive: finished | Reactive: median overshoot | "
          "Reactive: max overshoot | Firewall: warned early | Firewall: hard cap only | "
          "Firewall: no action | Spend at first warning (× budget) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in replay_summary(cal, steps):
        warn = "–" if r.warned_spend_pct_median is None else f"{r.warned_spend_pct_median:.2f}"
        L.append(f"| {r.level:.2f} | {r.runs} | {r.reactive_finished} | "
                 f"{r.reactive_overshoot_median:,.0f} ({_pct(r.reactive_overshoot_pct_median)}) | "
                 f"{r.reactive_overshoot_max:,} | {r.firewall_warned} | {r.firewall_hard_cap_only} | "
                 f"{r.firewall_quiet} | {warn} |")
    L += ["", "Below 1.00 every run is a runaway for its budget, so a warning there is a catch. At 1.00 "
          "the run fits with no room to spare; High aims to cover 90% of runs, so warning there is "
          "intended. At 1.50 and 2.00 the run has room to spare, so a warning there is a false alarm. The hard cap reserves the full output limit before each call, so "
          "at 1.00 it may also stop a run before its last call; counting that needs per-call data.",
          ""]
    ba = before_after(runs, steps, since, previous or {})
    if ba:
        L += ["## Before and after the last cost-model change", "",
              "The same measures on each type's last calibration window before its most recent "
              "reset and on the current one. False alarms: runs warned when replayed with a budget "
              "of 1.5× or 2× their real cost.", "",
              "| Type | Window | Runs | Median actual ÷ Expected | Median error | Covered by High | "
              "Median High ÷ Expected | False alarms at 1.5× | at 2× |",
              "|---|---|---|---|---|---|---|---|---|"]
        for t, pair in ba.items():
            for name, w in zip(("before", "after"), pair):
                width = "–" if w.width_median is None else f"{w.width_median:.2f}"
                L.append(f"| {t} | {name} | {w.runs} | {w.ratio_median:.2f} | {_pct(w.abs_error_median)} | "
                         f"{w.covered}/{w.calibrated} | {width} | {w.false_alarms[1.5]}/{w.calibrated} | "
                         f"{w.false_alarms[2.0]}/{w.calibrated} |")
        L.append("")
    L += ["## Notes", "",
          f"- Completed runs whose final answer was the word REPLAN (cost data valid, answer unusable): "
          f"{_list(unusable_answers(runs))}. Answer quality is not scored.",
          f"- Runs whose planner never returned a valid plan (spend counted, no prediction): "
          f"{_list(planning_failures(runs))}.",
          ""]
    return "\n".join(L)
