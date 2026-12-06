# Phase 5 plan: evaluation

Goal (design doc §17): measure, from real runs, how well the firewall
predicts cost and how it compares with a plain reactive cutoff. Phase 5 only
reads the data Phase 3 collects; **the cost model stays frozen** (DEVELOPMENT.md),
so every number is produced by the same estimator.

## What we have (2026-11-22)

- `runs/ledger.jsonl`: one line per run, with Expected, High and Ceiling at
  the plan, actual spend, outcome, plan, call count and rejected calls.
- `atf.db`: per-step predicted vs actual tokens, spend after each step, the
  projected total and the decision at every checkpoint (`step_log`; 198
  steps), plus calibration ratios and the samples behind every prediction.
- Calibration runs since the last reset: direct 23, web_fact 26, web_calc 15,
  file_qa 12. The suite (extended on 2026-11-22) leaves room for about 33,
  32, 33 and 32.

**The one gap: no per-call spend timeline.** A reactive cutoff acts after
each call, so a fair comparison needs call-level spend. Proposal: from the
next batch on, each ledger entry also records the list of calls (kind, step,
input, output). That is batch code only; the cost model and prompts don't
change.

## Questions and how each is answered

### 1. How accurate is Expected?
Per task type, over clean calibration runs priced by the current model:
median and spread of actual ÷ Expected, median |actual − Expected| ÷ actual,
and whether the error is a bias (one direction) or spread. Also per step:
`step_log` predicted vs actual, and how the projected total converges as a
run goes on (error at the plan, after step 1, after step 2, ...).

### 2. Does High cover about 90% of runs?
Each run's High uses only ratios from *earlier* runs (calibration samples
are added after a run finishes), so checking `actual ≤ High` on every run
with a calibrated High is an honest out-of-sample test. Report coverage per
type with a 95% confidence interval and compare it with the 90% target. Also
report how wide High is (High ÷ Expected), since a High that is always the
Ceiling would cover everything and mean nothing.

### 3. Is the Ceiling a true upper bound, and the budget never crossed?
Over every logged run: count runs with actual > Ceiling (target 0) and with
spent > budget (target 0). Any hit is a bug report, not a statistic.

### 4. Does the firewall catch runaways early?
- **Live runaway runs** on Groq, deliberately built to blow up: an oversized
  tool output (`server.log`, 10,000 tokens), a fan-out (a plan that searches
  many cities), and a budget set below what the task needs. Each scenario
  type gets about 5 runs.
- **Metrics:** whether the firewall paused or stopped *before* the budget
  was crossed (detection rate); tokens spent at the first warning (how
  early); and how often normal calibration runs paused for nothing (false
  alarms, from the `pause` decisions in `step_log` on runs that ended within
  budget).
- The six dashboard scenarios are the offline, reproducible counterpart and
  go in the report as well.

### 5. Firewall vs a plain reactive cutoff
The baseline is what observability tools do: let the agent run and stop it
once spend has crossed the budget. Replay both policies on the same logged
runs, with budgets set at 50%, 75% and 100% of each run's actual cost:
- **reactive cutoff:** stops after the call that crosses the budget, so it
  overshoots by that call; it gives no warning and no cheaper alternative;
- **firewall:** the recorded projections and decisions (pause at the first
  checkpoint whose projected total exceeds the budget; hard cap before any
  call that could cross it).

Report, per budget level: overshoot (tokens over budget; the firewall's
must be 0), tokens spent before the first warning or stop, and how many runs
each policy would have let finish. Step-level replay works on the existing
data; call-level replay needs the per-call log above.

## Deliverables

- `scripts/evaluate.py`: reads the ledger and `atf.db` (read-only) and
  writes the tables and charts. Offline, no API calls.
- `docs/evaluation.md`: the results, the method, and the caveats below.
- Tests for the replay logic (a synthetic ledger with known answers).

## Groq budget

- **Questions 1–3 and 5** need no new calls.
- **Question 4:** about 3 scenarios × 5 runs × ~10 requests ≈ 150 requests
  and roughly 60,000–90,000 tokens, which is about half a day's quota. Run it
  on a day without a batch, or after Phase 3 has finished.

## Caveats to state in the report

- Coverage holds for tasks like the calibration tasks; a new kind of task
  needs its own calibration.
- file_qa is over-predicted (median actual ÷ Expected 0.86) and web_calc
  varies widely; both are known and left as they are under the freeze.
- Only one model (gpt-oss-20b on Groq) and four task types were tested.
- Runs were spread over several weeks with a measurement-drift check each
  day; no drift was detected after the deliberate re-baselines.

## Decisions (2026-11-23)

1. **No per-call log.** Only about 26 Phase 3 runs were left, so question 5
   uses a step-level replay over every run instead. The reactive cutoff checks
   after planning, each step and the final answer; a per-call cutoff would
   overshoot less, and the report says so.
2. **Live runaway runs after Phase 3**, on a day without a batch.
3. **Report:** `docs/evaluation.md` (generated by `scripts/evaluate.py`), plus a
   shareable HTML page once the final data is in.

Additions made while building it: the replay also runs at 1.5× and 2× the actual
cost (to count false alarms), and runs whose High was the cold-start fallback
(the Ceiling) are reported separately from runs with a calibrated High.
