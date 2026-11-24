# Evaluation results

Generated 2026-11-24 13:59 by `scripts/evaluate.py` from `runs/ledger.jsonl` and `atf.db` (read-only). Method and caveats: `docs/phase5-plan.md`. Model: openai/gpt-oss-20b on Groq.

Runs logged: 193. Clean calibration runs priced by the current cost model (question 1): 114; of these, with a calibrated High (questions 2 and 5): 78.

## 3. Guarantees (any hit is a bug)

| Check | Result |
|---|---|
| Runs that spent more than their budget | 0 of 193 (none) |
| Steps whose running spend passed the budget | 0 |
| Clean runs that spent more than the Ceiling at the plan | 0 of 185 (none) |
| Calls whose real input exceeded the estimate the hard cap checked | 0 |
| Runs the hard cap stopped before they could cross the budget | 2 (web_calc-011, file_qa-049) |

## 1. How accurate is Expected?

Actual ÷ Expected per run (1.00 = exact; below 1 = over-predicted).

| Type | Runs | 10th pct | Median | 90th pct | Median error | Over / under |
|---|---|---|---|---|---|---|
| direct | 33 | 0.97 | 1.00 | 1.02 | 1% | 18 / 15 |
| file_qa | 23 | 0.50 | 0.95 | 1.14 | 18% | 13 / 10 |
| web_calc | 26 | 0.59 | 0.98 | 1.40 | 25% | 15 / 11 |
| web_fact | 32 | 0.93 | 1.03 | 1.32 | 6% | 15 / 17 |

Per step (actual ÷ predicted step tokens):

| Type | Tool | Steps | Median ratio | Median error |
|---|---|---|---|---|
| file_qa | calculator | 12 | 0.98 | 2% |
| file_qa | file_reader | 23 | 0.99 | 8% |
| web_calc | calculator | 26 | 1.01 | 1% |
| web_calc | web_search | 52 | 1.03 | 46% |
| web_fact | web_search | 32 | 1.04 | 8% |

Gap between the High projection and the final cost, at the plan and after each step (median |High − actual| ÷ actual; runs in brackets; calibrated runs only). High sits above Expected on purpose, so the gap at the plan is partly the safety margin:

| Type | At plan | After step 1 | After step 2 | After step 3 |
|---|---|---|---|---|
| direct | 3% (24) | – | – | – |
| file_qa | 46% (14) | 25% (14) | 8% (7) | – |
| web_calc | 52% (17) | 29% (17) | 38% (17) | 4% (17) |
| web_fact | 34% (23) | 22% (23) | – | – |

## 2. Does High cover about 90% of runs?

Each run's High used only ratios from earlier runs, so this is out-of-sample.

| Type | Runs | Covered | Coverage | 95% interval | Median High ÷ Expected | Misses |
|---|---|---|---|---|---|---|
| direct | 24 | 24 | 100% | 86%–100% | 1.02 | none |
| file_qa | 14 | 14 | 100% | 78%–100% | 1.20 | none |
| web_calc | 17 | 16 | 94% | 73%–99% | 1.44 | web_calc-037 |
| web_fact | 23 | 21 | 91% | 73%–98% | 1.37 | web_fact-035, web_fact-039 |
| **all** | 78 | 75 | 96% | 89%–99% | | |

## 4. Pauses on normal runs (real budgets)

Checkpoints whose High projection went over the run's real budget. Every logged run finished within budget, so these show how often the firewall interrupts ordinary work; deliberate runaways are tested separately.

- Cold start (fewer than 9 calibration ratios, so High = Ceiling): 44 of 104 runs paused at the plan. Expected while a task type is new.
- Calibrated High: 8 of 86 runs paused:

| Run | At | Spent then | Projected | Final spend | Budget |
|---|---|---|---|---|---|
| web_calc-037 | step 2 | 14,027 | 39,299 | 28,829 (96% of budget) | 30,000 |
| file_qa-042 | step 1 | 2,284 | 21,681 | 6,218 (31% of budget) | 20,000 |
| file_qa-043 | step 1 | 2,053 | 21,874 | 6,171 (31% of budget) | 20,000 |
| file_qa-044 | step 1 | 2,313 | 20,542 | 5,271 (26% of budget) | 20,000 |
| file_qa-046 | plan | 422 | 20,122 | 8,183 (41% of budget) | 20,000 |
| file_qa-049 | step 1 | 5,881 | 20,749 | 16,309 (82% of budget) | 20,000 |
| web_calc-046 | step 4 | 10,470 | 38,242 | 19,856 (66% of budget) | 30,000 |
| web_calc-047 | step 2 | 10,485 | 30,832 | 22,186 (74% of budget) | 30,000 |

## 5. Firewall vs a reactive cutoff (replay)

Each clean run with a calibrated High replayed with its budget set to a fraction of what it really cost. The reactive cutoff checks spend after planning, each step and the final answer; checking after every call would overshoot less, so read its overshoot as an upper bound. The firewall never overshoots: it warns at a checkpoint whose High projection exceeds the budget, or its hard cap stops the run before the call that could cross it.

| Budget (× actual) | Runs | Reactive: finished | Reactive: median overshoot | Reactive: max overshoot | Firewall: warned early | Firewall: hard cap only | Firewall: no action | Spend at first warning (× budget) |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 78 | 0 | 342 (33%) | 9,470 | 54 | 24 | 0 | 0.27 |
| 0.75 | 78 | 0 | 500 (33%) | 2,262 | 78 | 0 | 0 | 0.24 |
| 1.00 | 78 | 78 | 0 (0%) | 0 | 77 | 0 | 1 | 0.19 |
| 1.50 | 78 | 78 | 0 (0%) | 0 | 21 | 0 | 57 | 0.05 |
| 2.00 | 78 | 78 | 0 (0%) | 0 | 12 | 0 | 66 | 0.03 |

Below 1.00 every run is a runaway for its budget, so a warning there is a catch. At 1.00 the run fits with no room to spare; High aims to cover 90% of runs, so warning there is intended. At 1.50 and 2.00 the run has room to spare, so a warning there is a false alarm. The hard cap reserves the full output limit before each call, so at 1.00 it may also stop a run before its last call; counting that needs per-call data.

## Notes

- Completed runs whose final answer was the word REPLAN (cost data valid, answer unusable): web_calc-041. Answer quality is not scored.
- Runs whose planner never returned a valid plan (spend counted, no prediction): file_qa-050, file_qa-051, file_qa-052.
- Live runaway runs (oversized tool output, fan-out, under-sized budget) are not in this report yet.
