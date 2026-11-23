# Evaluation results

Generated 2026-11-23 20:10 by `scripts/evaluate.py` from `runs/ledger.jsonl` and `atf.db` (read-only). Method and caveats: `docs/phase5-plan.md`. Model: openai/gpt-oss-20b on Groq.

Runs logged: 176. Clean calibration runs priced by the current cost model (question 1): 102; of these, with a calibrated High (questions 2 and 5): 66.

## 3. Guarantees (any hit is a bug)

| Check | Result |
|---|---|
| Runs that spent more than their budget | 0 of 176 (none) |
| Steps whose running spend passed the budget | 0 |
| Clean runs that spent more than the Ceiling at the plan | 0 of 173 (none) |
| Calls whose real input exceeded the estimate the hard cap checked | 0 |

## 1. How accurate is Expected?

Actual ÷ Expected per run (1.00 = exact; below 1 = over-predicted).

| Type | Runs | 10th pct | Median | 90th pct | Median error | Over / under |
|---|---|---|---|---|---|---|
| direct | 30 | 0.97 | 1.00 | 1.02 | 1% | 16 / 14 |
| file_qa | 19 | 0.50 | 0.73 | 1.14 | 38% | 12 / 7 |
| web_calc | 21 | 0.65 | 0.98 | 1.40 | 24% | 13 / 8 |
| web_fact | 32 | 0.93 | 1.03 | 1.32 | 6% | 15 / 17 |

Per step (actual ÷ predicted step tokens):

| Type | Tool | Steps | Median ratio | Median error |
|---|---|---|---|---|
| file_qa | calculator | 10 | 0.98 | 2% |
| file_qa | file_reader | 19 | 0.59 | 69% |
| web_calc | calculator | 21 | 1.01 | 1% |
| web_calc | web_search | 42 | 1.00 | 46% |
| web_fact | web_search | 32 | 1.04 | 8% |

Gap between the High projection and the final cost, at the plan and after each step (median |High − actual| ÷ actual; runs in brackets; calibrated runs only). High sits above Expected on purpose, so the gap at the plan is partly the safety margin:

| Type | At plan | After step 1 | After step 2 | After step 3 |
|---|---|---|---|---|
| direct | 3% (21) | – | – | – |
| file_qa | 67% (10) | 30% (10) | 8% (5) | – |
| web_calc | 54% (12) | 48% (12) | 38% (12) | 4% (12) |
| web_fact | 34% (23) | 22% (23) | – | – |

## 2. Does High cover about 90% of runs?

Each run's High used only ratios from earlier runs, so this is out-of-sample.

| Type | Runs | Covered | Coverage | 95% interval | Median High ÷ Expected | Misses |
|---|---|---|---|---|---|---|
| direct | 21 | 21 | 100% | 85%–100% | 1.03 | none |
| file_qa | 10 | 10 | 100% | 72%–100% | 1.21 | none |
| web_calc | 12 | 11 | 92% | 65%–99% | 1.44 | web_calc-037 |
| web_fact | 23 | 21 | 91% | 73%–98% | 1.37 | web_fact-035, web_fact-039 |
| **all** | 66 | 63 | 95% | 87%–98% | | |

## 4. Pauses on normal runs (real budgets)

Checkpoints whose High projection went over the run's real budget. Every logged run finished within budget, so these show how often the firewall interrupts ordinary work; deliberate runaways are tested separately.

- Cold start (fewer than 9 calibration ratios, so High = Ceiling): 44 of 104 runs paused at the plan. Expected while a task type is new.
- Calibrated High: 5 of 72 runs paused:

| Run | At | Spent then | Projected | Final spend | Budget |
|---|---|---|---|---|---|
| web_calc-037 | step 2 | 14,027 | 39,299 | 28,829 (96% of budget) | 30,000 |
| file_qa-042 | step 1 | 2,284 | 21,681 | 6,218 (31% of budget) | 20,000 |
| file_qa-043 | step 1 | 2,053 | 21,874 | 6,171 (31% of budget) | 20,000 |
| file_qa-044 | step 1 | 2,313 | 20,542 | 5,271 (26% of budget) | 20,000 |
| file_qa-046 | plan | 422 | 20,122 | 8,183 (41% of budget) | 20,000 |

## 5. Firewall vs a reactive cutoff (replay)

Each clean run with a calibrated High replayed with its budget set to a fraction of what it really cost. The reactive cutoff checks spend after planning, each step and the final answer; checking after every call would overshoot less, so read its overshoot as an upper bound. The firewall never overshoots: it warns at a checkpoint whose High projection exceeds the budget, or its hard cap stops the run before the call that could cross it.

| Budget (× actual) | Runs | Reactive: finished | Reactive: median overshoot | Reactive: max overshoot | Firewall: warned early | Firewall: hard cap only | Firewall: no action | Spend at first warning (× budget) |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 66 | 0 | 341 (33%) | 9,470 | 45 | 21 | 0 | 0.31 |
| 0.75 | 66 | 0 | 494 (33%) | 2,262 | 66 | 0 | 0 | 0.26 |
| 1.00 | 66 | 66 | 0 (0%) | 0 | 65 | 0 | 1 | 0.20 |
| 1.50 | 66 | 66 | 0 (0%) | 0 | 18 | 0 | 48 | 0.08 |
| 2.00 | 66 | 66 | 0 (0%) | 0 | 9 | 0 | 57 | 0.03 |

Below 1.00 every run is a runaway for its budget, so a warning there is a catch. At 1.00 the run fits with no room to spare; High aims to cover 90% of runs, so warning there is intended. At 1.50 and 2.00 the run has room to spare, so a warning there is a false alarm. The hard cap reserves the full output limit before each call, so at 1.00 it may also stop a run before its last call; counting that needs per-call data.

## Notes

- Completed runs whose final answer was the word REPLAN (cost data valid, answer unusable): web_calc-041. Answer quality is not scored.
- Live runaway runs (oversized tool output, fan-out, under-sized budget) are not in this report yet.
