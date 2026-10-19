# Demo script: Agent Token Firewall (5 minutes)

Six simulated scenarios on the dashboard. Everything runs offline (a scripted
fake model and fake tools), so it makes no API calls and works without a Groq
key. The banner at the top says **"Simulated scenario"** the whole time.

Numbers below were measured on 2026-10-19 (after the per-task estimator changes) with the
steps exactly as written: same order, same choices. Each finished run adds
calibration data, so a different order shifts them by a few tokens. In a
fresh clone without `atf_demo.db` they can also differ slightly.

## Before the audience arrives (1 minute, not part of the 5)

```bash
.venv/bin/streamlit run dashboard/app.py
```

1. Sidebar: **Mode → Simulated**.
2. Click **Reset session data**, then **Prepare demo data (10 synthetic runs)** once.
3. Check the sidebar: *Calibration for `sim:demo`: 10 runs (10 synthetic). High needs 9.*

## Opening (20 s)

> "An agent's cost is only known after it has been spent. The firewall
> predicts the cost of a plan before it runs, re-checks after every step, and
> enforces a hard cap so no run can cross its budget. Three numbers:
> **Expected** from the registry's history, **High**, which about 90% of
> similar runs finish under, and the **Ceiling**, a guaranteed upper bound
> from the caps we enforce."

Point at the sidebar line: these 10 calibration runs are synthetic, and the
page says so everywhere it uses them.

## 1. Normal run (40 s)

Scenario **Normal run**, budget **5,500**, **Run**.

- No pause. The strip leads with **Actual tokens 2,923**, shown in green as
  **−1,289 vs High**.
- Upfront prediction: Expected **3,199**, High **4,212**, Ceiling **41,580**
  (shown as 41.6K), Budget **5,500**.
- Plan table, predicted vs actual: step 1 `file_reader` **763 → 742**,
  step 2 `calculator` **1,148 → 1,138**.

> "High was under the budget, so the firewall stayed silent. Spend per LLM
> call shows the blue spend line climbing while the orange projected total
> comes down as steps finish."

> "Expected was within 10% of what the run actually cost. High sits higher
> because some past runs came in above their Expected: it's calibrated so
> about 90% of runs finish under it.

## 2. Oversized tool output (60 s)

Scenario **Oversized tool output**, **Run**. It pauses after step 1.

Pause screen, point at:
- **Spent so far 2,427**; the projection is now Expected/High **7,786**,
  Ceiling **21,227**, Budget **5,500**.
- **Why:** *"Step 1 used 1,942 tokens vs 764 expected (tool output 6,000
  tokens, truncated)."*

> "The file came back at 6,000 tokens. The cap truncated it to 1,500 before it
> entered the context, but it still pushed the projection over the budget, so
> the firewall stops and asks before spending more. Notice it does not call
> this a retry: two calls is normal for this tool."

- Options: **Continue** (worst case 21,227), **Tier 3: Finalize now** (worst
  case **4,236**), **Stop**, **Raise the budget** (suggested 7,786; the
  caption explains that only the Ceiling guarantees the run can finish).

Click **Tier 3**. The result reads *"Finished after switching to Tier 3: 4,133
tokens… within the budget (5,500)."* Step 2 shows **dropped (tier 3)**.

> "Tiers are cheaper, not equally good. The page says so on every option."

## 3. Retry loop (45 s)

Scenario **Retry loop**, **Run**. It pauses after step 1.

- **Spent so far 2,051**, High **5,697**, Ceiling **18,567**.
- **Why:** *"Step 1 used 1,566 tokens vs 764 expected (3 LLM calls vs usually
  2, possible retry)."*

> "This time it does call it a retry: three calls where this tool usually
> needs two. The calls-per-step cap already stopped the loop at three."

Click **Stop now**. The result reads *"Stopped at your choice at 2,051 tokens of
the 5,500 budget."* Step 2 shows **not run**.

## 4. Fan-out (45 s)

Scenario **Fan-out**, **Run**. It pauses **before step 1**.

- **Spent so far 624** (planning only), Expected **35,161**, High **48,045**,
  Ceiling **427,437**, Budget **5,500**.
- **Why:** *"The upfront prediction (High) is above the budget."*
- Confidence note: *"Low confidence (sparse data) for: `web_search`."*
- The plan table lists six searches and a calculator, with predictions
  growing step by step (947 … 6,807), because every call re-sends the
  growing context.
- On the chart, the projected totals sit off the top of the scale and are
  drawn as triangles.

> "Nothing has run yet. The firewall saw a plan it can't afford and paused
> before the first search."

Click **Tier 3** (worst case **889**). Result: **778** tokens, every step
**dropped (tier 3)**.

## 5. Answer directly (25 s)

Scenario **Answer directly**, **Run**.

- Plan: *"Empty plan: the agent answers directly with one final call."*
- No pause. **Actual 605**; Expected **606**, High **662**, Ceiling **844**.

> "Not every task needs tools. The planner may return an empty plan, and the
> run is a single capped answer."

## 6. Hard cap (45 s)

Scenario **Hard cap**, budget **3,000**, **Run**. It pauses at the plan
(High **4,094** > **3,000**).

> "Now I ignore the warning on purpose."

Click **Continue as planned**. The run stops itself: *"Stopped by the hard cap
at 2,407 tokens: the next call could have crossed the 3,000 budget. The
upfront High was 4,094."* Step 1 shows **cut off by the hard cap**, and step 2
**not run**.

> "Before every call the firewall checks spent + input + maximum output
> against the budget. If the worst case doesn't fit, the call isn't made. This
> is the one absolute guarantee: a run can never cross its budget, whatever
> the prediction said."

## Close (15 s)

> "Predicted before execution, re-checked after every step, explained when it
> pauses, and capped so the budget always holds. The History and Registry
> views show every run, with synthetic data labelled as such."

## Notes for the presenter

- At a mid-run pause, Expected and High can be equal. The remaining-cost
  history of these synthetic runs is very uniform, so its multiplier sits
  just under 1 and High is floored at Expected. Real runs vary more.
- The answers in simulated mode are placeholders ("(simulated answer for: …)").
  The point of the demo is the token accounting.
- Live mode (sidebar) makes real Groq calls and shares the daily quota with
  the batch. Don't use it in the demo unless you planned for it.
