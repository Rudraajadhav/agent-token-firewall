# Phase 4 plan: Streamlit dashboard

Purpose (design doc §5, §18): demonstrate the library. A run starts, the
dashboard shows the plan and the upfront prediction, tracks spend per step,
catches a deliberate runaway, and shows the pause screen (§11) where the user
continues, picks a cheaper tier, stops, or raises the budget. Predicted vs
actual stays visible throughout.

Ground rules for this phase:
- **Offline mode** predicts from a per-session temporary copy of
  **`atf_demo.db`**. **Live mode** predicts from a per-session temporary copy
  of **`atf.db`**, taken through a read-only connection, so it uses the real
  Phase 3 calibration. Runs write only to these copies. The dashboard never
  opens `atf.db` or `atf_demo.db` for writing.
- **No batch jobs.** The build and the tests use an offline simulated
  provider and make zero Groq calls. Live mode is opt-in and makes single
  runs only, never batches.
- **No core changes.** The firewall already exposes everything the pause
  screen needs (`Report`, `Option`, `choose`). One adapter addition is
  needed: an event hook (below).

## Screen layout

**Sidebar**
- Mode: *Simulated* (default) or *Live (Groq)*. Simulated mode shows a
  persistent **"Simulated scenario"** label on the page.
- Scenario picker (simulated mode) or free-text task (live mode).
- Budget (tokens) and caps, defaulting to `Caps()`.
- Database path, fixed to `atf_demo.db`.
- Run button.

**1. Prediction strip**, always visible:
- Four numbers: **Spent**, **Expected**, **High**, **Ceiling**, against the
  **Budget**.
- One horizontal gauge: a filled bar for Spent, with markers for Expected,
  High, Ceiling and the budget line.
- If High fell back to the Ceiling (fewer than 9 calibration runs), say so in
  plain words under the numbers.

**2. Plan table**, one row per step:
- `step_id`, tool, description, required.
- Status: pending / running / done / dropped by tier.
- Predicted tokens (from the firewall's per-step projection) and actual tokens.
- Tools listed in `low_confidence_tools` get a "sparse data" tag.

**3. Live spend**:
- A cumulative-spend line, stepping once per LLM call, with the budget as a
  horizontal rule.
- The projected total (spent + High remaining) at each checkpoint, plotted on
  the same chart, so predicted vs actual is visible as the run goes.
- Below the chart, the call log: kind, step, estimated vs real input, output
  vs `max_tokens`, and margin.

**4. Pause screen (§11)**, shown when the decision is PAUSE:
- Spent so far, Expected, High, Ceiling, Budget.
- *Why the projection changed*: `Report.reason`, e.g. "Step 1 used 4,210
  tokens vs 1,050 expected (3 LLM calls, possible retry) (tool output 5,200
  tokens, truncated)".
- *Confidence note*: low-confidence tools, and whether High is a fallback.
- The options, each with its worst-case total:
  - **Continue** ("the hard cap still applies");
  - every **Tier** that fits, with its name and the note "cheaper, may be
    lower quality";
  - **Stop**;
  - **Raise budget**, with a number input prefilled from
    `suggested_budget`, which must be larger than the current budget.
- The run is blocked until the user chooses. The choice goes to
  `fw.choose`, and the new Report updates the strip and the plan table
  (dropped steps are greyed out).

**5. Result**:
- Outcome, final answer, Spent vs the first Expected/High/Ceiling.
- Per-step predicted vs actual.

**6. History tab** (read-only):
- Past runs from `atf_demo.db` (`runs` and `step_log`): predicted vs actual
  per run and per step.

## How it works

**Pause handling (decision 1).**
- Each run executes in a background thread. Its `on_pause` callback puts the
  `Report` on a queue and waits for the user's answer.
- The page polls the queue with `st.fragment(run_every=0.5s)`, renders the
  pause screen, and sends the chosen option back.
- This uses the adapter's existing `on_pause` hook as it is.
- The thread owns its own `Registry` connection, because SQLite connections
  cannot cross threads.

**Live updates.** This needs a small, non-core adapter addition:
`FirewalledAgent(on_event=...)`. It emits one event per milestone:

| event | payload |
|---|---|
| `plan` | `Plan` and the first `Report` |
| `call` | `CallRecord` and spent so far |
| `step` | `StepObservation` and the new `Report` |
| `replan` | the new `Plan` and `Report` |
| `pause` | the `Report` |
| `choice` | the chosen `Option` and the resulting `Report` |
| `final` | outcome and answer |

A pure reducer (`atf/dashboard_state.py`) turns the event list into the view
model the page renders. All dashboard logic lives there and is unit-tested
without Streamlit.

**Simulated scenarios.**
- The fake provider moves from `tests/fakes.py` into `atf/fake_llm.py`, used
  by both the tests and the dashboard. It is paired with fake tools whose
  output sizes are scripted.
- Proposed scenarios (decision 3):
  1. **Normal**: a 2-step file task that stays within its High and continues
     silently.
  2. **Oversized tool output**: step 1 returns about 5,000 tokens. It is
     truncated, but the projection jumps and the run pauses.
  3. **Retry loop**: a step keeps calling its tool until the calls cap. The
     reason names the retry.
  4. **Fan-out**: the plan has many web steps, so High exceeds the budget
     before execution and the run pauses before step 1.
  5. **Answer directly**: an empty plan, final call only.
  6. **Hard cap**: a tight budget with "continue" chosen on every pause. The
     run stops before crossing the budget.

**Live mode.**
- One Groq run per click, through the same rate limiter as the batch
  (`limited_groq_llm`), with its own state file so it never touches
  `runs/state.json`.
- Predictions come from the temporary copy of `atf.db`. The user picks a
  Phase 3 task type, so that type's calibration applies.
- The page shows how many of today's requests the dashboard has used.
- The limiter counts only the dashboard's requests. Groq's 1,000/day is
  shared with the batch, so live mode warns about that.

**Demo database and calibration.**
- `atf_demo.db` has 8 ratios for task type `demo`, one short of the 9 High
  needs, so High falls back to the Ceiling and nearly every plan pauses.
- The dashboard will show "High = Ceiling (not enough calibration runs)".
- For a demo where the normal scenario passes silently and only the runaway
  pauses, the demo database needs at least 9 clean runs of the scenario's
  task type. A *Prepare demo data* button runs the Normal scenario offline
  enough times to provide them, in the session copy only.
- **Synthetic data is marked wherever it appears.** Every row that offline
  mode adds to the session copy (prepared runs and scenario runs: their runs,
  samples and calibration ratios) is recorded in a side table
  (`dashboard_synthetic`) in that copy. The history tab, calibration counts
  ("High calibrated on 12 runs, 9 synthetic") and per-tool sample counts all
  label it.

## Files

- `atf/dashboard_state.py`: events to view model, the option list, and
  gauge numbers.
- `atf/fake_llm.py`: the fake provider and fake tools (moved from
  `tests/fakes.py`).
- `atf/langgraph_adapter.py`: the `on_event` hook (default: no-op).
- `dashboard/app.py`: the Streamlit page.
- `dashboard/runner.py`: background thread, queues and pause handshake.
- `pyproject.toml`: a `dashboard` extra with `streamlit>=1.37` (for
  `st.fragment(run_every)`); 1.65.0 is current.

## Tests (offline)

- **Reducer:** each event type updates the view model correctly. Dropped
  steps are marked after a tier choice. Gauge values come straight from the
  Report.
- **Pause handshake:** the runner pauses, receives a choice, applies
  `fw.choose`, and finishes. Covered for continue, tier, stop and raise
  budget. Raise budget rejects a value that is not larger.
- **Scenarios:** each scenario produces its intended path (no pause; pause
  with the right reason text; pause before step 1; empty plan; hard cap with
  spent ≤ budget).
- **Database guard:** offline and live runs leave `atf_demo.db` and
  `atf.db` byte-for-byte unchanged (file hashes), and session copies are
  never the original path.
- **UI smoke test:** `streamlit.testing.v1.AppTest` renders the page,
  starts the Normal scenario and checks that the strip and plan table
  appear.
- **Event hook:** with no `on_event`, the existing 591 tests are unchanged.

## Decisions (2026-10-11)

1. Pause mechanism: background thread plus the existing `on_pause` callback.
2. Offline runs write to a per-session temporary copy of `atf_demo.db`.
3. All six scenarios approved.
4. Live Groq mode included: opt-in, single runs only, with the quota warning.
5. Live mode predicts from a read-only temporary copy of `atf.db` and never
   writes to `atf.db`.
6. Offline mode shows a clear "Simulated scenario" label, and data added by
   "Prepare demo data" is marked as synthetic wherever it appears.
