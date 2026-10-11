# Agent Token Firewall

Python middleware that predicts the token cost of a LangGraph plan-and-execute
agent before it runs, re-checks it after every step, and never lets a run
cross its budget.

## Status: Phase 3 in progress (seeding and batch tooling built; data collection running)

| Module | Role (design doc component) |
|---|---|
| `atf/plan.py` | Pydantic plan format; `tool` is an enum of real tools |
| `atf/config.py` | Caps (Cap Enforcer limits) and the hard-cap check |
| `atf/registry.py` | Tool Registry + Logger (SQLite) |
| `atf/estimator.py` | Expected and Ceiling (cost model, section 7) |
| `atf/calibration.py` | High via split conformal prediction |
| `atf/tiers.py` | Tier Manager (tier ladder, section 10) |
| `atf/firewall.py` | Plan Interceptor + Checkpoint Monitor + decision rule |
| `atf/simulate.py` | Fake agent that obeys the cost model (tests, offline demo) |
| `atf/langgraph_adapter.py` | LangGraph plan-and-execute agent guarded by the firewall (Groq gpt-oss-20b) |
| `atf/demo_tools.py` | Demo tools: `web_search` (DuckDuckGo), `calculator`, sandboxed `file_reader` |
| `atf/seeding.py` | Cold start: tool output sizes from direct tool calls (no LLM) |
| `atf/batch.py` | Resumable batches of real runs: warm-up labels, ledger, drift check, report |
| `atf/ratelimit.py` | Client-side pacing for the Groq free tier (TPM, RPM, daily requests) |

## Run it

```bash
pip install -e ".[dev,langgraph]"
pytest -q                          # 591 tests, all offline
python examples/offline_demo.py    # calibrate, normal run, runaway run
python examples/groq_demo.py       # live runs on Groq (GROQ_API_KEY in .env)
```

## LangGraph adapter

```python
agent = FirewalledAgent(Registry("atf.db"), demo_tools(), Caps(), on_pause=my_pause_handler)
result = agent.run("Read sales.csv and total the south region", budget=20_000, task_type="research")
result.outcome, result.answer, result.spent, result.calls   # calls: est vs real input per LLM call
```

Graph: `plan -> gate -> execute -> gate -> ... -> final` (plus `replan` and `stop`).
Every LLM call is `check_call` -> call with `max_tokens` from `fw.caps` -> `record_call`
with the provider's usage. The input passed to `check_call` is the last reported
`prompt_tokens` + tiktoken (`o200k_harmony`) for new messages + a margin
(32 + 16 per new message). S is measured once with a real call and cached in
`atf_s_cache.json`. Client retries are off; a 429 is retried (no spend); any
other failed call is charged at input + max_tokens. Tool outputs are truncated
per LLM call (all tool calls of one reply share one limit), and tools run even
after the last allowed call, so no unanswered tool call is left in the context.
The executor replies `REPLAN` to trigger a re-plan (at most 2 per run).

## How the executor must use it

```python
fw = TokenFirewall(registry, caps, budget, task_type, system_tokens=S, task_tokens=Q)
fw.check_call(input_tokens, plan=True)    # planner call (allowed before on_plan)
fw.record_call(input_tokens, output)
report = fw.on_plan(plan)                 # before execution
fw.check_call(input_tokens)               # before EVERY LLM call (raises HardCapReached)
fw.record_call(input_tokens, output)      # after every LLM call, from provider usage
report = fw.after_step(observation)       # after every step
report = fw.on_replan(new_plan)           # if LangGraph re-plans
report = fw.choose(option)                # user's choice on the pause screen
fw.record_final(output); fw.finish("completed")
```

## Design decisions made in code

1. **Hard cap includes the input.** The design doc sets the hard cap at
   `budget - max_tokens`. A call costs its input (S + Q + C) plus its output,
   so that rule can overshoot by the input size. The check here runs before
   every call: allow only if `spent + input + max_tokens <= budget`. This is
   the version that actually guarantees the budget.
2. **High is clamped to the Ceiling.** Actual cost can never exceed the
   Ceiling, so clamping never lowers coverage.
3. **Calibration without leakage.** Samples are added to the registry only
   after a run finishes, so each run's Expected comes from a registry that
   did not contain it. Ratios are recorded only from clean runs (completed,
   Tier 0, no re-plan).
4. **Every plan ends with a final-answer call.** This makes Tier 3 a true
   subset of every other tier, so the ladder is monotone by construction.
5. **Registry stores raw tool outputs** (before truncation); the estimator
   clamps them to the caps.
6. **An empty plan means "answer directly".** The run is only the
   final-answer call; the schema tells the planner to leave `steps` empty
   when no tool is needed.
7. **Planning spend is inside the budget.** Planner calls go through
   `check_call(..., plan=True)` and `record_call` before `on_plan` (capped
   by `plan_max_output_tokens`), so they count toward `spent` and the hard
   cap. Calibration ratios exclude them: `(actual - planning) /
   expected_execution`. Re-plan calls are ordinary capped, counted calls.
8. **Overhead terms keep the Ceiling a true bound.** The real context grows
   by more than `t + o`: each step adds an instruction message (`h_step`),
   each call adds chat-template tokens around its reply and tool result
   (`h_call`), and the final call adds its prompt (`h_final`). The adapter
   measures these from real calls (gpt-oss-20b: 6 tokens per user message,
   at most 5 per call, plus safety margins) and bounds them: step
   descriptions are cut to 64 tokens and only the first tool call of a reply
   is kept. Tests drive every call to its caps and check that the Ceiling is
   never below actual usage.

## Phase 3: collecting data

Once, before the first batch (no LLM; about 2 minutes because searches are paced):

```bash
.venv/bin/python scripts/seed_registry.py
```

Every day, from the project folder: pull the team's latest registry, run the
batch, then commit and push the results.

```bash
git pull --ff-only && .venv/bin/python scripts/batch_runs.py && git add runs/ledger.jsonl atf.db atf.db.seeded.json && git commit -m "Batch runs $(date +%F)" && git push
```

Each step runs only if the previous one succeeded, so a failed pull or a
stopped batch (for example a drift warning) commits nothing.

It runs the task suite (`tasks/suite.json`: `file_qa`, `web_fact`,
`web_calc`, `direct`, about 45 variants each) round-robin until the suite is
done or today's quota is used (900 requests, paced to 90% of 8,000
tokens/min and 30 requests/min). It is safe to stop and restart: finished
runs are skipped, and a run cut off by rate limits is retried next time.
Each start re-measures S and the overheads (~8 requests); if they moved by
more than 2 tokens it runs nothing and says so. Inspect, then re-run with
`--accept-drift` to adopt the new values.

Progress at any time (no API calls):

```bash
.venv/bin/python scripts/batch_runs.py --report
```

Data: `atf.db` (registry and run log), `runs/ledger.jsonl` (one line per
run), `runs/state.json` (today's request count, measurement baseline). The
ledger, `atf.db` and the seeding manifest `atf.db.seeded.json` are committed,
so the run history, registry and calibration data are shared through Git;
`runs/state.json` stays local. Commit them after each day's batch, once it
has finished (the database must not be written to while it is committed);
the daily command above does this.

`atf.db` is a binary file, so Git cannot merge two versions of it. Only one
person should run batches at a time (pull first, push after), which the
calibration needs anyway: runs must be sequential on one registry. The first runs of each type are labelled
`warmup:<type>` and stay out of that type's calibration. A type leaves
warm-up when its tools and the final call each have 5+ samples of every
metric (or after 15 runs).

## Known limitations

**Model version.** Groq has no dated snapshot of `openai/gpt-oss-20b`, and
`system_fingerprint` changes from call to call (it identifies the serving
node), so a silent model update cannot be detected. Only the model id is
pinned. The measured S and overheads in `atf_s_cache.json` would then be
stale without any error: delete the file to re-measure, and re-measure
whenever results drift.

**Data gaps in the registry and run log.**
- **Steps cut off by the hard cap are kept out of the registry, on purpose.**
  Such a step never reaches `after_step`. Its partial numbers are not a
  sample of what the step costs: it made fewer calls than it wanted and its
  last output was never produced. Recording them would teach the registry
  that the tool is cheaper than it is, which pulls Expected and High down
  and weakens the very check that should catch the next runaway. Leaving
  them out has a cost too: the expensive tail of real behaviour is missing
  from the samples, so Expected can still run somewhat low for tools that
  often hit the cap. The hard cap is unaffected either way. Cut-off runs
  still appear in `runs` with outcome `stopped_hard_cap` and their real
  spend, so how often this happens is visible.
- A run whose planner fails twice (`planning_failed`) has no row in `runs`
  and adds no samples. Its spend appears only in the returned `RunResult`.
- The probe calls that measure S and the overheads (about 8 calls, once per
  model and prompt) are not charged to any run budget.
- A call the provider rejects is charged at its worst case and its output is
  logged as `max_tokens`. This biases `llm_output_tokens` upward.
- Re-planned runs and runs that changed tier add samples but no calibration
  ratios (by design), so High is calibrated only on clean runs.

- A tool with only some metrics recorded (for example seeded tool outputs
  but no real runs yet) uses its cap for the missing metrics and is marked
  low confidence until every metric has at least 5 samples.

**Daily quota.** The batch counts only its own requests. Groq's 1,000/day
also includes anything else using the same key that day (the demo, manual
tests). If Groq's quota runs out first, the batch gets a long `retry-after`,
records the current run as aborted, stops, and retries it next time.

**Accuracy of the bound.**
- Token counts use tiktoken `o200k_harmony`, which is gpt-oss's tokenizer.
  With another model the input estimates and overheads are approximate.
- `h_call` is the largest overhead seen in a short probe conversation plus a
  margin, with 2 extra tokens per tool argument beyond the first. Live calls
  measured 2–5 against a bound of 9. Tools with nested arguments are not
  covered by this measurement.
- The final call binds no tools, so its real input is about 200 tokens below
  what the estimate and Ceiling assume (safe, but slightly conservative).
- With an empty registry Expected equals the Ceiling, which for multi-step
  plans is far above real usage, so most plans pause until Phase 3 seeds the
  registry.

## Next phases

- **Phase 2 (done):** LangGraph adapter. Assumptions 1 and 2 verified in
  `spikes/phase2_assumptions.py`; see CLAUDE.md for the Groq findings.
- **Phase 3 (in progress):** seeding and batch tooling done (see above);
  about 160 real runs over 2–4 days.
- **Phase 4:** Streamlit dashboard: plan, three numbers, live spend, pause screen.
- **Phase 5:** Evaluation: prediction error, runaway detection rate,
  comparison with a plain reactive cutoff.
