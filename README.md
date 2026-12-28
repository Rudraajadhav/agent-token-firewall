# Agent Token Firewall

Python middleware that predicts the token cost of a LangGraph plan-and-execute
agent before it runs, re-checks it after every step, and never lets a run
cross its budget.

- **Predicts** a run's cost from its plan, before anything is spent.
- **Re-checks** after every step, and pauses with cheaper options if the run is heading over.
- **Blocks** any model call that could push the run past its budget.

In 282 real runs, and 15 runs built to run away, none crossed its budget
([results](docs/evaluation.md)). There is no AI inside the firewall: it is arithmetic
on measured costs, counted in tokens.

![A run paused before its first search: predicted up to 48,045 tokens against a budget of 5,500 (simulated scenario)](https://raw.githubusercontent.com/Rudraajadhav/agent-token-firewall/main/docs/demo.png)

## Quick start

```bash
pip install "agent-token-firewall[langgraph] @ git+https://github.com/Rudraajadhav/agent-token-firewall"
```

Set `GROQ_API_KEY` to a free key from <https://console.groq.com/keys>, then:

```python
from langchain_core.tools import tool

from atf import Registry
from atf.langgraph_adapter import FirewalledAgent


@tool
def get_order(order_id: str) -> str:
    """Look up an order by its number."""
    return f"Order {order_id}: 3 lamps, shipped on Monday."


def on_pause(report):
    """Called when the run may go over budget. Here: continue, still capped."""
    print(f"Could reach {report.high_total} of {report.budget} tokens")
    return next(o for o in report.options if o.kind == "continue")


agent = FirewalledAgent(Registry("atf.db"), [get_order], on_pause=on_pause)
result = agent.run("Has order 1042 shipped?", budget=8_000, task_type="orders")
print(result.outcome, result.spent, "of", result.budget)
print(result.answer)
```

The first run measures your tools (about 10 small requests). Predictions start
cautious and tighten as runs finish: after 9 of one `task_type`, the "9 in 10 runs
stay under" figure is based on your own history.

`FirewalledAgent` is a ready-made LangGraph plan-and-execute agent, tested with
`openai/gpt-oss-20b` on Groq. For your own agent loop, call `TokenFirewall` directly:
see [How the executor must use it](#how-the-executor-must-use-it).

## Status

Beta. All five planned phases are done; results are in `docs/results.html` (summary
page) and `docs/evaluation.md` (full tables).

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
| `atf/fake_llm.py` | Offline fake provider and tools (tests, simulated scenarios) |
| `atf/dashboard/` | Dashboard logic: session databases, scenarios, event reducer, runner, charts |
| `dashboard/app.py` | Streamlit dashboard (Phase 4) |

## Run the dashboard and tests

Needs Python 3.11 or newer. Everything runs from the project folder in a
local virtual environment, `.venv`.

**macOS and Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -c constraints.txt -e ".[dev,langgraph,dashboard]"
.venv/bin/python -m streamlit run dashboard/app.py
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -c constraints.txt -e ".[dev,langgraph,dashboard]"
.venv\Scripts\python -m streamlit run dashboard\app.py
```

Simulated mode needs no key. On Windows, use `.venv\Scripts\python` wherever
this file says `.venv/bin/python`. Two more things to try offline:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python examples/offline_demo.py
```

### Live runs

Live runs use the real model on **Groq** (not Grok, which is a different
company). Create your own free key at <https://console.groq.com/keys>; keys start
with `gsk_`. Then either paste it into the dashboard (Live mode; it stays in
memory only), or copy `.env.example` to `.env` and put it after `GROQ_API_KEY=`.

If a live run fails, this says what is wrong. It spends no tokens:

```bash
.venv/bin/python -m atf.groq_setup
```

Groq's free plan allows 10 requests a minute and 100 a day for this model
(checked 2026-12-28). A run uses about 3–10, so expect roughly 10 to 30 runs a day
and an occasional wait of up to a minute, which the dashboard shows.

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
   every call, planner and final calls included: allow it only if
   `spent + input + max output <= budget`. This is the version that actually
   guarantees the budget.
2. **High = min(Ceiling, max(Expected, k × Expected)).** It is never shown
   below Expected (when calibration runs mostly came in under their
   Expected, k < 1 would put it there); raising High can only add coverage,
   so the ~90% claim holds. It is clamped to the Ceiling because actual cost
   can never exceed the Ceiling, so clamping never lowers coverage.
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
9. **"Possible retry" means more calls than usual.** A step that overruns
   its prediction is called a possible retry only when it made more LLM
   calls than the registry median for its tool. A normal step can need
   several calls (a tool call, then a summary); with no data on the tool,
   no retry is claimed.
10. **Expected is the typical cost; the Ceiling is the bound.** Expected
   uses typical overheads (each step's real instruction size, the median
   per-call overhead), adds a step's tool output only on the calls that use a
   tool (all but the closing summary), and prices the final call without tool
   schemas, as the adapter sends it. The Ceiling keeps the bounds and the
   tool output on every call, and also prices the final call without schemas
   (measured, so it stays a true bound). Typical values are clamped to the
   bounds, so Expected <= Ceiling by construction.
11. **Rejected calls are charged, not sampled.** A call the provider rejects
   is charged at its worst case (input + max_tokens) for the budget, and it
   uses a call slot, but its output is unknown, so it is never recorded as an
   `llm_output_tokens` sample. Each one is logged in the `rejected_calls`
   table instead.
12. **Statistics per task type.** The same tool behaves differently in
   different tasks (web_search: 2 calls per step in web_fact, 3 in web_calc on
   2026-10-17). Samples carry their run's task type; a metric uses the type's
   own samples once it has 5, otherwise the tool's whole pool. Warm-up runs
   feed their type's statistics but keep their own calibration label.
13. **Each step binds only its own tool.** With every tool bound, the model
   called the calculator in the middle of searches and file reads (4 of 4 in
   a test; every malformed `calculator<|channel|>commentary` call came from
   this). Each step now binds one tool, so each tool's system size is
   measured, both numbers use the step's own size, and the input estimate
   shifts by the schema difference when consecutive calls bind different tools.
14. **Known inputs are priced exactly.** A deterministic tool whose input is
   named in the task (`file_reader` and a file in the data folder) gets its
   real output size, read from disk or from the per-input record kept in
   `tool_inputs`, instead of the median. Only Expected uses it; the Ceiling
   keeps the cap.
15. **Statistics by position in the plan.** When a plan uses a tool more
   than once, each use keeps its own statistics: in web_calc the first
   search step looks up both cities (3 calls, ~680 tokens per search) and
   the second needs no search (1 call). A metric uses the most specific pool
   with 5 samples: same task type and position, same task type, the tool's
   whole pool. Rows without a position count as the first.
16. **Calls that returned tool output are recorded.** Expected used to
   assume a step's last call is a summary (tool output on all calls but
   one). When a step hits the call cap without summarising, every call
   carries tool output; the registry now records how many did. It is used
   only from a task type's own samples (5+), so one type's tool use never
   changes another type's Expected; until then the old assumption applies.
17. **Statistics per known input.** Whether the model re-reads a file
   depends on the file: it reads support_tickets.csv once and re-reads the
   sales files, so a pooled median over-predicted file_qa (actual ÷ Expected
   0.72). A file_reader step whose file is known (decision 14) now uses that
   file's own samples first, once there are 5 within the task type.
18. **The planner's stray-quote defect is repaired.** gpt-oss sometimes ends
   the plan's arguments with `"` instead of `}`; Groq rejects the call (400,
   no usage) and returns the text. The adapter tries that one edit, validates
   the result against the plan schema (tools as an enum) and uses it. The
   rejected call stays charged at its worst case.
19. **The executor's leaked tool name is repaired.** gpt-oss sometimes calls
   `calculator<|channel|>commentary`: a chat-template token stuck to the
   name. Groq rejects it (400, no usage) and each rejection is charged at
   worst case, so two or three of them reached the hard cap (file_qa-064,
   -096). If the name before the leak is exactly the step's tool and the
   arguments validate against its schema, the adapter runs that tool call.
   The rejected call stays charged and uses its call slot.
20. **A repeated read returns a short note.** Per-file statistics (17) fixed
   the typical prediction but not the spread: the model re-reads the same
   file only sometimes, so costs cluster at 1× and 2× and High had to reach
   ~2×. Since 2026-12-02 a second read of a file already read in the run
   returns "You already read … answer from it" instead of a second copy
   (tool metadata `dedupe`). The registry still records the file's real
   size. This changes what the agent sees, so file_qa was reset again
   (`scripts/migrate_2026_12_02.py`) and re-calibrated on 40 new tasks. High fell
   from 2.14× to 1.25× Expected; Expected is now ~15% high for file_qa, because it
   still prices a re-read as a full copy (see Known limitations).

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
`web_calc`, `direct`, about 45 variants each; budget 20,000 tokens per run,
30,000 for web_calc) round-robin until the suite is done or the daily quota
is used. Pacing: 90% of Groq's limits (10 requests/min, 8,000 tokens/min,
100 requests/day and 200,000 tokens/day; 30 and 1,000 requests until December 2026) over a rolling 24 hours. Groq's
headers don't report the daily token limit; it stopped the 2026-10-17 batch.
A run starts only if its whole budget fits in what is left, so the batch
stops cleanly between runs. It is safe to stop and restart: finished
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

## Phase 4: dashboard

```bash
.venv/bin/pip install -c constraints.txt -e ".[dev,langgraph,dashboard]"
.venv/bin/streamlit run dashboard/app.py
```

- **Simulated mode** (default, labelled on screen): seven scripted scenarios
  run offline with a fake model and fake tools. They cover a normal run, an
  oversized tool output, a retry loop, a fan-out, answering directly, the
  hard cap, and *Model glitches* (a repaired tool call and a skipped re-read,
  decisions 19 and 20). Predictions come from a session copy of `atf_demo.db`.
  *Add practice runs* adds 10 synthetic Normal runs to that copy, so High is
  calibrated and the Normal run passes while the runaways pause. Everything
  offline mode adds is marked synthetic in the history, the registry view
  and the calibration note.
- **Live mode** (opt-in): one Groq run per click, predicted from a read-only
  snapshot of `atf.db` (Phase 3 calibration), paced by its own limiter
  (90 requests/day, in `runs/dashboard_quota.json`; a key pasted into the page is
  counted separately). It shares Groq's daily
  quota with the batch, and the page says so.
- **Run view** (redesigned 2026-12-02): a one-sentence headline in plain
  words, a budget meter (spend against the budget, with Expected, High and
  the Ceiling marked on one scale), the five figures under plain names
  ("Typical cost", "9 in 10 runs stay under", "Worst case"), the plan with
  predicted and actual tokens and notes for repairs and skipped re-reads, a
  numbered *What happened* story, spend per LLM call with the projected
  total, and the pause screen (design doc §11) with every option's
  worst-case cost. *How it works* explains the three checks for newcomers.
- **Results view:** the Phase 5 evaluation, read live from `runs/*.jsonl`
  and `atf.db` (read-only, `atf/evaluation_data.py`): guarantees, prediction
  accuracy and coverage per task type, the runaway runs, the comparison with
  a simple cutoff, and how often the 2026-12-02 fixes fired.
- The dashboard never writes to `atf_demo.db` or `atf.db`; tests check both
  files are byte-for-byte unchanged.

## Known limitations

**file_qa's typical prediction is ~15% high.** Since the repeat-read note
(decision 20), a second read costs a short note, but Expected still prices
it as a full copy of the file (median actual ÷ Expected 0.85 on the last 40
runs). High and the guarantees are unaffected. Pricing a re-read as the note
would fix it; that is an estimator change and needs another file_qa reset.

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
- Re-planned runs and runs that changed tier add samples but no calibration
  ratios (by design), so High is calibrated only on clean runs.
- A tool with only some metrics recorded (for example seeded tool outputs
  but no real runs yet) uses its cap for the missing metrics and is marked
  low confidence until every metric has at least 5 samples.

**Expected's residual bias.** Before decision 10, real runs finished at
0.6–0.75 of Expected, so High was always floored to Expected. With it,
Expected is within a few percent (see the live numbers in the final report of
2026-10-14). One small bias remains: an LLM reply's reasoning tokens are
counted into the context Expected re-sends, but reasoning is never re-sent,
so Expected stays a few percent high when replies carry much reasoning.
Fixing it needs visible output stored per call in the registry. Calibration
ratios recorded before 2026-10-14 were computed against the old Expected.

**Rejected tool calls.** gpt-oss sometimes emits a malformed tool name (for
example `calculator<|channel|>commentary`) and Groq rejects the call with a
400. The call is charged at its worst case (input + max_tokens), which keeps
the budget guarantee but can inflate a run's spend noticeably (2 of 7 calls
in one live smoke test, +2,392 tokens). The registry is not affected
(decision 11); see the `rejected_calls` table for how often it happens.

**Calibration was reset on 2026-10-19.** The estimator changes (decisions
12–14) changed Expected, so `scripts/migrate_2026_10_19.py` archived all 77
ratios (37 calibration runs) in `calibration_archive` and tagged existing
samples with their task type. No sample was deleted. Calibration restarts
at zero: High equals the Ceiling until a type has 9 new clean runs.

**file_qa and web_calc are re-warming (2026-10-20).** Step-only binding
removed the calculator detours, so file and search steps now take 2 calls
where the 2026-10-17 history says 3 (11 of 13 file_qa file steps, 22 of 24
web_calc search steps; a live file_qa check gave 0.62, and 0.98 when
re-priced with 2 calls). `scripts/rewarm_2026_10_20.py` re-tagged those
266 samples as `<type>@pre-2026-10-19` (kept, still in each tool's shared
pool) and wrote a `rewarm` ledger event, so both types run as `warmup:`
until they have 5 fresh samples of their own per metric. Warm-up ratios
stay out of calibration.

**web_calc and file_qa were reset again on 2026-10-21** (decisions 15–16;
`scripts/migrate_2026_10_21.py`): 35 ratios archived for those two types
only, web_calc's search samples split by position (exactly, from their
write order), and file_qa re-warmed. web_fact and direct kept their ratios;
their prompts and Expected were shown to be byte-for-byte / number-for-number
unchanged.

**The file_reader step hint did not change behaviour (one live run).** A
line "do not read the same file again" is added to file_reader steps only.
In the live check the model still read `sales_2025.csv` three times; the
cost is now priced correctly anyway (decision 16), at 0.99 once file_qa has
its own samples.

**Daily quota.** The batch counts only its own requests. Groq's 100/day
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

## Phases

- **Phase 1 (done):** core library: estimator, calibration, tiers, firewall.
- **Phase 2 (done):** LangGraph adapter. Assumptions 1 and 2 verified in
  `spikes/phase2_assumptions.py`; see DEVELOPMENT.md for the Groq findings.
- **Phase 3 (done 2026-11-26):** 202 real runs; cost model frozen throughout.
- **Phase 4 (done; redesigned 2026-12-02):** Streamlit dashboard with a Results view (see above).
- **Phase 5 (done 2026-11-29):** `scripts/evaluate.py`, 15 live runaway runs
  (`scripts/runaway_runs.py`), results in `docs/results.html` and `docs/evaluation.md`.
- **Fixes (2026-11-29):** decisions 17 and 18; file_qa re-calibrated on 40 new tasks
  (median actual ÷ Expected 0.72 → 0.98; false alarms unchanged).
- **Fixes (2026-12-02):** decisions 19 and 20; file_qa re-calibrated on 40 more tasks
  (file_qa-099..138): High ÷ Expected 2.14 → 1.25, false alarms at 1.5× 20/27 → 17/31,
  at 2× 17/27 → 12/31; Expected now 15% high (it still prices a re-read as a full copy).

## Licence

MIT, see [LICENSE](LICENSE).
