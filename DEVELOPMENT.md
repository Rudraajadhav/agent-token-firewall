# Agent Token Firewall

Python middleware for LangGraph plan-and-execute agents. It predicts a run's
token cost before execution, re-checks after every step, and guarantees a run
never crosses its token budget.

## Hard rules

- **Cost-model changes need the owner's approval and a calibration reset.** The model
  was frozen for Phase 3 (2026-10-21 to 2026-11-26). The owner approved changes on
  2026-11-29 (per-file statistics for file_reader, plus the planner JSON repair) and on
  2026-12-02 (repeat-read note for file_reader, plus the executor tool-name repair);
  file_qa re-calibrated with them (done 2026-12-03, file_qa-099..138). No other changes to Expected, High or the Ceiling
  (estimator, registry statistics, calibration, overhead terms, or the prompts the agent
  sends) without asking. Every such change forces a reset of the affected types.

- **Costs are in tokens only.** No dollars, prices or per-model rates anywhere.
- **No LLM inside the firewall.** Everything in `atf/` except the adapter is
  arithmetic on registry numbers. LLMs exist only in the agent being guarded
  (planner/executor in the adapter), never in estimation or decisions.
- **Don't change the core logic without asking the owner.** Core = `config.py`,
  `estimator.py`, `calibration.py`, `tiers.py`, `firewall.py`, `registry.py`,
  `plan.py`. Adapters and demos call the hooks; they don't patch around them.
- API keys come from `.env` (never print or commit them).

## Layout

| Module | Role |
|---|---|
| `atf/plan.py` | Pydantic plan; `make_plan_schema(tools)` gives the LLM schema with `tool` as an enum |
| `atf/config.py` | `Caps` and `call_allowed` (hard-cap check) |
| `atf/registry.py` | SQLite Tool Registry, calibration ratios, run/step log |
| `atf/estimator.py` | Expected (registry medians) and Ceiling (caps) |
| `atf/calibration.py` | High via split conformal prediction (needs ≥9 clean runs at q=0.9) |
| `atf/tiers.py` | Tier ladder 0–3, monotone ceilings by construction |
| `atf/firewall.py` | `TokenFirewall`: plan interceptor, checkpoint monitor, decision rule |
| `atf/simulate.py` | Fake agent obeying the cost model — the reference for what an executor must do |

## Cost model

At each step start `C += h_step`; per LLM call `tokens = (S + Q + C) + o_j`, then
`C += t_j + o_j + h_call`; before the final call `C += h_final`. The h terms
(`Overhead`, default 0) are measured by the adapter so the Ceiling is a true bound. S = system prompt, Q = task,
C = accumulated context, t = tool output (truncated), o = LLM output.

## Executor contract

The Ceiling is a true bound only if the executor enforces every cap:

- `fw.check_call(input_tokens)` before **every** LLM call (raises `HardCapReached`);
  `final=True` for the final-answer call, `plan=True` for planner/re-planner calls
  (planner calls happen before `on_plan` and count toward `spent`).
- `max_tokens` on every call = `fw.caps.max_output_tokens`
  (`final_max_output_tokens` for the final call). Read `fw.caps` each time — tiers change it.
- At most `fw.caps.max_calls_per_step` LLM calls per step.
- Tool outputs truncated to `fw.caps.tool_output_limit` tokens; log the raw size.
- `fw.record_call(input, output)` after every call, from the provider's usage.
- `fw.after_step(StepObservation(...))` after every step; `fw.on_replan(plan)` on re-plan.
- Obey `Report.decision`: CONTINUE / PAUSE (show options, `fw.choose`) / STOP.

## Design decisions (see README)

Hard cap: before every LLM call (planner and final included) allow it only if
`spent + input + max output <= budget`. Hard cap includes the input; High = min(Ceiling, max(Expected, k × Expected)); calibration samples
are added only after a run finishes and only from clean runs; every plan ends
with a final-answer call; the registry stores raw (untruncated) tool outputs;
an empty plan means "answer directly"; planning spend is inside the budget but
excluded from calibration ratios: `(actual - planning) / expected_execution`;
a step is called a "possible retry" only when it made more LLM calls than the
registry median for its tool (no data: never); Expected uses typical overheads, tool
output only on the calls that use a tool, and S_final (no tool schemas) for the final
call, while the Ceiling keeps the bounds; rejected calls never become registry samples;
statistics are per task type (5+ samples, else the tool's pool) and per position when a plan
repeats a tool; each step binds only its own tool and uses its own measured S; known
deterministic inputs (files) are priced exactly; `tool_calls_per_step` (calls that returned
tool output) replaces the "all but the last call" assumption, from a type's own samples only;
a deterministic step whose file is known uses that file's own samples first (5+, within the
type) — files differ in whether the model re-reads them; a planner 400 whose only defect is
gpt-oss's stray quote before the closing brace is repaired from `failed_generation`, validated
against the plan schema, and used (the rejected call stays charged at worst case);
an executor 400 whose tool name is the step's tool plus a leaked `<|channel|>…` token is
run as that tool when its arguments validate (the rejected call stays charged and uses
its call slot); a second read of a file already read in the run (`dedupe` tool metadata)
returns a short note instead of a second copy, and the registry still gets the real size.

## Groq facts (from `spikes/phase2_assumptions.py`)

- `max_tokens` is enforced, but on gpt-oss it **includes reasoning tokens**. At the
  default (medium) effort a 200-token cap produced zero visible text. Use
  `reasoning_effort="low"`.
- Planner: `with_structured_output(..., method="function_calling")` (30/30 valid).
  `json_schema` is unreliable on gpt-oss (120b echoes the schema back).
- Use `max_retries=0`: hidden client retries spend tokens the firewall never sees.
  A 429 spends nothing. A 400 `tool_use_failed` spends tokens but returns no usage.
- tiktoken `o200k_harmony` undercounts real `prompt_tokens` by ~65–100 tokens per call
  (chat template + tool-schema formatting). Never pass a raw estimate to `check_call`.
  The adapter uses last reported prompt_tokens + tiktoken(new messages) + margin;
  live runs came out +32 to +54 over real input, with no violations.
- A step cut off by the calls cap would leave an unanswered tool call. The adapter
  runs the tools after the last allowed call, so this never happens.
- Planner at low effort: with empty plans allowed, the model answered tool-free tasks
  in plain text (5/10 valid, a 400 with forced tool choice). The planner prompt must
  say "Always answer by calling the AgentPlan function, even when the steps list is
  empty" (10/10 with it).
- `tool_choice="none"` does not stop gpt-oss from calling a tool (400). The final
  call binds no tools instead.
- `system_fingerprint` changes between calls (it identifies the serving node), so it
  can't detect model drift. Pinning is the model id only: `openai/gpt-oss-20b`.
- Reasoning text is not sent back into later calls, so C grows by visible output only.

## Commands

```bash
.venv/bin/pip install -c constraints.txt -e ".[dev,langgraph,dashboard]"
.venv/bin/pytest -q                       # 1216 tests, must stay green
.venv/bin/python examples/offline_demo.py
.venv/bin/python scripts/evaluate.py      # Phase 5 report -> docs/evaluation.md (read-only)
.venv/bin/python scripts/runaway_runs.py  # live runaway runs (--plan: list only); ~150 requests,
                                          # fresh atf.db snapshot per run -> runs/runaway.jsonl
```

## Phase 3 data collection

- Pacing: rolling 24 h, 90% of 200,000 tokens/day and 90 requests (Groq cut its free
  plan in December 2026 from 30 requests/min and 1,000/day to 10 and 100); a run starts only if
  its whole budget fits. web_calc's budget is 30,000 (suite.json), others 20,000.
- Calibration was reset on 2026-10-19 (`scripts/migrate_2026_10_19.py`, applied; ratios in
  `calibration_archive`). Any future change to Expected needs the same kind of reset.
- 2026-12-02: file_qa reset again for the repeat-read note (`scripts/migrate_2026_12_02.py`,
  applied: 52 ratios archived, samples kept); 40 new file_qa tasks (file_qa-099..138).
- 2026-11-29: file_qa reset again for per-file statistics (`scripts/migrate_2026_11_29.py`,
  applied: 186 samples tagged with their file, 50 ratios archived); 40 new file_qa tasks
  (file_qa-059..098) for its re-calibration. Other types kept their calibration.
- 2026-10-21: web_calc and file_qa reset (35 ratios, `scripts/migrate_2026_10_21.py`, applied);
  file_qa re-warmed; web_fact and direct kept their calibration (prompts and Expected proven
  unchanged). file_reader steps carry a "don't re-read" hint (tool metadata `step_hint`).
- Warm-up ends when a type has 5 samples *of its own* per metric. A `rewarm` ledger event
  restarts a type's warm-up (used 2026-10-20 for file_qa and web_calc, whose pre-binding
  samples were re-tagged `<type>@pre-2026-10-19` by `scripts/rewarm_2026_10_20.py`).
- Seed once: `.venv/bin/python scripts/seed_registry.py`. Daily (README has the one-liner):
  `git pull --ff-only`, `.venv/bin/python scripts/batch_runs.py`, then commit and push
  `runs/ledger.jsonl`, `atf.db` and `atf.db.seeded.json` (tracked; binary db, so one batch
  runner at a time). `runs/state.json` stays local.
- Remote: `origin` = github.com/Rudraajadhav/agent-token-firewall (private).
- Runs must stay sequential (calibration leakage rule). Warm-up runs use label
  `warmup:<type>` so their ratios never enter `<type>` calibration.
- Steps cut off by the hard cap stay out of the registry on purpose (partial data
  would make tools look cheaper). See README, Known limitations.
- `web_search` treats ddgs's "No results found" exception as the output "No results."

## Known limitations (details in README)

Model version can't be pinned beyond the id; cut-off steps stay out of the registry;
Expected uses typical values and the Ceiling the bounds (fixed 2026-10-14; a small
reasoning-token bias remains); file_qa's Expected is ~15% high (a re-read is priced as a
full copy, though it now costs a short note); rejected calls are charged at worst case but logged in
`rejected_calls`, never sampled; `atf_demo.db` is committed for the demo.

## Live setup (2026-12-28)

- `atf/groq_setup.py` is the only place that finds the key (`.env` first, then the environment;
  blank = missing) and turns failures into plain words. `python -m atf.groq_setup` checks a computer.
- 401/403/404 raise `ProviderAccessError` and end the run uncharged (nothing was generated); every
  other rejection is still charged at worst case.
- `seeds/s_cache.json` ships the measured S and overheads, so a first live run needs no probe
  requests. Refresh it from `atf_s_cache.json` whenever they are re-measured.
- A key typed into the dashboard stays in session memory: never write it to disk, logs or
  `os.environ` (a hosted page serves several people from one process).
- Open text files with `encoding="utf-8"` (Windows defaults to cp1252). CI tests all three systems.

## Releases

- Exact versions live in `constraints.txt` (dev, CI, hosted demo); `pyproject.toml` has ranges, so
  the package installs next to other libraries. Test both ends with `uv pip install --resolution`.
- Tool descriptions go through `inspect.cleandoc`: Python 3.13 strips docstring indentation and
  older versions don't, which changed S and the prompt between versions.
- To publish: bump `version`, then create a GitHub release. `.github/workflows/publish.yml` uploads
  it to PyPI by trusted publishing (no token stored).

## Dashboard rules

- Never open `atf.db` or `atf_demo.db` for writing: use `atf.dashboard.data.snapshot` and
  `open_session_registry` (which refuses the originals).
- Offline mode is always labelled "Simulated scenario"; rows it adds are recorded in the
  session copy's `dashboard_synthetic` table and shown as synthetic.
- Read a run through `RunHandle.view()` / `awaiting_answer`, not `build_view(h.events)`: an answered
  pause must disappear at once, and a second click must never answer the next pause.
- `RunHandle.cancel()` ends a live run through `RunCancelled` (a BaseException, so the adapter does
  not treat it as a rejected call). Show model text with `plain()` (Streamlit reads `$` as maths).
- Streamlit reloads only `app.py` on save; restart the server after editing `atf/`.
- Theme in `.streamlit/config.toml`; page CSS, the budget meter and figures in
  `atf/dashboard/ui.py` (same colours). Plain names on screen: Expected = "Typical cost",
  High = "9 in 10 runs stay under", Ceiling = "Worst case".

## Phases

1 core (done) · 2 LangGraph adapter with Groq (done) · 3 cold start (done 2026-11-26: suite finished, 202 runs) ·
4 dashboard (done, redesigned 2026-12-02 with a Results view: `.venv/bin/streamlit run dashboard/app.py`) · 5 evaluation (done 2026-11-29:
`atf/evaluation.py`, `scripts/evaluate.py`; plan and decisions in `docs/phase5-plan.md`) ·
follow-up fixes 2026-11-29 and 2026-12-02 (done; results in `docs/results.html`). Project complete.
Open option (owner's call): price a repeated read as the note in Expected (estimator change + file_qa reset).
