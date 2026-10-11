# Agent Token Firewall

Python middleware for LangGraph plan-and-execute agents. It predicts a run's
token cost before execution, re-checks after every step, and guarantees a run
never crosses its token budget.

## Hard rules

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

Hard cap includes the input; High is clamped to Ceiling; calibration samples
are added only after a run finishes and only from clean runs; every plan ends
with a final-answer call; the registry stores raw (untruncated) tool outputs;
an empty plan means "answer directly"; planning spend is inside the budget but
excluded from calibration ratios: `(actual - planning) / expected_execution`.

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
.venv/bin/pip install -e ".[dev,langgraph]"
.venv/bin/pytest -q                       # 591 tests, must stay green
.venv/bin/python examples/offline_demo.py
```

## Phase 3 data collection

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

## Phases

1 core (done) · 2 LangGraph adapter with Groq (done) · 3 cold start (tooling done, collecting) /
real runs · 4 Streamlit dashboard · 5 evaluation.
