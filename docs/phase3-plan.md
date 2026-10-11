# Phase 3 plan: cold start and real runs

Goal (design doc §12): fill the registry with real distributions, then
collect 30+ clean calibration runs per task type so High stops falling back
to the Ceiling. Everything runs on the Groq free tier.

## Constraints

**Groq free tier, gpt-oss-20b,** read from response headers on 2026-10-11:
- 1,000 requests/day (`x-ratelimit-limit-requests`, resets on a timer);
- 8,000 tokens/minute (`x-ratelimit-limit-tokens`).

A daily token limit may also exist but isn't reported in the headers, so a
long 429 has to be treated as "done for today".

**Per-run cost seen so far:** 2–6 requests and 600–2,700 tokens. TPM allows
about 3 runs per minute, and RPD about 150 runs per day after probes and
headroom.

**DuckDuckGo search:** no key, but it throttles bursts. Searches have to be
paced and their failures handled.

## Script 1: `scripts/seed_registry.py` (no LLM)

1. Read sample inputs from `seeds/tool_inputs.json`: about 25 per tool.
   - Search queries similar to the task suite's.
   - Calculator expressions.
   - File paths into `examples/data/`, extended with more files of varied sizes.
2. Call each tool directly. Count the **raw** output with the adapter's
   tokenizer, and record `reg.add_sample(tool, "tool_output_tokens", n)`.
3. Exclude failures ("Search failed …", "File error …") from the samples and
   report them. Retry search with backoff, and pace it at one query every 3 s.
4. Make it idempotent: a manifest (`seeds/.seeded.json`) records which inputs
   were already seeded, and `--force` re-seeds. Seeded samples age out of the
   50-sample window as real runs arrive.
5. Print per-tool n, median and p90 when done.

**Gap needing a core change (decision 1 below):** `Registry.stats` returns
None when *any* metric is missing. Seeding only `tool_output_tokens`
therefore changes nothing, because Expected keeps using the Ceiling for that
tool until real runs supply `llm_output_tokens` and `calls_per_step`.

## Script 2: `scripts/batch_runs.py` (real agent runs)

**Task suite** (`tasks/suite.json`): task types with templated variants, so
runs resemble each other without being identical. Calibration needs
exchangeable runs. For example:

| task_type | example | tools |
|---|---|---|
| `file_qa` | "Read {file} and report {metric} for {region}" | file_reader (+ calculator) |
| `web_fact` | "Find {fact} about {entity}" | web_search |
| `web_calc` | "Find {quantity} for {a} and {b} and compute their ratio" | web_search ×2, calculator |
| `direct` | "Explain {concept} in two sentences" | none (empty plan) |

**Flow per run:**
- `agent.run(task, budget=20_000, task_type)`.
- `on_pause=continue`. The hard cap still applies, and a continued run stays
  Tier 0, so it still counts as clean.
- Runs are strictly sequential, because each run's Expected must come from a
  registry that didn't contain it.

**Warm-up without polluting calibration:**
- The first runs of each type use the label `warmup:<type>`. These runs are
  priced from an almost empty registry, so their ratios would be far too
  small.
- Once every tool used by a type (and `__final__`) has at least 5 samples,
  the script switches to the real label. This needs no core change.

**Rate limiter:** a `RateLimitedChat` wrapper inside `llm_factory`.
- Before each call it reserves `est_input + max_tokens` in a 60-second
  sliding window, with 10% headroom below the TPM limit.
- It keeps a daily request counter in `runs/state.json`, keyed by UTC date,
  and stops at 900 requests.
- A 429 with a long retry-after ends the day cleanly.

**Resumable:**
- An append-only ledger, `runs/ledger.jsonl`, holds one line per run: task
  id, variant, run_id, label, outcome, spent, expected/high/ceiling, number
  of calls, margin violations, and the minimum gap between estimate and real
  input.
- On restart, finished entries are skipped.

**Drift check:**
- At the start of each day, re-measure S and the overheads, bypassing the
  cache.
- If any value changed by more than 2 tokens, log "possible model change" in
  the ledger and stop for a decision.
- This is the only model-change detector we have, since fingerprints are
  useless.

**Daily summary** (`--report`):
- Runs by outcome and label.
- Calibration ratios per type, and the current k.
- Coverage so far: the share of runs at or below their High.
- Median prediction error.

**Volume:** 4 types × (≈10 warm-up + 30 calibration) ≈ 160 runs, or about 2
days at the limits above. Spreading it over 3–4 days also tests whether k is
stable across days (design doc assumption 3).

## Tests (offline)

- Seeder:
  - with fake tools: excludes failures, is idempotent, records raw sizes;
  - with fake search: pacing and backoff.
- Rate limiter, using a fake clock:
  - never exceeds TPM or RPD;
  - resets at midnight UTC;
  - a long 429 ends the day.
- Batch runner, using the fake provider from the adapter tests:
  - resumes from the ledger;
  - switches warm-up to the real label at n ≥ 5;
  - stops on drift.

## Decisions needed

1. **Per-metric fallback (core change, recommended).** Change
   `Registry.stats` and the estimator so a metric with data uses its median
   and a missing metric uses its cap. The tool is still marked
   low-confidence. Without this, the seeder has no effect on predictions
   until real runs arrive.
2. **Task suite.** Approve these 4 task types, or name your own.
   Generating ~10 more synthetic data files for `file_qa` variety is part
   of the plan.
3. **Hard-cap-stopped steps (data gap).** Option: have the firewall accept a
   partial observation for a step stopped by the hard cap. That's a core
   change, so such steps stop being invisible to the registry. Or leave it
   as a known limitation.
4. **Scheduling.** Run the batch manually each day, or set it up as a
   scheduled daily task.
