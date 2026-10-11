**Agent Token Firewall: Project Overview (System Design Version)**

**1. Summary**

Agent Token Firewall is a Python middleware layer for LangGraph plan-and-execute agents. It predicts the token cost of an agent's plan before the plan runs, re-checks that prediction after every step using the real accumulated context, and gives the user control (continue, switch to a cheaper tier, stop, or raise the budget) before the money is spent. It also enforces a hard token cap, so no run can exceed its limit regardless of what the prediction said.

The unit of cost throughout is **tokens**, not dollars. Tokens are exact, while dollar prices depend on the model and provider. The dashboard may show an approximate dollar figure as a display extra, but no logic depends on it.

**2. Problem**

Agents loop through planning, tool calls, observation, and re-planning, and every LLM call resends the context built up so far. Costs therefore grow faster than the number of steps, and a retry loop, an oversized tool output, or a fan-out can burn a large budget before anyone notices. Mainstream observability tools (LangSmith, Helicone, Portkey and similar) watch spend as it happens and react after a threshold is crossed. As far as we know, none of them predict cost before execution.

**3. Objective**

Predict the remaining cost of an agent run before and during execution, state it with an honest confidence level, and act on it before the cost is incurred.

**4. Design Principles**

1.  **Limits make numbers exact.** Anything we cap in code can be bounded exactly. Anything we don't cap gets a calibrated estimate.

2.  **Three numbers, not one.** Spent (exact), high estimate (statistical), and ceiling (guaranteed).

3.  **No LLM inside the firewall.** The estimator is plain rule-based code on top of SQLite data, so it adds almost no overhead and burns no tokens.

4.  **Claim only what we can back.** Exact where it's exact, statistical where it's statistical.

**5. Architecture**

**Library (the real deliverable)**, an importable Python package with these components:

- **Plan Interceptor:** hooks into the LangGraph planner output and the re-plan node, and pauses before execution.

- **Cap Enforcer:** applies max output tokens per LLM call, max LLM calls per step, and truncation of tool outputs before they enter the context.

- **Tool Registry (SQLite):** stores observed distributions per tool and step type: tool output tokens, LLM output tokens, and calls per step (median and 90th percentile).

- **Estimator:** computes expected, high, and ceiling costs.

- **Checkpoint Monitor:** runs after every step, updates the projection, and applies the decision rule.

- **Tier Manager:** builds and selects cheaper alternatives.

- **Logger:** records predicted vs actual tokens per step and per run.

**Dashboard (Streamlit)** visualizes the plan, the three numbers, live spend, and pause decisions. It exists to demonstrate the library.

**6. Plan Format**

The planner is forced, via a Pydantic schema, to output structured steps:

- step_id

- tool: restricted to an enum of the available tools (a fixed list of 3 to 5 for the demo)

- input_description

- required: boolean, used by the tier ladder

The planner's own guess about how many calls a step needs is ignored. The estimator uses calls per step observed in the registry.

**7. Cost Model**

**Symbols:** S = system prompt tokens, Q = task tokens, C_j = context accumulated after step j, t_j = tool output tokens, o_j = LLM output tokens, c_j = calls in step j.

**Expected cost** uses registry medians:

C_0 = 0

For each LLM call in step j:

tokens = (S + Q + C) + o_j

C = C + t_j + o_j

Expected E = sum of tokens over all calls

**Ceiling** uses the same formulas with enforced caps: o_j = max_tokens, t_j = truncation limit, c_j = max calls per step. This is a true upper bound.

**High estimate** is calibrated using split conformal prediction. For each calibration run i, record the expected total E_i (from a registry built without run i) and the actual total A_i, and compute r_i = A_i / E_i. With n runs and coverage q = 0.9, k is the ceil((n+1)q)-th smallest ratio, and:

high = k \* E

The claim is that about 90% of new runs finish at or under the high estimate, provided they resemble the calibration tasks. This needs n of at least 9 to be defined, and we aim for 30 or more per task type. If there is too little data, fall back to the ceiling.

**8. Execution Flow**

1.  LangGraph generates a structured plan.

2.  The firewall intercepts it and computes expected, high, and ceiling.

3.  It compares against the user's token budget.

4.  If the decision rule allows, execution starts.

5.  After every step, the firewall reads real token usage from the API (the source of truth for spent), updates the exact context size C_j, and recomputes:

projected = spent + k_rem \* E_remaining

where k_rem is calibrated the same way, using remaining-cost ratios recorded at checkpoints of calibration runs.

6.  If LangGraph re-plans, the new plan is intercepted and the remaining cost is re-estimated from the real context so far.

**Decision rule at every checkpoint:**

1.  If spent has reached the hard cap, stop immediately.

2.  Else if spent + high remaining is within budget, continue silently.

3.  Else pause and show the user the options.

Re-prediction covers the remaining cost only, added to what has already been spent. Checkpoint overhead is negligible, since it is arithmetic on numbers we already have.

**9. Budget, Threshold, and Hard Cap**

- **Budget:** a per-run token limit set by the user. The default is derived from registry data (for example, a multiple of the median total for that task type) once data exists.

- **Hard cap:** a fixed token limit enforced on the real running total. Because the check runs between LLM calls, one call can overshoot by at most its own max_tokens, so the hard cap is set at budget minus that amount. This is the one absolute guarantee.

> **Implementation note (supersedes the rule above):** a call costs its input (S + Q + C) plus its output, so `budget − max_tokens` can overshoot by the input size. The code checks before every call: allow it only if `spent + input + max_tokens ≤ budget`. See README.md, Design decisions, item 1.

**10. Cheaper Alternatives: The Tier Ladder**

- **Tier 0:** original plan.

- **Tier 1:** same steps with tighter caps (smaller truncation limits, lower max_tokens).

- **Tier 2:** drop steps marked required = false, plus tight caps.

- **Tier 3:** finalize now, with one capped LLM call that answers from the context gathered so far.

Each tier's ceiling is at most the previous tier's, so a cheaper option always exists by construction. The selection rule picks the highest tier whose spent + remaining ceiling fits the budget. Tiers only move down, so it always terminates. This needs a final-answer node in the graph. The ladder guarantees cheaper, not equally good, and the pause screen should say so. If spent already exceeds the budget, nothing can bring it back under, so the user chooses between Tier 3, stopping, or raising the budget.

**11. Pause Screen**

Shows spent so far, expected, high, and ceiling; why the projection changed (for example, a retry or an oversized tool output); a confidence note (low confidence for tools with sparse data); and the options: continue, switch to a tier with its cost, stop, or raise the budget.

**12. Cold Start and Data Collection**

1.  Seed the registry by calling each tool directly on sample inputs and counting output tokens (no LLM needed).

2.  Run a batch of real agent runs for LLM output sizes and call counts, spread over several days because of free-tier rate limits.

3.  Keep updating the registry after every run, using the most recent N samples.

4.  For a tool with no data, use its ceiling and mark the prediction low confidence.

**13. Technology (free tier)**

LangGraph, Python, Groq and Gemini free tiers (pin the model versions tested), SQLite, Streamlit, GitHub.

**14. Scope**

**In scope:** plan-and-execute LangGraph agents, structured planning, cost model with expected, high, and ceiling, checkpoint monitor, hard cap, tier ladder, registry built from our own runs, per-step logging.

**Out of scope (future work):** ReAct-style agents, an ML-based estimator, Monte Carlo simulation of totals, other frameworks, a production dashboard and packaged library, automatic generation of cheaper plans.

**15. Assumptions and Risks (to verify with an early prototype)**

1.  Caps can be enforced inside the LangGraph executor (max_tokens on calls, a call counter per step, tool output truncation). Note that recursion_limit caps graph steps, not tokens.

2.  Free-tier models follow the plan schema reliably.

3.  The calibration multiplier k is stable across runs.

4.  Lower tiers produce meaningful savings.

5.  Our token counts match the provider's reported usage. We treat reported usage as truth.

6.  Coverage guarantees hold only when new tasks resemble calibration tasks.

**16. Claims**

The firewall never lets a run exceed its hard cap, and it predicts the remaining cost with a calibrated, stated confidence. Spent and the ceiling are exact, the high estimate is statistical, and cheaper alternatives are guaranteed cheaper but not guaranteed equal in quality.

**17. Evaluation (planned)**

Predicted vs actual tokens are logged per step and per run from day one. Later analysis: prediction error on normal runs, detection rate on deliberate runaway scenarios, and a comparison against a plain reactive cutoff baseline.

**18. Expected Outcome**

A live demo where a LangGraph agent runs a task, the dashboard shows the upfront prediction, tracks spend per step, catches a deliberate runaway (retry loop, oversized tool output, or fan-out), and moves to a cheaper tier or stops, with predicted-vs-actual numbers visible throughout.
