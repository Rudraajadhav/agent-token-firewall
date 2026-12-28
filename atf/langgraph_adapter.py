"""LangGraph plan-and-execute adapter for the Token Firewall (Phase 2).

Graph:  plan -> gate -> execute -> gate -> ... -> final
                 \\-> stop       \\-> replan -> gate

- plan / replan: planner LLM with `with_structured_output(make_plan_schema(...))`,
  checked with `fw.check_call(plan=True)` and recorded with `fw.record_call`.
  A re-plan is handed to `fw.on_replan`.
- gate: obeys the firewall's Report (CONTINUE / PAUSE via `on_pause` / STOP).
- execute: one plan step. Every LLM call is preceded by `fw.check_call` and
  followed by `fw.record_call` with the provider's usage. Enforces max_tokens,
  max calls per step and tool-output truncation from `fw.caps` (read fresh on
  every call, because tiers change them).
- final: the capped final-answer call (no tools bound).

Token accounting (design doc assumption 5: provider usage is the truth):
- The input size passed to check_call is the last provider-reported
  prompt_tokens for that conversation, plus tiktoken counts of the messages
  added since, plus a safety margin. A first call uses S + Q.
- S is measured once per (model, prompt, tools) with a real call and cached.
- The cost-model overheads (h_step, h_call, h_final) are measured once per
  model from real calls and cached. They are bounded by construction: step
  descriptions are cut to DESC_LIMIT tokens, prompts are fixed, and only the
  first tool call of a reply is kept. So the Ceiling is a true upper bound.
- Client retries are off. A 429 spends nothing and is retried here. Any other
  failed call is charged at its worst case (input + max_tokens), because the
  provider may have spent tokens without reporting usage.

Costs are tokens only. There is no LLM inside the firewall: only the agent
being guarded calls the model.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import statistics
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TypedDict

import tiktoken
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph

from .config import Caps
from .estimator import Overhead
from .firewall import Decision, HardCapReached, Option, Report, StepObservation, TokenFirewall
from .plan import Plan, PlanStep, make_plan_schema, to_plan
from .registry import Registry

log = logging.getLogger(__name__)

# Pinned model. Groq has no dated snapshots for this id, so every call also
# logs `system_fingerprint`; a change there means the served model changed.
MODEL = "openai/gpt-oss-20b"
REASONING_EFFORT = "low"   # gpt-oss counts reasoning inside max_tokens

# Safety margin on top of (last prompt_tokens + tiktoken of new messages).
# Spike data (gpt-oss-20b): the per-message chat-template overhead was ~7
# tokens and the fixed overhead ~55-65 tokens, which the last prompt_tokens
# already contains. Margins are about 2x the observed overhead.
MARGIN_BASE = 32
MARGIN_PER_MESSAGE = 16

ENC = tiktoken.get_encoding("o200k_harmony")   # gpt-oss tokenizer

PLANNER_SYSTEM = (
    "You are the planner of a tool-using agent. Break the user's task into the "
    "fewest steps needed. Each step uses exactly one tool from: {tools}. Do not add a "
    "final-answer step; it is added automatically. If the task can be answered "
    "directly without any tool, return an empty steps list. Mark a step "
    "required=false if the task can still be answered without it. Always answer by "
    "calling the AgentPlan function, even when the steps list is empty. Never answer "
    "the task yourself."
)
EXECUTOR_SYSTEM = (
    "You execute one step of a plan at a time. Use only the tool named in the "
    "current step. Keep replies short. When the step is done, reply with a brief "
    "summary of what you found. If the rest of the plan can no longer work, reply "
    "with the single word REPLAN."
)
STEP_PROMPT = "Step {step_id}: use the {tool} tool to {desc}"
FINAL_PROMPT = ("All steps are done. Answer the original task now from the results "
                "above. Do not call any tools.")
REPLAN_PROMPT = ("Progress so far (completed steps and their results):\n{progress}\n\n"
                 "Plan the REMAINING steps only. Return an empty list if the task can "
                 "now be answered.")
REPLAN_MARKER = "REPLAN"


def failed_generation(error: BaseException | None) -> str | None:
    """The model output a provider returned with a 400 `tool_use_failed`
    (Groq puts it in the error body), or None."""
    if error is None:
        return None
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        text = str(error)
        start = text.find("{")
        try:
            body = ast.literal_eval(text[start:]) if start >= 0 else None
        except (ValueError, SyntaxError):
            body = None
    if not isinstance(body, dict):
        return None
    inner = body.get("error", body)
    gen = inner.get("failed_generation") if isinstance(inner, dict) else None
    return gen if isinstance(gen, str) else None


def repair_plan(error: BaseException | None, schema: type) -> Plan | None:
    """Recover a plan from one known planner defect on gpt-oss: the arguments
    end with a stray quote instead of their closing brace, e.g.
    `{"steps":[...]"`. Only that edit (and a missing final brace) is tried,
    and the result must validate against the plan schema (tools as an enum)."""
    gen = failed_generation(error)
    if not gen:
        return None
    head, sep, args = gen.partition('"arguments":')
    if not sep:
        return None
    args = args.strip()
    if args.endswith("}"):
        args = args[:-1].rstrip()        # the wrapper's own closing brace
    for candidate in (args, args + "}", args.rstrip('"') + "}"):
        try:
            data = json.loads(candidate)
            return to_plan(schema.model_validate(data))
        except (ValueError, TypeError):
            continue
    return None


CHANNEL_LEAK = "<|channel|>"


def repair_tool_call(error: BaseException | None, tool: BaseTool) -> dict | None:
    """Recover a tool call from one known executor defect on gpt-oss: the tool
    name carries a leaked chat-template token, e.g. `calculator<|channel|>commentary`,
    so the provider rejects the call. Repaired only when the name before the
    leak is exactly the step's tool and the arguments validate against its
    schema. Returns the arguments, or None."""
    gen = failed_generation(error)
    if not gen:
        return None
    try:
        data = json.loads(gen)
    except ValueError:
        return None
    name = data.get("name") if isinstance(data, dict) else None
    if not isinstance(name, str) or CHANNEL_LEAK not in name:
        return None
    if name.split(CHANNEL_LEAK, 1)[0].strip() != tool.name:
        return None
    args = data.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    try:
        tool.get_input_schema().model_validate(args)
    except Exception:
        return None
    return args


REPEAT_READ_NOTE = ("You already read {path} earlier in this run; its contents are in the "
                    "conversation above. Answer from them.")


# Probe user messages for measuring S. The planner's tool call is forced, so
# its probe must be a task it will actually plan (a bare "ping" gets a 400).
EXECUTOR_PROBE = "ping"
PLANNER_PROBE = "Write a haiku about autumn."
PLANNER_PROBE_MAX_TOKENS = 256
RATE_LIMIT_WAITS = (5, 15, 30, 60)
MAX_RATE_LIMIT_WAIT = 120   # a longer retry-after means the daily quota is used up

# Overhead measurement (see measure_overheads).
DESC_LIMIT = 64          # step input_description is cut to this many tokens
OVERHEAD_SYSTEM = ("You are a test harness. Follow the user's instructions exactly and "
                   "keep replies to one word.")
OVERHEAD_TASK = ("Call the echo tool with text alpha. After its result, call it with text "
                 "beta. After that result, reply with the word done.")
OVERHEAD_PROBE_CALLS = 4
CALL_OVERHEAD_SAFETY = 4   # added to the largest observed per-call overhead
# The probe tool has one argument. Re-serialized arguments (json.dumps adds a
# space after ':' and ',') can cost about 2 more tokens per extra argument.
PER_EXTRA_ARG = 2
MSG_OVERHEAD_SAFETY = 2    # added to the observed per-message overhead


# ---- token counting ---------------------------------------------------------
def count_text(text: str) -> int:
    return len(ENC.encode(text, disallowed_special=()))


def count_message(m: BaseMessage) -> int:
    content = m.content if isinstance(m.content, str) else json.dumps(m.content)
    n = count_text(content)
    for tc in getattr(m, "tool_calls", None) or []:
        n += count_text(tc["name"]) + count_text(json.dumps(tc["args"]))
    return n


PATH_RE = re.compile(r"[\w./-]+\.(?:csv|txt|log|md|json|tsv)\b")


def _mentioned_paths(text: str) -> list[str]:
    """File paths named in a task or step description, e.g. 'notes/meeting.txt'."""
    return list(dict.fromkeys(p.removeprefix("./") for p in PATH_RE.findall(text)))


def input_key(args: dict) -> str:
    """Key for a deterministic tool's input: a single argument as itself
    (a file path, an expression), several as sorted JSON."""
    if len(args) == 1:
        value = str(next(iter(args.values()))).strip()
        return value.removeprefix("./")
    return json.dumps(args, sort_keys=True)


def margin(new_messages: int) -> int:
    return MARGIN_BASE + MARGIN_PER_MESSAGE * new_messages


class InputCounter:
    """Pre-call input size for one conversation.

    `reported` is the provider's prompt_tokens for the first `seen` messages
    (or S + Q before the first call). New messages are counted with tiktoken.
    """

    def __init__(self, reported: int, seen: int):
        self.reported, self.seen = reported, seen

    def estimate(self, msgs: list[BaseMessage]) -> int:
        new = msgs[self.seen:]
        return self.reported + sum(count_message(m) for m in new) + margin(len(new))

    def update(self, prompt_tokens: int, sent: int) -> None:
        self.reported, self.seen = prompt_tokens, sent


# ---- provider calls -----------------------------------------------------------
def groq_kwargs(max_tokens: int, api_key: str | None = None) -> dict[str, Any]:
    # max_retries=0: hidden retries would spend tokens the firewall never sees.
    # Without `api_key`, the client reads GROQ_API_KEY from the environment.
    return dict(model=MODEL, temperature=0, max_retries=0,
                reasoning_effort=REASONING_EFFORT, max_tokens=max_tokens,
                **({"api_key": api_key} if api_key else {}))


def groq_llm(max_tokens: int) -> BaseChatModel:
    from langchain_groq import ChatGroq
    return ChatGroq(**groq_kwargs(max_tokens))


def _is_rate_limit(e: Exception) -> bool:
    return getattr(e, "status_code", None) == 429 or type(e).__name__ == "RateLimitError"


class RateLimitExhausted(RuntimeError):
    """No more requests possible for now (429s kept coming, a long
    retry-after, or a local daily limit). Nothing was spent, so it is never
    charged; the caller should stop and resume later."""


class ProviderAccessError(RuntimeError):
    """The provider refused the key, the account or the model (401, 403, 404).
    Nothing was generated, so nothing is charged, and every later call would
    fail the same way: the run ends here with the reason."""


ACCESS_STATUS = (401, 403, 404)


def _retry_after(e: Exception) -> float | None:
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def with_rate_limit_retry(fn: Callable[[], Any], sleep: Callable[[float], None] = time.sleep):
    """Retry only on 429 (the request was refused, no tokens were spent)."""
    for wait in (*RATE_LIMIT_WAITS, None):
        try:
            return fn()
        except RateLimitExhausted:
            raise
        except Exception as e:
            if getattr(e, "status_code", None) in ACCESS_STATUS:
                raise ProviderAccessError(str(e)[:300]) from e
            if not _is_rate_limit(e):
                raise
            after = _retry_after(e)
            if wait is None or (after is not None and after > MAX_RATE_LIMIT_WAIT):
                raise RateLimitExhausted(f"rate limited (retry-after={after}): {str(e)[:300]}") from e
            wait = max(wait, after or 0)
            log.info("rate limited, waiting %ss", wait)
            sleep(wait)


def _usage(msg: AIMessage) -> tuple[int, int]:
    u = msg.usage_metadata
    if not u:
        raise RuntimeError("provider returned no usage; cannot account for this call")
    return u["input_tokens"], u["output_tokens"]


def _reasoning(msg: AIMessage) -> int:
    return ((msg.usage_metadata or {}).get("output_token_details") or {}).get("reasoning", 0) or 0


# ---- S measurement --------------------------------------------------------------
def measure_system_tokens(invoke_probe: Callable[[list[BaseMessage]], AIMessage],
                          system_prompt: str, probe_text: str, key_parts: list[str],
                          cache_path: str | Path | None,
                          sleep: Callable[[float], None] = time.sleep) -> int:
    """S = prompt_tokens of [system, probe_text] minus tiktoken(probe_text).

    Measured with a real call once per (model, prompt, tool schemas) and
    cached. It includes the chat-template and tool-schema overhead that a
    tiktoken count of the prompt alone misses. The probe is setup cost and
    is not charged to any run.
    """
    key = hashlib.sha256("\x00".join([MODEL, system_prompt, *key_parts]).encode()).hexdigest()[:16]
    cache: dict[str, int] = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    if key in cache:
        return cache[key]
    msg = with_rate_limit_retry(
        lambda: invoke_probe([SystemMessage(system_prompt), HumanMessage(probe_text)]), sleep)
    s = _usage(msg)[0] - count_text(probe_text)
    if cache_path:
        cache[key] = s
        Path(cache_path).write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return s


@tool
def echo(text: str) -> str:
    """Return the text unchanged."""
    return text


def measure_overheads(llm_factory: Callable[[int], BaseChatModel], cache_path: str | Path | None,
                      sleep: Callable[[float], None] = time.sleep) -> dict[str, int]:
    """Measure, with real calls, what the context gains beyond the cost model's t and o.

    msg:  template tokens around one user message
          = prompt([sys, u, u]) - prompt([sys, u]) - tiktoken(u)
    call: template tokens around one reply plus its tool result, relative to
          the reply's visible output (output_tokens - reasoning_tokens), which
          is <= o. Largest observed value over a short tool-calling
          conversation, plus a safety margin.

    Measured once per model and cached; not charged to any run.
    """
    key = f"overhead|{MODEL}|v1"
    cache: dict[str, Any] = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    if key in cache:
        return cache[key]
    call = lambda model, msgs: with_rate_limit_retry(lambda: model.invoke(msgs), sleep)

    plain = llm_factory(1)
    one = [SystemMessage(OVERHEAD_SYSTEM), HumanMessage(EXECUTOR_PROBE)]
    p1 = _usage(call(plain, one))[0]
    p2 = _usage(call(plain, one + [HumanMessage(EXECUTOR_PROBE)]))[0]
    h_msg = p2 - p1 - count_text(EXECUTOR_PROBE)

    model = llm_factory(256).bind_tools([echo], parallel_tool_calls=False)
    msgs: list[BaseMessage] = [SystemMessage(OVERHEAD_SYSTEM), HumanMessage(OVERHEAD_TASK)]
    samples, prev = [], None   # prev = (prompt_tokens, visible_output, added_tokens)
    for _ in range(OVERHEAD_PROBE_CALLS):
        r = call(model, msgs)
        prompt_tokens, out = _usage(r)
        if prev is not None:
            samples.append(prompt_tokens - prev[0] - prev[1] - prev[2])
        calls = r.tool_calls[:1]
        msgs.append(AIMessage(r.content, tool_calls=calls))
        if calls:
            result = str(echo.invoke(calls[0]["args"]))
            msgs.append(ToolMessage(result, tool_call_id=calls[0]["id"]))
            added = count_text(result)
        else:
            msgs.append(HumanMessage("ok"))
            added = count_text("ok") + h_msg   # the user message is not part of h_call
        prev = (prompt_tokens, out - _reasoning(r), added)
    if len(samples) < 2:
        raise RuntimeError("overhead probe produced too few samples")
    result = {"msg": h_msg + MSG_OVERHEAD_SAFETY,
              "call": max(0, max(samples)) + CALL_OVERHEAD_SAFETY,
              "samples": samples}
    if cache_path:
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8")) if Path(cache_path).exists() else {}
        cache[key] = result
        Path(cache_path).write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return result


def cut(text: str, limit: int) -> str:
    return ENC.decode(ENC.encode(text, disallowed_special=())[:limit])


# ---- results -----------------------------------------------------------------
@dataclass
class CallRecord:
    kind: str                 # "plan" | "step" | "final"
    step_id: int | None
    est_input: int
    max_output: int
    real_input: int | None    # None for a rejected call (charged at worst case)
    output: int | None
    fingerprint: str | None = None
    error: str | None = None
    reasoning: int = 0        # reasoning tokens inside `output` (not resent)
    tool_tokens: int = 0      # kept tool-result tokens appended after this call


@dataclass
class RunResult:
    outcome: str              # completed | stopped | stopped_hard_cap | planning_failed
    answer: str | None
    spent: int
    budget: int
    plan: Plan | None
    first_report: Report | None
    calls: list[CallRecord]
    reports: list[Report] = field(default_factory=list)
    firewall: TokenFirewall | None = None
    plan_repairs: int = 0     # rejected planner outputs that were repaired and used
    tool_repairs: int = 0     # rejected executor tool calls that were repaired and run
    repeat_reads: int = 0     # repeated reads answered with REPEAT_READ_NOTE

    @property
    def margin_violations(self) -> list[CallRecord]:
        return [c for c in self.calls if c.real_input is not None and c.real_input > c.est_input]


PauseHandler = Callable[[Report], "Option | tuple[Option, int]"]


@dataclass
class Event:
    """A milestone of a run, for observers such as the dashboard.

    kind: plan | step_start | call | step | replan | pause | choice | finish,
    plus repair (a rejected model output was repaired and used: data `what` is
    "plan" or "tool call") and repeat_read (a second read of an input got a
    short note: data `path`, `step_id`).
    Every event carries a snapshot of the firewall: spent, budget, tier,
    steps (the current plan), done (finished step ids) and predicted
    (tokens per pending step, from the latest projection).
    """
    kind: str
    data: dict[str, Any]


EventHandler = Callable[[Event], None]


def stop_on_pause(report: Report) -> Option:
    return next(o for o in report.options if o.kind == "stop")


class _State(TypedDict, total=False):
    outcome: str


# ---- the adapter -----------------------------------------------------------------
class FirewalledAgent:
    """Plan-and-execute LangGraph agent guarded by a TokenFirewall.

    `llm_factory(max_tokens)` must return a chat model whose every call is
    capped at `max_tokens` and reports usage. The default is Groq gpt-oss-20b.
    """

    def __init__(self, registry: Registry, tools: list[BaseTool], caps: Caps = Caps(),
                 llm_factory: Callable[[int], BaseChatModel] = groq_llm,
                 on_pause: PauseHandler = stop_on_pause,
                 s_cache_path: str | Path | None = "atf_s_cache.json",
                 max_replans: int = 2, max_plan_attempts: int = 2, coverage: float = 0.9,
                 sleep: Callable[[float], None] = time.sleep,
                 on_event: EventHandler | None = None):
        if not tools:
            raise ValueError("at least one tool is required")
        self.reg, self.caps, self.llm_factory = registry, caps, llm_factory
        self.tools = {t.name: t for t in tools}
        self.on_pause, self.s_cache_path, self.on_event = on_pause, s_cache_path, on_event
        self.max_replans, self.max_plan_attempts = max_replans, max_plan_attempts
        self.coverage, self.sleep = coverage, sleep
        self.plan_schema = make_plan_schema(list(self.tools))
        self.planner_system = PLANNER_SYSTEM.format(tools=", ".join(self.tools))
        tool_schemas = [json.dumps(convert_to_openai_tool(t), sort_keys=True) for t in tools]
        plan_schema = json.dumps(self.plan_schema.model_json_schema(), sort_keys=True)
        self.S_exec = measure_system_tokens(
            lambda m: self._executor_llm(1).invoke(m), EXECUTOR_SYSTEM, EXECUTOR_PROBE,
            tool_schemas, s_cache_path, sleep)
        self.S_plan = measure_system_tokens(
            lambda m: self._planner(PLANNER_PROBE_MAX_TOKENS).invoke(m)["raw"],
            self.planner_system, PLANNER_PROBE, [plan_schema], s_cache_path, sleep)
        # The final call is sent without tool schemas: its S is measured the same
        # way, with no tools bound.
        self.S_final = measure_system_tokens(
            lambda m: self.llm_factory(1).invoke(m), EXECUTOR_SYSTEM, EXECUTOR_PROBE,
            ["no tools: final call"], s_cache_path, sleep)
        # Each step binds only its own tool (binding all of them let the model call
        # the calculator in the middle of a search, which is where every malformed
        # `calculator<|channel|>commentary` call came from), so each tool has its own S.
        self.S_tool = {
            t.name: measure_system_tokens(
                lambda m, t=t: self.llm_factory(1).bind_tools([t], parallel_tool_calls=False).invoke(m),
                EXECUTOR_SYSTEM, EXECUTOR_PROBE, [schema, "this tool only"], s_cache_path, sleep)
            for t, schema in zip(tools, tool_schemas)}
        measured = measure_overheads(llm_factory, s_cache_path, sleep)
        # The longest empty step message any tool can produce (name + its hint).
        step_template = max(count_text(self.step_message(
            PlanStep(step_id=9999, tool=name, input_description=""))) for name in self.tools)
        # +2: tiktoken counts of concatenated strings can differ by a token at the joins.
        max_args = max(len(t.args) for t in tools)
        # Bounds, for the Ceiling.
        self.overhead = Overhead(step=measured["msg"] + step_template + DESC_LIMIT + 2,
                                 call=measured["call"] + PER_EXTRA_ARG * max(0, max_args - 1),
                                 final=measured["msg"] + count_text(FINAL_PROMPT) + 1)
        # Typical values, for Expected: the measured per-message overhead without
        # its safety margin, the median per-call overhead, and (per step) the
        # real size of the step's instruction message.
        self.msg_overhead = measured["msg"] - MSG_OVERHEAD_SAFETY
        self.typical_overhead = Overhead(
            step=0, call=max(0, round(statistics.median(measured["samples"]))),
            final=self.msg_overhead + count_text(FINAL_PROMPT))

    def step_message(self, step: PlanStep) -> str:
        """The instruction message the executor sends at the start of a step,
        plus the tool's own `step_hint` if it has one (only file_reader does)."""
        text = STEP_PROMPT.format(step_id=step.step_id, tool=step.tool,
                                  desc=cut(step.input_description, DESC_LIMIT))
        tool = self.tools.get(step.tool)
        hint = (getattr(tool, "metadata", None) or {}).get("step_hint")
        return f"{text}\n{hint}" if hint else text

    def typical_step_overhead(self, step: PlanStep) -> int:
        return self.msg_overhead + count_text(self.step_message(step))

    def step_system(self, step: PlanStep) -> int:
        """S of a step's calls: the executor prompt plus only that tool's schema."""
        return self.S_tool.get(step.tool, self.S_exec)

    def tool_output_hint(self, step: PlanStep, task: str) -> int | None:
        """The exact output size of a deterministic tool whose input is known
        before the run, or None. For file_reader: the files the step (or else
        the task) names, sized from the registry's per-input record or from
        disk. The largest one counts, since a reply reads one file per call."""
        known = self._known_inputs(step, task)
        return max(known.values()) if known else None

    def step_input_key(self, step: PlanStep, task: str) -> str | None:
        """The input a deterministic step will read, for per-input registry
        statistics: the largest file it names (the one `tool_output_hint`
        prices), or None."""
        known = self._known_inputs(step, task)
        return max(known, key=lambda p: (known[p], p)) if known else None

    def _known_inputs(self, step: PlanStep, task: str) -> dict[str, int]:
        """{path: size} for the files a deterministic step (or else the task)
        names that can be sized; empty for other tools."""
        tool = self.tools.get(step.tool)
        root = (getattr(tool, "metadata", None) or {}).get("root")
        if not root:
            return {}
        out = {}
        for p in _mentioned_paths(step.input_description) or _mentioned_paths(task):
            size = self._file_size(step.tool, Path(root), p)
            if size is not None:
                out[p] = size
        return out

    def _file_size(self, tool: str, root: Path, rel: str) -> int | None:
        known = self.reg.input_size(tool, rel)
        if known is not None:
            return known
        target = (root / rel).resolve()
        if not target.is_relative_to(root.resolve()) or not target.is_file():
            return None
        try:
            return count_text(target.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            return None

    # model builders (max_tokens is set per call from the current caps)
    def _executor_llm(self, max_tokens: int, tool: str | None = None):
        """The executor model. With `tool`, only that tool is bound."""
        bound = [self.tools[tool]] if tool is not None else list(self.tools.values())
        return self.llm_factory(max_tokens).bind_tools(bound, parallel_tool_calls=False)

    def _planner(self, max_tokens: int):
        return self.llm_factory(max_tokens).with_structured_output(
            self.plan_schema, method="function_calling", include_raw=True)

    def run(self, task: str, budget: int, task_type: str,
            sample_context: str | None = None) -> RunResult:
        """`sample_context`: the registry context to read and write (default:
        task_type); the batch passes the type without its warm-up label."""
        return _Run(self, task, budget, task_type, sample_context).execute()


class _Run:
    """State of one run. The LangGraph nodes are closures over it."""

    def __init__(self, agent: FirewalledAgent, task: str, budget: int, task_type: str,
                 sample_context: str | None = None):
        self.a, self.task = agent, task
        self.Q = count_text(task)
        self.fw = TokenFirewall(agent.reg, agent.caps, budget, task_type,
                                system_tokens=agent.S_exec, task_tokens=self.Q,
                                coverage=agent.coverage, overhead=agent.overhead,
                                typical_overhead=agent.typical_overhead,
                                step_overhead_fn=agent.typical_step_overhead,
                                final_system_tokens=agent.S_final,
                                sample_context=sample_context,
                                step_system_fn=agent.step_system,
                                tool_output_hint_fn=lambda s: agent.tool_output_hint(s, task),
                                step_input_fn=lambda s: agent.step_input_key(s, task))
        self.msgs: list[BaseMessage] = [SystemMessage(EXECUTOR_SYSTEM), HumanMessage(task)]
        # `reported` includes the system size of whatever was bound on the last
        # call; it starts as the tool-free prompt and shifts when tools change.
        self.counter = InputCounter(agent.S_final + self.Q, seen=2)
        self.counter_S = agent.S_final
        self.calls: list[CallRecord] = []
        self.reports: list[Report] = []
        self.report: Report | None = None
        self.first_report: Report | None = None
        self.plan: Plan | None = None
        self.replans = 0
        self.replan_requested = False
        self.plan_repairs = 0                # rejected planner outputs repaired and used
        self.tool_repairs = 0                # rejected executor tool calls repaired and run
        self.repeat_reads = 0                # repeated reads answered with a short note
        self.read_inputs: dict[tuple[str, str], int] = {}   # (tool, input) read -> raw size
        self.last_error: Exception | None = None
        self.answer: str | None = None
        self.step_results: list[str] = []

    def _emit(self, kind: str, **data: Any) -> None:
        """Notify the observer. An observer error never affects the run."""
        if self.a.on_event is None:
            return
        fw = self.fw
        data.update(run_id=fw.run_id, spent=fw.spent, budget=fw.budget, tier=fw.tier,
                    steps=[s.model_copy() for s in fw.steps], done=sorted(fw.done),
                    predicted=dict(fw._predicted_step))
        try:
            self.a.on_event(Event(kind, data))
        except Exception:
            log.exception("on_event handler failed; the run continues")

    # ---- one guarded LLM call ------------------------------------------------
    def _call(self, kind: str, step_id: int | None, est: int, max_out: int,
              invoke: Callable[[], Any], get_msg: Callable[[Any], AIMessage],
              final: bool = False) -> Any | None:
        """check_call -> invoke -> record_call. Returns None if the call was
        rejected by the provider (charged at worst case). Raises HardCapReached."""
        self.fw.check_call(est, final=final, plan=(kind == "plan"))
        self.last_error = None
        try:
            result = with_rate_limit_retry(invoke, self.a.sleep)
        except (HardCapReached, RateLimitExhausted, ProviderAccessError):
            raise
        except Exception as e:
            # The provider may have generated tokens without reporting usage:
            # charge the worst case, and log it apart from the registry samples.
            self.fw.record_call(est, max_out)
            tool = next((s.tool for s in self.fw.steps if s.step_id == step_id), None)
            self.a.reg.log_rejected_call(self.fw.run_id, step_id, kind, tool, est, max_out,
                                         f"{type(e).__name__}: {str(e)[:300]}")
            self.calls.append(CallRecord(kind, step_id, est, max_out, None, None,
                                         error=f"{type(e).__name__}: {str(e)[:200]}"))
            log.warning("call rejected, charged worst case %d: %s", est + max_out, e)
            self.last_error = e
            self._emit("call", call=self.calls[-1])
            return None
        msg = get_msg(result)
        real_in, out = _usage(msg)
        self.fw.record_call(real_in, out)
        self.calls.append(CallRecord(kind, step_id, est, max_out, real_in, out,
                                     msg.response_metadata.get("system_fingerprint"),
                                     reasoning=_reasoning(msg)))
        if real_in > est:
            log.warning("input estimate %d below real %d: margin too small", est, real_in)
        self._emit("call", call=self.calls[-1])
        return result

    # ---- planning ----------------------------------------------------------
    def _plan_call(self, extra: list[BaseMessage]) -> Plan | None:
        msgs = [SystemMessage(self.a.planner_system), HumanMessage(self.task), *extra]
        est = InputCounter(self.a.S_plan + self.Q, seen=2).estimate(msgs)
        for _ in range(self.a.max_plan_attempts):
            max_out = self.fw.caps.plan_max_output_tokens
            planner = self.a._planner(max_out)
            r = self._call("plan", None, est, max_out, lambda: planner.invoke(msgs),
                           lambda res: res["raw"])
            if r is not None and r["parsed"] is not None and not r["parsing_error"]:
                return to_plan(r["parsed"])
            if r is None:
                plan = repair_plan(self.last_error, self.a.plan_schema)
                if plan is not None:
                    self.plan_repairs += 1
                    log.warning("planner output repaired (the rejected call stays charged at worst case)")
                    self._emit("repair", what="plan", step_id=None)
                    return plan
        return None

    def node_plan(self, state: _State) -> _State:
        try:
            plan = self._plan_call([])
        except HardCapReached:
            return {"outcome": "stopped_hard_cap"}
        if plan is None:
            return {"outcome": "planning_failed"}
        self.plan = plan
        self.report = self.first_report = self.fw.on_plan(plan)
        self.reports.append(self.report)
        self._emit("plan", plan=plan, report=self.report)
        return {}

    def node_replan(self, state: _State) -> _State:
        self.replans += 1
        self.replan_requested = False
        progress = "\n".join(self.step_results) or "(nothing yet)"
        try:
            plan = self._plan_call([HumanMessage(REPLAN_PROMPT.format(progress=progress))])
        except HardCapReached:
            return {"outcome": "stopped_hard_cap"}
        if plan is None:   # keep the current plan
            return {}
        # The planner numbers from 1; move new steps after the completed ones so
        # on_replan does not mistake them for done steps.
        offset = max(self.fw.done, default=0)
        plan = Plan(steps=[s.model_copy(update={"step_id": i + 1 + offset})
                           for i, s in enumerate(plan.steps)])
        self.plan = plan
        self.report = self.fw.on_replan(plan)
        self.reports.append(self.report)
        self._emit("replan", plan=plan, report=self.report)
        return {}

    # ---- decision gate -----------------------------------------------------
    def node_gate(self, state: _State) -> _State:
        while self.report.decision is Decision.PAUSE:
            self._emit("pause", report=self.report)
            choice = self.a.on_pause(self.report)
            option, new_budget = choice if isinstance(choice, tuple) else (choice, None)
            self.report = self.fw.choose(option, new_budget)
            self.reports.append(self.report)
            self._emit("choice", option=option, new_budget=new_budget, report=self.report)
        if self.report.decision is Decision.STOP:
            hard = "Hard cap" in self.report.reason
            return {"outcome": "stopped_hard_cap" if hard else "stopped"}
        return {}

    def route_gate(self, state: _State) -> str:
        if state.get("outcome"):
            return "stop"
        return "execute" if self.fw._pending() else "final"

    def _use_system(self, S: int) -> None:
        """The next call binds a different tool set: move the input estimate's
        baseline by the difference in system size (measured per tool)."""
        self.counter.reported += S - self.counter_S
        self.counter_S = S

    # ---- one plan step -----------------------------------------------------
    def _run_tools(self, tool_calls: list[dict], step: PlanStep) -> int:
        """Execute the tool calls of one LLM reply. The combined output is
        truncated to tool_output_limit tokens. Returns the raw token count."""
        room, raw_total = self.fw.caps.tool_output_limit, 0
        for tc in tool_calls:
            meta = getattr(self.a.tools.get(tc["name"]), "metadata", None) or {}
            key = (tc["name"], input_key(tc["args"])) if meta.get("dedupe") else None
            if tc["name"] != step.tool:
                raw = f"Tool {tc['name']} is not available in this step; use {step.tool}."
            elif key in self.read_inputs:
                # The earlier result is still in the context: send a short note
                # instead of a second copy. The registry still gets the tool's
                # real output size (it describes the tool, not this context).
                note = REPEAT_READ_NOTE.format(path=key[1])
                self.repeat_reads += 1
                self._emit("repeat_read", path=key[1], step_id=step.step_id)
                raw_total += self.read_inputs[key]
                kept = ENC.decode(ENC.encode(note, disallowed_special=())[:room])
                room -= count_text(kept)
                self.calls[-1].tool_tokens += count_text(kept)
                self.msgs.append(ToolMessage(kept, tool_call_id=tc["id"]))
                continue
            else:
                try:
                    raw = str(self.a.tools[step.tool].invoke(tc["args"]))
                except Exception as e:
                    raw = f"Tool error: {type(e).__name__}: {e}"
            ids = ENC.encode(raw, disallowed_special=())
            raw_total += len(ids)
            ok = not raw.startswith(("Tool error", "File error", "Calculator error"))
            if tc["name"] == step.tool and meta.get("deterministic") and ok:
                self.a.reg.record_input_size(step.tool, input_key(tc["args"]), len(ids))
            if key is not None and tc["name"] == step.tool and ok:
                self.read_inputs[key] = len(ids)
            kept = ENC.decode(ids[:room])
            room -= count_text(kept)
            self.calls[-1].tool_tokens += count_text(kept)
            self.msgs.append(ToolMessage(kept, tool_call_id=tc["id"]))
        return raw_total

    def node_execute(self, state: _State) -> _State:
        step = self.fw._pending()[0]
        self._emit("step_start", step_id=step.step_id)
        # The description is cut so the step message stays within h_step.
        self.msgs.append(HumanMessage(self.a.step_message(step)))
        self._use_system(self.a.step_system(step))
        total, outs, raw_tool, last_text, rejected, tool_calls = 0, [], 0, "", 0, 0
        try:
            for _ in range(self.fw.caps.max_calls_per_step):
                max_out = self.fw.caps.max_output_tokens
                est = self.counter.estimate(self.msgs)
                model, sent = self.a._executor_llm(max_out, step.tool), list(self.msgs)
                msg = self._call("step", step.step_id, est, max_out,
                                 lambda: model.invoke(sent), lambda m: m)
                if msg is None:            # rejected: charged, uses one call slot,
                    total += est + max_out  # but its output is unknown: no output sample
                    rejected += 1
                    args = repair_tool_call(self.last_error, self.a.tools[step.tool]) \
                        if step.tool in self.a.tools else None
                    if args is not None:   # the call stays charged at worst case
                        self.tool_repairs += 1
                        log.warning("executor tool name repaired (the rejected call stays charged)")
                        self._emit("repair", what="tool call", step_id=step.step_id, tool=step.tool)
                        calls = [{"name": step.tool, "args": args, "id": f"repaired-{self.tool_repairs}",
                                  "type": "tool_call"}]
                        self.msgs.append(AIMessage("", tool_calls=calls))
                        raw_tool = max(raw_tool, self._run_tools(calls, step))
                        tool_calls += 1
                    continue
                real_in, out = _usage(msg)
                total += real_in + out
                outs.append(out)
                self.counter.update(real_in, len(sent))
                # Keep one tool call per reply, so one tool result per call
                # (h_call covers exactly one reply + one tool result).
                calls = msg.tool_calls[:1]
                self.msgs.append(AIMessage(msg.content, tool_calls=calls))
                if not calls:
                    last_text = msg.content
                    break
                # Run the tool even after the last allowed call: the cost
                # model adds t_j after every call, and it leaves no dangling
                # tool call in the context.
                raw_tool = max(raw_tool, self._run_tools(calls, step))
                tool_calls += 1
        except HardCapReached:
            return {"outcome": "stopped_hard_cap"}

        context = (self.counter.reported - self.counter_S - self.fw.Q
                   + sum(count_message(m) for m in self.msgs[self.counter.seen:]))
        self.step_results.append(f"Step {step.step_id} ({step.tool}): "
                                 f"{last_text or '(no summary; call limit reached)'}")
        self.replan_requested = last_text.strip().upper().startswith(REPLAN_MARKER)
        self.report = self.fw.after_step(StepObservation(
            step_id=step.step_id, total_tokens=total, llm_output_tokens=outs,
            raw_tool_output_tokens=raw_tool, context_tokens=max(0, context),
            rejected_calls=rejected, tool_calls=tool_calls))
        self.reports.append(self.report)
        self._emit("step", observation=self.fw.observations[-1], report=self.report)
        return {}

    def route_execute(self, state: _State) -> str:
        if state.get("outcome"):
            return "stop"
        if self.replan_requested and self.replans < self.a.max_replans:
            return "replan"
        return "gate"

    # ---- final answer ------------------------------------------------------
    def node_final(self, state: _State) -> _State:
        self.msgs.append(HumanMessage(FINAL_PROMPT))
        self._use_system(self.a.S_final)              # the final call binds no tools
        try:
            for _ in range(2):  # one retry if the provider rejects the call
                max_out = self.fw.caps.final_max_output_tokens
                est = self.counter.estimate(self.msgs)
                model, sent = self.a.llm_factory(max_out), list(self.msgs)
                msg = self._call("final", None, est, max_out, lambda: model.invoke(sent),
                                 lambda m: m, final=True)
                if msg is not None:
                    self.answer = msg.content
                    self.fw.record_final(_usage(msg)[1])
                    return {"outcome": "completed"}
        except HardCapReached:
            return {"outcome": "stopped_hard_cap"}
        return {"outcome": "stopped"}

    def node_stop(self, state: _State) -> _State:
        return {}

    # ---- graph -------------------------------------------------------------
    def build(self):
        g = StateGraph(_State)
        g.add_node("plan", self.node_plan)
        g.add_node("gate", self.node_gate)
        g.add_node("execute", self.node_execute)
        g.add_node("replan", self.node_replan)
        g.add_node("final", self.node_final)
        g.add_node("stop", self.node_stop)
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", lambda s: "stop" if s.get("outcome") else "gate",
                                ["gate", "stop"])
        g.add_conditional_edges("gate", self.route_gate, ["execute", "final", "stop"])
        g.add_conditional_edges("execute", self.route_execute, ["gate", "replan", "stop"])
        g.add_conditional_edges("replan", lambda s: "stop" if s.get("outcome") else "gate",
                                ["gate", "stop"])
        g.add_edge("final", END)
        g.add_edge("stop", END)
        return g.compile()

    def execute(self) -> RunResult:
        # recursion_limit bounds graph super-steps, not tokens; the caps and
        # hard cap bound tokens. Each step costs at most two super-steps.
        final = self.build().invoke({}, {"recursion_limit": 1000})
        outcome = final.get("outcome", "stopped")
        if self.first_report is not None:      # on_plan ran, so the run is logged
            self.fw.finish(outcome)
        self._emit("finish", outcome=outcome, answer=self.answer,
                   error=self.last_error if outcome == "planning_failed" else None)
        return RunResult(outcome, self.answer, self.fw.spent, self.fw.budget, self.plan,
                         self.first_report, self.calls, self.reports, self.fw, self.plan_repairs,
                         self.tool_repairs, self.repeat_reads)
