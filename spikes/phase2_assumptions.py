"""Phase 2 spike: test design-doc assumptions 1 and 2 against Groq.

A1  Caps can be enforced inside a LangGraph executor:
    a) max_tokens is respected by the provider (incl. reasoning models)
    b) calls-per-step cap + tool-output truncation in a LangGraph loop
    c) the pre-call input estimate used by check_call is >= the provider's
       real prompt_tokens (otherwise the hard cap is not a guarantee)
    d) a tight budget stops the run before it crosses the budget
A2  The Groq model follows make_plan_schema via with_structured_output.

Usage: .venv/bin/python spikes/phase2_assumptions.py [model] [a1|a2|all]
"""
from __future__ import annotations

import json
import sys
import time
from typing import Annotated, TypedDict

import tiktoken
from dotenv import load_dotenv
from groq import RateLimitError
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from atf import Caps, HardCapReached, Plan, PlanStep, Registry, TokenFirewall, make_plan_schema, to_plan

load_dotenv()
MODEL = sys.argv[1] if len(sys.argv) > 1 else "openai/gpt-oss-20b"
WHAT = sys.argv[2] if len(sys.argv) > 2 else "all"
ENC = tiktoken.get_encoding("o200k_harmony")


def toks(text: str) -> int:
    return len(ENC.encode(text))


def llm(**kw) -> ChatGroq:
    # max_retries=0: hidden client retries would spend tokens the firewall never sees.
    return ChatGroq(model=MODEL, temperature=0, max_retries=0, **kw)


def invoke(runnable, msgs):
    for wait in (5, 15, 30, 60):
        try:
            return runnable.invoke(msgs)
        except RateLimitError:
            print(f"    (429, sleeping {wait}s)")
            time.sleep(wait)
    return runnable.invoke(msgs)


def estimate_input(msgs: list[BaseMessage], tool_schemas: list[dict]) -> int:
    """Naive pre-call count: message text + tool-call args + tool schemas."""
    n = 0
    for m in msgs:
        n += toks(m.content if isinstance(m.content, str) else json.dumps(m.content))
        for tc in getattr(m, "tool_calls", None) or []:
            n += toks(tc["name"] + json.dumps(tc["args"]))
    return n + sum(toks(json.dumps(s)) for s in tool_schemas)


# ---------------------------------------------------------------- A1a
def a1a_max_tokens():
    print("\n== A1a: is max_tokens enforced? ==")
    rows = []
    for cap in (16, 64, 256):
        r = invoke(llm(max_tokens=cap), [HumanMessage("Write a detailed 800-word essay on rivers.")])
        u = r.usage_metadata or {}
        reasoning = (u.get("output_token_details") or {}).get("reasoning", 0)
        row = dict(cap=cap, output_tokens=u.get("output_tokens"), reasoning=reasoning,
                   visible_chars=len(r.content), finish=r.response_metadata.get("finish_reason"),
                   within_cap=u.get("output_tokens", 10**9) <= cap)
        rows.append(row)
        print("   ", row)
    return rows


# ---------------------------------------------------------------- A1b-d
@tool
def lookup(query: str) -> str:
    """Look up a fact in the archive."""
    # Always unhelpful and huge: the model will want to keep calling, and
    # the output must be truncated.
    return "No exact match. Try a more specific query. " + ("archive noise " * 2000)


class S(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    calls: int


def build_step_graph(fw: TokenFirewall, schemas: list[dict]):
    log: list[dict] = []  # outside graph state so it survives HardCapReached

    def call_llm(state: S):
        msgs = state["messages"]
        est = estimate_input(msgs, schemas)
        fw.check_call(est)  # raises HardCapReached -> propagates out of the graph
        model = llm(max_tokens=fw.caps.max_output_tokens).bind_tools([lookup])
        r = invoke(model, msgs)
        u = r.usage_metadata
        fw.record_call(u["input_tokens"], u["output_tokens"])
        entry = dict(est_input=est, real_input=u["input_tokens"], output=u["output_tokens"],
                     cap=fw.caps.max_output_tokens, tool_calls=len(r.tool_calls),
                     finish=r.response_metadata.get("finish_reason"))
        log.append(entry)
        return {"messages": [r], "calls": state["calls"] + 1}

    def run_tools(state: S):
        out = []
        for tc in state["messages"][-1].tool_calls:
            raw = lookup.invoke(tc["args"])
            ids = ENC.encode(raw)
            text = ENC.decode(ids[: fw.caps.tool_output_limit])
            out.append(ToolMessage(text, tool_call_id=tc["id"]))
            log[-1]["raw_tool"] = len(ids)
            log[-1]["kept_tool"] = toks(text)
        return {"messages": out}

    def route(state: S):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state["calls"] < fw.caps.max_calls_per_step:
            return "tools"
        return END

    g = StateGraph(S)
    g.add_node("llm", call_llm)
    g.add_node("tools", run_tools)
    g.add_edge(START, "llm")
    g.add_conditional_edges("llm", route, ["tools", END])
    g.add_edge("tools", "llm")
    return g.compile(), log


def a1_executor(budget: int, label: str):
    caps = Caps(max_output_tokens=200, max_calls_per_step=3, tool_output_limit=300,
                final_max_output_tokens=200)
    system = ("You are a researcher. Always use the lookup tool to find facts. "
              "If a lookup fails, try again with a different query.")
    task = "Find the exact founding year of the Hanseatic city archive of Lübeck."
    schemas = [convert_to_openai_tool(lookup)]
    S_tok = toks(system) + sum(toks(json.dumps(s)) for s in schemas)
    fw = TokenFirewall(Registry(":memory:"), caps, budget, "spike", system_tokens=S_tok,
                       task_tokens=toks(task))
    report = fw.on_plan(Plan(steps=[PlanStep(step_id=1, tool="lookup", input_description=task)]))
    print(f"\n== A1b-d executor ({label}, budget={budget}) == plan decision={report.decision.value} "
          f"ceiling={report.ceiling_total}")
    graph, log = build_step_graph(fw, schemas)
    state = {"messages": [SystemMessage(system), HumanMessage(task)], "calls": 0}
    outcome = "step finished"
    try:
        graph.invoke(state, {"recursion_limit": 25})
    except HardCapReached as e:
        outcome = f"HardCapReached: {e}"
    for e in log:
        print("   ", e)
    print(f"    outcome={outcome}; spent={fw.spent} budget={budget} within_budget={fw.spent <= budget}")
    return dict(label=label, budget=budget, outcome=outcome, spent=fw.spent, log=log)


# ---------------------------------------------------------------- A2
TASKS = [
    "What is the population of Tokyo divided by the population of Paris?",
    "Summarise the file notes/meeting.txt and list any action items.",
    "Find the latest stable Python version and compute how many years since Python 3.0 was released.",
    "Read data/sales.csv, compute total revenue, and compare it with the industry average you find online.",
    "What is 17% of 2,340?",
    "Who won the 2022 FIFA World Cup?",
    "Write a haiku about autumn.",  # no tool fits
    "Read config.yaml, search the web for whether its library versions have known CVEs, and "
    "estimate how many hours patching takes at 1.5 hours per library.",
    "Compare the GDP of Germany and Japan and give the ratio, then read report.md and say whether it agrees.",
    "Translate 'good morning' into French.",  # no tool fits
]
TOOLS = ["web_search", "calculator", "file_reader"]
PLANNER_SYS = ("You are a planner. Break the user's task into steps. Each step uses exactly one "
               f"tool from: {', '.join(TOOLS)}. Do not include a final-answer step; it is added "
               "automatically. Mark a step required=false if the task can be answered without it.")


def a2_schema(methods=("function_calling", "json_schema")):
    schema = make_plan_schema(TOOLS)
    results = []
    for method in methods:
        print(f"\n== A2: plan schema, method={method} ==")
        try:
            planner = llm(max_tokens=1024).with_structured_output(schema, method=method, include_raw=True)
        except Exception as e:
            print("    cannot build:", type(e).__name__, e)
            continue
        for i, task in enumerate(TASKS):
            row = dict(method=method, task=i)
            try:
                r = invoke(planner, [SystemMessage(PLANNER_SYS), HumanMessage(task)])
                raw = r["raw"]
                u = raw.usage_metadata or {}
                row.update(in_tok=u.get("input_tokens"), out_tok=u.get("output_tokens"))
                if r["parsing_error"] or r["parsed"] is None:
                    row.update(ok=False, error=str(r["parsing_error"])[:160])
                else:
                    p = to_plan(r["parsed"])
                    row.update(ok=True, steps=[(s.step_id, s.tool, s.required) for s in p.steps])
            except Exception as e:  # API-side failures (e.g. Groq tool_use_failed)
                row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:160]}")
            results.append(row)
            print("   ", row)
    return results


if __name__ == "__main__":
    print("model:", MODEL)
    out = {"model": MODEL}
    if WHAT in ("a1", "all"):
        out["a1a"] = a1a_max_tokens()
        out["a1_normal"] = a1_executor(budget=20_000, label="normal budget")
        out["a1_tight"] = a1_executor(budget=1_200, label="tight budget")
    if WHAT in ("a2", "all"):
        out["a2"] = a2_schema()
    name = MODEL.replace("/", "_")
    with open(f"spikes/results_{name}_{WHAT}.json", "w") as f:
        json.dump(out, f, indent=1, default=str)
