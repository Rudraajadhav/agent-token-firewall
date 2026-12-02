"""Simulated scenarios for the dashboard (offline, no API calls).

Each scenario drives the real adapter and firewall with the fake provider
(atf/fake_llm.py) and fake tools whose output sizes are scripted, so the
runaway behaviours of design doc §18 are reproducible: an oversized tool
output, a retry loop and a fan-out.

All scenarios share the task type `sim:demo`, so "Prepare demo data" (which
runs the Normal scenario repeatedly) calibrates High for all of them.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from ..config import Caps
from ..fake_llm import FakeBadRequest, FakeProvider, make_fake_tool
from ..langgraph_adapter import EventHandler, FirewalledAgent, PauseHandler
from ..registry import Registry

TASK_TYPE = "sim:demo"
CAPS = Caps(max_output_tokens=256, max_calls_per_step=3, tool_output_limit=1500,
            final_max_output_tokens=256, plan_max_output_tokens=512)
TOOL_ARGS = {"web_search": "query", "calculator": "expression", "file_reader": "path"}
NORMAL_SIZES = {"web_search": 400, "calculator": 5, "file_reader": 300}


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    description: str
    task: str
    budget: int
    plan: tuple[str, ...]
    tool_tokens: dict[str, int] = field(default_factory=lambda: dict(NORMAL_SIZES))
    calls_per_step: dict[int, int] = field(default_factory=dict)
    hint: str = ""
    script: Callable[[], list] | None = None   # scripted model replies before the cooperative ones
    dedupe: bool = False                       # file_reader answers a re-read with a short note


def leaked_tool_name(tool: str, args: dict) -> FakeBadRequest:
    """The provider's 400 for gpt-oss's leaked tool name (seen live on Groq)."""
    import json
    gen = json.dumps({"name": f"{tool}<|channel|>commentary", "arguments": args})
    return FakeBadRequest(
        "Error code: 400 - {'error': {'message': \"attempted to call tool "
        f"'{tool}<|channel|>commentary' which was not in request.tools\", 'type': "
        f"'invalid_request_error', 'code': 'tool_use_failed', 'failed_generation': {gen!r}}}}}")


def glitch_script() -> list:
    return [("plan", [("file_reader", "Read sales.csv", True),
                      ("calculator", "Add up the north region's revenue", True)]),
            ("tool", "file_reader", {"path": "sales.csv"}, 30),
            ("tool", "file_reader", {"path": "sales.csv"}, 30),          # reads it again
            ("text", "Read the file.", 40),
            leaked_tool_name("calculator", {"expression": "22420 + 19870 + 23105"}),
            ("text", "The north region's revenue is 65,395.", 40)]


SCENARIOS = [
    Scenario("normal", "Normal run",
             "Read a file, then compute a total. Every step behaves as the registry expects.",
             "Read sales.csv and compute the total revenue for the north region.",
             budget=5_500, plan=("file_reader", "calculator"),
             hint="After Add practice runs, this run finishes without a pause."),
    Scenario("oversized", "Oversized tool output",
             "The file is far larger than usual: 6,000 tokens, truncated to the 1,500-token cap. "
             "The projection jumps after step 1.",
             "Read sales.csv and compute the total revenue for the north region.",
             budget=5_500, plan=("file_reader", "calculator"),
             tool_tokens={**NORMAL_SIZES, "file_reader": 6_000}),
    Scenario("retry", "Retry loop",
             "Step 1 keeps calling its tool until the calls-per-step cap stops it.",
             "Read sales.csv and compute the total revenue for the north region.",
             budget=5_500, plan=("file_reader", "calculator"), calls_per_step={1: 9}),
    Scenario("fanout", "Fan-out",
             "The planner fans out into six searches. High exceeds the budget before anything runs.",
             "Find the population of six capital cities and compute their average.",
             budget=5_500, plan=("web_search",) * 6 + ("calculator",)),
    Scenario("direct", "Answer directly",
             "No tool is needed: an empty plan and a single final-answer call.",
             "Explain compound interest in two sentences.",
             budget=5_500, plan=()),
    Scenario("hardcap", "Hard cap",
             "A tight budget and a runaway step.",
             "Read sales.csv and compute the total revenue for the north region.",
             budget=3_000, plan=("file_reader", "calculator"),
             tool_tokens={**NORMAL_SIZES, "file_reader": 6_000}, calls_per_step={1: 9},
             hint="Choose Continue on every pause to watch the hard cap stop the run "
                  "before it crosses the budget."),
    Scenario("glitch", "Model glitches",
             "Two habits of the real model (gpt-oss on Groq): it reads the same file twice, and "
             "it sends a tool call whose name has an internal token stuck to it.",
             "Read sales.csv and compute the total revenue for the north region.",
             budget=5_500, plan=("file_reader", "calculator"), script=glitch_script, dedupe=True,
             hint="The second read gets a short note instead of the file, and the broken call is "
                  "repaired. Both show up in the plan's notes and in What happened."),
]
BY_KEY = {s.key: s for s in SCENARIOS}


def build_agent(scenario: Scenario, registry: Registry, on_pause: PauseHandler,
                on_event: EventHandler | None, s_cache_path, tool_tokens: dict[str, int] | None = None
                ) -> FirewalledAgent:
    sizes = tool_tokens or scenario.tool_tokens
    tools = [make_fake_tool(name, arg, sizes[name]) for name, arg in TOOL_ARGS.items()]
    if scenario.dedupe:
        for t in tools:
            if t.name == "file_reader":
                t.metadata = {"deterministic": True, "dedupe": True}
    provider = FakeProvider(scenario.script() if scenario.script else [], auto_plan=lambda task: list(scenario.plan),
                            calls_per_step=scenario.calls_per_step, summary_tokens=40,
                            answer=f"(simulated answer for: {scenario.task})")
    return FirewalledAgent(registry, tools, CAPS, llm_factory=provider.factory,
                           on_pause=on_pause, on_event=on_event, s_cache_path=s_cache_path,
                           sleep=lambda s: None)


def prepared_sizes(rng: random.Random) -> dict[str, int]:
    """Normal-run tool sizes with some spread, for Prepare demo data."""
    return {t: max(1, round(n * rng.uniform(0.8, 1.2))) for t, n in NORMAL_SIZES.items()}
