"""Live demo: the LangGraph adapter on Groq (gpt-oss-20b). Needs GROQ_API_KEY in .env.

Runs a few tasks under the firewall and prints, for every LLM call, the
pre-call input estimate next to the provider's real prompt_tokens.

With an empty registry (cold start) Expected equals the Ceiling, so most
plans pause. This demo answers every pause with "continue": the hard cap
still applies to every call.
"""
import logging
import sys
from pathlib import Path


from atf import Caps, Registry
from atf.demo_tools import demo_tools
from atf.groq_setup import load_key, seed_cache
from atf.langgraph_adapter import FirewalledAgent

ROOT = Path(__file__).resolve().parent.parent
TASKS = [
    ("Read sales.csv and compute the total revenue for the south region.", 20_000),
    ("Who won the 2022 FIFA World Cup, and how many years ago was that from 2026?", 20_000),
    ("Write a haiku about autumn.", 20_000),
    ("Read notes/meeting.txt and list the action items with their owners.", 20_000),
    ("Search the web for the populations of Tokyo and Paris and compute their ratio.", 2_500),
]


def continue_on_pause(report):
    print(f"  PAUSE: high={report.high_total} > budget={report.budget}; continuing "
          "(hard cap still applies)")
    return next(o for o in report.options if o.kind == "continue")


def main(db: str = "atf_demo.db", only: str = "") -> None:
    load_key(ROOT / ".env")
    logging.basicConfig(level=logging.WARNING, format="  %(levelname)s %(message)s")
    reg = Registry(ROOT / db)
    agent = FirewalledAgent(reg, demo_tools(), Caps(), on_pause=continue_on_pause,
                            s_cache_path=seed_cache(ROOT / "atf_s_cache.json"))
    print(f"S_exec={agent.S_exec}  S_plan={agent.S_plan}  overhead={agent.overhead}")
    for i, (task, budget) in enumerate(TASKS):
        if only and str(i) not in only.split(","):
            continue
        r = agent.run(task, budget=budget, task_type="demo")
        f = r.first_report
        print(f"\n### {task}\n  budget={budget}  outcome={r.outcome}  spent={r.spent}")
        if r.plan is not None:
            print("  plan:", [(s.step_id, s.tool) for s in r.plan.steps] or "empty (answer directly)")
        if f:
            print(f"  before run: expected={f.expected_total} high={f.high_total} "
                  f"ceiling={f.ceiling_total} decision={f.decision.value}")
        for c in r.calls:
            gap = "rejected" if c.real_input is None else f"est-real={c.est_input - c.real_input:+d}"
            print(f"    {c.kind:5} step={c.step_id} est_in={c.est_input} real_in={c.real_input} "
                  f"out={c.output}/{c.max_output} {gap}")
        # Implied per-call overhead between consecutive calls of one step:
        # input growth - visible output - kept tool result. Must be <= h_call.
        for a, b in zip(r.calls, r.calls[1:]):
            if a.kind == b.kind == "step" and a.step_id == b.step_id and a.real_input and b.real_input:
                implied = b.real_input - a.real_input - (a.output - a.reasoning) - a.tool_tokens
                print(f"    implied h_call={implied} (measured bound {agent.overhead.call})")
        if f and r.firewall.tier == 0 and not r.firewall.replanned:
            ok = f.ceiling_total >= r.spent
            print(f"  ceiling >= actual: {ok} ({f.ceiling_total} vs {r.spent})")
        print(f"  answer: {(r.answer or '-')[:160]!r}")
        if r.margin_violations:
            print(f"  !! {len(r.margin_violations)} margin violation(s)")
    reg.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
