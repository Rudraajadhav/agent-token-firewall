"""Cost model: Expected and Ceiling.

Symbols (from the design doc):
    S  system prompt tokens        Q   task tokens
    C  context accumulated so far  t_j tool output tokens of step j
    o_j LLM output tokens          c_j LLM calls in step j

At the start of step j:     C = C + h_step
For each LLM call in step j:
    tokens = (S + Q + C) + o_j
    C      = C + t_j + o_j + h_call
The run ends with one final-answer call, sent without tool schemas:
    C = C + h_final;  tokens = (S_final + Q + C) + o_final.

The h terms (Overhead) are the tokens the real context gains beyond t and o:
the step instruction message, the chat-template wrapping of each reply and
tool result, and the final-answer prompt. The adapter measures them from
real calls and bounds them (fixed prompts, truncated step descriptions), so
the Ceiling stays a true upper bound. They default to 0.

Ceiling uses the enforced caps and the overhead *bounds*, so it is a true
upper bound: every call may add a full tool output.

Expected is the typical cost: registry medians, typical overheads (each
step's real instruction size, the median per-call overhead), and tool output
only on the calls that use a tool. A step's last call is usually the summary
that ends it, so a step of c calls adds tool output max(1, c - 1) times.
Every typical value is at most its Ceiling counterpart, so Expected <= Ceiling.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .config import Caps
from .plan import PlanStep
from .registry import FINAL, Registry

MIN_CONFIDENT_SAMPLES = 5


@dataclass(frozen=True)
class Overhead:
    step: int = 0    # added to C before the first call of each step
    call: int = 0    # added to C after every LLM call (with t_j and o_j)
    final: int = 0   # added to C before the final-answer call

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0:
                raise ValueError(f"overhead {name} must be >= 0, got {value}")


NO_OVERHEAD = Overhead()


@dataclass(frozen=True)
class StepParams:
    tool: str
    calls: int
    tool_output: int
    llm_output: int
    tool_calls: int | None = None     # calls that add tool output; None = every call
    step_overhead: int | None = None  # this step's h_step; None = overhead.step


@dataclass
class Estimate:
    total: int
    per_step: list[int]               # tokens per plan step (final call excluded)
    final_call: int
    low_confidence_tools: list[str] = field(default_factory=list)


def simulate(params: list[StepParams], S: int, Q: int, C: int, final_output: int,
             overhead: Overhead = NO_OVERHEAD, S_final: int | None = None) -> Estimate:
    """S_final: system tokens of the final call (no tool schemas); default S."""
    per_step = []
    for p in params:
        C += overhead.step if p.step_overhead is None else p.step_overhead
        tool_calls = p.calls if p.tool_calls is None else p.tool_calls
        step_tokens = 0
        for i in range(p.calls):
            step_tokens += (S + Q + C) + p.llm_output
            C += (p.tool_output if i < tool_calls else 0) + p.llm_output + overhead.call
        per_step.append(step_tokens)
    C += overhead.final
    final_call = ((S if S_final is None else S_final) + Q + C) + final_output
    return Estimate(total=sum(per_step) + final_call, per_step=per_step, final_call=final_call)


def ceiling_params(steps: list[PlanStep], caps: Caps) -> list[StepParams]:
    return [StepParams(s.tool, caps.max_calls_per_step, caps.tool_output_limit,
                       caps.max_output_tokens) for s in steps]


def expected_params(steps: list[PlanStep], caps: Caps, registry: Registry,
                    step_overhead_fn: Callable[[PlanStep], int] | None = None
                    ) -> tuple[list[StepParams], list[str]]:
    """Median-based parameters, clamped to caps.

    A metric with no data uses its cap (its ceiling value), so a tool seeded
    with tool outputs only still gets a usable, conservative Expected. A tool
    with any metric missing, or fewer than MIN_CONFIDENT_SAMPLES in some
    metric, is reported as low confidence. A tool with no data at all uses
    its Ceiling parameters (tool output on every call).
    """
    params, low_conf = [], []
    for s in steps:
        st = registry.stats(s.tool)
        step_oh = None if step_overhead_fn is None else step_overhead_fn(s)
        if st is None:
            p = ceiling_params([s], caps)[0]
            params.append(StepParams(p.tool, p.calls, p.tool_output, p.llm_output,
                                     step_overhead=step_oh))
            low_conf.append(s.tool)
            continue
        if st.missing or st.n < MIN_CONFIDENT_SAMPLES:
            low_conf.append(s.tool)
        m = st.median
        median_or_cap = lambda metric, cap, lo=0: min(cap, max(lo, round(m[metric]))) \
            if metric in m else cap
        calls = median_or_cap("calls_per_step", caps.max_calls_per_step, lo=1)
        params.append(StepParams(
            tool=s.tool,
            calls=calls,
            tool_output=median_or_cap("tool_output_tokens", caps.tool_output_limit),
            llm_output=median_or_cap("llm_output_tokens", caps.max_output_tokens),
            tool_calls=max(1, calls - 1),
            step_overhead=step_oh,
        ))
    return params, sorted(set(low_conf))


def final_output_expected(caps: Caps, registry: Registry) -> tuple[int, bool]:
    st = registry.stats(FINAL)
    if st is None or "llm_output_tokens" not in st.median:
        return caps.final_max_output_tokens, False
    return min(caps.final_max_output_tokens, round(st.median["llm_output_tokens"])), True


def estimate_expected(steps: list[PlanStep], caps: Caps, registry: Registry,
                      S: int, Q: int, C: int = 0, overhead: Overhead = NO_OVERHEAD,
                      S_final: int | None = None,
                      step_overhead_fn: Callable[[PlanStep], int] | None = None) -> Estimate:
    """`overhead` here is the *typical* overhead; `step_overhead_fn(step)`
    gives a step's real h_step (both must not exceed the Ceiling's bounds)."""
    params, low_conf = expected_params(steps, caps, registry, step_overhead_fn)
    final_out, has_final_data = final_output_expected(caps, registry)
    est = simulate(params, S, Q, C, final_out, overhead, S_final)
    est.low_confidence_tools = low_conf + ([] if has_final_data else [FINAL])
    return est


def estimate_ceiling(steps: list[PlanStep], caps: Caps, S: int, Q: int, C: int = 0,
                     overhead: Overhead = NO_OVERHEAD, S_final: int | None = None) -> Estimate:
    return simulate(ceiling_params(steps, caps), S, Q, C, caps.final_max_output_tokens,
                    overhead, S_final)
