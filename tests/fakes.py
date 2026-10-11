"""A scripted fake chat provider that behaves like Groq where it matters:
usage reporting (output = visible + reasoning, capped at max_tokens),
chat-template overhead per message, tool schemas in the prompt, and
rejecting conversations with unanswered tool calls."""
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from atf.langgraph_adapter import (EXECUTOR_PROBE, OVERHEAD_SYSTEM, PLANNER_PROBE,
                                   count_message, count_text)

FIXED, PER_MESSAGE = 20, 7   # the fake provider's chat-template overhead


class FakeRateLimit(Exception):
    status_code = 429


class FakeBadRequest(Exception):
    status_code = 400


# ---- fake provider ---------------------------------------------------------
class FakeProvider:
    """Scripted model. Every non-probe call pops the next script item:
    ("plan", [(tool, desc, required), ...]) | ("plan_bad",) |
    ("tool", name, args, out) | ("tools", [(name, args), ...], out) |
    ("text", content, out) | an Exception instance (raised)."""

    def __init__(self, script, auto_plan=None):
        """`auto_plan(task) -> [tool, ...]`: once the script is empty, answer
        like a cooperative model: plan with these tools, call each step's
        tool once, then summarise; final answers are short text."""
        self.script = list(script)
        self.auto_plan = auto_plan
        self.log = []      # (kind, max_tokens, input_tokens, output_tokens) per answered call
        self.probes = 0
        self.ids = 0

    def factory(self, max_tokens):
        return _Model(self, max_tokens, extra=0, kind="final")

    def input_tokens(self, msgs, extra):
        for i, m in enumerate(msgs):           # Groq-like check: no unanswered tool calls
            if isinstance(m, AIMessage) and m.tool_calls:
                answered = {t.tool_call_id for t in msgs[i + 1:] if isinstance(t, ToolMessage)}
                if any(tc["id"] not in answered for tc in m.tool_calls):
                    raise AssertionError("dangling tool call sent to the provider")
        return FIXED + extra + sum(count_message(m) + PER_MESSAGE for m in msgs)

    def respond(self, model, msgs, structured_schema=None):
        inp = self.input_tokens(msgs, model.extra)
        if msgs[0].content == OVERHEAD_SYSTEM:             # overhead probe conversation
            self.probes += 1
            n_results = sum(isinstance(m, ToolMessage) for m in msgs)
            calls = [("echo", {"text": "alpha"})] if model.extra and n_results < 2 else []
            return self._msg("" if calls else "done", calls, 0, inp, model), None
        if len(msgs) == 2 and msgs[1].content in (EXECUTOR_PROBE, PLANNER_PROBE):
            self.probes += 1
            return self._msg("", [], 1, inp, model), structured_schema
        if not self.script and self.auto_plan is not None:
            item = self._auto(model, msgs, structured_schema)
        else:
            item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        kind = item[0]
        if kind in ("plan", "plan_bad"):
            assert structured_schema is not None, "plan item used by a non-planner call"
            if kind == "plan_bad":
                return self._msg("not json", [], 40, inp, model, log="plan"), None
            steps = [{"step_id": i + 1, "tool": t, "input_description": d, "required": r}
                     for i, (t, d, r) in enumerate(item[1])]
            raw = self._msg("", [("AgentPlan", {"steps": steps})], 40, inp, model, log="plan")
            return raw, structured_schema.model_validate({"steps": steps})
        assert structured_schema is None
        calls = {"tool": lambda: [(item[1], item[2])], "tools": lambda: item[1],
                 "text": lambda: []}[kind]()
        return self._msg(item[1] if kind == "text" else "", calls, item[-1], inp, model,
                         log=model.kind), None

    def _auto(self, model, msgs, structured_schema):
        if structured_schema is not None:
            return ("plan", [(t, f"use {t}", True) for t in self.auto_plan(msgs[1].content)])
        if not model.extra:
            return ("text", "The answer.", 20)
        step_idx = max(i for i, m in enumerate(msgs)
                       if isinstance(m, HumanMessage) and m.content.startswith("Step "))
        if any(isinstance(m, ToolMessage) for m in msgs[step_idx:]):
            return ("text", "done", 15)
        tool = msgs[step_idx].content.split("use the ", 1)[1].split(" tool", 1)[0]
        return ("tool", tool, {model.arg_names[tool]: "x"}, 20)

    def _msg(self, content, calls, out, inp, model, log=None):
        """Usage like Groq: output_tokens = visible + reasoning, capped at max_tokens.
        The scripted `out` is the total the model wants to produce."""
        tcs = []
        for name, args in calls:
            self.ids += 1
            tcs.append({"name": name, "args": args, "id": f"call_{self.ids}", "type": "tool_call"})
        msg = AIMessage(content, tool_calls=tcs)
        visible = count_message(msg)
        total = min(max(out, visible + 3), model.max_tokens)
        reasoning = max(0, total - visible)
        msg.usage_metadata = {"input_tokens": inp, "output_tokens": total,
                              "total_tokens": inp + total,
                              "output_token_details": {"reasoning": reasoning}}
        msg.response_metadata = {"system_fingerprint": "fp_test"}
        if log:
            self.log.append((log, model.max_tokens, inp, total))
        return msg


class _Model:
    def __init__(self, provider, max_tokens, extra, kind):
        self.p, self.max_tokens, self.extra, self.kind = provider, max_tokens, extra, kind

    def bind_tools(self, tools, **kw):
        extra = sum(count_text(json.dumps(convert_to_openai_tool(t))) for t in tools)
        bound = _Model(self.p, self.max_tokens, extra, "step")
        bound.arg_names = {t.name: next(iter(t.args)) for t in tools}
        return bound

    def with_structured_output(self, schema, method, include_raw):
        assert method == "function_calling" and include_raw
        return _Structured(self.p, self.max_tokens, schema)

    def invoke(self, msgs):
        return self.p.respond(self, msgs)[0]


class _Structured:
    def __init__(self, provider, max_tokens, schema):
        self.p, self.max_tokens, self.schema = provider, max_tokens, schema
        self.extra = count_text(json.dumps(schema.model_json_schema()))
        self.kind = "plan"

    def invoke(self, msgs):
        raw, parsed = self.p.respond(self, msgs, self.schema)
        err = None if parsed is not None or msgs[1].content == PLANNER_PROBE else ValueError("bad")
        return {"raw": raw, "parsed": parsed, "parsing_error": err}


