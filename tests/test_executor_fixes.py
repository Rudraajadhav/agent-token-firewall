"""2026-12-02 fixes: repair of the executor's leaked tool-name defect
(`calculator<|channel|>commentary`) and a short note instead of a second copy
when the agent reads the same file again in one run."""
import pytest

pytest.importorskip("langgraph")

from fakes import FakeBadRequest, FakeProvider  # noqa: E402

from atf import Caps, Registry  # noqa: E402
from atf.demo_tools import calculator, make_file_reader  # noqa: E402
from atf.langgraph_adapter import REPEAT_READ_NOTE, FirewalledAgent, repair_tool_call  # noqa: E402

# Groq's 400 for the defect (2026-11-30 batch, file_qa-064): the name carries a
# leaked chat-template token, so it is "not in request.tools".
LEAKED = '{"name": "calculator<|channel|>commentary", "arguments": {"expression": "2 + 3"}}'


def groq_400(gen: str) -> FakeBadRequest:
    return FakeBadRequest(
        "Error code: 400 - {'error': {'message': \"Tool call validation failed: tool call validation "
        "failed: attempted to call tool 'calculator<|channel|>commentary' which was not in "
        "request.tools\", 'type': 'invalid_request_error', 'code': 'tool_use_failed', "
        f"'failed_generation': {gen!r}}}}}")


def go_on(rep):
    return next(o for o in rep.options if o.kind == "continue")


def agent(tmp_path, script, tools=None):
    p = FakeProvider(script)
    reg = Registry(tmp_path / "r.db")
    a = FirewalledAgent(reg, tools or [calculator], Caps(), llm_factory=p.factory, on_pause=go_on,
                        s_cache_path=tmp_path / "s.json", sleep=lambda s: None)
    return a, p, reg


# ---- tool-name repair --------------------------------------------------------
def test_the_real_defect_is_repaired():
    assert repair_tool_call(groq_400(LEAKED), calculator) == {"expression": "2 + 3"}
    as_string = LEAKED.replace('{"expression": "2 + 3"}', '"{\\"expression\\": \\"2 + 3\\"}"')
    assert repair_tool_call(groq_400(as_string), calculator) == {"expression": "2 + 3"}


@pytest.mark.parametrize("gen", [
    LEAKED.replace("calculator<|channel|>", "web_search<|channel|>"),   # another tool
    LEAKED.replace("<|channel|>commentary", ""),                       # no leak: a real refusal
    LEAKED.replace('"expression"', '"expr"'),                          # args don't fit the tool
    '{"name": "calculator<|channel|>commentary", "arguments": {"expr',  # truncated
    "Let me compute that.",
    "",
])
def test_anything_else_is_not_repaired(gen):
    assert repair_tool_call(groq_400(gen), calculator) is None


def test_no_error_gives_nothing():
    assert repair_tool_call(None, calculator) is None
    assert repair_tool_call(RuntimeError("Connection error."), calculator) is None


def test_a_repaired_call_runs_the_tool_and_stays_charged(tmp_path):
    a, p, reg = agent(tmp_path, [("plan", [("calculator", "add 2 and 3", True)]),
                                 groq_400(LEAKED), ("text", "It is 5.", 15),
                                 ("text", "5", 20)])
    r = a.run("What is 2 + 3?", budget=50_000, task_type="t")
    assert r.outcome == "completed" and r.tool_repairs == 1
    rejected = next(c for c in r.calls if c.error is not None)
    assert rejected.kind == "step" and rejected.real_input is None
    assert rejected.tool_tokens > 0                              # the tool's result went in
    answered = sum((c.real_input or 0) + (c.output or 0) for c in r.calls if c.error is None)
    assert r.spent == answered + rejected.est_input + rejected.max_output   # worst case
    obs = r.firewall.observations[0]
    assert (obs.calls, obs.tool_calls, obs.rejected_calls) == (2, 1, 1)
    assert r.spent <= r.budget


def test_an_unrepairable_rejection_is_unchanged(tmp_path):
    bad = LEAKED.replace("calculator<|channel|>", "web_search<|channel|>")
    a, p, reg = agent(tmp_path, [("plan", [("calculator", "add", True)]),
                                 groq_400(bad), ("text", "5", 15), ("text", "5", 20)])
    r = a.run("What is 2 + 3?", budget=50_000, task_type="t")
    assert r.outcome == "completed" and r.tool_repairs == 0
    assert r.firewall.observations[0].tool_calls == 0


# ---- repeated reads ------------------------------------------------------------
def reader(tmp_path, dedupe=True):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    (data / "a.csv").write_text("region,units\n" + "north,12\nsouth,7\n" * 120)
    fr = make_file_reader(data)
    if not dedupe:
        fr.metadata = {k: v for k, v in fr.metadata.items() if k != "dedupe"}
    return fr


READ_TWICE = [("plan", [("file_reader", "read a.csv", True)]),
              ("tool", "file_reader", {"path": "a.csv"}, 20),
              ("tool", "file_reader", {"path": "./a.csv"}, 20),
              ("text", "Total 2280.", 15), ("text", "2280", 20)]


def test_a_second_read_of_the_same_file_gets_a_short_note(tmp_path):
    fr = reader(tmp_path)
    a, p, reg = agent(tmp_path, list(READ_TWICE), [fr, calculator])
    r = a.run("Read a.csv and add the units.", budget=50_000, task_type="file_qa")
    assert r.outcome == "completed" and r.repeat_reads == 1
    first, second = [c for c in r.calls if c.kind == "step"][:2]
    assert first.tool_tokens > 500 and second.tool_tokens < 40
    # The registry still learns the file's real size, not the note's.
    size = reg.input_size("file_reader", "a.csv")
    assert size == first.tool_tokens or size > 1000
    assert r.firewall.observations[0].raw_tool_output_tokens == size


def test_the_note_saves_the_second_copy(tmp_path):
    with_note, plain = tmp_path / "a", tmp_path / "b"
    with_note.mkdir(), plain.mkdir()
    a1, p1, _ = agent(with_note, list(READ_TWICE), [reader(with_note), calculator])
    a2, p2, _ = agent(plain, list(READ_TWICE), [reader(plain, dedupe=False), calculator])
    r1 = a1.run("Read a.csv and add the units.", budget=50_000, task_type="file_qa")
    r2 = a2.run("Read a.csv and add the units.", budget=50_000, task_type="file_qa")
    assert r2.repeat_reads == 0
    final1, final2 = (next(c for c in r.calls if c.kind == "final") for r in (r1, r2))
    assert final2.real_input - final1.real_input > 500          # one copy of the file less
    assert r1.spent < r2.spent


def test_a_failed_read_is_not_remembered(tmp_path):
    fr = reader(tmp_path)
    script = [("plan", [("file_reader", "read b.csv", True)]),
              ("tool", "file_reader", {"path": "b.csv"}, 20),     # missing: File error
              ("tool", "file_reader", {"path": "b.csv"}, 20),
              ("text", "No such file.", 15), ("text", "none", 20)]
    a, p, reg = agent(tmp_path, script, [fr, calculator])
    r = a.run("Read b.csv.", budget=50_000, task_type="file_qa")
    assert r.repeat_reads == 0


def test_calculator_is_never_deduplicated(tmp_path):
    script = [("plan", [("calculator", "add", True)]),
              ("tool", "calculator", {"expression": "2+3"}, 20),
              ("tool", "calculator", {"expression": "2+3"}, 20),
              ("text", "5", 15), ("text", "5", 20)]
    a, p, reg = agent(tmp_path, script)
    assert a.run("2+3?", budget=50_000, task_type="t").repeat_reads == 0
    assert "dedupe" not in (calculator.metadata or {})
    assert "{path}" in REPEAT_READ_NOTE
