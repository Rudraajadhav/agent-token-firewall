"""2026-10-21: statistics by position in the plan, the calls-that-returned-
tool-output metric, per-type calibration archive, and the migration."""
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from atf import Caps, Plan, PlanStep, Registry, StepObservation, TokenFirewall
from atf.estimator import estimate_expected

ROOT = Path(__file__).resolve().parent.parent
CAPS = Caps(max_output_tokens=200, max_calls_per_step=3, tool_output_limit=1500,
            final_max_output_tokens=300, plan_max_output_tokens=500)


@pytest.fixture
def reg(tmp_path):
    r = Registry(tmp_path / "r.db")
    yield r
    r.close()


def plan(*tools):
    return Plan(steps=[PlanStep(step_id=i + 1, tool=t, input_description="x") for i, t in enumerate(tools)])


def add(reg, tool, ctx, occ, calls, out, llm=35, n=8, tool_calls=None):
    for _ in range(n):
        reg.add_sample(tool, "calls_per_step", calls, ctx, occ)
        reg.add_sample(tool, "tool_output_tokens", out, ctx, occ)
        reg.add_sample(tool, "llm_output_tokens", llm, ctx, occ)
        if tool_calls is not None:
            reg.add_sample(tool, "tool_calls_per_step", tool_calls, ctx, occ)


# ---- position in the plan ----------------------------------------------------
def test_each_position_has_its_own_statistics(reg):
    add(reg, "web_search", "web_calc", 1, calls=3, out=680)
    add(reg, "web_search", "web_calc", 2, calls=1, out=0)
    assert reg.stats("web_search", "web_calc", 1).median["calls_per_step"] == 3
    assert reg.stats("web_search", "web_calc", 2).median["tool_output_tokens"] == 0
    assert reg.stats("web_search", "web_calc").median["calls_per_step"] == 2      # pooled: the old mix


def test_position_falls_back_to_the_context_then_the_pool(reg):
    add(reg, "web_search", "web_calc", 1, calls=3, out=680, n=8)
    add(reg, "web_search", "web_calc", 2, calls=1, out=0, n=3)                   # too few for position 2
    assert reg.stats("web_search", "web_calc", 2).median["calls_per_step"] == 3   # web_calc's own pool
    assert reg.stats("web_search", "other", 1).median["calls_per_step"] == 3       # the tool's pool


def test_rows_without_a_position_count_as_the_first(reg):
    add(reg, "web_search", "web_fact", None, calls=2, out=430)
    st = reg.stats("web_search", "web_fact", 1)
    assert st.median["calls_per_step"] == 2 and "calls_per_step" in st.contextual


def test_expected_prices_each_search_step_by_its_position(reg):
    add(reg, "web_search", "web_calc", 1, calls=3, out=680)
    add(reg, "web_search", "web_calc", 2, calls=1, out=0)
    fw = TokenFirewall(reg, CAPS, 10**6, "web_calc", 200, 30)
    r = fw.on_plan(plan("web_search", "web_search"))
    per_step = [fw._predicted_step[1], fw._predicted_step[2]]
    assert per_step[0] > per_step[1]           # the first search step is the expensive one
    assert fw._occurrence(PlanStep(step_id=2, tool="web_search", input_description="x")) == 2
    assert r.expected_total <= r.high_total <= r.ceiling_total


def test_finish_records_position_and_tool_calls(reg):
    fw = TokenFirewall(reg, CAPS, 10**6, "web_calc", 200, 30)
    fw.on_plan(plan("web_search", "calculator", "web_search"))
    for sid, tc in ((1, 2), (2, 1), (3, 0)):
        fw.record_call(500, 40)
        fw.after_step(StepObservation(sid, 540, [40, 40] if sid != 3 else [40], 300, 600 * sid,
                                      tool_calls=tc))
    fw.finish("completed")
    rows = reg.conn.execute("SELECT tool, occurrence, value FROM samples WHERE metric = 'tool_calls_per_step' "
                            "ORDER BY id").fetchall()
    assert rows == [("web_search", 1, 2), ("calculator", 1, 1), ("web_search", 2, 0)]


# ---- calls that returned tool output ----------------------------------------
def test_tool_call_metric_is_optional(reg):
    add(reg, "file_reader", "file_qa", None, calls=3, out=584, n=8)
    st = reg.stats("file_reader", "file_qa")
    assert "tool_calls_per_step" not in st.median and not st.missing      # absent is fine


def test_recorded_tool_calls_replace_the_all_but_last_assumption(reg):
    add(reg, "file_reader", "a", None, calls=3, out=584, tool_calls=3)    # read 3x, never summarised
    add(reg, "file_reader", "b", None, calls=3, out=584)                  # no metric: assume 3 - 1
    p = plan("file_reader")
    with_metric = estimate_expected(p.steps, CAPS, reg, 200, 20, context="a")
    assumed = estimate_expected(p.steps, CAPS, reg, 200, 20, context="b")
    assert with_metric.total - assumed.total == 584        # the third read reaches the final call


def test_web_fact_pricing_is_unchanged_when_the_metric_matches_the_assumption(reg):
    add(reg, "web_search", "old", None, calls=2, out=430)                    # before the metric
    add(reg, "web_search", "new", None, calls=2, out=430, tool_calls=1)      # search + summary
    p = plan("web_search")
    assert estimate_expected(p.steps, CAPS, reg, 191, 20, context="old").total == \
        estimate_expected(p.steps, CAPS, reg, 191, 20, context="new").total


# ---- per-type archive and the migration --------------------------------------
def test_archive_can_be_limited_to_some_types(reg):
    for t in ("web_calc", "file_qa", "web_fact", "direct"):
        reg.add_ratio(t, "total", 1.0)
    moved = reg.archive_calibration(time.time() + 1, "x", task_types=["web_calc", "file_qa"])
    assert moved == 2 and reg.ratios("web_fact", "total") == [1.0] and reg.ratios("web_calc", "total") == []


def test_migration_splits_positions_resets_two_types_and_rewarms_file_qa(tmp_path):
    db, ledger = tmp_path / "atf.db", tmp_path / "ledger.jsonl"
    reg = Registry(db)
    for i in range(2):                                   # two web_calc runs, steps search/search/calc
        reg.start_run(f"c{i}", "web_calc", 30_000, 1, 1, 1)
        reg.finish_run(f"c{i}", 10, "completed")
        for calls, out, llms in ((3, 680, 3), (1, 0, 1)):
            reg.add_sample("web_search", "calls_per_step", calls, "web_calc")
            reg.add_sample("web_search", "tool_output_tokens", out, "web_calc")
            for _ in range(llms):
                reg.add_sample("web_search", "llm_output_tokens", 35, "web_calc")
        time.sleep(0.01)
    reg.add_sample("file_reader", "calls_per_step", 3, "file_qa")
    for t in ("web_calc", "file_qa", "web_fact", "direct"):
        reg.add_ratio(t, "total", 1.0)
    reg.close()
    script = [sys.executable, str(ROOT / "scripts" / "migrate_2026_10_21.py"), "--db", str(db),
              "--ledger", str(ledger)]
    subprocess.run(script, check=True, capture_output=True)
    assert "Already applied" in subprocess.run(script, check=True, capture_output=True, text=True).stdout
    with sqlite3.connect(db) as c:
        pos = c.execute("SELECT metric, value, occurrence FROM samples WHERE tool='web_search' ORDER BY id").fetchall()
        assert [p for p in pos if p[0] == "calls_per_step"] == [("calls_per_step", 3, 1), ("calls_per_step", 1, 2)] * 2
        assert {p[2] for p in pos if p[0] == "llm_output_tokens"} == {1, 2}
        assert sorted(t for (t,) in c.execute("SELECT task_type FROM calibration")) == ["direct", "web_fact"]
        assert c.execute("SELECT context FROM samples WHERE tool='file_reader'").fetchone()[0] == "file_qa@pre-2026-10-21"
    events = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert [(e["event"], e["types"]) for e in events] == [("rewarm", ["file_qa"]),
                                                         ("calibration_reset", ["web_calc", "file_qa"])]


def test_one_types_tool_calls_never_change_another_types_expected(reg):
    """web_calc's search steps record 2 and 0 tool calls; web_fact must keep
    its own pricing until it has 5 samples of its own."""
    add(reg, "web_search", "web_fact", None, calls=2, out=430)                       # no metric yet
    p = plan("web_search")
    before = estimate_expected(p.steps, CAPS, reg, 191, 20, context="web_fact").total
    add(reg, "web_search", "web_calc", 1, calls=3, out=680, tool_calls=2)
    add(reg, "web_search", "web_calc", 2, calls=1, out=0, tool_calls=0, n=20)
    assert estimate_expected(p.steps, CAPS, reg, 191, 20, context="web_fact").total == before
