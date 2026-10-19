"""2026-10-19 estimator changes: per-task-type statistics, per-step system
size (step-only tool binding), per-input sizes for deterministic tools,
calibration archive, and the one-time migration."""
import random
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from atf import Caps, Plan, PlanStep, Registry, TokenFirewall
from atf.estimator import StepParams, estimate_ceiling, estimate_expected, simulate
from atf.registry import MIN_CONTEXT_SAMPLES
from atf.simulate import ToolBehaviour, run

ROOT = Path(__file__).resolve().parent.parent
CAPS = Caps(max_output_tokens=200, max_calls_per_step=3, tool_output_limit=400,
            final_max_output_tokens=300, plan_max_output_tokens=500)


@pytest.fixture
def reg(tmp_path):
    r = Registry(tmp_path / "r.db")
    yield r
    r.close()


def plan(*tools, desc="x"):
    return Plan(steps=[PlanStep(step_id=i + 1, tool=t, input_description=desc) for i, t in enumerate(tools)])


def add(reg, tool, context, calls, tool_out, llm_out, n):
    for _ in range(n):
        reg.add_sample(tool, "calls_per_step", calls, context)
        reg.add_sample(tool, "tool_output_tokens", tool_out, context)
        reg.add_sample(tool, "llm_output_tokens", llm_out, context)


# ---- per-task-type statistics ----------------------------------------------
def test_context_samples_are_used_once_there_are_enough(reg):
    add(reg, "search", "web_calc", calls=3, tool_out=400, llm_out=40, n=20)
    add(reg, "search", "web_fact", calls=2, tool_out=400, llm_out=40, n=MIN_CONTEXT_SAMPLES - 1)
    assert reg.stats("search", "web_fact").median["calls_per_step"] == 3      # too few: shared pool
    assert reg.stats("search", "web_fact").contextual == frozenset()
    add(reg, "search", "web_fact", calls=2, tool_out=400, llm_out=40, n=1)
    st = reg.stats("search", "web_fact")
    assert st.median["calls_per_step"] == 2 and "calls_per_step" in st.contextual
    assert reg.stats("search", "web_calc").median["calls_per_step"] == 3
    assert reg.stats("search").median["calls_per_step"] == 3                   # no context: all
    assert reg.stats("search", "never_seen").median["calls_per_step"] == 3     # unknown: all


def test_expected_follows_the_runs_context(reg):
    add(reg, "search", "web_calc", calls=3, tool_out=400, llm_out=40, n=20)
    add(reg, "search", "web_fact", calls=2, tool_out=400, llm_out=40, n=10)
    p = plan("search")
    fact = estimate_expected(p.steps, CAPS, reg, 100, 20, context="web_fact")
    calc = estimate_expected(p.steps, CAPS, reg, 100, 20, context="web_calc")
    assert fact.total < calc.total
    assert fact.per_step[0] == (100 + 20 + 40) + (100 + 20 + 400 + 40 + 40)  # 2 calls, 1 tool output


def test_firewall_reads_and_writes_its_sample_context(reg):
    fw = TokenFirewall(reg, CAPS, 10**6, "warmup:web_fact", 100, 20, sample_context="web_fact")
    assert fw.context == "web_fact"
    run(fw, plan("search"), {"search": ToolBehaviour(calls=(2, 2))}, random.Random(0))
    contexts = {r[0] for r in reg.conn.execute("SELECT DISTINCT context FROM samples")}
    assert contexts == {"web_fact"}
    assert reg.ratios("warmup:web_fact", "total")             # calibration keeps the run's label
    default = TokenFirewall(reg, CAPS, 10**6, "direct", 100, 20)
    assert default.context == "direct"


def test_retry_wording_uses_the_context_median(reg):
    add(reg, "search", "web_calc", calls=3, tool_out=100, llm_out=40, n=20)
    add(reg, "search", "web_fact", calls=2, tool_out=100, llm_out=40, n=10)
    from atf import StepObservation
    fw = TokenFirewall(reg, CAPS, 10**6, "web_fact", 100, 20)
    fw.on_plan(plan("search"))
    obs = StepObservation(1, fw._predicted_step[1] * 3, [40, 40, 40], 100, 500)
    assert "(3 LLM calls vs usually 2, possible retry)" in fw.after_step(obs).reason


# ---- per-step system size ----------------------------------------------------
def test_each_step_uses_its_own_system_size():
    a = simulate([StepParams("a", 1, 0, 10, system=300), StepParams("b", 1, 0, 10, system=150)], 999, 0, 0, 0, S_final=100)
    # step a: 300+10 ; C=10 ; step b: 150+10+10 ; C=20 ; final: 100+20
    assert a.per_step == [310, 170] and a.final_call == 120


def test_ceiling_and_expected_both_use_the_step_system(reg):
    S = {"search": 400, "calc": 150}
    p = plan("search", "calc")
    with_fn = estimate_ceiling(p.steps, CAPS, 500, 20, step_system_fn=lambda s: S[s.tool])
    without = estimate_ceiling(p.steps, CAPS, 500, 20)
    assert with_fn.total < without.total
    fw = TokenFirewall(reg, CAPS, 10**6, "t", 500, 20, step_system_fn=lambda s: S[s.tool])
    r = fw.on_plan(p)
    assert r.expected_total <= r.high_total <= r.ceiling_total == with_fn.total


# ---- per-input sizes for deterministic tools ----------------------------------
def test_input_sizes_are_kept_and_updated(reg):
    assert reg.input_size("file_reader", "a.csv") is None
    reg.record_input_size("file_reader", "a.csv", 300)
    reg.record_input_size("file_reader", "a.csv", 310)
    assert reg.input_size("file_reader", "a.csv") == 310


def test_a_known_output_size_replaces_the_median_in_expected_only(reg):
    add(reg, "file_reader", "file_qa", calls=2, tool_out=250, llm_out=40, n=10)   # below the 400 cap
    p = plan("file_reader")
    base = estimate_expected(p.steps, CAPS, reg, 100, 20, context="file_qa")
    small = estimate_expected(p.steps, CAPS, reg, 100, 20, context="file_qa",
                              tool_output_hint_fn=lambda s: 60)
    huge = estimate_expected(p.steps, CAPS, reg, 100, 20, context="file_qa",
                             tool_output_hint_fn=lambda s: 10**6)
    assert small.total < base.total < huge.total
    assert huge.total == estimate_expected(p.steps, CAPS, reg, 100, 20, context="file_qa",
                                           tool_output_hint_fn=lambda s: CAPS.tool_output_limit).total
    ceiling = estimate_ceiling(p.steps, CAPS, 100, 20)
    assert huge.total <= ceiling.total                    # clamped to the cap, never above the Ceiling


# ---- calibration archive and the migration ----------------------------------
def test_archive_moves_ratios_and_keeps_them(reg):
    reg.add_ratio("a", "total", 0.5)
    reg.add_ratio("a", "remaining", 0.9)
    cutoff = time.time() + 1e-3
    time.sleep(0.01)
    reg.add_ratio("a", "total", 1.0)
    assert reg.archive_calibration(cutoff, "test") == 2
    assert reg.ratios("a", "total") == [1.0] and reg.ratios("a", "remaining") == []
    assert reg.conn.execute("SELECT COUNT(*) FROM calibration_archive").fetchone()[0] == 2


def test_old_database_gets_the_context_column(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE samples (id INTEGER PRIMARY KEY AUTOINCREMENT, tool TEXT NOT NULL, "
                  "metric TEXT NOT NULL, value INTEGER NOT NULL, created_at REAL NOT NULL)")
        c.execute("INSERT INTO samples (tool, metric, value, created_at) VALUES ('t', 'calls_per_step', 2, 1)")
    reg = Registry(db)
    assert reg.stats("t", "anything").median["calls_per_step"] == 2
    reg.add_sample("t", "calls_per_step", 3, "ctx")
    reg.close()


def test_migration_tags_by_finish_time_archives_once_and_keeps_samples(tmp_path):
    db = tmp_path / "atf.db"
    reg = Registry(db)
    reg.add_sample("file_reader", "tool_output_tokens", 99)            # a seed: no run
    for run_id, t in (("r1", "warmup:web_fact"), ("r2", "web_calc")):
        reg.start_run(run_id, t, 20_000, 1, 1, 1)
        reg.finish_run(run_id, 10, "completed")
        reg.conn.execute("UPDATE samples SET context = NULL")          # as before the change
        reg.add_sample("web_search", "calls_per_step", 2 if run_id == "r1" else 3)
        reg.add_ratio(t, "total", 0.5)
        time.sleep(0.01)
    reg.conn.execute("UPDATE samples SET context = NULL"); reg.conn.commit()
    reg.close()
    script = [sys.executable, str(ROOT / "scripts" / "migrate_2026_10_19.py"), "--db", str(db)]
    first = subprocess.run(script, capture_output=True, text=True, check=True).stdout
    again = subprocess.run(script, capture_output=True, text=True, check=True).stdout
    assert "archived 2 ratios" in first and "Already applied" in again
    with sqlite3.connect(db) as c:
        rows = c.execute("SELECT tool, value, context FROM samples ORDER BY id").fetchall()
        assert rows == [("file_reader", 99, None), ("web_search", 2, "web_fact"), ("web_search", 3, "web_calc")]
        assert c.execute("SELECT COUNT(*) FROM calibration").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM calibration_archive").fetchone()[0] == 2
