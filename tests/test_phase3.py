"""Phase 3: rate limiter, registry seeding, batch runs (all offline)."""
import json
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from fakes import FakeProvider, FakeRateLimit  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from atf import Caps, Registry  # noqa: E402
from atf.batch import (WARMUP_PREFIX, check_drift, finished_ids, label_for, queue,  # noqa: E402
                       read_ledger, report, run_batch)
from atf.langgraph_adapter import FirewalledAgent, RateLimitExhausted  # noqa: E402
from atf.ratelimit import WINDOW, RateLimiter  # noqa: E402
from atf.registry import FINAL  # noqa: E402
from atf.seeding import seed_registry  # noqa: E402

DAY = 86_400.0


class Clock:
    def __init__(self, t=1_760_000_000.0):   # 2025-10-09, mid-day UTC
        self.t, self.slept = t, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def limiter(tmp_path, clock, **kw):
    return RateLimiter(state_path=tmp_path / "state.json", clock=clock, sleep=clock.sleep, **kw)


# ---- rate limiter ----------------------------------------------------------
def test_token_window_is_never_exceeded(tmp_path):
    clock = Clock()
    rl = limiter(tmp_path, clock, tpm=8000, daily_requests=10**6)
    log = []
    for i in range(60):
        n = 500 + (i * 397) % 2500
        rl.acquire(n)
        log.append((clock.t, n))
    for t, _ in log:
        assert sum(n for s, n in log if t - WINDOW < s <= t) <= 7200   # 90% of 8000


def test_requests_per_minute_are_paced(tmp_path):
    clock = Clock()
    rl = limiter(tmp_path, clock, rpm=30, daily_requests=10**6)
    times = []
    for _ in range(80):
        rl.acquire(1)
        times.append(clock.t)
    for t in times:
        assert sum(t - WINDOW < s <= t for s in times) <= 27


def test_settle_frees_the_reservation(tmp_path):
    clock = Clock()
    rl = limiter(tmp_path, clock, tpm=8000)
    entry = rl.acquire(7000)
    rl.settle(entry, 100)
    rl.acquire(7000)
    assert clock.slept == []


def test_daily_request_limit_persists_and_rolls_over_24_hours(tmp_path):
    clock = Clock()
    rl = limiter(tmp_path, clock, daily_requests=3)
    for _ in range(3):
        rl.acquire(10)
    with pytest.raises(RateLimitExhausted):
        rl.acquire(10)
    with pytest.raises(RateLimitExhausted):               # a restart does not reset it
        limiter(tmp_path, clock, daily_requests=3).acquire(10)
    clock.t += DAY - 60                                   # still inside the 24 h window
    with pytest.raises(RateLimitExhausted):
        limiter(tmp_path, clock, daily_requests=3).acquire(10)
    clock.t += 120                                        # the first requests have aged out
    limiter(tmp_path, clock, daily_requests=3).acquire(10)
    assert len(json.loads((tmp_path / "state.json").read_text())["usage"]) == 1


def test_daily_token_budget_counts_settled_usage_and_refuses_beyond_it(tmp_path):
    clock = Clock()
    rl = limiter(tmp_path, clock, tpd=10_000, daily_requests=10**6)      # 9,000 with headroom
    for _ in range(4):
        e = rl.acquire(3_000)          # reserved at the worst case ...
        rl.settle(e, 2_000)            # ... settled to the real usage
        clock.t += 61
    assert rl.tokens_last_24h() == 8_000 and rl.tokens_left() == 1_000
    restarted = limiter(tmp_path, clock, tpd=10_000, daily_requests=10**6)
    assert restarted.tokens_last_24h() == 8_000                         # persisted
    with pytest.raises(RateLimitExhausted, match="daily token budget"):
        restarted.acquire(1_500)
    restarted.acquire(900)
    clock.t += DAY
    assert restarted.tokens_left() == 9_000


def test_old_state_file_is_migrated(tmp_path):
    (tmp_path / "state.json").write_text(json.dumps(
        {"date": "2026-10-17", "requests": 258, "baseline": {"S_exec": 285}}))
    rl = limiter(tmp_path, Clock())
    assert rl.requests_last_24h() == 0
    rl.acquire(10)
    state = json.loads((tmp_path / "state.json").read_text())
    assert "date" not in state and "requests" not in state
    assert state["baseline"] == {"S_exec": 285} and len(state["usage"]) == 1


def test_limited_chat_groq_reserves_and_settles(tmp_path, monkeypatch):
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_groq import ChatGroq

    from atf.ratelimit import limited_groq_llm
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    usage = {"input_tokens": 50, "output_tokens": 7, "total_tokens": 57}
    monkeypatch.setattr(ChatGroq, "_generate", lambda self, *a, **k: ChatResult(
        generations=[ChatGeneration(message=AIMessage("hi", usage_metadata=usage))]))
    clock = Clock()
    rl = limiter(tmp_path, clock)
    model = limited_groq_llm(rl)(300)
    assert model.invoke([HumanMessage("hello")]).content == "hi"
    assert rl.requests_today() == 1
    assert rl.tokens[-1][1] == 57                          # settled to real usage

    def refuse(self, *a, **k):
        raise FakeRateLimit("429")
    monkeypatch.setattr(ChatGroq, "_generate", refuse)
    with pytest.raises(FakeRateLimit):
        model.invoke([HumanMessage("hello")])
    assert rl.tokens[-1][1] == 0                           # a refused request costs nothing


# ---- adapter: exhausted rate limits are never charged ----------------------
@tool
def small(query: str) -> str:
    """Return a short output."""
    return "result for " + query


class LongRetryAfter(FakeRateLimit):
    class response:
        headers = {"retry-after": "3600"}


@pytest.mark.parametrize("errors", [[FakeRateLimit("429")] * 5, [LongRetryAfter("429")]])
def test_rate_limit_exhaustion_is_raised_and_not_charged(tmp_path, errors, monkeypatch):
    from atf.firewall import TokenFirewall
    recorded = []
    original_record = TokenFirewall.record_call
    monkeypatch.setattr(TokenFirewall, "record_call",
                        lambda self, i, o: (recorded.append((i, o)), original_record(self, i, o)))
    reg = Registry(tmp_path / "r.db")
    p = FakeProvider([("plan", [("small", "look", True)]), *errors])
    sleeps = []
    agent = FirewalledAgent(reg, [small], Caps(), llm_factory=p.factory,
                            s_cache_path=tmp_path / "s.json", sleep=sleeps.append)
    with pytest.raises(RateLimitExhausted):
        agent.run("Look.", budget=50_000, task_type="t")
    assert sum(sleeps) <= 110                                # no hour-long waits
    rows = reg.conn.execute("SELECT actual FROM runs").fetchall()
    assert rows == [(None,)]                                 # started, never finished
    assert reg.ratios("t", "total") == []                    # and fed nothing
    assert len(recorded) == 1                                # only the planner call was charged
    assert recorded[0] == (p.log[0][2], p.log[0][3])


# ---- seeding ---------------------------------------------------------------
@tool
def echo_tool(text: str) -> str:
    """Echo."""
    if text == "bad":
        return "Tool error: nope"
    return " ".join(["word"] * int(text))   # exactly int(text) tokens


@tool
def two_args(a: str, b: str) -> str:
    """Two arguments."""
    return a + b


def test_seeding_records_raw_sizes_and_skips_failures(tmp_path):
    reg = Registry(tmp_path / "r.db")
    rep = seed_registry(reg, [echo_tool], {"echo_tool": ["10", "bad", "3000"]},
                        manifest_path=tmp_path / "m.json", log=lambda s: None)
    assert rep.recorded["echo_tool"] == [10, 3000]             # raw, not truncated
    assert [v for v, _ in rep.failed["echo_tool"]] == ["bad"]
    st = reg.stats("echo_tool")
    assert st.missing == {"llm_output_tokens", "calls_per_step"}


def test_seeding_is_idempotent_unless_forced_or_fresh_db(tmp_path):
    reg = Registry(tmp_path / "r.db")
    kw = dict(manifest_path=tmp_path / "m.json", log=lambda s: None)
    seed_registry(reg, [echo_tool], {"echo_tool": ["1", "2"]}, **kw)
    again = seed_registry(reg, [echo_tool], {"echo_tool": ["1", "2", "3"]}, **kw)
    assert again.skipped == 2 and again.recorded == {"echo_tool": [3]}
    forced = seed_registry(reg, [echo_tool], {"echo_tool": ["1"]}, force=True, **kw)
    assert forced.recorded == {"echo_tool": [1]}
    fresh = Registry(tmp_path / "fresh.db")                 # manifest exists, db is new
    assert seed_registry(fresh, [echo_tool], {"echo_tool": ["1"]}, **kw).skipped == 0


def test_seeding_rejects_unknown_and_multi_argument_tools(tmp_path):
    reg = Registry(tmp_path / "r.db")
    with pytest.raises(ValueError):
        seed_registry(reg, [echo_tool], {"nope": ["1"]})
    with pytest.raises(ValueError):
        seed_registry(reg, [two_args], {"two_args": ["1"]})


# ---- batch -----------------------------------------------------------------
@tool
def web_search(query: str) -> str:
    """Search."""
    return "result " * 50


@tool
def calculator(expression: str) -> str:
    """Calculate."""
    return "42"


@tool
def file_reader(path: str) -> str:
    """Read."""
    return "data " * 30


def plan_for(task):
    if task.startswith("Read"):
        return ["file_reader"]
    if "populations" in task:
        return ["web_search", "web_search", "calculator"]
    if task.startswith("Search the web:"):
        return ["web_search"]
    return []


SUITE = {"version": 1, "types": {
    "file_qa": {"expected_tools": ["file_reader"],
                "variants": [{"id": f"file_qa-{i:03d}", "task": f"Read f{i}.csv"} for i in range(8)]},
    "web_fact": {"expected_tools": ["web_search"],
                 "variants": [{"id": f"web_fact-{i:03d}", "task": f"Search the web: fact {i}"}
                              for i in range(8)]},
    "web_calc": {"expected_tools": ["web_search", "calculator"],
                 "variants": [{"id": f"web_calc-{i:03d}", "task": f"populations of a{i} and b{i}"}
                              for i in range(8)]},
    "direct": {"expected_tools": [],
               "variants": [{"id": f"direct-{i:03d}", "task": f"Explain c{i}."} for i in range(8)]},
}}


def batch_agent(tmp_path, reg):
    p = FakeProvider([], auto_plan=plan_for)
    keep_going = lambda r: next(o for o in r.options if o.kind == "continue")
    return FirewalledAgent(reg, [web_search, calculator, file_reader], Caps(),
                           llm_factory=p.factory, on_pause=keep_going,
                           s_cache_path=tmp_path / "s.json", sleep=lambda s: None)


def test_queue_is_round_robin():
    order = [t for t, _ in queue(SUITE, set())][:8]
    assert order == ["file_qa", "web_fact", "web_calc", "direct"] * 2


def test_batch_warms_up_then_calibrates_and_never_goes_back(tmp_path):
    reg = Registry(tmp_path / "r.db")
    ledger = tmp_path / "ledger.jsonl"
    res = run_batch(batch_agent(tmp_path, reg), reg, SUITE, ledger, warmup_max=50, log=lambda s: None)
    assert res.runs == 32 and res.outcomes == {"completed": 32}
    entries = read_ledger(ledger)
    for t in SUITE["types"]:
        labels = [e["label"] for e in entries if e["task_type"] == t]
        warm = [lbl.startswith(WARMUP_PREFIX) for lbl in labels]
        assert warm[0], f"{t} must start in warm-up"
        assert warm == sorted(warm, reverse=True), f"{t} went back to warm-up"
        assert not warm[-1], f"{t} never left warm-up"
    # Warm-up ratios stay out of the real task types' calibration.
    for t in SUITE["types"]:
        n_real_clean = sum(1 for e in entries if e["label"] == t and e["clean"])
        assert len(reg.ratios(t, "total")) == n_real_clean
    assert all(e["margin_violations"] == 0 for e in entries)


def test_warmup_ends_after_warmup_max_even_if_tools_stay_cold(tmp_path):
    reg = Registry(tmp_path / "r.db")
    ledger_entries = [{"event": "run", "task_type": "x", "label": "warmup:x", "outcome": "completed",
                       "variant": f"x-{i}"} for i in range(3)]
    assert label_for("x", ["never_used"], reg, ledger_entries, warmup_max=3) == "x"
    assert label_for("x", ["never_used"], reg, ledger_entries, warmup_max=4) == "warmup:x"


def test_batch_resumes_and_retries_aborted_runs(tmp_path):
    reg = Registry(tmp_path / "r.db")
    ledger = tmp_path / "ledger.jsonl"
    agent = batch_agent(tmp_path, reg)
    run_batch(agent, reg, SUITE, ledger, max_runs=5, log=lambda s: None)
    assert len(finished_ids(read_ledger(ledger))) == 5

    original, calls = agent.run, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RateLimitExhausted("daily request limit reached")
        return original(*a, **k)
    agent.run = flaky
    res = run_batch(agent, reg, SUITE, ledger, log=lambda s: None)
    assert res.runs == 1 and res.stopped_by.startswith("rate limit")
    aborted = [e for e in read_ledger(ledger) if e["outcome"] == "aborted"]
    assert len(aborted) == 1

    agent.run = original
    run_batch(agent, reg, SUITE, ledger, log=lambda s: None)
    entries = read_ledger(ledger)
    assert finished_ids(entries) == {v["id"] for s in SUITE["types"].values() for v in s["variants"]}
    finished = [e["variant"] for e in entries if e["outcome"] != "aborted"]
    assert len(finished) == len(set(finished)) == 32        # nothing ran twice
    assert aborted[0]["variant"] in finished                # the aborted one was retried


def test_drift_check_sets_baseline_then_detects_changes(tmp_path):
    reg = Registry(tmp_path / "r.db")
    agent = batch_agent(tmp_path, reg)
    state, ledger = tmp_path / "state.json", tmp_path / "ledger.jsonl"
    assert check_drift(agent, state, ledger) == []           # first run sets the baseline
    assert check_drift(agent, state, ledger) == []
    agent.S_exec += 2                                        # within tolerance
    assert check_drift(agent, state, ledger) == []
    agent.S_exec += 5
    diffs = check_drift(agent, state, ledger)
    assert diffs and diffs[0].startswith("S_exec")
    assert check_drift(agent, state, ledger, accept=True) == []
    assert check_drift(agent, state, ledger) == []           # accepted values are the new baseline
    assert [e["event"] for e in read_ledger(ledger)] == ["drift", "drift"]


def test_report_summarises_progress(tmp_path):
    reg = Registry(tmp_path / "r.db")
    ledger = tmp_path / "ledger.jsonl"
    run_batch(batch_agent(tmp_path, reg), reg, SUITE, ledger, log=lambda s: None)
    text = report(read_ledger(ledger), reg)
    for t in SUITE["types"]:
        assert text.count(f"{t}:") == 1
    assert "calibration ratios n=" in text and "coverage:" in text
    assert FINAL not in text


def test_batch_stops_cleanly_before_a_run_that_could_exceed_the_daily_tokens(tmp_path):
    reg = Registry(tmp_path / "r.db")
    ledger = tmp_path / "ledger.jsonl"
    clock = Clock()
    rl = limiter(tmp_path, clock, tpd=100_000, daily_requests=10**6)    # 90,000 with headroom
    rl.settle(rl.acquire(0), 60_000)                                      # 30,000 left
    agent = batch_agent(tmp_path, reg)
    real_run = agent.run

    def run_and_charge(*a, **k):            # what limited_groq_llm does call by call
        r = real_run(*a, **k)
        rl.settle(rl.acquire(0), 9_000)     # pretend each run cost 9,000 tokens
        return r
    agent.run = run_and_charge
    res = run_batch(agent, reg, SUITE, ledger, budget=5_000, limiter=rl, log=lambda s: None)
    # 30,000 left; each run may need 5,000 + 2,000: runs at 30k, 21k, 12k left; stops at 3k
    assert res.runs == 3 and res.stopped_by.startswith("daily token budget")
    assert all(x["outcome"] != "aborted" for x in read_ledger(ledger))   # stopped between runs
    none = run_batch(agent, reg, SUITE, ledger, budget=5_000, limiter=rl, log=lambda s: None)
    assert none.runs == 0 and none.stopped_by.startswith("daily token budget")


def test_rate_limit_exhaustion_keeps_the_providers_message(tmp_path):
    from atf.langgraph_adapter import with_rate_limit_retry

    class TPD(FakeRateLimit):
        class response:
            headers = {"retry-after": "395"}
    def refuse():
        raise TPD("Rate limit reached for model on tokens per day (TPD): Limit 200000")
    with pytest.raises(RateLimitExhausted, match="tokens per day"):
        with_rate_limit_retry(refuse, sleep=lambda s: None)


def test_batch_uses_the_types_budget_and_its_registry_context(tmp_path):
    reg = Registry(tmp_path / "r.db")
    ledger = tmp_path / "ledger.jsonl"
    suite = json.loads(json.dumps(SUITE))
    suite["types"]["web_calc"]["budget"] = 30_000
    agent = batch_agent(tmp_path, reg)
    real_run, seen = agent.run, []

    def spy(task, budget, task_type, sample_context=None):
        seen.append((task_type, budget, sample_context))
        return real_run(task, budget=budget, task_type=task_type, sample_context=sample_context)
    agent.run = spy
    run_batch(agent, reg, suite, ledger, max_runs=8, log=lambda s: None)
    by_type = {}
    for label, budget, ctx in seen:
        assert ctx == label.removeprefix(WARMUP_PREFIX)           # warm-up feeds the type's stats
        by_type[ctx] = budget
    assert by_type == {"file_qa": 20_000, "web_fact": 20_000, "web_calc": 30_000, "direct": 20_000}
    contexts = {r[0] for r in reg.conn.execute("SELECT DISTINCT context FROM samples")}
    assert contexts <= {"file_qa", "web_fact", "web_calc", "direct"}


# ---- re-warm (2026-10-20) ----------------------------------------------------
def test_warm_up_needs_the_types_own_samples(tmp_path):
    reg = Registry(tmp_path / "r.db")
    for _ in range(10):                      # plenty of shared-pool data, none of file_qa's own
        for m, v in (("calls_per_step", 3), ("tool_output_tokens", 300), ("llm_output_tokens", 40)):
            reg.add_sample("file_reader", m, v, "file_qa@pre-2026-10-19")
        reg.add_sample(FINAL, "llm_output_tokens", 50, "file_qa@pre-2026-10-19")
    from atf.batch import tool_is_warm
    assert tool_is_warm(reg, "file_reader")                      # the pool is warm ...
    assert not tool_is_warm(reg, "file_reader", "file_qa")       # ... file_qa's own data is not
    for _ in range(5):
        for m, v in (("calls_per_step", 2), ("tool_output_tokens", 300), ("llm_output_tokens", 40)):
            reg.add_sample("file_reader", m, v, "file_qa")
        reg.add_sample(FINAL, "llm_output_tokens", 50, "file_qa")
    assert tool_is_warm(reg, "file_reader", "file_qa") and tool_is_warm(reg, FINAL, "file_qa")
    assert reg.stats("file_reader", "file_qa").median["calls_per_step"] == 2


def test_rewarm_event_restarts_warm_up_for_those_types_only(tmp_path):
    reg = Registry(tmp_path / "r.db")
    real = {"event": "run", "task_type": "file_qa", "label": "file_qa", "outcome": "completed", "ts": 1.0}
    other = {"event": "run", "task_type": "web_fact", "label": "web_fact", "outcome": "completed", "ts": 1.0}
    ledger = [real, other]
    assert label_for("file_qa", ["file_reader"], reg, ledger, 15) == "file_qa"
    ledger.append({"event": "rewarm", "types": ["file_qa"], "ts": 2.0})
    assert label_for("file_qa", ["file_reader"], reg, ledger, 15) == "warmup:file_qa"
    assert label_for("web_fact", ["web_search"], reg, ledger, 15) == "web_fact"   # untouched
    warm_runs = [{"event": "run", "task_type": "file_qa", "label": "warmup:file_qa",
                  "outcome": "completed", "ts": 3.0 + i} for i in range(15)]
    assert label_for("file_qa", ["file_reader"], reg, ledger + warm_runs, 15) == "file_qa"   # warmup_max


def test_rewarm_script_retags_once_and_writes_the_ledger_event(tmp_path):
    import subprocess
    import sys
    db, ledger = tmp_path / "atf.db", tmp_path / "ledger.jsonl"
    reg = Registry(db)
    reg.add_sample("file_reader", "calls_per_step", 3, "file_qa")
    reg.add_sample("web_search", "calls_per_step", 3, "web_calc")
    reg.add_sample("web_search", "calls_per_step", 2, "web_fact")
    reg.close()
    script = [sys.executable, str(Path(__file__).resolve().parent.parent / "scripts" / "rewarm_2026_10_20.py"),
              "--db", str(db), "--ledger", str(ledger)]
    subprocess.run(script, check=True, capture_output=True)
    again = subprocess.run(script, check=True, capture_output=True, text=True).stdout
    assert "Already applied" in again
    reg = Registry(db)
    assert sorted(r[0] for r in reg.conn.execute("SELECT context FROM samples")) == \
        ["file_qa@pre-2026-10-19", "web_calc@pre-2026-10-19", "web_fact"]
    assert reg.stats("file_reader").median["calls_per_step"] == 3      # still in the shared pool
    events = [e for e in read_ledger(ledger) if e.get("event") == "rewarm"]
    assert len(events) == 1 and events[0]["types"] == ["file_qa", "web_calc"]


def test_report_counts_only_runs_after_the_last_reset(tmp_path):
    reg = Registry(tmp_path / "r.db")
    old = {"event": "run", "task_type": "web_fact", "label": "web_fact", "outcome": "completed",
           "clean": True, "spent": 2000, "expected": 4000, "high": 9000, "high_is_fallback": False, "ts": 100.0}
    new = dict(old, spent=2000, expected=1950, ts=300.0)
    reg.add_ratio("web_fact", "total", 0.5)
    reg.conn.execute("UPDATE calibration SET created_at = 50")
    reg.conn.commit()
    reg.archive_calibration(before=150.0, reason="test")
    reg.conn.execute("UPDATE calibration_archive SET archived_at = 200")
    reg.conn.commit()
    text = report([old, new, dict(new, ts=301.0)], reg)
    assert "web_fact: 2 runs since" in text and "1 earlier runs not counted" in text
    assert "median |actual-expected|/actual 2%" in text            # the old 50% error is gone
    assert "median actual/expected 1.03" in text


def test_report_window_also_starts_at_a_types_rewarm(tmp_path):
    reg = Registry(tmp_path / "r.db")
    run = {"event": "run", "task_type": "file_qa", "label": "file_qa", "outcome": "completed",
           "clean": True, "spent": 1000, "expected": 1000, "high": 2000, "high_is_fallback": True}
    ledger = [dict(run, ts=10.0, spent=3000), {"event": "rewarm", "types": ["file_qa"], "ts": 20.0},
              dict(run, ts=30.0)]
    text = report(ledger, reg)
    assert "file_qa: 1 runs since" in text and "median |actual-expected|/actual 0%" in text


def test_report_window_follows_each_types_own_reset(tmp_path):
    reg = Registry(tmp_path / "r.db")
    for t in ("web_fact", "web_calc"):
        reg.add_ratio(t, "total", 1.0)
    reg.conn.execute("UPDATE calibration SET created_at = 50"); reg.conn.commit()
    reg.archive_calibration(before=60.0, reason="first", task_types=["web_fact", "web_calc"])
    reg.conn.execute("UPDATE calibration_archive SET archived_at = 100"); reg.conn.commit()
    reg.add_ratio("web_calc", "total", 1.0)
    reg.conn.execute("UPDATE calibration SET created_at = 150"); reg.conn.commit()
    reg.archive_calibration(before=160.0, reason="web_calc only", task_types=["web_calc"])
    reg.conn.execute("UPDATE calibration_archive SET archived_at = 200 WHERE reason = 'web_calc only'")
    reg.conn.commit()
    run = {"event": "run", "outcome": "completed", "clean": True, "spent": 1000, "expected": 1000,
           "high": 2000, "high_is_fallback": True, "ts": 150.0}
    text = report([dict(run, task_type="web_fact", label="web_fact"),
                   dict(run, task_type="web_calc", label="web_calc")], reg)
    assert "web_fact: 1 runs since" in text          # its window still starts at its own reset
    assert "web_calc: 0 runs since" in text          # web_calc was reset again later
