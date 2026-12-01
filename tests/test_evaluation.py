"""Phase 5 evaluation: replay and summary logic on a synthetic ledger with
answers worked out by hand."""
import importlib.util
import json
from pathlib import Path

from atf import Registry
from atf.evaluation import (accuracy, calibrated, cold_start_pauses, convergence, coverage,
                            current_clean, guarantees, pauses, render, replay, replay_summary,
                            unusable_answers, wilson)

ROOT = Path(__file__).resolve().parent.parent


def run(variant, spent, expected, high, *, task_type="t", label=None, ts=100.0, clean=True,
        fallback=False, budget=20_000, ceiling=50_000, planning=400, run_id=None, answer="ok",
        outcome="completed", margin_violations=0):
    return dict(event="run", variant=variant, task_type=task_type, label=label or task_type,
                ts=ts, clean=clean, high_is_fallback=fallback, spent=spent, expected=expected,
                high=high, budget=budget, ceiling=ceiling, planning=planning,
                run_id=run_id or variant, answer=answer, outcome=outcome,
                margin_violations=margin_violations)


def step(step_id, spent_after, projected, predicted=1000, actual=1000, tool="a"):
    return dict(step_id=step_id, tool=tool, predicted_tokens=predicted, actual_tokens=actual,
                spent_after=spent_after, projected_total=projected, decision="continue")


# A run that blows up in step 2: plan says High 6,000; it costs 10,000.
BLOWUP = run("blow", spent=10_000, expected=5_000, high=6_000, planning=500)
BLOWUP_STEPS = {"blow": [step(1, 2_000, 6_500), step(2, 8_000, 11_000)]}


def test_wilson_matches_known_values():
    lo, hi = wilson(9, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.596, 0.982)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(10, 10)[1] == 1.0


def test_reactive_cutoff_overshoots_by_the_step_that_crosses():
    # Budget 5,000: spend goes 500 -> 2,000 -> 8,000, so the cutoff fires at 8,000.
    r = replay(BLOWUP, BLOWUP_STEPS, 0.5)
    assert r.budget == 5_000
    assert r.reactive_stop_spend == 8_000          # 3,000 over budget


def test_firewall_warns_at_the_plan_when_high_is_over_budget():
    r = replay(BLOWUP, BLOWUP_STEPS, 0.5)          # High 6,000 > 5,000 at the plan
    assert (r.firewall, r.warned_spend) == ("warned", 500)


def test_projection_that_comes_after_spend_passed_the_budget_leaves_the_hard_cap():
    r = replay(BLOWUP, BLOWUP_STEPS, 0.75)         # budget 7,500: plan 6,000 ok, step 1 6,500 ok
    assert r.reactive_stop_spend == 8_000
    # step 2 projects 11,000, but spend (8,000) is already past 7,500: no early warning,
    # and the real firewall's hard cap would have stopped the run before crossing
    assert (r.firewall, r.warned_spend) == ("hard_cap", None)


def test_a_warning_after_spend_passed_the_budget_does_not_count():
    steps = {"blow": [step(1, 2_000, 7_000), step(2, 8_000, 11_000)]}
    r = replay(BLOWUP, steps, 0.65)                # budget 6,500: step 1 projects 7,000 at 2,000
    assert (r.firewall, r.warned_spend) == ("warned", 2_000)


def test_run_that_fits_is_quiet_or_a_false_alarm():
    fits = run("fits", spent=3_000, expected=3_000, high=3_300)
    assert replay(fits, {}, 2.0).firewall == "quiet"           # budget 6,000 > High
    assert replay(fits, {}, 2.0).reactive_stop_spend is None
    r = replay(fits, {}, 1.0)                                    # budget 3,000 < High 3,300
    assert r.firewall == "warned" and r.reactive_stop_spend is None


def test_missing_projection_never_warns():
    steps = {"blow": [step(1, 2_000, None), step(2, 8_000, None)]}
    quiet_plan = dict(BLOWUP, high=4_000)
    assert replay(quiet_plan, steps, 0.5).firewall == "hard_cap"


def test_replay_summary_counts():
    runs = [BLOWUP, run("fits", spent=3_000, expected=3_000, high=3_300)]
    s = {r.level: r for r in replay_summary(runs, BLOWUP_STEPS, (0.5, 2.0))}
    assert (s[0.5].reactive_finished, s[0.5].firewall_warned, s[0.5].firewall_hard_cap_only) == (0, 2, 0)
    assert s[0.5].reactive_overshoot_max == 3_000                # blow: 8,000 vs 5,000
    assert s[2.0].reactive_finished == 2 and s[2.0].firewall_quiet == 2


def test_selection_drops_warmup_unclean_old_and_unstarted_runs():
    runs = [run("ok", 1, 1, 1, ts=200), run("old", 1, 1, 1, ts=50),
            run("warm", 1, 1, 1, ts=200, label="warmup:t"), run("dirty", 1, 1, 1, ts=200, clean=False),
            dict(event="run", variant="never", task_type="t", label="t", outcome="stopped")]
    assert [e["variant"] for e in current_clean(runs, {"t": 100})] == ["ok"]
    assert [e["variant"] for e in calibrated([run("a", 1, 1, 1), run("b", 1, 1, 1, fallback=True)])] == ["a"]


def test_accuracy_and_coverage():
    runs = [run(f"r{i}", spent=s, expected=1_000, high=1_200) for i, s in enumerate((800, 1_000, 1_100, 1_500))]
    a, = accuracy(runs)
    assert (a.n, a.ratio_median, a.over, a.under) == (4, 1.05, 1, 2)
    c, = coverage(runs)
    assert (c.n, c.covered, c.misses, c.width_median) == (4, 3, ["r3"], 1.2)


def test_convergence_uses_plan_then_steps():
    (n0, e0), (n1, e1), (n2, e2) = convergence([BLOWUP], BLOWUP_STEPS)["t"]
    assert (e0, e1, e2) == (0.4, 0.35, 0.1)


def test_guarantees_flag_any_crossing():
    ok = run("ok", spent=900, expected=1, high=1, budget=1_000, ceiling=950)
    over = run("over", spent=1_100, expected=1, high=1, budget=1_000, ceiling=1_050, margin_violations=2)
    g = guarantees([ok, over], {"over": [step(1, 1_050, 1)]})
    assert (g.over_budget, g.steps_over_budget, g.over_ceiling, g.margin_violations) == \
        (["over"], ["over"], ["over"], 2)


def test_pauses_split_cold_start_from_calibrated():
    cold = run("cold", spent=5_000, expected=4_000, high=50_000, fallback=True)
    paused = run("p", spent=5_000, expected=4_000, high=6_000, budget=10_000)
    steps = {"p": [step(1, 2_000, 12_000)]}
    assert [(p.variant, p.at, p.spent_at_pause) for p in pauses([cold, paused], steps)] == [("p", "step 1", 2_000)]
    assert cold_start_pauses([cold, paused]) == (1, 1)


def test_planning_failures_have_no_prediction_and_are_skipped():
    failed = dict(run("pf", 2_804, None, None, outcome="planning_failed", clean=False),
                  high_is_fallback=None, ceiling=None)
    stopped = run("hc", 16_309, 16_000, 18_000, outcome="stopped_hard_cap", clean=False)
    assert calibrated([failed]) == [] and cold_start_pauses([failed]) == (0, 0)
    assert pauses([failed], {}) == []
    assert guarantees([failed, stopped], {}).hard_cap_stops == ["hc"]
    text = render([failed, stopped, BLOWUP], BLOWUP_STEPS, {}, "now")
    assert "pf" in text and "hc" in text


def test_replan_answers_are_flagged():
    assert unusable_answers([run("x", 1, 1, 1, answer=" replan "), run("y", 1, 1, 1)]) == ["x"]


def test_render_has_every_section():
    text = render([BLOWUP, run("fits", spent=3_000, expected=3_000, high=3_300)], BLOWUP_STEPS, {}, "now")
    for heading in ("## 3. Guarantees", "## 1. How accurate", "## 2. Does High", "## 4. Pauses", "## 5. Firewall"):
        assert heading in text


def test_script_reads_the_database_without_changing_it(tmp_path):
    db = tmp_path / "atf.db"
    reg = Registry(db)
    reg.start_run("blow", "t", 20_000, 5_000, 6_000, 50_000)
    reg.log_step("blow", 1, "a", 0, 1_000, 1_000, 2_000, 6_500, "continue")
    reg.close()
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps(BLOWUP) + "\n")
    before = db.read_bytes()
    spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runs, steps, since = mod.load(db, ledger)
    assert db.read_bytes() == before
    assert [s["spent_after"] for s in steps["blow"]] == [2_000] and since == {"t": 0.0}


def test_before_after_compares_the_two_windows():
    from atf.evaluation import before_after
    old = [run(f"o{i}", spent=500, expected=1_000, high=600, ts=50 + i) for i in range(5)]
    new = [run(f"n{i}", spent=1_000, expected=1_000, high=2_000, ts=150 + i) for i in range(5)]
    ancient = [run("a", spent=9_999, expected=1, high=1, ts=10)]
    ba = before_after(ancient + old + new, {}, {"t": 100}, {"t": 40})
    before, after = ba["t"]
    assert (before.runs, before.ratio_median, before.abs_error_median) == (5, 0.5, 1.0)
    assert (after.runs, after.ratio_median, after.width_median) == (5, 1.0, 2.0)
    assert before.false_alarms[1.5] == 0 and after.false_alarms[1.5] == 5   # High 600 < 750; 2,000 > 1,500
    assert before_after(old + new, {}, {"t": 100}, {}) == {}                 # no earlier reset
    assert before_after(old[:4] + new, {}, {"t": 100}, {"t": 40}) == {}      # too few runs before
    text = render(old + new, {}, {"t": 100}, "now", [], {"t": 40})
    assert "## Before and after" in text and "| t | before | 5 | 0.50 |" in text
