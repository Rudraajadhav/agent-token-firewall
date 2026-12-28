"""Agent Token Firewall dashboard (Phase 4; redesigned 2026-12-02).

    .venv/bin/streamlit run dashboard/app.py

Simulated mode replays scripted scenarios offline on a session copy of
atf_demo.db. Live mode makes single Groq runs, predicting from a session
copy of atf.db. Results reads the evaluation from runs/*.jsonl and atf.db
(read-only). Nothing here ever writes to atf_demo.db or atf.db.
"""
from __future__ import annotations

import json
import re
import tempfile
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from atf.dashboard import data, ui
from atf.dashboard.charts import has_clipped, spend_chart
from atf.dashboard.runner import PREPARE_RUNS, live_work, offline_work, prepare_demo_data, start
from atf.dashboard.scenarios import BY_KEY, SCENARIOS, TASK_TYPE
from atf.dashboard.state import OUTCOME_TEXT, View, headline, option_label
from atf.groq_setup import KEYS_URL, check_online, find_key, key_problem, seed_cache
from atf.ratelimit import DEFAULT_DAILY_REQUESTS, RateLimiter

ROOT = data.ROOT
LIVE_TASK_TYPES = ["file_qa", "web_fact", "web_calc", "direct"]
LIVE_QUOTA_STATE = ROOT / "runs" / "dashboard_quota.json"
TYPE_NAMES = {"file_qa": "Questions about a file", "web_fact": "Look up a fact on the web",
              "web_calc": "Look up numbers, then calculate", "direct": "Answer without tools"}
OUTCOMES = {"completed": "Finished", "stopped": "Stopped", "stopped_hard_cap": "Stopped by the hard cap",
            "planning_failed": "Planning failed"}
METRICS = {"llm_output_tokens": "Reply size (tokens)", "tool_output_tokens": "Tool output size (tokens)",
           "calls_per_step": "Model calls per step", "tool_calls_per_step": "Tool calls per step"}
NUMBER = st.column_config.NumberColumn(format="localized", width=95)
STATUS = {"pending": "waiting", "running": "running…", "done": "done"}

ss = st.session_state


def on_phone() -> bool:
    return "Mobi" in (st.context.headers.get("User-Agent") or "")


st.set_page_config(page_title="Token Firewall", page_icon=":material/shield:", layout="wide")


# ---- session -------------------------------------------------------------------
def session_dir() -> Path:
    if "dir" not in ss:
        ss.dir = Path(tempfile.mkdtemp(prefix="atf-dashboard-"))
    return ss.dir


def session_db(mode: str) -> Path:
    key = f"db_{mode}"
    if key not in ss:
        ss[key] = data.snapshot(data.DEMO_DB if mode == "sim" else data.TEAM_DB, session_dir())
    return ss[key]


def theme() -> str:
    try:
        return st.context.theme.type or "light"
    except Exception:
        return "light"


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def fmt(n: float | None) -> str:
    if n is None or n != n:          # None or NaN (pandas turns None into NaN)
        return "–"
    return f"{int(n):,}"


def plain(s: str) -> str:
    """Model text for st.markdown: `$` stays a dollar sign (Streamlit would read
    "$5 and $10" as maths) and images are not fetched. Code is left alone."""
    parts = re.split(r"(```.*?```|`[^`\n]*`)", s, flags=re.S)
    return "".join(p if i % 2 else p.replace("$", "\\$").replace("![", "[")
                   for i, p in enumerate(parts))


def kind_name(task_type: str) -> str:
    base = task_type.removeprefix("warmup:")
    name = TYPE_NAMES.get(base, base)
    return f"{name} (warm-up)" if base != task_type else name


def show_run() -> None:
    ss.section = "Run"


html(ui.style(theme()))

# ---- sidebar ---------------------------------------------------------------------
with st.sidebar:
    html('<div class="atf-brand">Token Firewall</div>')
    running = bool(ss.get("handle") and ss.handle.running)
    mode_label = st.radio("Mode", ["Simulated", "Live (Groq)"], horizontal=True, disabled=running,
                          help="Simulated runs use a scripted fake model and cost nothing. Live "
                               "runs call the real model on Groq.")
    mode = "sim" if mode_label == "Simulated" else "live"
    db = session_db(mode)

    if mode == "sim":
        key = st.selectbox("Scenario", [s.key for s in SCENARIOS],
                           format_func=lambda k: BY_KEY[k].title, disabled=running)
        sc = BY_KEY[key]
        st.caption(sc.description)
        if sc.hint:
            st.caption(sc.hint)
        budget = st.number_input("Budget (tokens)", min_value=500, step=500, value=sc.budget,
                                 disabled=running)
        task, task_type = sc.task, TASK_TYPE
        can_run = True
    else:
        saved = find_key(ROOT / ".env")
        saved = None if key_problem(saved) else saved
        typed = st.text_input("Your Groq key", type="password", disabled=running,
                              placeholder="Using the key in .env" if saved else "gsk_…",
                              help="Kept in memory for this browser session only: never saved, "
                                   "logged or shown.").strip()
        api_key = typed or saved
        problem = key_problem(api_key)
        if problem and typed:
            st.error(problem)
        elif problem:
            st.info(f"Live runs need a free Groq key. [Create one]({KEYS_URL}) and paste it above.")
        elif st.button("Test the key", disabled=running, width="stretch",
                       help="Asks Groq for its model list. Spends no tokens."):
            failure = check_online(api_key)
            (st.error if failure else st.success)(failure or "The key works.")
        st.caption("Groq's free plan allows about 100 requests a day and 10 a minute. A run uses "
                   "about 3–10 and may pause for up to a minute to stay inside that.")
        task_type = st.selectbox("Kind of task", LIVE_TASK_TYPES, format_func=TYPE_NAMES.get,
                                 disabled=running,
                                 help="Picks which history the firewall predicts from.")
        suite = json.loads((ROOT / "tasks" / "suite.json").read_text(encoding="utf-8"))
        examples = [v["task"] for v in suite["types"][task_type]["variants"][:20]]
        task = st.text_area("Task", value=examples[0], height=90, disabled=running)
        budget = st.number_input("Budget (tokens)", min_value=1_000, step=1_000,
                                 value=suite["types"][task_type]["budget"],
                                 disabled=running)
        limiter = RateLimiter(daily_requests=DEFAULT_DAILY_REQUESTS,
                              # A typed key has its own quota, so its count is kept apart.
                              state_path=session_dir() / f"quota-{hash(typed)}.json" if typed
                              else LIVE_QUOTA_STATE)
        st.caption(f"Used by the dashboard in the last 24 hours: {limiter.requests_today()} of "
                   f"{DEFAULT_DAILY_REQUESTS} requests, {limiter.tokens_last_24h():,} tokens.")
        can_run = not problem and bool(task.strip())
        if not task.strip():
            st.caption("Write a task to run.")

    if st.button("Run", type="primary", disabled=running or not can_run, width="stretch",
                 icon=":material/play_arrow:", on_click=show_run):
        if mode == "sim":
            work = offline_work(db, sc, session_dir() / "s_cache_sim.json", budget=int(budget))
        else:
            work = live_work(db, task, task_type, int(budget), limiter,
                             seed_cache(ROOT / "atf_s_cache.json"), api_key=api_key)
        ss.handle, ss.run_mode, ss.run_task, ss.run_type = start(work), mode, task, task_type
        st.rerun()
    if on_phone() and ss.get("handle"):      # there the sidebar covers the page
        st.info("Your run is on the page behind this menu. Tap **«** above to see it.")
    if running and ss.run_mode == "live":
        if st.button("Stopping…" if ss.handle.cancelling else "Stop this run", width="stretch",
                     disabled=ss.handle.cancelling, icon=":material/stop:",
                     help="Ends the run. A call already sent to Groq still counts."):
            ss.handle.cancel()
            st.rerun()

    if mode == "sim":
        cal = data.calibration_count(db, TASK_TYPE)
        st.divider()
        st.caption(f"History for the simulated tasks: {cal.used} runs"
                   + (f" ({cal.synthetic} made up for the demo)" if cal.synthetic else "")
                   + ". The 9-in-10 figure needs 9"
                   + (", so for now most runs will pause." if cal.used < 9 else "."))
        if st.button(f"Add {PREPARE_RUNS} practice runs", disabled=running, width="stretch",
                     help="Runs the Normal scenario offline so the firewall has history to "
                          "predict from. Only this session's copy changes."):
            with st.spinner("Running the Normal scenario offline…"):
                n = prepare_demo_data(db, session_dir() / "s_cache_sim.json")
            st.toast(f"Added {n} practice runs to this session's copy.")
            st.rerun()
        if st.button("Start over", disabled=running, width="stretch",
                     help="Discard this session's runs and practice data."):
            ss.pop("db_sim", None)
            ss.pop("handle", None)
            st.rerun()
    st.divider()
    original = data.DEMO_DB if mode == "sim" else data.TEAM_DB
    if original.exists():
        source = "atf_demo.db" if mode == "sim" else "atf.db"
        st.caption(f"Predictions come from a private copy of `{source}`; the original is never "
                   "changed.")
    else:
        st.caption(f"`{original.name}` was not found, so this session starts with no history"
                   + (" (add practice runs)." if mode == "sim" else "."))


# ---- header ---------------------------------------------------------------------
html('<div class="atf-tagline">Guards an AI agent\'s token budget. It predicts what a run will cost '
     'before it starts, re-checks after every step, and never lets a run cross its budget.</div>')
with st.expander("How it works", icon=":material/help:"):
    html(ui.HOW_IT_WORKS)
    st.caption("Simulated scenarios use a scripted fake model, so nothing is spent and they can "
               "show rare situations on demand. Live runs use the real model "
               "(openai/gpt-oss-20b on Groq).")

if mode == "sim":
    st.info("**Simulated scenario.** A scripted fake model and fake tools: no API calls, nothing "
            "spent. Predictions come from a private copy of `atf_demo.db`.", icon=":material/science:")
else:
    st.success("**Live mode.** Real runs on Groq, predicted from a read-only copy of `atf.db`.",
               icon=":material/bolt:")

section = st.segmented_control("View", ["Run", "Results", "History", "Registry"], default="Run",
                               key="section", label_visibility="collapsed") or "Run"


def confidence_note(view: View, run_db: Path, task_type: str) -> str:
    n = view.numbers
    cal = data.calibration_count(run_db, task_type)
    if n.high_is_fallback:
        parts = [f"Only {cal.used} earlier runs of this kind (9 needed), so the 9-in-10 figure "
                 "falls back to the worst case."]
    else:
        synth = f", {cal.synthetic} of them made up for the demo" if cal.synthetic else ""
        parts = [f"The 9-in-10 figure is based on {cal.used} earlier runs of this kind{synth}."]
    tools = [t for t in n.low_confidence_tools if t != "__final__"]
    if tools:
        parts.append("Little history yet for " + ", ".join(f"`{t}`" for t in tools) + ".")
    return " ".join(parts)


def render_top(view: View) -> None:
    final = view.final_numbers()
    n = final or view.numbers
    stop = view.outcome == "stopped_hard_cap" or view.error
    html(f'<div class="atf-headline{" stop" if stop else ""}">{headline(view)}</div>')
    html(ui.meter(n))
    html(ui.figures(n, "Actual" if final else "Spent"))


def render_pause(view: View, run_db: Path, task_type: str) -> None:
    r = view.pause
    with st.container(border=True):
        st.markdown("#### :material/pause_circle: Paused before spending more")
        why = r.reason.strip() or ("The prediction made before the run is above the budget."
                                   if len(view.checkpoints) <= 1
                                   else "The projected total is now above the budget.")
        st.markdown(f"**Why:** {plain(why)}")
        st.caption(confidence_note(view, run_db, task_type))
        st.markdown("**What next?** Cheaper tiers drop optional steps or shorten replies, so the "
                    "answer may be less complete.")
        for i, opt in enumerate(o for o in r.options if o.kind != "raise_budget"):
            cost = f" — worst case {opt.worst_case_total:,} tokens" if opt.worst_case_total else ""
            label = f"{option_label(opt)}{cost}"
            if opt.kind == "continue":     # the plan's worst case can't happen under this budget
                label = f"Continue as planned — still never more than {r.budget:,} tokens"
            if st.button(label, key=f"opt-{len(view.choices)}-{i}",
                         width="stretch", type="primary" if opt.kind == "continue" else "secondary"):
                ss.handle.answer(opt)
                st.rerun()
        raise_opt = next(o for o in r.options if o.kind == "raise_budget")
        with st.form(f"raise-{len(view.choices)}", border=False):
            c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
            new_budget = c1.number_input("New budget", min_value=r.budget + 1, step=500,
                                         value=max(r.budget + 1, raise_opt.suggested_budget or 0))
            if c2.form_submit_button("Raise the budget", width="stretch"):
                ss.handle.answer(raise_opt, int(new_budget))
                st.rerun()
        st.caption(f"The suggested budget is the 9-in-10 figure ({r.high_total:,}); the hard cap "
                   f"can still stop the run. The worst case ({r.ceiling_total:,}) always fits.")


def render_plan(view: View) -> None:
    if not view.steps:
        st.caption("No tools needed: the agent answers directly with one call."
                   if view.numbers else "Waiting for the plan…")
        return
    rows = [{"Step": r.step_id, "Tool": r.tool, "What it does": r.description,
             "Status": STATUS.get(r.status, r.status), "Predicted": r.predicted,
             "Actual": r.actual,
             "Notes": ", ".join((["little history"] if r.low_confidence else []) + r.notes)}
            for r in view.steps]
    df = pd.DataFrame(rows)
    for col in ("Predicted", "Actual"):     # "–" rather than Streamlit's grey "None"
        df[col] = df[col].map(fmt)
    st.dataframe(df, hide_index=True, width="stretch")


def render_result(view: View) -> None:
    if view.answer:
        st.markdown("#### Answer")
        st.markdown(plain(view.answer))
    elif view.outcome and view.outcome != "completed":
        st.caption(OUTCOME_TEXT.get(view.outcome, view.outcome) + ". No answer was written.")


@st.fragment(run_every=1.0)
def watch_run():
    """On the other pages: say a run is going, and refresh when it needs the user."""
    h = ss.handle
    h.poll()
    if h.done.is_set() or h.awaiting_answer:
        st.rerun()
    st.caption(":material/hourglass_top: A run is in progress. See **Run**.")


if section != "Run" and ss.get("handle") and ss.handle.running:
    ss.handle.poll()
    if ss.handle.awaiting_answer:
        st.warning("The run is paused and waiting for your choice. Open **Run** to answer.")
    else:
        watch_run()

if section == "Run":
    handle = ss.get("handle")
    where = "the sidebar (**»**, top left)" if on_phone() else "the sidebar"
    if handle is None and mode == "live":
        html('<div class="atf-big">Pick a kind of task and press Run.</div>')
        st.markdown(f"The controls are in {where}. The real model plans the task, and the firewall predicts its cost from real "
                    "earlier runs. No key? **Simulated** mode shows everything without one.")
    elif handle is None:
        html('<div class="atf-big">Pick a scenario and press Run.</div>')
        first = ("" if data.calibration_count(db, TASK_TYPE).used >= 9 else
                 f"First press **Add {PREPARE_RUNS} practice runs**: with no history the firewall "
                 "plays safe and pauses almost every run. ")
        st.markdown(f"The controls are in {where}. {first}Start with **Normal run**, then try "
                    "**Fan-out** or **Hard cap** to see the firewall step in, or **Model glitches** "
                    "for two habits of the real model.")
    else:
        run_db, run_type = session_db(ss.run_mode), ss.run_type
        if ss.run_mode != mode:
            st.caption("Showing the last run from the other mode.")
        html(f'<div class="atf-task">Task: {escape(ss.run_task)}</div>')

        handle.poll()
        # Poll only while the run is moving: during a pause nothing changes until
        # the user answers (and polling would reset the inputs being edited).
        polling = handle.running and not handle.awaiting_answer

        @st.fragment(run_every=0.5 if polling else None)
        def live_panel():
            h = ss.handle
            h.poll()
            view = h.view()
            if polling and h.awaiting_answer:
                st.rerun()   # paused: re-render once without polling
            if view.error:
                st.error(f"The run failed: {view.error}")
            if view.problem:
                st.error(view.problem)
            if view.waiting and not h.done.is_set():
                st.info(f"Waiting about {view.waiting} seconds for Groq's per-minute limit. "
                        "The run continues by itself.", icon=":material/hourglass_top:")
            if view.numbers is None:
                if not view.error:
                    html(f'<div class="atf-headline">{headline(view)}</div>')
            else:
                render_top(view)
                if view.pause is None:
                    st.caption(confidence_note(view, run_db, run_type))
                else:
                    render_pause(view, run_db, run_type)
                render_result(view)
                st.markdown("#### The plan")
                render_plan(view)
                st.markdown("#### What happened")
                html(ui.story(view.story))
                st.markdown("#### Spend, call by call")
                st.altair_chart(spend_chart(view, theme()), width="stretch")
                st.caption("The solid line is what has been spent. The dashed line is the projected "
                           "total (spent so far plus the 9-in-10 figure for the steps left), "
                           "recomputed after every step."
                           + (" Triangles are off the top of the scale; hover for the value."
                              if has_clipped(view) else ""))
                with st.expander(f"Every call to the model ({len(view.calls)})"):
                    st.dataframe(pd.DataFrame(view.calls), hide_index=True, width="stretch")
                    st.caption("est_input is the input size the hard cap checked; real_input is "
                               "what the provider reported. A rejected call has no usage, so it "
                               "counts at est_input + max_output.")
            if h.done.is_set() and not ss.get("finished_seen") == id(h):
                ss.finished_seen = id(h)
                st.rerun()   # refresh the sidebar (buttons re-enabled)

        live_panel()

elif section == "Results":
    res = data.results()
    if res is None:
        st.caption("No evaluation data: `atf.db` or `runs/ledger.jsonl` is missing.")
    else:
        g = res.guarantees
        crossed = f"{len(g.over_budget)} crossed their budget" if g.over_budget else "no run crossed its budget"
        html(f'<div class="atf-big">In {g.runs} real runs, {crossed}.</div>')
        html(f'<div class="atf-sub">Measured on the real model (openai/gpt-oss-20b on Groq) between '
             f'October and December 2026. The hard cap stepped in {len(g.hard_cap_stops)} times, '
             f'stopping each run before its next call could cross the budget.</div>')
        c = st.columns(4)
        c[0].metric("Runs over budget", f"{len(g.over_budget)} of {g.runs}")
        c[1].metric("Runs over the worst case", f"{len(g.over_ceiling)} of {g.clean_runs}",
                    help="Clean runs (finished normally) that spent more than the Ceiling "
                         "predicted at the plan.")
        c[2].metric("Input underestimates", g.margin_violations,
                    help="Calls whose real input was larger than the size the hard cap checked.")
        c[3].metric("Hard-cap stops", len(g.hard_cap_stops),
                    help=", ".join(g.hard_cap_stops) or None)

        st.markdown("#### How close are the predictions?")
        cov = {x.task_type: x for x in res.coverage}
        rows = []
        for a in res.accuracy:
            x = cov.get(a.task_type)
            rows.append({"Kind of task": TYPE_NAMES.get(a.task_type, a.task_type), "Runs": a.n,
                         "Actual ÷ typical (median)": f"{a.ratio_median:.2f}",
                         "Typical error": f"{a.abs_error_median:.0%}",
                         "Stayed under the 9-in-10 figure":
                             f"{x.covered} of {x.n}" if x else "not calibrated yet"})
        for t, (done, target) in res.recalibrating.items():
            rows.append({"Kind of task": TYPE_NAMES.get(t, t), "Runs": done,
                         "Actual ÷ typical (median)": "–", "Typical error": "–",
                         "Stayed under the 9-in-10 figure":
                             f"re-calibrating: {done} of {target} runs done"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("1.00 means the typical prediction was exact. The 9-in-10 figure should cover "
                   "about 90% of runs; more is safe but warns more often.")

        if res.runaways:
            st.markdown("#### Runaway runs, on purpose")
            names = {"oversized": "A file far too big", "fanout": "Too many searches",
                     "tight": "A budget too tight"}
            st.dataframe(pd.DataFrame([{
                "Situation": names.get(r.scenario, r.scenario), "Budget": f"{r.budget:,}",
                "Runs": r.runs, "Warned before the budget": f"{r.warned} of {r.runs}",
                "Warned at the plan": r.warned_at_plan,
                "Over budget": r.over_budget} for r in res.runaways]),
                hide_index=True, width="stretch")
            st.caption("Each run was told to continue at every pause, so only the hard cap could "
                       "stop it.")

        st.markdown("#### Compared with a simple cutoff")
        short = [r for r in res.replay if r.level < 1]
        if short:
            st.dataframe(pd.DataFrame([{
                "Budget vs. what the run needed": f"{r.level:.0%}",
                "Runs": r.runs,
                "Simple cutoff went over by": f"{r.reactive_overshoot_median:,.0f} (median), "
                                              f"{r.reactive_overshoot_max:,} (worst)",
                "Firewall warned first": f"{r.firewall_warned} of {r.runs}",
                "Firewall went over": 0} for r in short]), hide_index=True, width="stretch")
            st.caption("A cutoff that stops a run only after the spend passes the budget always "
                       "overshoots by the last call. The firewall checks before each call. "
                       "Replayed from the logged steps of real runs.")

        st.markdown("#### The latest fixes")
        st.markdown(
            f"- **Repaired model glitches:** {res.tool_repairs} tool calls and {res.plan_repairs} "
            "plans so far. The model sometimes sends a malformed reply that the provider rejects; "
            "the firewall now repairs it and still counts the rejected call at its worst case.\n"
            f"- **Re-reads skipped:** {res.repeat_reads}. When the model asks for a file it has "
            "already read, it gets a short note instead of a second copy.\n"
            f"- Both started on {data.FIX_DATE}. The full report is `docs/evaluation.md`; the "
            "summary page is `docs/results.html`.")

elif section == "History":
    runs = data.run_history(db)
    if not runs:
        st.caption("No runs in this session yet. Press Run in the sidebar.")
    else:
        tz = st.context.timezone or "UTC"        # the visitor's clock, not the server's
        when = pd.to_datetime([r["started_at"] for r in runs], unit="s", utc=True).tz_convert(tz)
        started = [t.strftime("%Y-%m-%d %H:%M") for t in when]
        st.dataframe(pd.DataFrame([{
            "Started": t, "Kind of task": kind_name(r["task_type"]),
            "Data": r["data"], "Outcome": OUTCOMES.get(r["outcome"], r["outcome"] or "Not finished"),
            "Budget": r["budget"], "Typical": r["expected"], "9 in 10": r["high"],
            "Worst case": r["ceiling"], "Actual": fmt(r["actual"]), "Run": r["run_id"]}
            for t, r in zip(started, runs)]), hide_index=True, width="stretch",
            column_config={"Started": st.column_config.TextColumn(width=140),
                           **{c: NUMBER for c in ("Budget", "Typical", "9 in 10", "Worst case")}})
        st.caption("*Data* marks runs made up by this dashboard: *prepared* (practice runs) or "
                   "*scenario* (simulated runs). Everything else is a real run.")
        names = {r["run_id"]: f"{t} · {kind_name(r['task_type'])} · {r['run_id']}"
                 for t, r in zip(started, runs)}
        pick = st.selectbox("Steps of run", list(names), format_func=names.get)
        steps = data.step_history(db, pick)
        if steps:
            st.dataframe(pd.DataFrame([{
                "Step": s["step_id"], "Tool": s["tool"], "Tier": s["tier"],
                "Predicted": s["predicted_tokens"], "Actual": s["actual_tokens"],
                "Spent so far": s["spent_after"], "Projected total": s["projected_total"],
                "Decision": s["decision"]} for s in steps]), hide_index=True, width="stretch",
                column_config={c: NUMBER for c in ("Predicted", "Actual", "Spent so far", "Projected total")})
        else:
            st.caption("No steps logged for this run.")

else:
    st.dataframe(pd.DataFrame([{
        "Tool": "final answer" if c["tool"] == "__final__" else c["tool"],
        "What was measured": METRICS.get(c["metric"], c["metric"]),
        "Samples": c["samples"], "Made up": c["synthetic"]}
        for c in data.sample_counts(db)]), hide_index=True, width="stretch")
    st.caption("What the firewall has measured, per tool, and how many samples it keeps. *Made up* "
               "counts samples from simulated and practice runs. Predictions use the 50 most recent "
               "of each.")
