"""Agent Token Firewall dashboard (Phase 4).

    .venv/bin/streamlit run dashboard/app.py

Simulated mode replays scripted scenarios offline on a session copy of
atf_demo.db. Live mode makes single Groq runs, predicting from a session
copy of atf.db. Neither ever writes to atf_demo.db or atf.db.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from atf.dashboard import data
from atf.dashboard.charts import gauge, gauge_top, has_clipped, spend_chart
from atf.dashboard.runner import PREPARE_RUNS, live_work, offline_work, prepare_demo_data, start
from atf.dashboard.scenarios import BY_KEY, SCENARIOS, TASK_TYPE
from atf.dashboard.state import OUTCOME_TEXT, View, build_view, option_label, outcome_caption
from atf.ratelimit import RateLimiter

ROOT = data.ROOT
LIVE_TASK_TYPES = ["file_qa", "web_fact", "web_calc", "direct"]
LIVE_DAILY_REQUESTS = 150          # the dashboard's own share of Groq's 1,000/day
LIVE_QUOTA_STATE = ROOT / "runs" / "dashboard_quota.json"
SIM_LABEL = ("**Simulated scenario.** A scripted fake model and fake tools, no API calls. "
             "Predictions come from a session copy of `atf_demo.db`; nothing is written back.")

st.set_page_config(page_title="Token Firewall", layout="wide")
ss = st.session_state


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


def fmt(n: float | None) -> str:
    if n is None or n != n:          # None or NaN (pandas turns None into NaN)
        return "–"
    return f"{int(n):,}"


def compact(n: int) -> str:
    """Stat-tile figure: exact below 10,000, then 12.9K / 4.2M (exact values are
    in the tooltip and on the pause screen)."""
    if n < 10_000:
        return f"{n:,}"
    return f"{n / 1_000:.1f}K" if n < 1_000_000 else f"{n / 1_000_000:.1f}M"


# ---- sidebar ---------------------------------------------------------------------
with st.sidebar:
    st.header("Token Firewall")
    mode_label = st.radio("Mode", ["Simulated", "Live (Groq)"], horizontal=True,
                          disabled=bool(ss.get("handle") and ss.handle.running))
    mode = "sim" if mode_label == "Simulated" else "live"
    db = session_db(mode)
    running = bool(ss.get("handle") and ss.handle.running)

    if mode == "sim":
        key = st.selectbox("Scenario", [s.key for s in SCENARIOS],
                           format_func=lambda k: BY_KEY[k].title, disabled=running)
        sc = BY_KEY[key]
        st.caption(sc.description)
        if sc.hint:
            st.caption(f"Tip: {sc.hint}")
        budget = st.number_input("Budget (tokens)", min_value=500, step=500, value=sc.budget,
                                 disabled=running)
        task, task_type = sc.task, TASK_TYPE
        can_run = True
    else:
        st.warning("Live mode calls Groq. Its free quota (1,000 requests/day) is **shared with the "
                   "daily batch**; each run uses about 3–10 requests. Single runs only.")
        task_type = st.selectbox("Task type (selects the calibration)", LIVE_TASK_TYPES,
                                 disabled=running)
        suite = json.loads((ROOT / "tasks" / "suite.json").read_text())
        examples = [v["task"] for v in suite["types"][task_type]["variants"][:20]]
        task = st.text_area("Task", value=examples[0], height=90, disabled=running)
        budget = st.number_input("Budget (tokens)", min_value=1_000, step=1_000, value=20_000,
                                 disabled=running)
        limiter = RateLimiter(daily_requests=LIVE_DAILY_REQUESTS, state_path=LIVE_QUOTA_STATE)
        st.caption(f"Dashboard use in the last 24 h: {limiter.requests_today()}/{LIVE_DAILY_REQUESTS} "
                   f"requests, {limiter.tokens_last_24h():,} tokens")
        can_run = st.checkbox("I understand this uses the shared Groq quota", disabled=running)

    if st.button("Run", type="primary", disabled=running or not can_run, width="stretch"):
        if mode == "sim":
            work = offline_work(db, sc, session_dir() / "s_cache_sim.json", budget=int(budget))
        else:
            load_dotenv(ROOT / ".env")
            work = live_work(db, task, task_type, int(budget), limiter, ROOT / "atf_s_cache.json")
        ss.handle, ss.run_mode, ss.run_task, ss.run_type = start(work), mode, task, task_type
        st.rerun()

    if mode == "sim":
        cal = data.calibration_count(db, TASK_TYPE)
        st.divider()
        st.caption(f"Calibration for `{TASK_TYPE}`: {cal.used} runs ({cal.synthetic} synthetic). "
                   "High needs 9.")
        if st.button(f"Prepare demo data ({PREPARE_RUNS} synthetic runs)", disabled=running,
                     width="stretch"):
            with st.spinner("Running the Normal scenario offline…"):
                n = prepare_demo_data(db, session_dir() / "s_cache_sim.json")
            st.toast(f"Added {n} synthetic runs to this session's copy.")
            st.rerun()
        if st.button("Reset session data", disabled=running, width="stretch"):
            ss.pop("db_sim", None)
            ss.pop("handle", None)
            st.rerun()
    st.divider()
    original = data.DEMO_DB if mode == "sim" else data.TEAM_DB
    if original.exists():
        source = "atf_demo.db" if mode == "sim" else "atf.db (read-only snapshot)"
        st.caption(f"Predicting from a session copy of {source}. The original is never written.")
    else:
        st.caption(f"`{original.name}` was not found, so this session started from an empty "
                   "registry" + (" (use Prepare demo data)." if mode == "sim" else "."))


# ---- main ------------------------------------------------------------------------
if mode == "sim":
    st.info(SIM_LABEL, icon=":material/science:")
else:
    st.success("**Live mode.** Real Groq runs, predicted from a read-only snapshot of `atf.db` "
               "(Phase 3 calibration). Results stay in the session copy.",
               icon=":material/bolt:")

# A segmented control, not st.tabs: only the selected view renders (tables in a
# hidden tab are measured at zero width, and hidden views would query for nothing).
section = st.segmented_control("View", ["Run", "History", "Registry"], default="Run",
                               key="section", label_visibility="collapsed") or "Run"


def confidence_note(view: View, run_db: Path, task_type: str) -> str:
    n = view.numbers
    cal = data.calibration_count(run_db, task_type)
    parts = []
    if n.high_is_fallback:
        parts.append(f"High equals the Ceiling: only {cal.used} calibration runs for "
                     f"`{task_type}` (9 needed).")
    else:
        synth = f", {cal.synthetic} of them synthetic" if cal.synthetic else ""
        parts.append(f"High is calibrated on {cal.used} runs of `{task_type}`{synth}.")
    tools = [t for t in n.low_confidence_tools if t != "__final__"]
    if tools:
        parts.append("Low confidence (sparse data) for: " + ", ".join(f"`{t}`" for t in tools) + ".")
    if "__final__" in n.low_confidence_tools:
        parts.append("No data yet on final-answer length; its cap is used.")
    return " ".join(parts)


def render_strip(view: View, run_db: Path, task_type: str) -> None:
    final = view.final_numbers()
    if final is not None:
        render_final_strip(view, final)
        return
    n = view.numbers
    cols = st.columns(5)
    tiles = [("Spent", n.spent, "Exact, from the provider's reported usage."),
             ("Expected", n.expected, "Registry medians (no calibration)."),
             ("High", n.high, "About 90% of similar runs finish at or under this."),
             ("Ceiling", n.ceiling, "Guaranteed upper bound from the enforced caps."),
             ("Budget", n.budget, "The run's token limit.")]
    for col, (label, value, why) in zip(cols, tiles):
        col.metric(label, compact(value), help=f"{value:,} tokens. {why}")
    st.altair_chart(gauge(view, theme()), width="stretch")
    off = f" The Ceiling ({n.ceiling:,}) is off this scale." if n.ceiling > gauge_top(n) else ""
    st.caption(confidence_note(view, run_db, task_type) + off)


def render_final_strip(view: View, n) -> None:
    """Finished run: Actual leads, against the upfront prediction."""
    left, right = st.columns([1, 1.4], vertical_alignment="center")
    left.metric("Actual tokens", f"{n.spent:,}", border=True,
                delta=f"{n.spent - n.high:+,} vs High", delta_color="inverse",
                help="Exact total for the whole run (planning included), from the "
                     "provider's reported usage. Compared with the upfront High.")
    with right:
        st.caption("Upfront prediction")
        tiles = [("Expected", n.expected), ("High", n.high), ("Ceiling", n.ceiling),
                 ("Budget", n.budget)]
        for row in (tiles[:2], tiles[2:]):     # 2 x 2, so values never truncate
            for col, (label, value) in zip(st.columns(2), row):
                col.metric(label, compact(value), help=f"{value:,} tokens.")
    st.altair_chart(gauge(view, theme(), n), width="stretch")
    off = f" The Ceiling ({n.ceiling:,}) is off this scale." if n.ceiling > gauge_top(n) else ""
    st.caption(outcome_caption(view, n) + off)


def render_pause(view: View, run_db: Path, task_type: str) -> None:
    r = view.pause
    with st.container(border=True):
        st.subheader(":material/pause_circle: Paused before spending more")
        st.markdown(f"Spent so far **{r.spent:,}** · Expected **{r.expected_total:,}** · "
                    f"High **{r.high_total:,}** · Ceiling **{r.ceiling_total:,}** · "
                    f"Budget **{r.budget:,}**")
        why = r.reason.strip() or ("The upfront prediction (High) is above the budget."
                                   if not view.spend or len(view.checkpoints) <= 1
                                   else "The projected total (High) is now above the budget.")
        st.markdown(f"**Why:** {why}")
        st.markdown(f"**Confidence:** {confidence_note(view, run_db, task_type)}")
        st.markdown("**Options** (tiers are cheaper, not equally good):")
        for i, opt in enumerate(o for o in r.options if o.kind != "raise_budget"):
            cost = f" — worst case {opt.worst_case_total:,} tokens" if opt.worst_case_total else ""
            if st.button(f"{option_label(opt)}{cost}", key=f"opt-{len(view.choices)}-{i}",
                         width="stretch"):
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
        st.caption(f"The suggestion is High ({r.high_total:,}): about 90% of similar runs finish "
                   f"under it, but the hard cap may still stop this one. The Ceiling "
                   f"({r.ceiling_total:,}) guarantees the run can finish.")


def render_plan(view: View) -> None:
    if not view.steps:
        st.caption("Empty plan: the agent answers directly with one final call."
                   if view.numbers else "Waiting for the plan…")
        return
    rows = [{"Step": r.step_id, "Tool": r.tool, "Description": r.description,
             "Required": "yes" if r.required else "no", "Status": r.status,
             "Predicted": r.predicted, "Actual": r.actual,
             "Data": "sparse" if r.low_confidence else ""} for r in view.steps]
    df = pd.DataFrame(rows)
    for col in ("Predicted", "Actual"):     # "–" rather than Streamlit's grey "None"
        df[col] = df[col].map(fmt)
    st.dataframe(df, hide_index=True, width="stretch")


def render_result(view: View) -> None:
    text = OUTCOME_TEXT.get(view.outcome, view.outcome)
    (st.success if view.outcome == "completed" else st.warning)(f"**{text}.** "
        f"Spent {view.numbers.spent:,} of {view.budget:,} tokens"
        + (f" (upfront: Expected {view.first.expected:,}, High {view.first.high:,}, "
           f"Ceiling {view.first.ceiling:,})." if view.first else "."))
    if view.answer:
        st.markdown("**Answer**")
        st.markdown(view.answer)
    if view.choices:
        st.caption("Choices made: " + " → ".join(view.choices))


if section == "Run":
    handle = ss.get("handle")
    if handle is None:
        st.markdown("Pick a scenario (or a live task) in the sidebar and press **Run**.")
    else:
        run_db, run_type = session_db(ss.run_mode), ss.run_type
        if ss.run_mode == "sim" and mode == "live" or ss.run_mode == "live" and mode == "sim":
            st.caption("Showing the last run from the other mode.")
        st.markdown(f"**Task:** {ss.run_task}")

        handle.poll()
        # Poll only while the run is moving: during a pause nothing changes until
        # the user answers (and polling would reset the inputs being edited).
        polling = handle.running and build_view(handle.events).pause is None

        @st.fragment(run_every=0.5 if polling else None)
        def live_panel():
            h = ss.handle
            h.poll()
            view = build_view(h.events)
            if polling and view.pause is not None:
                st.rerun()   # paused: re-render once without polling
            if view.error:
                st.error(f"The run failed: {view.error}")
            if view.numbers is None:
                st.caption("Planning…" if not view.error else "")
            else:
                render_strip(view, run_db, run_type)
                if view.pause is not None:
                    render_pause(view, run_db, run_type)
                st.markdown("#### Plan")
                render_plan(view)
                st.markdown("#### Spend per LLM call")
                st.altair_chart(spend_chart(view, theme()), width="stretch")
                st.caption("Projected total = spent so far + High for the remaining steps, "
                           "recomputed at the plan, after every step and after every choice."
                           + (" Triangles are off the top of the scale (hover for the value)."
                              if has_clipped(view) else ""))
                with st.expander(f"Call log ({len(view.calls)} calls)"):
                    st.dataframe(pd.DataFrame(view.calls), hide_index=True,
                                 width="stretch")
            if view.outcome:
                render_result(view)
            if h.done.is_set() and not ss.get("finished_seen") == id(h):
                ss.finished_seen = id(h)
                st.rerun()   # refresh the sidebar (buttons re-enabled)

        live_panel()

elif section == "History":
    runs = data.run_history(db)
    if not runs:
        st.caption("No runs in this session's database yet.")
    else:
        df = pd.DataFrame(runs)
        df["started_at"] = pd.to_datetime(df["started_at"], unit="s").dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(df[["started_at", "task_type", "data", "outcome", "budget", "expected", "high",
                         "ceiling", "actual", "run_id"]], hide_index=True, width="stretch")
        st.caption("`data` marks rows added by this dashboard as synthetic: *prepared* (Prepare "
                   "demo data) or *scenario* (simulated runs). Everything else came from real runs.")
        pick = st.selectbox("Steps of run", [r["run_id"] for r in runs])
        steps = data.step_history(db, pick)
        if steps:
            st.dataframe(pd.DataFrame(steps), hide_index=True, width="stretch")
        else:
            st.caption("No steps logged for this run.")

else:
    counts = data.sample_counts(db)
    st.dataframe(pd.DataFrame(counts), hide_index=True, width="stretch")
    st.caption("Samples per tool and metric in this session's database; `synthetic` counts rows "
               "added by simulated runs and Prepare demo data. The estimator uses the most recent "
               "50 per metric.")
