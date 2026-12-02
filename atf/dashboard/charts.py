"""Altair charts for the dashboard (pure functions of the View).

Palette: the dashboard's spend (teal) and High (amber), matching atf/dashboard/ui.py,
with separate light and dark steps. Text never wears a series color; the budget is drawn
in primary ink. One y-axis (tokens) per chart.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

from .state import View

PALETTE = {
    "light": {"spent": "#0E7C7B", "high": "#B7791F", "ink": "#15202B", "ink2": "#4A5868",
              "muted": "#8494A6", "grid": "#D5DDE5", "surface": "#FFFFFF", "track": "#DCE3EA"},
    "dark": {"spent": "#2FB5AF", "high": "#E3A43F", "ink": "#E7EEF5", "ink2": "#A9B6C4",
             "muted": "#6F7F90", "grid": "#2A3744", "surface": "#151E27", "track": "#22303D"},
}
SPENT, PROJECTED = "Spent so far", "Projected total"


def _p(mode: str) -> dict[str, str]:
    return PALETTE["dark" if mode == "dark" else "light"]


def gauge_top(n) -> float:
    """End of the gauge's scale. The Ceiling is left off when it is far
    larger, so the other markers stay readable."""
    return max(n.budget, n.high, n.expected, n.spent) * 1.1


def gauge(view: View, mode: str = "light", numbers=None) -> alt.LayerChart:
    """Bullet gauge: Spent as a bar on a track, with markers for Expected,
    High, Budget and Ceiling. Identity comes from the legend (labels on the
    marks collide when values are close); exact values are in the tiles
    above and the tooltips."""
    n, p = numbers or view.numbers, _p(mode)
    top = gauge_top(n)
    what = ["Spent", "Expected", "High", "Budget"]
    colors = [p["spent"], p["ink2"], p["high"], p["ink"]]
    rows = [{"what": "Spent", "tokens": n.spent}, {"what": "Expected", "tokens": n.expected},
            {"what": "High", "tokens": n.high}, {"what": "Budget", "tokens": n.budget}]
    if n.ceiling <= top:
        what.append("Ceiling")
        colors.append(p["muted"])
        rows.append({"what": "Ceiling", "tokens": n.ceiling})
    df = pd.DataFrame(rows)
    x = alt.X("tokens:Q", scale=alt.Scale(domain=[0, top], nice=False),
              axis=alt.Axis(format=",d", title=None, grid=False, tickCount=5))
    color = alt.Color("what:N", scale=alt.Scale(domain=what, range=colors),
                      legend=alt.Legend(orient="bottom", title=None, symbolType="square",
                                        symbolSize=90, symbolStrokeWidth=0))
    tip = [alt.Tooltip("what:N", title=""), alt.Tooltip("tokens:Q", format=",d")]
    track = alt.Chart(pd.DataFrame([{"tokens": top}])).mark_bar(
        height=14, color=p["track"], opacity=0.35, cornerRadiusEnd=4).encode(x=x)
    spent = alt.Chart(df[df.what == "Spent"]).mark_bar(height=14, cornerRadiusEnd=4).encode(
        x=x, color=color, tooltip=tip)
    ticks = alt.Chart(df[df.what != "Spent"]).mark_tick(thickness=3, size=30).encode(
        x=x, color=color, tooltip=tip)
    return (track + spent + ticks).properties(height=100)


def _spend_top(view: View) -> float:
    budget = view.budget or (view.numbers.budget if view.numbers else 0)
    return max([budget, *(p["spent"] for p in view.spend)]) * 1.6


def has_clipped(view: View) -> bool:
    """True if some projected total is drawn as an off-scale triangle."""
    top = _spend_top(view)
    return any(c["high"] > top for c in view.checkpoints)


def spend_chart(view: View, mode: str = "light") -> alt.LayerChart:
    """Cumulative spend per LLM call, the projected total at each checkpoint,
    and the budget. Projections far above the budget are clipped to the top
    of the scale (shown as triangles; the tooltip has the real value)."""
    p = _p(mode)
    budget = view.budget or (view.numbers.budget if view.numbers else 0)
    spend = pd.DataFrame([{"call": 0, "spent": 0, "label": "start"}] + view.spend)
    top = _spend_top(view)
    proj = pd.DataFrame([{"call": c["call"], "value": c["high"], "label": c["label"],
                          # clipped markers sit just inside the top edge so they stay whole
                          "shown": min(c["high"], top * 0.96), "clipped": c["high"] > top}
                         for c in view.checkpoints])
    x = alt.X("call:Q", title="LLM call", axis=alt.Axis(tickMinStep=1, format="d"),
              scale=alt.Scale(domain=[0, max(1, len(view.spend))]))
    y_scale = alt.Scale(domain=[0, top], nice=False)
    series = alt.Scale(domain=[SPENT, PROJECTED], range=[p["spent"], p["high"]])
    spent_line = alt.Chart(spend.assign(series=SPENT)).mark_line(
        interpolate="step-after", strokeWidth=2, strokeCap="round").encode(
        x=x, y=alt.Y("spent:Q", title="Tokens", scale=y_scale, axis=alt.Axis(format=",d")),
        color=alt.Color("series:N", scale=series, legend=alt.Legend(orient="top", title=None)))
    spent_pts = alt.Chart(spend.iloc[1:].assign(series=SPENT)).mark_circle(
        size=70, opacity=1, stroke=p["surface"], strokeWidth=2).encode(
        x=x, y=alt.Y("spent:Q", scale=y_scale), color=alt.Color("series:N", scale=series),
        tooltip=[alt.Tooltip("call:Q", title="LLM call"), alt.Tooltip("label:N", title="for"),
                 alt.Tooltip("spent:Q", title="spent so far", format=",d")])
    layers = [spent_line, spent_pts]
    if not proj.empty:
        tip = [alt.Tooltip("label:N", title="checkpoint"),
               alt.Tooltip("value:Q", title="projected total", format=",d")]
        layers.append(alt.Chart(proj.assign(series=PROJECTED)).mark_line(
            strokeWidth=2, strokeDash=[4, 3]).encode(
            x=x, y=alt.Y("shown:Q", scale=y_scale), color=alt.Color("series:N", scale=series)))
        layers.append(alt.Chart(proj.assign(series=PROJECTED)).mark_point(
            filled=True, stroke=p["surface"], strokeWidth=2, opacity=1).encode(
            x=x, y=alt.Y("shown:Q", scale=y_scale), color=alt.Color("series:N", scale=series),
            size=alt.Size("clipped:N", scale=alt.Scale(domain=[False, True], range=[90, 200]),
                          legend=None),
            shape=alt.Shape("clipped:N", scale=alt.Scale(domain=[False, True],
                                                         range=["circle", "triangle-up"]),
                            legend=None),
            tooltip=tip))
    rule = pd.DataFrame([{"budget": budget, "text": f"Budget {budget:,}"}])
    layers.append(alt.Chart(rule).mark_rule(color=p["ink"], strokeWidth=1).encode(
        y=alt.Y("budget:Q", scale=y_scale)))
    layers.append(alt.Chart(rule).mark_text(align="left", dx=4, dy=-7, fontSize=11,
                                            color=p["ink2"]).encode(
        y=alt.Y("budget:Q", scale=y_scale), x=alt.value(0), text="text:N"))
    return alt.layer(*layers).properties(height=280)
