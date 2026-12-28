"""HTML pieces for the dashboard: page style, the budget meter and the figure
row. Pure functions returning strings (no Streamlit), so they can be tested.

The meter is the page's one strong element: spend as a filled bar against the
budget, with the firewall's three predictions marked on the same scale. Its
colours are the legend for the figures below it and for the charts.
"""
from __future__ import annotations

from html import escape

from .state import Numbers

FONT = "Schibsted Grotesk"
FONT_URL = ("https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700"
            "&display=swap")

PALETTE = {
    "light": {"bg": "#F3F5F7", "surface": "#FFFFFF", "sunk": "#E7ECF1", "ink": "#15202B",
              "ink2": "#4A5868", "muted": "#8494A6", "line": "#D5DDE5", "spent": "#0E7C7B",
              "high": "#B7791F", "expected": "#4A5868", "ceiling": "#8494A6",
              "danger": "#B42318", "track": "#DCE3EA"},
    "dark": {"bg": "#0E141B", "surface": "#151E27", "sunk": "#1C2733", "ink": "#E7EEF5",
             "ink2": "#A9B6C4", "muted": "#6F7F90", "line": "#2A3744", "spent": "#2FB5AF",
             "high": "#E3A43F", "expected": "#A9B6C4", "ceiling": "#6F7F90",
             "danger": "#F0705F", "track": "#22303D"},
}

# Plain names first; the firewall's own terms second (they appear in the docs).
FIGURES = [
    ("spent", "Spent", "tokens used so far, exactly as the provider reported"),
    ("expected", "Typical cost", "Expected: what a run like this usually costs"),
    ("high", "9 in 10 runs stay under", "High: the firewall's calibrated upper estimate"),
    ("ceiling", "Worst case", "Ceiling: the most the run can cost under its caps"),
    ("budget", "Budget", "the hard limit; no run ever crosses it"),
]


def palette(mode: str) -> dict[str, str]:
    return PALETTE["dark" if mode == "dark" else "light"]


def style(mode: str) -> str:
    p = palette(mode)
    vars_ = "".join(f"--atf-{k}:{v};" for k, v in p.items())
    return f"""<style>
@import url('{FONT_URL}');
:root {{ {vars_} }}
[data-testid="stMetricValue"], .atf-num, [data-testid="stDataFrame"] {{ font-variant-numeric: tabular-nums; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}
.atf-brand {{ font-size: 1.05rem; font-weight: 700; letter-spacing: -0.01em; color: var(--atf-ink);
  margin: 0; }}
.atf-tagline {{ color: var(--atf-ink2); font-size: 0.95rem; max-width: 64ch; margin: 0.15rem 0 0.7rem; }}
.atf-task {{ color: var(--atf-ink2); font-size: 0.95rem; margin: 0.25rem 0 0.4rem; max-width: 72ch; }}
.atf-headline {{ font-size: clamp(1.35rem, 2.4vw, 1.9rem); line-height: 1.25; font-weight: 600;
  letter-spacing: -0.015em; color: var(--atf-ink); max-width: 34ch; margin: 0.2rem 0 1.1rem; }}
.atf-headline.stop {{ color: var(--atf-danger); }}
.atf-meter {{ position: relative; margin: 0 0 0.4rem; }}
.atf-track {{ position: relative; height: 22px; border-radius: 4px; background: var(--atf-track); }}
.atf-fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 4px; background: var(--atf-spent);
  transition: width 400ms ease-out; }}
.atf-mark {{ position: absolute; top: -6px; bottom: -6px; width: 3px; margin-left: -1.5px;
  border-radius: 2px; }}
.atf-mark.budget {{ top: -10px; bottom: -10px; width: 2px; margin-left: -1px; background: var(--atf-ink); }}
.atf-labels {{ position: relative; margin-top: 14px; }}
.atf-label {{ position: absolute; transform: translateX(-50%); white-space: nowrap; font-size: 0.78rem;
  color: var(--atf-ink2); line-height: 1.2; }}
.atf-label b {{ display: block; font-weight: 600; color: var(--atf-ink); font-variant-numeric: tabular-nums; }}
.atf-label.edge-l {{ transform: none; }}
.atf-label.edge-r {{ transform: translateX(-100%); text-align: right; }}
.atf-off {{ font-size: 0.8rem; color: var(--atf-muted); margin: 0.3rem 0 0; }}
.atf-figs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0;
  border-top: 1px solid var(--atf-line); border-bottom: 1px solid var(--atf-line); margin: 1.2rem 0 0.6rem -0.9rem;
  clip-path: inset(0 0 0 0.9rem); }}   /* hides the left border of each row's first figure */
.atf-fig {{ padding: 0.7rem 0.9rem 0.75rem; border-left: 1px solid var(--atf-line);
  border-top: 1px solid var(--atf-line); margin-top: -1px; }}
.atf-fig .name {{ font-size: 0.82rem; color: var(--atf-ink2); display: flex; align-items: center; gap: 6px; }}
.atf-fig .sw {{ width: 10px; height: 10px; border-radius: 2px; flex: none; }}
.atf-fig .val {{ font-size: 1.45rem; font-weight: 600; color: var(--atf-ink); font-variant-numeric: tabular-nums;
  margin-top: 2px; }}
.atf-fig .term {{ font-size: 0.74rem; color: var(--atf-muted); margin-top: 1px; }}
.atf-story {{ margin: 0.2rem 0 0; padding-left: 1.3rem; color: var(--atf-ink); max-width: 76ch; }}
.atf-story li {{ margin: 0.25rem 0; line-height: 1.45; }}
.atf-story li::marker {{ color: var(--atf-muted); font-variant-numeric: tabular-nums; }}
.atf-big {{ font-size: clamp(1.5rem, 3vw, 2.3rem); font-weight: 650; letter-spacing: -0.02em;
  line-height: 1.15; max-width: 26ch; margin: 0.3rem 0 0.5rem; color: var(--atf-ink); }}
.atf-sub {{ color: var(--atf-ink2); max-width: 70ch; margin: 0 0 1rem; }}
.atf-how {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1.2rem; margin: 0.4rem 0; }}
.atf-how h5 {{ margin: 0 0 0.2rem; font-size: 0.95rem; font-weight: 600; }}
.atf-how p {{ margin: 0; color: var(--atf-ink2); font-size: 0.9rem; line-height: 1.45; }}
.atf-pill {{ display: inline-block; font-size: 0.75rem; padding: 1px 8px; border-radius: 999px;
  background: var(--atf-sunk); color: var(--atf-ink2); margin-left: 6px; vertical-align: 2px; }}
@media (prefers-reduced-motion: reduce) {{ .atf-fill {{ transition: none; }} }}
</style>"""


def _fmt(n: int) -> str:
    return f"{int(n):,}"


def meter(n: Numbers) -> str:
    """The budget meter: spend against the budget, with Expected, High and
    (when on scale) the Ceiling marked. Labels move to a lower row when they
    are close, so they never overlap."""
    top = max(n.budget, n.high, n.expected, n.spent) * 1.08
    pct = lambda v: max(0.0, min(100.0, v / top * 100))
    marks = [("expected", "Typical", n.expected), ("high", "9 in 10", n.high),
             ("budget", "Budget", n.budget)]
    if n.ceiling <= top:
        marks.append(("ceiling", "Worst case", n.ceiling))
    track = [f'<div class="atf-fill" style="width:{pct(n.spent):.2f}%"></div>']
    for key, _, v in marks:
        color = "" if key == "budget" else f"background:var(--atf-{key});"
        track.append(f'<div class="atf-mark {key}" style="left:{pct(v):.2f}%;{color}"></div>')
    labels, rows = [], [-1e9] * (len(marks) + 1)
    for key, name, v in sorted(marks + [("spent", "Spent", n.spent)], key=lambda m: m[2]):
        x = pct(v)
        row = next((i for i, last in enumerate(rows) if x - last >= 14), len(rows) - 1)
        rows[row] = x
        edge = " edge-l" if x < 7 else " edge-r" if x > 90 else ""
        labels.append(f'<div class="atf-label{edge}" style="left:{x:.2f}%;top:{row * 2.5:.1f}rem">'
                      f'{escape(name)}<b>{_fmt(v)}</b></div>')
    used = max(i for i, last in enumerate(rows) if last > -1e9) + 1
    off = (f'<div class="atf-off">The worst case, {_fmt(n.ceiling)} tokens, is off this scale.</div>'
           if n.ceiling > top else "")
    return (f'<div class="atf-meter" role="img" aria-label="Spent {_fmt(n.spent)} of a '
            f'{_fmt(n.budget)} token budget">'
            f'<div class="atf-track">{"".join(track)}</div>'
            f'<div class="atf-labels" style="height:{used * 2.5:.1f}rem">{"".join(labels)}</div>'
            f'</div>{off}')


def figures(n: Numbers, spent_name: str = "Spent") -> str:
    vals = {"spent": n.spent, "expected": n.expected, "high": n.high, "ceiling": n.ceiling,
            "budget": n.budget}
    cells = []
    for key, name, term in FIGURES:
        if key == "high" and n.high_is_fallback:
            term = "not enough history yet, so this is the worst case"
        if key == "spent" and spent_name != "Spent":
            name, term = spent_name, "tokens used, exactly as the provider reported"
        sw = "var(--atf-ink)" if key == "budget" else f"var(--atf-{key})"
        cells.append(f'<div class="atf-fig"><div class="name"><span class="sw" style="background:{sw}">'
                     f'</span>{escape(name)}</div><div class="val">{_fmt(vals[key])}</div>'
                     f'<div class="term">{escape(term)}</div></div>')
    return f'<div class="atf-figs">{"".join(cells)}</div>'


def story(lines: list[str]) -> str:
    items = "".join(f"<li>{escape(s)}</li>" for s in lines)
    return f'<ol class="atf-story">{items}</ol>'


HOW_IT_WORKS = """<div class="atf-how">
<div><h5>1. Predict</h5><p>Before the agent runs a single step, the firewall prices its plan:
a typical cost, a figure that 9 in 10 similar runs stay under, and a guaranteed worst case.</p></div>
<div><h5>2. Re-check</h5><p>After every step it compares what was spent with what it expected and
updates the projection. If the run now looks set to pass the budget, it pauses and asks you.</p></div>
<div><h5>3. Never cross</h5><p>Before every call to the model it checks that even the largest
possible reply fits in what is left. If it doesn't, the call is blocked, so the budget is never
crossed.</p></div>
</div>"""
