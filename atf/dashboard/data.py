"""Session databases for the dashboard.

The dashboard never writes to `atf_demo.db` or `atf.db`. Each session works
on a snapshot taken through a read-only connection:
- offline mode: a copy of `atf_demo.db`;
- live mode: a copy of `atf.db` (real Phase 3 calibration).

Rows that offline mode adds to its copy (scenario runs and "Prepare demo
data" runs) are recorded in a side table, `dashboard_synthetic`, so every
view can label them as synthetic.
"""
from __future__ import annotations

import sqlite3
import tempfile
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ..registry import Registry

ROOT = Path(__file__).resolve().parents[2]
DEMO_DB = ROOT / "atf_demo.db"
TEAM_DB = ROOT / "atf.db"
PROTECTED = (DEMO_DB, TEAM_DB)
ROW_TABLES = ("samples", "calibration", "step_log")

SYNTHETIC_SCHEMA = """
CREATE TABLE IF NOT EXISTS dashboard_synthetic (
    run_id   TEXT NOT NULL,
    origin   TEXT NOT NULL CHECK (origin IN ('scenario', 'prepared')),
    tbl      TEXT NOT NULL,
    first_id INTEGER,
    last_id  INTEGER
);
"""


def _is_protected(path: Path) -> bool:
    p = path.resolve()
    return any(p == q.resolve() for q in PROTECTED)


def connect_ro(path: str | Path) -> sqlite3.Connection:
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)


def snapshot(source: str | Path, dest_dir: str | Path | None = None) -> Path:
    """Copy `source` into a new session database through a read-only
    connection (a consistent snapshot even if a batch is writing). A missing
    source gives an empty registry."""
    source = Path(source)
    dest_dir = Path(dest_dir or tempfile.mkdtemp(prefix="atf-dashboard-"))
    dest = dest_dir / f"{source.stem}-session-{uuid.uuid4().hex[:8]}.db"
    if _is_protected(dest):
        raise RuntimeError(f"refusing to write to {dest}")
    if source.exists():
        with closing(connect_ro(source)) as src, closing(sqlite3.connect(dest)) as out:
            src.backup(out)
    Registry(dest).close()                    # ensures the registry schema exists
    with closing(sqlite3.connect(dest)) as c:
        c.executescript(SYNTHETIC_SCHEMA)
    return dest


def open_session_registry(path: str | Path) -> Registry:
    """The only way the dashboard opens a registry for writing."""
    if _is_protected(Path(path)):
        raise RuntimeError(f"the dashboard must not write to {path}; use a session copy")
    return Registry(path)


# ---- synthetic marking ---------------------------------------------------------
def max_ids(path: str | Path) -> dict[str, int]:
    with closing(sqlite3.connect(path, timeout=5)) as c:
        return {t: c.execute(f"SELECT COALESCE(MAX(id), 0) FROM {t}").fetchone()[0]
                for t in ROW_TABLES}


def mark_synthetic(path: str | Path, before: dict[str, int], run_id: str, origin: str) -> None:
    """Record every row added since `before` as synthetic (runs are sequential)."""
    after = max_ids(path)
    with closing(sqlite3.connect(path, timeout=5)) as c:
        c.execute("INSERT INTO dashboard_synthetic (run_id, origin, tbl) VALUES (?, ?, 'runs')",
                  (run_id, origin))
        for t in ROW_TABLES:
            if after[t] > before[t]:
                c.execute("INSERT INTO dashboard_synthetic VALUES (?, ?, ?, ?, ?)",
                          (run_id, origin, t, before[t] + 1, after[t]))
        c.commit()


def _synthetic_ids(c: sqlite3.Connection, table: str) -> set[int]:
    ids: set[int] = set()
    for a, b in c.execute("SELECT first_id, last_id FROM dashboard_synthetic WHERE tbl = ?",
                          (table,)):
        ids.update(range(a, b + 1))
    return ids


def _has_side_table(c: sqlite3.Connection) -> bool:
    return c.execute("SELECT 1 FROM sqlite_master WHERE name = 'dashboard_synthetic'").fetchone() \
        is not None


# ---- views ---------------------------------------------------------------------
@dataclass(frozen=True)
class CalibrationCount:
    used: int        # ratios in the registry window (what High is computed from)
    synthetic: int   # how many of those are synthetic


def calibration_count(path: str | Path, task_type: str, window: int = 50) -> CalibrationCount:
    with closing(connect_ro(path)) as c:
        ids = [r[0] for r in c.execute(
            "SELECT id FROM calibration WHERE task_type = ? AND kind = 'total' "
            "ORDER BY id DESC LIMIT ?", (task_type, window))]
        synth = _synthetic_ids(c, "calibration") if _has_side_table(c) else set()
    return CalibrationCount(len(ids), sum(i in synth for i in ids))


def sample_counts(path: str | Path) -> list[dict]:
    """Samples per tool and metric, with how many are synthetic."""
    with closing(connect_ro(path)) as c:
        synth = _synthetic_ids(c, "samples") if _has_side_table(c) else set()
        rows: dict[tuple[str, str], list[int]] = {}
        for i, tool, metric in c.execute("SELECT id, tool, metric FROM samples"):
            rows.setdefault((tool, metric), []).append(i)
    return [{"tool": t, "metric": m, "samples": len(ids), "synthetic": sum(i in synth for i in ids)}
            for (t, m), ids in sorted(rows.items())]


def run_history(path: str | Path, limit: int = 200) -> list[dict]:
    with closing(connect_ro(path)) as c:
        origin = dict(c.execute("SELECT run_id, origin FROM dashboard_synthetic WHERE tbl = 'runs'")) \
            if _has_side_table(c) else {}
        cols = ["run_id", "task_type", "budget", "expected", "high", "ceiling", "actual",
                "outcome", "started_at"]
        rows = c.execute(f"SELECT {', '.join(cols)} FROM runs ORDER BY started_at DESC LIMIT ?",
                         (limit,)).fetchall()
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        # A simulated run is recorded in the side table only when it ends; until then its
        # task type says what it is.
        made_by = origin.get(d["run_id"]) or ("scenario" if d["task_type"].startswith("sim:") else None)
        d["data"] = f"synthetic ({made_by})" if made_by else "real"
        out.append(d)
    return out


def step_history(path: str | Path, run_id: str) -> list[dict]:
    with closing(connect_ro(path)) as c:
        cols = ["step_id", "tool", "tier", "predicted_tokens", "actual_tokens", "spent_after",
                "projected_total", "decision"]
        return [dict(zip(cols, r)) for r in c.execute(
            f"SELECT {', '.join(cols)} FROM step_log WHERE run_id = ? ORDER BY id", (run_id,))]


# ---- Results view: the evaluation, read-only -----------------------------------
LEDGER = ROOT / "runs" / "ledger.jsonl"
RUNAWAY_LEDGER = ROOT / "runs" / "runaway.jsonl"
FIX_DATE = "2026-12-02"
FIX_TASKS = 40          # new file_qa tasks for the re-calibration after the 2026-12-02 fixes


@dataclass
class Results:
    guarantees: object
    accuracy: list
    coverage: list
    runaways: list
    replay: list
    current_runs: dict          # task type -> clean runs in its current calibration window
    recalibrating: dict         # task type -> (runs since its last reset, target)
    tool_repairs: int
    plan_repairs: int
    repeat_reads: int


def results(db: Path = TEAM_DB, ledger: Path = LEDGER, runaway_ledger: Path = RUNAWAY_LEDGER) -> Results | None:
    """The Phase 5 evaluation from the ledger and atf.db (read-only), or None
    if either is missing."""
    from .. import evaluation as ev
    from ..evaluation_data import load, load_runaways
    if not (Path(db).exists() and Path(ledger).exists()):
        return None
    runs, steps, since = load(Path(db), Path(ledger))
    clean = ev.current_clean(runs, since)
    per_type = {t: len(rs) for t, rs in ev.by_type(clean).items()}
    recal = {}
    for t, start in since.items():
        n = sum(1 for e in ev.started(runs) if e["task_type"] == t and e.get("ts", 0) > start)
        if t == "file_qa" and n < FIX_TASKS:
            recal[t] = (n, FIX_TASKS)
    return Results(ev.guarantees(runs, steps), ev.accuracy(clean), ev.coverage(ev.calibrated(clean)),
                   ev.runaway_summary(load_runaways(Path(runaway_ledger))),
                   ev.replay_summary(ev.calibrated(clean), steps), per_type, recal,
                   sum(e.get("tool_repairs") or 0 for e in runs),
                   sum(e.get("plan_repairs") or 0 for e in runs),
                   sum(e.get("repeat_reads") or 0 for e in runs))
