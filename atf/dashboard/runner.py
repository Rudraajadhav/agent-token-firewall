"""One agent run in a background thread, driven by the dashboard page.

The run's `on_pause` blocks on a queue until the page sends the user's
choice; events flow back through another queue. The thread opens its own
Registry, because SQLite connections cannot cross threads.
"""
from __future__ import annotations

import queue
import random
import threading
import time
from pathlib import Path
from typing import Callable

from ..config import Caps
from ..firewall import Option, Report
from ..groq_setup import explain
from ..langgraph_adapter import Event, FirewalledAgent, RunResult
from . import data
from .scenarios import BY_KEY, TASK_TYPE, Scenario, build_agent, prepared_sizes

PREPARE_RUNS = 10   # clean runs needed: High is defined from 9 calibration ratios


class RunHandle:
    def __init__(self) -> None:
        self._inbox: queue.Queue[Event] = queue.Queue()
        self._answers: queue.Queue[tuple[Option, int | None] | None] = queue.Queue()
        self.events: list[Event] = []
        self.done = threading.Event()
        self.result: RunResult | None = None
        self.thread: threading.Thread | None = None

    # called from the run's thread
    def on_event(self, event: Event) -> None:
        self._inbox.put(event)

    def on_pause(self, report: Report) -> Option | tuple[Option, int | None]:
        answer = self._answers.get()
        if answer is None:                       # cancelled
            return next(o for o in report.options if o.kind == "stop")
        return answer

    # called from the page
    def poll(self) -> bool:
        """Move received events into `events`; True if there were any."""
        new = False
        while True:
            try:
                self.events.append(self._inbox.get_nowait())
                new = True
            except queue.Empty:
                return new

    def answer(self, option: Option, new_budget: int | None = None) -> None:
        self._answers.put((option, new_budget))

    def cancel(self) -> None:
        """Stop at the next pause (a running step finishes first)."""
        self._answers.put(None)

    @property
    def running(self) -> bool:
        return self.thread is not None and not self.done.is_set()


def start(work: Callable[[RunHandle], RunResult]) -> RunHandle:
    h = RunHandle()

    def target() -> None:
        try:
            h.result = work(h)
        except Exception as e:   # shown on the page; the run is over
            h.on_event(Event("error", {"message": explain(e)}))
        finally:
            h.done.set()

    h.thread = threading.Thread(target=target, daemon=True, name="atf-dashboard-run")
    h.thread.start()
    return h


def _last_run_id(h: RunHandle) -> str | None:
    """The run id from the latest event received by the thread's queue (or the page)."""
    for e in reversed(h.events + list(h._inbox.queue)):
        if "run_id" in e.data:
            return e.data["run_id"]
    return None


# ---- offline (simulated) --------------------------------------------------------
def offline_work(db_path: Path, scenario: Scenario, s_cache: Path, budget: int | None = None,
                 origin: str = "scenario", tool_tokens: dict[str, int] | None = None,
                 on_pause=None) -> Callable[[RunHandle], RunResult]:
    def work(h: RunHandle) -> RunResult:
        reg = data.open_session_registry(db_path)
        before = data.max_ids(db_path)
        try:
            agent = build_agent(scenario, reg, on_pause or h.on_pause, h.on_event, s_cache,
                                tool_tokens)
            return agent.run(scenario.task, budget or scenario.budget, TASK_TYPE)
        finally:
            reg.close()
            run_id = _last_run_id(h)
            if run_id:
                data.mark_synthetic(db_path, before, run_id, origin)
    return work


def prepare_demo_data(db_path: Path, s_cache: Path, runs: int = PREPARE_RUNS, seed: int = 0) -> int:
    """Run the Normal scenario `runs` times (synchronously) so High is
    calibrated for `sim:demo`. Everything added is marked 'prepared'."""
    rng = random.Random(seed)
    keep_going = lambda r: next(o for o in r.options if o.kind == "continue")
    done = 0
    for _ in range(runs):
        h = RunHandle()
        work = offline_work(db_path, BY_KEY["normal"], s_cache, budget=10**6, origin="prepared",
                            tool_tokens=prepared_sizes(rng), on_pause=keep_going)
        r = work(h)
        done += r.outcome == "completed"
    return done


# ---- live (Groq) ------------------------------------------------------------------
def live_work(db_path: Path, task: str, task_type: str, budget: int, limiter, s_cache: Path,
              llm_factory=None, tools=None, api_key: str | None = None) -> Callable[[RunHandle], RunResult]:
    def work(h: RunHandle) -> RunResult:
        from ..demo_tools import demo_tools
        from ..ratelimit import limited_groq_llm

        def sleep(seconds: float) -> None:       # pacing waits are shown, not silent
            if seconds >= 2:
                h.on_event(Event("wait", {"seconds": round(seconds)}))
            time.sleep(seconds)

        if limiter is not None:
            limiter.sleep = sleep
        reg = data.open_session_registry(db_path)
        try:
            agent = FirewalledAgent(reg, tools or demo_tools(), Caps(),
                                    llm_factory=llm_factory or limited_groq_llm(limiter, api_key),
                                    on_pause=h.on_pause, on_event=h.on_event, s_cache_path=s_cache,
                                    sleep=sleep)
            return agent.run(task, budget, task_type)
        finally:
            reg.close()
    return work
