"""One agent run in a background thread, driven by the dashboard page.

The run's `on_pause` blocks on a queue until the page sends the user's
choice; events flow back through another queue. The thread opens its own
Registry, because SQLite connections cannot cross threads.
"""
from __future__ import annotations

import queue
import random
import threading
from pathlib import Path
from typing import Callable

from ..config import Caps
from ..firewall import Option, Report
from ..groq_setup import explain
from ..langgraph_adapter import Event, FirewalledAgent, RunResult
from . import data
from .scenarios import BY_KEY, TASK_TYPE, Scenario, build_agent, prepared_sizes
from .state import View, build_view

PREPARE_RUNS = 10   # clean runs needed: High is defined from 9 calibration ratios
PAUSE_TIMEOUT = 3600.0   # a pause nobody answers (closed tab) ends as Stop


class RunCancelled(BaseException):
    """Raised inside the run's thread after `cancel()`. A BaseException, so the
    adapter's error handling (which treats an Exception as a rejected call or a
    broken observer) lets it end the run."""


class RunHandle:
    def __init__(self) -> None:
        self._inbox: queue.Queue[Event] = queue.Queue()
        self._answers: queue.Queue[tuple[Option, int | None] | None] = queue.Queue()
        self.events: list[Event] = []
        self.done = threading.Event()
        self.result: RunResult | None = None
        self.thread: threading.Thread | None = None
        self._answered = 0                   # pauses the page has answered
        self._cancelled = threading.Event()

    # called from the run's thread
    def on_event(self, event: Event) -> None:
        self._inbox.put(event)
        if self._cancelled.is_set() and event.kind in ("call", "step_start", "wait"):
            raise RunCancelled

    def on_pause(self, report: Report) -> Option | tuple[Option, int | None]:
        try:
            answer = None if self._cancelled.is_set() else self._answers.get(timeout=PAUSE_TIMEOUT)
        except queue.Empty:
            answer = None
        if answer is None:                       # cancelled, or nobody answered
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

    @property
    def awaiting_answer(self) -> bool:
        """True while a pause the page has received is still unanswered."""
        return not self.done.is_set() and \
            sum(e.kind == "pause" for e in self.events) > self._answered

    def view(self) -> View:
        """What to show now. An answered pause is hidden at once, before the
        run's thread has confirmed it, so the page never offers it twice."""
        view = build_view(self.events)
        if view.pause is not None and not self.awaiting_answer:
            view.pause = None
        return view

    def answer(self, option: Option, new_budget: int | None = None) -> None:
        """Answer the pause on screen. A second click is ignored: it must never
        answer a later pause the user has not seen."""
        if self.awaiting_answer:
            self._answered += 1
            self._answers.put((option, new_budget))

    def cancel(self) -> None:
        """End the run: at once during a pause or a rate-limit wait, otherwise
        after the call in progress (which is still counted)."""
        self._cancelled.set()
        self._answers.put(None)

    @property
    def cancelling(self) -> bool:
        return self._cancelled.is_set() and not self.done.is_set()

    def wait(self, seconds: float) -> None:
        """Sleep that ends early when the run is cancelled."""
        if self._cancelled.wait(seconds):
            raise RunCancelled

    @property
    def running(self) -> bool:
        return self.thread is not None and not self.done.is_set()


def start(work: Callable[[RunHandle], RunResult]) -> RunHandle:
    h = RunHandle()

    def target() -> None:
        try:
            h.result = work(h)
        except RunCancelled:
            h.on_event(Event("cancelled", {}))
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
            h.wait(seconds)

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
