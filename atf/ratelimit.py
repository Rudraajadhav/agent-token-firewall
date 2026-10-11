"""Client-side pacing for the Groq free tier (Phase 3 batch runs).

Free tier, gpt-oss-20b (response headers, 2026-10-11): 1,000 requests/day
and 8,000 tokens/minute; Groq also documents 30 requests/minute. Every
request reserves (input estimate + max_tokens) in a 60-second window before
it is sent, and is settled to its real usage afterwards. A persistent daily
request counter stops the batch before the daily quota runs out.

Pacing only changes *when* calls happen, never what they cost: token
accounting stays in the firewall.
"""
from __future__ import annotations

import json
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .langgraph_adapter import RateLimitExhausted, _is_rate_limit, count_message, count_text

DEFAULT_TPM = 8_000
DEFAULT_RPM = 30
DEFAULT_DAILY_REQUESTS = 900   # of 1,000: headroom for probes and manual checks
HEADROOM = 0.9                 # use at most 90% of each per-minute limit
WINDOW = 60.0


class RateLimiter:
    def __init__(self, tpm: int = DEFAULT_TPM, rpm: int = DEFAULT_RPM,
                 daily_requests: int = DEFAULT_DAILY_REQUESTS,
                 state_path: str | Path | None = None,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, headroom: float = HEADROOM):
        self.token_limit = int(tpm * headroom)
        self.request_limit = max(1, int(rpm * headroom))
        self.daily_requests, self.state_path = daily_requests, state_path
        self.clock, self.sleep = clock, sleep
        self.tokens: deque[list[float]] = deque()    # [time, tokens], mutable for settle()
        self.requests: deque[float] = deque()

    # ---- daily counter (persists across restarts) --------------------------
    def _today(self) -> str:
        return datetime.fromtimestamp(self.clock(), tz=timezone.utc).date().isoformat()

    def _state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        if self.state_path and Path(self.state_path).exists():
            state = json.loads(Path(self.state_path).read_text())
        if state.get("date") != self._today():
            state.update(date=self._today(), requests=0)
        return state

    def _save(self, state: dict[str, Any]) -> None:
        if self.state_path:
            Path(self.state_path).parent.mkdir(parents=True, exist_ok=True)
            old = json.loads(Path(self.state_path).read_text()) if Path(self.state_path).exists() else {}
            Path(self.state_path).write_text(json.dumps({**old, **state}, indent=1))

    def requests_today(self) -> int:
        return self._state()["requests"]

    # ---- per-minute windows -------------------------------------------------
    def _prune(self, now: float) -> None:
        while self.tokens and now - self.tokens[0][0] >= WINDOW:
            self.tokens.popleft()
        while self.requests and now - self.requests[0] >= WINDOW:
            self.requests.popleft()

    def acquire(self, tokens: int) -> list[float]:
        """Block until the request fits both windows; raise RateLimitExhausted
        when the daily request budget is used up. Returns a handle for settle()."""
        tokens = min(tokens, self.token_limit)   # a huge call still has to go eventually
        state = self._state()
        if state["requests"] >= self.daily_requests:
            raise RateLimitExhausted(
                f"daily request limit reached ({state['requests']}/{self.daily_requests})")
        while True:
            now = self.clock()
            self._prune(now)
            used = sum(t for _, t in self.tokens)
            if used + tokens <= self.token_limit and len(self.requests) < self.request_limit:
                break
            # Sleep until the oldest entry that blocks us leaves the window.
            blockers = []
            if used + tokens > self.token_limit and self.tokens:
                blockers.append(self.tokens[0][0])
            if len(self.requests) >= self.request_limit:
                blockers.append(self.requests[0])
            wake = min(blockers) + WINDOW if blockers else now
            self.sleep(max(0.05, wake - now))
        entry = [now, float(tokens)]
        self.tokens.append(entry)
        self.requests.append(now)
        state["requests"] += 1
        self._save(state)
        return entry

    @staticmethod
    def settle(entry: list[float], actual_tokens: int) -> None:
        entry[1] = float(actual_tokens)


def limited_groq_llm(limiter: RateLimiter):
    """An llm_factory for FirewalledAgent whose every request is paced."""
    from langchain_groq import ChatGroq

    from .langgraph_adapter import groq_kwargs

    class LimitedChatGroq(ChatGroq):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            est = (sum(count_message(m) for m in messages)
                   + count_text(json.dumps(kwargs.get("tools") or "")) + (self.max_tokens or 0))
            entry = limiter.acquire(est)
            try:
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            except Exception as e:
                if _is_rate_limit(e):
                    limiter.settle(entry, 0)   # refused: nothing was processed
                raise
            usage = result.generations[0].message.usage_metadata or {}
            limiter.settle(entry, usage.get("total_tokens", entry[1]))
            return result

    return lambda max_tokens: LimitedChatGroq(**groq_kwargs(max_tokens))
