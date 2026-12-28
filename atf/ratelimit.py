"""Client-side pacing for the Groq free tier (Phase 3 batch runs).

Groq limits for gpt-oss-20b (checked 2026-12-28): 10 requests/minute, 100
requests/day, 8,000 tokens/minute and 200,000 tokens/day. Until early December
2026 they were 30 requests/minute and 1,000/day. The response headers report only
the request-per-day and token-per-minute counts; the token-per-day limit is
invisible until a 429 (it stopped the 2026-10-17 batch at 258 requests).
Every request reserves (input estimate + max_tokens) in a 60-second window
before it is sent, and is settled to its real usage afterwards. A persistent
rolling 24-hour log of every request's tokens enforces the daily request and
token budgets (Groq's daily windows refill gradually, so a rolling window is
the safe reading of them). Our counts include worst-case charges for
rejected calls, so they run above what Groq counts.

Pacing only changes *when* calls happen, never what they cost: token
accounting stays in the firewall.
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Callable

from .langgraph_adapter import RateLimitExhausted, _is_rate_limit, count_message, count_text

DEFAULT_TPM = 8_000
DEFAULT_RPM = 10
DEFAULT_DAILY_REQUESTS = 90    # of 100: headroom for probes and manual checks
DEFAULT_TPD = 200_000          # tokens per day (not in the response headers)
HEADROOM = 0.9                 # use at most 90% of each limit
WINDOW = 60.0
DAY = 86_400.0


class RateLimiter:
    def __init__(self, tpm: int = DEFAULT_TPM, rpm: int = DEFAULT_RPM,
                 daily_requests: int = DEFAULT_DAILY_REQUESTS, tpd: int = DEFAULT_TPD,
                 state_path: str | Path | None = None,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, headroom: float = HEADROOM):
        self.token_limit = int(tpm * headroom)
        self.request_limit = max(1, int(rpm * headroom))
        self.daily_requests, self.state_path = daily_requests, state_path
        self.daily_token_limit = int(tpd * headroom)
        self.clock, self.sleep = clock, sleep
        self.tokens: deque[list[float]] = deque()    # [time, tokens], mutable for settle()
        self.requests: deque[float] = deque()
        self.usage: list[list[float]] = self._load_usage()   # rolling 24 h, persisted
        # Requests of the last minute still count after a restart (the dashboard makes a
        # new limiter for every run).
        recent = sorted((u for u in self.usage if 0 <= self.clock() - u[0] < WINDOW),
                        key=lambda u: u[0])
        self.tokens.extend(recent)
        self.requests.extend(u[0] for u in recent)

    # ---- rolling 24-hour log (persists across restarts) ----------------------
    def _load_usage(self) -> list[list[float]]:
        if self.state_path and Path(self.state_path).exists():
            return [list(u) for u in json.loads(Path(self.state_path).read_text(encoding="utf-8")).get("usage", [])]
        return []

    def _prune_day(self) -> None:
        now = self.clock()
        self.usage = [u for u in self.usage if now - u[0] < DAY]

    def _save(self) -> None:
        if self.state_path:
            Path(self.state_path).parent.mkdir(parents=True, exist_ok=True)
            old = json.loads(Path(self.state_path).read_text(encoding="utf-8")) if Path(self.state_path).exists() else {}
            old.pop("date", None), old.pop("requests", None)       # pre-2026-10-18 format
            old["usage"] = [[round(t, 3), int(n)] for t, n in self.usage]
            Path(self.state_path).write_text(json.dumps(old, indent=1), encoding="utf-8")

    def requests_last_24h(self) -> int:
        self._prune_day()
        return len(self.usage)

    requests_today = requests_last_24h    # name used by the scripts and the dashboard

    def tokens_last_24h(self) -> int:
        self._prune_day()
        return int(sum(n for _, n in self.usage))

    def tokens_left(self) -> int:
        """Daily token budget still available (with headroom)."""
        return max(0, self.daily_token_limit - self.tokens_last_24h())

    # ---- per-minute windows -------------------------------------------------
    def _prune(self, now: float) -> None:
        while self.tokens and now - self.tokens[0][0] >= WINDOW:
            self.tokens.popleft()
        while self.requests and now - self.requests[0] >= WINDOW:
            self.requests.popleft()

    def acquire(self, tokens: int) -> list[float]:
        """Block until the request fits both windows; raise RateLimitExhausted
        when the daily request budget is used up. Returns a handle for settle()."""
        if self.requests_last_24h() >= self.daily_requests:
            raise RateLimitExhausted(
                f"daily request limit reached ({len(self.usage)}/{self.daily_requests} in 24 h)")
        if self.tokens_last_24h() + tokens > self.daily_token_limit:
            raise RateLimitExhausted(
                f"daily token budget reached ({self.tokens_last_24h():,} + {tokens:,} > "
                f"{self.daily_token_limit:,} in 24 h)")
        tokens = min(tokens, self.token_limit)   # a huge call still has to go eventually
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
        entry = [now, float(tokens)]          # shared by the minute window and the 24 h log
        self.tokens.append(entry)
        self.requests.append(now)
        self.usage.append(entry)
        self._save()
        return entry

    def settle(self, entry: list[float], actual_tokens: int) -> None:
        entry[1] = float(actual_tokens)
        self._save()


def limited_groq_llm(limiter: RateLimiter, api_key: str | None = None):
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

    return lambda max_tokens: LimitedChatGroq(**groq_kwargs(max_tokens, api_key))
