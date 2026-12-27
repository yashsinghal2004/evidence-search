"""In-process caller rate limit and global token ceiling for the answer route.

Both fail closed BEFORE any provider work is dispatched. They are per-process counters: a
multi-replica deployment would need a shared store (documented as a remaining risk)."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, caller: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = self.clock()
        with self._lock:
            q = self._hits[caller]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


class TokenCeiling:
    """Hard ceiling on provider tokens (input + output); 0 disables it.

    `reserve(n)` is atomic and happens BEFORE a request is dispatched, so concurrent requests
    cannot jointly overshoot. `settle` replaces the reservation with the reported usage; when the
    provider reports no counter the whole reservation stays charged (conservative), and
    `release` returns a reservation for a request that provably never reached the provider."""

    def __init__(self, ceiling: int):
        self.ceiling, self.used, self.reserved = ceiling, 0, 0
        self.unknown_usage_calls = 0
        self._lock = threading.Lock()

    def exhausted(self) -> bool:
        return self.ceiling > 0 and self.used + self.reserved >= self.ceiling

    def reserve(self, n: int) -> bool:
        with self._lock:
            if self.ceiling > 0 and self.used + self.reserved + n > self.ceiling:
                return False
            self.reserved += n
            return True

    def release(self, n: int) -> None:
        with self._lock:
            self.reserved = max(0, self.reserved - n)

    def settle(self, reserved: int, usage: dict | None) -> int:
        """Charge actual usage (or the full reservation when unknown). Returns tokens charged."""
        u = usage or {}
        parts = [u.get("input_tokens"), u.get("output_tokens")]
        known = all(isinstance(v, int) and not isinstance(v, bool) for v in parts)
        charged = sum(parts) if known else reserved
        with self._lock:
            self.reserved = max(0, self.reserved - reserved)
            self.used += charged
            if not known:
                self.unknown_usage_calls += 1
        return charged

    def add(self, usage: dict) -> None:  # direct accounting for non-reserving callers
        n = sum(
            v
            for k, v in (usage or {}).items()
            if k in ("input_tokens", "output_tokens") and isinstance(v, int)
        )
        with self._lock:
            self.used += n
