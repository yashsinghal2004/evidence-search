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
    """Global ceiling on provider tokens (input + output). 0 disables the ceiling."""

    def __init__(self, ceiling: int):
        self.ceiling, self.used = ceiling, 0
        self._lock = threading.Lock()

    def exhausted(self) -> bool:
        return self.ceiling > 0 and self.used >= self.ceiling

    def add(self, usage: dict) -> None:
        n = sum(
            v
            for k, v in (usage or {}).items()
            if k in ("input_tokens", "output_tokens") and isinstance(v, int)
        )
        with self._lock:
            self.used += n
