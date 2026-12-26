"""Bounded, switchable, in-process exact-match caches (query embeddings, retrieval results).

Keys are SHA-256 digests of the key parts, so raw query text is never stored in a key, logged or
exported. Every key includes a `scope` string (variant fingerprint + data version + corpus
snapshot): a different scope can never hit another scope's entries. Entries expire (TTL) and the
cache evicts least-recently-used entries at `max_size`. Caches are off unless enabled."""

from __future__ import annotations

import copy
import hashlib
import threading
import time
from collections import OrderedDict


def make_key(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


class BoundedCache:
    def __init__(self, max_size: int = 1024, ttl_s: float = 600.0, clock=time.monotonic):
        if max_size < 1 or ttl_s <= 0:
            raise ValueError("max_size >= 1 and ttl_s > 0 required")
        self.max_size, self.ttl_s, self.clock = max_size, ttl_s, clock
        self.enabled = True
        self._store: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = self.expired = 0

    def get(self, key: str):
        """Returns (hit, value). A disabled cache never hits and never counts a lookup."""
        if not self.enabled:
            return False, None
        now = self.clock()
        with self._lock:
            item = self._store.get(key)
            if item is not None and now - item[0] > self.ttl_s:
                del self._store[key]
                self.expired += 1
                item = None
            if item is None:
                self.misses += 1
                return False, None
            self._store.move_to_end(key)
            self.hits += 1
            return True, copy.deepcopy(item[1])

    def put(self, key: str, value) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._store[key] = (self.clock(), copy.deepcopy(value))
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        return len(self._store)

    def stats(self) -> dict:
        n = self.hits + self.misses
        return {
            "enabled": self.enabled,
            "entries": len(self),
            "max_size": self.max_size,
            "ttl_s": self.ttl_s,
            "eligible_lookups": n,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expired": self.expired,
            "hit_rate": (self.hits / n) if n else None,
        }
