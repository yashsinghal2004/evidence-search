"""Bounded admission for blocking search work.

Ownership rule: every permit has exactly one owner at any time.
  * Before `submit`, the request handler owns it and must `release()` it on every exit path
    (there is no await between `acquire` and `submit`).
  * After `submit`, the worker thread owns it and gives it back in its own `finally`, when the
    thread actually finishes, even if the client timed out, disconnected or its event loop closed.
All counters live under one lock and are never clamped: a negative value would be a real bug.
A released permit is handed straight to the oldest queued request (FIFO), so queue depth can
never exceed `max_queue` and a permit is never "in transit" without an owner."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor


class Overloaded(Exception):
    """All permits are in use and the wait queue is full."""


class _Waiter:
    __slots__ = ("fut", "loop")

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.fut: asyncio.Future = loop.create_future()


class Admission:
    def __init__(self, max_concurrency: int, max_queue: int):
        if max_concurrency < 1 or max_queue < 0:
            raise ValueError("max_concurrency must be >= 1 and max_queue >= 0")
        self.max_concurrency, self.max_queue = max_concurrency, max_queue
        self._lock = threading.Lock()
        self._held = 0  # permits owned by a handler (pre-submit) or a worker
        self._queue: deque[_Waiter] = deque()
        self._pool = ThreadPoolExecutor(max_concurrency, thread_name_prefix="es-worker")
        self.inflight = 0  # submitted workers that have not finished
        self.peak_waiting = 0
        self.peak_inflight = 0  # observability + test evidence for the concurrency bound

    @property
    def waiting(self) -> int:
        return len(self._queue)

    @property
    def held(self) -> int:
        return self._held

    async def acquire(self, timeout: float) -> None:
        """Take a permit within `timeout` seconds. Raises Overloaded (queue full) or
        asyncio.TimeoutError. On any exception, no permit is held by the caller."""
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._held < self.max_concurrency and not self._queue:
                self._held += 1
                return
            if len(self._queue) >= self.max_queue:
                raise Overloaded
            waiter = _Waiter(loop)
            self._queue.append(waiter)
            self.peak_waiting = max(self.peak_waiting, len(self._queue))
        try:
            await asyncio.wait_for(waiter.fut, timeout)
        except BaseException:  # timeout or cancellation
            with self._lock:
                try:
                    self._queue.remove(waiter)
                    still_queued = True
                except ValueError:
                    still_queued = False
            if not still_queued and waiter.fut.done() and not waiter.fut.cancelled():
                self.release()  # granted at the moment we gave up: hand it on
            # if the grant is still in flight, _grant() sees the cancelled future and re-releases
            raise

    def release(self) -> None:
        """Give a permit back: to the oldest live waiter, else to the pool of free permits."""
        while True:
            with self._lock:
                waiter = self._queue.popleft() if self._queue else None
                if waiter is None:
                    self._held -= 1
                    return
            try:
                waiter.loop.call_soon_threadsafe(self._grant, waiter)
                return
            except RuntimeError:  # that client's event loop is closed: offer to the next waiter
                continue

    def _grant(self, waiter: _Waiter) -> None:
        if waiter.fut.done():  # gave up while the grant was in flight
            self.release()
        else:
            waiter.fut.set_result(True)

    def submit(self, fn: Callable[[], object]) -> asyncio.Future:
        """Hand a held permit to a worker thread. The caller must not release it afterwards."""
        loop = asyncio.get_running_loop()

        def run():
            try:
                return fn()
            finally:
                with self._lock:
                    self.inflight -= 1
                self.release()

        with self._lock:
            self.inflight += 1
            self.peak_inflight = max(self.peak_inflight, self.inflight)
        try:
            fut = loop.run_in_executor(self._pool, run)
            # a caller that gave up must not trigger "exception was never retrieved" noise
            fut.add_done_callback(lambda f: f.cancelled() or f.exception())
            return fut
        except BaseException:
            with self._lock:
                self.inflight -= 1
            raise  # the caller still owns the permit

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
