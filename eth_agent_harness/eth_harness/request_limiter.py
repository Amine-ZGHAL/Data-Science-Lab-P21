"""One local rolling request budget shared by all UI inference clients."""

from __future__ import annotations

from collections import deque
from functools import wraps
import math
import threading
import time
from typing import Callable


class RequestLimiter:
    """Reserve request starts in FIFO order, without limiting active requests.

    A reservation is consumed even if the ensuing API request fails. Waiting
    happens before entering the client, so it does not use its socket timeout.
    ``wait`` is injectable for offline tests; it receives the locked Condition
    and the timeout, and must release/reacquire that lock like Condition.wait.
    """

    def __init__(
        self,
        requests_per_minute: int = 10,
        window_seconds: float = 60,
        *,
        clock: Callable[[], float] = time.monotonic,
        wait: Callable[[threading.Condition, float | None], object] | None = None,
    ) -> None:
        if type(requests_per_minute) is not int or requests_per_minute <= 0:
            raise ValueError("The request limit must be a positive integer.")
        if (type(window_seconds) not in (int, float)
                or not math.isfinite(window_seconds) or window_seconds <= 0):
            raise ValueError("The request window must be a positive finite number.")
        if not callable(clock) or (wait is not None and not callable(wait)):
            raise ValueError("A request limiter requires a clock and wait function.")
        self._limit = requests_per_minute
        self._window = float(window_seconds)
        self._clock = clock
        self._wait = wait if wait is not None else lambda condition, timeout: condition.wait(timeout)
        self._condition = threading.Condition()
        self._starts: deque[float] = deque()
        self._queue: deque[object] = deque()

    def _expire(self, now: float) -> None:
        while self._starts and self._starts[0] <= now - self._window:
            self._starts.popleft()

    def acquire(self, on_wait: Callable[[], object] | None = None) -> None:
        """Wait for one request start; notify a queued caller once, outside locks."""
        if on_wait is not None and not callable(on_wait):
            raise ValueError("The wait notification must be callable.")
        ticket = object()
        notified = False
        with self._condition:
            self._queue.append(ticket)
        try:
            while True:
                notify = None
                with self._condition:
                    now = self._clock()
                    self._expire(now)
                    if self._queue[0] is ticket and len(self._starts) < self._limit:
                        self._starts.append(now)
                        self._queue.popleft()
                        self._condition.notify_all()
                        return
                    if not notified and on_wait is not None:
                        notified = True
                        notify = on_wait
                    else:
                        timeout = (max(0.0, self._starts[0] + self._window - now)
                                   if len(self._starts) >= self._limit else None)
                        self._wait(self._condition, timeout)
                if notify is not None:
                    # A UI progress notification must not cancel a model call.
                    try:
                        notify()
                    except Exception:
                        pass
        except BaseException:
            with self._condition:
                self._queue.remove(ticket)
                self._condition.notify_all()
            raise

    def snapshot(self) -> dict:
        """Return queue counts only; never include clients, keys or payloads."""
        with self._condition:
            now = self._clock()
            self._expire(now)
            retry_after = (max(0.0, self._starts[0] + self._window - now)
                           if len(self._starts) >= self._limit else 0.0)
            return {
                "requests_per_minute": self._limit,
                "window_seconds": self._window,
                "requests_in_window": len(self._starts),
                "waiting": len(self._queue),
                "retry_after_seconds": retry_after,
            }


class RateLimitedClient:
    """Apply one shared budget while preserving the client's optional streaming."""

    def __init__(self, client, limiter: RequestLimiter, *, on_wait=None, on_start=None) -> None:
        if on_start is not None and not callable(on_start):
            raise ValueError("The request-start notification must be callable.")
        self._client = client
        self._limiter = limiter
        self._on_wait = on_wait
        self._on_start = on_start

    def _admit(self) -> None:
        self._limiter.acquire(self._on_wait)
        if self._on_start is not None:
            try:
                self._on_start()
            except Exception:
                pass

    def complete(self, messages: list[dict], max_tokens: int | None = None):
        self._admit()
        return self._client.complete(messages, max_tokens=max_tokens)

    def list_models(self):
        self._admit()
        return self._client.list_models()

    def __getattr__(self, name):
        value = getattr(self._client, name)
        if name != "complete_json" or not callable(value):
            return value

        @wraps(value)
        def complete_json(*args, **kwargs):
            self._admit()
            return value(*args, **kwargs)

        return complete_json
