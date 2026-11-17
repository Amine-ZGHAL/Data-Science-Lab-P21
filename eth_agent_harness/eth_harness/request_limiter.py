"""Paced request admission and shared provider cooldown, before socket timeouts."""

from __future__ import annotations

from collections import deque
from functools import wraps
import math
import threading
import time
from typing import Callable

from .client import ClientError
from .question_controls import check_cancelled, controlled_call, register_cancel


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
        spacing_seconds: float | None = None,
        shared_schedule=None,
    ) -> None:
        if type(requests_per_minute) is not int or requests_per_minute <= 0:
            raise ValueError("The request limit must be a positive integer.")
        if (type(window_seconds) not in (int, float)
                or not math.isfinite(window_seconds) or window_seconds <= 0):
            raise ValueError("The request window must be a positive finite number.")
        if not callable(clock) or (wait is not None and not callable(wait)):
            raise ValueError("A request limiter requires a clock and wait function.")
        if spacing_seconds is None:
            # 6.5 seconds at 10/min leaves headroom around provider windows.
            spacing_seconds = window_seconds / requests_per_minute * (13 / 12)
        if (type(spacing_seconds) not in (int, float)
                or not math.isfinite(spacing_seconds) or spacing_seconds < 0):
            raise ValueError("Request spacing must be finite and nonnegative.")
        self._limit = requests_per_minute
        self._window = float(window_seconds)
        self._spacing = float(spacing_seconds)
        self._shared = shared_schedule
        self._clock = clock
        self._wait = wait if wait is not None else lambda condition, timeout: condition.wait(timeout)
        self._condition = threading.Condition()
        self._starts: deque[float] = deque()
        self._queue: deque[object] = deque()
        self._next_start = 0.0
        self._cooldown_until = 0.0
        self._last_rejection = float("-inf")
        self._backoff = 0.0
        self._rejections = 0

    def _expire(self, now: float) -> None:
        while self._starts and self._starts[0] <= now - self._window:
            self._starts.popleft()

    def _delay(self, now):
        window_delay = (self._starts[0] + self._window - now
                        if len(self._starts) >= self._limit else 0.0)
        return max(0.0, window_delay, self._next_start - now, self._cooldown_until - now)

    def _wake_waiters(self):
        with self._condition:
            self._condition.notify_all()

    def acquire(self, on_wait: Callable[[], object] | None = None) -> float:
        """Wait for one request start; notify a queued caller once, outside locks."""
        if on_wait is not None and not callable(on_wait):
            raise ValueError("The wait notification must be callable.")
        ticket = object()
        notified = False
        with self._condition:
            self._queue.append(ticket)
        try:
            with register_cancel(self._wake_waiters):
                while True:
                    check_cancelled()
                    notify = None
                    with self._condition:
                        check_cancelled()
                        now = self._clock()
                        self._expire(now)
                        delay = self._delay(now)
                        if self._queue[0] is ticket and delay <= 0 and self._shared is not None:
                            delay = self._shared.try_acquire(self._spacing)
                        if self._queue[0] is ticket and delay <= 0:
                            self._starts.append(now)
                            self._next_start = now + self._spacing
                            self._queue.popleft()
                            self._condition.notify_all()
                            return now
                        if not notified and on_wait is not None:
                            notified = True
                            notify = on_wait
                        else:
                            timeout = delay if delay > 0 else None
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

    def rate_limited(self, retry_after_seconds=None):
        """A 429 pauses every caller, not just the worker that was rejected."""
        with self._condition:
            now = self._clock()
            self._rejections += 1
            # Concurrent rejections from the same burst share one backoff step.
            if now >= self._cooldown_until:
                self._backoff = min(300.0, max(60.0, self._backoff * 2))
            delay = self._backoff
            if (type(retry_after_seconds) in (int, float)
                    and math.isfinite(retry_after_seconds) and retry_after_seconds >= 0):
                delay = max(delay, retry_after_seconds)
            self._last_rejection = now
            self._cooldown_until = max(self._cooldown_until, now + delay)
            if self._shared is not None:
                self._shared.defer(delay)
            self._condition.notify_all()

    def succeeded(self, started):
        with self._condition:
            # An older in-flight success must not erase a newer rejection.
            if started > self._last_rejection:
                self._backoff = 0.0

    def snapshot(self) -> dict:
        """Return queue counts only; never include clients, keys or payloads."""
        with self._condition:
            now = self._clock()
            self._expire(now)
            shared = self._shared.snapshot() if self._shared is not None else {}
            retry_after = max(self._delay(now), shared.get("retry_after_seconds", 0.0))
            return {
                "requests_per_minute": self._limit,
                "window_seconds": self._window,
                "requests_in_window": len(self._starts),
                "waiting": len(self._queue),
                "retry_after_seconds": retry_after,
                "spacing_seconds": self._spacing,
                "cooldown_seconds": max(0.0, self._cooldown_until - now,
                                        shared.get("cooldown_seconds", 0.0)),
                "provider_rate_limits": self._rejections,
                "shared_across_processes": self._shared is not None,
            }


class RateLimitedClient:
    """Apply one shared budget while preserving the client's optional streaming."""

    def __init__(self, client, limiter: RequestLimiter, *, on_wait=None, on_start=None) -> None:
        if on_start is not None and not callable(on_start):
            raise ValueError("The request-start notification must be callable.")
        # UI clients reuse their process-wide queue without charging both the
        # factory wrapper and the UI wrapper for the same actual HTTP request.
        self._client = client._client if isinstance(client, RateLimitedClient) else client
        self._limiter = limiter
        self._on_wait = on_wait
        self._on_start = on_start

    def _admit(self) -> float:
        started = self._limiter.acquire(self._on_wait)
        if self._on_start is not None:
            try:
                self._on_start()
            except Exception:
                pass
        return started

    def _call(self, method, *args, **kwargs):
        return controlled_call(lambda: self._paced_call(method, *args, **kwargs))

    def _paced_call(self, method, *args, **kwargs):
        while True:
            started = self._admit()
            check_cancelled()
            try:
                result = method(*args, **kwargs)
            except ClientError as exc:
                if exc.http_status != 429:
                    raise
                self._limiter.rate_limited(exc.retry_after_seconds)
                # Rejected requests have no answer to grade. Re-enter admission
                # after cooldown without spending a solver/grade retry attempt.
                continue
            self._limiter.succeeded(started)
            return result

    def complete(self, messages: list[dict], max_tokens: int | None = None):
        return self._call(self._client.complete, messages, max_tokens=max_tokens)

    def complete_stream(self, messages: list[dict], max_tokens: int | None = None):
        return self._call(self._client.complete_stream, messages, max_tokens=max_tokens)

    def list_models(self):
        return self._call(self._client.list_models)

    def __getattr__(self, name):
        value = getattr(self._client, name)
        if name != "complete_json" or not callable(value):
            return value

        @wraps(value)
        def complete_json(*args, **kwargs):
            return self._call(value, *args, **kwargs)

        return complete_json
