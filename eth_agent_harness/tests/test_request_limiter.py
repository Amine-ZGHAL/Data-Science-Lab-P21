"""Offline virtual-clock tests of the shared UI request-start budget."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import threading
import unittest

from eth_harness.request_limiter import RateLimitedClient, RequestLimiter


class VirtualClock:
    def __init__(self, *, auto_advance=False):
        self.now = 0.0
        self.auto_advance = auto_advance
        self.condition = None
        self.monitor = threading.Condition()
        self.waited = set()

    def __call__(self):
        with self.monitor:
            return self.now

    def wait(self, condition, timeout):
        with self.monitor:
            self.condition = condition
            self.waited.add(threading.current_thread().name)
            self.monitor.notify_all()
        if self.auto_advance:
            if timeout is None:
                raise AssertionError("A sequential caller should have a timed wait.")
            with self.monitor:
                self.now += timeout
        else:
            condition.wait()

    def await_waiters(self, count):
        with self.monitor:
            if not self.monitor.wait_for(lambda: len(self.waited) >= count, timeout=3):
                raise AssertionError("Synthetic workers did not reach the request queue.")

    def advance(self, seconds):
        with self.monitor:
            self.now += seconds
            condition = self.condition
        if condition is not None:
            with condition:
                condition.notify_all()


def auto_advance_limiter():
    """Exercise the real shared quota without wall-clock waits in UI scenarios."""
    class Clock(VirtualClock):
        def wait(self, condition, timeout):
            if timeout is None:
                condition.wait()
            else:
                with self.monitor:
                    self.now += timeout
                condition.notify_all()

    clock = Clock()
    return RequestLimiter(clock=clock, wait=clock.wait)


class SyntheticClient:
    def __init__(self, model="synthetic-model", *, clock=None, error=False):
        self.model = model
        self.temperature = 0.25
        self.reasoning_effort = "low"
        self.timeout = 3600
        self.calls = []
        self.clock = clock or (lambda: 0)
        self.error = error

    def complete(self, messages, max_tokens=None):
        self.calls.append(("complete", self.clock(), messages, max_tokens))
        if self.error:
            raise ValueError("Synthetic request failure")
        return "synthetic-completion"

    def list_models(self):
        self.calls.append(("models", self.clock()))
        return [self.model]


class StreamingClient(SyntheticClient):
    def complete_json(self, messages, max_tokens=None, *, validate):
        self.calls.append(("stream", self.clock(), messages, max_tokens))
        validate({"synthetic": True})
        return "synthetic-json"


class RequestLimiterTests(unittest.TestCase):
    def test_default_budget_and_expiry_at_rolling_boundary(self):
        clock = VirtualClock(auto_advance=True)
        limiter = RequestLimiter(clock=clock, wait=clock.wait)
        for _ in range(10):
            limiter.acquire()
        self.assertEqual(clock(), 0)
        self.assertEqual(limiter.snapshot(), {
            "requests_per_minute": 10, "window_seconds": 60.0,
            "requests_in_window": 10, "waiting": 0, "retry_after_seconds": 60.0,
        })
        clock.advance(20)
        self.assertEqual(limiter.snapshot()["retry_after_seconds"], 40)
        limiter.acquire()
        self.assertEqual(clock(), 60)
        self.assertEqual(limiter.snapshot()["requests_in_window"], 1)

    def test_rolling_window_keeps_later_requests_when_earliest_expires(self):
        clock = VirtualClock(auto_advance=True)
        limiter = RequestLimiter(2, clock=clock, wait=clock.wait)
        limiter.acquire()
        clock.advance(10)
        limiter.acquire()
        limiter.acquire()
        self.assertEqual(clock(), 60)
        self.assertEqual(limiter.snapshot()["requests_in_window"], 2)
        limiter.acquire()
        self.assertEqual(clock(), 70)

    def test_global_budget_does_not_reset_between_models_or_request_types(self):
        clock = VirtualClock(auto_advance=True)
        limiter = RequestLimiter(2, clock=clock, wait=clock.wait)
        left_source = SyntheticClient("synthetic-left", clock=clock)
        right_source = StreamingClient("synthetic-right", clock=clock)
        left, right = RateLimitedClient(left_source, limiter), RateLimitedClient(right_source, limiter)
        self.assertEqual(left.list_models(), ["synthetic-left"])
        left.complete([{"role": "user", "content": "Synthetic question"}])
        right.complete_json([], validate=lambda value: self.assertTrue(value["synthetic"]))
        self.assertEqual([call[1] for call in left_source.calls], [0, 0])
        self.assertEqual([call[1] for call in right_source.calls], [60])

    def test_concurrent_request_starts_share_ten_slots_without_active_call_cap(self):
        clock = VirtualClock()
        limiter = RequestLimiter(clock=clock, wait=clock.wait)
        started = []
        monitor = threading.Condition()
        release = threading.Event()

        def request():
            limiter.acquire()
            with monitor:
                started.append(clock())
                monitor.notify_all()
            self.assertTrue(release.wait(5), "Synthetic calls were not released.")

        def await_starts(count):
            with monitor:
                self.assertTrue(monitor.wait_for(lambda: len(started) >= count, timeout=3))

        with ThreadPoolExecutor(max_workers=40) as pool:
            futures = [pool.submit(request) for _ in range(40)]
            try:
                await_starts(10)
                clock.await_waiters(30)
                self.assertEqual(limiter.snapshot()["waiting"], 30)
                self.assertEqual(len(started), 10)
                clock.advance(60)
                await_starts(20)
                self.assertEqual(limiter.snapshot()["waiting"], 20)
                clock.advance(60)
                await_starts(30)
                self.assertEqual(limiter.snapshot()["waiting"], 10)
                clock.advance(60)
                await_starts(40)
                self.assertEqual(Counter(started), {0.0: 10, 60.0: 10, 120.0: 10, 180.0: 10})
                self.assertEqual(limiter.snapshot()["waiting"], 0)
            finally:
                release.set()
                # Release any rate waiters too, so a failing assertion cannot hang the pool.
                for _ in range(4):
                    clock.advance(60)
            for future in futures:
                future.result(timeout=3)

    def test_waiting_threads_are_admitted_fifo(self):
        clock = VirtualClock()
        limiter = RequestLimiter(1, clock=clock, wait=clock.wait)
        limiter.acquire()
        admitted = []
        events = [threading.Event() for _ in range(4)]

        def request(index):
            limiter.acquire()
            admitted.append(index)
            events[index].set()

        threads = []
        try:
            for index in range(4):
                thread = threading.Thread(target=request, args=(index,), name=f"synthetic-{index}")
                threads.append(thread)
                thread.start()
                clock.await_waiters(index + 1)
            for index, event in enumerate(events):
                clock.advance(60)
                self.assertTrue(event.wait(3))
                self.assertEqual(admitted, list(range(index + 1)))
        finally:
            for _ in range(5):
                clock.advance(60)
            for thread in threads:
                thread.join(3)
        self.assertFalse(any(thread.is_alive() for thread in threads))

    def test_validation_rejects_invalid_limits_and_windows(self):
        for limit in (True, 0, -1, 1.5, "15"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                RequestLimiter(limit)
        for window in (True, 0, -1, float("inf"), float("nan"), "60"):
            with self.subTest(window=window), self.assertRaises(ValueError):
                RequestLimiter(window_seconds=window)

    def test_wait_notification_runs_once_outside_lock_and_cannot_cancel_request(self):
        clock = VirtualClock(auto_advance=True)
        limiter = RequestLimiter(1, clock=clock, wait=clock.wait)
        limiter.acquire()
        callbacks = []
        snapshot_finished = threading.Event()

        def notify():
            def snapshot():
                callbacks.append(limiter.snapshot()["waiting"])
                snapshot_finished.set()
            reader = threading.Thread(target=snapshot)
            reader.start()
            # A second thread can enter snapshot while this callback is running.
            if not snapshot_finished.wait(2):
                raise AssertionError("Progress callback held the limiter lock.")
            reader.join(2)
            raise RuntimeError("Synthetic progress error")

        limiter.acquire(notify)
        self.assertTrue(snapshot_finished.is_set())
        self.assertEqual(callbacks, [1])
        self.assertEqual(clock(), 60)

    def test_interrupted_wait_removes_ticket_and_does_not_block_successor(self):
        clock = VirtualClock(auto_advance=True)

        def interrupted_wait(condition, timeout):
            raise InterruptedError("Synthetic cancellation")

        limiter = RequestLimiter(1, clock=clock, wait=interrupted_wait)
        limiter.acquire()
        with self.assertRaises(InterruptedError):
            limiter.acquire()
        self.assertEqual(limiter.snapshot()["waiting"], 0)
        clock.advance(60)
        limiter.acquire()
        self.assertEqual(limiter.snapshot()["requests_in_window"], 1)


class RateLimitedClientTests(unittest.TestCase):
    def test_failed_call_consumes_its_slot_without_retry(self):
        clock = VirtualClock(auto_advance=True)
        limiter = RequestLimiter(1, clock=clock, wait=clock.wait)
        source = SyntheticClient(clock=clock, error=True)
        client = RateLimitedClient(source, limiter)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "Synthetic request failure"):
                client.complete([])
        self.assertEqual([call[1] for call in source.calls], [0, 60])

    def test_streaming_is_optional_and_charged_once_with_arguments_preserved(self):
        limiter = RequestLimiter()
        plain = RateLimitedClient(SyntheticClient(), limiter)
        self.assertFalse(hasattr(plain, "complete_json"))
        source = StreamingClient()
        client = RateLimitedClient(source, limiter)
        seen = []
        messages = [{"role": "user", "content": "Invented grading input"}]
        self.assertEqual(client.complete_json(messages, max_tokens=None, validate=seen.append), "synthetic-json")
        self.assertEqual(seen, [{"synthetic": True}])
        self.assertEqual(source.calls, [("stream", 0, messages, None)])
        self.assertEqual(limiter.snapshot()["requests_in_window"], 1)
        self.assertEqual((client.model, client.temperature, client.reasoning_effort, client.timeout),
                         ("synthetic-model", 0.25, "low", 3600))
        source.complete_json = None
        self.assertIsNone(client.complete_json)

    def test_start_callback_runs_after_admission_before_api_and_errors_are_isolated(self):
        clock = VirtualClock(auto_advance=True)
        limiter = RequestLimiter(1, clock=clock, wait=clock.wait)
        source = SyntheticClient(clock=clock)
        notifications = []

        def on_start():
            notifications.append(("start", clock(), len(source.calls)))
            raise ValueError("Synthetic display error")

        client = RateLimitedClient(source, limiter,
                                   on_wait=lambda: notifications.append(("wait", clock())),
                                   on_start=on_start)
        client.complete([])
        client.list_models()
        self.assertEqual(notifications, [("start", 0, 0), ("wait", 0), ("start", 60, 1)])
        self.assertEqual([call[1] for call in source.calls], [0, 60])


if __name__ == "__main__":
    unittest.main()
