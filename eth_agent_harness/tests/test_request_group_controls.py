"""Owned candidate-group cancellation with synthetic resources only."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import socket
import threading
import time
import unittest

from eth_harness.question_controls import (QuestionControls, check_cancelled, controlled_call,
    job_scope, question_scope, register_cancel, request_group_scope, wait_if_paused)
from eth_harness.request_limiter import RateLimitedClient, RequestLimiter
from eth_harness.storage import HarnessError


def eventually(predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if value := predicate():
            return value
        time.sleep(.005)
    raise AssertionError("Synthetic worker did not reach its expected state.")


class RequestGroupControlsTests(unittest.TestCase):
    def setUp(self):
        self.controls = QuestionControls()
        self.addCleanup(self.controls.close_job, "synthetic-job")

    def target(self, identifier):
        return eventually(lambda: next((row for row in self.controls.snapshot("synthetic-job")
                                       if row["question_id"] == identifier), None))

    def launch(self, operation):
        result = {}
        def run():
            try:
                result["value"] = operation()
            except BaseException as exc:
                result["error"] = exc
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, result

    def finish(self, thread, result):
        thread.join(3)
        self.assertFalse(thread.is_alive(), "Owned synthetic worker did not exit.")
        return result

    def test_abort_wakes_user_paused_siblings_without_resuming_or_affecting_other_question(self):
        group_ready = threading.Event()
        started = [threading.Event(), threading.Event()]
        released = [threading.Event(), threading.Event()]
        holder, calls = {}, [0, 0]
        other_started, other_release = threading.Event(), threading.Event()
        def other():
            with job_scope(self.controls, "synthetic-job"), question_scope("other", "solving"):
                def request():
                    with register_cancel(other_release.set):
                        other_started.set()
                        self.assertTrue(other_release.wait(3))
                        check_cancelled()
                    return "kept"
                return controlled_call(request)
        other_worker = self.launch(other)
        def selected():
            with job_scope(self.controls, "synthetic-job"), question_scope("selected", "solving"), request_group_scope() as group:
                holder["group"] = group
                def candidate(index):
                    def request():
                        calls[index] += 1
                        with register_cancel(released[index].set):
                            started[index].set()
                            self.assertTrue(released[index].wait(3))
                            check_cancelled()
                    return controlled_call(request)
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [executor.submit(copy_context().run, candidate, index) for index in range(2)]
                    group_ready.set()
                    return [future.result() for future in futures]
        worker = self.launch(selected)
        try:
            self.assertTrue(group_ready.wait(3) and other_started.wait(3))
            self.assertTrue(all(event.wait(3) for event in started))
            row = self.target("selected")
            self.controls.action("synthetic-job", row["control_id"], "stop", row["revision"])
            eventually(lambda: self.target("selected")["state"] == "stopped")
            holder["group"].abort()
            outcome = self.finish(*worker)
            self.assertIsInstance(outcome["error"], HarnessError)
            self.assertEqual(calls, [1, 1])
            self.assertFalse(other_release.is_set())
            self.assertEqual(self.target("other")["state"], "running")
        finally:
            holder.get("group") and holder["group"].abort()
            other_release.set()
        self.assertEqual(self.finish(*other_worker)["value"], "kept")

    def test_abort_removes_only_its_queued_limiter_ticket_and_sends_no_request(self):
        limiter = RequestLimiter(1, 3600, spacing_seconds=3600)
        limiter.acquire()
        sends, holder = [], {}
        class Client:
            def complete(self, *args, **kwargs):
                sends.append(True)
                return "unexpected"
        def work():
            with request_group_scope() as group:
                holder["group"] = group
                return RateLimitedClient(Client(), limiter).complete([])
        worker = self.launch(work)
        eventually(lambda: limiter.snapshot()["waiting"] == 1)
        holder["group"].abort()
        self.assertIsInstance(self.finish(*worker)["error"], HarnessError)
        self.assertEqual(limiter.snapshot()["waiting"], 0)
        self.assertEqual(sends, [])

    def test_abort_shuts_down_only_owned_socket_without_a_network_deadline(self):
        owned, peer = socket.socketpair()
        unrelated, unrelated_peer = socket.socketpair()
        self.addCleanup(owned.close); self.addCleanup(peer.close)
        self.addCleanup(unrelated.close); self.addCleanup(unrelated_peer.close)
        entered, holder = threading.Event(), {}
        def work():
            with request_group_scope() as group:
                holder["group"] = group
                def receive():
                    with register_cancel(lambda: owned.shutdown(socket.SHUT_RDWR)):
                        entered.set()
                        return owned.recv(1)
                return controlled_call(receive)
        worker = self.launch(work)
        self.assertTrue(entered.wait(3))
        self.assertIsNone(owned.gettimeout())
        holder["group"].abort()
        self.assertIsInstance(self.finish(*worker)["error"], HarnessError)
        unrelated_peer.sendall(b"x")
        self.assertEqual(unrelated.recv(1), b"x")

    def test_abort_is_terminal_and_does_not_replace_original_coordination_exception(self):
        calls = []
        error = RuntimeError("synthetic persistence failure")
        with self.assertRaises(RuntimeError) as raised:
            with request_group_scope() as group:
                raise error
        self.assertIs(raised.exception, error)
        with self.assertRaises(HarnessError):
            group.check()
        with request_group_scope() as current:
            current.abort(); current.abort()
            for operation in (lambda: controlled_call(lambda: calls.append(True)), wait_if_paused, check_cancelled):
                with self.assertRaises(HarnessError):
                    operation()
        self.assertEqual(calls, [])

    def test_successful_scope_never_cancels_and_nested_scope_inherits_abort(self):
        cancelled = []
        with request_group_scope():
            with register_cancel(lambda: cancelled.append("unexpected")):
                self.assertEqual(controlled_call(lambda: "answer"), "answer")
        self.assertEqual(cancelled, [])
        with request_group_scope() as parent:
            with request_group_scope():
                with register_cancel(lambda: cancelled.append("child")):
                    parent.abort()
                    with self.assertRaises(HarnessError):
                        check_cancelled()
        self.assertEqual(cancelled, ["child"])

    def test_identical_callback_registrations_remain_independently_owned(self):
        cancelled = []
        def shared_wake():
            cancelled.append("wake")
        with request_group_scope() as group:
            with register_cancel(shared_wake):
                with register_cancel(shared_wake):
                    pass
                group.abort()
        self.assertEqual(cancelled, ["wake"])


if __name__ == "__main__":
    unittest.main()
