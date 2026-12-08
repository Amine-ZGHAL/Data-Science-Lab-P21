"""Synthetic request cancellation; no provider traffic or private fixtures."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
import http.client
import json
import socket
import threading
import time
import unittest
from unittest.mock import Mock, patch

from eth_harness.client import BASE_URL, SwissClient
from eth_harness.question_controls import (QuestionControls, RequestGroupRestarted,
                                          check_cancelled, controlled_call, job_scope,
                                          question_scope, register_cancel, request_group_scope,
                                          wait_if_paused)
from eth_harness.request_limiter import RateLimitedClient, RequestLimiter
from eth_harness.storage import HarnessError
from test_streaming_client import chunk, event


def eventually(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.005)
    raise AssertionError("Synthetic control state did not arrive.")


class QuestionControlTests(unittest.TestCase):
    def setUp(self):
        self.controls = QuestionControls()
        self.addCleanup(self.controls.close_job, "job")
        self.threads = []

    def launch(self, operation, question="synthetic-part", phase="solving"):
        output = {}
        def worker():
            try:
                with job_scope(self.controls, "job"), question_scope(question, phase):
                    output["result"] = operation()
            except BaseException as exc:
                output["exception"] = exc
        thread = threading.Thread(target=worker, daemon=True)
        self.threads.append(thread)
        thread.start()
        return thread, output

    def target(self, question="synthetic-part"):
        return eventually(lambda: next((entry for entry in self.controls.snapshot("job")
                                       if entry["question_id"] == question), None))

    def action(self, action, question="synthetic-part"):
        row = self.target(question)
        return self.controls.action("job", row["control_id"], action, row["revision"])

    def finish(self, thread, output):
        thread.join(3)
        self.assertFalse(thread.is_alive(), "Synthetic request worker remained blocked.")
        if "exception" in output:
            raise output["exception"]
        return output["result"]

    def test_stop_isolates_questions_and_preserves_other_response(self):
        releases = {name: threading.Event() for name in ("a", "b")}
        starts = {name: threading.Event() for name in ("a", "b")}
        calls = {name: 0 for name in ("a", "b")}
        def call(name):
            calls[name] += 1
            if calls[name] == 1:
                with register_cancel(releases[name].set):
                    starts[name].set()
                    self.assertTrue(releases[name].wait(3))
                    check_cancelled()
            return name
        first = self.launch(lambda: controlled_call(lambda: call("a")), "a")
        second = self.launch(lambda: controlled_call(lambda: call("b")), "b")
        self.assertTrue(starts["a"].wait(3) and starts["b"].wait(3))
        self.action("stop", "a")
        eventually(lambda: self.target("a")["state"] == "stopped")
        self.assertEqual(calls, {"a": 1, "b": 1})
        self.assertEqual(self.target("b")["state"], "running")
        releases["b"].set()
        self.assertEqual(self.finish(*second), "b")
        self.action("restart", "a")
        self.assertEqual(self.finish(*first), "a")
        self.assertEqual(calls, {"a": 2, "b": 1})
        self.assertEqual(self.controls.snapshot("job"), [])

    def test_restart_waits_for_every_old_vote_and_never_overlaps(self):
        entered = [threading.Event() for _ in range(3)]
        release = [threading.Event() for _ in range(3)]
        cancelled = [threading.Event() for _ in range(3)]
        calls = [0, 0, 0]
        def vote(index):
            def request():
                calls[index] += 1
                if calls[index] == 1:
                    with register_cancel(cancelled[index].set):
                        entered[index].set()
                        self.assertTrue(release[index].wait(3))
                        check_cancelled()
                return index
            return controlled_call(request)
        def votes():
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = [executor.submit(copy_context().run, vote, index) for index in range(3)]
                return [future.result() for future in futures]
        worker = self.launch(votes, phase="grading")
        self.assertTrue(all(event.wait(3) for event in entered))
        self.action("restart")
        self.assertTrue(all(event.wait(3) for event in cancelled))
        self.assertEqual(self.target()["state"], "restarting")
        release[0].set()
        release[1].set()
        eventually(lambda: self.target()["active_calls"] == 1)
        self.assertEqual(calls, [1, 1, 1])
        release[2].set()
        self.assertEqual(self.finish(*worker), [0, 1, 2])
        self.assertEqual(calls, [2, 2, 2])

    def test_stop_after_response_keeps_it_and_pauses_scope_exit(self):
        returned, exit_scope = threading.Event(), threading.Event()
        calls = []
        def work():
            result = controlled_call(lambda: calls.append("once") or "saved-response")
            returned.set()
            self.assertTrue(exit_scope.wait(3))
            return result
        worker = self.launch(work)
        self.assertTrue(returned.wait(3))
        self.action("stop")
        exit_scope.set()
        self.assertEqual(self.target()["state"], "stopped")
        self.assertTrue(worker[0].is_alive())
        self.action("restart")
        self.assertEqual(self.finish(*worker), "saved-response")
        self.assertEqual(calls, ["once"])

    def test_queued_stop_releases_limiter_ticket_without_sending(self):
        now = [0.0]
        limiter = RequestLimiter(1, 1000, clock=lambda: now[0], spacing_seconds=0)
        limiter.acquire()
        calls = []
        class Client:
            def complete(self, messages, max_tokens=None):
                calls.append("sent")
                return "answer"
        client = RateLimitedClient(Client(), limiter)
        worker = self.launch(lambda: client.complete([]))
        eventually(lambda: limiter.snapshot()["waiting"] == 1)
        self.action("stop")
        eventually(lambda: self.target()["state"] == "stopped")
        self.assertEqual(limiter.snapshot()["waiting"], 0)
        self.assertEqual(calls, [])
        now[0] = 1001
        self.action("restart")
        self.assertEqual(self.finish(*worker), "answer")
        self.assertEqual(calls, ["sent"])
        self.assertEqual(limiter.snapshot()["requests_in_window"], 1)

    def test_stale_action_and_wrong_job_cannot_restart_twice(self):
        entered, release = threading.Event(), threading.Event()
        def work():
            entered.set()
            self.assertTrue(release.wait(3))
            wait_if_paused()
            return "done"
        worker = self.launch(work)
        self.assertTrue(entered.wait(3))
        row = self.target()
        with self.assertRaises(HarnessError):
            self.controls.action("other-job", row["control_id"], "stop", row["revision"])
        self.controls.action("job", row["control_id"], "stop", row["revision"])
        with self.assertRaises(HarnessError):
            self.controls.action("job", row["control_id"], "restart", row["revision"])
        restart = self.action("restart")
        self.assertEqual(restart["manual_restarts"], 1)
        with self.assertRaises(HarnessError):
            self.controls.action("job", row["control_id"], "restart", restart["revision"] - 1)
        self.assertEqual(self.target()["manual_restarts"], 1)
        release.set()
        self.assertEqual(self.finish(*worker), "done")
        with self.assertRaises(HarnessError):
            self.controls.action("job", row["control_id"], "restart", restart["revision"])

    def test_ordinary_exception_and_nested_calls_are_not_retried(self):
        calls = []
        def fail():
            calls.append("once")
            raise ValueError("Synthetic failure")
        thread, output = self.launch(lambda: controlled_call(lambda: controlled_call(fail)))
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(output["exception"], ValueError)
        self.assertEqual(calls, ["once"])
        self.assertEqual(self.controls.snapshot("job"), [])

    def test_no_job_scope_keeps_legacy_behavior(self):
        calls = []
        with question_scope("unregistered", "solving"), register_cancel(lambda: calls.append("cancel")):
            wait_if_paused()
            check_cancelled()
            self.assertEqual(controlled_call(lambda: "answer"), "answer")
        self.assertEqual(calls, [])
        self.assertEqual(self.controls.snapshot("job"), [])

    def test_snapshot_contains_only_fixed_metadata(self):
        entered, release = threading.Event(), threading.Event()
        worker = self.launch(lambda: entered.set() or release.wait(3))
        self.assertTrue(entered.wait(3))
        self.assertEqual(set(self.target()), {"control_id", "question_id", "phase", "state", "revision",
                                             "manual_restarts", "interrupted_calls", "active_calls",
                                             "network_requests"})
        release.set()
        self.finish(*worker)

    def test_explicit_restart_releases_recoverable_group_without_resending(self):
        for stop_first in (False, True):
            with self.subTest(stop_first=stop_first):
                entered, release = threading.Event(), threading.Event()
                calls, cancellations = [], []

                def request():
                    calls.append("unfinished")
                    with register_cancel(release.set):
                        entered.set()
                        self.assertTrue(release.wait(3))
                        check_cancelled()
                    return "must-not-replace-saved-candidate"

                def operation():
                    with request_group_scope() as group:
                        # The selection owner invokes this only after a
                        # successful answer has been saved durably.
                        group.allow_restart_recovery()
                        group.allow_restart_recovery()
                        try:
                            controlled_call(request)
                        except RequestGroupRestarted:
                            cancellations.append("manual-recovery")
                        group.allow_restart_recovery()
                    # Leaving the group restores the ordinary controls for the
                    # judge/formatter, rather than poisoning later work.
                    return controlled_call(lambda: "saved-candidate")

                worker = self.launch(operation)
                self.assertTrue(entered.wait(3))
                if stop_first:
                    self.action("stop")
                    eventually(lambda: self.target()["state"] == "stopped")
                    self.assertTrue(worker[0].is_alive())
                self.action("restart")
                self.assertEqual(self.finish(*worker), "saved-candidate")
                self.assertEqual(calls, ["unfinished"])
                self.assertEqual(cancellations, ["manual-recovery"])

    def test_unarmed_group_restarts_request_normally(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        def request():
            calls.append("attempt")
            if len(calls) == 1:
                with register_cancel(release.set):
                    entered.set()
                    self.assertTrue(release.wait(3))
                    check_cancelled()
            return "fresh-answer"
        def operation():
            with request_group_scope():
                return controlled_call(request)
        worker = self.launch(operation)
        self.assertTrue(entered.wait(3))
        self.action("restart")
        self.assertEqual(self.finish(*worker), "fresh-answer")
        self.assertEqual(calls, ["attempt", "attempt"])

    def test_stop_shutdown_wakes_headers_body_and_stream_without_deadline(self):
        for mode in ("headers", "body", "stream", "json_stream"):
            with self.subTest(mode=mode):
                sockets, connections = [], []
                entered = threading.Event()
                completion = {"choices": [{"message": {"content": "synthetic-answer"}, "finish_reason": "stop"}]}
                streamed_answer = '{"score":1}' if mode == "json_stream" else "synthetic-answer"
                stream = ('data: ' + json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0,
                    "delta": {"content": streamed_answer}, "finish_reason": "stop"}]}) + '\n\n' +
                    'data: [DONE]\n\n').encode()
                payload = stream if "stream" in mode else json.dumps(completion).encode()
                class Connection:
                    def __init__(self, *args, **kwargs):
                        self.number = len(connections)
                        self.sock = None
                        self.headers = None
                        connections.append(self)
                    def connect(self):
                        self.sock, self.peer = socket.socketpair()
                        sockets.extend((self.sock, self.peer))
                    def request(self, method, path, body=None, headers=None):
                        self.headers = headers
                        content_type = b'text/event-stream' if "stream" in mode else b'application/json'
                        if self.number == 0:
                            if mode != "headers":
                                self.peer.sendall(b'HTTP/1.1 200 OK\r\nContent-Type: ' + content_type +
                                                  b'\r\nContent-Length: 100000\r\n\r\n')
                            if mode == "stream":
                                self.peer.sendall(event(chunk("Discard this old answer.")))
                            entered.set()
                        else:
                            self.peer.sendall(b'HTTP/1.1 200 OK\r\nContent-Type: ' + content_type +
                                              b'\r\nContent-Length: ' + str(len(payload)).encode() + b'\r\n\r\n' + payload)
                    def getresponse(self):
                        response = http.client.HTTPResponse(self.sock)
                        response.begin()
                        return response
                    def close(self):
                        if self.sock:
                            self.sock.close()
                client = RateLimitedClient(SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model"),
                                           RequestLimiter(100, 1, spacing_seconds=0))
                def invoke():
                    if mode == "json_stream":
                        return client.complete_json([{"role": "user", "content": "invented fixture"}],
                                                    validate=lambda value: value)
                    method = client.complete_stream if mode == "stream" else client.complete
                    return method([{"role": "user", "content": "invented fixture"}])
                try:
                    with patch('eth_harness.client.http.client.HTTPSConnection', Connection), \
                         patch('eth_harness.client.verified_ssl_context', return_value=object()):
                        worker = self.launch(invoke)
                        self.assertTrue(entered.wait(3))
                        self.assertEqual(len(self.target()["network_requests"]), 1)
                        if mode == "stream":
                            eventually(lambda: self.target()["network_requests"][0].get("can_accept_received_answer"))
                        self.action("stop")
                        eventually(lambda: self.target()["state"] == "stopped")
                        self.assertEqual(self.target()["network_requests"], [])
                        self.assertEqual(len(connections), 1)
                        self.assertEqual(self.target()["interrupted_calls"], 1)
                        self.action("restart")
                        self.assertEqual(self.finish(*worker).content, streamed_answer if "stream" in mode else "synthetic-answer")
                        self.assertEqual(len(connections), 2)
                finally:
                    for resource in sockets:
                        resource.close()

    @contextmanager
    def held_stream(self, delta, *, buffered_tail=b""):
        waiting, release = threading.Event(), threading.Event()
        lines = iter(event(delta).splitlines(keepends=True))
        tail = iter(buffered_tail.splitlines(keepends=True))
        response = Mock(status=200)
        response.getheader.side_effect = {"Content-Type": "text/event-stream"}.get

        def readline():
            line = next(lines, None)
            if line is not None:
                return line
            waiting.set()
            release.wait()
            return next(tail, b"")

        response.readline.side_effect = readline
        connection = Mock()
        connection.getresponse.return_value = response
        connection.sock.shutdown.side_effect = lambda *_: release.set()
        with patch("eth_harness.client.http.client.HTTPSConnection", return_value=connection), \
                patch("eth_harness.client.verified_ssl_context", return_value=object()):
            try:
                yield SwissClient(BASE_URL, "invented-key", "invented-model"), connection, waiting
            finally:
                release.set()

    def test_manually_accept_visible_answer_from_a_stream_waiting_for_more_data(self):
        visible = "  received answer\nsecond line"
        delta = chunk(visible, reasoning_content="private thoughts")
        late = event(chunk("late text after click", finish="stop"))
        with self.held_stream(delta, buffered_tail=late) as (client, connection, waiting):
            worker = self.launch(lambda: controlled_call(
                lambda: client.complete_stream([{"role": "user", "content": "synthetic"}])))
            self.assertTrue(waiting.wait(3))
            row = self.target()
            net = row["network_requests"][0]
            self.assertTrue(net["can_accept_received_answer"])
            self.assertNotIn("received answer", json.dumps(row))
            self.assertNotIn("private thoughts", json.dumps(row))
            for revision, request_id in ((row["revision"] + 1, net["request_id"]),
                                         (row["revision"], "0" * 32)):
                with self.assertRaises(HarnessError):
                    self.controls.action("job", row["control_id"], "accept_received", revision, request_id=request_id)
            connection.sock.shutdown.assert_not_called()
            self.controls.action("job", row["control_id"], "accept_received", row["revision"],
                                 request_id=net["request_id"])
            result = self.finish(*worker)
            self.assertEqual((result.content, result.finish_reason), (visible, "stream_interrupted"))
            with self.assertRaises(HarnessError):
                self.controls.action("job", row["control_id"], "accept_received", row["revision"],
                                     request_id=net["request_id"])
            connection.request.assert_called_once()
            connection.sock.settimeout.assert_called_once_with(None)

    def test_manual_accept_is_unavailable_for_reasoning_python_and_grading(self):
        for phase, delta in (("solving", chunk(reasoning_content="private thoughts")),
                             ("solving", chunk("<pyth")),
                             ("solving", chunk("<python>print(1)</python>")),
                             ("grading", chunk('{"score":'))):
            with self.subTest(phase=phase):
                with self.held_stream(delta) as (client, connection, waiting):
                    messages = [{"role": "user", "content": "synthetic"}]
                    def invoke():
                        if phase == "grading":
                            return client.complete_json(messages, validate=lambda score: score["score"])
                        return client.complete_stream(messages)
                    thread, output = self.launch(lambda: controlled_call(invoke), phase=phase)
                    self.assertTrue(waiting.wait(3))
                    row = self.target()
                    net = row["network_requests"][0]
                    self.assertFalse(net.get("can_accept_received_answer"))
                    with self.assertRaises(HarnessError):
                        self.controls.action("job", row["control_id"], "accept_received", row["revision"],
                                             request_id=net["request_id"])
                    connection.sock.shutdown.assert_not_called()
                    self.assertNotIn("result", output)
                thread.join(3)
                self.assertFalse(thread.is_alive())

    def test_stop_during_connect_sends_no_request_and_waits_for_unwind(self):
        entered, connect_release = threading.Event(), threading.Event()
        connections, sockets, sends = [], [], []
        payload = json.dumps({"choices": [{"message": {"content": "synthetic-answer"}, "finish_reason": "stop"}]}).encode()
        class Connection:
            def __init__(self, *args, **kwargs):
                self.number = len(connections)
                self.sock = None
                connections.append(self)
            def connect(self):
                if self.number == 0:
                    entered.set()
                    connect_release.wait(3)
                self.sock, self.peer = socket.socketpair()
                sockets.extend((self.sock, self.peer))
            def request(self, *args, **kwargs):
                sends.append(self.number)
                self.peer.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: ' + str(len(payload)).encode() + b'\r\n\r\n' + payload)
            def getresponse(self):
                response = http.client.HTTPResponse(self.sock)
                response.begin()
                return response
            def close(self):
                if self.sock:
                    self.sock.close()
        client = RateLimitedClient(SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model"),
                                   RequestLimiter(100, 1, spacing_seconds=0))
        try:
            with patch('eth_harness.client.http.client.HTTPSConnection', Connection), \
                 patch('eth_harness.client.verified_ssl_context', return_value=object()):
                worker = self.launch(lambda: client.complete([{"role": "user", "content": "invented fixture"}]))
                self.assertTrue(entered.wait(3))
                self.assertEqual(self.action("stop")["state"], "stopping")
                self.assertEqual(self.action("restart")["state"], "restarting")
                self.assertEqual(len(connections), 1)
                self.assertEqual(sends, [])
                connect_release.set()
                self.assertEqual(self.finish(*worker).content, "synthetic-answer")
                self.assertEqual(sends, [1])
        finally:
            connect_release.set()
            for resource in sockets:
                resource.close()


if __name__ == '__main__':
    unittest.main()
