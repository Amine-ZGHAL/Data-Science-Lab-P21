"""Content-free transport progress using synthetic requests only."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime
import io
import json
import threading
import unittest
from unittest.mock import Mock, patch

from eth_harness.client import BASE_URL, ClientError, SwissClient
from eth_harness.question_controls import (QuestionControls, job_scope,
    network_request_scope, question_scope, record_network_activity)
from eth_harness.storage import HarnessError


class NetworkActivityTests(unittest.TestCase):
    def setUp(self):
        self.controls = QuestionControls()
        self.addCleanup(self.controls.close_job, "synthetic-job")

    def requests(self):
        return self.controls.snapshot("synthetic-job")[0]["network_requests"]

    def test_clocks_and_byte_totals_are_content_free_and_cleaned_up(self):
        with job_scope(self.controls, "synthetic-job"), question_scope("invented-part", "solving"), \
                patch("eth_harness.question_controls.time.monotonic", return_value=100) as clock:
            with network_request_scope():
                first = self.requests()[0]
                self.assertEqual(first["transport_phase"], "tls_setup")
                self.assertEqual(first["elapsed_seconds"], 0)
                self.assertEqual(first["received_bytes"], 0)
                clock.return_value = 104
                record_network_activity("read_body", received_bytes=7)
                clock.return_value = 106
                record_network_activity("read_body", received_bytes=11)
                clock.return_value = 110
                row = self.requests()[0]
                self.assertEqual(set(row), {"request_id", "started_at", "last_activity_at",
                    "elapsed_seconds", "idle_seconds", "transport_phase", "received_bytes"})
                self.assertEqual(row["request_id"], first["request_id"])
                self.assertEqual(row["elapsed_seconds"], 10)
                self.assertEqual(row["idle_seconds"], 4)
                self.assertEqual(row["received_bytes"], 18)
                self.assertIsNotNone(datetime.fromisoformat(row["started_at"]).tzinfo)
                self.assertIsNotNone(datetime.fromisoformat(row["last_activity_at"]).tzinfo)
            self.assertEqual(self.requests(), [])
            with self.assertRaisesRegex(RuntimeError, "invented"):
                with network_request_scope():
                    raise RuntimeError("invented")
            self.assertEqual(self.requests(), [])

    def test_progress_rejects_nonfixed_metadata(self):
        for phase, count in (("private-body", 1), ([], 1), ("read_body", True),
                             ("read_body", -1), ("read_body", "private-body")):
            with self.subTest(phase=phase, count=count), self.assertRaises(HarnessError):
                record_network_activity(phase, received_bytes=count)

    def test_concurrent_physical_requests_are_separate(self):
        entered = threading.Barrier(3)
        release = threading.Event()
        def request(size):
            with network_request_scope():
                record_network_activity("read_body", received_bytes=size)
                entered.wait(3)
                self.assertTrue(release.wait(3))
        with job_scope(self.controls, "synthetic-job"), question_scope("invented-part", "solving"), \
                ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(copy_context().run, request, size) for size in (7, 11)]
            try:
                entered.wait(3)
                rows = self.requests()
                self.assertEqual(len({row["request_id"] for row in rows}), 2)
                self.assertEqual(sorted(row["received_bytes"] for row in rows), [7, 11])
            finally:
                release.set()
            for future in futures:
                future.result(3)
            self.assertEqual(self.requests(), [])

    def test_stream_records_every_line_including_keepalive_without_content(self):
        canary = "invented-private-response-canary"
        lines = [b": synthetic keepalive\n", b"\n", ("data: " + json.dumps({
            "object": "chat.completion.chunk", "choices": [{"index": 0,
            "delta": {"content": canary}, "finish_reason": "stop"}]}) + "\n").encode(),
            b"\n", b"data: [DONE]\n", b"\n"]
        body = io.BytesIO(b"".join(lines))
        response = Mock(status=200)
        response.getheader.side_effect = {"Content-Type": "text/event-stream"}.get
        response.readline.side_effect = body.readline
        connection = Mock()
        connection.getresponse.return_value = response
        snapshots = []
        def record(phase, *, received_bytes=0):
            record_network_activity(phase, received_bytes=received_bytes)
            snapshots.append(self.requests()[0])
        with job_scope(self.controls, "synthetic-job"), question_scope("invented-part", "solving"), \
                patch("eth_harness.client.http.client.HTTPSConnection", return_value=connection), \
                patch("eth_harness.client.verified_ssl_context", return_value=object()), \
                patch("eth_harness.client.record_network_activity", side_effect=record):
            result = SwissClient(BASE_URL, "invented-key", "invented-model").complete_stream(
                [{"role": "user", "content": "invented-prompt-canary"}])
            self.assertEqual(result.content, canary)
            self.assertEqual(self.requests(), [])
        self.assertEqual([row["received_bytes"] for row in snapshots if row["received_bytes"]],
                         [sum(map(len, lines[:index])) for index in range(1, len(lines) + 1)])
        self.assertEqual(len({row["request_id"] for row in snapshots}), 1)
        wire = json.dumps(snapshots)
        for private in (canary, "invented-key", "invented-model", "invented-prompt-canary"):
            self.assertNotIn(private, wire)
        connection.sock.settimeout.assert_called_once_with(None)

    def test_nonstream_completion_and_http_error_clean_up_activity(self):
        response = Mock(status=200)
        response.getheader.return_value = None
        raw = json.dumps({"data": [{"id": "invented-model"}]}).encode()
        response.read.return_value = raw
        connection = Mock()
        connection.getresponse.return_value = response
        counts = []
        def record(phase, *, received_bytes=0):
            record_network_activity(phase, received_bytes=received_bytes)
            if received_bytes:
                counts.append(self.requests()[0]["received_bytes"])
        with job_scope(self.controls, "synthetic-job"), question_scope("invented-part", "solving"), \
                patch("eth_harness.client.http.client.HTTPSConnection", return_value=connection), \
                patch("eth_harness.client.verified_ssl_context", return_value=object()), \
                patch("eth_harness.client.record_network_activity", side_effect=record):
            client = SwissClient(BASE_URL, "invented-key", "invented-model")
            self.assertEqual(client.list_models(), ["invented-model"])
            self.assertEqual(counts, [len(raw)])
            self.assertEqual(self.requests(), [])
            response.status = 429
            response.getheader.side_effect = {"Retry-After": "12"}.get
            with self.assertRaises(ClientError) as caught:
                client.list_models()
            self.assertEqual(caught.exception.retry_after_seconds, 12)
            self.assertEqual(self.requests(), [])


if __name__ == "__main__":
    unittest.main()
