"""Offline tests: no real credentials, benchmark content, or network calls."""

import http.client
import errno
import json
import os
import socket
import ssl
import unittest
from unittest.mock import MagicMock, call, patch

from eth_harness.client import (
    API_HOST, BASE_URL, DEFAULT_CONNECT_TIMEOUT, DEFAULT_RESPONSE_TIMEOUT,
    MACOS_CA_FILE, ClientError, EmptyAnswerError,
    SwissClient, verified_ssl_context,
)


class TLSContextTests(unittest.TestCase):
    def setUp(self):
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def test_empty_mac_trust_store_loads_system_bundle_without_weakening_tls(self):
        with patch("eth_harness.client.ssl.create_default_context", return_value=self.context), \
             patch("eth_harness.client.sys.platform", "darwin"), patch.dict(os.environ, {}, clear=True), \
             patch.object(self.context, "cert_store_stats", side_effect=[{"x509_ca": 0}, {"x509_ca": 128}]), \
             patch.object(self.context, "load_verify_locations") as load:
            self.assertIs(verified_ssl_context(), self.context)
            load.assert_called_once_with(cafile=MACOS_CA_FILE)
        self.assertTrue(self.context.check_hostname)
        self.assertEqual(self.context.verify_mode, ssl.CERT_REQUIRED)

    def test_existing_store_nonmac_and_explicit_overrides_remain_unchanged(self):
        cases = [("darwin", 128, {}), ("linux", 0, {}),
                 ("darwin", 0, {"SSL_CERT_FILE": "configured-by-user"}),
                 ("darwin", 0, {"SSL_CERT_DIR": "configured-by-user"}),
                 ("darwin", 0, {"SSL_CERT_FILE": ""})]
        for platform, count, environment in cases:
            with self.subTest(platform=platform, count=count, overrides=bool(environment)), \
                 patch("eth_harness.client.ssl.create_default_context", return_value=self.context), \
                 patch("eth_harness.client.sys.platform", platform), patch.dict(os.environ, environment, clear=True), \
                 patch.object(self.context, "cert_store_stats", return_value={"x509_ca": count}), \
                 patch.object(self.context, "load_verify_locations") as load:
                self.assertIs(verified_ssl_context(), self.context)
                load.assert_not_called()

    def test_missing_invalid_or_empty_system_bundle_fails_safely(self):
        for error in (FileNotFoundError("private diagnostic"), ssl.SSLError("private diagnostic"), None):
            with self.subTest(error=type(error).__name__), \
                 patch("eth_harness.client.ssl.create_default_context", return_value=self.context), \
                 patch("eth_harness.client.sys.platform", "darwin"), patch.dict(os.environ, {}, clear=True), \
                 patch.object(self.context, "cert_store_stats", return_value={"x509_ca": 0}), \
                 patch.object(self.context, "load_verify_locations", side_effect=error):
                with self.assertRaisesRegex(ClientError, "no usable trusted HTTPS certificates") as caught:
                    verified_ssl_context()
                self.assertNotIn("private", str(caught.exception))
                self.assertEqual(caught.exception.transport_error, "trust_store_unavailable")
                self.assertEqual(caught.exception.transport_phase, "tls_setup")


def completion_response(**updates):
    result = {
        "choices": [{"message": {"role": "assistant", "content": "Synthetic answer: 4."},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }
    result.update(updates)
    return result


class SwissClientTests(unittest.TestCase):
    def setUp(self):
        self.network = patch("eth_harness.client.http.client.HTTPSConnection")
        self.factory = self.network.start()
        self.addCleanup(self.network.stop)
        self.connection = self.factory.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.response.getheader.return_value = None
        self.set_response(completion_response())
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model")

    def set_response(self, value):
        self.response.read.return_value = json.dumps(value).encode()

    def complete(self):
        return self.client.complete([{"role": "user", "content": "Synthetic: 2 + 2?"}], 100)

    def test_completion_request_and_usage(self):
        result = self.complete()
        self.assertEqual(result.content, "Synthetic answer: 4.")
        self.assertEqual((result.input_tokens, result.output_tokens), (12, 6))
        self.assertEqual(result.finish_reason, "stop")
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("POST", "/v1/chat/completions"))
        payload = json.loads(kwargs["body"])
        self.assertEqual(payload["model"], "synthetic-model")
        self.assertEqual(payload["max_tokens"], 100)
        self.assertFalse(payload["stream"])
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer synthetic-test-key")
        self.response.read.assert_called_once_with()
        self.connection.close.assert_called_once()

    def test_default_connection_and_response_waits_are_unlimited(self):
        self.complete()
        self.assertIsNone(DEFAULT_CONNECT_TIMEOUT)
        self.assertIsNone(DEFAULT_RESPONSE_TIMEOUT)
        self.assertIsNone(self.factory.call_args.kwargs["timeout"])
        self.connection.connect.assert_called_once_with()
        self.connection.sock.settimeout.assert_called_once_with(None)
        events = self.connection.mock_calls
        self.assertLess(events.index(call.connect()), events.index(call.sock.settimeout(None)))
        self.assertLess(events.index(call.sock.settimeout(None)),
                        next(i for i, event in enumerate(events) if event[0] == "request"))

    def test_output_budget_has_no_app_ceiling_and_is_sent_unchanged_once(self):
        for budget in (65536, 1_000_001):
            with self.subTest(budget=budget):
                self.factory.reset_mock()
                self.client.complete([{"role": "user", "content": "Synthetic: 2 + 2?"}], budget)
                payload = json.loads(self.connection.request.call_args.kwargs["body"])
                self.assertEqual(payload["max_tokens"], budget)
                self.factory.assert_called_once()
                self.connection.request.assert_called_once()

    def test_output_budget_requires_positive_integer_before_network(self):
        for budget in (True, False, 0, -1, 512.5, "65536"):
            with self.subTest(budget=budget), self.assertRaisesRegex(ClientError, "positive integer"):
                self.client.complete([{"role": "user", "content": "Synthetic: 2 + 2?"}], budget)
        self.factory.assert_not_called()

    def test_default_output_budget_is_omitted_from_the_wire_request(self):
        for options in ({}, {"max_tokens": None}):
            with self.subTest(options=options):
                self.client.complete([{"role": "user", "content": "Synthetic: 2 + 2?"}], **options)
                payload = json.loads(self.connection.request.call_args.kwargs["body"])
                self.assertNotIn("max_tokens", payload)
                self.assertNotIn("max_completion_tokens", payload)

    def test_explicit_glm_reasoning_effort_is_sent_once(self):
        for model in ("CSCS-Inference/zai-org/GLM-5.3", "CSCS-Inference/zai-org/GLM-5.3-Flash",
                      "RCP-AIaaS/zai-org/GLM-5.3-Flash"):
            for effort in ("low", "high", "max"):
                with self.subTest(model=model, effort=effort):
                    self.factory.reset_mock()
                    self.client = SwissClient(BASE_URL, "synthetic-test-key", model, reasoning_effort=effort)
                    self.complete()
                    payload = json.loads(self.connection.request.call_args.kwargs["body"])
                    self.assertEqual(payload["reasoning_effort"], effort)
                    self.assertEqual(payload["model"], model)
                    self.assertEqual(self.client.reasoning_effort, effort)
                    self.factory.assert_called_once()
                    self.connection.request.assert_called_once()

    def test_glm_reasoning_default_is_omitted_and_model_match_is_case_insensitive(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "CSCS-Inference/zai-org/GLM-5.3")
        self.complete()
        payload = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertNotIn("reasoning_effort", payload)
        self.assertIsNone(self.client.reasoning_effort)
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "glm-5.3", reasoning_effort="low")
        self.complete()
        payload = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertEqual(payload["reasoning_effort"], "low")

    def test_invalid_reasoning_effort_or_unsupported_model_fail_before_network(self):
        for effort in ("", "medium", "LOW", "none", True, 1, [], {}):
            with self.subTest(effort_type=type(effort).__name__), self.assertRaisesRegex(ClientError, "Reasoning effort"):
                SwissClient(BASE_URL, "synthetic-test-key", "glm-5.3", reasoning_effort=effort)
        for model in ("synthetic-model", "CSCS-Inference/zai-org/GLM-5", "GLM-5.3-other", "GLM-5.3/suffix",
                      "GLM-5.3-Flash-other", "GLM-5.3-Flash/suffix"):
            with self.subTest(model=model), self.assertRaisesRegex(ClientError, "only for GLM-5.3"):
                SwissClient(BASE_URL, "synthetic-test-key", model, reasoning_effort="low")
        self.factory.assert_not_called()

    def test_configured_response_timeout_preserves_positional_compatibility(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", 0, 1200,
                                  connect_timeout=12)
        self.complete()
        self.assertEqual(self.client.timeout, 1200)
        self.assertEqual(self.client.connect_timeout, 12)
        self.assertEqual(self.factory.call_args.kwargs["timeout"], 12)
        self.connection.sock.settimeout.assert_called_once_with(1200)

    def test_explicit_timeout_values_have_no_local_ceiling(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model",
                                  timeout=86400, connect_timeout=7200)
        self.complete()
        self.assertEqual(self.factory.call_args.kwargs["timeout"], 7200)
        self.connection.sock.settimeout.assert_called_once_with(86400)

    def test_upstream_timeout_with_unlimited_local_wait_is_safe(self):
        self.response.read.side_effect = TimeoutError("synthetic-test-key private prompt")
        with self.assertRaisesRegex(ClientError, "timed out while waiting for the response") as caught:
            self.complete()
        self.assertNotIn("socket limit", str(caught.exception))
        self.assertNotIn("private", str(caught.exception))
        self.assertEqual(caught.exception.code, "timeout")
        self.connection.request.assert_called_once()
        self.connection.close.assert_called_once()

    def test_connect_timeout_stops_before_credentials_and_never_retries(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", connect_timeout=30)
        self.connection.connect.side_effect = TimeoutError("synthetic-test-key private prompt")
        with self.assertRaisesRegex(ClientError, "establishing HTTPS.*30-second socket limit") as caught:
            self.complete()
        self.assertNotIn("synthetic-test-key", str(caught.exception))
        self.assertNotIn("private", str(caught.exception))
        self.assertIn("No retry was attempted", str(caught.exception))
        self.assertTrue(caught.exception.__suppress_context__)
        self.factory.assert_called_once()
        self.connection.connect.assert_called_once()
        self.connection.request.assert_not_called()
        self.connection.getresponse.assert_not_called()
        self.connection.sock.settimeout.assert_not_called()
        self.connection.close.assert_called_once()

    def test_send_and_response_timeouts_identify_phase_without_retry_or_private_details(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", timeout=3600)
        for method, phase in ((self.connection.request, "sending the request"),
                              (self.connection.getresponse, "waiting for the response"),
                              (self.response.read, "waiting for the response")):
            with self.subTest(phase=phase, method=method._mock_name):
                self.factory.reset_mock()
                method.side_effect = TimeoutError("synthetic-test-key private prompt")
                try:
                    with self.assertRaisesRegex(ClientError, phase + ".*3600-second socket limit") as caught:
                        self.complete()
                    self.assertNotIn("synthetic-test-key", str(caught.exception))
                    self.assertNotIn("private", str(caught.exception))
                    self.assertIn("No retry was attempted", str(caught.exception))
                    self.factory.assert_called_once()
                    self.connection.connect.assert_called_once()
                    self.connection.request.assert_called_once()
                    self.connection.close.assert_called_once()
                finally:
                    method.side_effect = None

    def test_credentials_and_answer_are_not_in_repr(self):
        self.assertNotIn("synthetic-test-key", repr(self.client))
        self.assertNotIn("Synthetic answer", repr(self.complete()))

    def test_direct_tls_connection_ignores_environment_proxies(self):
        with patch.dict(os.environ, {"HTTPS_PROXY": "https://unapproved.invalid", "ALL_PROXY": "https://unapproved.invalid"}):
            self.complete()
        args, kwargs = self.factory.call_args
        self.assertEqual(args, (API_HOST,))
        self.assertEqual(kwargs["port"], 443)
        self.assertTrue(kwargs["context"].check_hostname)
        self.assertEqual(kwargs["context"].verify_mode, ssl.CERT_REQUIRED)

    def test_only_documented_host_and_base_path_are_allowed(self):
        rejected = [
            "http://api.swissai.svc.cscs.ch/v1",
            "https://serving.swissai.svc.cscs.ch/v1",
            "https://api.swissai.svc.cscs.ch.attacker.invalid/v1",
            "https://api.swissai.svc.cscs.ch@attacker.invalid/v1",
            "https://user:pass@api.swissai.svc.cscs.ch/v1",
            "https://api.swissai.svc.cscs.ch:444/v1",
            "https://api.swissai.svc.cscs.ch./v1",
            BASE_URL + "?key=synthetic-test-key", BASE_URL + "?", BASE_URL + "#",
            BASE_URL + "/../v1", BASE_URL + "/chat/completions", "\n" + BASE_URL,
            "https://api.swissai.svc.cscs.ch\\@attacker.invalid/v1",
        ]
        for url in rejected:
            with self.subTest(url=url), self.assertRaises(ClientError):
                SwissClient(url, "synthetic-test-key", "synthetic-model")
        self.factory.assert_not_called()

    def test_explicit_standard_port_and_trailing_slash_are_normalized(self):
        client = SwissClient("https://api.swissai.svc.cscs.ch:443/v1/", "synthetic-test-key", "synthetic-model")
        self.assertEqual(client.base_url, BASE_URL)

    def test_key_validation_does_not_echo_key(self):
        for key in ("", "synthetic\r\nInjected: secret", "synthetic key", "é"):
            with self.subTest(key=bool(key)), self.assertRaises(ClientError) as caught:
                SwissClient(BASE_URL, key, "synthetic-model")
            self.assertNotIn("Injected", str(caught.exception))

    def test_refuses_redirect_without_following_or_reading_body(self):
        self.response.status = 307
        self.response.getheader.return_value = "https://unapproved.invalid"
        with self.assertRaisesRegex(ClientError, "redirect refused"):
            self.complete()
        self.factory.assert_called_once()
        self.connection.request.assert_called_once()
        self.response.read.assert_not_called()

    def test_http_errors_do_not_read_body_or_retry(self):
        for status in (401, 429, 500):
            with self.subTest(status=status):
                self.connection.request.reset_mock()
                self.response.status = status
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertIn(str(status), str(caught.exception))
                self.connection.request.assert_called_once()
                self.response.read.assert_not_called()

    def test_connection_errors_are_sanitized(self):
        for error in (OSError("synthetic-test-key private prompt"), http.client.HTTPException("private body")):
            with self.subTest(error=type(error).__name__):
                self.connection.request.side_effect = error
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertNotIn("private", str(caught.exception))
                self.assertNotIn("synthetic-test-key", str(caught.exception))
                self.assertTrue(caught.exception.__suppress_context__)

    def test_transport_error_types_and_phases_are_content_free(self):
        cases = [
            (self.connection.connect, "connect", socket.gaierror("PRIVATE"), "dns_resolution"),
            (self.connection.connect, "connect", ssl.SSLCertVerificationError("PRIVATE"), "tls_certificate"),
            (self.connection.connect, "connect", ssl.SSLEOFError("PRIVATE"), "tls_eof"),
            (self.connection.connect, "connect", ssl.SSLError("PRIVATE"), "tls_error"),
            (self.connection.connect, "connect", ConnectionRefusedError("PRIVATE"), "connection_refused"),
            (self.connection.connect, "connect", OSError(errno.ENETUNREACH, "PRIVATE"), "network_unreachable"),
            (self.connection.request, "send", BrokenPipeError("PRIVATE"), "broken_pipe"),
            (self.connection.request, "send", ConnectionResetError("PRIVATE"), "connection_reset"),
            (self.connection.request, "send", ConnectionAbortedError("PRIVATE"), "connection_aborted"),
            (self.connection.getresponse, "receive_headers", http.client.RemoteDisconnected("PRIVATE"), "remote_disconnected"),
            (self.connection.getresponse, "receive_headers", http.client.BadStatusLine("PRIVATE"), "invalid_http_status_line"),
            (self.connection.getresponse, "receive_headers", http.client.LineTooLong("PRIVATE"), "http_header_too_long"),
            (self.connection.getresponse, "receive_headers", http.client.ResponseNotReady("PRIVATE"), "http_state_error"),
            (self.response.read, "read_body", http.client.IncompleteRead(b"PRIVATE", 20), "incomplete_response_body"),
            (self.response.read, "read_body", http.client.HTTPException("PRIVATE"), "http_protocol_error"),
            (self.response.read, "read_body", TimeoutError("PRIVATE"), "socket_timeout"),
            (self.response.read, "read_body", ValueError("PRIVATE"), "transport_value_error"),
            (self.response.read, "read_body", UnicodeError("PRIVATE"), "transport_encoding_error"),
            (self.response.read, "read_body", OSError("PRIVATE"), "socket_error"),
        ]
        for method, phase, error, subtype in cases:
            with self.subTest(subtype=subtype):
                self.factory.reset_mock()
                method.side_effect = error
                try:
                    with self.assertRaises(ClientError) as caught:
                        self.complete()
                    actual = caught.exception
                    self.assertEqual(actual.code, "timeout" if subtype == "socket_timeout" else "connection_error")
                    self.assertEqual(actual.transport_error, subtype)
                    self.assertEqual(actual.transport_phase, phase)
                    self.assertIsNone(actual.http_status)
                    self.assertNotIn("PRIVATE", str(actual))
                    self.assertNotIn("PRIVATE", json.dumps(actual.__dict__))
                    self.factory.assert_called_once()
                    self.connection.close.assert_called_once()
                finally:
                    method.side_effect = None

    def test_transport_diagnostic_constructor_excludes_arbitrary_or_unrelated_values(self):
        for code, subtype, phase in (("connection_error", "PRIVATE", []),
                                     ("timeout", True, "PRIVATE"),
                                     ("http_error", "tls_error", "connect")):
            error = ClientError("safe", code=code, transport_error=subtype, transport_phase=phase)
            self.assertIsNone(error.transport_error)
            self.assertIsNone(error.transport_phase)

    def test_json_parse_failure_after_body_read_is_not_a_transport_error(self):
        self.response.read.return_value = b'{"x":NaN}'
        with self.assertRaises(ClientError) as caught:
            self.complete()
        self.assertEqual(caught.exception.code, "invalid_json")
        self.assertIsNone(caught.exception.transport_error)
        self.assertIsNone(caught.exception.transport_phase)

    def test_tls_dns_and_timeout_errors_are_distinct_and_safe(self):
        cases = [(ssl.SSLCertVerificationError("synthetic-test-key private"), "certificate verification failed"),
                 (ssl.SSLError("synthetic-test-key private"), "secure HTTPS connection"),
                 (socket.gaierror("synthetic-test-key private"), "hostname"),
                 (TimeoutError("synthetic-test-key private"), "timed out")]
        for error, expected in cases:
            with self.subTest(error=type(error).__name__):
                self.connection.request.side_effect = error
                with self.assertRaisesRegex(ClientError, expected) as caught:
                    self.complete()
                self.assertNotIn("synthetic-test-key", str(caught.exception))
                self.assertNotIn("private", str(caught.exception))

    def test_invalid_trust_store_fails_before_connection_or_credentials(self):
        with patch("eth_harness.client.verified_ssl_context", side_effect=ClientError("No usable certificates")):
            with self.assertRaisesRegex(ClientError, "No usable certificates"):
                self.complete()
        self.factory.assert_not_called()
        self.connection.request.assert_not_called()

    def test_declared_response_size_has_no_local_ceiling(self):
        for length in (str(1 << 30), "9" * 10000):
            with self.subTest(header_digits=len(length)):
                self.factory.reset_mock()
                self.response.getheader.return_value = length
                self.assertEqual(self.complete().content, "Synthetic answer: 4.")
                self.response.read.assert_called_once_with()

    def test_response_larger_than_previous_eight_mib_cap_is_accepted(self):
        content = "x" * (8 * 1024 * 1024 + 1)
        value = completion_response()
        value["choices"][0]["message"]["content"] = content
        self.set_response(value)
        self.assertEqual(self.complete().content, content)
        self.response.read.assert_called_once_with()

    def test_request_larger_than_previous_thirty_two_mib_cap_is_sent_once(self):
        content = "x" * (32 * 1024 * 1024 + 1)
        self.client.complete([{"role": "user", "content": content}])
        body = self.connection.request.call_args.kwargs["body"]
        self.assertGreater(len(body), 32 * 1024 * 1024)
        self.assertEqual(json.loads(body)["messages"][0]["content"], content)
        self.connection.request.assert_called_once()

    def test_malformed_or_negative_content_length_is_still_rejected(self):
        for length in ("-1", "not-a-length", "", "1.5", "+1", "1_000", " 1", "١"):
            with self.subTest(length=length):
                self.factory.reset_mock()
                self.response.getheader.return_value = length
                with self.assertRaisesRegex(ClientError, "invalid response headers"):
                    self.complete()
                self.response.read.assert_not_called()

    def test_invalid_json_and_error_payloads_are_sanitized(self):
        for raw in (b"private contents not json", b'{"x":NaN}', b'[]', b'{"error":"private contents"}'):
            with self.subTest(raw_length=len(raw)):
                self.response.read.return_value = raw
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertNotIn("private", str(caught.exception))

    def test_truncation_is_returned_explicitly(self):
        value = completion_response()
        value["choices"][0]["finish_reason"] = "length"
        self.set_response(value)
        self.assertEqual(self.complete().finish_reason, "length")

    def test_missing_usage_remains_unknown(self):
        self.set_response(completion_response(usage=None))
        result = self.complete()
        self.assertIsNone(result.input_tokens)
        self.assertIsNone(result.output_tokens)
        self.set_response(completion_response(usage={"prompt_tokens": 4}))
        result = self.complete()
        self.assertEqual(result.input_tokens, 4)
        self.assertIsNone(result.output_tokens)

    def test_token_counts_must_be_nonnegative_integers(self):
        for invalid in (True, -1, 0.5, "3", 2**63):
            with self.subTest(invalid=invalid):
                self.set_response(completion_response(usage={"prompt_tokens": invalid}))
                with self.assertRaisesRegex(ClientError, "token counts"):
                    self.complete()

    def test_empty_length_preserves_metadata_without_reasoning_or_retry(self):
        value = completion_response()
        value["choices"][0] = {
            "message": {"content": None, "reasoning_content": "private synthetic reasoning"},
            "finish_reason": "length",
        }
        value["usage"] = {
            "prompt_tokens": 12, "completion_tokens": 100, "total_tokens": 112,
            "completion_tokens_details": {"reasoning_tokens": 100},
        }
        self.set_response(value)
        with self.assertRaisesRegex(EmptyAnswerError, "reached an output limit") as caught:
            self.complete()
        error = caught.exception
        self.assertEqual(error.finish_reason, "length")
        self.assertEqual((error.input_tokens, error.output_tokens, error.reasoning_tokens), (12, 100, 100))
        self.assertTrue(error.reasoning_present)
        self.assertIn("service's output and context limits", str(error))
        self.assertIn("No retry was attempted", str(error))
        self.assertEqual(set(vars(error)), {
            "finish_reason", "input_tokens", "output_tokens", "reasoning_present", "reasoning_tokens",
            "code", "http_status", "retry_after_seconds", "transport_error", "transport_phase",
        })
        for representation in (str(error), repr(error), repr(vars(error)), repr(error.args)):
            self.assertNotIn("private synthetic reasoning", representation)
            self.assertNotIn("synthetic-test-key", representation)
            self.assertNotIn("Synthetic: 2 + 2?", representation)
        self.factory.assert_called_once()
        self.connection.request.assert_called_once()

    def test_empty_stop_recognizes_both_reasoning_fields(self):
        for field in ("reasoning_content", "reasoning"):
            with self.subTest(field=field):
                self.factory.reset_mock()
                value = completion_response()
                value["choices"][0]["message"] = {
                    "content": " ", field: "private synthetic reasoning",
                }
                self.set_response(value)
                with self.assertRaisesRegex(EmptyAnswerError, "reasoning without a final answer") as caught:
                    self.complete()
                error = caught.exception
                self.assertEqual(error.finish_reason, "stop")
                self.assertEqual((error.input_tokens, error.output_tokens), (12, 6))
                self.assertIsNone(error.reasoning_tokens)
                self.assertTrue(error.reasoning_present)
                self.assertNotIn("private synthetic reasoning", repr(error))
                self.assertIn("No retry was attempted", str(error))
                self.factory.assert_called_once()
                self.connection.request.assert_called_once()

    def test_empty_stop_recognizes_reported_reasoning_without_text(self):
        value = completion_response()
        value["choices"][0]["message"] = {"content": None}
        value["usage"]["completion_tokens_details"] = {"reasoning_tokens": 6}
        self.set_response(value)
        with self.assertRaisesRegex(EmptyAnswerError, "reasoning without a final answer") as caught:
            self.complete()
        self.assertEqual(caught.exception.reasoning_tokens, 6)
        self.assertTrue(caught.exception.reasoning_present)
        self.connection.request.assert_called_once()

    def test_empty_stop_without_reasoning_is_distinct_and_unknown_usage_stays_unknown(self):
        value = completion_response(usage=None)
        value["choices"][0]["message"] = {
            "content": None, "reasoning_content": " \n", "reasoning": "",
        }
        self.set_response(value)
        with self.assertRaisesRegex(EmptyAnswerError, "completed the request with an empty final answer") as caught:
            self.complete()
        error = caught.exception
        self.assertEqual(error.finish_reason, "stop")
        self.assertFalse(error.reasoning_present)
        self.assertIsNone(error.input_tokens)
        self.assertIsNone(error.output_tokens)
        self.assertIsNone(error.reasoning_tokens)
        self.assertIn("No retry was attempted", str(error))
        self.connection.request.assert_called_once()

    def test_empty_answer_rejects_invalid_usage_before_diagnosing(self):
        invalid_usage = [[], "private usage", {"prompt_tokens": True},
                         {"completion_tokens": -1}, {"total_tokens": "private count"},
                         {"completion_tokens_details": []},
                         {"completion_tokens_details": {"reasoning_tokens": True}},
                         {"completion_tokens_details": {"reasoning_tokens": -1}},
                         {"completion_tokens_details": {"reasoning_tokens": "private count"}}]
        for usage in invalid_usage:
            with self.subTest(usage_shape=type(usage).__name__):
                self.connection.request.reset_mock()
                value = completion_response(usage=usage)
                value["choices"][0]["message"]["content"] = ""
                self.set_response(value)
                with self.assertRaisesRegex(ClientError, "invalid token") as caught:
                    self.complete()
                self.assertNotIsInstance(caught.exception, EmptyAnswerError)
                self.assertNotIn("private", str(caught.exception))
                self.connection.request.assert_called_once()

    def test_nontext_completion_content_is_malformed_not_empty(self):
        for content in ({"text": "private answer"}, [], [{"text": "private answer"}], False, 0):
            with self.subTest(content_type=type(content).__name__):
                value = completion_response()
                value["choices"][0]["message"]["content"] = content
                self.set_response(value)
                with self.assertRaisesRegex(ClientError, "invalid completion content type") as caught:
                    self.complete()
                self.assertNotIsInstance(caught.exception, EmptyAnswerError)
                self.assertNotIn("private", str(caught.exception))

    def test_reasoning_never_replaces_valid_final_answer(self):
        value = completion_response()
        value["choices"][0]["message"]["reasoning_content"] = "private synthetic reasoning"
        value["choices"][0]["message"]["reasoning"] = "other private synthetic reasoning"
        self.set_response(value)
        result = self.complete()
        self.assertEqual(result.content, "Synthetic answer: 4.")
        self.assertEqual((result.input_tokens, result.output_tokens, result.finish_reason), (12, 6, "stop"))
        self.assertNotIn("private", repr(result))
        self.connection.request.assert_called_once()

    def test_empty_refused_or_invalid_completions_fail(self):
        cases = [
            {"choices": []}, {"choices": [None]},
            {"choices": [{"message": None, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": " "}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "text", "refusal": "private refusal"}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "text"}, "finish_reason": "content_filter"}]},
            {"choices": [{"message": {"content": "text"}, "finish_reason": "tool_calls"}]},
            {"choices": [{"message": {"content": "text"}}]},
        ]
        for value in cases:
            with self.subTest(case=cases.index(value)):
                self.set_response(value)
                with self.assertRaises(ClientError) as caught:
                    self.complete()
                self.assertNotIn("private refusal", str(caught.exception))

    def test_model_listing_is_authenticated_and_not_an_inference(self):
        self.set_response({"data": [{"id": "z/model"}, {"id": "a/model"}, {"id": "a/model"}]})
        self.assertEqual(self.client.list_models(), ["a/model", "z/model"])
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("GET", "/v1/models"))
        self.assertIsNone(kwargs["body"])
        self.assertIn("Authorization", kwargs["headers"])
        self.connection.sock.settimeout.assert_called_once_with(None)

    def test_model_listing_does_not_shorten_configured_response_wait(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", timeout=7200)
        self.set_response({"data": [{"id": "synthetic-model"}]})
        self.assertEqual(self.client.list_models(), ["synthetic-model"])
        self.connection.sock.settimeout.assert_called_once_with(7200)

    def test_model_listing_preserves_shorter_configured_waits_and_reports_its_limit(self):
        self.client = SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", timeout=2.5)
        self.connection.getresponse.side_effect = TimeoutError("private model response")
        with self.assertRaisesRegex(ClientError, "waiting for the response.*2.5-second socket limit") as caught:
            self.client.list_models()
        self.assertNotIn("private", str(caught.exception))
        self.connection.sock.settimeout.assert_called_once_with(2.5)
        self.connection.request.assert_called_once()
        self.factory.assert_called_once()

    def test_invalid_model_listing_fails(self):
        for value in ({}, {"data": "private"}, {"data": [None]}, {"data": [{"id": "model\nsecret"}]}):
            with self.subTest(shape=str(type(value.get("data")))):
                self.set_response(value)
                with self.assertRaises(ClientError):
                    self.client.list_models()

    def test_external_images_are_rejected_before_network(self):
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}]}]
        with self.assertRaisesRegex(ClientError, "inline"):
            self.client.complete(messages, 10)
        self.factory.assert_not_called()

    def test_inline_images_are_preserved(self):
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,c3ludGhldGlj"}}]}]
        self.client.complete(messages, 10)
        payload = json.loads(self.connection.request.call_args.kwargs["body"])
        self.assertEqual(payload["messages"], messages)

    def test_invalid_config_and_limits_fail_without_network(self):
        for temperature in (True, float("nan"), float("inf"), -1, 3, 10**1000):
            with self.subTest(temperature_type=type(temperature).__name__), self.assertRaises(ClientError):
                SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", temperature=temperature)
        for timeout in (0, -1, True, float("inf"), float("nan"), "600", 10**1000):
            with self.subTest(timeout=timeout), self.assertRaises(ClientError):
                SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", timeout=timeout)
        for connect_timeout in (0, -1, True, float("inf"), float("nan"), "30", 10**1000):
            with self.subTest(connect_timeout=connect_timeout), self.assertRaises(ClientError):
                SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", connect_timeout=connect_timeout)
        for count in (True, 0, -1, 2.5):
            with self.subTest(count=count), self.assertRaises(ClientError):
                self.client.complete([{"role": "user", "content": "Synthetic"}], count)
        self.factory.assert_not_called()

    def test_non_json_request_is_sanitized(self):
        with self.assertRaisesRegex(ClientError, "valid JSON"):
            self.client.complete([{"role": "user", "content": "Synthetic", "extra": object()}], 10)
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
