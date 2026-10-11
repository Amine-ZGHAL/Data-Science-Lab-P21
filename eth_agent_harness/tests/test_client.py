"""Offline tests: no real credentials, benchmark content, or network calls."""

import http.client
import json
import os
import socket
import ssl
import unittest
from unittest.mock import MagicMock, patch

from eth_harness.client import (
    API_HOST, BASE_URL, MACOS_CA_FILE, MAX_RESPONSE_BYTES, ClientError, SwissClient, verified_ssl_context,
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
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer synthetic-test-key")
        self.response.read.assert_called_once_with(MAX_RESPONSE_BYTES + 1)
        self.connection.close.assert_called_once()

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

    def test_declared_large_response_is_not_read(self):
        self.response.getheader.return_value = str(MAX_RESPONSE_BYTES + 1)
        with self.assertRaisesRegex(ClientError, "size limit"):
            self.complete()
        self.response.read.assert_not_called()

    def test_actual_large_response_is_rejected(self):
        with patch("eth_harness.client.MAX_RESPONSE_BYTES", 8):
            self.response.read.return_value = b"123456789"
            with self.assertRaisesRegex(ClientError, "size limit"):
                self.complete()
            self.response.read.assert_called_once_with(9)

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
        for timeout in (0, -1, True, float("inf")):
            with self.subTest(timeout=timeout), self.assertRaises(ClientError):
                SwissClient(BASE_URL, "synthetic-test-key", "synthetic-model", timeout=timeout)
        for count in (True, 0, -1, 2.5, 1000001):
            with self.subTest(count=count), self.assertRaises(ClientError):
                self.client.complete([{"role": "user", "content": "Synthetic"}], count)
        self.factory.assert_not_called()

    def test_non_json_request_is_sanitized(self):
        with self.assertRaisesRegex(ClientError, "valid JSON"):
            self.client.complete([{"role": "user", "content": "Synthetic", "extra": object()}], 10)
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
