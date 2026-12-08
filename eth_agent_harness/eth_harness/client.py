"""Small Swiss AI client with a fixed destination and no implicit retries.

API reference:
https://serving.swissai.svc.cscs.ch/guides/01-getting-started/openwebui

Uses a direct, certificate-verified TLS connection. Environment proxy settings,
redirects, external image URLs, and alternative API hosts are not supported.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
import errno
import http.client
import json
import math
import os
import socket
import ssl
import sys
import time
from typing import Callable
from urllib.parse import urlsplit

from .question_controls import (check_cancelled, network_request_scope, offer_received_solver_answer,
                                record_network_activity, register_cancel)
from .python_tool_syntax import contains_tool_marker


BASE_URL = "https://api.swissai.svc.cscs.ch/v1"
API_HOST = "api.swissai.svc.cscs.ch"
MACOS_CA_FILE = "/etc/ssl/cert.pem"
DEFAULT_CONNECT_TIMEOUT = None
DEFAULT_RESPONSE_TIMEOUT = None
TRANSPORT_ERROR_CODES = frozenset({
    "trust_store_unavailable", "tls_certificate", "tls_eof", "tls_error", "dns_resolution",
    "socket_timeout", "remote_disconnected", "incomplete_response_body", "invalid_http_status_line",
    "http_header_too_long", "http_state_error", "http_protocol_error", "connection_refused",
    "connection_reset", "connection_aborted", "broken_pipe", "network_unreachable", "socket_error",
    "transport_value_error", "transport_encoding_error",
})
TRANSPORT_PHASES = frozenset({"tls_setup", "connect", "send", "receive_headers", "read_body"})


class ClientError(ValueError):
    """A safe-to-display error that never includes request or response bodies."""

    def __init__(self, message: str = "", *, code: str | None = None,
                 http_status: int | None = None, finish_reason: str | None = None,
                 retry_after_seconds: float | None = None, transport_error: str | None = None,
                 transport_phase: str | None = None) -> None:
        # Persist only bounded, typed diagnostics. Callers must never classify
        # arbitrary exception text or retain provider bodies as diagnostics.
        codes = {
            "rate_limit", "http_error", "timeout", "connection_error", "invalid_json",
            "invalid_fields", "output_limit", "incomplete_stream", "unsupported_stream",
            "refused", "request_error", "unknown", "empty_answer", "provider_error",
            "response_too_large",
        }
        self.code = code if isinstance(code, str) and code in codes else "unknown"
        self.http_status = http_status if type(http_status) is int and 100 <= http_status <= 599 else None
        self.finish_reason = finish_reason if isinstance(finish_reason, str) and finish_reason in (
            "stop", "length", "content_filter"
        ) else None
        self.retry_after_seconds = (float(retry_after_seconds)
                                    if _finite_number(retry_after_seconds) and retry_after_seconds >= 0
                                    else None)
        transport = self.code in {"connection_error", "timeout"}
        self.transport_error = (transport_error if transport and isinstance(transport_error, str)
                                and transport_error in TRANSPORT_ERROR_CODES else None)
        self.transport_phase = (transport_phase if transport and isinstance(transport_phase, str)
                                and transport_phase in TRANSPORT_PHASES else None)
        super().__init__(message)


def _transport_error(exception):
    """Classify types/errno only; exception text may contain private headers/body."""
    for kind, code in ((ssl.SSLCertVerificationError, "tls_certificate"), (ssl.SSLEOFError, "tls_eof"),
                       (ssl.SSLError, "tls_error"), (socket.gaierror, "dns_resolution"),
                       (TimeoutError, "socket_timeout"), (http.client.RemoteDisconnected, "remote_disconnected"),
                       (http.client.IncompleteRead, "incomplete_response_body"),
                       (http.client.LineTooLong, "http_header_too_long"),
                       (http.client.BadStatusLine, "invalid_http_status_line"),
                       (http.client.ImproperConnectionState, "http_state_error"),
                       (http.client.HTTPException, "http_protocol_error"),
                       (ConnectionRefusedError, "connection_refused"), (ConnectionResetError, "connection_reset"),
                       (ConnectionAbortedError, "connection_aborted"), (BrokenPipeError, "broken_pipe"),
                       (UnicodeError, "transport_encoding_error"), (ValueError, "transport_value_error")):
        if isinstance(exception, kind):
            return code
    if isinstance(exception, OSError) and exception.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN):
        return "network_unreachable"
    return "socket_error"


class EmptyAnswerError(ClientError):
    """An empty final answer with safe completion metadata, never reasoning text."""

    def __init__(
        self,
        *,
        finish_reason: str,
        input_tokens: int | None,
        output_tokens: int | None,
        reasoning_present: bool,
        reasoning_tokens: int | None = None,
    ) -> None:
        self.finish_reason = finish_reason
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.reasoning_present = reasoning_present
        self.reasoning_tokens = reasoning_tokens
        if finish_reason == "length":
            message = ("The model reached an output limit before returning a final answer. "
                       "The service's output and context limits still apply. No retry was attempted.")
        elif reasoning_present:
            message = ("The model returned reasoning without a final answer. "
                       "No retry was attempted.")
        else:
            message = ("The model completed the request with an empty final answer. "
                       "No retry was attempted.")
        super().__init__(message, code="output_limit" if finish_reason == "length" else "empty_answer",
                         finish_reason=finish_reason)


def verified_ssl_context() -> ssl.SSLContext:
    """Use the OS CA bundle for Python.org macOS installs missing their CA file.

    Preserve existing trust stores and explicit CA overrides. This uses a fixed
    system-provided certificate bundle, never a downloaded or unverified peer
    certificate. Hostname and certificate validation remain enabled.
    """
    context = ssl.create_default_context()
    if (sys.platform == "darwin" and context.cert_store_stats()["x509_ca"] == 0
            and "SSL_CERT_FILE" not in os.environ and "SSL_CERT_DIR" not in os.environ):
        try:
            context.load_verify_locations(cafile=MACOS_CA_FILE)
            if context.cert_store_stats()["x509_ca"] == 0:
                raise ValueError("Empty system certificate bundle")
        except (OSError, ValueError):
            raise ClientError("Python has no usable trusted HTTPS certificates. "
                              "Install Python's certificates; certificate verification remains required.",
                              code="connection_error", transport_error="trust_store_unavailable",
                              transport_phase="tls_setup") from None
    return context


@dataclass(frozen=True)
class Completion:
    content: str = field(repr=False)
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str


def _count(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= 2**63 - 1:
        raise ClientError("API returned invalid token counts.", code="invalid_fields")
    return value


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _retry_after_seconds(value: object) -> float | None:
    """Keep only a safe delay from Retry-After, never the provider's raw header."""
    if not isinstance(value, str) or not value.isascii() or any(ord(c) < 32 for c in value):
        return None
    value = value.strip()
    if not value:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            deadline = parsedate_to_datetime(value)
            if deadline.tzinfo is None:
                return None
            delay = max(0.0, deadline.timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            return None
    return delay if _finite_number(delay) and delay >= 0 else None


def _reject_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


class _JSONObjectFrame:
    """Frame one JSON object from final content without storing reasoning deltas."""

    def __init__(self) -> None:
        self.prefix = ""
        self.fenced = False
        self.started = False
        self.stack: list[str] = []
        self.quoted = False
        self.escaped = False
        self.parts: list[str] = []

    def feed(self, content: str) -> str | None:
        for char in content:
            if not self.started:
                if self.prefix:
                    self.prefix += char
                    stripped = self.prefix.strip()
                    if char == "\n" and stripped in ("```", "```json"):
                        self.fenced = True
                        self.prefix = ""
                    elif not any(mark.startswith(stripped) for mark in ("```", "```json")):
                        raise ClientError("Model returned invalid grading JSON. No retry was attempted.", code="invalid_json")
                    continue
                if char.isspace():
                    continue
                if char == "`" and not self.fenced:
                    self.prefix = char
                    continue
                if char != "{":
                    raise ClientError("Model returned invalid grading JSON. No retry was attempted.", code="invalid_json")
                self.started = True
            self.parts.append(char)
            if self.quoted:
                if self.escaped:
                    self.escaped = False
                elif char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.quoted = False
            elif char == '"':
                self.quoted = True
            elif char in "{[":
                self.stack.append(char)
            elif char in "}]":
                if not self.stack or self.stack.pop() != ("{" if char == "}" else "["):
                    raise ClientError("Model returned invalid grading JSON. No retry was attempted.", code="invalid_json")
                if not self.stack:
                    return "".join(self.parts)
        return None


class SwissClient:
    """Authenticated inference client; credentials are intentionally absent from repr."""

    __slots__ = ("_api_key", "base_url", "model", "temperature", "timeout", "connect_timeout", "reasoning_effort")

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout: float | None = DEFAULT_RESPONSE_TIMEOUT,
        *,
        connect_timeout: float | None = DEFAULT_CONNECT_TIMEOUT,
        reasoning_effort: str | None = None,
    ) -> None:
        if (
            not isinstance(base_url, str)
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in base_url)
            or "?" in base_url
            or "#" in base_url
        ):
            raise ClientError("Use the documented Swiss AI HTTPS base URL.", code="request_error")
        try:
            parsed = urlsplit(base_url)
            valid = (
                parsed.scheme == "https"
                and parsed.netloc in (API_HOST, API_HOST + ":443")
                and parsed.path in ("/v1", "/v1/")
                and not parsed.query
                and not parsed.fragment
                and parsed.username is None
                and parsed.password is None
                and parsed.port in (None, 443)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ClientError("Use the documented Swiss AI HTTPS base URL.", code="request_error")
        if (
            not isinstance(api_key, str)
            or not api_key
            or any(not 33 <= ord(c) <= 126 for c in api_key)
            or len(api_key) > 8192
        ):
            raise ClientError("Set a valid Swiss AI API key locally.", code="request_error")
        if (
            not isinstance(model, str)
            or not model.strip()
            or len(model) > 512
            or any(ord(c) < 32 or ord(c) == 127 for c in model)
        ):
            raise ClientError("Select a model ID returned by the model listing.", code="request_error")
        if not _finite_number(temperature) or not 0 <= temperature <= 2:
            raise ClientError("Temperature must be a finite number from 0 to 2.", code="request_error")
        if timeout is not None and (not _finite_number(timeout) or timeout <= 0):
            raise ClientError("Response timeout must be a finite positive number or omitted.", code="request_error")
        if connect_timeout is not None and (not _finite_number(connect_timeout) or connect_timeout <= 0):
            raise ClientError("Connection timeout must be a finite positive number or omitted.", code="request_error")
        if reasoning_effort not in (None, "low", "high", "max"):
            raise ClientError("Reasoning effort must be low, high, max, or unspecified.", code="request_error")
        if reasoning_effort is not None and model.rsplit("/", 1)[-1].casefold() not in {"glm-5.3", "glm-5.3-flash"}:
            raise ClientError("Explicit reasoning effort is supported only for GLM-5.3 and GLM-5.3-Flash.", code="request_error")
        self.base_url = BASE_URL
        self._api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.timeout = None if timeout is None else float(timeout)
        self.connect_timeout = None if connect_timeout is None else float(connect_timeout)
        self.reasoning_effort = reasoning_effort

    def __repr__(self) -> str:
        return "<SwissClient: direct Swiss AI connection; credentials hidden>"

    @contextmanager
    def _response(self, method: str, path: str, payload: dict | None = None,
                  *, accept: str = "application/json"):
        """Share fixed-host TLS, timeout handling, and cleanup for both transports."""
        body = None
        if payload is not None:
            try:
                body = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
            except (ValueError, TypeError, UnicodeError, OverflowError):
                raise ClientError("Request must contain valid JSON data.", code="request_error") from None
        connection = None
        response = None
        cancel_registration = None
        connected_socket = None
        response_timeout = self.timeout
        timeout_limit = self.connect_timeout
        timeout_phase = "establishing HTTPS"
        transport_phase = "tls_setup"
        activity_registration = network_request_scope()
        activity = activity_registration.__enter__()
        try:
            connection = http.client.HTTPSConnection(
                API_HOST, port=443, timeout=self.connect_timeout, context=verified_ssl_context()
            )
            def abort_request():
                # HTTPResponse.close() can wait for a concurrent buffered read.
                # Shutting down this request's socket wakes that reader; its own
                # worker retains responsibility for closing both resources.
                if connected_socket is not None:
                    try:
                        connected_socket.shutdown(socket.SHUT_RDWR)
                    except (OSError, ValueError):
                        pass

            if activity is not None:
                activity.abort_read = abort_request
            cancel_registration = register_cancel(abort_request)
            cancel_registration.__enter__()
            check_cancelled()
            # Complete DNS/TCP/TLS setup before sending credentials. None keeps
            # the socket unbounded; explicit timeouts remain caller controlled.
            transport_phase = "connect"
            record_network_activity(transport_phase)
            connection.connect()
            connected_socket = connection.sock
            # DNS/TLS establishment may not yet expose an abortable socket.
            # Never send the request after a stop received during that phase.
            check_cancelled()
            connection.sock.settimeout(response_timeout)
            timeout_limit = response_timeout
            timeout_phase = "sending the request"
            transport_phase = "send"
            record_network_activity(transport_phase)
            connection.request(
                method,
                "/v1/" + path,
                body=body,
                headers={
                    "Authorization": "Bearer " + self._api_key,
                    "Content-Type": "application/json",
                    "Accept": accept,
                    "Accept-Encoding": "identity",
                },
            )
            timeout_phase = "waiting for the response"
            transport_phase = "receive_headers"
            record_network_activity(transport_phase)
            response = connection.getresponse()
            record_network_activity(transport_phase)
            # http.client does not follow redirects, and error bodies are not read.
            if not 200 <= response.status < 300:
                if 300 <= response.status < 400:
                    raise ClientError("API redirect refused; no retry was attempted.", code="http_error", http_status=response.status)
                raise ClientError(
                    f"API request failed (HTTP {response.status}); no retry was attempted.",
                    code="rate_limit" if response.status == 429 else "http_error",
                    http_status=response.status,
                    retry_after_seconds=(_retry_after_seconds(response.getheader("Retry-After"))
                                         if response.status == 429 else None),
                )
            declared_length = response.getheader("Content-Length")
            if declared_length is not None:
                if (not isinstance(declared_length, str) or not declared_length.isascii()
                        or not declared_length.isdecimal()):
                    raise ClientError("API returned invalid response headers.", code="invalid_fields")
            transport_phase = "read_body"
            record_network_activity(transport_phase)
            yield response
        except ClientError:
            raise
        except ssl.SSLCertVerificationError as exc:
            raise ClientError("HTTPS certificate verification failed. Check the local Python certificate setup; "
                              "verification remains enabled. No retry was attempted.", code="connection_error",
                              transport_error=_transport_error(exc), transport_phase=transport_phase) from None
        except ssl.SSLError as exc:
            raise ClientError("The secure HTTPS connection could not be established. No retry was attempted.", code="connection_error",
                              transport_error=_transport_error(exc), transport_phase=transport_phase) from None
        except socket.gaierror as exc:
            raise ClientError("Cannot resolve the Swiss AI API hostname. Check internet access and DNS. "
                              "No retry was attempted.", code="connection_error",
                              transport_error=_transport_error(exc), transport_phase=transport_phase) from None
        except TimeoutError as exc:
            limit_detail = "" if timeout_limit is None else f" ({timeout_limit:g}-second socket limit)"
            raise ClientError(f"The Swiss AI request timed out while {timeout_phase}"
                              f"{limit_detail}. No retry was attempted.", code="timeout",
                              transport_error=_transport_error(exc), transport_phase=transport_phase) from None
        except (OSError, http.client.HTTPException, ValueError, UnicodeError) as exc:
            raise ClientError("API connection failed; no retry was attempted.", code="connection_error",
                              transport_error=_transport_error(exc), transport_phase=transport_phase) from None
        finally:
            # Closing failed sockets must not replace a safe error with a raw one.
            try:
                for resource in (response, connection):
                    if resource is not None:
                        try:
                            resource.close()
                        except (OSError, http.client.HTTPException):
                            pass
            finally:
                try:
                    if cancel_registration is not None:
                        cancel_registration.__exit__(None, None, None)
                finally:
                    activity_registration.__exit__(None, None, None)
    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        with self._response(method, path, payload) as response:
            raw = response.read()
            record_network_activity("read_body", received_bytes=len(raw))
        try:
            data = json.loads(raw, parse_constant=_reject_constant)
        except (ValueError, UnicodeError, RecursionError):
            raise ClientError("API returned invalid JSON.", code="invalid_json") from None
        if not isinstance(data, dict):
            raise ClientError("API returned an invalid response structure.", code="invalid_fields")
        if "error" in data:
            raise ClientError("API returned an error; response details were suppressed.", code="provider_error")
        return data

    def list_models(self) -> list[str]:
        """List current model IDs, without making an inference request."""
        data = self._request("GET", "models").get("data")
        if not isinstance(data, list):
            raise ClientError("API returned an invalid model listing.", code="invalid_fields")
        names = []
        for item in data:
            name = item.get("id") if isinstance(item, dict) else None
            if (
                not isinstance(name, str)
                or not name.strip()
                or len(name) > 512
                or any(ord(c) < 32 or ord(c) == 127 for c in name)
            ):
                raise ClientError("API returned an invalid model listing.", code="invalid_fields")
            names.append(name)
        return sorted(set(names))

    def _completion_payload(self, messages: list[dict], max_tokens: int | None,
                            *, stream: bool) -> dict:
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
            raise ClientError("max_tokens must be a positive integer or omitted.", code="request_error")
        if not isinstance(messages, list) or not messages:
            raise ClientError("Provide a nonempty list of messages.", code="request_error")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in (
                "system", "user", "assistant", "tool"
            ):
                raise ClientError("Request contains an invalid message.", code="request_error")
            content = message.get("content")
            if not isinstance(content, (str, list)):
                raise ClientError("Messages must contain text or inline image content.", code="request_error")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        raise ClientError("Request contains an invalid content block.", code="request_error")
                    if part.get("type") == "text" and isinstance(part.get("text"), str):
                        continue
                    image = part.get("image_url")
                    url = image.get("url") if isinstance(image, dict) else None
                    if (
                        part.get("type") != "image_url"
                        or not isinstance(url, str)
                        or not url.startswith((
                            "data:image/png;base64,",
                            "data:image/jpeg;base64,",
                            "data:image/webp;base64,",
                        ))
                    ):
                        raise ClientError("Only text and inline PNG, JPEG, or WebP images are accepted.", code="request_error")
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": stream,
            "n": 1,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        # GLM-5.3's documented serving option is opt-in. Other models retain
        # their existing request shape and the provider controls any default.
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def complete(self, messages: list[dict], max_tokens: int | None = None) -> Completion:
        """One request; None omits the app cap and uses the service's defaults."""
        payload = self._completion_payload(messages, max_tokens, stream=False)
        data = self._request("POST", "chat/completions", payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ClientError("API returned an invalid completion structure.", code="invalid_fields")
        choice = choices[0]
        message = choice.get("message")
        finish_reason = choice.get("finish_reason")
        if not isinstance(message, dict):
            raise ClientError("API returned an invalid completion message.", code="invalid_fields")
        if message.get("refusal") or finish_reason == "content_filter":
            raise ClientError("Model refused the request or content was filtered.", code="refused", finish_reason=finish_reason)
        if finish_reason not in ("stop", "length"):
            raise ClientError("API returned an unsupported completion finish reason.", code="invalid_fields")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ClientError("API returned an invalid completion content type.", code="invalid_fields")
        usage = data.get("usage")
        if usage is None:
            usage = {}
        if not isinstance(usage, dict):
            raise ClientError("API returned invalid token usage.", code="invalid_fields")
        _count(usage.get("total_tokens"))
        input_tokens = _count(usage.get("prompt_tokens"))
        output_tokens = _count(usage.get("completion_tokens"))
        if content is None or not content.strip():
            details = usage.get("completion_tokens_details")
            if details is None:
                details = {}
            if not isinstance(details, dict):
                raise ClientError("API returned invalid token usage details.", code="invalid_fields")
            reasoning_tokens = _count(details.get("reasoning_tokens"))
            reasoning_present = any(
                isinstance(message.get(field), str) and bool(message[field].strip())
                for field in ("reasoning_content", "reasoning")
            ) or (reasoning_tokens is not None and reasoning_tokens > 0)
            raise EmptyAnswerError(
                finish_reason=finish_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                reasoning_present=reasoning_present,
                reasoning_tokens=reasoning_tokens,
            )
        return Completion(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
        )

    @contextmanager
    def _solver_stream_response(self, payload, parts):
        try:
            with self._response("POST", "chat/completions", payload, accept="text/event-stream") as response:
                yield response
        except ClientError as exc:
            # Keep validated content only when an established response was cut
            # off while reading. Provider and protocol failures remain errors.
            if (exc.transport_phase != "read_body" or exc.transport_error not in {
                    "tls_eof", "socket_timeout", "remote_disconnected", "incomplete_response_body",
                    "connection_reset", "connection_aborted", "broken_pipe", "network_unreachable", "socket_error",
            } or not any(part.strip() for part in parts)):
                raise

    def complete_stream(self, messages: list[dict], max_tokens: int | None = None) -> Completion:
        """Return visible solver text and mark it when the stream closed before a normal stop."""
        payload = self._completion_payload(messages, max_tokens, stream=True)
        parts: list[str] = []
        input_tokens = output_tokens = reasoning_tokens = None
        reasoning_present = finished = False
        chosen = None

        def offer(*, choose):
            # Freeze the exact prefix at the user's click. The UI sees only
            # whether a choice exists; model text stays in the solver worker.
            nonlocal chosen
            stopped = finished
            text = "".join(parts)
            if not text.strip() or contains_tool_marker(text, interrupted=True):
                return False
            if choose:
                chosen = Completion(text, input_tokens, output_tokens, "stop" if stopped else "stream_interrupted")
            return True

        try:
            with self._solver_stream_response(payload, parts) as response:
                content_type = response.getheader("Content-Type")
                if (not isinstance(content_type, str)
                        or content_type.split(";", 1)[0].strip().lower() != "text/event-stream"):
                    raise ClientError("API did not return an event stream.", code="unsupported_stream")
                offer_received_solver_answer(offer)
                for event in self._stream_events(response, solver_eof=True, accepted=lambda: chosen is not None):
                    if chosen is not None or event == "[DONE]":
                        break
                    try:
                        chunk = json.loads(event, parse_constant=_reject_constant,
                                           parse_float=_json_float, object_pairs_hook=_unique_object)
                    except (ValueError, UnicodeError, RecursionError):
                        raise ClientError("API returned invalid streaming JSON.", code="invalid_json") from None
                    if not isinstance(chunk, dict):
                        raise ClientError("API returned an invalid streaming response.", code="invalid_fields")
                    if "error" in chunk:
                        raise ClientError("API returned a streaming error; details were suppressed.", code="provider_error")
                    if "object" in chunk and chunk["object"] != "chat.completion.chunk":
                        raise ClientError("API returned an invalid streaming object.", code="invalid_fields")
                    usage = chunk.get("usage")
                    if usage is not None:
                        if not isinstance(usage, dict):
                            raise ClientError("API returned invalid token usage.", code="invalid_fields")
                        _count(usage.get("total_tokens"))
                        prompt_count = _count(usage.get("prompt_tokens"))
                        completion_count = _count(usage.get("completion_tokens"))
                        details = usage.get("completion_tokens_details")
                        if details is not None:
                            if not isinstance(details, dict):
                                raise ClientError("API returned invalid token usage details.", code="invalid_fields")
                            count = _count(details.get("reasoning_tokens"))
                            if count is not None:
                                reasoning_tokens = count
                        if prompt_count is not None:
                            input_tokens = prompt_count
                        if completion_count is not None:
                            output_tokens = completion_count
                    choices = chunk.get("choices")
                    if choices == [] and isinstance(usage, dict):
                        continue
                    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                        raise ClientError("API returned invalid streaming choices.", code="invalid_fields")
                    choice = choices[0]
                    if type(choice.get("index")) is not int or choice["index"] != 0:
                        raise ClientError("API returned an invalid streaming choice sequence.", code="invalid_fields")
                    delta, finish = choice.get("delta"), choice.get("finish_reason")
                    if finished:
                        # Some providers retain an empty choice in the final
                        # usage chunk. Its validated bookkeeping adds no answer
                        # content; keep the terminal state and record the usage.
                        if isinstance(usage, dict) and delta == {} and finish is None:
                            continue
                        raise ClientError("API returned an invalid streaming choice sequence.", code="invalid_fields")
                    if not isinstance(delta, dict):
                        raise ClientError("API returned an invalid streaming delta.", code="invalid_fields")
                    if delta.get("refusal") or finish == "content_filter":
                        raise ClientError("Model refused the request or content was filtered.",
                                          code="refused", finish_reason=finish)
                    if finish == "length":
                        raise ClientError("Model reached the provider's output limit before completing its answer.",
                                          code="output_limit", finish_reason="length")
                    if finish not in (None, "stop"):
                        raise ClientError("API returned an unsupported streaming finish reason.", code="invalid_fields")
                    if delta.get("tool_calls") not in (None, []) or delta.get("function_call") is not None:
                        raise ClientError("Native streaming tool calls are unsupported.", code="unsupported_stream")
                    if delta.get("role") not in (None, "assistant"):
                        raise ClientError("API returned an invalid streaming role.", code="invalid_fields")
                    for field in ("content", "reasoning", "reasoning_content", "refusal"):
                        if delta.get(field) is not None and not isinstance(delta[field], str):
                            raise ClientError("API returned invalid streaming content.", code="invalid_fields")
                    # No reasoning strings are appended to the answer or saved.
                    reasoning_present = reasoning_present or any(
                        bool((delta.get(field) or "").strip()) for field in ("reasoning", "reasoning_content"))
                    if delta.get("content"):
                        parts.append(delta["content"])
                    finished = finish == "stop"
            check_cancelled()
            if chosen is not None:
                return chosen
            content = "".join(parts)
            if not content.strip():
                if not finished:
                    raise ClientError("Stream ended without a complete terminal answer.", code="incomplete_stream")
                raise EmptyAnswerError(finish_reason="stop", input_tokens=input_tokens, output_tokens=output_tokens,
                                      reasoning_present=reasoning_present or bool(reasoning_tokens),
                                      reasoning_tokens=reasoning_tokens)
            return Completion(content, input_tokens, output_tokens, "stop" if finished else "stream_interrupted")
        finally:
            parts.clear()

    def complete_json(self, messages: list[dict], max_tokens: int | None = None,
                      *, validate: Callable[[dict], object]) -> Completion:
        """Stream once, closing immediately after a full object passes validation.

        Only final content is examined. Closing the connection requests
        cancellation; the service controls whether generation stops immediately.
        Token usage is unknown unless it arrived before the accepted object.
        """
        if not callable(validate):
            raise ClientError("A grading JSON validator is required.", code="request_error")
        payload = self._completion_payload(messages, max_tokens, stream=True)
        return self._stream_request("chat/completions", payload, validate=validate)

    def _stream_request(self, path: str, payload: dict, *, validate: Callable[[dict], object]) -> Completion:
        frame = _JSONObjectFrame()
        input_tokens = None
        output_tokens = None
        with self._response("POST", path, payload, accept="text/event-stream") as response:
            content_type = response.getheader("Content-Type")
            if (not isinstance(content_type, str)
                    or content_type.split(";", 1)[0].strip().lower() != "text/event-stream"):
                raise ClientError("API did not return an event stream. No retry was attempted.", code="unsupported_stream")
            for event in self._stream_events(response):
                if event == "[DONE]":
                    break
                try:
                    chunk = json.loads(event, parse_constant=_reject_constant,
                                       parse_float=_json_float, object_pairs_hook=_unique_object)
                except (ValueError, UnicodeError, RecursionError):
                    raise ClientError("API returned invalid streaming JSON. No retry was attempted.", code="invalid_json") from None
                if not isinstance(chunk, dict):
                    raise ClientError("API returned an invalid streaming response. No retry was attempted.", code="invalid_fields")
                if "error" in chunk:
                    raise ClientError("API returned a streaming error; details were suppressed. No retry was attempted.", code="provider_error")
                if "object" in chunk and chunk["object"] != "chat.completion.chunk":
                    raise ClientError("API returned an invalid streaming response. No retry was attempted.", code="invalid_fields")
                usage = chunk.get("usage")
                if usage is not None:
                    if not isinstance(usage, dict):
                        raise ClientError("API returned invalid token usage.", code="invalid_fields")
                    _count(usage.get("total_tokens"))
                    prompt_count = _count(usage.get("prompt_tokens"))
                    completion_count = _count(usage.get("completion_tokens"))
                    details = usage.get("completion_tokens_details")
                    if details is not None:
                        if not isinstance(details, dict):
                            raise ClientError("API returned invalid token usage details.", code="invalid_fields")
                        _count(details.get("reasoning_tokens"))
                    if prompt_count is not None:
                        input_tokens = prompt_count
                    if completion_count is not None:
                        output_tokens = completion_count
                choices = chunk.get("choices")
                if choices == [] and isinstance(usage, dict):
                    continue
                if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                    raise ClientError("API returned invalid streaming choices. No retry was attempted.", code="invalid_fields")
                choice = choices[0]
                if type(choice.get("index")) is not int or choice["index"] != 0:
                    raise ClientError("API returned an invalid streaming choice index. No retry was attempted.", code="invalid_fields")
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    raise ClientError("API returned an invalid streaming delta. No retry was attempted.", code="invalid_fields")
                finish_reason = choice.get("finish_reason")
                if delta.get("refusal") or finish_reason == "content_filter":
                    raise ClientError("Model refused the request or content was filtered. No retry was attempted.", code="refused", finish_reason=finish_reason)
                if finish_reason == "length":
                    raise ClientError("Model reached an output limit before grading completed. No retry was attempted.", code="output_limit", finish_reason="length")
                if finish_reason not in (None, "stop"):
                    raise ClientError("API returned an unsupported streaming finish reason. No retry was attempted.", code="invalid_fields")
                if any(delta.get(field) is not None for field in ("tool_calls", "function_call")):
                    raise ClientError("Streaming tool calls are unsupported. No retry was attempted.", code="unsupported_stream")
                if "role" in delta and delta["role"] != "assistant":
                    raise ClientError("API returned an invalid streaming role. No retry was attempted.", code="invalid_fields")
                for field in ("content", "reasoning", "reasoning_content", "refusal"):
                    if delta.get(field) is not None and not isinstance(delta[field], str):
                        raise ClientError("API returned invalid streaming content. No retry was attempted.", code="invalid_fields")
                # Reasoning fields are deliberately neither appended nor retained.
                content = delta.get("content")
                if content:
                    candidate = frame.feed(content)
                    if candidate is not None:
                        try:
                            parsed = json.loads(candidate, parse_constant=_reject_constant, parse_float=_json_float,
                                                object_pairs_hook=_unique_object)
                            if not isinstance(parsed, dict):
                                raise ValueError("Expected object")
                        except (ValueError, UnicodeError, RecursionError):
                            raise ClientError("Model returned invalid grading JSON. No retry was attempted.", code="invalid_json") from None
                        try:
                            validate(parsed)
                        except Exception:
                            raise ClientError("Model returned invalid grading fields. No retry was attempted.", code="invalid_fields") from None
                        return Completion(candidate, input_tokens, output_tokens, "stop")
                if finish_reason == "stop":
                    break
        raise ClientError("Stream ended without a complete valid grading answer. No retry was attempted.", code="incomplete_stream")

    @staticmethod
    def _stream_events(response, *, solver_eof=False, accepted=None):
        """Read UTF-8 SSE events, including comments and multiline data."""
        data: list[str] = []
        event_type = ""
        while True:
            line = response.readline()
            # Socket shutdown can return a buffered fragment. Once the user
            # accepted a prefix, no subsequent bytes belong to that result.
            if accepted is not None and accepted():
                return
            if not line:
                if not solver_eof or not (data or event_type):
                    return
                # A solver connection can end after the final data line but
                # before its blank delimiter. Only a whole event can contribute.
                if event_type in ("", "message") and data:
                    pending = "\n".join(data)
                    if pending != "[DONE]":
                        try:
                            json.loads(pending)
                        except (ValueError, RecursionError):
                            return
            else:
                record_network_activity("read_body", received_bytes=len(line))
            try:
                text = line.decode("utf-8").removesuffix("\n").removesuffix("\r")
            except UnicodeDecodeError as exc:
                if (solver_eof and event_type in ("", "message") and not line.endswith((b"\r", b"\n"))
                        and exc.reason == "unexpected end of data" and exc.end == len(line)):
                    # The final SSE line was cut off inside a code point.
                    return
                raise ClientError("API returned invalid streaming text. No retry was attempted.", code="invalid_json") from None
            if not text:
                if event_type not in ("", "message"):
                    raise ClientError("API returned a streaming event error; details were suppressed. No retry was attempted.", code="provider_error")
                if data:
                    yield "\n".join(data)
                if not line:
                    return
                data = []
                event_type = ""
                continue
            if text.startswith(":"):
                continue
            field, separator, value = text.partition(":")
            if separator and value.startswith(" "):
                value = value[1:]
            if field == "data":
                data.append(value)
            elif field == "event":
                event_type = value
