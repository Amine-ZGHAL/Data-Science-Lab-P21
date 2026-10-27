"""Small Swiss AI client with a fixed destination and no implicit retries.

API reference:
https://serving.swissai.svc.cscs.ch/guides/01-getting-started/openwebui

Uses a direct, certificate-verified TLS connection. Environment proxy settings,
redirects, external image URLs, and alternative API hosts are not supported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import math
import os
import socket
import ssl
import sys
from urllib.parse import urlsplit


BASE_URL = "https://api.swissai.svc.cscs.ch/v1"
API_HOST = "api.swissai.svc.cscs.ch"
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MACOS_CA_FILE = "/etc/ssl/cert.pem"
DEFAULT_CONNECT_TIMEOUT = 30
DEFAULT_RESPONSE_TIMEOUT = 3600


class ClientError(ValueError):
    """A safe-to-display error that never includes request or response bodies."""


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
        super().__init__(message)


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
                              "Install Python's certificates; certificate verification remains required.") from None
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
        raise ClientError("API returned invalid token counts.")
    return value


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _reject_constant(_: str) -> None:
    raise ValueError("Non-finite JSON number")


class SwissClient:
    """Authenticated inference client; credentials are intentionally absent from repr."""

    __slots__ = ("_api_key", "base_url", "model", "temperature", "timeout", "connect_timeout", "reasoning_effort")

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout: float = DEFAULT_RESPONSE_TIMEOUT,
        *,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        reasoning_effort: str | None = None,
    ) -> None:
        if (
            not isinstance(base_url, str)
            or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in base_url)
            or "?" in base_url
            or "#" in base_url
        ):
            raise ClientError("Use the documented Swiss AI HTTPS base URL.")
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
            raise ClientError("Use the documented Swiss AI HTTPS base URL.")
        if (
            not isinstance(api_key, str)
            or not api_key
            or any(not 33 <= ord(c) <= 126 for c in api_key)
            or len(api_key) > 8192
        ):
            raise ClientError("Set a valid Swiss AI API key locally.")
        if (
            not isinstance(model, str)
            or not model.strip()
            or len(model) > 512
            or any(ord(c) < 32 or ord(c) == 127 for c in model)
        ):
            raise ClientError("Select a model ID returned by the model listing.")
        if not _finite_number(temperature) or not 0 <= temperature <= 2:
            raise ClientError("Temperature must be a finite number from 0 to 2.")
        if not _finite_number(timeout) or not 0 < timeout <= 3600:
            raise ClientError("Response timeout must be a finite number greater than 0 and at most 3600 seconds.")
        if not _finite_number(connect_timeout) or not 0 < connect_timeout <= 120:
            raise ClientError("Connection timeout must be a finite number greater than 0 and at most 120 seconds.")
        if reasoning_effort not in (None, "low", "high", "max"):
            raise ClientError("Reasoning effort must be low, high, max, or unspecified.")
        if reasoning_effort is not None and model.rsplit("/", 1)[-1].casefold() != "glm-5.3":
            raise ClientError("Explicit reasoning effort is supported only for GLM-5.3.")
        self.base_url = BASE_URL
        self._api_key = api_key
        self.model = model
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.connect_timeout = float(connect_timeout)
        self.reasoning_effort = reasoning_effort

    def __repr__(self) -> str:
        return "<SwissClient: direct Swiss AI connection; credentials hidden>"

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = None
        if payload is not None:
            try:
                body = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
            except (ValueError, TypeError, UnicodeError, OverflowError):
                raise ClientError("Request must contain valid JSON data.") from None
            if len(body) > MAX_REQUEST_BYTES:
                raise ClientError("Request is too large; reduce question or image size.")
        connection = None
        response = None
        response_timeout = min(self.timeout, DEFAULT_CONNECT_TIMEOUT) if method == "GET" and path == "models" else self.timeout
        timeout_limit = self.connect_timeout
        timeout_phase = "establishing HTTPS"
        try:
            connection = http.client.HTTPSConnection(
                API_HOST, port=443, timeout=self.connect_timeout, context=verified_ssl_context()
            )
            # Complete DNS/TCP/TLS setup before sending credentials. The longer
            # inference limit applies only to the connected socket's I/O waits.
            connection.connect()
            connection.sock.settimeout(response_timeout)
            timeout_limit = response_timeout
            timeout_phase = "sending the request"
            connection.request(
                method,
                "/v1/" + path,
                body=body,
                headers={
                    "Authorization": "Bearer " + self._api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                },
            )
            timeout_phase = "waiting for the response"
            response = connection.getresponse()
            # http.client does not follow redirects, and error bodies are not read.
            if not 200 <= response.status < 300:
                if 300 <= response.status < 400:
                    raise ClientError("API redirect refused; no retry was attempted.")
                raise ClientError(f"API request failed (HTTP {response.status}); no retry was attempted.")
            declared_length = response.getheader("Content-Length")
            if declared_length is not None:
                try:
                    length = int(declared_length)
                except (ValueError, TypeError):
                    raise ClientError("API returned invalid response headers.") from None
                if not 0 <= length <= MAX_RESPONSE_BYTES:
                    raise ClientError("API response exceeds the size limit.")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ClientError("API response exceeds the size limit.")
        except ClientError:
            raise
        except ssl.SSLCertVerificationError:
            raise ClientError("HTTPS certificate verification failed. Check the local Python certificate setup; "
                              "verification remains enabled. No retry was attempted.") from None
        except ssl.SSLError:
            raise ClientError("The secure HTTPS connection could not be established. No retry was attempted.") from None
        except socket.gaierror:
            raise ClientError("Cannot resolve the Swiss AI API hostname. Check internet access and DNS. "
                              "No retry was attempted.") from None
        except TimeoutError:
            raise ClientError(f"The Swiss AI request timed out while {timeout_phase} "
                              f"({timeout_limit:g}-second socket limit). No retry was attempted.") from None
        except (OSError, http.client.HTTPException, ValueError, UnicodeError):
            raise ClientError("API connection failed; no retry was attempted.") from None
        finally:
            # Closing failed sockets must not replace a safe error with a raw one.
            for resource in (response, connection):
                if resource is not None:
                    try:
                        resource.close()
                    except (OSError, http.client.HTTPException):
                        pass
        try:
            data = json.loads(raw, parse_constant=_reject_constant)
        except (ValueError, UnicodeError, RecursionError):
            raise ClientError("API returned invalid JSON.") from None
        if not isinstance(data, dict):
            raise ClientError("API returned an invalid response structure.")
        if "error" in data:
            raise ClientError("API returned an error; response details were suppressed.")
        return data

    def list_models(self) -> list[str]:
        """List current model IDs, without making an inference request."""
        data = self._request("GET", "models").get("data")
        if not isinstance(data, list):
            raise ClientError("API returned an invalid model listing.")
        names = []
        for item in data:
            name = item.get("id") if isinstance(item, dict) else None
            if (
                not isinstance(name, str)
                or not name.strip()
                or len(name) > 512
                or any(ord(c) < 32 or ord(c) == 127 for c in name)
            ):
                raise ClientError("API returned an invalid model listing.")
            names.append(name)
        return sorted(set(names))

    def complete(self, messages: list[dict], max_tokens: int | None = None) -> Completion:
        """One request; None omits the app cap and uses the service's defaults."""
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
            raise ClientError("max_tokens must be a positive integer or omitted.")
        if not isinstance(messages, list) or not messages:
            raise ClientError("Provide a nonempty list of messages.")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in (
                "system", "user", "assistant", "tool"
            ):
                raise ClientError("Request contains an invalid message.")
            content = message.get("content")
            if not isinstance(content, (str, list)):
                raise ClientError("Messages must contain text or inline image content.")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        raise ClientError("Request contains an invalid content block.")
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
                        raise ClientError("Only text and inline PNG, JPEG, or WebP images are accepted.")
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "stream": False,
            "n": 1,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        # GLM-5.3's documented serving option is opt-in. Other models retain
        # their existing request shape and the provider controls any default.
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        data = self._request("POST", "chat/completions", payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ClientError("API returned an invalid completion structure.")
        choice = choices[0]
        message = choice.get("message")
        finish_reason = choice.get("finish_reason")
        if not isinstance(message, dict):
            raise ClientError("API returned an invalid completion message.")
        if message.get("refusal") or finish_reason == "content_filter":
            raise ClientError("Model refused the request or content was filtered.")
        if finish_reason not in ("stop", "length"):
            raise ClientError("API returned an unsupported completion finish reason.")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ClientError("API returned an invalid completion content type.")
        usage = data.get("usage")
        if usage is None:
            usage = {}
        if not isinstance(usage, dict):
            raise ClientError("API returned invalid token usage.")
        _count(usage.get("total_tokens"))
        input_tokens = _count(usage.get("prompt_tokens"))
        output_tokens = _count(usage.get("completion_tokens"))
        if content is None or not content.strip():
            details = usage.get("completion_tokens_details")
            if details is None:
                details = {}
            if not isinstance(details, dict):
                raise ClientError("API returned invalid token usage details.")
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
