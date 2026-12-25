"""Reading a Lambda event into the envelope, and the errors a request can end in."""

from __future__ import annotations

import base64
import binascii
import json
from typing import TYPE_CHECKING, cast

from pydantic import ValidationError

from iris.adapters.lambda_ import events as envelope_events

if TYPE_CHECKING:
    from iris.adapters.lambda_.events import LambdaEvent

MAX_VALIDATION_ERRORS = 20
HTTP_OK = 200
HTTP_ACCEPTED = 202
HTTP_BAD_REQUEST = 400
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
HTTP_CONFLICT = 409
HTTP_GONE = 410
HTTP_INTERNAL = 500
HTTP_UNAVAILABLE = 503


class RequestError(Exception):
    """Structured error that maps to an HTTP-style error response."""

    def __init__(  # noqa: PLR0913  # explicit HTTP error fields
        self,
        status: int,
        code: str,
        message: str,
        details: list[dict[str, object]] | None = None,
        *,
        retryable: bool = False,
        retry_after_ms: int | None = None,
    ) -> None:
        """Store status/code/message, optional details and retry hints."""
        self.status = status
        self.code = code
        self.message = message
        self.details = details
        self.retryable = retryable
        self.retry_after_ms = retry_after_ms
        super().__init__(message)


def error_payload(
    status: int,
    code: str,
    message: str,
    details: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Build the error response body shared by plain and proxy responses."""
    error: dict[str, object] = {"code": code, "message": message}
    if details is not None:
        error["details"] = details
    return {"ok": False, "status": status, "error": error}


def _details_from_validation(exc: ValidationError) -> list[dict[str, object]]:
    """Convert Pydantic validation errors into JSON-safe compact details."""
    return [
        {
            "loc": [str(part) for part in item["loc"]],
            "msg": str(item["msg"]),
            "type": str(item["type"]),
        }
        for item in exc.errors()[:MAX_VALIDATION_ERRORS]
    ]


def is_proxy_event(event: object) -> bool:
    """True for API Gateway REST/HTTP API or Lambda Function URL proxy events."""
    if not isinstance(event, dict):
        return False
    mapping = cast("dict[str, object]", event)
    if "requestContext" not in mapping:
        return False
    return "httpMethod" in mapping or mapping.get("version") == "2.0"


def _decode_proxy_body(event: dict[str, object]) -> object:
    """Extract and parse the JSON body of a proxy event."""
    body = event.get("body")
    if body is None or body == "":
        raise RequestError(HTTP_BAD_REQUEST, "invalid_body", "HTTP body is required")
    if isinstance(body, str):
        text = body
        if event.get("isBase64Encoded") is True:
            try:
                text = base64.b64decode(body, validate=True).decode("utf-8")
            except (binascii.Error, UnicodeDecodeError) as exc:
                raise RequestError(
                    HTTP_BAD_REQUEST, "invalid_body", "body is not valid base64 UTF-8"
                ) from exc
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RequestError(
                HTTP_BAD_REQUEST, "invalid_json", f"body is not valid JSON: {exc.msg}"
            ) from exc
    if isinstance(body, (dict, list)):
        return body
    raise RequestError(HTTP_BAD_REQUEST, "invalid_body", "HTTP body must be a JSON string")


def _parse_envelope(data: object) -> LambdaEvent:
    """Validate decoded data as the Lambda event envelope, mapping errors to 400."""
    try:
        return envelope_events.parse_envelope(data)
    except ValidationError as exc:
        raise RequestError(
            HTTP_BAD_REQUEST,
            "invalid_request",
            "event does not match the iris Lambda envelope",
            _details_from_validation(exc),
        ) from exc


def extract_envelope(event: object, *, proxy: bool) -> LambdaEvent:
    """Decode a proxy body or plain event into the validated envelope."""
    if proxy:
        mapping = cast("dict[str, object]", event)
        return _parse_envelope(_decode_proxy_body(mapping))
    return _parse_envelope(event)
