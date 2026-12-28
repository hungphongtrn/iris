"""OpenRouter wire client and scripted wire-level mock server."""

from iris.adapters.openrouter.client import (
    DEFAULT_BASE_URL,
    DEFAULT_BUSY_LIMIT_S,
    DEFAULT_HTTP_REFERER,
    DEFAULT_RETRY_BASE_DELAY_S,
    DEFAULT_TITLE,
    OpenRouterClient,
)
from iris.adapters.openrouter.mock_server import (
    DEFAULT_MOCK_MODEL,
    ErrorStep,
    MockOpenRouter,
    MockToolCall,
    MockUsage,
    RawStep,
    StreamDropStep,
    TextStep,
    ToolCallStep,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_BUSY_LIMIT_S",
    "DEFAULT_HTTP_REFERER",
    "DEFAULT_MOCK_MODEL",
    "DEFAULT_RETRY_BASE_DELAY_S",
    "DEFAULT_TITLE",
    "ErrorStep",
    "MockOpenRouter",
    "MockToolCall",
    "MockUsage",
    "OpenRouterClient",
    "RawStep",
    "StreamDropStep",
    "TextStep",
    "ToolCallStep",
]
