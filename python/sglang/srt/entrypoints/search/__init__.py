# SPDX-License-Identifier: Apache-2.0
"""Built-in search backends for SGLang entrypoints."""

from sglang.srt.entrypoints.search.backend import (
    DEFAULT_WEB_SEARCH_PROVIDER,
    DISABLED_WEB_SEARCH_PROVIDERS,
    SUPPORTED_WEB_SEARCH_PROVIDERS,
    BrowserSearchBackend,
    create_web_search_backend,
    has_native_web_search_config,
)
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalClientError,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.exa_client import (
    ExaClient,
    ExaClientError,
    ExaSearchConfig,
)

__all__ = [
    "BrowserSearchBackend",
    "DEFAULT_WEB_SEARCH_PROVIDER",
    "DISABLED_WEB_SEARCH_PROVIDERS",
    "EpochalClient",
    "EpochalClientError",
    "EpochalSearchConfig",
    "ExaClient",
    "ExaClientError",
    "ExaSearchConfig",
    "SUPPORTED_WEB_SEARCH_PROVIDERS",
    "create_web_search_backend",
    "has_native_web_search_config",
]
