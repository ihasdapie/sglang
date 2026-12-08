# SPDX-License-Identifier: Apache-2.0
"""Provider selection and shared protocol for SGLang's native web search backends."""

from typing import Any, Protocol

from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.exa_client import (
    ExaClient,
    ExaSearchConfig,
)
from sglang.srt.environ import envs

DEFAULT_WEB_SEARCH_PROVIDER = "epochal"
SUPPORTED_WEB_SEARCH_PROVIDERS = ("epochal", "exa")


class BrowserSearchBackend(Protocol):
    """Normalized interface shared by built-in web search/fetch backends."""

    async def search(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    async def contents(self, urls: list[str]) -> dict[str, Any]: ...

    async def close(self) -> None: ...


def has_native_web_search_config() -> bool:
    """Return True if any native web search provider or API key is configured."""
    return bool(
        envs.SGLANG_WEB_SEARCH_PROVIDER.get()
        or envs.EPOCHAL_API_KEY.get()
        or envs.EXA_API_KEY.get()
    )


def create_web_search_backend() -> BrowserSearchBackend | None:
    """Instantiate the configured web search backend.

    Epochal is the primary/default provider: when ``SGLANG_WEB_SEARCH_PROVIDER``
    is unset, ``EPOCHAL_API_KEY`` is checked first and ``EXA_API_KEY`` serves as
    the fallback so existing Exa deployments keep working unchanged.
    """
    raw_provider = envs.SGLANG_WEB_SEARCH_PROVIDER.get()
    provider = raw_provider.strip().lower() if raw_provider else None

    if provider == "epochal":
        api_key = envs.EPOCHAL_API_KEY.get()
        if not api_key:
            raise ValueError(
                "EPOCHAL_API_KEY is required when SGLANG_WEB_SEARCH_PROVIDER=epochal"
            )
        return EpochalClient(api_key, config=EpochalSearchConfig.from_env())

    if provider == "exa":
        api_key = envs.EXA_API_KEY.get()
        if not api_key:
            raise ValueError(
                "EXA_API_KEY is required when SGLANG_WEB_SEARCH_PROVIDER=exa"
            )
        return ExaClient(api_key, config=ExaSearchConfig.from_env())

    if provider is not None:
        choices = ", ".join(repr(p) for p in SUPPORTED_WEB_SEARCH_PROVIDERS)
        raise ValueError(f"SGLANG_WEB_SEARCH_PROVIDER must be one of {choices}")

    # Auto-select when SGLANG_WEB_SEARCH_PROVIDER is unset: Epochal first, then Exa.
    epochal_key = envs.EPOCHAL_API_KEY.get()
    if epochal_key:
        return EpochalClient(epochal_key, config=EpochalSearchConfig.from_env())

    exa_key = envs.EXA_API_KEY.get()
    if exa_key:
        return ExaClient(exa_key, config=ExaSearchConfig.from_env())

    return None
