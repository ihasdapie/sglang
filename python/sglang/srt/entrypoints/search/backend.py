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
DISABLED_WEB_SEARCH_PROVIDERS = frozenset({"none", "off", "disabled"})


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


def _normalized_provider() -> str | None:
    raw_provider = envs.SGLANG_WEB_SEARCH_PROVIDER.get()
    if raw_provider is None:
        return None
    provider = raw_provider.strip().lower()
    return provider or None


def _clean_env(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def has_native_web_search_config() -> bool:
    """Return True unless native web search is explicitly disabled.

    Epochal supports keyless free-tier access out of the box when no API key is
    set. Set ``SGLANG_WEB_SEARCH_PROVIDER=none`` (or ``off`` / ``disabled``) to
    disable native web search.
    """
    return _normalized_provider() not in DISABLED_WEB_SEARCH_PROVIDERS


def create_web_search_backend() -> BrowserSearchBackend | None:
    """Instantiate the configured web search backend.

    Epochal is always the default provider: when ``SGLANG_WEB_SEARCH_PROVIDER``
    is unset (or ``epochal``), ``EpochalClient`` is used — with
    ``EPOCHAL_API_KEY`` if set, or Epochal's keyless free tier
    (``x-api-key: keyless``) otherwise, without falling back to Exa.

    Set ``SGLANG_WEB_SEARCH_PROVIDER=exa`` (with ``EXA_API_KEY``) to select Exa
    explicitly, or ``SGLANG_WEB_SEARCH_PROVIDER=none`` (``off`` / ``disabled``)
    to disable native web search.
    """
    provider = _normalized_provider() or DEFAULT_WEB_SEARCH_PROVIDER

    if provider in DISABLED_WEB_SEARCH_PROVIDERS:
        return None

    if provider == "epochal":
        return EpochalClient(
            _clean_env(envs.EPOCHAL_API_KEY.get()),
            config=EpochalSearchConfig.from_env(),
        )

    if provider == "exa":
        api_key = _clean_env(envs.EXA_API_KEY.get())
        if not api_key:
            raise ValueError(
                "EXA_API_KEY is required when SGLANG_WEB_SEARCH_PROVIDER=exa"
            )
        return ExaClient(api_key, config=ExaSearchConfig.from_env())

    choices = ", ".join(repr(p) for p in (*SUPPORTED_WEB_SEARCH_PROVIDERS, "none"))
    raise ValueError(f"SGLANG_WEB_SEARCH_PROVIDER must be one of {choices}")
