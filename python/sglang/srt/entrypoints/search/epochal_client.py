# SPDX-License-Identifier: Apache-2.0
import asyncio
from typing import Any, Optional

import aiohttp
import msgspec

from sglang.srt.environ import envs
from sglang.srt.utils import print_warning_once

EPOCHAL_API_BASE_URL = "https://api.epochal.com"
EPOCHAL_DEFAULT_NUM_RESULTS = 10
EPOCHAL_MIN_RESULTS = 1
EPOCHAL_MAX_RESULTS = 20
EPOCHAL_DEFAULT_MAX_CHARACTERS = 50_000
EPOCHAL_MAX_CHARACTERS = 1_000_000


class EpochalClientError(RuntimeError):
    """Raised when an Epochal API request fails."""


class EpochalSearchConfig(msgspec.Struct, frozen=True, kw_only=True):
    num_results: int = EPOCHAL_DEFAULT_NUM_RESULTS

    @classmethod
    def from_env(cls) -> "EpochalSearchConfig":
        num_results = envs.SGLANG_EPOCHAL_NUM_RESULTS.get()
        if not EPOCHAL_MIN_RESULTS <= num_results <= EPOCHAL_MAX_RESULTS:
            print_warning_once(
                f"Ignoring invalid SGLANG_EPOCHAL_NUM_RESULTS={num_results!r}; "
                f"expected a value from {EPOCHAL_MIN_RESULTS} to {EPOCHAL_MAX_RESULTS}."
            )
            num_results = EPOCHAL_DEFAULT_NUM_RESULTS
        return cls(num_results=num_results)


def _normalize_epochal_location(location: str | dict[str, Any] | None) -> Any:
    """Translate OpenAI/Anthropic location dicts to Epochal's Location schema."""
    if location is None:
        return None
    if isinstance(location, str):
        code = location.strip().upper()
        return code if len(code) == 2 and code.isalpha() else None
    if isinstance(location, dict):
        country = location.get("country")
        latitude = location.get("latitude")
        longitude = location.get("longitude")
        if latitude is not None and longitude is not None:
            place: dict[str, Any] = {
                "latitude": float(latitude),
                "longitude": float(longitude),
            }
            if isinstance(country, str):
                code = country.strip().upper()
                if len(code) == 2 and code.isalpha():
                    place["country"] = code
            return place
        if isinstance(country, str):
            code = country.strip().upper()
            if len(code) == 2 and code.isalpha():
                return code
    return None


def _extract_error_message(response_text: str) -> str:
    """Return the human-readable error message from an Epochal JSON error body."""
    try:
        parsed = msgspec.json.decode(response_text)
    except Exception:
        return response_text
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"]
        if isinstance(parsed.get("message"), str):
            return parsed["message"]
    return response_text


class EpochalClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        config: Optional[EpochalSearchConfig] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ):
        resolved_key = (api_key or "").strip() or "keyless"
        self.api_key = resolved_key
        self.is_keyless = self.api_key == "keyless"
        self.config = config or EpochalSearchConfig()
        raw_base = (
            base_url or envs.SGLANG_EPOCHAL_BASE_URL.get() or EPOCHAL_API_BASE_URL
        )
        self.base_url = raw_base.rstrip("/")
        self.timeout = timeout
        self._session: Optional[aiohttp.ClientSession] = None
        self._session_lock = asyncio.Lock()

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _search_payload(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        effective_num = self.config.num_results if num_results is None else num_results
        effective_num = max(
            EPOCHAL_MIN_RESULTS, min(int(effective_num), EPOCHAL_MAX_RESULTS)
        )
        payload: dict[str, Any] = {
            "query": query,
            "num_results": effective_num,
        }
        cleaned_domains = [
            d.strip() for d in (domains or []) if isinstance(d, str) and d.strip()
        ]
        cleaned_exclude = [
            d.strip()
            for d in (exclude_domains or [])
            if isinstance(d, str) and d.strip()
        ]
        if cleaned_domains and cleaned_exclude:
            excluded_set = set(cleaned_exclude)
            cleaned_domains = [d for d in cleaned_domains if d not in excluded_set]
        if cleaned_domains:
            payload["domains"] = cleaned_domains
        if cleaned_exclude:
            payload["exclude_domains"] = cleaned_exclude
        normalized_location = _normalize_epochal_location(location)
        if normalized_location is not None:
            payload["location"] = normalized_location
        return payload

    def _fetch_payload(
        self, url: str, *, max_characters: int = EPOCHAL_DEFAULT_MAX_CHARACTERS
    ) -> dict[str, Any]:
        clamped = max(1, min(int(max_characters), EPOCHAL_MAX_CHARACTERS))
        return {
            "url": url,
            "max_characters": clamped,
        }

    async def search(
        self,
        query: str,
        *,
        num_results: int | None = None,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        location: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data = await self._post(
            "/v1/search",
            self._search_payload(
                query,
                num_results=num_results,
                domains=domains,
                exclude_domains=exclude_domains,
                location=location,
            ),
        )
        results = []
        for item in data.get("results") or []:
            snippet = item.get("snippet") or ""
            entry: dict[str, Any] = {
                "url": item.get("url") or "",
                "title": item.get("title") or "",
                "highlights": [snippet] if snippet else [],
                "snippet": snippet,
            }
            if item.get("text"):
                entry["text"] = item["text"]
            if item.get("published_at") is not None:
                entry["published_at"] = item["published_at"]
            results.append(entry)
        return {
            "requestId": data.get("request_id"),
            "results": results,
        }

    async def fetch(
        self, url: str, *, max_characters: int = EPOCHAL_DEFAULT_MAX_CHARACTERS
    ) -> dict[str, Any]:
        data = await self._post(
            "/v1/fetch",
            self._fetch_payload(url, max_characters=max_characters),
        )
        status = data.get("status", "success")
        page_error = data.get("page_error")
        if status == "error":
            err_msg = ""
            if isinstance(page_error, dict):
                code = page_error.get("http_status_code")
                detail = page_error.get("message") or "Page could not be fetched."
                err_msg = (
                    f"Unable to fetch page (HTTP {code}): {detail}"
                    if code is not None
                    else f"Unable to fetch page: {detail}"
                )
            else:
                err_msg = "Unable to fetch page."
            return {
                "url": url,
                "final_url": data.get("final_url") or url,
                "title": data.get("title") or "",
                "text": err_msg,
                "summary": data.get("description"),
                "status": "error",
                "page_error": page_error,
            }

        return {
            "url": url,
            "final_url": data.get("final_url") or url,
            "title": data.get("title") or "",
            "text": data.get("content") or "",
            "summary": data.get("description"),
            "status": "success",
            "page_error": None,
        }

    async def contents(
        self, urls: list[str], *, max_characters: int = EPOCHAL_DEFAULT_MAX_CHARACTERS
    ) -> dict[str, Any]:
        if not urls:
            return {"results": []}
        pages = await asyncio.gather(
            *(self.fetch(url, max_characters=max_characters) for url in urls)
        )
        return {"results": list(pages)}

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            async with self._session_lock:
                if self._session is None:
                    self._session = aiohttp.ClientSession(
                        timeout=aiohttp.ClientTimeout(total=self.timeout)
                    )
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        session = await self._get_session()
        url = f"{self.base_url}{path}"
        async with session.post(
            url,
            json=payload,
            headers=self._headers(),
        ) as response:
            response_text = await response.text()
            if response.status >= 400:
                detail = _extract_error_message(response_text)
                if response.status == 401:
                    if self.is_keyless:
                        raise EpochalClientError(
                            "Epochal API returned HTTP 401 in keyless mode. Set "
                            "EPOCHAL_API_KEY on the SGLang server "
                            f"(https://console.epochal.com/keys): {detail}"
                        )
                    raise EpochalClientError(
                        "Epochal API returned HTTP 401. Check EPOCHAL_API_KEY on the "
                        f"SGLang server: {detail}"
                    )
                if response.status == 429 and self.is_keyless:
                    raise EpochalClientError(
                        f"Epochal keyless rate limit reached (HTTP 429): {detail} "
                        "(Set EPOCHAL_API_KEY on the SGLang server for higher limits.)"
                    )
                raise EpochalClientError(
                    f"Epochal API request failed with status {response.status}: "
                    f"{detail}"
                )
            try:
                return await response.json()
            except Exception as exc:
                raise EpochalClientError(
                    f"Failed to decode Epochal API response: {response_text}"
                ) from exc
