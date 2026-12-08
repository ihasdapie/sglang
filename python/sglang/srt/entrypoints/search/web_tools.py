# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic built-in web_search and web_fetch tools for all endpoints."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import orjson

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.entrypoints.search.backend import BrowserSearchBackend

BUILTIN_WEB_SEARCH_NAME = "web_search"
BUILTIN_WEB_FETCH_NAME = "web_fetch"
DEFAULT_MAX_FETCH_CHARS = 12_000
DEFAULT_MAX_SNIPPET_CHARS = 1_000

_CONTEXT_SIZE_TO_NUM_RESULTS = {
    "low": 5,
    "medium": 10,
    "high": 20,
}

MISSING_BACKEND_ERROR = (
    "web_search requires a search backend. Native Epochal web search works "
    "without an API key by default (unset SGLANG_WEB_SEARCH_PROVIDER or set "
    "SGLANG_WEB_SEARCH_PROVIDER=epochal, optionally with EPOCHAL_API_KEY from "
    "https://console.epochal.com/keys for higher limits), set "
    "SGLANG_WEB_SEARCH_PROVIDER=exa with EXA_API_KEY for Exa, or configure a "
    "browser MCP tool server."
)

MISSING_TOOL_PARSER_ERROR = (
    "Native web_search for non-GPT-OSS models requires --tool-call-parser to "
    "be configured on the SGLang server."
)


@dataclass
class WebToolConfig:
    """Configuration for server-executed web_search and web_fetch tools."""

    enable_search: bool = False
    enable_fetch: bool = False
    search_tool_name: str = BUILTIN_WEB_SEARCH_NAME
    fetch_tool_name: str = BUILTIN_WEB_FETCH_NAME
    allowed_domains: list[str] | None = None
    blocked_domains: list[str] | None = None
    location: str | dict[str, Any] | None = None
    num_results: int | None = None
    max_uses: int | None = None
    max_fetch_chars: int = DEFAULT_MAX_FETCH_CHARS

    @property
    def enabled(self) -> bool:
        return self.enable_search or self.enable_fetch

    @property
    def builtin_names(self) -> set[str]:
        names: set[str] = set()
        if self.enable_search:
            names.add(self.search_tool_name)
        if self.enable_fetch:
            names.add(self.fetch_tool_name)
        return names

    @property
    def max_turns(self) -> int:
        env_cap = max(1, envs.SGLANG_WEB_SEARCH_MAX_CALLS.get())
        if self.max_uses is not None and self.max_uses > 0:
            return min(self.max_uses, env_cap)
        return env_cap

    def kind_for_name(self, name: str | None) -> Literal["search", "fetch"] | None:
        if not name:
            return None
        if self.enable_search and name == self.search_tool_name:
            return "search"
        if self.enable_fetch and name == self.fetch_tool_name:
            return "fetch"
        return None


@dataclass
class WebToolExecution:
    """Outcome of one server-executed web_search or web_fetch call."""

    call_id: str
    kind: Literal["search", "fetch"]
    tool_name: str
    arguments: dict[str, Any]
    formatted_output: str
    query: str | None = None
    url: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def _pick_non_colliding_name(preferred: str, taken_names: set[str]) -> str:
    if preferred not in taken_names:
        return preferred
    candidate = f"__sglang_{preferred}"
    suffix = 1
    while candidate in taken_names:
        suffix += 1
        candidate = f"__sglang_{preferred}_{suffix}"
    return candidate


def _num_results_from_context_size(context_size: Any) -> int | None:
    if isinstance(context_size, str):
        return _CONTEXT_SIZE_TO_NUM_RESULTS.get(context_size.strip().lower())
    return None


def _domain_matches(host: str, rule: str) -> bool:
    host = host.lower().strip(".")
    rule_host = rule.lower().strip()
    if "://" in rule_host:
        rule_host = urlparse(rule_host).hostname or rule_host
    rule_host = rule_host.split("/", 1)[0].lstrip("*.").strip(".")
    if not rule_host:
        return False
    return host == rule_host or host.endswith(f".{rule_host}")


def _check_fetch_url_domains(url: str, config: WebToolConfig) -> str | None:
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if config.allowed_domains and not any(
        _domain_matches(host, d) for d in config.allowed_domains
    ):
        return f"URL {url!r} is not in allowed_domains."
    if config.blocked_domains and any(
        _domain_matches(host, d) for d in config.blocked_domains
    ):
        return f"URL {url!r} is blocked by blocked_domains."
    return None


def extract_responses_web_tool_config(
    tools: list[Any],
    existing_names: set[str],
) -> WebToolConfig | None:
    """Build a WebToolConfig from Responses API ``tools`` declarations."""
    enable_search = False
    enable_fetch = False
    allowed_domains: list[str] = []
    location: str | dict[str, Any] | None = None
    num_results: int | None = None

    for tool in tools or []:
        t_type = getattr(tool, "type", None)
        if t_type not in ("web_search", "web_search_preview", "web_fetch"):
            continue
        raw = tool.model_dump(exclude_none=True) if hasattr(tool, "model_dump") else {}
        if t_type in ("web_search", "web_search_preview"):
            enable_search = True
            # Native web_search exposes both search and page fetch to the model.
            enable_fetch = True
        elif t_type == "web_fetch":
            enable_fetch = True

        filters = raw.get("filters")
        if isinstance(filters, dict):
            for domain in filters.get("allowed_domains") or []:
                if isinstance(domain, str) and domain not in allowed_domains:
                    allowed_domains.append(domain)
        if raw.get("user_location") is not None and location is None:
            location = raw["user_location"]
        if num_results is None:
            num_results = _num_results_from_context_size(raw.get("search_context_size"))

    if not (enable_search or enable_fetch):
        return None

    taken = set(existing_names)
    search_name = _pick_non_colliding_name(BUILTIN_WEB_SEARCH_NAME, taken)
    taken.add(search_name)
    fetch_name = _pick_non_colliding_name(BUILTIN_WEB_FETCH_NAME, taken)
    return WebToolConfig(
        enable_search=enable_search,
        enable_fetch=enable_fetch,
        search_tool_name=search_name,
        fetch_tool_name=fetch_name,
        allowed_domains=allowed_domains or None,
        location=location,
        num_results=num_results,
    )


def extract_chat_web_tool_config(
    web_search_options: Any,
    existing_names: set[str],
) -> WebToolConfig | None:
    """Build a WebToolConfig from Chat Completions ``web_search_options``."""
    if web_search_options is None:
        return None
    raw = (
        web_search_options.model_dump(exclude_none=True)
        if hasattr(web_search_options, "model_dump")
        else dict(web_search_options)
        if isinstance(web_search_options, dict)
        else {}
    )
    user_location = raw.get("user_location")
    if isinstance(user_location, dict) and isinstance(
        user_location.get("approximate"), dict
    ):
        user_location = user_location["approximate"]

    taken = set(existing_names)
    search_name = _pick_non_colliding_name(BUILTIN_WEB_SEARCH_NAME, taken)
    taken.add(search_name)
    fetch_name = _pick_non_colliding_name(BUILTIN_WEB_FETCH_NAME, taken)
    return WebToolConfig(
        enable_search=True,
        enable_fetch=True,
        search_tool_name=search_name,
        fetch_tool_name=fetch_name,
        allowed_domains=list(raw["allowed_domains"])
        if raw.get("allowed_domains")
        else None,
        blocked_domains=list(raw["blocked_domains"])
        if raw.get("blocked_domains")
        else None,
        location=user_location,
        num_results=_num_results_from_context_size(raw.get("search_context_size")),
    )


def build_builtin_chat_tools(config: WebToolConfig) -> list[Tool]:
    """Return OpenAI ``Tool`` definitions for the enabled web tools."""
    from sglang.srt.entrypoints.openai.protocol import Function, Tool

    tools: list[Tool] = []
    if config.enable_search:
        tools.append(
            Tool(
                type="function",
                function=Function(
                    name=config.search_tool_name,
                    description=(
                        "Search the live web for up-to-date information. "
                        "Returns ranked results with titles, URLs, and snippets."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query to look up on the web.",
                            }
                        },
                        "required": ["query"],
                    },
                ),
            )
        )
    if config.enable_fetch:
        tools.append(
            Tool(
                type="function",
                function=Function(
                    name=config.fetch_tool_name,
                    description=(
                        "Fetch and read the text contents of a web page by URL."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "Full http or https URL of the page to read.",
                            }
                        },
                        "required": ["url"],
                    },
                ),
            )
        )
    return tools


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _best_snippet(result: dict[str, Any]) -> str:
    snippet = result.get("snippet")
    if snippet:
        return _truncate(str(snippet), DEFAULT_MAX_SNIPPET_CHARS)
    highlights = result.get("highlights") or []
    if highlights:
        return _truncate(str(highlights[0]), DEFAULT_MAX_SNIPPET_CHARS)
    summary = result.get("summary")
    if summary:
        return _truncate(str(summary), DEFAULT_MAX_SNIPPET_CHARS)
    text = result.get("text")
    if text:
        return _truncate(str(text), DEFAULT_MAX_SNIPPET_CHARS)
    return ""


def _format_search_output(query: str, results: list[dict[str, Any]]) -> str:
    lines = [f"Search results for: {query}"]
    if not results:
        lines.append("No results found.")
        return "\n".join(lines)
    for idx, item in enumerate(results, start=1):
        title = item.get("title") or "Untitled"
        url = item.get("url") or item.get("id") or ""
        snippet = _best_snippet(item)
        lines.append("")
        lines.append(f"[{idx}] {title}")
        if url:
            lines.append(f"URL: {url}")
        if snippet:
            lines.append(f"Snippet: {snippet}")
    return "\n".join(lines)


def _format_fetch_output(
    url: str, page: dict[str, Any] | None, *, max_chars: int
) -> str:
    if not page:
        return f"No page contents returned for {url}."
    title = page.get("title") or "Untitled"
    page_url = page.get("final_url") or page.get("url") or url
    text = page.get("text") or _best_snippet(page) or page.get("summary") or ""
    body = _truncate(str(text), max_chars) if text else "No page text available."
    return f"Page: {title}\nURL: {page_url}\n\n{body}"


def _parse_args(raw_args: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not raw_args:
        return {}
    parsed = orjson.loads(raw_args)
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return parsed


async def execute_web_tool_call(
    backend: BrowserSearchBackend,
    *,
    call_id: str,
    tool_name: str,
    raw_arguments: str | dict[str, Any] | None,
    config: WebToolConfig,
) -> WebToolExecution:
    """Execute one built-in ``web_search`` or ``web_fetch`` call against ``backend``."""
    kind = config.kind_for_name(tool_name)
    if kind is None:
        raise ValueError(f"Tool {tool_name!r} is not an enabled built-in web tool")

    try:
        args = _parse_args(raw_arguments)
    except Exception as exc:
        err = f"Invalid tool arguments for {tool_name}: {exc}"
        return WebToolExecution(
            call_id=call_id,
            kind=kind,
            tool_name=tool_name,
            arguments={},
            formatted_output=err,
            error=err,
        )

    if kind == "search":
        query = str(args.get("query") or "").strip()
        if not query:
            err = "web_search requires a non-empty 'query' argument."
            return WebToolExecution(
                call_id=call_id,
                kind="search",
                tool_name=tool_name,
                arguments=args,
                formatted_output=err,
                query="",
                error=err,
            )
        try:
            data = await backend.search(
                query,
                num_results=config.num_results,
                domains=config.allowed_domains,
                exclude_domains=config.blocked_domains,
                location=config.location,
            )
            results = list(data.get("results") or [])
            return WebToolExecution(
                call_id=call_id,
                kind="search",
                tool_name=tool_name,
                arguments={"query": query},
                formatted_output=_format_search_output(query, results),
                query=query,
                results=results,
            )
        except Exception as exc:
            err = f"web_search failed: {exc}"
            return WebToolExecution(
                call_id=call_id,
                kind="search",
                tool_name=tool_name,
                arguments={"query": query},
                formatted_output=err,
                query=query,
                error=err,
            )

    # kind == "fetch"
    url = str(args.get("url") or "").strip()
    if not url:
        err = "web_fetch requires a non-empty 'url' argument."
        return WebToolExecution(
            call_id=call_id,
            kind="fetch",
            tool_name=tool_name,
            arguments=args,
            formatted_output=err,
            url="",
            error=err,
        )
    domain_err = _check_fetch_url_domains(url, config)
    if domain_err:
        return WebToolExecution(
            call_id=call_id,
            kind="fetch",
            tool_name=tool_name,
            arguments={"url": url},
            formatted_output=domain_err,
            url=url,
            error=domain_err,
        )
    try:
        data = await backend.contents([url])
        results = list(data.get("results") or [])
        page = results[0] if results else None
        err = None
        if page and page.get("status") == "error":
            err = str(page.get("text") or "Page could not be fetched.")
        return WebToolExecution(
            call_id=call_id,
            kind="fetch",
            tool_name=tool_name,
            arguments={"url": url},
            formatted_output=_format_fetch_output(
                url, page, max_chars=config.max_fetch_chars
            ),
            url=url,
            results=results,
            error=err,
        )
    except Exception as exc:
        err = f"web_fetch failed: {exc}"
        return WebToolExecution(
            call_id=call_id,
            kind="fetch",
            tool_name=tool_name,
            arguments={"url": url},
            formatted_output=err,
            url=url,
            error=err,
        )


async def execute_web_tool_calls(
    backend: BrowserSearchBackend,
    calls: list[tuple[str, str, str | dict[str, Any] | None]],
    config: WebToolConfig,
) -> list[WebToolExecution]:
    """Execute one or more built-in web calls concurrently."""
    return list(
        await asyncio.gather(
            *(
                execute_web_tool_call(
                    backend,
                    call_id=call_id,
                    tool_name=tool_name,
                    raw_arguments=raw_args,
                    config=config,
                )
                for call_id, tool_name, raw_args in calls
            )
        )
    )


def build_url_citations(executions: list[WebToolExecution]) -> list[dict[str, Any]]:
    """Build OpenAI Chat Completions ``url_citation`` annotations from executions."""
    seen: set[str] = set()
    citations: list[dict[str, Any]] = []
    for ex in executions:
        for item in ex.results:
            url = item.get("final_url") or item.get("url")
            if not url or url in seen:
                continue
            seen.add(url)
            citations.append(
                {
                    "type": "url_citation",
                    "url_citation": {
                        "url": url,
                        "title": item.get("title") or url,
                    },
                }
            )
    return citations
