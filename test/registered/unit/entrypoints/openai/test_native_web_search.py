# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from types import SimpleNamespace

import orjson
from aiohttp import web
from openai_harmony import Message, Role

from sglang.srt.entrypoints.openai.tool_server import NativeToolServer
from sglang.srt.entrypoints.search.backend import (
    DEFAULT_WEB_SEARCH_PROVIDER,
    SUPPORTED_WEB_SEARCH_PROVIDERS,
    create_web_search_backend,
    has_native_web_search_config,
)
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalClientError,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.exa_client import ExaClient
from sglang.srt.entrypoints.tool import HarmonyBrowserTool
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


async def _start_mock_server(routes: dict[str, object]):
    app = web.Application()
    for path, handler in routes.items():
        app.router.add_post(path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


class TestWebSearchProviderSelection(unittest.TestCase):
    def test_epochal_is_primary_default(self):
        self.assertEqual(DEFAULT_WEB_SEARCH_PROVIDER, "epochal")
        self.assertEqual(SUPPORTED_WEB_SEARCH_PROVIDERS[0], "epochal")
        self.assertEqual(SUPPORTED_WEB_SEARCH_PROVIDERS, ("epochal", "exa"))

    def test_default_selection_always_uses_epochal_without_exa_fallback(self):
        # With no keys set, Epochal keyless free tier is enabled by default.
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override(None),
        ):
            self.assertTrue(has_native_web_search_config())
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertEqual(backend.api_key, "keyless")
            self.assertTrue(backend.is_keyless)

        # Even if EXA_API_KEY is set, default (unset provider) still uses
        # Epochal keyless rather than falling back to Exa.
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            self.assertTrue(has_native_web_search_config())
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertEqual(backend.api_key, "keyless")
            self.assertTrue(backend.is_keyless)

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override(None),
        ):
            self.assertTrue(has_native_web_search_config())
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertEqual(backend.api_key, "ep-key")
            self.assertFalse(backend.is_keyless)

        # When both keys are set without an explicit override, Epochal wins.
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertFalse(backend.is_keyless)

    def test_explicit_provider_selection_disable_and_validation(self):
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override("exa"),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            backend = create_web_search_backend()
            self.assertIsInstance(backend, ExaClient)

        # Explicit epochal without EPOCHAL_API_KEY uses keyless free tier,
        # even if EXA_API_KEY is set.
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override("epochal"),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            backend = create_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertEqual(backend.api_key, "keyless")
            self.assertTrue(backend.is_keyless)

        for disabled in ("none", "off", "disabled", "NONE"):
            with (
                envs.SGLANG_WEB_SEARCH_PROVIDER.override(disabled),
                envs.EPOCHAL_API_KEY.override("ep-key"),
                envs.EXA_API_KEY.override("exa-key"),
            ):
                self.assertFalse(has_native_web_search_config())
                self.assertIsNone(create_web_search_backend())

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override("exa"),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override(None),
        ):
            with self.assertRaisesRegex(ValueError, "EXA_API_KEY is required"):
                create_web_search_backend()

        with envs.SGLANG_WEB_SEARCH_PROVIDER.override("unknown"):
            with self.assertRaisesRegex(ValueError, "SGLANG_WEB_SEARCH_PROVIDER"):
                create_web_search_backend()

    def test_epochal_config_bounds(self):
        with envs.SGLANG_EPOCHAL_NUM_RESULTS.override(15):
            self.assertEqual(EpochalSearchConfig.from_env().num_results, 15)
        with envs.SGLANG_EPOCHAL_NUM_RESULTS.override(99):
            self.assertEqual(EpochalSearchConfig.from_env().num_results, 10)
        with envs.SGLANG_EPOCHAL_NUM_RESULTS.override(0):
            self.assertEqual(EpochalSearchConfig.from_env().num_results, 10)


class TestEpochalClientAndBrowserTool(unittest.IsolatedAsyncioTestCase):
    async def test_search_fetch_and_harmony_browser_flow(self):
        seen_requests: list[tuple[str, dict, str]] = []
        target_url = "https://example.com/article"

        async def handle_search(request: web.Request):
            body = await request.json()
            seen_requests.append(
                (request.path, body, request.headers.get("x-api-key", ""))
            )
            return web.json_response(
                {
                    "request_id": "req_ep_123",
                    "results": [
                        {
                            "title": "SGLang Release Notes",
                            "url": target_url,
                            "snippet": "SGLang adds native Epochal web search.",
                            "published_at": "2026-12-01T00:00:00Z",
                        }
                    ],
                }
            )

        async def handle_fetch(request: web.Request):
            body = await request.json()
            seen_requests.append(
                (request.path, body, request.headers.get("x-api-key", ""))
            )
            if body["url"].endswith("missing"):
                return web.json_response(
                    {
                        "request_id": "req_fetch_404",
                        "status": "error",
                        "page_error": {
                            "http_status_code": 404,
                            "message": "Not Found",
                        },
                        "url": body["url"],
                        "final_url": body["url"],
                        "title": "",
                        "content": "",
                    }
                )
            return web.json_response(
                {
                    "request_id": "req_fetch_ok",
                    "status": "success",
                    "url": body["url"],
                    "final_url": body["url"] + "/canonical",
                    "title": "SGLang Release Notes",
                    "content": "Line one\nEpochal default backend works\nLine three",
                }
            )

        runner, base_url = await _start_mock_server(
            {"/v1/search": handle_search, "/v1/fetch": handle_fetch}
        )
        try:
            client = EpochalClient(
                "test-epochal-key",
                config=EpochalSearchConfig(num_results=5),
                base_url=base_url,
            )
            try:
                # Verify filter passthrough directly on EpochalClient.
                res = await client.search(
                    "sglang",
                    domains=["sgl-project.github.io", "bad.com"],
                    exclude_domains=["bad.com"],
                    location={"country": "us", "city": "San Francisco"},
                )
                self.assertEqual(res["requestId"], "req_ep_123")
                self.assertEqual(seen_requests[0][0], "/v1/search")
                self.assertEqual(seen_requests[0][2], "test-epochal-key")
                self.assertEqual(
                    seen_requests[0][1],
                    {
                        "query": "sglang",
                        "num_results": 5,
                        "domains": ["sgl-project.github.io"],
                        "exclude_domains": ["bad.com"],
                        "location": "US",
                    },
                )

                # Drive HarmonyBrowserTool through search -> open -> find -> 404.
                browser = HarmonyBrowserTool(client=client)
                ctx = SimpleNamespace(messages=[])

                async def invoke(recipient: str, args: dict) -> str:
                    msg = Message.from_role_and_content(
                        Role.ASSISTANT, orjson.dumps(args).decode()
                    ).with_recipient(recipient)
                    ctx.messages = [msg]
                    (reply,) = await browser.get_result(ctx)
                    return reply.content[0].text

                search_out = await invoke("browser.search", {"query": "sglang epochal"})
                self.assertIn("SGLang Release Notes", search_out)
                self.assertIn(target_url, search_out)

                open_out = await invoke("browser.open", {"cursor": 1})
                self.assertIn("Opened page: SGLang Release Notes", open_out)
                self.assertIn("Epochal default backend works", open_out)

                find_out = await invoke(
                    "browser.find", {"cursor": 1, "pattern": "default backend"}
                )
                self.assertIn("Epochal default backend works", find_out)

                err_out = await invoke(
                    "browser.open", {"url": "https://example.com/missing"}
                )
                self.assertIn("HTTP 404", err_out)
                self.assertIn("Not Found", err_out)
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_epochal_http_error_handling(self):
        async def handle_unauthorized(_request: web.Request):
            return web.json_response(
                {"error": {"type": "invalid_api_key", "message": "bad key"}},
                status=401,
            )

        runner, base_url = await _start_mock_server({"/v1/search": handle_unauthorized})
        try:
            client = EpochalClient("bad-key", base_url=base_url)
            try:
                with self.assertRaisesRegex(EpochalClientError, "EPOCHAL_API_KEY"):
                    await client.search("test")
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_epochal_keyless_sends_reserved_key_and_formats_429(self):
        seen_keys: list[str] = []

        async def handle_search(request: web.Request):
            seen_keys.append(request.headers.get("x-api-key", ""))
            return web.json_response(
                {
                    "request_id": "req_keyless",
                    "results": [
                        {
                            "title": "Free Tier",
                            "url": "https://epochal.com",
                            "snippet": "Keyless works.",
                        }
                    ],
                }
            )

        async def handle_fetch(request: web.Request):
            seen_keys.append(request.headers.get("x-api-key", ""))
            return web.json_response(
                {
                    "error": {
                        "type": "rate_limit_exceeded",
                        "message": (
                            "Keyless rate limit reached for your IP address. "
                            "Retry in 1 second, or send an API key in the "
                            "x-api-key header for higher limits: "
                            "https://console.epochal.com."
                        ),
                    }
                },
                status=429,
            )

        runner, base_url = await _start_mock_server(
            {"/v1/search": handle_search, "/v1/fetch": handle_fetch}
        )
        try:
            client = EpochalClient(base_url=base_url)
            self.assertTrue(client.is_keyless)
            self.assertEqual(client.api_key, "keyless")
            try:
                res = await client.search("sglang")
                self.assertEqual(res["requestId"], "req_keyless")
                with self.assertRaisesRegex(
                    EpochalClientError, "Keyless rate limit reached.*EPOCHAL_API_KEY"
                ):
                    await client.fetch("https://epochal.com")
                self.assertEqual(seen_keys, ["keyless", "keyless"])
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_native_tool_server_initializes_epochal_and_closes(self):
        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override(None),
        ):
            server = NativeToolServer()
            self.assertTrue(server.has_tool("browser"))
            self.assertFalse(server.has_tool("python"))
            backend = server.get_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertTrue(backend.is_keyless)
            await server.aclose()

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override("none"),
            envs.EPOCHAL_API_KEY.override(None),
            envs.EXA_API_KEY.override(None),
        ):
            server = NativeToolServer()
            self.assertFalse(server.has_tool("browser"))
            self.assertIsNone(server.get_web_search_backend())
            await server.aclose()

        with (
            envs.SGLANG_WEB_SEARCH_PROVIDER.override(None),
            envs.EPOCHAL_API_KEY.override("ep-key"),
            envs.EXA_API_KEY.override("exa-key"),
        ):
            server = NativeToolServer()
            self.assertTrue(server.has_tool("browser"))
            self.assertFalse(server.has_tool("python"))
            backend = server.get_web_search_backend()
            self.assertIsInstance(backend, EpochalClient)
            self.assertFalse(backend.is_keyless)
            await server.aclose()


if __name__ == "__main__":
    sys.exit(unittest.main())
