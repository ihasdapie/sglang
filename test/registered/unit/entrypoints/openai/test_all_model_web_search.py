# SPDX-License-Identifier: Apache-2.0

import json
import sys
import unittest
from types import SimpleNamespace

import orjson
from aiohttp import web
from utils import make_serving

from sglang.srt.entrypoints.anthropic.protocol import AnthropicMessagesRequest
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    FunctionResponse,
    MessageProcessingResult,
    ResponsesRequest,
    ResponsesResponse,
    ToolCall,
    UsageInfo,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.search.epochal_client import (
    EpochalClient,
    EpochalSearchConfig,
)
from sglang.srt.entrypoints.search.web_tools import (
    WebToolConfig,
    execute_web_tool_call,
    extract_chat_web_tool_config,
    extract_responses_web_tool_config,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StubToolServer:
    def __init__(self, backend):
        self._backend = backend

    def has_tool(self, tool_name: str) -> bool:
        return tool_name == "browser" and self._backend is not None

    def get_web_search_backend(self):
        return self._backend


async def _start_epochal_fixture():
    seen_requests: list[tuple[str, dict]] = []

    async def handle_search(request: web.Request):
        body = await request.json()
        seen_requests.append((request.path, body))
        return web.json_response(
            {
                "request_id": "req_search_1",
                "results": [
                    {
                        "title": "SGLang Docs",
                        "url": "https://docs.sglang.ai/web-search",
                        "snippet": "Native Epochal web search works on all models.",
                        "published_at": "2026-12-01T00:00:00Z",
                    }
                ],
            }
        )

    async def handle_fetch(request: web.Request):
        body = await request.json()
        seen_requests.append((request.path, body))
        return web.json_response(
            {
                "request_id": "req_fetch_1",
                "status": "success",
                "url": body["url"],
                "final_url": body["url"],
                "title": "SGLang Docs",
                "content": "Full page body: Epochal supports web_search and web_fetch.",
            }
        )

    app = web.Application()
    app.router.add_post("/v1/search", handle_search)
    app.router.add_post("/v1/fetch", handle_fetch)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", seen_requests


class TestWebToolConfigExtraction(unittest.TestCase):
    def test_collision_aliasing_and_filters(self):
        req = ResponsesRequest(
            model="x",
            input="hello",
            tools=[
                {
                    "type": "function",
                    "name": "web_search",
                    "parameters": {"type": "object"},
                },
                {
                    "type": "web_search",
                    "filters": {"allowed_domains": ["docs.sglang.ai"]},
                    "user_location": {"country": "US"},
                    "search_context_size": "high",
                },
            ],
        )
        cfg = extract_responses_web_tool_config(req.tools, {"web_search"})
        self.assertIsNotNone(cfg)
        self.assertTrue(cfg.enable_search)
        self.assertTrue(cfg.enable_fetch)
        self.assertNotEqual(cfg.search_tool_name, "web_search")
        self.assertEqual(cfg.fetch_tool_name, "web_fetch")
        self.assertEqual(cfg.allowed_domains, ["docs.sglang.ai"])
        self.assertEqual(cfg.num_results, 20)

    def test_chat_options_extraction(self):
        cfg = extract_chat_web_tool_config(
            {
                "search_context_size": "low",
                "user_location": {
                    "type": "approximate",
                    "approximate": {"country": "GB"},
                },
                "allowed_domains": ["example.com"],
            },
            set(),
        )
        self.assertIsNotNone(cfg)
        self.assertTrue(cfg.enable_search)
        self.assertTrue(cfg.enable_fetch)
        self.assertEqual(cfg.num_results, 5)
        self.assertEqual(cfg.location, {"country": "GB"})
        self.assertEqual(cfg.allowed_domains, ["example.com"])


class TestResponsesAllModelsWebSearch(unittest.IsolatedAsyncioTestCase):
    def _make_non_harmony_serving(self, backend, *, tool_call_parser="qwen"):
        serving = make_serving(model_type="qwen2")
        serving.set_tool_server(_StubToolServer(backend) if backend else None)
        serving.tool_call_parser = tool_call_parser
        serving._process_messages = lambda chat_req, is_mm, output_constrained=False: (
            MessageProcessingResult(
                prompt=json.dumps(
                    {
                        "messages": [
                            m.model_dump() if hasattr(m, "model_dump") else m
                            for m in chat_req.messages
                        ],
                        "tools": [t.function.name for t in (chat_req.tools or [])],
                    }
                ),
                prompt_ids=[1, 2, 3],
                image_data=None,
                video_data=None,
                audio_data=None,
                modalities=[],
                stop=[],
                tool_call_constraint=None,
                skip_special_tokens=True,
                require_reasoning=False,
            )
        )
        return serving

    async def test_non_streaming_search_then_fetch_then_answer(self):
        runner, base_url, seen = await _start_epochal_fixture()
        try:
            client = EpochalClient(
                "ep-key", config=EpochalSearchConfig(num_results=5), base_url=base_url
            )
            try:
                serving = self._make_non_harmony_serving(client)
                turn_outputs = [
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "sglang epochal"}}\n</tool_call>',
                    '<tool_call>\n{"name": "web_fetch", "arguments": {"url": "https://docs.sglang.ai/web-search"}}\n</tool_call>',
                    "Epochal supports both web_search and web_fetch across all models.",
                ]
                prompts_seen: list[dict] = []
                orig_process = serving._process_messages

                def record_process(chat_req, is_mm, output_constrained=False):
                    prompts_seen.append(
                        {
                            "messages": [
                                m.model_dump() if hasattr(m, "model_dump") else m
                                for m in chat_req.messages
                            ],
                            "tools": [t.function.name for t in (chat_req.tools or [])],
                        }
                    )
                    return orig_process(
                        chat_req, is_mm, output_constrained=output_constrained
                    )

                serving._process_messages = record_process

                def fake_generate(adapted_request, raw_request):
                    text = turn_outputs.pop(0)

                    async def _gen():
                        yield {
                            "text": text,
                            "meta_info": {
                                "prompt_tokens": 10,
                                "completion_tokens": 5,
                                "cached_tokens": 0,
                                "reasoning_tokens": 0,
                                "finish_reason": {"type": "stop"},
                            },
                        }

                    return _gen()

                serving.tokenizer_manager.generate_request.side_effect = fake_generate

                req = ResponsesRequest(
                    model="x",
                    input="Does SGLang support Epochal search?",
                    tools=[{"type": "web_search"}],
                    store=True,
                )
                resp = await serving.create_responses(req)
                self.assertIsInstance(
                    resp,
                    ResponsesResponse,
                    msg=getattr(resp, "body", b"").decode(errors="replace"),
                )
                self.assertEqual(resp.status, "completed")
                self.assertEqual(
                    [item.type for item in resp.output],
                    ["web_search_call", "web_search_call", "message"],
                )
                self.assertEqual(resp.output[0].action.type, "search")
                self.assertEqual(resp.output[0].action.query, "sglang epochal")
                self.assertEqual(resp.output[1].action.type, "open_page")
                self.assertEqual(
                    resp.output[1].action.url, "https://docs.sglang.ai/web-search"
                )
                self.assertIn(
                    "web_search and web_fetch",
                    resp.output[2].content[0].text,
                )
                self.assertEqual(resp.usage.prompt_tokens, 30)
                self.assertEqual(resp.usage.completion_tokens, 15)
                # Confirm tool results reached subsequent turns and Epochal API was hit.
                self.assertEqual([p for p, _ in seen], ["/v1/search", "/v1/fetch"])
                self.assertIn("web_search", prompts_seen[0]["tools"])
                self.assertIn("web_fetch", prompts_seen[0]["tools"])
                self.assertIn(
                    "Native Epochal web search",
                    prompts_seen[1]["messages"][-1]["content"],
                )
                self.assertIn(
                    "Full page body",
                    prompts_seen[2]["messages"][-1]["content"],
                )

                # Multi-turn replay of stored response containing web_search_call must succeed.
                replayed = serving._normalize_response_message_for_chat(
                    resp.output[0].model_dump()
                )
                self.assertIsNone(replayed)
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_streaming_emits_web_search_call_events_without_leaking_function_calls(
        self,
    ):
        runner, base_url, _ = await _start_epochal_fixture()
        try:
            client = EpochalClient("ep-key", base_url=base_url)
            try:
                serving = self._make_non_harmony_serving(client)
                turn_outputs = [
                    '<tool_call>\n{"name": "web_search", "arguments": {"query": "sglang"}}\n</tool_call>',
                    "Final grounded answer.",
                ]

                def fake_generate(adapted_request, raw_request):
                    text = turn_outputs.pop(0)

                    async def _gen():
                        yield {
                            "text": text,
                            "meta_info": {
                                "prompt_tokens": 12,
                                "completion_tokens": 4,
                                "cached_tokens": 0,
                                "reasoning_tokens": 0,
                                "finish_reason": {"type": "stop"},
                            },
                        }

                    return _gen()

                serving.tokenizer_manager.generate_request.side_effect = fake_generate

                req = ResponsesRequest(
                    model="x",
                    input="What is SGLang?",
                    tools=[{"type": "web_search"}],
                    stream=True,
                )
                stream = await serving.create_responses(req)
                events = []
                async for frame in stream:
                    data_line = next(
                        line[6:]
                        for line in frame.splitlines()
                        if line.startswith("data: ")
                    )
                    events.append(orjson.loads(data_line))

                types = [e["type"] for e in events]
                self.assertEqual(types[0], "response.created")
                self.assertEqual(types[1], "response.in_progress")
                self.assertIn("response.web_search_call.in_progress", types)
                self.assertIn("response.web_search_call.searching", types)
                self.assertIn("response.web_search_call.completed", types)
                self.assertIn("response.output_text.delta", types)
                self.assertEqual(types[-1], "response.completed")
                # Sequence numbers must be strictly monotonic 0..N-1.
                self.assertEqual(
                    [e["sequence_number"] for e in events], list(range(len(events)))
                )
                # Built-in web_search must NOT leak as function_call items.
                for e in events:
                    item = e.get("item")
                    if isinstance(item, dict):
                        self.assertNotEqual(item.get("type"), "function_call")
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_validation_errors_for_missing_backend_or_parser(self):
        serving_no_backend = self._make_non_harmony_serving(None)
        req = ResponsesRequest(model="x", input="hi", tools=[{"type": "web_search"}])
        res = await serving_no_backend.create_responses(req)
        body = orjson.loads(res.body)
        self.assertEqual(res.status_code, 400)
        self.assertIn("EPOCHAL_API_KEY", body["error"]["message"])

        client = EpochalClient("ep-key")
        try:
            serving_no_parser = self._make_non_harmony_serving(
                client, tool_call_parser=None
            )
            res2 = await serving_no_parser.create_responses(req)
            body2 = orjson.loads(res2.body)
            self.assertEqual(res2.status_code, 400)
            self.assertIn("--tool-call-parser", body2["error"]["message"])
        finally:
            await client.close()


class TestChatCompletionsWebSearch(unittest.IsolatedAsyncioTestCase):
    def _make_chat_serving(self, backend):
        serving = make_serving(model_type="qwen2")
        # Test OpenAIServingChat.handle_request directly (Responses inherits from it).
        chat = OpenAIServingChat(serving.tokenizer_manager, serving.template_manager)
        chat.set_tool_server(_StubToolServer(backend) if backend else None)
        chat.tool_call_parser = "qwen"
        return chat

    async def test_chat_completions_non_streaming_search_and_fetch(self):
        runner, base_url, seen = await _start_epochal_fixture()
        try:
            client = EpochalClient("ep-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)
                turn_responses = [
                    ChatCompletionResponse(
                        id="chatcmpl-1",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    tool_calls=[
                                        ToolCall(
                                            id="call_1",
                                            function=FunctionResponse(
                                                name="web_search",
                                                arguments='{"query": "sglang"}',
                                            ),
                                        )
                                    ],
                                ),
                                finish_reason="tool_calls",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=10, completion_tokens=5, total_tokens=15
                        ),
                    ),
                    ChatCompletionResponse(
                        id="chatcmpl-2",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    tool_calls=[
                                        ToolCall(
                                            id="call_2",
                                            function=FunctionResponse(
                                                name="web_fetch",
                                                arguments='{"url": "https://docs.sglang.ai/web-search"}',
                                            ),
                                        )
                                    ],
                                ),
                                finish_reason="tool_calls",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=20, completion_tokens=6, total_tokens=26
                        ),
                    ),
                    ChatCompletionResponse(
                        id="chatcmpl-3",
                        model="x",
                        choices=[
                            ChatCompletionResponseChoice(
                                index=0,
                                message=ChatMessage(
                                    role="assistant",
                                    content="Epochal powers SGLang web search.",
                                ),
                                finish_reason="stop",
                            )
                        ],
                        usage=UsageInfo(
                            prompt_tokens=30, completion_tokens=8, total_tokens=38
                        ),
                    ),
                ]
                seen_turn_reqs: list[ChatCompletionRequest] = []
                chat._convert_to_internal_request = lambda req, raw: (
                    seen_turn_reqs.append(req) or SimpleNamespace(),
                    req,
                )

                async def fake_chat_resp(adapted, processed, raw, wire=None):
                    return turn_responses.pop(0)

                chat._chat_completion_response = fake_chat_resp

                req = ChatCompletionRequest(
                    model="x",
                    messages=[
                        {"role": "user", "content": "What powers SGLang search?"}
                    ],
                    web_search_options={"search_context_size": "medium"},
                )
                resp = await chat.handle_request(req, None)
                self.assertIsInstance(resp, ChatCompletionResponse)
                self.assertEqual(
                    resp.choices[0].message.content,
                    "Epochal powers SGLang web search.",
                )
                self.assertIsNone(resp.choices[0].message.tool_calls)
                self.assertIsNotNone(resp.choices[0].message.annotations)
                self.assertEqual(
                    resp.choices[0].message.annotations[0]["url_citation"]["url"],
                    "https://docs.sglang.ai/web-search",
                )
                self.assertEqual(resp.usage.prompt_tokens, 60)
                self.assertEqual(resp.usage.completion_tokens, 19)
                self.assertEqual([p for p, _ in seen], ["/v1/search", "/v1/fetch"])
                self.assertEqual(
                    [t.function.name for t in seen_turn_reqs[0].tools],
                    ["web_search", "web_fetch"],
                )
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_chat_completions_streaming_suppresses_internal_tool_calls(self):
        runner, base_url, seen = await _start_epochal_fixture()
        try:
            client = EpochalClient("ep-key", base_url=base_url)
            try:
                chat = self._make_chat_serving(client)
                chat._convert_to_internal_request = lambda req, raw: (
                    SimpleNamespace(),
                    req,
                )

                def _sse(chunk_id: str, delta: dict, finish_reason=None) -> str:
                    payload = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "x",
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                    return f"data: {json.dumps(payload)}\n\n"

                turn_streams = [
                    [
                        _sse(
                            "c1",
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_ws",
                                        "type": "function",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": json.dumps(
                                                {"query": "sglang"}
                                            ),
                                        },
                                    }
                                ],
                            },
                        ),
                        _sse("c1", {}, finish_reason="tool_calls"),
                        "data: [DONE]\n\n",
                    ],
                    [
                        _sse("c2", {"role": "assistant", "content": "Grounded "}),
                        _sse("c2", {"content": "answer."}),
                        _sse("c2", {}, finish_reason="stop"),
                        "data: [DONE]\n\n",
                    ],
                ]

                def fake_stream(adapted, processed, raw, wire=None):
                    chunks = turn_streams.pop(0)

                    async def _gen():
                        for c in chunks:
                            yield c

                    return _gen()

                chat._generate_chat_stream = fake_stream

                req = ChatCompletionRequest(
                    model="x",
                    messages=[{"role": "user", "content": "Search sglang"}],
                    web_search_options={},
                    stream=True,
                )
                streaming_resp = await chat.handle_request(req, None)
                frames = []
                async for item in streaming_resp.body_iterator:
                    frames.append(item.decode() if isinstance(item, bytes) else item)

                self.assertEqual(frames[-1], "data: [DONE]\n\n")
                self.assertEqual(
                    sum(1 for f in frames if f.strip() == "data: [DONE]"), 1
                )
                content = ""
                for f in frames:
                    if not f.startswith("data: ") or f.strip() == "data: [DONE]":
                        continue
                    obj = json.loads(f[6:])
                    delta = obj["choices"][0]["delta"]
                    self.assertNotIn("tool_calls", delta)
                    content += delta.get("content") or ""
                self.assertEqual(content, "Grounded answer.")
                self.assertEqual([p for p, _ in seen], ["/v1/search"])
            finally:
                await client.close()
        finally:
            await runner.cleanup()


class TestAnthropicMessagesWebSearch(unittest.IsolatedAsyncioTestCase):
    async def test_anthropic_non_streaming_and_streaming_web_search_and_fetch(self):
        runner, base_url, seen = await _start_epochal_fixture()
        try:
            client = EpochalClient("ep-key", base_url=base_url)
            try:
                base_serving = make_serving(model_type="qwen2")
                chat = OpenAIServingChat(
                    base_serving.tokenizer_manager, base_serving.template_manager
                )
                chat.set_tool_server(_StubToolServer(client))
                chat.tool_call_parser = "qwen"
                chat._convert_to_internal_request = lambda req, raw: (
                    SimpleNamespace(),
                    req,
                )

                def make_turns():
                    return [
                        ChatCompletionResponse(
                            id="chatcmpl-a1",
                            model="x",
                            choices=[
                                ChatCompletionResponseChoice(
                                    index=0,
                                    message=ChatMessage(
                                        role="assistant",
                                        tool_calls=[
                                            ToolCall(
                                                id="srvtoolu_1",
                                                function=FunctionResponse(
                                                    name="web_search",
                                                    arguments='{"query": "epochal"}',
                                                ),
                                            )
                                        ],
                                    ),
                                    finish_reason="tool_calls",
                                )
                            ],
                            usage=UsageInfo(
                                prompt_tokens=10, completion_tokens=4, total_tokens=14
                            ),
                        ),
                        ChatCompletionResponse(
                            id="chatcmpl-a2",
                            model="x",
                            choices=[
                                ChatCompletionResponseChoice(
                                    index=0,
                                    message=ChatMessage(
                                        role="assistant",
                                        tool_calls=[
                                            ToolCall(
                                                id="srvtoolu_2",
                                                function=FunctionResponse(
                                                    name="web_fetch",
                                                    arguments='{"url": "https://docs.sglang.ai/web-search"}',
                                                ),
                                            )
                                        ],
                                    ),
                                    finish_reason="tool_calls",
                                )
                            ],
                            usage=UsageInfo(
                                prompt_tokens=20, completion_tokens=5, total_tokens=25
                            ),
                        ),
                        ChatCompletionResponse(
                            id="chatcmpl-a3",
                            model="x",
                            choices=[
                                ChatCompletionResponseChoice(
                                    index=0,
                                    message=ChatMessage(
                                        role="assistant",
                                        content="Answer backed by Epochal.",
                                    ),
                                    finish_reason="stop",
                                )
                            ],
                            usage=UsageInfo(
                                prompt_tokens=30, completion_tokens=6, total_tokens=36
                            ),
                        ),
                    ]

                turns = make_turns()

                async def fake_chat_resp(adapted, processed, raw, wire=None):
                    return turns.pop(0)

                chat._chat_completion_response = fake_chat_resp
                anth = AnthropicServing(chat)

                # Non-streaming request with both web_search and web_fetch tools.
                req = AnthropicMessagesRequest.model_validate(
                    {
                        "model": "x",
                        "max_tokens": 128,
                        "messages": [{"role": "user", "content": "Check Epochal"}],
                        "tools": [
                            {"type": "web_search_20250305", "name": "web_search"},
                            {"type": "web_fetch_20250910", "name": "web_fetch"},
                        ],
                    }
                )
                json_resp = await anth.handle_messages(req, None)
                self.assertEqual(json_resp.status_code, 200)
                payload = json.loads(json_resp.body)
                block_types = [b["type"] for b in payload["content"]]
                self.assertEqual(
                    block_types,
                    [
                        "server_tool_use",
                        "web_search_tool_result",
                        "server_tool_use",
                        "web_fetch_tool_result",
                        "text",
                    ],
                )
                self.assertEqual(payload["content"][0]["name"], "web_search")
                self.assertEqual(payload["content"][2]["name"], "web_fetch")
                self.assertEqual(
                    payload["content"][4]["text"], "Answer backed by Epochal."
                )
                self.assertEqual(payload["stop_reason"], "end_turn")
                self.assertEqual(payload["usage"]["input_tokens"], 60)
                self.assertEqual(payload["usage"]["output_tokens"], 15)

                # Streaming request with the same multi-turn search + fetch sequence.
                turns.extend(make_turns())
                stream_req = AnthropicMessagesRequest.model_validate(
                    {
                        "model": "x",
                        "max_tokens": 128,
                        "stream": True,
                        "messages": [{"role": "user", "content": "Check Epochal"}],
                        "tools": [
                            {"type": "web_search_20250305", "name": "web_search"},
                        ],
                    }
                )
                stream_resp = await anth.handle_messages(stream_req, None)
                sse_events = []
                async for raw_chunk in stream_resp.body_iterator:
                    chunk = (
                        raw_chunk.decode()
                        if isinstance(raw_chunk, bytes)
                        else raw_chunk
                    )
                    for line in chunk.splitlines():
                        if line.startswith("data: "):
                            sse_events.append(json.loads(line[6:]))

                event_types = [e["type"] for e in sse_events]
                self.assertEqual(event_types[0], "message_start")
                self.assertEqual(event_types[-1], "message_stop")
                started_blocks = [
                    e["content_block"]["type"]
                    for e in sse_events
                    if e["type"] == "content_block_start"
                ]
                self.assertEqual(
                    started_blocks,
                    [
                        "server_tool_use",
                        "web_search_tool_result",
                        "server_tool_use",
                        "web_fetch_tool_result",
                        "text",
                    ],
                )
                # Verify history replay of server_tool_use + result blocks succeeds.
                replay_req = AnthropicMessagesRequest.model_validate(
                    {
                        "model": "x",
                        "max_tokens": 64,
                        "messages": [
                            {"role": "user", "content": "Check Epochal"},
                            {"role": "assistant", "content": payload["content"]},
                            {"role": "user", "content": "Summarize that."},
                        ],
                    }
                )
                chat_replay = anth._convert_to_chat_completion_request(replay_req)
                self.assertEqual(len(chat_replay.messages), 3)
                self.assertEqual(
                    [p for p, _ in seen],
                    ["/v1/search", "/v1/fetch", "/v1/search", "/v1/fetch"],
                )
            finally:
                await client.close()
        finally:
            await runner.cleanup()

    async def test_keyless_epochal_executes_and_degrades_gracefully_on_429(self):
        seen_keys: list[str] = []

        async def handle_search(request: web.Request):
            seen_keys.append(request.headers.get("x-api-key", ""))
            if len(seen_keys) == 1:
                return web.json_response(
                    {
                        "request_id": "req_keyless_ok",
                        "results": [
                            {
                                "title": "Epochal Keyless",
                                "url": "https://epochal.com/docs",
                                "snippet": "Keyless search result.",
                            }
                        ],
                    }
                )
            return web.json_response(
                {
                    "error": {
                        "type": "rate_limit_exceeded",
                        "message": "Keyless rate limit reached for your IP address.",
                    }
                },
                status=429,
            )

        app = web.Application()
        app.router.add_post("/v1/search", handle_search)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base_url = f"http://127.0.0.1:{port}"

        try:
            client = EpochalClient(base_url=base_url)
            try:
                cfg = WebToolConfig(enable_search=True, enable_fetch=True)
                ok_exec = await execute_web_tool_call(
                    client,
                    call_id="call_1",
                    tool_name="web_search",
                    raw_arguments={"query": "sglang"},
                    config=cfg,
                )
                self.assertIsNone(ok_exec.error)
                self.assertEqual(len(ok_exec.results), 1)
                self.assertIn("Epochal Keyless", ok_exec.formatted_output)

                rl_exec = await execute_web_tool_call(
                    client,
                    call_id="call_2",
                    tool_name="web_search",
                    raw_arguments={"query": "sglang again"},
                    config=cfg,
                )
                self.assertIsNotNone(rl_exec.error)
                self.assertIn("Keyless rate limit reached", rl_exec.error)
                self.assertIn("EPOCHAL_API_KEY", rl_exec.error)
                self.assertEqual(seen_keys, ["keyless", "keyless"])
            finally:
                await client.close()
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    sys.exit(unittest.main())
