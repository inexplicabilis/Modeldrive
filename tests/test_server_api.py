"""End-to-end FastAPI server tests covering OpenAI, Anthropic, and Custom local APIs."""

from __future__ import annotations

import asyncio
import json

import httpx

from modeldrive.config import (
    CustomProtocolConfig,
    ModelGroupConfig,
    ModelGroupMember,
    ProviderConfig,
    default_config,
)
from modeldrive.server import create_app


def _make_mock_upstream_transport() -> httpx.MockTransport:
    """Simulate OpenAI, Anthropic, Gemini, Ollama, and Custom upstream HTTP APIs."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8")) if request.content else {}

        # Anthropic upstream
        if "api.anthropic.com" in url and url.endswith("/v1/messages"):
            assert request.headers.get("x-api-key") == "test-anth-key"
            if body.get("stream"):
                sse = (
                    'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":8}}}\n\n'
                    'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Claude "}}\n\n'
                    'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"stream!"}}\n\n'
                    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n\n'
                    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse.encode("utf-8"),
                )
            return httpx.Response(
                200,
                json={
                    "id": "msg_mock_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"Anthropic replied via {body['model']}"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 6},
                },
            )

        # Gemini upstream
        if "generativelanguage.googleapis.com" in url:
            assert request.headers.get("x-goog-api-key") == "test-gem-key"
            if ":streamGenerateContent" in url:
                sse = (
                    'data: {"candidates":[{"content":{"parts":[{"text":"Gem "}],"role":"model"}}]}\n\n'
                    'data: {"candidates":[{"content":{"parts":[{"text":"SSE!"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2,"totalTokenCount":5}}\n\n'
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse.encode("utf-8"),
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "Gemini sync reply"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "totalTokenCount": 10},
                },
            )

        # OpenAI / Grok / Cerebras / Ollama upstream
        if url.endswith("/chat/completions"):
            if body.get("stream"):
                sse = (
                    'data: {"id":"chatcmpl_1","choices":[{"index":0,"delta":{"role":"assistant","content":"OpenAI "},"finish_reason":null}]}\n\n'
                    'data: {"id":"chatcmpl_1","choices":[{"index":0,"delta":{"content":"stream"},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse.encode("utf-8"),
                )
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_mock",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"Routed to {request.url.host} model={body['model']}",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
                },
            )

        if url.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                    "model": body["model"],
                },
            )

        # Custom JSON upstream
        if "custom.internal" in url:
            assert request.headers.get("X-Custom-Auth") == "secret-42"
            return httpx.Response(
                200,
                json={"data": {"reply": f"Custom reply for {body['prompt']} on {body['model']}"}},
            )

        return httpx.Response(404, json={"error": f"Unhandled mock URL: {url}"})

    return httpx.MockTransport(handler)


def _test_config():
    cfg = default_config()
    cfg.providers["openai"].api_key = "test-openai-key"
    cfg.providers["anthropic"].api_key = "test-anth-key"
    cfg.providers["gemini"].api_key = "test-gem-key"
    cfg.providers["grok"].api_key = "test-grok-key"
    cfg.providers["cerebras"].api_key = "test-cerebras-key"
    cfg.providers["custom_llm"] = ProviderConfig(
        name="custom_llm",
        protocol="custom",
        base_url="https://custom.internal/generate",
        api_key="secret-42",
        requires_api_key=True,
        models=["alpha-1"],
        custom=CustomProtocolConfig(
            auth_header="X-Custom-Auth",
            auth_prefix="",
            request_format="simple",
            response_text_path="data.reply",
        ),
    )
    cfg.aliases["fast"] = "cerebras:llama-3.3-70b"
    return cfg


def test_cross_protocol_sync_and_streaming_routes():
    async def _run():
        cfg = _test_config()
        upstream = httpx.AsyncClient(transport=_make_mock_upstream_transport())
        app = create_app(config=cfg, http_client=upstream)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Health & root
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            # 2. OpenAI client -> Anthropic backend (non-streaming)
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "claude:claude-sonnet-4-5",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["x-modeldrive-provider"] == "anthropic"
            assert "Anthropic replied via claude-sonnet-4-5" in r1.json()["choices"][0]["message"]["content"]

            # 3. OpenAI client -> Anthropic backend (streaming SSE)
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "anthropic:claude-sonnet-4-5",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r2.status_code == 200
            assert "Claude " in r2.text
            assert "stream!" in r2.text
            assert "data: [DONE]" in r2.text

            # 4. Anthropic client -> Grok backend (non-streaming)
            r3 = await client.post(
                "/v1/messages",
                json={
                    "model": "grok:grok-3",
                    "max_tokens": 128,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert r3.status_code == 200
            assert r3.json()["type"] == "message"
            assert "api.x.ai" in r3.json()["content"][0]["text"]

            # 5. Anthropic client -> Gemini backend (streaming SSE)
            r4 = await client.post(
                "/v1/messages",
                json={
                    "model": "gemini:gemini-2.5-flash",
                    "max_tokens": 128,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert r4.status_code == 200
            assert "event: message_start" in r4.text
            assert "Gem " in r4.text
            assert "SSE!" in r4.text
            assert "event: message_stop" in r4.text

            # 6. Custom /api/chat -> Custom HTTP JSON provider
            r5 = await client.post(
                "/api/chat",
                json={"model": "custom_llm:alpha-1", "prompt": "ping"},
            )
            assert r5.status_code == 200
            assert r5.json()["content"] == "Custom reply for ping on alpha-1"
            assert r5.json()["provider"] == "custom_llm"

            # 7. Alias routing (`fast` -> `cerebras:llama-3.3-70b`)
            r6 = await client.post(
                "/v1/chat/completions",
                json={"model": "fast", "messages": [{"role": "user", "content": "go"}]},
            )
            assert r6.status_code == 200
            assert r6.headers["x-modeldrive-provider"] == "cerebras"
            assert "api.cerebras.ai" in r6.json()["choices"][0]["message"]["content"]

            # 8. OpenAI models listing & slash model lookup (NVIDIA)
            m_list = await client.get("/v1/models")
            assert m_list.status_code == 200
            ids = [m["id"] for m in m_list.json()["data"]]
            assert "openai:gpt-4o" in ids
            assert "fast" in ids

            m_one = await client.get("/v1/models/nvidia:meta/llama-3.3-70b-instruct")
            assert m_one.status_code == 200
            assert m_one.json()["owned_by"] == "nvidia"

            # 9. Embeddings & count_tokens & status
            emb = await client.post(
                "/v1/embeddings",
                json={"model": "openai:text-embedding-3-small", "input": "hello"},
            )
            assert emb.status_code == 200
            assert emb.json()["model"] == "openai:text-embedding-3-small"

            tok = await client.post(
                "/v1/messages/count_tokens",
                json={"model": "claude:claude-sonnet-4-5", "messages": [{"role": "user", "content": "hello world"}]},
            )
            assert tok.status_code == 200
            assert tok.json()["input_tokens"] >= 1

            st = await client.get("/api/status")
            assert st.status_code == 200
            assert st.json()["request_count"] >= 6

        await upstream.aclose()

    asyncio.run(_run())


def test_local_api_key_auth_and_api_mode_filtering():
    async def _run():
        cfg = _test_config()
        cfg.server.api_key = "local-secret"
        upstream = httpx.AsyncClient(transport=_make_mock_upstream_transport())
        app = create_app(config=cfg, api_mode="openai", http_client=upstream)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Unauthorized rejected
            r_unauth = await client.get("/v1/models")
            assert r_unauth.status_code == 401

            # Authorized accepted
            r_auth = await client.get(
                "/v1/models",
                headers={"Authorization": "Bearer local-secret"},
            )
            assert r_auth.status_code == 200

            # Anthropic & Custom endpoints disabled in openai-only mode
            r_anth = await client.post(
                "/v1/messages",
                headers={"x-api-key": "local-secret"},
                json={"model": "openai:gpt-4o", "messages": []},
            )
            assert r_anth.status_code == 404

        await upstream.aclose()

    asyncio.run(_run())


def test_streaming_httpx_empty_timeout_includes_exception_type():
    async def _run():
        cfg = _test_config()
        cfg.providers["nvidia"].api_key = "test-nv-key"

        def fail_handler(request: httpx.Request) -> httpx.Response:
            assert request.headers.get("accept") == "text/event-stream"
            raise httpx.ReadTimeout("")

        upstream = httpx.AsyncClient(transport=httpx.MockTransport(fail_handler))
        app = create_app(config=cfg, http_client=upstream)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "nvidia:meta/llama-3.3-70b-instruct",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert resp.status_code == 502
            msg = resp.json()["error"]["message"]
            assert "ReadTimeout" in msg
            assert "integrate.api.nvidia.com" in msg

        await upstream.aclose()

    asyncio.run(_run())


def test_model_group_priority_failover_across_apis_and_streaming():
    async def _run():
        cfg = _test_config()
        cfg.groups["smart"] = ModelGroupConfig(
            name="smart",
            description="Big model first, fall back to smaller models",
            models=[
                ModelGroupMember(model="gemini:gemini-2.5-flash", priority=10),
                ModelGroupMember(model="anthropic:claude-opus-4-1", priority=100),
                ModelGroupMember(model="openai:gpt-4o-mini", priority=50),
            ],
        )

        # Track upstream calls in exact order
        calls: list[str] = []
        failing_hosts: set[str] = set()
        timeout_hosts: set[str] = set()

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            url = str(request.url)
            body = json.loads(request.content.decode("utf-8")) if request.content else {}
            calls.append(f"{host}:{body.get('model', '')}")

            if host in timeout_hosts:
                raise httpx.ReadTimeout("")
            if host in failing_hosts:
                return httpx.Response(503, json={"error": {"message": f"{host} overloaded"}})

            if "api.anthropic.com" in url:
                if body.get("stream"):
                    sse = (
                        'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n'
                        'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"AnthropicPrimary"}}\n\n'
                        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n'
                        'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                    )
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=sse.encode("utf-8"),
                    )
                return httpx.Response(
                    200,
                    json={
                        "id": "msg_primary",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"Anthropic primary ({body['model']})"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 5, "output_tokens": 4},
                    },
                )

            if "api.openai.com" in url and url.endswith("/chat/completions"):
                if body.get("stream"):
                    sse = (
                        'data: {"id":"chatcmpl_fb","choices":[{"index":0,"delta":{"role":"assistant","content":"OpenAI "},"finish_reason":null}]}\n\n'
                        'data: {"id":"chatcmpl_fb","choices":[{"index":0,"delta":{"content":"Fallback"},"finish_reason":"stop"}]}\n\n'
                        "data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=sse.encode("utf-8"),
                    )
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl_fb",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": f"OpenAI fallback ({body['model']})"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 4, "completion_tokens": 4, "total_tokens": 8},
                    },
                )

            if "api.openai.com" in url and url.endswith("/embeddings"):
                return httpx.Response(
                    200,
                    json={
                        "object": "list",
                        "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.6]}],
                        "model": body["model"],
                    },
                )

            if "generativelanguage.googleapis.com" in url:
                if ":streamGenerateContent" in url:
                    sse = (
                        'data: {"candidates":[{"content":{"parts":[{"text":"GeminiLastResort"}],"role":"model"},"finishReason":"STOP"}]}\n\n'
                    )
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=sse.encode("utf-8"),
                    )
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {"role": "model", "parts": [{"text": "Gemini last resort"}]},
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 3, "totalTokenCount": 6},
                    },
                )

            return httpx.Response(404, json={"error": f"Unhandled URL: {url}"})

        upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = create_app(config=cfg, http_client=upstream)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Discovery endpoints expose the model group as a callable model
            m_list = await client.get("/v1/models")
            assert m_list.status_code == 200
            model_map = {m["id"]: m for m in m_list.json()["data"]}
            assert "smart" in model_map
            assert model_map["smart"]["owned_by"] == "modeldrive-group"

            m_one = await client.get("/v1/models/smart")
            assert m_one.status_code == 200
            assert m_one.json()["owned_by"] == "modeldrive-group"

            g_list = await client.get("/api/groups")
            assert g_list.status_code == 200
            assert g_list.json()["count"] == 1
            assert [m["model"] for m in g_list.json()["groups"][0]["models"]] == [
                "anthropic:claude-opus-4-1",
                "openai:gpt-4o-mini",
                "gemini:gemini-2.5-flash",
            ]

            # 2. When highest priority (Anthropic, p=100) is healthy, only it is called
            calls.clear()
            r_ok = await client.post(
                "/v1/chat/completions",
                json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["model"] == "smart"
            assert "Anthropic primary" in r_ok.json()["choices"][0]["message"]["content"]
            assert r_ok.headers["x-modeldrive-group"] == "smart"
            assert r_ok.headers["x-modeldrive-provider"] == "anthropic"
            assert r_ok.headers["x-modeldrive-upstream-model"] == "claude-opus-4-1"
            assert r_ok.headers["x-modeldrive-fallback-count"] == "0"
            assert calls == ["api.anthropic.com:claude-opus-4-1"]

            # 3. When Anthropic (p=100) returns 503, falls back to OpenAI (p=50), skips Gemini (p=10)
            calls.clear()
            failing_hosts.add("api.anthropic.com")
            r_fb1 = await client.post(
                "/v1/chat/completions",
                json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_fb1.status_code == 200
            assert r_fb1.json()["model"] == "smart"
            assert "OpenAI fallback (gpt-4o-mini)" in r_fb1.json()["choices"][0]["message"]["content"]
            assert r_fb1.headers["x-modeldrive-group"] == "smart"
            assert r_fb1.headers["x-modeldrive-provider"] == "openai"
            assert r_fb1.headers["x-modeldrive-fallback-count"] == "1"
            assert calls == [
                "api.anthropic.com:claude-opus-4-1",
                "api.openai.com:gpt-4o-mini",
            ]

            # 4. Streaming SSE failover on OpenAI endpoint (Anthropic fails -> OpenAI streams)
            calls.clear()
            r_stream_oai = await client.post(
                "/v1/chat/completions",
                json={"model": "smart", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_stream_oai.status_code == 200
            assert r_stream_oai.headers["x-modeldrive-provider"] == "openai"
            assert r_stream_oai.headers["x-modeldrive-fallback-count"] == "1"
            assert "OpenAI " in r_stream_oai.text
            assert "Fallback" in r_stream_oai.text
            assert "data: [DONE]" in r_stream_oai.text

            # 5. Cascading failover: Anthropic 503 + OpenAI timeout -> Gemini (p=10) responds!
            # Test via Anthropic /v1/messages endpoint (sync & streaming) and /api/chat
            timeout_hosts.add("api.openai.com")
            calls.clear()
            r_anth = await client.post(
                "/v1/messages",
                json={
                    "model": "smart",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_anth.status_code == 200
            assert r_anth.json()["model"] == "smart"
            assert r_anth.json()["content"][0]["text"] == "Gemini last resort"
            assert r_anth.headers["x-modeldrive-provider"] == "gemini"
            assert r_anth.headers["x-modeldrive-fallback-count"] == "2"
            assert len(calls) == 3

            r_anth_stream = await client.post(
                "/v1/messages",
                json={
                    "model": "smart",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_anth_stream.status_code == 200
            assert r_anth_stream.headers["x-modeldrive-provider"] == "gemini"
            assert "GeminiLastResort" in r_anth_stream.text

            r_custom = await client.post(
                "/api/chat",
                json={"model": "smart", "prompt": "hello"},
            )
            assert r_custom.status_code == 200
            assert r_custom.json()["provider"] == "gemini"
            assert r_custom.json()["group"] == "smart"
            assert r_custom.json()["fallback_count"] == 2
            assert r_custom.json()["content"] == "Gemini last resort"

            # 6. Legacy /v1/completions also supports failover
            r_cmpl = await client.post(
                "/v1/completions",
                json={"model": "smart", "prompt": "hello"},
            )
            assert r_cmpl.status_code == 200
            assert r_cmpl.json()["choices"][0]["text"] == "Gemini last resort"
            assert r_cmpl.headers["x-modeldrive-provider"] == "gemini"

            # 7. Embeddings failover (Anthropic doesn't support embeddings -> OpenAI succeeds)
            timeout_hosts.discard("api.openai.com")
            r_emb = await client.post(
                "/v1/embeddings",
                json={"model": "smart", "input": "embed me"},
            )
            assert r_emb.status_code == 200
            assert r_emb.json()["model"] == "smart"
            assert r_emb.headers["x-modeldrive-provider"] == "openai"

            # 8. All models failing returns a descriptive combined error
            failing_hosts.add("api.openai.com")
            failing_hosts.add("generativelanguage.googleapis.com")
            r_all_fail = await client.post(
                "/v1/chat/completions",
                json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_all_fail.status_code == 503
            err_msg = r_all_fail.json()["error"]["message"]
            assert "All models in group 'smart' failed" in err_msg
            assert "anthropic:claude-opus-4-1" in err_msg
            assert "openai:gpt-4o-mini" in err_msg
            assert "gemini:gemini-2.5-flash" in err_msg

        await upstream.aclose()

    asyncio.run(_run())


def test_model_group_skips_missing_api_key_and_disabled_provider():
    async def _run():
        cfg = default_config()
        # Anthropic has NO api key, Grok is disabled, OpenAI is configured and ready
        cfg.providers["anthropic"].api_key = ""
        cfg.providers["anthropic"].api_key_env = ""
        cfg.providers["grok"].enabled = False
        cfg.providers["openai"].api_key = "test-openai-key"
        cfg.groups["resilient"] = ModelGroupConfig(
            name="resilient",
            models=[
                ModelGroupMember(model="grok:grok-3", priority=300),
                ModelGroupMember(model="anthropic:claude-opus-4-1", priority=200),
                ModelGroupMember(model="openai:gpt-4o-mini", priority=100),
            ],
        )

        upstream = httpx.AsyncClient(transport=_make_mock_upstream_transport())
        app = create_app(config=cfg, http_client=upstream)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "resilient", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200
            assert resp.headers["x-modeldrive-group"] == "resilient"
            assert resp.headers["x-modeldrive-provider"] == "openai"
            assert resp.headers["x-modeldrive-upstream-model"] == "gpt-4o-mini"
            # 1 skipped (disabled grok) + 1 failed auth (missing anthropic key) = 2
            assert resp.headers["x-modeldrive-fallback-count"] == "2"

        await upstream.aclose()

    asyncio.run(_run())
