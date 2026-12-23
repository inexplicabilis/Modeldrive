"""End-to-end FastAPI server tests covering OpenAI, Anthropic, and Custom local APIs."""

from __future__ import annotations

import asyncio
import json

import httpx

from modeldrive.config import CustomProtocolConfig, ProviderConfig, default_config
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
