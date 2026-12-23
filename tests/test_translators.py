"""Tests for cross-protocol translation (OpenAI, Anthropic, Gemini, Custom) sync & SSE."""

from __future__ import annotations

import asyncio
import json

from modeldrive.config import CustomProtocolConfig, ProviderConfig, default_config
from modeldrive.models import CanonicalStreamChunk, CanonicalToolCallDelta, CanonicalUsage
from modeldrive.router import resolve_model
from modeldrive.translators import (
    anthropic_messages_to_canonical,
    anthropic_response_to_canonical,
    anthropic_sse_event_to_canonical,
    canonical_stream_to_anthropic_sse,
    canonical_stream_to_openai_sse,
    canonical_to_anthropic_payload,
    canonical_to_anthropic_response,
    canonical_to_custom_payload,
    canonical_to_gemini_payload,
    canonical_to_openai_payload,
    canonical_to_openai_response,
    custom_response_to_canonical,
    gemini_response_to_canonical,
    openai_chat_to_canonical,
)


def test_openai_to_anthropic_and_back_with_tools():
    cfg = default_config()
    route = resolve_model("claude:claude-sonnet-4-5", cfg)

    openai_body = {
        "model": "claude:claude-sonnet-4-5",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is the weather in Tokyo?"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "max_tokens": 256,
        "temperature": 0.2,
    }

    req = openai_chat_to_canonical(openai_body, route)
    assert req.system == "Be concise."
    assert req.upstream_model == "claude-sonnet-4-5"

    anth_payload = canonical_to_anthropic_payload(req)
    assert anth_payload["model"] == "claude-sonnet-4-5"
    assert anth_payload["system"] == "Be concise."
    assert anth_payload["tools"][0]["name"] == "get_weather"
    assert anth_payload["tools"][0]["input_schema"]["properties"]["city"]["type"] == "string"

    anth_resp = {
        "id": "msg_01abc",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking weather."},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 20, "output_tokens": 12},
    }
    canon_resp = anthropic_response_to_canonical(anth_resp, req)
    openai_resp = canonical_to_openai_response(canon_resp)
    assert openai_resp["model"] == "claude:claude-sonnet-4-5"
    assert openai_resp["choices"][0]["finish_reason"] == "tool_calls"
    tc = openai_resp["choices"][0]["message"]["tool_calls"][0]
    assert tc["id"] == "toolu_1"
    assert tc["function"]["name"] == "get_weather"
    assert json.loads(tc["function"]["arguments"]) == {"city": "Tokyo"}
    assert openai_resp["usage"]["total_tokens"] == 32


def test_anthropic_to_gemini_payload_and_response():
    cfg = default_config()
    route = resolve_model("gemini:gemini-2.5-flash", cfg)

    anth_body = {
        "model": "gemini:gemini-2.5-flash",
        "system": [{"type": "text", "text": "You are helpful."}],
        "max_tokens": 500,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Say hi"}]},
        ],
    }
    req = anthropic_messages_to_canonical(anth_body, route)
    gem_payload = canonical_to_gemini_payload(req)
    assert gem_payload["systemInstruction"]["parts"][0]["text"] == "You are helpful."
    assert gem_payload["contents"][0]["role"] == "user"
    assert gem_payload["generationConfig"]["maxOutputTokens"] == 500

    gem_resp = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "Hello from Gemini!"}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 4, "totalTokenCount": 9},
    }
    canon = gemini_response_to_canonical(gem_resp, req)
    anth_out = canonical_to_anthropic_response(canon)
    assert anth_out["type"] == "message"
    assert anth_out["model"] == "gemini:gemini-2.5-flash"
    assert anth_out["content"][0]["text"] == "Hello from Gemini!"
    assert anth_out["stop_reason"] == "end_turn"
    assert anth_out["usage"] == {"input_tokens": 5, "output_tokens": 4}


def test_custom_simple_payload_and_dotted_response_extraction():
    provider = ProviderConfig(
        name="myapi",
        protocol="custom",
        base_url="https://internal.local/gen",
        requires_api_key=False,
        custom=CustomProtocolConfig(
            request_format="simple",
            response_text_path="result.outputs.0.answer",
            extra_body={"mode": "fast"},
        ),
    )
    cfg = default_config()
    cfg.providers["myapi"] = provider
    route = resolve_model("myapi:v2", cfg)
    req = openai_chat_to_canonical(
        {"model": "myapi:v2", "messages": [{"role": "user", "content": "2+2?"}]},
        route,
    )
    payload = canonical_to_custom_payload(req, provider)
    assert payload["model"] == "v2"
    assert payload["prompt"] == "2+2?"
    assert payload["mode"] == "fast"

    canon = custom_response_to_canonical(
        {"result": {"outputs": [{"answer": "4"}]}},
        req,
        provider,
    )
    assert canon.content == "4"


def test_streaming_sse_renderers_openai_and_anthropic():
    async def _sample_chunks():
        yield CanonicalStreamChunk(text_delta="Hello ")
        yield CanonicalStreamChunk(text_delta="world!")
        yield CanonicalStreamChunk(
            tool_call_deltas=[
                CanonicalToolCallDelta(index=0, id="call_1", name="ping", arguments_delta='{"x":1}')
            ]
        )
        yield CanonicalStreamChunk(
            finish_reason="tool_calls",
            usage=CanonicalUsage(prompt_tokens=10, completion_tokens=7, total_tokens=17),
        )

    async def _run():
        openai_lines = [
            line
            async for line in canonical_stream_to_openai_sse(
                _sample_chunks(), model="openai:gpt-4o"
            )
        ]
        assert openai_lines[-1] == "data: [DONE]\n\n"
        combined_text = ""
        for line in openai_lines[:-1]:
            obj = json.loads(line.removeprefix("data: ").strip())
            delta = obj["choices"][0]["delta"]
            if "content" in delta:
                combined_text += delta["content"]
        assert combined_text == "Hello world!"

        anth_lines = [
            line
            async for line in canonical_stream_to_anthropic_sse(
                _sample_chunks(), model="openai:gpt-4o"
            )
        ]
        event_names = [line.splitlines()[0].removeprefix("event: ") for line in anth_lines]
        assert event_names[0] == "message_start"
        assert "content_block_start" in event_names
        assert "content_block_delta" in event_names
        assert "content_block_stop" in event_names
        assert event_names[-2] == "message_delta"
        assert event_names[-1] == "message_stop"

    asyncio.run(_run())


def test_anthropic_sse_parser_handles_text_and_tools():
    state: dict = {}
    assert anthropic_sse_event_to_canonical(
        "message_start", {"message": {"usage": {"input_tokens": 11}}}, state
    ) is None

    c1 = anthropic_sse_event_to_canonical(
        "content_block_delta", {"delta": {"type": "text_delta", "text": "Hi"}}, state
    )
    assert c1 is not None and c1.text_delta == "Hi"

    c2 = anthropic_sse_event_to_canonical(
        "content_block_start",
        {"content_block": {"type": "tool_use", "id": "tu_1", "name": "lookup"}},
        state,
    )
    assert c2 is not None and c2.tool_call_deltas[0].name == "lookup"

    c3 = anthropic_sse_event_to_canonical(
        "content_block_delta",
        {"delta": {"type": "input_json_delta", "partial_json": '{"q":"ok"}'}},
        state,
    )
    assert c3 is not None and c3.tool_call_deltas[0].arguments_delta == '{"q":"ok"}'

    c4 = anthropic_sse_event_to_canonical(
        "message_delta",
        {"delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
        state,
    )
    assert c4 is not None and c4.finish_reason == "tool_calls"
    assert c4.usage is not None and c4.usage.total_tokens == 16
