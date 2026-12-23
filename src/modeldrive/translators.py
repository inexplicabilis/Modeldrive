"""Bidirectional protocol translation between OpenAI, Anthropic, Gemini, Ollama, and custom formats."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from modeldrive.config import ProviderConfig
from modeldrive.models import (
    CanonicalContentPart,
    CanonicalMessage,
    CanonicalRequest,
    CanonicalResponse,
    CanonicalStreamChunk,
    CanonicalTool,
    CanonicalToolCall,
    CanonicalToolCallDelta,
    CanonicalUsage,
    make_id,
)
from modeldrive.router import ResolvedRoute


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _safe_json_loads(raw: str) -> dict[str, Any]:
    try:
        val = json.loads(raw) if raw else {}
        return val if isinstance(val, dict) else {"value": val}
    except Exception:
        return {"raw": raw}


def _extract_dotted_path(data: Any, path: str) -> Any:
    """Resolve a dot-separated JSON path such as `choices.0.text` or `output.text`."""
    current = data
    for segment in [s for s in path.split(".") if s]:
        if isinstance(current, list):
            try:
                idx = int(segment)
                current = current[idx]
            except (ValueError, IndexError):
                return None
        elif isinstance(current, dict):
            if segment not in current:
                return None
            current = current[segment]
        else:
            return None
    return current


# ---------------------------------------------------------------------------
# Incoming local requests -> CanonicalRequest
# ---------------------------------------------------------------------------


def _parse_openai_content(content: Any) -> tuple[str, list[CanonicalContentPart]]:
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if isinstance(content, list):
        parts: list[CanonicalContentPart] = []
        texts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(CanonicalContentPart(type="text", text=item))
                texts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("text", "input_text"):
                    txt = str(item.get("text", ""))
                    parts.append(CanonicalContentPart(type="text", text=txt))
                    texts.append(txt)
                elif itype == "image_url":
                    img = item.get("image_url", {})
                    url = img.get("url", "") if isinstance(img, dict) else str(img)
                    if url.startswith("data:") and ";base64," in url:
                        header, b64 = url.split(";base64,", 1)
                        media_type = header.replace("data:", "") or "image/png"
                        parts.append(
                            CanonicalContentPart(
                                type="image_base64",
                                media_type=media_type,
                                data=b64,
                                url=url,
                            )
                        )
                    else:
                        parts.append(CanonicalContentPart(type="image_url", url=url))
        return "\n".join(texts), parts
    return str(content), []


def openai_chat_to_canonical(body: dict[str, Any], route: ResolvedRoute) -> CanonicalRequest:
    """Convert an OpenAI `/v1/chat/completions` JSON body to a CanonicalRequest."""
    system_parts: list[str] = []
    messages: list[CanonicalMessage] = []

    for msg in body.get("messages", []):
        role = msg.get("role", "user")
        if role == "developer":
            role = "system"

        text, parts = _parse_openai_content(msg.get("content"))

        if role == "system":
            if text:
                system_parts.append(text)
            continue

        tool_calls: list[CanonicalToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = _json_dumps(args)
            tool_calls.append(
                CanonicalToolCall(
                    id=tc.get("id") or make_id("call"),
                    name=fn.get("name", ""),
                    arguments=args,
                )
            )

        if role not in ("user", "assistant", "tool"):
            role = "user"

        messages.append(
            CanonicalMessage(
                role=role,
                content=text,
                parts=parts,
                tool_calls=tool_calls,
                tool_call_id=msg.get("tool_call_id"),
                name=msg.get("name"),
            )
        )

    tools: list[CanonicalTool] = []
    for tool in body.get("tools") or []:
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            tools.append(
                CanonicalTool(
                    name=fn.get("name", ""),
                    description=fn.get("description", ""),
                    parameters=fn.get("parameters") or {"type": "object", "properties": {}},
                )
            )

    stop_val = body.get("stop")
    stop_list: list[str] | None = None
    if isinstance(stop_val, str):
        stop_list = [stop_val]
    elif isinstance(stop_val, list):
        stop_list = [str(s) for s in stop_val]

    max_tokens = body.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_tokens")

    known_keys = {
        "model",
        "messages",
        "tools",
        "tool_choice",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "stream",
        "stream_options",
        "response_format",
    }
    extra = {k: v for k, v in body.items() if k not in known_keys}

    return CanonicalRequest(
        requested_model=route.requested_model,
        provider_name=route.provider.name,
        upstream_model=route.upstream_model,
        system="\n\n".join(system_parts) if system_parts else None,
        messages=messages,
        tools=tools,
        tool_choice=body.get("tool_choice"),
        temperature=body.get("temperature"),
        top_p=body.get("top_p"),
        max_tokens=max_tokens,
        stop=stop_list,
        stream=bool(body.get("stream", False)),
        response_format=body.get("response_format"),
        extra=extra,
    )


def anthropic_messages_to_canonical(body: dict[str, Any], route: ResolvedRoute) -> CanonicalRequest:
    """Convert an Anthropic `/v1/messages` JSON body to a CanonicalRequest."""
    system_raw = body.get("system")
    system: str | None = None
    if isinstance(system_raw, str):
        system = system_raw
    elif isinstance(system_raw, list):
        system = "\n\n".join(
            str(b.get("text", ""))
            for b in system_raw
            if isinstance(b, dict) and b.get("type") == "text"
        ) or None

    messages: list[CanonicalMessage] = []
    for msg in body.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, str):
            messages.append(CanonicalMessage(role=role, content=content))
            continue

        if isinstance(content, list):
            texts: list[str] = []
            parts: list[CanonicalContentPart] = []
            tool_calls: list[CanonicalToolCall] = []
            tool_results: list[CanonicalMessage] = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    txt = str(block.get("text", ""))
                    texts.append(txt)
                    parts.append(CanonicalContentPart(type="text", text=txt))
                elif btype == "image":
                    source = block.get("source", {})
                    if source.get("type") == "base64":
                        media_type = source.get("media_type", "image/png")
                        data = source.get("data", "")
                        parts.append(
                            CanonicalContentPart(
                                type="image_base64",
                                media_type=media_type,
                                data=data,
                                url=f"data:{media_type};base64,{data}",
                            )
                        )
                    elif source.get("type") == "url":
                        parts.append(
                            CanonicalContentPart(type="image_url", url=source.get("url", ""))
                        )
                elif btype == "tool_use":
                    tool_calls.append(
                        CanonicalToolCall(
                            id=block.get("id") or make_id("toolu"),
                            name=block.get("name", ""),
                            arguments=_json_dumps(block.get("input", {})),
                        )
                    )
                elif btype == "tool_result":
                    res_content = block.get("content", "")
                    if isinstance(res_content, list):
                        res_text = "\n".join(
                            str(x.get("text", ""))
                            for x in res_content
                            if isinstance(x, dict) and x.get("type") == "text"
                        )
                    else:
                        res_text = str(res_content)
                    tool_results.append(
                        CanonicalMessage(
                            role="tool",
                            content=res_text,
                            tool_call_id=block.get("tool_use_id"),
                        )
                    )

            if texts or parts or tool_calls:
                messages.append(
                    CanonicalMessage(
                        role="assistant" if role == "assistant" else "user",
                        content="\n".join(texts),
                        parts=parts,
                        tool_calls=tool_calls,
                    )
                )
            messages.extend(tool_results)

    tools: list[CanonicalTool] = []
    for tool in body.get("tools") or []:
        if isinstance(tool, dict) and tool.get("name"):
            tools.append(
                CanonicalTool(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=tool.get("input_schema") or {"type": "object", "properties": {}},
                )
            )

    tool_choice = body.get("tool_choice")
    stop_sequences = body.get("stop_sequences")

    return CanonicalRequest(
        requested_model=route.requested_model,
        provider_name=route.provider.name,
        upstream_model=route.upstream_model,
        system=system,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        temperature=body.get("temperature"),
        top_p=body.get("top_p"),
        max_tokens=body.get("max_tokens"),
        stop=[str(s) for s in stop_sequences] if isinstance(stop_sequences, list) else None,
        stream=bool(body.get("stream", False)),
    )


def custom_chat_to_canonical(body: dict[str, Any], route: ResolvedRoute) -> CanonicalRequest:
    """Convert Modeldrive's native `/api/chat` request to a CanonicalRequest."""
    if "messages" in body and isinstance(body["messages"], list):
        req = openai_chat_to_canonical(body, route)
        if body.get("system"):
            req.system = f"{body['system']}\n\n{req.system}" if req.system else str(body["system"])
        return req

    prompt = str(body.get("prompt", ""))
    messages = [CanonicalMessage(role="user", content=prompt)] if prompt else []
    stop_val = body.get("stop")
    stop_list = [stop_val] if isinstance(stop_val, str) else stop_val
    return CanonicalRequest(
        requested_model=route.requested_model,
        provider_name=route.provider.name,
        upstream_model=route.upstream_model,
        system=body.get("system"),
        messages=messages,
        temperature=body.get("temperature"),
        top_p=body.get("top_p"),
        max_tokens=body.get("max_tokens"),
        stop=stop_list,
        stream=bool(body.get("stream", False)),
    )


# ---------------------------------------------------------------------------
# CanonicalRequest -> Upstream HTTP Payloads
# ---------------------------------------------------------------------------


def canonical_to_openai_payload(req: CanonicalRequest) -> dict[str, Any]:
    """Encode a CanonicalRequest for an OpenAI-compatible upstream API."""
    messages: list[dict[str, Any]] = []
    if req.system:
        messages.append({"role": "system", "content": req.system})

    for msg in req.messages:
        if msg.role == "tool":
            entry: dict[str, Any] = {
                "role": "tool",
                "content": msg.text_content(),
            }
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            if msg.name:
                entry["name"] = msg.name
            messages.append(entry)
            continue

        has_images = any(p.type in ("image_url", "image_base64") for p in msg.parts)
        if has_images:
            content_out: Any = []
            for p in msg.parts:
                if p.type == "text":
                    content_out.append({"type": "text", "text": p.text})
                elif p.type == "image_url":
                    content_out.append({"type": "image_url", "image_url": {"url": p.url}})
                elif p.type == "image_base64":
                    url = p.url or f"data:{p.media_type or 'image/png'};base64,{p.data}"
                    content_out.append({"type": "image_url", "image_url": {"url": url}})
        else:
            content_out = msg.text_content()

        entry = {"role": msg.role, "content": content_out}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in msg.tool_calls
            ]
            if not content_out:
                entry["content"] = None
        messages.append(entry)

    payload: dict[str, Any] = {
        "model": req.upstream_model,
        "messages": messages,
        "stream": req.stream,
    }
    if req.temperature is not None:
        payload["temperature"] = req.temperature
    if req.top_p is not None:
        payload["top_p"] = req.top_p
    if req.max_tokens is not None:
        payload["max_tokens"] = req.max_tokens
    if req.stop:
        payload["stop"] = req.stop
    if req.response_format:
        payload["response_format"] = req.response_format

    if req.tools:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in req.tools
        ]
    if req.tool_choice is not None:
        if isinstance(req.tool_choice, dict) and req.tool_choice.get("type") == "tool":
            payload["tool_choice"] = {
                "type": "function",
                "function": {"name": req.tool_choice.get("name", "")},
            }
        elif isinstance(req.tool_choice, dict) and req.tool_choice.get("type") == "any":
            payload["tool_choice"] = "required"
        elif isinstance(req.tool_choice, dict) and req.tool_choice.get("type") == "auto":
            payload["tool_choice"] = "auto"
        else:
            payload["tool_choice"] = req.tool_choice

    return payload


def canonical_to_anthropic_payload(req: CanonicalRequest) -> dict[str, Any]:
    """Encode a CanonicalRequest for Anthropic's `/v1/messages` API."""
    messages: list[dict[str, Any]] = []

    for msg in req.messages:
        if msg.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id or make_id("toolu"),
                "content": msg.text_content(),
            }
            if messages and messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
                messages[-1]["content"].append(block)
            else:
                messages.append({"role": "user", "content": [block]})
            continue

        blocks: list[dict[str, Any]] = []
        if msg.parts:
            for p in msg.parts:
                if p.type == "text" and p.text:
                    blocks.append({"type": "text", "text": p.text})
                elif p.type == "image_base64":
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": p.media_type or "image/png",
                                "data": p.data,
                            },
                        }
                    )
                elif p.type == "image_url":
                    blocks.append(
                        {
                            "type": "image",
                            "source": {"type": "url", "url": p.url},
                        }
                    )
        elif msg.content:
            blocks.append({"type": "text", "text": msg.content})

        for tc in msg.tool_calls:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": _safe_json_loads(tc.arguments),
                }
            )

        role = "assistant" if msg.role == "assistant" else "user"
        if not blocks:
            blocks.append({"type": "text", "text": ""})
        messages.append({"role": role, "content": blocks})

    payload: dict[str, Any] = {
        "model": req.upstream_model,
        "messages": messages,
        "max_tokens": req.max_tokens or 4096,
        "stream": req.stream,
    }
    if req.system:
        payload["system"] = req.system
    if req.temperature is not None:
        payload["temperature"] = req.temperature
    if req.top_p is not None:
        payload["top_p"] = req.top_p
    if req.stop:
        payload["stop_sequences"] = req.stop
    if req.tools:
        payload["tools"] = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            for t in req.tools
        ]
    if req.tool_choice is not None:
        if req.tool_choice == "auto":
            payload["tool_choice"] = {"type": "auto"}
        elif req.tool_choice == "required":
            payload["tool_choice"] = {"type": "any"}
        elif isinstance(req.tool_choice, dict) and req.tool_choice.get("type") == "function":
            fn = req.tool_choice.get("function", {})
            payload["tool_choice"] = {"type": "tool", "name": fn.get("name", "")}
        elif isinstance(req.tool_choice, dict):
            payload["tool_choice"] = req.tool_choice

    return payload


def canonical_to_gemini_payload(req: CanonicalRequest) -> dict[str, Any]:
    """Encode a CanonicalRequest for Google Gemini's native `generateContent` REST API."""
    contents: list[dict[str, Any]] = []
    # Map tool_call_id -> tool name for Gemini functionResponse matching
    tool_id_to_name: dict[str, str] = {}

    for msg in req.messages:
        for tc in msg.tool_calls:
            tool_id_to_name[tc.id] = tc.name

        if msg.role == "tool":
            fn_name = msg.name or tool_id_to_name.get(msg.tool_call_id or "", "tool")
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": fn_name,
                                "response": {"result": msg.text_content()},
                            }
                        }
                    ],
                }
            )
            continue

        role = "model" if msg.role == "assistant" else "user"
        parts: list[dict[str, Any]] = []
        if msg.parts:
            for p in msg.parts:
                if p.type == "text" and p.text:
                    parts.append({"text": p.text})
                elif p.type == "image_base64":
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": p.media_type or "image/png",
                                "data": p.data,
                            }
                        }
                    )
        elif msg.content:
            parts.append({"text": msg.content})

        for tc in msg.tool_calls:
            parts.append(
                {
                    "functionCall": {
                        "name": tc.name,
                        "args": _safe_json_loads(tc.arguments),
                    }
                }
            )

        if not parts:
            parts.append({"text": ""})
        contents.append({"role": role, "parts": parts})

    payload: dict[str, Any] = {"contents": contents}
    if req.system:
        payload["systemInstruction"] = {"parts": [{"text": req.system}]}

    gen_cfg: dict[str, Any] = {}
    if req.temperature is not None:
        gen_cfg["temperature"] = req.temperature
    if req.top_p is not None:
        gen_cfg["topP"] = req.top_p
    if req.max_tokens is not None:
        gen_cfg["maxOutputTokens"] = req.max_tokens
    if req.stop:
        gen_cfg["stopSequences"] = req.stop
    if gen_cfg:
        payload["generationConfig"] = gen_cfg

    if req.tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                    for t in req.tools
                ]
            }
        ]

    return payload


def canonical_to_custom_payload(req: CanonicalRequest, provider: ProviderConfig) -> dict[str, Any]:
    """Encode a CanonicalRequest for a user-defined custom HTTP JSON provider."""
    custom = provider.custom
    if custom.request_format == "anthropic":
        payload = canonical_to_anthropic_payload(req)
    elif custom.request_format == "simple":
        last_user = ""
        for m in reversed(req.messages):
            if m.role == "user":
                last_user = m.text_content()
                break
        if not last_user and req.messages:
            last_user = req.messages[-1].text_content()
        payload = {
            custom.model_field: req.upstream_model,
            custom.prompt_field: last_user,
        }
        if req.system:
            payload[custom.system_field] = req.system
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        payload[custom.messages_field] = [
            {"role": m.role, "content": m.text_content()} for m in req.messages
        ]
    else:
        payload = canonical_to_openai_payload(req)

    if custom.extra_body:
        payload.update(custom.extra_body)
    return payload


# ---------------------------------------------------------------------------
# Upstream HTTP Responses -> CanonicalResponse / CanonicalStreamChunk
# ---------------------------------------------------------------------------


def _map_finish_reason(reason: str | None) -> str:
    if not reason:
        return "stop"
    mapping = {
        "stop": "stop",
        "STOP": "stop",
        "end_turn": "stop",
        "stop_sequence": "stop",
        "length": "length",
        "MAX_TOKENS": "length",
        "max_tokens": "length",
        "tool_calls": "tool_calls",
        "tool_use": "tool_calls",
        "function_call": "tool_calls",
        "content_filter": "content_filter",
        "SAFETY": "content_filter",
    }
    return mapping.get(reason, "stop")


def openai_response_to_canonical(data: dict[str, Any], req: CanonicalRequest) -> CanonicalResponse:
    """Decode an OpenAI-compatible chat completion response."""
    choices = data.get("choices") or []
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))

    tool_calls: list[CanonicalToolCall] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        args = fn.get("arguments", "{}")
        if not isinstance(args, str):
            args = _json_dumps(args)
        tool_calls.append(
            CanonicalToolCall(
                id=tc.get("id") or make_id("call"),
                name=fn.get("name", ""),
                arguments=args,
            )
        )

    usage_raw = data.get("usage") or {}
    usage = CanonicalUsage(
        prompt_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
        completion_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
        total_tokens=int(usage_raw.get("total_tokens", 0) or 0),
    )

    return CanonicalResponse(
        id=data.get("id") or make_id("chatcmpl"),
        model=req.requested_model,
        provider=req.provider_name,
        upstream_model=req.upstream_model,
        content=str(content),
        tool_calls=tool_calls,
        finish_reason=_map_finish_reason(choice.get("finish_reason")),
        usage=usage,
        created=int(data.get("created") or time.time()),
    )


def openai_sse_chunk_to_canonical(data: dict[str, Any]) -> CanonicalStreamChunk:
    """Decode one OpenAI SSE JSON chunk into a CanonicalStreamChunk."""
    choices = data.get("choices") or []
    choice = choices[0] if choices else {}
    delta = choice.get("delta") or {}

    text_delta = delta.get("content") or ""
    tool_deltas: list[CanonicalToolCallDelta] = []
    for tc in delta.get("tool_calls") or []:
        fn = tc.get("function") or {}
        tool_deltas.append(
            CanonicalToolCallDelta(
                index=int(tc.get("index", 0)),
                id=tc.get("id"),
                name=fn.get("name"),
                arguments_delta=fn.get("arguments") or "",
            )
        )

    usage: CanonicalUsage | None = None
    if data.get("usage"):
        u = data["usage"]
        usage = CanonicalUsage(
            prompt_tokens=int(u.get("prompt_tokens", 0) or 0),
            completion_tokens=int(u.get("completion_tokens", 0) or 0),
            total_tokens=int(u.get("total_tokens", 0) or 0),
        )

    finish = choice.get("finish_reason")
    return CanonicalStreamChunk(
        text_delta=str(text_delta),
        tool_call_deltas=tool_deltas,
        finish_reason=_map_finish_reason(finish) if finish else None,
        usage=usage,
    )


def anthropic_response_to_canonical(data: dict[str, Any], req: CanonicalRequest) -> CanonicalResponse:
    """Decode an Anthropic `/v1/messages` response."""
    texts: list[str] = []
    tool_calls: list[CanonicalToolCall] = []

    for block in data.get("content") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            texts.append(str(block.get("text", "")))
        elif block.get("type") == "tool_use":
            tool_calls.append(
                CanonicalToolCall(
                    id=block.get("id") or make_id("toolu"),
                    name=block.get("name", ""),
                    arguments=_json_dumps(block.get("input", {})),
                )
            )

    usage_raw = data.get("usage") or {}
    in_tok = int(usage_raw.get("input_tokens", 0) or 0)
    out_tok = int(usage_raw.get("output_tokens", 0) or 0)

    return CanonicalResponse(
        id=data.get("id") or make_id("msg"),
        model=req.requested_model,
        provider=req.provider_name,
        upstream_model=req.upstream_model,
        content="".join(texts),
        tool_calls=tool_calls,
        finish_reason=_map_finish_reason(data.get("stop_reason")),
        usage=CanonicalUsage(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            total_tokens=in_tok + out_tok,
        ),
    )


def anthropic_sse_event_to_canonical(
    event_type: str, data: dict[str, Any], state: dict[str, Any]
) -> CanonicalStreamChunk | None:
    """Decode one Anthropic SSE event into a CanonicalStreamChunk."""
    etype = event_type or data.get("type", "")
    if etype == "message_start":
        msg = data.get("message") or {}
        usage_raw = msg.get("usage") or {}
        state["input_tokens"] = int(usage_raw.get("input_tokens", 0) or 0)
        state["tool_index"] = -1
        return None

    if etype == "content_block_start":
        cb = data.get("content_block") or {}
        if cb.get("type") == "tool_use":
            state["tool_index"] = state.get("tool_index", -1) + 1
            return CanonicalStreamChunk(
                tool_call_deltas=[
                    CanonicalToolCallDelta(
                        index=state["tool_index"],
                        id=cb.get("id") or make_id("call"),
                        name=cb.get("name", ""),
                        arguments_delta="",
                    )
                ]
            )
        return None

    if etype == "content_block_delta":
        delta = data.get("delta") or {}
        dtype = delta.get("type")
        if dtype == "text_delta":
            return CanonicalStreamChunk(text_delta=str(delta.get("text", "")))
        if dtype == "input_json_delta":
            return CanonicalStreamChunk(
                tool_call_deltas=[
                    CanonicalToolCallDelta(
                        index=max(0, state.get("tool_index", 0)),
                        arguments_delta=str(delta.get("partial_json", "")),
                    )
                ]
            )
        return None

    if etype == "message_delta":
        delta = data.get("delta") or {}
        usage_raw = data.get("usage") or {}
        out_tok = int(usage_raw.get("output_tokens", 0) or 0)
        in_tok = int(state.get("input_tokens", 0) or 0)
        stop_reason = delta.get("stop_reason")
        return CanonicalStreamChunk(
            finish_reason=_map_finish_reason(stop_reason) if stop_reason else "stop",
            usage=CanonicalUsage(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
        )

    return None


def gemini_response_to_canonical(data: dict[str, Any], req: CanonicalRequest) -> CanonicalResponse:
    """Decode a Google Gemini `generateContent` response."""
    candidates = data.get("candidates") or []
    candidate = candidates[0] if candidates else {}
    content_obj = candidate.get("content") or {}
    parts = content_obj.get("parts") or []

    texts: list[str] = []
    tool_calls: list[CanonicalToolCall] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if "text" in part:
            texts.append(str(part["text"]))
        elif "functionCall" in part:
            fc = part["functionCall"]
            tool_calls.append(
                CanonicalToolCall(
                    id=make_id("call"),
                    name=fc.get("name", ""),
                    arguments=_json_dumps(fc.get("args", {})),
                )
            )

    usage_meta = data.get("usageMetadata") or {}
    in_tok = int(usage_meta.get("promptTokenCount", 0) or 0)
    out_tok = int(usage_meta.get("candidatesTokenCount", 0) or 0)
    total_tok = int(usage_meta.get("totalTokenCount", in_tok + out_tok) or 0)

    finish = "tool_calls" if tool_calls else _map_finish_reason(candidate.get("finishReason"))
    return CanonicalResponse(
        id=make_id("gemini"),
        model=req.requested_model,
        provider=req.provider_name,
        upstream_model=req.upstream_model,
        content="".join(texts),
        tool_calls=tool_calls,
        finish_reason=finish,
        usage=CanonicalUsage(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            total_tokens=total_tok,
        ),
    )


def gemini_sse_chunk_to_canonical(data: dict[str, Any], state: dict[str, Any]) -> CanonicalStreamChunk:
    """Decode one Gemini SSE JSON chunk into a CanonicalStreamChunk."""
    candidates = data.get("candidates") or []
    candidate = candidates[0] if candidates else {}
    parts = (candidate.get("content") or {}).get("parts") or []

    texts: list[str] = []
    tool_deltas: list[CanonicalToolCallDelta] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if "text" in part:
            texts.append(str(part["text"]))
        elif "functionCall" in part:
            fc = part["functionCall"]
            idx = state.get("tool_index", -1) + 1
            state["tool_index"] = idx
            state["saw_tool"] = True
            tool_deltas.append(
                CanonicalToolCallDelta(
                    index=idx,
                    id=make_id("call"),
                    name=fc.get("name", ""),
                    arguments_delta=_json_dumps(fc.get("args", {})),
                )
            )

    usage: CanonicalUsage | None = None
    if data.get("usageMetadata"):
        um = data["usageMetadata"]
        in_tok = int(um.get("promptTokenCount", 0) or 0)
        out_tok = int(um.get("candidatesTokenCount", 0) or 0)
        total_tok = int(um.get("totalTokenCount", in_tok + out_tok) or 0)
        usage = CanonicalUsage(
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            total_tokens=total_tok,
        )

    finish_raw = candidate.get("finishReason")
    finish: str | None = None
    if finish_raw:
        finish = "tool_calls" if state.get("saw_tool") else _map_finish_reason(finish_raw)

    return CanonicalStreamChunk(
        text_delta="".join(texts),
        tool_call_deltas=tool_deltas,
        finish_reason=finish,
        usage=usage,
    )


def custom_response_to_canonical(
    data: Any, req: CanonicalRequest, provider: ProviderConfig
) -> CanonicalResponse:
    """Decode a custom JSON API response using configured path or smart auto-detection."""
    if isinstance(data, dict):
        if provider.custom.response_text_path:
            extracted = _extract_dotted_path(data, provider.custom.response_text_path)
            if extracted is not None:
                return CanonicalResponse(
                    model=req.requested_model,
                    provider=req.provider_name,
                    upstream_model=req.upstream_model,
                    content=str(extracted),
                )

        # Auto-detect OpenAI format
        if "choices" in data and isinstance(data["choices"], list):
            if data["choices"] and "message" in data["choices"][0]:
                return openai_response_to_canonical(data, req)
            if data["choices"] and "text" in data["choices"][0]:
                return CanonicalResponse(
                    model=req.requested_model,
                    provider=req.provider_name,
                    upstream_model=req.upstream_model,
                    content=str(data["choices"][0]["text"]),
                )

        # Auto-detect Anthropic format
        if "content" in data and isinstance(data["content"], list):
            return anthropic_response_to_canonical(data, req)

        # Common custom JSON fields
        for key in ("content", "text", "response", "output", "answer", "message"):
            val = data.get(key)
            if isinstance(val, str):
                return CanonicalResponse(
                    model=req.requested_model,
                    provider=req.provider_name,
                    upstream_model=req.upstream_model,
                    content=val,
                )
            if isinstance(val, dict) and isinstance(val.get("content"), str):
                return CanonicalResponse(
                    model=req.requested_model,
                    provider=req.provider_name,
                    upstream_model=req.upstream_model,
                    content=val["content"],
                )

    return CanonicalResponse(
        model=req.requested_model,
        provider=req.provider_name,
        upstream_model=req.upstream_model,
        content=data if isinstance(data, str) else _json_dumps(data),
    )


# ---------------------------------------------------------------------------
# CanonicalResponse / CanonicalStreamChunk -> Local API Responses & SSE
# ---------------------------------------------------------------------------


def canonical_to_openai_response(resp: CanonicalResponse) -> dict[str, Any]:
    """Render a CanonicalResponse as an OpenAI `chat.completion` object."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": resp.content if (resp.content or not resp.tool_calls) else None,
    }
    if resp.tool_calls:
        message["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in resp.tool_calls
        ]

    return {
        "id": resp.id,
        "object": "chat.completion",
        "created": resp.created,
        "model": resp.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": resp.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.normalized_total(),
        },
    }


async def canonical_stream_to_openai_sse(
    stream: AsyncIterator[CanonicalStreamChunk],
    model: str,
    response_id: str | None = None,
) -> AsyncIterator[str]:
    """Render CanonicalStreamChunks into OpenAI-compatible SSE lines."""
    rid = response_id or make_id("chatcmpl")
    created = int(time.time())
    sent_role = False
    sent_finish = False
    last_usage: CanonicalUsage | None = None

    async for chunk in stream:
        if chunk.usage:
            last_usage = chunk.usage

        delta: dict[str, Any] = {}
        if not sent_role:
            delta["role"] = "assistant"
            sent_role = True

        if chunk.text_delta:
            delta["content"] = chunk.text_delta

        if chunk.tool_call_deltas:
            delta["tool_calls"] = []
            for td in chunk.tool_call_deltas:
                tc_obj: dict[str, Any] = {"index": td.index, "type": "function", "function": {}}
                if td.id:
                    tc_obj["id"] = td.id
                if td.name:
                    tc_obj["function"]["name"] = td.name
                if td.arguments_delta:
                    tc_obj["function"]["arguments"] = td.arguments_delta
                delta["tool_calls"].append(tc_obj)

        if delta or chunk.finish_reason:
            if chunk.finish_reason:
                sent_finish = True
            payload = {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "logprobs": None,
                        "finish_reason": chunk.finish_reason,
                    }
                ],
            }
            if chunk.finish_reason and last_usage:
                payload["usage"] = {
                    "prompt_tokens": last_usage.prompt_tokens,
                    "completion_tokens": last_usage.completion_tokens,
                    "total_tokens": last_usage.normalized_total(),
                }
            yield f"data: {_json_dumps(payload)}\n\n"

    if not sent_finish:
        final_payload: dict[str, Any] = {
            "id": rid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {} if sent_role else {"role": "assistant", "content": ""},
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
        }
        if last_usage:
            final_payload["usage"] = {
                "prompt_tokens": last_usage.prompt_tokens,
                "completion_tokens": last_usage.completion_tokens,
                "total_tokens": last_usage.normalized_total(),
            }
        yield f"data: {_json_dumps(final_payload)}\n\n"

    yield "data: [DONE]\n\n"


def _canonical_finish_to_anthropic(reason: str | None) -> str:
    mapping = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "content_filter": "end_turn",
    }
    return mapping.get(reason or "stop", "end_turn")


def canonical_to_anthropic_response(resp: CanonicalResponse) -> dict[str, Any]:
    """Render a CanonicalResponse as an Anthropic `/v1/messages` response."""
    content: list[dict[str, Any]] = []
    if resp.content or not resp.tool_calls:
        content.append({"type": "text", "text": resp.content})
    for tc in resp.tool_calls:
        content.append(
            {
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": _safe_json_loads(tc.arguments),
            }
        )

    return {
        "id": resp.id if resp.id.startswith("msg_") else make_id("msg"),
        "type": "message",
        "role": "assistant",
        "model": resp.model,
        "content": content,
        "stop_reason": _canonical_finish_to_anthropic(resp.finish_reason),
        "stop_sequence": None,
        "usage": {
            "input_tokens": resp.usage.prompt_tokens,
            "output_tokens": resp.usage.completion_tokens,
        },
    }


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {_json_dumps(data)}\n\n"


async def canonical_stream_to_anthropic_sse(
    stream: AsyncIterator[CanonicalStreamChunk],
    model: str,
    response_id: str | None = None,
) -> AsyncIterator[str]:
    """Render CanonicalStreamChunks into Anthropic Messages API SSE events."""
    rid = response_id or make_id("msg")
    if not rid.startswith("msg_"):
        rid = make_id("msg")

    yield _sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": rid,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )

    next_block_index = 0
    text_block_index: int | None = None
    open_tool_blocks: dict[int, int] = {}  # upstream tool index -> anthropic content block index
    finish_reason: str = "stop"
    output_tokens = 0

    async for chunk in stream:
        if chunk.usage:
            output_tokens = chunk.usage.completion_tokens or output_tokens
        if chunk.finish_reason:
            finish_reason = chunk.finish_reason

        if chunk.text_delta:
            if text_block_index is None:
                text_block_index = next_block_index
                next_block_index += 1
                yield _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": text_block_index,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            yield _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": text_block_index,
                    "delta": {"type": "text_delta", "text": chunk.text_delta},
                },
            )

        for td in chunk.tool_call_deltas:
            if td.index not in open_tool_blocks:
                # Close text block first if open
                if text_block_index is not None:
                    yield _sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": text_block_index},
                    )
                    text_block_index = None

                block_idx = next_block_index
                next_block_index += 1
                open_tool_blocks[td.index] = block_idx
                yield _sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": td.id or make_id("toolu"),
                            "name": td.name or "",
                            "input": {},
                        },
                    },
                )
            if td.arguments_delta:
                block_idx = open_tool_blocks[td.index]
                yield _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": td.arguments_delta,
                        },
                    },
                )

    # Close any open content blocks
    if text_block_index is not None:
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": text_block_index},
        )
    for block_idx in open_tool_blocks.values():
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": block_idx},
        )

    yield _sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": _canonical_finish_to_anthropic(finish_reason),
                "stop_sequence": None,
            },
            "usage": {"output_tokens": output_tokens},
        },
    )
    yield _sse_event("message_stop", {"type": "message_stop"})


def canonical_to_custom_response(resp: CanonicalResponse, latency_ms: float) -> dict[str, Any]:
    """Render a CanonicalResponse for Modeldrive's native `/api/chat` endpoint."""
    return {
        "id": resp.id,
        "model": resp.model,
        "provider": resp.provider,
        "upstream_model": resp.upstream_model,
        "content": resp.content,
        "tool_calls": [tc.model_dump() for tc in resp.tool_calls],
        "finish_reason": resp.finish_reason,
        "usage": {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.normalized_total(),
        },
        "latency_ms": round(latency_ms, 2),
        "created": resp.created,
    }


async def canonical_stream_to_custom_sse(
    stream: AsyncIterator[CanonicalStreamChunk],
    req: CanonicalRequest,
    response_id: str | None = None,
) -> AsyncIterator[str]:
    """Render CanonicalStreamChunks into Modeldrive's native `/api/chat` SSE format."""
    rid = response_id or make_id("md")
    started = time.perf_counter()

    async for chunk in stream:
        if chunk.text_delta:
            yield f"data: {_json_dumps({'id': rid, 'type': 'delta', 'model': req.requested_model, 'provider': req.provider_name, 'text': chunk.text_delta})}\n\n"
        for td in chunk.tool_call_deltas:
            yield f"data: {_json_dumps({'id': rid, 'type': 'tool_call_delta', 'model': req.requested_model, 'provider': req.provider_name, 'tool_call': td.model_dump()})}\n\n"
        if chunk.finish_reason:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            done_evt: dict[str, Any] = {
                "id": rid,
                "type": "done",
                "model": req.requested_model,
                "provider": req.provider_name,
                "upstream_model": req.upstream_model,
                "finish_reason": chunk.finish_reason,
                "latency_ms": latency_ms,
            }
            if chunk.usage:
                done_evt["usage"] = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.normalized_total(),
                }
            yield f"data: {_json_dumps(done_evt)}\n\n"

    yield "data: [DONE]\n\n"
