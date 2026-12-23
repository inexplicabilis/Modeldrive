"""Canonical internal schemas used to bridge OpenAI, Anthropic, Gemini, Ollama, and custom APIs."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


def make_id(prefix: str = "md") -> str:
    """Generate a compact unique ID with a protocol-friendly prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


class CanonicalContentPart(BaseModel):
    """A single multimodal content part within a message."""

    type: Literal["text", "image_url", "image_base64"] = "text"
    text: str = ""
    url: str = ""
    media_type: str = ""
    data: str = ""


class CanonicalToolCall(BaseModel):
    """Normalized representation of a model tool/function call."""

    id: str = Field(default_factory=lambda: make_id("call"))
    name: str
    arguments: str = "{}"


class CanonicalTool(BaseModel):
    """Normalized representation of a callable tool definition."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class CanonicalMessage(BaseModel):
    """Normalized conversation message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    parts: list[CanonicalContentPart] = Field(default_factory=list)
    tool_calls: list[CanonicalToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def text_content(self) -> str:
        """Return plain text content concatenated across parts if present."""
        if self.parts:
            texts = [p.text for p in self.parts if p.type == "text" and p.text]
            if texts:
                return "\n".join(texts)
        return self.content


class CanonicalUsage(BaseModel):
    """Normalized token usage counters."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def normalized_total(self) -> int:
        if self.total_tokens:
            return self.total_tokens
        return self.prompt_tokens + self.completion_tokens


class CanonicalRequest(BaseModel):
    """Normalized chat completion request passed to upstream provider adapters."""

    requested_model: str
    provider_name: str
    upstream_model: str
    system: str | None = None
    messages: list[CanonicalMessage] = Field(default_factory=list)
    tools: list[CanonicalTool] = Field(default_factory=list)
    tool_choice: Any = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: list[str] | None = None
    stream: bool = False
    response_format: dict[str, Any] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class CanonicalResponse(BaseModel):
    """Normalized non-streaming chat completion response."""

    id: str = Field(default_factory=lambda: make_id("chatcmpl"))
    model: str
    provider: str
    upstream_model: str
    content: str = ""
    tool_calls: list[CanonicalToolCall] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage: CanonicalUsage = Field(default_factory=CanonicalUsage)
    created: int = Field(default_factory=lambda: int(time.time()))


class CanonicalToolCallDelta(BaseModel):
    """Incremental update for a streamed tool call."""

    index: int = 0
    id: str | None = None
    name: str | None = None
    arguments_delta: str = ""


class CanonicalStreamChunk(BaseModel):
    """Normalized streaming delta emitted by upstream provider adapters."""

    text_delta: str = ""
    tool_call_deltas: list[CanonicalToolCallDelta] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: CanonicalUsage | None = None
