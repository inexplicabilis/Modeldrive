"""Async upstream HTTP provider clients, streaming parsers, and model discovery."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

logger = logging.getLogger("modeldrive.providers")

from modeldrive.config import ProviderConfig
from modeldrive.models import (
    CanonicalRequest,
    CanonicalResponse,
    CanonicalStreamChunk,
)
from modeldrive.translators import (
    anthropic_response_to_canonical,
    anthropic_sse_event_to_canonical,
    canonical_to_anthropic_payload,
    canonical_to_custom_payload,
    canonical_to_gemini_payload,
    canonical_to_openai_payload,
    custom_response_to_canonical,
    gemini_response_to_canonical,
    gemini_sse_chunk_to_canonical,
    openai_response_to_canonical,
    openai_sse_chunk_to_canonical,
)

ANTHROPIC_VERSION = "2023-06-01"


class UpstreamError(Exception):
    """Raised when an upstream provider call fails or returns an error status."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        provider: str = "",
        body: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.provider = provider
        self.body = body


def _join_url(base: str, path: str) -> str:
    b = base.rstrip("/")
    p = path.lstrip("/")
    if not p:
        return b
    return f"{b}/{p}"


def _openai_endpoint(provider: ProviderConfig, suffix: str) -> str:
    base = provider.base_url.rstrip("/")
    if provider.protocol == "ollama" and not base.endswith("/v1"):
        base = f"{base}/v1"
    return _join_url(base, suffix)


def _anthropic_endpoint(provider: ProviderConfig, suffix: str) -> str:
    base = provider.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return _join_url(base, suffix)


def _ollama_root(provider: ProviderConfig) -> str:
    base = provider.base_url.rstrip("/")
    if base.endswith("/v1"):
        return base[:-3].rstrip("/")
    return base


def _require_key_if_needed(provider: ProviderConfig) -> str:
    api_key = provider.resolve_api_key()
    if provider.requires_api_key and not api_key:
        hint = (
            f"Set environment variable {provider.api_key_env} or run "
            f"`modeldrive provider set-key {provider.name}`."
            if provider.api_key_env
            else f"Run `modeldrive provider set-key {provider.name}`."
        )
        raise UpstreamError(
            f"Missing API key for provider '{provider.name}'. {hint}",
            status_code=401,
            provider=provider.name,
        )
    return api_key


def _format_httpx_error(exc: httpx.HTTPError, timeout_s: float | None = None) -> str:
    """Return a clean, diagnostic string for httpx errors (e.g. ReadTimeout)."""
    name = type(exc).__name__
    detail = str(exc).strip()
    if detail:
        return f"{name}: {detail}"
    cause = exc.__cause__
    if cause is not None:
        cause_detail = str(cause).strip()
        if cause_detail:
            return f"{name}: {type(cause).__name__}: {cause_detail}"
    if isinstance(exc, httpx.TimeoutException) and timeout_s is not None:
        return f"{name} (no response within {timeout_s:g}s)"
    return name


def _extract_error_message(resp: httpx.Response) -> tuple[str, Any]:
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"]), data
            if isinstance(err, str):
                return err, data
            if data.get("message"):
                return str(data["message"]), data
            if data.get("detail"):
                return str(data["detail"]), data
        return resp.text[:500] or f"HTTP {resp.status_code}", data
    except Exception:
        return resp.text[:500] or f"HTTP {resp.status_code}", resp.text


class ProviderClient:
    """Executes canonical requests against upstream AI providers over HTTP."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(180.0, connect=20.0),
            )
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    def _build_request(
        self, req: CanonicalRequest, provider: ProviderConfig
    ) -> tuple[str, str, dict[str, str], dict[str, str], dict[str, Any]]:
        """Build `(method, url, headers, params, json_payload)` for an upstream provider."""
        api_key = _require_key_if_needed(provider)
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if req.stream else "application/json",
        }
        headers.update(provider.headers)
        params: dict[str, str] = {}

        if provider.protocol in ("openai", "ollama"):
            url = _openai_endpoint(provider, "chat/completions")
            if api_key:
                headers.setdefault("Authorization", f"Bearer {api_key}")
            payload = canonical_to_openai_payload(req)
            return "POST", url, headers, params, payload

        if provider.protocol == "anthropic":
            url = _anthropic_endpoint(provider, "messages")
            if api_key:
                headers.setdefault("x-api-key", api_key)
            headers.setdefault("anthropic-version", ANTHROPIC_VERSION)
            payload = canonical_to_anthropic_payload(req)
            return "POST", url, headers, params, payload

        if provider.protocol == "gemini":
            action = "streamGenerateContent" if req.stream else "generateContent"
            url = f"{provider.base_url.rstrip('/')}/models/{req.upstream_model}:{action}"
            if api_key:
                headers.setdefault("x-goog-api-key", api_key)
            if req.stream:
                params["alt"] = "sse"
            payload = canonical_to_gemini_payload(req)
            return "POST", url, headers, params, payload

        # Custom HTTP JSON protocol
        custom = provider.custom
        url = _join_url(provider.base_url, custom.endpoint_path)
        if api_key:
            if custom.auth_query_param:
                params[custom.auth_query_param] = api_key
            elif custom.auth_header:
                headers.setdefault(custom.auth_header, f"{custom.auth_prefix}{api_key}")
        payload = canonical_to_custom_payload(req, provider)
        return custom.method.upper(), url, headers, params, payload

    async def chat(self, req: CanonicalRequest, provider: ProviderConfig) -> CanonicalResponse:
        """Execute a non-streaming chat completion request."""
        req_copy = req.model_copy(update={"stream": False})
        method, url, headers, params, payload = self._build_request(req_copy, provider)
        client = await self._get_client()

        try:
            resp = await client.request(
                method,
                url,
                headers=headers,
                params=params,
                json=payload,
                timeout=provider.timeout,
            )
        except httpx.HTTPError as exc:
            err_detail = _format_httpx_error(exc, provider.timeout)
            logger.warning("Upstream request to %s (%s) failed: %s", provider.name, url, err_detail)
            raise UpstreamError(
                f"Failed to connect to provider '{provider.name}' at {url}: {err_detail}",
                status_code=502,
                provider=provider.name,
            ) from exc

        if resp.status_code >= 400:
            msg, body = _extract_error_message(resp)
            raise UpstreamError(
                f"Upstream provider '{provider.name}' returned {resp.status_code}: {msg}",
                status_code=resp.status_code,
                provider=provider.name,
                body=body,
            )

        try:
            data = resp.json()
        except Exception:
            data = resp.text

        if provider.protocol in ("openai", "ollama"):
            return openai_response_to_canonical(data, req_copy)
        if provider.protocol == "anthropic":
            return anthropic_response_to_canonical(data, req_copy)
        if provider.protocol == "gemini":
            return gemini_response_to_canonical(data, req_copy)
        return custom_response_to_canonical(data, req_copy, provider)

    async def stream_chat(
        self, req: CanonicalRequest, provider: ProviderConfig
    ) -> AsyncIterator[CanonicalStreamChunk]:
        """Execute a streaming chat completion request, yielding CanonicalStreamChunks."""
        req_copy = req.model_copy(update={"stream": True})
        method, url, headers, params, payload = self._build_request(req_copy, provider)
        client = await self._get_client()

        try:
            stream_ctx = client.stream(
                method,
                url,
                headers=headers,
                params=params,
                json=payload,
                timeout=provider.timeout,
            )
            async with stream_ctx as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    msg, body = _extract_error_message(resp)
                    raise UpstreamError(
                        f"Upstream provider '{provider.name}' returned {resp.status_code}: {msg}",
                        status_code=resp.status_code,
                        provider=provider.name,
                        body=body,
                    )

                content_type = resp.headers.get("content-type", "").lower()

                # If upstream returned plain JSON instead of SSE, decode and emit a single stream chunk
                if "text/event-stream" not in content_type and "application/json" in content_type:
                    raw_bytes = await resp.aread()
                    try:
                        data = json.loads(raw_bytes.decode("utf-8"))
                    except Exception:
                        data = raw_bytes.decode("utf-8", errors="replace")
                    if provider.protocol in ("openai", "ollama"):
                        canonical = openai_response_to_canonical(data, req_copy)
                    elif provider.protocol == "anthropic":
                        canonical = anthropic_response_to_canonical(data, req_copy)
                    elif provider.protocol == "gemini":
                        canonical = gemini_response_to_canonical(data, req_copy)
                    else:
                        canonical = custom_response_to_canonical(data, req_copy, provider)
                    if canonical.content:
                        yield CanonicalStreamChunk(text_delta=canonical.content)
                    yield CanonicalStreamChunk(
                        finish_reason=canonical.finish_reason,
                        usage=canonical.usage,
                    )
                    return

                if "text/event-stream" not in content_type and provider.protocol == "custom":
                    raw_bytes = await resp.aread()
                    try:
                        data = json.loads(raw_bytes.decode("utf-8"))
                    except Exception:
                        data = raw_bytes.decode("utf-8", errors="replace")
                    canonical = custom_response_to_canonical(data, req_copy, provider)
                    if canonical.content:
                        yield CanonicalStreamChunk(text_delta=canonical.content)
                    yield CanonicalStreamChunk(
                        finish_reason=canonical.finish_reason,
                        usage=canonical.usage,
                    )
                    return

                state: dict[str, Any] = {}
                current_event = ""

                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        current_event = ""
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        current_event = line[6:].strip()
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        evt = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if provider.protocol in ("openai", "ollama"):
                        yield openai_sse_chunk_to_canonical(evt)
                    elif provider.protocol == "anthropic":
                        chunk = anthropic_sse_event_to_canonical(current_event, evt, state)
                        if chunk is not None:
                            yield chunk
                    elif provider.protocol == "gemini":
                        yield gemini_sse_chunk_to_canonical(evt, state)
                    else:
                        # Custom SSE: auto-detect OpenAI, Anthropic, or simple delta format
                        if isinstance(evt, dict) and "choices" in evt:
                            yield openai_sse_chunk_to_canonical(evt)
                        elif isinstance(evt, dict) and evt.get("type") in (
                            "message_start",
                            "content_block_start",
                            "content_block_delta",
                            "message_delta",
                        ):
                            chunk = anthropic_sse_event_to_canonical(current_event, evt, state)
                            if chunk is not None:
                                yield chunk
                        elif isinstance(evt, dict):
                            txt = evt.get("text") or evt.get("delta") or evt.get("content") or ""
                            if isinstance(txt, str) and txt:
                                yield CanonicalStreamChunk(text_delta=txt)
        except UpstreamError:
            raise
        except httpx.HTTPError as exc:
            err_detail = _format_httpx_error(exc, provider.timeout)
            logger.warning("Streaming connection to %s (%s) failed: %s", provider.name, url, err_detail)
            raise UpstreamError(
                f"Streaming connection to provider '{provider.name}' ({url}) failed: {err_detail}",
                status_code=502,
                provider=provider.name,
            ) from exc

    async def embeddings(
        self,
        upstream_model: str,
        requested_model: str,
        inp: Any,
        provider: ProviderConfig,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Forward an OpenAI-compatible embeddings request to the upstream provider."""
        api_key = _require_key_if_needed(provider)
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        headers.update(provider.headers)
        if api_key:
            headers.setdefault("Authorization", f"Bearer {api_key}")

        if provider.protocol not in ("openai", "ollama", "custom"):
            raise UpstreamError(
                f"Embeddings are not supported for protocol '{provider.protocol}' (provider '{provider.name}').",
                status_code=400,
                provider=provider.name,
            )

        url = _openai_endpoint(provider, "embeddings")
        payload: dict[str, Any] = {"model": upstream_model, "input": inp}
        if extra:
            for k, v in extra.items():
                if k not in ("model", "input"):
                    payload[k] = v

        client = await self._get_client()
        try:
            resp = await client.post(url, headers=headers, json=payload, timeout=provider.timeout)
        except httpx.HTTPError as exc:
            err_detail = _format_httpx_error(exc)
            raise UpstreamError(
                f"Failed to connect to provider '{provider.name}' embeddings endpoint: {err_detail}",
                status_code=502,
                provider=provider.name,
            ) from exc

        if resp.status_code >= 400:
            msg, body = _extract_error_message(resp)
            raise UpstreamError(
                f"Upstream provider '{provider.name}' returned {resp.status_code}: {msg}",
                status_code=resp.status_code,
                provider=provider.name,
                body=body,
            )

        data = resp.json()
        if isinstance(data, dict):
            data["model"] = requested_model
        return data

    async def list_models(self, provider: ProviderConfig, timeout: float = 6.0) -> list[str]:
        """Discover models from a live provider endpoint, falling back to configured models."""
        discovered: list[str] = []
        client = await self._get_client()

        if provider.enabled and provider.has_credentials():
            api_key = provider.resolve_api_key()
            headers = dict(provider.headers)
            try:
                if provider.protocol == "ollama":
                    resp = await client.get(
                        _join_url(_ollama_root(provider), "api/tags"),
                        headers=headers,
                        timeout=timeout,
                    )
                    if resp.status_code == 200:
                        for item in resp.json().get("models") or []:
                            name = item.get("name") or item.get("model")
                            if name:
                                discovered.append(str(name))
                elif provider.protocol == "openai":
                    if api_key:
                        headers.setdefault("Authorization", f"Bearer {api_key}")
                    resp = await client.get(
                        _openai_endpoint(provider, "models"),
                        headers=headers,
                        timeout=timeout,
                    )
                    if resp.status_code == 200:
                        for item in resp.json().get("data") or []:
                            mid = item.get("id")
                            if mid:
                                discovered.append(str(mid))
                elif provider.protocol == "anthropic":
                    if api_key:
                        headers.setdefault("x-api-key", api_key)
                    headers.setdefault("anthropic-version", ANTHROPIC_VERSION)
                    resp = await client.get(
                        _anthropic_endpoint(provider, "models"),
                        headers=headers,
                        timeout=timeout,
                    )
                    if resp.status_code == 200:
                        for item in resp.json().get("data") or []:
                            mid = item.get("id")
                            if mid:
                                discovered.append(str(mid))
                elif provider.protocol == "gemini":
                    if api_key:
                        headers.setdefault("x-goog-api-key", api_key)
                    resp = await client.get(
                        _join_url(provider.base_url, "models"),
                        headers=headers,
                        timeout=timeout,
                    )
                    if resp.status_code == 200:
                        for item in resp.json().get("models") or []:
                            name = str(item.get("name", ""))
                            if name.startswith("models/"):
                                name = name[len("models/") :]
                            if name:
                                discovered.append(name)
            except Exception:
                pass

        # Merge discovered + configured models preserving order without duplicates
        merged: list[str] = []
        seen: set[str] = set()
        for m in [*discovered, *provider.models]:
            if m and m not in seen:
                seen.add(m)
                merged.append(m)
        return merged

    async def test_provider(
        self, provider: ProviderConfig, model: str | None = None
    ) -> dict[str, Any]:
        """Verify provider reachability and optionally run a tiny prompt check."""
        started = time.perf_counter()
        if not provider.has_credentials():
            return {
                "ok": False,
                "provider": provider.name,
                "error": f"Missing credentials ({provider.auth_source()})",
                "latency_ms": 0.0,
            }

        if model:
            req = CanonicalRequest(
                requested_model=f"{provider.name}:{model}",
                provider_name=provider.name,
                upstream_model=model,
                messages=[{"role": "user", "content": "Reply with OK"}],  # type: ignore[list-item]
                max_tokens=16,
                stream=False,
            )
            try:
                resp = await self.chat(req, provider)
                return {
                    "ok": True,
                    "provider": provider.name,
                    "model": model,
                    "reply": resp.content.strip()[:120],
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }
            except UpstreamError as exc:
                return {
                    "ok": False,
                    "provider": provider.name,
                    "model": model,
                    "error": exc.message,
                    "status_code": exc.status_code,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }

        models = await self.list_models(provider, timeout=8.0)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if models:
            return {
                "ok": True,
                "provider": provider.name,
                "models_found": len(models),
                "sample_models": models[:5],
                "latency_ms": latency_ms,
            }
        return {
            "ok": False,
            "provider": provider.name,
            "error": "Endpoint unreachable or returned no models.",
            "latency_ms": latency_ms,
        }
