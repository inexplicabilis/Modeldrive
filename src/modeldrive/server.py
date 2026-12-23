"""FastAPI local gateway server exposing OpenAI, Anthropic, and custom Modeldrive APIs."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from modeldrive import __version__
from modeldrive.config import ApiMode, ModeldriveConfig, ensure_config, load_config
from modeldrive.models import make_id
from modeldrive.providers import ProviderClient, UpstreamError
from modeldrive.router import RoutingError, resolve_model
from modeldrive.translators import (
    anthropic_messages_to_canonical,
    canonical_stream_to_anthropic_sse,
    canonical_stream_to_custom_sse,
    canonical_stream_to_openai_sse,
    canonical_to_anthropic_response,
    canonical_to_custom_response,
    canonical_to_openai_response,
    custom_chat_to_canonical,
    openai_chat_to_canonical,
)


@dataclass
class ServerRuntime:
    """Mutable runtime state owned by the FastAPI application."""

    config: ModeldriveConfig
    client: ProviderClient
    api_mode: ApiMode
    config_path: Path | None = None
    started_at: float = field(default_factory=time.time)
    request_count: int = 0
    requests_by_provider: dict[str, int] = field(default_factory=dict)

    def record_request(self, provider_name: str) -> None:
        self.request_count += 1
        self.requests_by_provider[provider_name] = (
            self.requests_by_provider.get(provider_name, 0) + 1
        )


def _openai_error(message: str, status_code: int = 400, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "code": status_code,
            }
        },
    )


def _anthropic_error(message: str, status_code: int = 400, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "type": "error",
            "error": {
                "type": err_type,
                "message": message,
            },
        },
    )


def _custom_error(message: str, status_code: int = 400, provider: str = "") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": message,
            "provider": provider,
            "status_code": status_code,
        },
    )


def _check_local_auth(request: Request, config: ModeldriveConfig) -> bool:
    expected = config.server.api_key.strip()
    if not expected:
        return True

    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer ") and auth[7:].strip() == expected:
        return True
    if request.headers.get("x-api-key", "").strip() == expected:
        return True
    if request.query_params.get("key", "").strip() == expected:
        return True
    return False


async def _collect_all_models(
    runtime: ServerRuntime, refresh: bool = False
) -> list[dict[str, Any]]:
    """Collect `provider:model` entries across all enabled providers plus aliases."""
    cfg = runtime.config
    items: list[dict[str, Any]] = []
    now = int(time.time())

    enabled_providers = [p for p in cfg.providers.values() if p.enabled]
    if refresh:
        results = await asyncio.gather(
            *(runtime.client.list_models(p, timeout=5.0) for p in enabled_providers),
            return_exceptions=True,
        )
        provider_models = [
            res if isinstance(res, list) else p.models
            for p, res in zip(enabled_providers, results)
        ]
    else:
        provider_models = [p.models for p in enabled_providers]

    for provider, models in zip(enabled_providers, provider_models):
        for m in models:
            items.append(
                {
                    "id": f"{provider.name}:{m}",
                    "object": "model",
                    "created": now,
                    "owned_by": provider.name,
                    "provider": provider.name,
                    "upstream_model": m,
                    "protocol": provider.protocol,
                }
            )

    for alias_name, target in cfg.aliases.items():
        items.append(
            {
                "id": alias_name,
                "object": "model",
                "created": now,
                "owned_by": "modeldrive-alias",
                "alias_target": target,
            }
        )

    return items


def create_app(
    config: ModeldriveConfig | None = None,
    api_mode: ApiMode | None = None,
    http_client: httpx.AsyncClient | None = None,
    config_path: Path | None = None,
) -> FastAPI:
    """Create and configure the Modeldrive FastAPI application."""
    cfg = config or ensure_config(config_path)
    effective_mode: ApiMode = api_mode or cfg.server.api_mode
    provider_client = ProviderClient(http_client=http_client)
    runtime = ServerRuntime(
        config=cfg,
        client=provider_client,
        api_mode=effective_mode,
        config_path=config_path,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await runtime.client.aclose()

    app = FastAPI(
        title="Modeldrive Local API Gateway",
        version=__version__,
        description="Unified local OpenAI-compatible, Anthropic-compatible, and custom API router using provider:model identifiers.",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    custom_prefix = "/" + cfg.server.custom_prefix.strip("/")
    if custom_prefix == "/":
        custom_prefix = "/api"

    # ------------------------------------------------------------------
    # Core Health & Discovery
    # ------------------------------------------------------------------

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "modeldrive",
            "version": __version__,
            "api_mode": runtime.api_mode,
            "uptime_seconds": round(time.time() - runtime.started_at, 2),
        }

    @app.get("/")
    async def index() -> dict[str, Any]:
        endpoints: dict[str, Any] = {"health": "/health"}
        if runtime.api_mode in ("all", "openai"):
            endpoints["openai"] = {
                "base_url": "/v1",
                "chat_completions": "/v1/chat/completions",
                "completions": "/v1/completions",
                "embeddings": "/v1/embeddings",
                "models": "/v1/models",
            }
        if runtime.api_mode in ("all", "anthropic"):
            endpoints["anthropic"] = {
                "base_url": "/",
                "messages": "/v1/messages",
                "count_tokens": "/v1/messages/count_tokens",
            }
        if runtime.api_mode in ("all", "custom"):
            endpoints["custom"] = {
                "chat": f"{custom_prefix}/chat",
                "models": f"{custom_prefix}/models",
                "providers": f"{custom_prefix}/providers",
                "status": f"{custom_prefix}/status",
                "reload": f"{custom_prefix}/reload",
            }
        return {
            "name": "Modeldrive",
            "version": __version__,
            "model_syntax": "provider:model (e.g. openai:gpt-4o, anthropic:claude-sonnet-4-5, gemini:gemini-2.5-flash, ollama:llama3.2)",
            "api_mode": runtime.api_mode,
            "endpoints": endpoints,
        }

    # ------------------------------------------------------------------
    # OpenAI-Compatible API (`/v1/*`)
    # ------------------------------------------------------------------

    if effective_mode in ("all", "openai"):

        @app.get("/v1/models")
        async def openai_list_models(request: Request, refresh: bool = False):
            if not _check_local_auth(request, runtime.config):
                return _openai_error("Invalid or missing API key.", 401, "authentication_error")
            models = await _collect_all_models(runtime, refresh=refresh)
            return {
                "object": "list",
                "data": [
                    {
                        "id": m["id"],
                        "object": "model",
                        "created": m["created"],
                        "owned_by": m["owned_by"],
                    }
                    for m in models
                ],
            }

        @app.get("/v1/models/{model_id:path}")
        async def openai_get_model(model_id: str, request: Request):
            if not _check_local_auth(request, runtime.config):
                return _openai_error("Invalid or missing API key.", 401, "authentication_error")
            try:
                route = resolve_model(model_id, runtime.config)
            except RoutingError as exc:
                return _openai_error(str(exc), exc.status_code)
            return {
                "id": route.requested_model,
                "object": "model",
                "created": int(time.time()),
                "owned_by": route.provider.name,
            }

        @app.post("/v1/chat/completions")
        async def openai_chat_completions(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _openai_error("Invalid or missing API key.", 401, "authentication_error")
            try:
                body = await request.json()
            except Exception:
                return _openai_error("Request body must be valid JSON.", 400)

            try:
                route = resolve_model(body.get("model", ""), runtime.config)
                canonical_req = openai_chat_to_canonical(body, route)
            except RoutingError as exc:
                return _openai_error(str(exc), exc.status_code)
            except Exception as exc:
                return _openai_error(f"Invalid request payload: {exc}", 400)

            runtime.record_request(route.provider.name)

            if canonical_req.stream:
                try:
                    upstream_stream = runtime.client.stream_chat(canonical_req, route.provider)
                    # Peek/wrap so connection errors before first chunk return proper status
                    first_iter = upstream_stream.__aiter__()
                    try:
                        first_chunk = await first_iter.__anext__()
                    except StopAsyncIteration:
                        first_chunk = None

                    async def _chained():
                        if first_chunk is not None:
                            yield first_chunk
                        async for item in first_iter:
                            yield item

                    sse = canonical_stream_to_openai_sse(
                        _chained(), model=canonical_req.requested_model
                    )
                    return StreamingResponse(
                        sse,
                        media_type="text/event-stream",
                        headers={
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                            "X-Modeldrive-Provider": route.provider.name,
                            "X-Modeldrive-Upstream-Model": route.upstream_model,
                        },
                    )
                except UpstreamError as exc:
                    return _openai_error(exc.message, exc.status_code, "upstream_error")

            try:
                canonical_resp = await runtime.client.chat(canonical_req, route.provider)
            except UpstreamError as exc:
                return _openai_error(exc.message, exc.status_code, "upstream_error")

            return JSONResponse(
                content=canonical_to_openai_response(canonical_resp),
                headers={
                    "X-Modeldrive-Provider": route.provider.name,
                    "X-Modeldrive-Upstream-Model": route.upstream_model,
                },
            )

        @app.post("/v1/completions")
        async def openai_text_completions(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _openai_error("Invalid or missing API key.", 401, "authentication_error")
            try:
                body = await request.json()
            except Exception:
                return _openai_error("Request body must be valid JSON.", 400)

            prompt = body.get("prompt", "")
            if isinstance(prompt, list):
                prompt = "\n".join(str(p) for p in prompt)

            chat_body = {
                "model": body.get("model", ""),
                "messages": [{"role": "user", "content": str(prompt)}],
                "temperature": body.get("temperature"),
                "top_p": body.get("top_p"),
                "max_tokens": body.get("max_tokens"),
                "stop": body.get("stop"),
                "stream": False,
            }
            try:
                route = resolve_model(chat_body["model"], runtime.config)
                canonical_req = openai_chat_to_canonical(chat_body, route)
            except RoutingError as exc:
                return _openai_error(str(exc), exc.status_code)

            runtime.record_request(route.provider.name)
            try:
                canonical_resp = await runtime.client.chat(canonical_req, route.provider)
            except UpstreamError as exc:
                return _openai_error(exc.message, exc.status_code, "upstream_error")

            return {
                "id": make_id("cmpl"),
                "object": "text_completion",
                "created": canonical_resp.created,
                "model": canonical_resp.model,
                "choices": [
                    {
                        "text": canonical_resp.content,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": canonical_resp.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": canonical_resp.usage.prompt_tokens,
                    "completion_tokens": canonical_resp.usage.completion_tokens,
                    "total_tokens": canonical_resp.usage.normalized_total(),
                },
            }

        @app.post("/v1/embeddings")
        async def openai_embeddings(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _openai_error("Invalid or missing API key.", 401, "authentication_error")
            try:
                body = await request.json()
            except Exception:
                return _openai_error("Request body must be valid JSON.", 400)

            try:
                route = resolve_model(body.get("model", ""), runtime.config)
            except RoutingError as exc:
                return _openai_error(str(exc), exc.status_code)

            runtime.record_request(route.provider.name)
            try:
                result = await runtime.client.embeddings(
                    upstream_model=route.upstream_model,
                    requested_model=route.requested_model,
                    inp=body.get("input"),
                    provider=route.provider,
                    extra=body,
                )
            except UpstreamError as exc:
                return _openai_error(exc.message, exc.status_code, "upstream_error")
            return JSONResponse(content=result)

    # ------------------------------------------------------------------
    # Anthropic-Compatible API (`/v1/messages`)
    # ------------------------------------------------------------------

    if effective_mode in ("all", "anthropic"):

        @app.post("/v1/messages")
        async def anthropic_messages(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _anthropic_error("Invalid or missing API key.", 401, "authentication_error")
            try:
                body = await request.json()
            except Exception:
                return _anthropic_error("Request body must be valid JSON.", 400)

            try:
                route = resolve_model(body.get("model", ""), runtime.config)
                canonical_req = anthropic_messages_to_canonical(body, route)
            except RoutingError as exc:
                return _anthropic_error(str(exc), exc.status_code)
            except Exception as exc:
                return _anthropic_error(f"Invalid Anthropic request payload: {exc}", 400)

            runtime.record_request(route.provider.name)

            if canonical_req.stream:
                try:
                    upstream_stream = runtime.client.stream_chat(canonical_req, route.provider)
                    first_iter = upstream_stream.__aiter__()
                    try:
                        first_chunk = await first_iter.__anext__()
                    except StopAsyncIteration:
                        first_chunk = None

                    async def _chained():
                        if first_chunk is not None:
                            yield first_chunk
                        async for item in first_iter:
                            yield item

                    sse = canonical_stream_to_anthropic_sse(
                        _chained(), model=canonical_req.requested_model
                    )
                    return StreamingResponse(
                        sse,
                        media_type="text/event-stream",
                        headers={
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                            "X-Modeldrive-Provider": route.provider.name,
                            "X-Modeldrive-Upstream-Model": route.upstream_model,
                        },
                    )
                except UpstreamError as exc:
                    return _anthropic_error(exc.message, exc.status_code, "api_error")

            try:
                canonical_resp = await runtime.client.chat(canonical_req, route.provider)
            except UpstreamError as exc:
                return _anthropic_error(exc.message, exc.status_code, "api_error")

            return JSONResponse(
                content=canonical_to_anthropic_response(canonical_resp),
                headers={
                    "X-Modeldrive-Provider": route.provider.name,
                    "X-Modeldrive-Upstream-Model": route.upstream_model,
                },
            )

        @app.post("/v1/messages/count_tokens")
        async def anthropic_count_tokens(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _anthropic_error("Invalid or missing API key.", 401, "authentication_error")
            try:
                body = await request.json()
            except Exception:
                return _anthropic_error("Request body must be valid JSON.", 400)

            # Fast character-based approximation (~4 chars per token)
            total_chars = len(str(body.get("system", "")))
            for msg in body.get("messages") or []:
                total_chars += len(str(msg.get("content", "")))
            estimated = max(1, total_chars // 4)
            return {"input_tokens": estimated}

    # ------------------------------------------------------------------
    # Custom / Native Modeldrive API (`/api/*`)
    # ------------------------------------------------------------------

    if effective_mode in ("all", "custom"):

        @app.get(f"{custom_prefix}/status")
        async def custom_status(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _custom_error("Invalid or missing API key.", 401)
            cfg_now = runtime.config
            ready = [
                p.name for p in cfg_now.providers.values() if p.enabled and p.has_credentials()
            ]
            return {
                "status": "ok",
                "version": __version__,
                "api_mode": runtime.api_mode,
                "uptime_seconds": round(time.time() - runtime.started_at, 2),
                "request_count": runtime.request_count,
                "requests_by_provider": runtime.requests_by_provider,
                "providers_total": len(cfg_now.providers),
                "providers_ready": ready,
                "aliases": cfg_now.aliases,
                "default_provider": cfg_now.default_provider,
            }

        @app.get(f"{custom_prefix}/providers")
        async def custom_providers(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _custom_error("Invalid or missing API key.", 401)
            out = []
            for p in runtime.config.providers.values():
                out.append(
                    {
                        "name": p.name,
                        "protocol": p.protocol,
                        "base_url": p.base_url,
                        "enabled": p.enabled,
                        "has_credentials": p.has_credentials(),
                        "auth_source": p.auth_source(),
                        "aliases": p.aliases,
                        "default_model": p.default_model,
                        "models": p.models,
                        "description": p.description,
                    }
                )
            return {"providers": out}

        @app.get(f"{custom_prefix}/models")
        async def custom_models(request: Request, refresh: bool = False):
            if not _check_local_auth(request, runtime.config):
                return _custom_error("Invalid or missing API key.", 401)
            models = await _collect_all_models(runtime, refresh=refresh)
            return {"models": models, "count": len(models)}

        @app.post(f"{custom_prefix}/chat")
        async def custom_chat(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _custom_error("Invalid or missing API key.", 401)
            try:
                body = await request.json()
            except Exception:
                return _custom_error("Request body must be valid JSON.", 400)

            try:
                route = resolve_model(body.get("model", ""), runtime.config)
                canonical_req = custom_chat_to_canonical(body, route)
            except RoutingError as exc:
                return _custom_error(str(exc), exc.status_code)
            except Exception as exc:
                return _custom_error(f"Invalid request payload: {exc}", 400)

            runtime.record_request(route.provider.name)

            if canonical_req.stream:
                try:
                    upstream_stream = runtime.client.stream_chat(canonical_req, route.provider)
                    first_iter = upstream_stream.__aiter__()
                    try:
                        first_chunk = await first_iter.__anext__()
                    except StopAsyncIteration:
                        first_chunk = None

                    async def _chained():
                        if first_chunk is not None:
                            yield first_chunk
                        async for item in first_iter:
                            yield item

                    sse = canonical_stream_to_custom_sse(_chained(), canonical_req)
                    return StreamingResponse(
                        sse,
                        media_type="text/event-stream",
                        headers={
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                            "X-Modeldrive-Provider": route.provider.name,
                        },
                    )
                except UpstreamError as exc:
                    return _custom_error(exc.message, exc.status_code, route.provider.name)

            started = time.perf_counter()
            try:
                canonical_resp = await runtime.client.chat(canonical_req, route.provider)
            except UpstreamError as exc:
                return _custom_error(exc.message, exc.status_code, route.provider.name)

            latency_ms = (time.perf_counter() - started) * 1000
            return JSONResponse(
                content=canonical_to_custom_response(canonical_resp, latency_ms),
                headers={"X-Modeldrive-Provider": route.provider.name},
            )

        @app.post(f"{custom_prefix}/reload")
        async def custom_reload(request: Request):
            if not _check_local_auth(request, runtime.config):
                return _custom_error("Invalid or missing API key.", 401)
            runtime.config = load_config(runtime.config_path)
            return {
                "status": "reloaded",
                "providers": len(runtime.config.providers),
                "aliases": len(runtime.config.aliases),
            }

    return app
