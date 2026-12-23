"""Tests for configuration persistence and `provider:model` routing."""

from __future__ import annotations

import pytest

from modeldrive.config import default_config, load_config, save_config
from modeldrive.router import RoutingError, resolve_model


def test_resolve_canonical_and_provider_aliases():
    cfg = default_config()

    r1 = resolve_model("openai:gpt-4o", cfg)
    assert r1.provider.name == "openai"
    assert r1.upstream_model == "gpt-4o"

    r2 = resolve_model("chatgpt:gpt-4o-mini", cfg)
    assert r2.provider.name == "openai"
    assert r2.upstream_model == "gpt-4o-mini"

    r3 = resolve_model("claude:claude-sonnet-4-5", cfg)
    assert r3.provider.name == "anthropic"
    assert r3.upstream_model == "claude-sonnet-4-5"

    r4 = resolve_model("google:gemini-2.5-flash", cfg)
    assert r4.provider.name == "gemini"
    assert r4.upstream_model == "gemini-2.5-flash"

    r5 = resolve_model("xai:grok-3", cfg)
    assert r5.provider.name == "grok"
    assert r5.upstream_model == "grok-3"

    r6 = resolve_model("nim:meta/llama-3.3-70b-instruct", cfg)
    assert r6.provider.name == "nvidia"
    assert r6.upstream_model == "meta/llama-3.3-70b-instruct"

    r7 = resolve_model("lm-studio:qwen2.5-coder", cfg)
    assert r7.provider.name == "lmstudio"
    assert r7.upstream_model == "qwen2.5-coder"


def test_resolve_ollama_model_with_tag_colon():
    cfg = default_config()
    route = resolve_model("ollama:llama3.2:latest", cfg)
    assert route.provider.name == "ollama"
    assert route.upstream_model == "llama3.2:latest"
    assert route.canonical_id == "ollama:llama3.2:latest"


def test_resolve_user_aliases_and_loop_detection():
    cfg = default_config()
    cfg.aliases["fast"] = "cerebras:llama-3.3-70b"
    cfg.aliases["quick"] = "fast"

    route = resolve_model("quick", cfg)
    assert route.provider.name == "cerebras"
    assert route.upstream_model == "llama-3.3-70b"
    assert route.alias_used == "quick"

    cfg.aliases["loop_a"] = "loop_b"
    cfg.aliases["loop_b"] = "loop_a"
    with pytest.raises(RoutingError, match="Circular"):
        resolve_model("loop_a", cfg)


def test_resolve_default_provider_and_errors():
    cfg = default_config()

    with pytest.raises(RoutingError, match="provider:model"):
        resolve_model("gpt-4o", cfg)

    cfg.default_provider = "openai"
    route = resolve_model("gpt-4o", cfg)
    assert route.provider.name == "openai"
    assert route.upstream_model == "gpt-4o"

    cfg.providers["openai"].enabled = False
    with pytest.raises(RoutingError, match="disabled"):
        resolve_model("openai:gpt-4o", cfg)

    with pytest.raises(RoutingError, match="Unknown provider"):
        resolve_model("nonexistent:model-1", cfg)


def test_config_roundtrip(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg = default_config()
    cfg.server.port = 9999
    cfg.aliases["local"] = "ollama:llama3.2"
    cfg.providers["openai"].api_key = "sk-test-123"
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded.server.port == 9999
    assert loaded.aliases["local"] == "ollama:llama3.2"
    assert loaded.providers["openai"].resolve_api_key() == "sk-test-123"
