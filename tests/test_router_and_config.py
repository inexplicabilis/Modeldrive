"""Tests for configuration persistence and `provider:model` routing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from modeldrive.config import (
    ModelGroupConfig,
    ModelGroupMember,
    default_config,
    load_config,
    save_config,
)
from modeldrive.router import RoutingError, resolve_model, resolve_target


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
    cfg.groups["smart"] = ModelGroupConfig(
        name="smart",
        models=[
            ModelGroupMember(model="openai:gpt-4o", priority=100),
            ModelGroupMember(model="openai:gpt-4o-mini", priority=50),
        ],
        description="Smart primary with smaller fallback",
    )
    cfg.providers["openai"].api_key = "sk-test-123"
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded.server.port == 9999
    assert loaded.aliases["local"] == "ollama:llama3.2"
    assert loaded.providers["openai"].resolve_api_key() == "sk-test-123"
    assert "smart" in loaded.groups
    assert [m.model for m in loaded.groups["smart"].ordered_models()] == [
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
    ]


def test_model_group_validation_and_priority_ordering():
    # Minimum 2 models enforced
    with pytest.raises(ValidationError, match="at least 2 models"):
        ModelGroupConfig(
            name="too-small",
            models=[ModelGroupMember(model="openai:gpt-4o", priority=10)],
        )

    with pytest.raises(ValidationError, match="at least 2 models"):
        ModelGroupConfig(name="empty", models=[])

    # Duplicate models rejected
    with pytest.raises(ValidationError, match="Duplicate model"):
        ModelGroupConfig(
            name="dupes",
            models=[
                ModelGroupMember(model="openai:gpt-4o", priority=100),
                ModelGroupMember(model="openai:gpt-4o", priority=50),
            ],
        )

    # Group name cannot contain ':'
    with pytest.raises(ValidationError, match="cannot contain ':'"):
        ModelGroupConfig(
            name="bad:name",
            models=[
                ModelGroupMember(model="openai:gpt-4o", priority=100),
                ModelGroupMember(model="openai:gpt-4o-mini", priority=50),
            ],
        )

    # Higher priority sorted first; ties preserve insertion order
    group = ModelGroupConfig(
        name="tiered",
        models=[
            ModelGroupMember(model="ollama:llama3.2", priority=10),
            ModelGroupMember(model="anthropic:claude-opus-4-1", priority=100),
            ModelGroupMember(model="openai:gpt-4o", priority=50),
            ModelGroupMember(model="gemini:gemini-2.5-flash", priority=50),
        ],
    )
    assert [m.model for m in group.ordered_models()] == [
        "anthropic:claude-opus-4-1",
        "openai:gpt-4o",
        "gemini:gemini-2.5-flash",
        "ollama:llama3.2",
    ]


def test_resolve_model_group_priority_aliases_and_disabled_skip():
    cfg = default_config()
    cfg.aliases["fast"] = "cerebras:llama-3.3-70b"
    cfg.groups["smart"] = ModelGroupConfig(
        name="smart",
        models=[
            ModelGroupMember(model="fast", priority=10),
            ModelGroupMember(model="claude:claude-opus-4-1", priority=100),
            ModelGroupMember(model="openai:gpt-4o", priority=50),
        ],
    )
    cfg.aliases["default-smart"] = "smart"

    target = resolve_target("default-smart", cfg)
    assert target.is_group is True
    assert target.group_name == "smart"
    assert target.requested_model == "default-smart"
    assert [r.canonical_id for r in target.routes] == [
        "anthropic:claude-opus-4-1",
        "openai:gpt-4o",
        "cerebras:llama-3.3-70b",
    ]
    assert [r.priority for r in target.routes] == [100, 50, 10]

    # resolve_model returns highest priority route
    primary = resolve_model("smart", cfg)
    assert primary.canonical_id == "anthropic:claude-opus-4-1"
    assert primary.group_name == "smart"

    # Disabling highest-priority provider skips it cleanly
    cfg.providers["anthropic"].enabled = False
    target_after_disable = resolve_target("smart", cfg)
    assert [r.canonical_id for r in target_after_disable.routes] == [
        "openai:gpt-4o",
        "cerebras:llama-3.3-70b",
    ]
    assert len(target_after_disable.skipped_errors) == 1

    # Disabling all providers in group raises 503 RoutingError
    cfg.providers["openai"].enabled = False
    cfg.providers["cerebras"].enabled = False
    with pytest.raises(RoutingError, match="No available models in group 'smart'") as exc_info:
        resolve_target("smart", cfg)
    assert exc_info.value.status_code == 503


def test_resolve_circular_model_group():
    cfg = default_config()
    cfg.groups["g1"] = ModelGroupConfig(
        name="g1",
        models=[
            ModelGroupMember(model="g2", priority=100),
            ModelGroupMember(model="openai:gpt-4o-mini", priority=10),
        ],
    )
    cfg.groups["g2"] = ModelGroupConfig(
        name="g2",
        models=[
            ModelGroupMember(model="g1", priority=100),
            ModelGroupMember(model="ollama:llama3.2", priority=10),
        ],
    )
    with pytest.raises(RoutingError, match="Circular model group"):
        resolve_target("g1", cfg)
