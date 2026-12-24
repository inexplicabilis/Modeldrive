"""Configuration models, built-in provider presets, and persistent storage."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ProtocolType = Literal["openai", "anthropic", "gemini", "ollama", "custom"]
ApiMode = Literal["all", "openai", "anthropic", "custom"]


class CustomProtocolConfig(BaseModel):
    """Settings for routing to arbitrary custom JSON HTTP APIs."""

    endpoint_path: str = ""
    method: str = "POST"
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    auth_query_param: str = ""
    request_format: Literal["openai", "anthropic", "simple"] = "openai"
    model_field: str = "model"
    messages_field: str = "messages"
    prompt_field: str = "prompt"
    system_field: str = "system"
    response_text_path: str = ""
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ProviderConfig(BaseModel):
    """Configuration for a single upstream model provider."""

    name: str
    protocol: ProtocolType = "openai"
    base_url: str
    api_key: str = ""
    api_key_env: str = ""
    requires_api_key: bool = True
    enabled: bool = True
    aliases: list[str] = Field(default_factory=list)
    headers: dict[str, str] = Field(default_factory=dict)
    default_model: str = ""
    models: list[str] = Field(default_factory=list)
    timeout: float = 120.0
    description: str = ""
    custom: CustomProtocolConfig = Field(default_factory=CustomProtocolConfig)

    def resolve_api_key(self) -> str:
        """Return explicit API key, falling back to configured environment variable."""
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""

    def has_credentials(self) -> bool:
        """True if this provider can be called (no key needed or key available)."""
        if not self.requires_api_key:
            return True
        return bool(self.resolve_api_key())

    def auth_source(self) -> str:
        """Human-readable label describing where auth comes from."""
        if not self.requires_api_key:
            return "none (local)"
        if self.api_key:
            return "config"
        if self.api_key_env and os.environ.get(self.api_key_env):
            return f"env:{self.api_key_env}"
        if self.api_key_env:
            return f"missing ({self.api_key_env})"
        return "missing"


class ServerConfig(BaseModel):
    """Local server listener and API behavior settings."""

    host: str = "127.0.0.1"
    port: int = 8787
    api_mode: ApiMode = "all"
    api_key: str = ""
    custom_prefix: str = "/api"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    log_level: str = "info"
    request_timeout: float = 180.0


class ModelGroupMember(BaseModel):
    """A single model entry inside a priority-ordered model group."""

    model: str
    priority: int = 0

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model reference in a model group cannot be empty.")
        return cleaned


class ModelGroupConfig(BaseModel):
    """Priority-ordered failover group containing at least two models."""

    name: str
    models: list[ModelGroupMember]
    description: str = ""

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model group name cannot be empty.")
        if ":" in cleaned:
            raise ValueError(
                f"Model group name '{cleaned}' cannot contain ':' (reserved for 'provider:model' syntax)."
            )
        return cleaned

    @field_validator("models")
    @classmethod
    def _validate_models(cls, value: list[ModelGroupMember]) -> list[ModelGroupMember]:
        if len(value) < 2:
            raise ValueError("A model group must contain at least 2 models.")
        seen: set[str] = set()
        for entry in value:
            if entry.model in seen:
                raise ValueError(f"Duplicate model '{entry.model}' in model group.")
            seen.add(entry.model)
        return value

    def ordered_models(self) -> list[ModelGroupMember]:
        """Return group members ordered from highest priority to lowest priority."""
        return sorted(self.models, key=lambda entry: entry.priority, reverse=True)


class ModeldriveConfig(BaseModel):
    """Top-level Modeldrive configuration stored on disk."""

    version: int = 1
    server: ServerConfig = Field(default_factory=ServerConfig)
    default_provider: str = ""
    aliases: dict[str, str] = Field(default_factory=dict)
    groups: dict[str, ModelGroupConfig] = Field(default_factory=dict)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


def builtin_providers() -> dict[str, ProviderConfig]:
    """Return the built-in catalog of supported AI providers."""
    presets = [
        ProviderConfig(
            name="openai",
            protocol="openai",
            base_url="https://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
            requires_api_key=True,
            aliases=["chatgpt", "gpt"],
            default_model="gpt-4o-mini",
            models=[
                "gpt-4o",
                "gpt-4o-mini",
                "gpt-4.1",
                "gpt-4.1-mini",
                "o3-mini",
                "o4-mini",
            ],
            description="OpenAI / ChatGPT API",
        ),
        ProviderConfig(
            name="anthropic",
            protocol="anthropic",
            base_url="https://api.anthropic.com",
            api_key_env="ANTHROPIC_API_KEY",
            requires_api_key=True,
            aliases=["claude"],
            default_model="claude-sonnet-4-5",
            models=[
                "claude-sonnet-4-5",
                "claude-opus-4-1",
                "claude-3-7-sonnet-latest",
                "claude-3-5-haiku-latest",
            ],
            description="Anthropic / Claude API",
        ),
        ProviderConfig(
            name="gemini",
            protocol="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            api_key_env="GEMINI_API_KEY",
            requires_api_key=True,
            aliases=["google"],
            default_model="gemini-2.5-flash",
            models=[
                "gemini-2.5-pro",
                "gemini-2.5-flash",
                "gemini-2.0-flash",
            ],
            description="Google Gemini API",
        ),
        ProviderConfig(
            name="grok",
            protocol="openai",
            base_url="https://api.x.ai/v1",
            api_key_env="XAI_API_KEY",
            requires_api_key=True,
            aliases=["xai"],
            default_model="grok-3-mini",
            models=[
                "grok-3",
                "grok-3-mini",
                "grok-2-latest",
            ],
            description="xAI Grok API",
        ),
        ProviderConfig(
            name="cerebras",
            protocol="openai",
            base_url="https://api.cerebras.ai/v1",
            api_key_env="CEREBRAS_API_KEY",
            requires_api_key=True,
            aliases=[],
            default_model="llama-3.3-70b",
            models=[
                "llama-3.3-70b",
                "llama3.1-8b",
                "qwen-3-32b",
            ],
            description="Cerebras Inference API",
        ),
        ProviderConfig(
            name="nvidia",
            protocol="openai",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key_env="NVIDIA_API_KEY",
            requires_api_key=True,
            aliases=["nim"],
            default_model="meta/llama-3.3-70b-instruct",
            models=[
                "meta/llama-3.3-70b-instruct",
                "meta/llama-3.1-70b-instruct",
                "nvidia/llama-3.1-nemotron-70b-instruct",
                "deepseek-ai/deepseek-r1",
            ],
            description="NVIDIA NIM API",
        ),
        ProviderConfig(
            name="ollama",
            protocol="ollama",
            base_url="http://127.0.0.1:11434",
            api_key_env="",
            requires_api_key=False,
            aliases=[],
            default_model="llama3.2",
            models=[],
            description="Local Ollama server",
        ),
        ProviderConfig(
            name="lmstudio",
            protocol="openai",
            base_url="http://127.0.0.1:1234/v1",
            api_key_env="",
            requires_api_key=False,
            aliases=["lm-studio", "lms"],
            default_model="",
            models=[],
            description="Local LM Studio server",
        ),
        ProviderConfig(
            name="openrouter",
            protocol="openai",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
            requires_api_key=True,
            aliases=["or"],
            default_model="openai/gpt-4o-mini",
            models=[],
            description="OpenRouter aggregator API",
        ),
        ProviderConfig(
            name="groq",
            protocol="openai",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            requires_api_key=True,
            aliases=[],
            default_model="llama-3.3-70b-versatile",
            models=[
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
            ],
            description="Groq Cloud API",
        ),
        ProviderConfig(
            name="deepseek",
            protocol="openai",
            base_url="https://api.deepseek.com/v1",
            api_key_env="DEEPSEEK_API_KEY",
            requires_api_key=True,
            aliases=[],
            default_model="deepseek-chat",
            models=[
                "deepseek-chat",
                "deepseek-reasoner",
            ],
            description="DeepSeek API",
        ),
        ProviderConfig(
            name="mistral",
            protocol="openai",
            base_url="https://api.mistral.ai/v1",
            api_key_env="MISTRAL_API_KEY",
            requires_api_key=True,
            aliases=[],
            default_model="mistral-large-latest",
            models=[
                "mistral-large-latest",
                "mistral-small-latest",
                "codestral-latest",
            ],
            description="Mistral AI API",
        ),
    ]
    return {p.name: p for p in presets}


def get_home_dir() -> Path:
    """Return the Modeldrive state directory (`MODELDRIVE_HOME` or `~/.modeldrive`)."""
    override = os.environ.get("MODELDRIVE_HOME")
    if override:
        path = Path(override).expanduser().resolve()
    else:
        path = (Path.home() / ".modeldrive").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_path() -> Path:
    """Return the path to `config.json`."""
    return get_home_dir() / "config.json"


def get_logs_dir() -> Path:
    """Return the logs directory."""
    logs_dir = get_home_dir() / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def get_server_state_path() -> Path:
    """Return the path to `server.json` tracking the background server PID."""
    return get_home_dir() / "server.json"


def default_config() -> ModeldriveConfig:
    """Create a fresh default configuration containing all built-in providers."""
    return ModeldriveConfig(
        providers=builtin_providers(),
        aliases={},
        groups={},
    )


def load_config(path: Path | None = None) -> ModeldriveConfig:
    """Load configuration from disk, merging missing built-in providers cleanly."""
    cfg_path = path or get_config_path()
    if not cfg_path.exists():
        cfg = default_config()
        return cfg

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = ModeldriveConfig.model_validate(raw)

    # Ensure any newly introduced built-in providers exist unless explicitly omitted?
    # Keep user config authoritative, only populate if providers dict is completely empty.
    if not cfg.providers:
        cfg.providers = builtin_providers()
    return cfg


def save_config(cfg: ModeldriveConfig, path: Path | None = None) -> Path:
    """Atomically write configuration to disk."""
    cfg_path = path or get_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(cfg.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(cfg_path)
    return cfg_path


def ensure_config(path: Path | None = None) -> ModeldriveConfig:
    """Load config, creating the default config file on disk if it does not exist yet."""
    cfg_path = path or get_config_path()
    if not cfg_path.exists():
        cfg = default_config()
        save_config(cfg, cfg_path)
        return cfg
    return load_config(cfg_path)
