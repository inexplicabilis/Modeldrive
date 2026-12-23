"""Model routing and `provider:model` resolution."""

from __future__ import annotations

from dataclasses import dataclass

from modeldrive.config import ModeldriveConfig, ProviderConfig


class RoutingError(ValueError):
    """Raised when a model identifier cannot be routed to an enabled provider."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ResolvedRoute:
    """Resolved routing target for an incoming model identifier."""

    requested_model: str
    provider: ProviderConfig
    upstream_model: str
    alias_used: str | None = None

    @property
    def canonical_id(self) -> str:
        return f"{self.provider.name}:{self.upstream_model}"


def find_provider(name_or_alias: str, config: ModeldriveConfig) -> ProviderConfig | None:
    """Find a provider by canonical name or case-insensitive provider alias."""
    key = name_or_alias.strip().lower()
    if not key:
        return None

    for pname, provider in config.providers.items():
        if pname.lower() == key or provider.name.lower() == key:
            return provider

    for provider in config.providers.values():
        for alias in provider.aliases:
            if alias.lower() == key:
                return provider

    return None


def resolve_model(model_spec: str, config: ModeldriveConfig) -> ResolvedRoute:
    """Resolve `provider:model`, provider aliases, and user-defined model aliases."""
    raw = (model_spec or "").strip()
    if not raw:
        raise RoutingError("Missing 'model' field. Expected format 'provider:model' (e.g. 'openai:gpt-4o').")

    target = raw
    alias_used: str | None = None
    visited: set[str] = set()

    # Expand user-defined model aliases (with loop guard)
    while target in config.aliases:
        if target in visited:
            raise RoutingError(f"Circular model alias detected for '{raw}'.")
        visited.add(target)
        if alias_used is None:
            alias_used = target
        target = config.aliases[target].strip()

    if ":" in target:
        provider_key, upstream_model = target.split(":", 1)
        provider_key = provider_key.strip()
        upstream_model = upstream_model.strip()
    elif config.default_provider:
        provider_key = config.default_provider.strip()
        upstream_model = target
    else:
        available = ", ".join(sorted(config.providers.keys()))
        raise RoutingError(
            f"Invalid model '{raw}'. Use 'provider:model' format (for example 'openai:gpt-4o', "
            f"'anthropic:claude-sonnet-4-5', 'ollama:llama3.2') or configure a default_provider/alias. "
            f"Available providers: {available}"
        )

    provider = find_provider(provider_key, config)
    if provider is None:
        available = ", ".join(sorted(config.providers.keys()))
        raise RoutingError(
            f"Unknown provider '{provider_key}' in model '{raw}'. Available providers: {available}",
            status_code=404,
        )

    if not provider.enabled:
        raise RoutingError(
            f"Provider '{provider.name}' is disabled. Enable it with `modeldrive provider enable {provider.name}`.",
            status_code=403,
        )

    if not upstream_model:
        if provider.default_model:
            upstream_model = provider.default_model
        else:
            raise RoutingError(
                f"No model specified for provider '{provider.name}' in '{raw}', and no default_model is configured."
            )

    return ResolvedRoute(
        requested_model=raw,
        provider=provider,
        upstream_model=upstream_model,
        alias_used=alias_used,
    )
