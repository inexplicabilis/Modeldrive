"""Model routing, priority group resolution, and `provider:model` parsing."""

from __future__ import annotations

from dataclasses import dataclass

from modeldrive.config import ModeldriveConfig, ModelGroupConfig, ProviderConfig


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
    group_name: str | None = None
    priority: int | None = None

    @property
    def canonical_id(self) -> str:
        return f"{self.provider.name}:{self.upstream_model}"


@dataclass(frozen=True)
class ResolvedTarget:
    """Ordered candidate routes for either a single model or a priority model group."""

    requested_model: str
    routes: tuple[ResolvedRoute, ...]
    group_name: str | None = None
    alias_used: str | None = None
    skipped_errors: tuple[str, ...] = ()

    @property
    def is_group(self) -> bool:
        return self.group_name is not None

    @property
    def primary(self) -> ResolvedRoute:
        return self.routes[0]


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


def find_group(name: str, config: ModeldriveConfig) -> ModelGroupConfig | None:
    """Find a configured model group by exact or case-insensitive name."""
    key = name.strip()
    if not key:
        return None
    if key in config.groups:
        return config.groups[key]
    lower = key.lower()
    for gname, group in config.groups.items():
        if gname.lower() == lower or group.name.lower() == lower:
            return group
    return None


def _resolve_target_internal(
    model_spec: str,
    config: ModeldriveConfig,
    *,
    requested_model: str,
    visited_refs: frozenset[str],
) -> ResolvedTarget:
    raw = (model_spec or "").strip()
    if not raw:
        raise RoutingError("Missing 'model' field. Expected format 'provider:model' (e.g. 'openai:gpt-4o').")

    target = raw
    alias_used: str | None = None
    seen_aliases: set[str] = set()

    # Expand user-defined model aliases (stopping if an alias points to a model group)
    while target in config.aliases and find_group(target, config) is None:
        ref_key = f"alias:{target}"
        if target in seen_aliases or ref_key in visited_refs:
            raise RoutingError(f"Circular model alias detected for '{raw}'.")
        seen_aliases.add(target)
        visited_refs = visited_refs | {ref_key}
        if alias_used is None:
            alias_used = target
        target = config.aliases[target].strip()

    group = find_group(target, config)
    if group is not None:
        group_key = f"group:{group.name.lower()}"
        if group_key in visited_refs:
            raise RoutingError(f"Circular model group reference detected for '{group.name}'.")
        if len(group.models) < 2:
            raise RoutingError(
                f"Model group '{group.name}' must contain at least 2 models.",
                status_code=400,
            )

        next_visited = visited_refs | {group_key}
        candidates: list[ResolvedRoute] = []
        seen_canonical: set[tuple[str, str]] = set()
        skipped_errors: list[str] = []

        for entry in group.ordered_models():
            try:
                member_target = _resolve_target_internal(
                    entry.model,
                    config,
                    requested_model=requested_model,
                    visited_refs=next_visited,
                )
            except RoutingError as exc:
                if "Circular" in str(exc):
                    raise
                skipped_errors.append(f"{entry.model} (priority {entry.priority}): {exc}")
                continue

            for route in member_target.routes:
                dedup_key = (route.provider.name, route.upstream_model)
                if dedup_key in seen_canonical:
                    continue
                seen_canonical.add(dedup_key)
                candidates.append(
                    ResolvedRoute(
                        requested_model=requested_model,
                        provider=route.provider,
                        upstream_model=route.upstream_model,
                        alias_used=alias_used or route.alias_used,
                        group_name=group.name,
                        priority=entry.priority,
                    )
                )
            skipped_errors.extend(member_target.skipped_errors)

        if not candidates:
            detail = "; ".join(skipped_errors) if skipped_errors else "no routable models configured"
            raise RoutingError(
                f"No available models in group '{group.name}': {detail}",
                status_code=503,
            )

        return ResolvedTarget(
            requested_model=requested_model,
            routes=tuple(candidates),
            group_name=group.name,
            alias_used=alias_used,
            skipped_errors=tuple(skipped_errors),
        )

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
            f"'anthropic:claude-sonnet-4-5', 'ollama:llama3.2') or configure a default_provider/alias/group. "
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

    route = ResolvedRoute(
        requested_model=requested_model,
        provider=provider,
        upstream_model=upstream_model,
        alias_used=alias_used,
    )
    return ResolvedTarget(
        requested_model=requested_model,
        routes=(route,),
        group_name=None,
        alias_used=alias_used,
    )


def resolve_target(model_spec: str, config: ModeldriveConfig) -> ResolvedTarget:
    """Resolve a model identifier, alias, or priority model group into ordered candidate routes."""
    raw = (model_spec or "").strip()
    return _resolve_target_internal(
        raw,
        config,
        requested_model=raw,
        visited_refs=frozenset(),
    )


def resolve_model(model_spec: str, config: ModeldriveConfig) -> ResolvedRoute:
    """Resolve `provider:model`, provider aliases, user aliases, or primary route of a model group."""
    return resolve_target(model_spec, config).primary
