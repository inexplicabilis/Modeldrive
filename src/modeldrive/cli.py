"""Modeldrive CLI built with Typer and Rich."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Annotated, Optional

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pydantic import ValidationError

from modeldrive import __version__
from modeldrive.config import (
    ApiMode,
    CustomProtocolConfig,
    ModelGroupConfig,
    ModelGroupMember,
    ProviderConfig,
    builtin_providers,
    default_config,
    ensure_config,
    get_config_path,
    save_config,
)
from modeldrive.daemon import (
    DaemonError,
    get_log_path,
    get_server_status,
    load_server_state,
    notify_reload_if_running,
    read_log_tail,
    start_background_server,
    stop_background_server,
)
from modeldrive.providers import ProviderClient
from modeldrive.router import RoutingError, find_group, find_provider, resolve_model
from modeldrive.server import create_app

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="modeldrive",
    help="Modeldrive: Local OpenAI-compatible, Anthropic-compatible, and custom API router using provider:model syntax.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

provider_app = typer.Typer(help="Manage upstream AI providers (OpenAI, Anthropic, Gemini, Grok, Ollama, custom, ...).")
alias_app = typer.Typer(help="Manage short aliases for provider:model identifiers.")
group_app = typer.Typer(help="Manage priority-ordered model groups with automatic failover (min 2 models).")
config_app = typer.Typer(help="Inspect and modify Modeldrive configuration.")

app.add_typer(provider_app, name="provider")
app.add_typer(alias_app, name="alias")
app.add_typer(group_app, name="group")
app.add_typer(config_app, name="config")


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"modeldrive {__version__}")
        raise typer.Exit()


@app.callback()
def _root_callback(
    version: Annotated[
        Optional[bool],
        typer.Option("--version", "-V", callback=_version_callback, is_eager=True, help="Show version and exit."),
    ] = None,
) -> None:
    """Modeldrive local multi-provider AI gateway."""


def _print_endpoints_panel(base_url: str, api_mode: str, custom_prefix: str = "/api", pid: int | None = None) -> None:
    prefix = "/" + custom_prefix.strip("/")
    if prefix == "/":
        prefix = "/api"
    lines = [f"[bold]Base URL:[/bold]      [cyan]{base_url}[/cyan]"]
    if pid is not None:
        lines.append(f"[bold]Background PID:[/bold] [green]{pid}[/green]")
    lines.append(f"[bold]API Mode:[/bold]      {api_mode}")
    lines.append("")
    if api_mode in ("all", "openai"):
        lines.append(f"[bold]OpenAI API:[/bold]    {base_url}/v1  (chat/completions, completions, embeddings, models)")
    if api_mode in ("all", "anthropic"):
        lines.append(f"[bold]Anthropic API:[/bold] {base_url}     (/v1/messages, /v1/messages/count_tokens)")
    if api_mode in ("all", "custom"):
        lines.append(f"[bold]Custom API:[/bold]    {base_url}{prefix}  (/chat, /models, /providers, /groups, /status, /reload)")
    lines.append("")
    lines.append("[dim]Model format: provider:model  (e.g. openai:gpt-4o, claude:claude-sonnet-4-5, gemini:gemini-2.5-flash, ollama:llama3.2)[/dim]")
    console.print(Panel("\n".join(lines), title="Modeldrive Gateway", border_style="cyan"))


# ---------------------------------------------------------------------------
# Server Lifecycle Commands
# ---------------------------------------------------------------------------


@app.command("start")
def cmd_start(
    host: Annotated[Optional[str], typer.Option("--host", "-H", help="Host interface to bind.")] = None,
    port: Annotated[Optional[int], typer.Option("--port", "-p", help="Port to listen on.")] = None,
    api_mode: Annotated[
        Optional[str],
        typer.Option("--api-mode", "-m", help="API surface to expose: all, openai, anthropic, or custom."),
    ] = None,
    foreground: Annotated[
        bool,
        typer.Option("--foreground", "-f", help="Run in the foreground instead of detaching in the background."),
    ] = False,
    api_key: Annotated[
        Optional[str],
        typer.Option("--api-key", help="Optional local API key required by clients (saved to config if given)."),
    ] = None,
) -> None:
    """Start the Modeldrive local API server (runs in the background by default)."""
    cfg = ensure_config()
    eff_mode = (api_mode or cfg.server.api_mode).lower()
    if eff_mode not in ("all", "openai", "anthropic", "custom"):
        err_console.print("[red]Invalid --api-mode. Choose from: all, openai, anthropic, custom.[/red]")
        raise typer.Exit(1)

    changed = False
    if host is not None and host != cfg.server.host:
        cfg.server.host = host
        changed = True
    if port is not None and port != cfg.server.port:
        cfg.server.port = port
        changed = True
    if api_mode is not None and eff_mode != cfg.server.api_mode:
        cfg.server.api_mode = eff_mode  # type: ignore[assignment]
        changed = True
    if api_key is not None:
        cfg.server.api_key = api_key
        changed = True
    if changed:
        save_config(cfg)

    eff_host = cfg.server.host
    eff_port = cfg.server.port

    if foreground:
        connect_host = "127.0.0.1" if eff_host in ("0.0.0.0", "::", "") else eff_host
        _print_endpoints_panel(
            f"http://{connect_host}:{eff_port}",
            eff_mode,
            cfg.server.custom_prefix,
        )
        console.print("[dim]Running in foreground. Press Ctrl+C to stop.[/dim]")
        fastapi_app = create_app(config=cfg, api_mode=eff_mode)  # type: ignore[arg-type]
        uvicorn.run(fastapi_app, host=eff_host, port=eff_port, log_level=cfg.server.log_level)
        return

    try:
        state = start_background_server(
            host=eff_host,
            port=eff_port,
            api_mode=eff_mode,  # type: ignore[arg-type]
        )
    except DaemonError as exc:
        err_console.print(f"[red]Failed to start Modeldrive:[/red] {exc}")
        raise typer.Exit(1)

    console.print("[green]Modeldrive started in the background.[/green]")
    _print_endpoints_panel(state.base_url, state.api_mode, cfg.server.custom_prefix, pid=state.pid)
    console.print(f"[dim]Logs: {state.log_file}[/dim]")


@app.command("stop")
def cmd_stop() -> None:
    """Stop the background Modeldrive server."""
    try:
        was_running, prev = stop_background_server()
    except DaemonError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)

    if was_running and prev is not None:
        console.print(f"[green]Stopped Modeldrive server[/green] (PID {prev.pid}, was at {prev.base_url}).")
    else:
        console.print("[yellow]Modeldrive server is not running.[/yellow]")


@app.command("restart")
def cmd_restart(
    host: Annotated[Optional[str], typer.Option("--host", "-H", help="Override bind host.")] = None,
    port: Annotated[Optional[int], typer.Option("--port", "-p", help="Override bind port.")] = None,
    api_mode: Annotated[Optional[str], typer.Option("--api-mode", "-m", help="Override API mode.")] = None,
) -> None:
    """Restart the background Modeldrive server."""
    try:
        stop_background_server()
    except DaemonError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)

    cfg = ensure_config()
    eff_mode = (api_mode or cfg.server.api_mode).lower()
    if eff_mode not in ("all", "openai", "anthropic", "custom"):
        err_console.print("[red]Invalid --api-mode. Choose from: all, openai, anthropic, custom.[/red]")
        raise typer.Exit(1)

    try:
        state = start_background_server(
            host=host or cfg.server.host,
            port=port if port is not None else cfg.server.port,
            api_mode=eff_mode,  # type: ignore[arg-type]
        )
    except DaemonError as exc:
        err_console.print(f"[red]Restart failed:[/red] {exc}")
        raise typer.Exit(1)

    console.print("[green]Modeldrive restarted in the background.[/green]")
    _print_endpoints_panel(state.base_url, state.api_mode, cfg.server.custom_prefix, pid=state.pid)


@app.command("status")
def cmd_status(
    as_json: Annotated[bool, typer.Option("--json", help="Print status as JSON.")] = False,
) -> None:
    """Show the status of the background Modeldrive server."""
    status = get_server_status()
    if as_json:
        console.print_json(json.dumps(status))
        return

    cfg = ensure_config()
    if not status.get("running"):
        console.print(
            Panel(
                f"[yellow]Status: stopped[/yellow]\n"
                f"Configured address: http://{status['configured_host']}:{status['configured_port']}\n"
                f"Start with: [bold cyan]modeldrive start[/bold cyan]",
                title="Modeldrive Status",
                border_style="yellow",
            )
        )
        return

    healthy_txt = "[green]healthy[/green]" if status.get("healthy") else "[red]unresponsive[/red]"
    stats = status.get("stats") or {}
    req_count = stats.get("request_count", 0)
    ready_providers = ", ".join(stats.get("providers_ready", [])) or "(none with keys set yet)"
    lines = [
        f"[bold]Status:[/bold]          [green]running[/green] ({healthy_txt})",
        f"[bold]PID:[/bold]             {status['pid']}",
        f"[bold]Base URL:[/bold]        [cyan]{status['base_url']}[/cyan]",
        f"[bold]API Mode:[/bold]        {status['api_mode']}",
        f"[bold]Uptime:[/bold]          {status['uptime_seconds']}s",
        f"[bold]Requests Served:[/bold] {req_count}",
        f"[bold]Ready Providers:[/bold] {ready_providers}",
        f"[bold]Config File:[/bold]     {get_config_path()}",
        f"[bold]Log File:[/bold]        {status['log_file']}",
    ]
    console.print(Panel("\n".join(lines), title="Modeldrive Status", border_style="green"))
    _print_endpoints_panel(status["base_url"], status["api_mode"], cfg.server.custom_prefix)


@app.command("logs")
def cmd_logs(
    lines: Annotated[int, typer.Option("--lines", "-n", help="Number of recent log lines to show.")] = 50,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Stream new log lines continuously.")] = False,
) -> None:
    """View background server logs."""
    log_path = get_log_path()
    if not log_path.exists():
        console.print(f"[yellow]No log file yet at {log_path}. Start the server with `modeldrive start`.[/yellow]")
        return

    tail = read_log_tail(lines=lines, log_path=log_path)
    if tail:
        console.print(tail, markup=False)

    if not follow:
        return

    console.print("[dim]--- Following logs (Ctrl+C to stop) ---[/dim]")
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(0, 2)
            while True:
                line = fh.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                else:
                    time.sleep(0.25)
    except KeyboardInterrupt:
        return


@app.command("_serve", hidden=True)
def cmd_internal_serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8787, "--port"),
    api_mode: str = typer.Option("all", "--api-mode"),
) -> None:
    """Internal entrypoint invoked by the background daemon launcher."""
    cfg = ensure_config()
    fastapi_app = create_app(config=cfg, api_mode=api_mode)  # type: ignore[arg-type]
    uvicorn.run(fastapi_app, host=host, port=port, log_level=cfg.server.log_level)


# ---------------------------------------------------------------------------
# Init & Env Helpers
# ---------------------------------------------------------------------------


@app.command("init")
def cmd_init(
    defaults: Annotated[bool, typer.Option("--defaults", "-y", help="Create default config without prompts.")] = False,
) -> None:
    """Initialize Modeldrive configuration interactively or with defaults."""
    cfg = ensure_config()
    if defaults:
        save_config(cfg)
        console.print(f"[green]Initialized Modeldrive config at {get_config_path()}[/green]")
        return

    console.print("[bold cyan]Modeldrive Setup Wizard[/bold cyan]")
    host = typer.prompt("Bind host", default=cfg.server.host)
    port = typer.prompt("Bind port", default=cfg.server.port, type=int)
    api_mode = typer.prompt(
        "API mode (all / openai / anthropic / custom)",
        default=cfg.server.api_mode,
    ).strip().lower()
    if api_mode not in ("all", "openai", "anthropic", "custom"):
        api_mode = "all"

    cfg.server.host = host
    cfg.server.port = port
    cfg.server.api_mode = api_mode  # type: ignore[assignment]

    console.print("\n[dim]Optional: enter API keys now, or press Enter to skip (env vars like OPENAI_API_KEY also work automatically).[/dim]")
    for pname in ("openai", "anthropic", "gemini", "grok", "cerebras", "nvidia"):
        prov = cfg.providers.get(pname)
        if not prov:
            continue
        status = prov.auth_source()
        key = typer.prompt(
            f"  {pname} API key [{status}]",
            default="",
            show_default=False,
            hide_input=True,
        ).strip()
        if key:
            prov.api_key = key

    save_config(cfg)
    notify_reload_if_running(cfg)
    console.print(f"\n[green]Saved configuration to {get_config_path()}[/green]")
    console.print("Next: run [bold cyan]modeldrive start[/bold cyan] to launch the local gateway in the background.")


@app.command("env")
def cmd_env(
    shell: Annotated[
        str,
        typer.Option("--shell", "-s", help="Shell syntax: powershell, bash, or cmd."),
    ] = "powershell" if sys.platform == "win32" else "bash",
) -> None:
    """Print environment variables to point OpenAI/Anthropic SDKs and tools at Modeldrive."""
    cfg = ensure_config()
    state = load_server_state()
    base = state.base_url if state else f"http://{cfg.server.host}:{cfg.server.port}"
    key = cfg.server.api_key or "sk-modeldrive"

    pairs = [
        ("OPENAI_BASE_URL", f"{base}/v1"),
        ("OPENAI_API_KEY", key),
        ("ANTHROPIC_BASE_URL", base),
        ("ANTHROPIC_API_KEY", key),
        ("MODELDRIVE_BASE_URL", base),
    ]

    sh = shell.lower()
    for k, v in pairs:
        if sh in ("powershell", "pwsh", "ps"):
            console.print(f'$env:{k}="{v}"')
        elif sh == "cmd":
            console.print(f"set {k}={v}")
        else:
            console.print(f'export {k}="{v}"')


# ---------------------------------------------------------------------------
# Provider Management
# ---------------------------------------------------------------------------


@provider_app.command("list")
def cmd_provider_list() -> None:
    """List all configured built-in and custom providers."""
    cfg = ensure_config()
    table = Table(title="Modeldrive Providers", show_lines=False)
    table.add_column("Provider", style="bold cyan")
    table.add_column("Aliases", style="dim")
    table.add_column("Protocol")
    table.add_column("Base URL")
    table.add_column("Auth")
    table.add_column("State")

    for name, p in sorted(cfg.providers.items()):
        auth = p.auth_source()
        if p.has_credentials():
            auth_str = f"[green]{auth}[/green]"
        else:
            auth_str = f"[yellow]{auth}[/yellow]"
        state_str = "[green]enabled[/green]" if p.enabled else "[red]disabled[/red]"
        table.add_row(
            name,
            ", ".join(p.aliases),
            p.protocol,
            p.base_url,
            auth_str,
            state_str,
        )

    console.print(table)


@provider_app.command("show")
def cmd_provider_show(name: str) -> None:
    """Show detailed configuration for a provider."""
    cfg = ensure_config()
    prov = find_provider(name, cfg)
    if prov is None:
        err_console.print(f"[red]Unknown provider '{name}'.[/red]")
        raise typer.Exit(1)

    dumped = prov.model_dump(mode="json")
    if dumped.get("api_key"):
        dumped["api_key"] = "***configured***"
    console.print_json(json.dumps(dumped))


@provider_app.command("add")
def cmd_provider_add(
    name: Annotated[str, typer.Argument(help="Provider identifier used in `provider:model`.")],
    base_url: Annotated[str, typer.Option("--base-url", "-u", help="Upstream API base URL.")],
    protocol: Annotated[
        str,
        typer.Option("--protocol", "-p", help="Protocol: openai, anthropic, gemini, ollama, or custom."),
    ] = "openai",
    api_key: Annotated[str, typer.Option("--api-key", "-k", help="Static API key to store in config.")] = "",
    api_key_env: Annotated[str, typer.Option("--api-key-env", help="Environment variable holding the API key.")] = "",
    no_key: Annotated[bool, typer.Option("--no-key", help="Mark provider as requiring no API key (e.g. local servers).")] = False,
    alias: Annotated[Optional[list[str]], typer.Option("--alias", "-a", help="Optional provider alias (repeatable).")] = None,
    header: Annotated[Optional[list[str]], typer.Option("--header", "-H", help="Extra HTTP header as Key=Value (repeatable).")] = None,
    default_model: Annotated[str, typer.Option("--default-model", help="Fallback model if only `provider:` is sent.")] = "",
    model: Annotated[Optional[list[str]], typer.Option("--model", help="Known model ID to register (repeatable).")] = None,
    description: Annotated[str, typer.Option("--description", "-d", help="Human-readable description.")] = "",
    custom_endpoint: Annotated[str, typer.Option("--custom-endpoint", help="Path appended to base_url for custom protocol.")] = "",
    custom_format: Annotated[str, typer.Option("--custom-format", help="Custom payload format: openai, anthropic, or simple.")] = "openai",
    custom_response_path: Annotated[str, typer.Option("--custom-response-path", help="Dot-path to response text for custom protocol (e.g. choices.0.text).")] = "",
    custom_auth_header: Annotated[str, typer.Option("--custom-auth-header", help="Auth header name for custom protocol.")] = "Authorization",
    custom_auth_prefix: Annotated[str, typer.Option("--custom-auth-prefix", help="Auth header value prefix for custom protocol.")] = "Bearer ",
) -> None:
    """Add or update a custom or built-in provider."""
    proto = protocol.lower()
    if proto not in ("openai", "anthropic", "gemini", "ollama", "custom"):
        err_console.print("[red]Invalid --protocol. Choose from: openai, anthropic, gemini, ollama, custom.[/red]")
        raise typer.Exit(1)

    cformat = custom_format.lower()
    if cformat not in ("openai", "anthropic", "simple"):
        err_console.print("[red]Invalid --custom-format. Choose from: openai, anthropic, simple.[/red]")
        raise typer.Exit(1)

    headers_dict: dict[str, str] = {}
    for h in header or []:
        if "=" not in h:
            err_console.print(f"[red]Invalid header '{h}'. Use Key=Value format.[/red]")
            raise typer.Exit(1)
        k, v = h.split("=", 1)
        headers_dict[k.strip()] = v.strip()

    cfg = ensure_config()
    key_name = name.strip().lower()
    prov = ProviderConfig(
        name=key_name,
        protocol=proto,  # type: ignore[arg-type]
        base_url=base_url.strip(),
        api_key=api_key,
        api_key_env=api_key_env,
        requires_api_key=not no_key and bool(api_key or api_key_env or proto != "ollama"),
        enabled=True,
        aliases=[a.strip().lower() for a in (alias or []) if a.strip()],
        headers=headers_dict,
        default_model=default_model.strip(),
        models=[m.strip() for m in (model or []) if m.strip()],
        description=description.strip() or f"Custom {proto} provider",
        custom=CustomProtocolConfig(
            endpoint_path=custom_endpoint.strip(),
            request_format=cformat,  # type: ignore[arg-type]
            response_text_path=custom_response_path.strip(),
            auth_header=custom_auth_header,
            auth_prefix=custom_auth_prefix,
        ),
    )

    cfg.providers[key_name] = prov
    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    suffix = " (reloaded running server)" if reloaded else ""
    console.print(f"[green]Saved provider '{key_name}' ({proto} -> {prov.base_url}){suffix}.[/green]")


@provider_app.command("set-key")
def cmd_provider_set_key(
    name: Annotated[str, typer.Argument(help="Provider name or alias (e.g. openai, claude, gemini, grok).")],
    api_key: Annotated[Optional[str], typer.Argument(help="API key (omit to prompt securely).")] = None,
) -> None:
    """Set or update the API key for a provider."""
    cfg = ensure_config()
    prov = find_provider(name, cfg)
    if prov is None:
        err_console.print(f"[red]Unknown provider '{name}'. Run `modeldrive provider list` to see available providers.[/red]")
        raise typer.Exit(1)

    key = api_key if api_key is not None else typer.prompt(f"API key for {prov.name}", hide_input=True)
    prov.api_key = key.strip()
    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    suffix = " (reloaded running server)" if reloaded else ""
    console.print(f"[green]Updated API key for provider '{prov.name}'{suffix}.[/green]")


@provider_app.command("set-timeout")
def cmd_provider_set_timeout(
    name: Annotated[str, typer.Argument(help="Provider name or alias.")],
    seconds: Annotated[float, typer.Argument(help="Request read timeout in seconds (e.g. 300).")],
) -> None:
    """Update the upstream request timeout for a provider."""
    cfg = ensure_config()
    prov = find_provider(name, cfg)
    if prov is None:
        err_console.print(f"[red]Unknown provider '{name}'.[/red]")
        raise typer.Exit(1)
    if seconds <= 0:
        err_console.print("[red]Timeout must be greater than 0.[/red]")
        raise typer.Exit(1)
    prov.timeout = float(seconds)
    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    suffix = " (reloaded running server)" if reloaded else ""
    console.print(f"[green]Set timeout for '{prov.name}' to {prov.timeout:g}s{suffix}.[/green]")


@provider_app.command("enable")
def cmd_provider_enable(name: str) -> None:
    """Enable a provider."""
    cfg = ensure_config()
    prov = find_provider(name, cfg)
    if prov is None:
        err_console.print(f"[red]Unknown provider '{name}'.[/red]")
        raise typer.Exit(1)
    prov.enabled = True
    save_config(cfg)
    notify_reload_if_running(cfg)
    console.print(f"[green]Enabled provider '{prov.name}'.[/green]")


@provider_app.command("disable")
def cmd_provider_disable(name: str) -> None:
    """Disable a provider."""
    cfg = ensure_config()
    prov = find_provider(name, cfg)
    if prov is None:
        err_console.print(f"[red]Unknown provider '{name}'.[/red]")
        raise typer.Exit(1)
    prov.enabled = False
    save_config(cfg)
    notify_reload_if_running(cfg)
    console.print(f"[yellow]Disabled provider '{prov.name}'.[/yellow]")


@provider_app.command("remove")
def cmd_provider_remove(name: str) -> None:
    """Remove a provider from configuration."""
    cfg = ensure_config()
    prov = find_provider(name, cfg)
    if prov is None:
        err_console.print(f"[red]Unknown provider '{name}'.[/red]")
        raise typer.Exit(1)
    cfg.providers.pop(prov.name, None)
    save_config(cfg)
    notify_reload_if_running(cfg)
    console.print(f"[green]Removed provider '{prov.name}'.[/green]")


@provider_app.command("test")
def cmd_provider_test(
    name: Annotated[str, typer.Argument(help="Provider name or alias to test.")],
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="Optional model ID to send a live test prompt.")] = None,
) -> None:
    """Test connectivity and authentication for a provider."""
    cfg = ensure_config()
    prov = find_provider(name, cfg)
    if prov is None:
        err_console.print(f"[red]Unknown provider '{name}'.[/red]")
        raise typer.Exit(1)

    async def _run():
        client = ProviderClient()
        try:
            return await client.test_provider(prov, model=model)
        finally:
            await client.aclose()

    result = asyncio.run(_run())
    if result.get("ok"):
        console.print(f"[green]OK[/green] Provider '{prov.name}' responded in {result['latency_ms']}ms.")
        if "reply" in result:
            console.print(f"  Model: {result['model']}\n  Reply: {result['reply']}")
        elif "models_found" in result:
            console.print(f"  Models discovered: {result['models_found']} (sample: {', '.join(result['sample_models'])})")
    else:
        err_console.print(f"[red]FAILED[/red] Provider '{prov.name}': {result.get('error')}")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# Model Listing & Aliases
# ---------------------------------------------------------------------------


@app.command("models")
def cmd_models(
    provider: Annotated[Optional[str], typer.Option("--provider", "-p", help="Filter by a single provider.")] = None,
    refresh: Annotated[bool, typer.Option("--refresh", "-r", help="Query live upstream endpoints (Ollama, LM Studio, OpenAI, etc.) for available models.")] = False,
) -> None:
    """List available models in `provider:model` syntax."""
    cfg = ensure_config()
    if provider:
        prov = find_provider(provider, cfg)
        if prov is None:
            err_console.print(f"[red]Unknown provider '{provider}'.[/red]")
            raise typer.Exit(1)
        targets = [prov]
    else:
        targets = [p for p in sorted(cfg.providers.values(), key=lambda x: x.name) if p.enabled]

    async def _gather():
        client = ProviderClient()
        try:
            if refresh:
                results = await asyncio.gather(
                    *(client.list_models(p, timeout=6.0) for p in targets),
                    return_exceptions=True,
                )
                return [
                    res if isinstance(res, list) else p.models
                    for p, res in zip(targets, results)
                ]
            return [p.models for p in targets]
        finally:
            await client.aclose()

    model_lists = asyncio.run(_gather())

    table = Table(title="Available Models (provider:model)")
    table.add_column("Model ID", style="bold cyan")
    table.add_column("Provider")
    table.add_column("Protocol")
    table.add_column("Auth Ready")

    count = 0
    for prov, models in zip(targets, model_lists):
        ready = "[green]yes[/green]" if prov.has_credentials() else "[yellow]no[/yellow]"
        for m in models:
            table.add_row(f"{prov.name}:{m}", prov.name, prov.protocol, ready)
            count += 1

    if cfg.aliases and not provider:
        for alias_name, target in sorted(cfg.aliases.items()):
            table.add_row(f"{alias_name} -> {target}", "alias", "-", "[green]yes[/green]")
            count += 1

    if cfg.groups and not provider:
        for group_name, group in sorted(cfg.groups.items()):
            ordered = group.ordered_models()
            chain = " > ".join(f"{e.model}(p={e.priority})" for e in ordered)
            any_ready = False
            for e in ordered:
                try:
                    r = resolve_model(e.model, cfg)
                    if r.provider.has_credentials():
                        any_ready = True
                        break
                except RoutingError:
                    continue
            ready_str = "[green]yes[/green]" if any_ready else "[yellow]no[/yellow]"
            table.add_row(f"{group_name} [{chain}]", "group", "failover", ready_str)
            count += 1

    console.print(table)
    if count == 0:
        console.print("[dim]Tip: run `modeldrive models --refresh` to discover models from local Ollama/LM Studio or configured cloud APIs.[/dim]")


@alias_app.command("list")
def cmd_alias_list() -> None:
    """List configured model aliases."""
    cfg = ensure_config()
    if not cfg.aliases:
        console.print("[dim]No aliases configured. Add one with `modeldrive alias set fast cerebras:llama-3.3-70b`.[/dim]")
        return
    table = Table(title="Model Aliases")
    table.add_column("Alias", style="bold cyan")
    table.add_column("Target (provider:model)")
    for k, v in sorted(cfg.aliases.items()):
        table.add_row(k, v)
    console.print(table)


@alias_app.command("set")
def cmd_alias_set(
    alias: Annotated[str, typer.Argument(help="Short alias name (e.g. fast, smart, local).")],
    target: Annotated[str, typer.Argument(help="Target model in `provider:model` format (or a model group).")],
) -> None:
    """Create or update a short model alias."""
    cfg = ensure_config()
    name = alias.strip()
    if find_group(name, cfg) is not None:
        err_console.print(
            f"[red]Cannot create alias '{name}': a model group with that name already exists.[/red]"
        )
        raise typer.Exit(1)
    cfg.aliases[name] = target.strip()
    save_config(cfg)
    notify_reload_if_running(cfg)
    console.print(f"[green]Alias '{name}' -> '{target.strip()}' saved.[/green]")


@alias_app.command("remove")
def cmd_alias_remove(alias: str) -> None:
    """Delete a model alias."""
    cfg = ensure_config()
    if alias not in cfg.aliases:
        err_console.print(f"[red]Alias '{alias}' not found.[/red]")
        raise typer.Exit(1)
    cfg.aliases.pop(alias)
    save_config(cfg)
    notify_reload_if_running(cfg)
    console.print(f"[green]Removed alias '{alias}'.[/green]")


# ---------------------------------------------------------------------------
# Priority Model Groups
# ---------------------------------------------------------------------------


def _print_group_table(group: ModelGroupConfig, cfg) -> None:
    table = Table(title=f"Model Group: {group.name}")
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Priority", justify="right", style="bold magenta")
    table.add_column("Model", style="bold cyan")
    table.add_column("Provider")
    table.add_column("Status")

    for idx, entry in enumerate(group.ordered_models(), start=1):
        try:
            route = resolve_model(entry.model, cfg)
            prov_name = route.provider.name
            if route.provider.has_credentials():
                status = "[green]ready[/green]"
            else:
                status = f"[yellow]missing auth ({route.provider.auth_source()})[/yellow]"
        except RoutingError as exc:
            prov_name = "-"
            status = f"[red]{exc}[/red]"
        table.add_row(str(idx), str(entry.priority), entry.model, prov_name, status)

    console.print(table)


@group_app.command("create")
def cmd_group_create(
    name: Annotated[str, typer.Argument(help="Group name callable as a model (e.g. smart, coding).")],
    models: Annotated[
        list[str],
        typer.Argument(help="At least 2 models in `provider:model` format (highest priority first unless --priority is given)."),
    ],
    priority: Annotated[
        Optional[list[int]],
        typer.Option("--priority", "-P", help="Optional explicit priority for each model (higher number = tried first, repeatable)."),
    ] = None,
    description: Annotated[
        str,
        typer.Option("--description", "-d", help="Optional human-readable description."),
    ] = "",
) -> None:
    """Create or replace a priority-ordered model group (requires at least 2 models)."""
    cfg = ensure_config()
    group_name = name.strip()

    if group_name in cfg.aliases:
        err_console.print(
            f"[red]Cannot create group '{group_name}': an alias with that name already exists. "
            f"Remove the alias first or choose another name.[/red]"
        )
        raise typer.Exit(1)

    if len(models) < 2:
        err_console.print("[red]A model group must contain at least 2 models.[/red]")
        raise typer.Exit(1)

    if priority is not None:
        if len(priority) != len(models):
            err_console.print(
                f"[red]Provided {len(priority)} --priority values for {len(models)} models. "
                f"Pass one --priority per model, or omit --priority for automatic descending priorities.[/red]"
            )
            raise typer.Exit(1)
        priorities = list(priority)
    else:
        total = len(models)
        priorities = [(total - idx) * 10 for idx in range(total)]

    try:
        entries = [
            ModelGroupMember(model=m, priority=p)
            for m, p in zip(models, priorities)
        ]
        group = ModelGroupConfig(
            name=group_name,
            models=entries,
            description=description.strip(),
        )
    except ValidationError as exc:
        err_console.print(f"[red]Invalid model group:[/red] {exc.errors()[0]['msg']}")
        raise typer.Exit(1)

    cfg.groups[group.name] = group
    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    suffix = " (reloaded running server)" if reloaded else ""
    console.print(f"[green]Saved model group '{group.name}'{suffix}.[/green]")
    _print_group_table(group, cfg)


@group_app.command("list")
def cmd_group_list() -> None:
    """List all configured priority model groups."""
    cfg = ensure_config()
    if not cfg.groups:
        console.print(
            "[dim]No model groups configured. Create one with "
            "`modeldrive group create smart anthropic:claude-opus-4-1 openai:gpt-4o`.[/dim]"
        )
        return

    table = Table(title="Model Groups (Higher Priority Tried First)")
    table.add_column("Group", style="bold cyan")
    table.add_column("Priority Chain")
    table.add_column("Description", style="dim")

    for gname, group in sorted(cfg.groups.items()):
        chain = " -> ".join(
            f"[bold]{e.model}[/bold] [dim](p={e.priority})[/dim]"
            for e in group.ordered_models()
        )
        table.add_row(gname, chain, group.description)

    console.print(table)


@group_app.command("show")
def cmd_group_show(
    name: Annotated[str, typer.Argument(help="Model group name.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print group configuration as JSON.")] = False,
) -> None:
    """Show details and priority order for a model group."""
    cfg = ensure_config()
    group = find_group(name, cfg)
    if group is None:
        err_console.print(f"[red]Model group '{name}' not found.[/red]")
        raise typer.Exit(1)

    if as_json:
        dumped = group.model_dump(mode="json")
        dumped["models"] = [e.model_dump(mode="json") for e in group.ordered_models()]
        console.print_json(json.dumps(dumped))
        return

    if group.description:
        console.print(f"[dim]{group.description}[/dim]")
    _print_group_table(group, cfg)


@group_app.command("add-model")
def cmd_group_add_model(
    name: Annotated[str, typer.Argument(help="Existing model group name.")],
    model: Annotated[str, typer.Argument(help="Model to add in `provider:model` format.")],
    priority: Annotated[
        Optional[int],
        typer.Option("--priority", "-P", help="Priority (higher = tried first). Defaults to below the current lowest."),
    ] = None,
) -> None:
    """Add a model to an existing model group."""
    cfg = ensure_config()
    group = find_group(name, cfg)
    if group is None:
        err_console.print(f"[red]Model group '{name}' not found.[/red]")
        raise typer.Exit(1)

    eff_priority = (
        priority
        if priority is not None
        else min(e.priority for e in group.models) - 10
    )

    try:
        updated = ModelGroupConfig(
            name=group.name,
            models=[*group.models, ModelGroupMember(model=model, priority=eff_priority)],
            description=group.description,
        )
    except ValidationError as exc:
        err_console.print(f"[red]Failed to add model:[/red] {exc.errors()[0]['msg']}")
        raise typer.Exit(1)

    cfg.groups[group.name] = updated
    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    suffix = " (reloaded running server)" if reloaded else ""
    console.print(
        f"[green]Added '{model.strip()}' (priority {eff_priority}) to group '{group.name}'{suffix}.[/green]"
    )
    _print_group_table(updated, cfg)


@group_app.command("remove-model")
def cmd_group_remove_model(
    name: Annotated[str, typer.Argument(help="Existing model group name.")],
    model: Annotated[str, typer.Argument(help="Model identifier to remove from the group.")],
) -> None:
    """Remove a model from a group (enforces minimum of 2 models)."""
    cfg = ensure_config()
    group = find_group(name, cfg)
    if group is None:
        err_console.print(f"[red]Model group '{name}' not found.[/red]")
        raise typer.Exit(1)

    target_model = model.strip()
    remaining = [e for e in group.models if e.model != target_model]
    if len(remaining) == len(group.models):
        err_console.print(f"[red]Model '{target_model}' not found in group '{group.name}'.[/red]")
        raise typer.Exit(1)

    if len(remaining) < 2:
        err_console.print(
            f"[red]Cannot remove '{target_model}': a model group must contain at least 2 models. "
            f"Use `modeldrive group remove {group.name}` to delete the group instead.[/red]"
        )
        raise typer.Exit(1)

    updated = ModelGroupConfig(
        name=group.name,
        models=remaining,
        description=group.description,
    )
    cfg.groups[group.name] = updated
    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    suffix = " (reloaded running server)" if reloaded else ""
    console.print(f"[green]Removed '{target_model}' from group '{group.name}'{suffix}.[/green]")
    _print_group_table(updated, cfg)


@group_app.command("set-priority")
def cmd_group_set_priority(
    name: Annotated[str, typer.Argument(help="Existing model group name.")],
    model: Annotated[str, typer.Argument(help="Model identifier inside the group.")],
    priority: Annotated[int, typer.Argument(help="New priority integer (higher = tried first).")],
) -> None:
    """Update the priority of a model within a group."""
    cfg = ensure_config()
    group = find_group(name, cfg)
    if group is None:
        err_console.print(f"[red]Model group '{name}' not found.[/red]")
        raise typer.Exit(1)

    target_model = model.strip()
    found = False
    new_members: list[ModelGroupMember] = []
    for entry in group.models:
        if entry.model == target_model:
            new_members.append(ModelGroupMember(model=entry.model, priority=priority))
            found = True
        else:
            new_members.append(entry)

    if not found:
        err_console.print(f"[red]Model '{target_model}' not found in group '{group.name}'.[/red]")
        raise typer.Exit(1)

    updated = ModelGroupConfig(
        name=group.name,
        models=new_members,
        description=group.description,
    )
    cfg.groups[group.name] = updated
    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    suffix = " (reloaded running server)" if reloaded else ""
    console.print(
        f"[green]Set priority of '{target_model}' in group '{group.name}' to {priority}{suffix}.[/green]"
    )
    _print_group_table(updated, cfg)


@group_app.command("remove")
def cmd_group_remove(name: Annotated[str, typer.Argument(help="Model group name to delete.")]) -> None:
    """Delete a model group."""
    cfg = ensure_config()
    group = find_group(name, cfg)
    if group is None:
        err_console.print(f"[red]Model group '{name}' not found.[/red]")
        raise typer.Exit(1)
    cfg.groups.pop(group.name, None)
    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    suffix = " (reloaded running server)" if reloaded else ""
    console.print(f"[green]Removed model group '{group.name}'{suffix}.[/green]")


# ---------------------------------------------------------------------------
# Quick CLI Chat Client (tests the running local gateway directly)
# ---------------------------------------------------------------------------


def _send_chat_turn(
    base_url: str,
    api_style: str,
    model: str,
    messages: list[dict[str, str]],
    system: str | None,
    temperature: float | None,
    max_tokens: int | None,
    stream: bool,
    local_api_key: str,
    custom_prefix: str,
) -> str:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if local_api_key:
        headers["Authorization"] = f"Bearer {local_api_key}"
        headers["x-api-key"] = local_api_key

    prefix = "/" + custom_prefix.strip("/")
    if prefix == "/":
        prefix = "/api"

    if api_style == "anthropic":
        url = f"{base_url}/v1/messages"
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or 1024,
            "stream": stream,
        }
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = temperature
    elif api_style == "custom":
        url = f"{base_url}{prefix}/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
    else:
        url = f"{base_url}/v1/chat/completions"
        full_msgs = ([{"role": "system", "content": system}] if system else []) + messages
        payload = {
            "model": model,
            "messages": full_msgs,
            "stream": stream,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

    if not stream:
        resp = httpx.post(url, headers=headers, json=payload, timeout=180.0)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
        data = resp.json()
        if api_style == "anthropic":
            text = "".join(
                b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
            )
        elif api_style == "custom":
            text = str(data.get("content", ""))
        else:
            text = str(data["choices"][0]["message"].get("content", ""))
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
        return text

    collected: list[str] = []
    with httpx.stream("POST", url, headers=headers, json=payload, timeout=180.0) as resp:
        if resp.status_code >= 400:
            resp.read()
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
        for raw_line in resp.iter_lines():
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            piece = ""
            if api_style == "anthropic":
                if evt.get("type") == "content_block_delta":
                    piece = evt.get("delta", {}).get("text", "")
            elif api_style == "custom":
                if evt.get("type") == "delta":
                    piece = evt.get("text", "")
            else:
                choices = evt.get("choices") or []
                if choices:
                    piece = choices[0].get("delta", {}).get("content") or ""
            if piece:
                collected.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
    sys.stdout.write("\n")
    sys.stdout.flush()
    return "".join(collected)


@app.command("chat")
def cmd_chat(
    model: Annotated[str, typer.Argument(help="Model in `provider:model` format, an alias, or a model group.")],
    prompt: Annotated[Optional[str], typer.Argument(help="Prompt to send. Omit to enter interactive chat mode.")] = None,
    api: Annotated[str, typer.Option("--api", help="Local API format to call: openai, anthropic, or custom.")] = "openai",
    system: Annotated[Optional[str], typer.Option("--system", "-s", help="Optional system prompt.")] = None,
    temperature: Annotated[Optional[float], typer.Option("--temperature", "-t")] = None,
    max_tokens: Annotated[Optional[int], typer.Option("--max-tokens")] = None,
    no_stream: Annotated[bool, typer.Option("--no-stream", help="Disable streaming output.")] = False,
) -> None:
    """Send a chat request or start an interactive session through the local Modeldrive gateway."""
    cfg = ensure_config()
    state = load_server_state()
    base_url = state.base_url if state else f"http://{cfg.server.host}:{cfg.server.port}"

    api_style = api.lower()
    if api_style not in ("openai", "anthropic", "custom"):
        err_console.print("[red]Invalid --api value. Choose from: openai, anthropic, custom.[/red]")
        raise typer.Exit(1)

    if prompt is not None:
        try:
            _send_chat_turn(
                base_url=base_url,
                api_style=api_style,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=not no_stream,
                local_api_key=cfg.server.api_key,
                custom_prefix=cfg.server.custom_prefix,
            )
        except Exception as exc:
            err_console.print(f"[red]Chat error:[/red] {exc}")
            err_console.print("[dim]Make sure the server is running (`modeldrive start`).[/dim]")
            raise typer.Exit(1)
        return

    console.print(f"[bold cyan]Modeldrive Chat[/bold cyan]  model=[bold]{model}[/bold]  api={api_style}  server={base_url}")
    console.print("[dim]Type your message and press Enter. Type 'exit' or 'quit' to end.[/dim]\n")
    history: list[dict[str, str]] = []
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye.[/dim]")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
            break
        history.append({"role": "user", "content": user_input})
        sys.stdout.write(f"{model}> ")
        sys.stdout.flush()
        try:
            reply = _send_chat_turn(
                base_url=base_url,
                api_style=api_style,
                model=model,
                messages=history,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=not no_stream,
                local_api_key=cfg.server.api_key,
                custom_prefix=cfg.server.custom_prefix,
            )
            history.append({"role": "assistant", "content": reply})
        except Exception as exc:
            err_console.print(f"\n[red]Error:[/red] {exc}")
            history.pop()


# ---------------------------------------------------------------------------
# Configuration Commands
# ---------------------------------------------------------------------------


@config_app.command("path")
def cmd_config_path() -> None:
    """Print the path to `config.json`."""
    console.print(str(get_config_path()))


@config_app.command("show")
def cmd_config_show() -> None:
    """Display the current configuration (with API keys masked)."""
    cfg = ensure_config()
    dumped = cfg.model_dump(mode="json")
    if dumped["server"].get("api_key"):
        dumped["server"]["api_key"] = "***configured***"
    for p in dumped["providers"].values():
        if p.get("api_key"):
            p["api_key"] = "***configured***"
    console.print_json(json.dumps(dumped))


@config_app.command("set")
def cmd_config_set(
    key: Annotated[str, typer.Argument(help="Setting key: host, port, api_mode, api_key, custom_prefix, default_provider, log_level.")],
    value: Annotated[str, typer.Argument(help="New value.")],
) -> None:
    """Update a top-level or server configuration setting."""
    cfg = ensure_config()
    k = key.strip().lower()
    if k == "host":
        cfg.server.host = value
    elif k == "port":
        cfg.server.port = int(value)
    elif k == "api_mode":
        if value not in ("all", "openai", "anthropic", "custom"):
            err_console.print("[red]api_mode must be one of: all, openai, anthropic, custom.[/red]")
            raise typer.Exit(1)
        cfg.server.api_mode = value  # type: ignore[assignment]
    elif k == "api_key":
        cfg.server.api_key = value
    elif k == "custom_prefix":
        cfg.server.custom_prefix = value
    elif k == "log_level":
        cfg.server.log_level = value.lower()
    elif k == "default_provider":
        if value and find_provider(value, cfg) is None:
            err_console.print(f"[red]Unknown provider '{value}'.[/red]")
            raise typer.Exit(1)
        cfg.default_provider = value
    else:
        err_console.print(
            "[red]Unknown config key.[/red] Valid keys: host, port, api_mode, api_key, custom_prefix, default_provider, log_level."
        )
        raise typer.Exit(1)

    save_config(cfg)
    reloaded = notify_reload_if_running(cfg)
    note = " (reloaded running server)" if reloaded else ""
    console.print(f"[green]Set {k} = {value}{note}.[/green]")


@config_app.command("reset")
def cmd_config_reset(
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Confirm reset without prompting.")] = False,
) -> None:
    """Reset configuration to clean defaults with all built-in providers."""
    if not yes:
        confirmed = typer.confirm("Reset Modeldrive config to defaults? Custom keys and providers will be cleared.")
        if not confirmed:
            raise typer.Exit(0)
    cfg = default_config()
    save_config(cfg)
    notify_reload_if_running(cfg)
    console.print(f"[green]Reset configuration at {get_config_path()}.[/green]")


def main() -> None:
    """Console script entry point."""
    app()
