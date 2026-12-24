"""CLI and background daemon lifecycle tests."""

from __future__ import annotations

import socket

import httpx
from typer.testing import CliRunner

from modeldrive.cli import app
from modeldrive.daemon import (
    get_server_status,
    is_process_running,
    notify_reload_if_running,
    start_background_server,
    stop_background_server,
)

runner = CliRunner()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_cli_provider_alias_config_and_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELDRIVE_HOME", str(tmp_path))

    res = runner.invoke(app, ["init", "--defaults"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["provider", "list"])
    assert res.exit_code == 0
    assert "openai" in res.stdout
    assert "anthropic" in res.stdout
    assert "gemini" in res.stdout
    assert "cerebras" in res.stdout
    assert "nvidia" in res.stdout
    assert "ollama" in res.stdout
    assert "lmstudio" in res.stdout

    res = runner.invoke(
        app,
        [
            "provider",
            "add",
            "myvllm",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--protocol",
            "openai",
            "--no-key",
            "--model",
            "mistral-7b",
        ],
    )
    assert res.exit_code == 0

    res = runner.invoke(app, ["alias", "set", "fast", "myvllm:mistral-7b"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["alias", "list"])
    assert res.exit_code == 0
    assert "myvllm:mistral-7b" in res.stdout

    res = runner.invoke(app, ["config", "set", "port", "8899"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["env", "--shell", "bash"])
    assert res.exit_code == 0
    assert "OPENAI_BASE_URL" in res.stdout
    assert "ANTHROPIC_BASE_URL" in res.stdout
    assert "8899" in res.stdout


def test_cli_model_groups_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELDRIVE_HOME", str(tmp_path))

    res = runner.invoke(app, ["init", "--defaults"])
    assert res.exit_code == 0

    # Creating a group with fewer than 2 models fails
    res = runner.invoke(app, ["group", "create", "too-small", "openai:gpt-4o"])
    assert res.exit_code != 0

    # Creating a group with mismatched --priority count fails
    res = runner.invoke(
        app,
        ["group", "create", "badprio", "openai:gpt-4o", "openai:gpt-4o-mini", "-P", "100"],
    )
    assert res.exit_code != 0

    # Create a valid group with explicit priorities
    res = runner.invoke(
        app,
        [
            "group",
            "create",
            "smart",
            "openai:gpt-4o-mini",
            "anthropic:claude-opus-4-1",
            "-P",
            "50",
            "-P",
            "100",
            "--description",
            "Primary Claude with GPT fallback",
        ],
    )
    assert res.exit_code == 0
    assert "smart" in res.stdout

    # List & show group
    res = runner.invoke(app, ["group", "list"])
    assert res.exit_code == 0
    assert "smart" in res.stdout
    assert "anthropic:claude-opus-4-1" in res.stdout

    res = runner.invoke(app, ["group", "show", "smart", "--json"])
    assert res.exit_code == 0
    assert '"priority": 100' in res.stdout
    assert '"priority": 50' in res.stdout

    # Cannot remove a model when only 2 models remain
    res = runner.invoke(app, ["group", "remove-model", "smart", "openai:gpt-4o-mini"])
    assert res.exit_code != 0

    # Add a 3rd model, update priority, then remove a model
    res = runner.invoke(app, ["group", "add-model", "smart", "ollama:llama3.2", "-P", "10"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["group", "set-priority", "smart", "ollama:llama3.2", "75"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["group", "remove-model", "smart", "openai:gpt-4o-mini"])
    assert res.exit_code == 0

    # `models` command displays the group
    res = runner.invoke(app, ["models"])
    assert res.exit_code == 0
    assert "smart" in res.stdout
    assert "failover" in res.stdout

    # Alias cannot shadow an existing group name
    res = runner.invoke(app, ["alias", "set", "smart", "openai:gpt-4o"])
    assert res.exit_code != 0

    # Remove the group
    res = runner.invoke(app, ["group", "remove", "smart"])
    assert res.exit_code == 0

    res = runner.invoke(app, ["group", "show", "smart"])
    assert res.exit_code != 0


def test_background_daemon_start_health_reload_and_stop(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELDRIVE_HOME", str(tmp_path))
    port = _free_port()

    state = start_background_server(host="127.0.0.1", port=port, api_mode="all", startup_timeout=15.0)
    try:
        assert state.pid > 0
        assert is_process_running(state.pid)

        status = get_server_status()
        assert status["running"] is True
        assert status["healthy"] is True
        assert status["port"] == port

        resp = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=3.0)
        assert resp.status_code == 200
        assert resp.json()["object"] == "list"

        assert notify_reload_if_running() is True
    finally:
        was_running, prev = stop_background_server()
        assert was_running is True
        assert prev is not None and prev.pid == state.pid

    assert not is_process_running(state.pid)
    assert get_server_status()["running"] is False
