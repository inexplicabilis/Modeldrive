"""Cross-platform background daemon management for the Modeldrive server."""

from __future__ import annotations

import ctypes
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from modeldrive import __version__
from modeldrive.config import (
    ApiMode,
    ModeldriveConfig,
    ensure_config,
    get_logs_dir,
    get_server_state_path,
)


class DaemonError(RuntimeError):
    """Raised when starting or stopping the background server fails."""


class ServerState(BaseModel):
    """Persisted metadata about the running background server."""

    pid: int
    host: str
    port: int
    api_mode: str = "all"
    started_at: float
    log_file: str
    version: str = __version__

    @property
    def connect_host(self) -> str:
        if self.host in ("0.0.0.0", "::", ""):
            return "127.0.0.1"
        return self.host

    @property
    def base_url(self) -> str:
        return f"http://{self.connect_host}:{self.port}"


def is_process_running(pid: int) -> bool:
    """Return True if a process with the given PID is currently alive."""
    if pid <= 0:
        return False

    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _is_port_in_use(host: str, port: int) -> bool:
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((connect_host, port)) == 0


def load_server_state() -> ServerState | None:
    """Read `server.json` if present and valid."""
    path = get_server_state_path()
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return ServerState.model_validate(raw)
    except Exception:
        return None


def save_server_state(state: ServerState) -> None:
    """Atomically write `server.json`."""
    path = get_server_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def clear_server_state() -> None:
    """Remove `server.json` if it exists."""
    path = get_server_state_path()
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def get_log_path() -> Path:
    """Return the path to the background server log file."""
    return get_logs_dir() / "server.log"


def read_log_tail(lines: int = 50, log_path: Path | None = None) -> str:
    """Return the last `lines` lines of the server log."""
    path = log_path or get_log_path()
    if not path.exists():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-max(1, lines) :])


def probe_health(base_url: str, timeout: float = 1.5) -> dict[str, Any] | None:
    """Check whether a Modeldrive server responds cleanly at `/health`."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/health", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and data.get("app") == "modeldrive":
                return data
    except Exception:
        return None
    return None


def probe_status(base_url: str, config: ModeldriveConfig, timeout: float = 1.5) -> dict[str, Any] | None:
    """Fetch `/api/status` if custom API endpoints are active."""
    prefix = "/" + config.server.custom_prefix.strip("/")
    if prefix == "/":
        prefix = "/api"
    headers = {}
    if config.server.api_key:
        headers["Authorization"] = f"Bearer {config.server.api_key}"
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}{prefix}/status", headers=headers, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def terminate_process(pid: int, timeout: float = 8.0) -> bool:
    """Gracefully stop a process by PID, escalating if necessary."""
    if not is_process_running(pid):
        return True

    if os.name == "nt":
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not is_process_running(pid):
                return True
            time.sleep(0.15)

        # Fallback to taskkill on Windows
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            pass
        time.sleep(0.2)
        return not is_process_running(pid)

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return not is_process_running(pid)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_process_running(pid):
            return True
        time.sleep(0.15)

    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    time.sleep(0.2)
    return not is_process_running(pid)


def start_background_server(
    host: str | None = None,
    port: int | None = None,
    api_mode: ApiMode | None = None,
    startup_timeout: float = 15.0,
) -> ServerState:
    """Launch the Modeldrive FastAPI server as a detached background process."""
    cfg = ensure_config()
    eff_host = host or cfg.server.host
    eff_port = int(port if port is not None else cfg.server.port)
    eff_mode: ApiMode = api_mode or cfg.server.api_mode

    existing = load_server_state()
    if existing is not None:
        if is_process_running(existing.pid):
            raise DaemonError(
                f"Modeldrive is already running in the background (PID {existing.pid}) at {existing.base_url}. "
                f"Run `modeldrive stop` or `modeldrive restart` first."
            )
        clear_server_state()

    if _is_port_in_use(eff_host, eff_port):
        raise DaemonError(
            f"Port {eff_port} on {eff_host} is already in use by another process. "
            f"Choose another port with `modeldrive start --port <port>`."
        )

    log_path = get_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "modeldrive",
        "_serve",
        "--host",
        eff_host,
        "--port",
        str(eff_port),
        "--api-mode",
        eff_mode,
    ]

    child_env = os.environ.copy()
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    existing_py_path = child_env.get("PYTHONPATH", "")
    if pkg_parent not in existing_py_path.split(os.pathsep):
        child_env["PYTHONPATH"] = (
            f"{pkg_parent}{os.pathsep}{existing_py_path}" if existing_py_path else pkg_parent
        )

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
        "env": child_env,
    }

    if os.name == "nt":
        DETACHED_PROCESS = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_NO_WINDOW = 0x08000000
        popen_kwargs["creationflags"] = (
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
        )
    else:
        popen_kwargs["start_new_session"] = True

    with open(log_path, "ab") as log_file:
        banner = (
            f"\n--- Modeldrive v{__version__} starting on {eff_host}:{eff_port} "
            f"(mode={eff_mode}) ---\n"
        ).encode("utf-8")
        log_file.write(banner)
        log_file.flush()

        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=log_file,
            **popen_kwargs,
        )

    state = ServerState(
        pid=proc.pid,
        host=eff_host,
        port=eff_port,
        api_mode=eff_mode,
        started_at=time.time(),
        log_file=str(log_path),
        version=__version__,
    )

    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if not is_process_running(proc.pid):
            tail = read_log_tail(20, log_path)
            raise DaemonError(
                f"Modeldrive server exited unexpectedly during startup.\nRecent logs:\n{tail}"
            )
        health = probe_health(state.base_url, timeout=0.6)
        if health is not None:
            save_server_state(state)
            return state
        time.sleep(0.15)

    terminate_process(proc.pid, timeout=3.0)
    tail = read_log_tail(20, log_path)
    raise DaemonError(
        f"Timed out waiting for Modeldrive server to become healthy at {state.base_url}.\n"
        f"Recent logs:\n{tail}"
    )


def stop_background_server() -> tuple[bool, ServerState | None]:
    """Stop the background server if running. Returns `(was_running, previous_state)`."""
    state = load_server_state()
    if state is None:
        return False, None

    if not is_process_running(state.pid):
        clear_server_state()
        return False, state

    stopped = terminate_process(state.pid)
    if not stopped:
        raise DaemonError(f"Failed to stop Modeldrive server process (PID {state.pid}).")

    clear_server_state()
    return True, state


def get_server_status() -> dict[str, Any]:
    """Return a rich status dictionary for the background server."""
    cfg = ensure_config()
    state = load_server_state()

    if state is None:
        return {
            "running": False,
            "configured_host": cfg.server.host,
            "configured_port": cfg.server.port,
            "configured_api_mode": cfg.server.api_mode,
        }

    alive = is_process_running(state.pid)
    if not alive:
        clear_server_state()
        return {
            "running": False,
            "stale_pid_cleaned": state.pid,
            "configured_host": cfg.server.host,
            "configured_port": cfg.server.port,
            "configured_api_mode": cfg.server.api_mode,
        }

    health = probe_health(state.base_url, timeout=1.5)
    api_status = probe_status(state.base_url, cfg, timeout=1.5)

    return {
        "running": True,
        "healthy": health is not None,
        "pid": state.pid,
        "host": state.host,
        "port": state.port,
        "base_url": state.base_url,
        "api_mode": state.api_mode,
        "started_at": state.started_at,
        "uptime_seconds": round(time.time() - state.started_at, 1),
        "log_file": state.log_file,
        "version": state.version,
        "health": health,
        "stats": api_status,
    }


def notify_reload_if_running(config: ModeldriveConfig | None = None) -> bool:
    """Trigger `/api/reload` on a running background server so config changes apply immediately."""
    state = load_server_state()
    if state is None or not is_process_running(state.pid):
        return False
    cfg = config or ensure_config()
    prefix = "/" + cfg.server.custom_prefix.strip("/")
    if prefix == "/":
        prefix = "/api"
    headers = {}
    if cfg.server.api_key:
        headers["Authorization"] = f"Bearer {cfg.server.api_key}"
    try:
        resp = httpx.post(f"{state.base_url}{prefix}/reload", headers=headers, timeout=2.0)
        return resp.status_code == 200
    except Exception:
        return False
