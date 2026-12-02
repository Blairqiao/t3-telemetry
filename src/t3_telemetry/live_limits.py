"""Ask Claude Code and Codex for the current 5-hour and weekly windows, the way their own UIs do.

Local files only carry a reading after a request, so after a quiet stretch they
can't say when the server-side window resets. Both CLIs answer that directly,
without a model call:

- Claude: ``claude -p /usage --no-session-persistence --output-format stream-json
  --verbose``. The assistant message's ``usage_report.rate_limits.limits[]``
  holds a ``kind: "session"`` entry with ``percent`` and ``resets_at``, and a
  ``kind: "weekly_all"`` entry for the weekly window (``weekly_scoped`` entries
  are per-model sub-limits and are skipped).
  ``--no-session-persistence`` keeps it from leaving a transcript behind.
- Codex: ``codex app-server`` over stdio JSON-RPC: ``initialize``, then
  ``account/rateLimits/read`` (what T3 itself calls). The 300-minute window in
  ``rateLimits.primary``/``secondary`` has ``usedPercent`` and ``resetsAt``;
  the 10080-minute one is the weekly window.

Each fetch returns an ``Observation`` or a short error string for display.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from t3_telemetry.limits import WEEK_MINUTES, Observation, _five_hour_window, _fraction, _parse_ts

TIMEOUT_SECONDS = 30
NOOP_BROWSER = shutil.which("true") or "/usr/bin/true"
CLAUDE_ARGS = ["-p", "/usage", "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
AUTH_MARKERS = ("not logged in", "please log in", "please run /login", "authentication", "invalid api key")


def _version_key(path: Path) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in path.parent.parent.name.replace("-", ".").split("."))


def install_dirs() -> list[Path]:
    """Where user CLIs live when PATH is launchd's bare ``/usr/bin:/bin:/usr/sbin:/sbin``."""
    home = Path.home()
    return [home / ".local" / "bin", home / ".npm-global" / "bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]


def _find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    return next((str(path) for path in (d / name for d in install_dirs()) if path.exists()), None)


def tool_env(binary: str) -> dict[str, str]:
    """The environment for a CLI run: its own folder and the usual install folders on PATH.

    npm installs ``codex`` as a ``#!/usr/bin/env node`` script, so under launchd it
    can't start unless ``node``'s folder is on PATH too.
    """
    parts = [part for part in os.environ.get("PATH", "").split(os.pathsep) if part]
    for folder in (str(Path(binary).parent), *(str(d) for d in install_dirs())):
        if folder not in parts:
            parts.append(folder)
    return dict(os.environ, PATH=os.pathsep.join(parts), BROWSER=NOOP_BROWSER)


def find_claude(override: str | None = None) -> str | None:
    if override:
        return str(Path(override).expanduser())
    return _find_tool("claude")


def find_codex(override: str | None = None) -> str | None:
    """PATH, the usual install folders, then the newest Codex T3 manages under ``~/.t3/tools/codex``."""
    if override:
        return str(Path(override).expanduser())
    found = _find_tool("codex")
    if found:
        return found
    managed = sorted((Path.home() / ".t3" / "tools" / "codex").glob("*/bin/codex"), key=_version_key)
    return str(managed[-1]) if managed else None


def claude_runner(argv: list[str], env: dict[str, str], cwd: str, timeout: float) -> tuple[int, str, str]:
    proc = subprocess.run(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def parse_claude_usage(stdout: str, now: datetime) -> Observation | None:
    for line in stdout.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        report = message.get("usage_report") if isinstance(message, dict) else None
        limits = ((report or {}).get("rate_limits") or {}).get("limits") if isinstance(report, dict) else None
        if not isinstance(limits, list):
            continue
        windows: dict[str, tuple[float, datetime]] = {}
        for entry in limits:
            if not isinstance(entry, dict) or entry.get("kind") not in ("session", "weekly_all"):
                continue
            used = _fraction(entry.get("percent"), 100.0)
            resets = _parse_ts(entry.get("resets_at"))
            if used is not None and resets is not None:
                windows.setdefault(entry["kind"], (used, resets))
        if "session" in windows:
            used, resets = windows["session"]
            weekly = windows.get("weekly_all")
            return Observation(used, resets, now, weekly[0] if weekly else None, weekly[1] if weekly else None)
    return None


class ClaudeUsageClient:
    def __init__(self, runner=None, binary: str | None = None):
        self.runner = runner  # None: claude_runner, looked up per call so tests can block it
        self.binary = binary

    def fetch(self, instance_id: str, now: datetime) -> Observation | str:
        claude = find_claude(self.binary)
        if claude is None:
            return "claude not installed"
        run = self.runner or claude_runner
        try:
            code, out, err = run(
                [claude, *CLAUDE_ARGS],
                tool_env(claude),
                tempfile.gettempdir(),
                TIMEOUT_SECONDS,
            )
        except FileNotFoundError:
            return "claude not installed"
        except subprocess.TimeoutExpired:
            return "claude timed out"
        except OSError:
            return "claude failed to start"
        observation = parse_claude_usage(out, now)
        if observation is not None:
            return observation
        if any(marker in f"{out}\n{err}".lower() for marker in AUTH_MARKERS):
            return "not signed in"
        return f"claude failed (exit {code})" if code else "no 5h window reported"


class CodexRpcError(Exception):
    """The app-server answered ``account/rateLimits/read`` with an error."""


def codex_rpc(argv: list[str], env: dict[str, str], cwd: str, timeout: float) -> dict | None:
    """Start ``codex app-server``, read ``account/rateLimits/read``, stop it. Returns the result or None."""
    proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True)
    try:
        assert proc.stdin is not None and proc.stdout is not None
        for message in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"clientInfo": {"name": "t3-top", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "account/rateLimits/read"},
        ):
            proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        # Read the raw fd: a buffered readline could hold the reply where select can't see it.
        fd = proc.stdout.fileno()
        pending = b""
        deadline = time.monotonic() + timeout
        while True:
            if b"\n" not in pending:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([fd], [], [], left)[0]:
                    break
                chunk = os.read(fd, 65536)
                if not chunk:
                    return None
                pending += chunk
                continue
            raw, pending = pending.split(b"\n", 1)
            line = raw.decode("utf-8", errors="replace")
            try:
                reply = json.loads(line)
            except ValueError:
                continue
            if isinstance(reply, dict) and reply.get("id") == 2:
                if "error" in reply:
                    error = reply["error"]
                    raise CodexRpcError(str(error.get("message", "")) if isinstance(error, dict) else "")
                return reply.get("result")
        raise subprocess.TimeoutExpired(argv, timeout)
    finally:
        proc.kill()
        proc.wait(timeout=5)


def parse_codex_rate_limits(result: object, now: datetime) -> Observation | None:
    """The account's main limit (``rateLimits``), as rollouts and T3's logs record it.

    ``rateLimitsByLimitId`` can hold per-model sub-limits; they only stand in when
    the main limit lacks a window, so live and file readings track the same limit.
    """
    if not isinstance(result, dict):
        return None
    candidates = [result.get("rateLimits")]
    by_id = result.get("rateLimitsByLimitId")
    if isinstance(by_id, dict):
        candidates.extend(by_id.values())

    def first(minutes: int) -> tuple[float, datetime] | None:
        return next((w for c in candidates
                     if (w := _five_hour_window(c, "windowDurationMins", "usedPercent", "resetsAt", minutes))), None)

    found = first(300)
    if found is None:
        return None
    weekly = first(WEEK_MINUTES)
    return Observation(found[0], found[1], now, weekly[0] if weekly else None, weekly[1] if weekly else None)


class CodexRateLimitsClient:
    def __init__(self, rpc=None, binary: str | None = None):
        self.rpc = rpc  # None: codex_rpc, looked up per call so tests can block it
        self.binary = binary

    def fetch(self, instance_id: str, now: datetime) -> Observation | str:
        codex = find_codex(self.binary)
        if codex is None:
            return "codex not installed"
        rpc = self.rpc or codex_rpc
        try:
            result = rpc(
                [codex, "app-server"],
                tool_env(codex),
                tempfile.gettempdir(),
                TIMEOUT_SECONDS,
            )
        except FileNotFoundError:
            return "codex not installed"
        except subprocess.TimeoutExpired:
            return "codex timed out"
        except CodexRpcError as exc:
            message = str(exc).lower()
            signed_out = any(word in message for word in ("auth", "login", "logged in", "sign in"))
            return "not signed in" if signed_out else "codex refused the request"
        except (OSError, ValueError):
            return "codex failed to start"
        return parse_codex_rate_limits(result, now) or "no 5h window reported"
