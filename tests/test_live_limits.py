import json
import subprocess
from datetime import datetime, timezone

import pytest

from t3_telemetry.limits import Observation
from t3_telemetry.live_limits import (
    CLAUDE_ARGS,
    ClaudeUsageClient,
    CodexRateLimitsClient,
    CodexRpcError,
    parse_claude_usage,
    parse_codex_rate_limits,
)
from t3_telemetry.live_limits import codex_rpc as real_codex_rpc  # bound before conftest blocks it

NOW = datetime(2026, 11, 10, 4, 20, tzinfo=timezone.utc)
RESET = datetime(2026, 11, 10, 6, 0, tzinfo=timezone.utc)
WEEK_RESET = datetime.fromtimestamp(int(RESET.timestamp()) + 9999, tz=timezone.utc)


def claude_stream(percent=7):
    """The lines `claude -p /usage --output-format stream-json --verbose` prints (trimmed)."""
    return "\n".join(json.dumps(m) for m in (
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "usage_report": {"rate_limits": {"limits": [
            {"kind": "weekly_all", "percent": 4, "resets_at": "2026-11-15T14:00:00+00:00"},
            {"kind": "session", "percent": percent, "resets_at": "2026-11-10T06:00:00.271743+00:00"},
        ]}}},
        {"type": "result", "subtype": "success"},
    ))


def codex_result(primary=0, minutes=300):
    window = {"usedPercent": primary, "windowDurationMins": minutes, "resetsAt": int(RESET.timestamp())}
    weekly = {"usedPercent": 84, "windowDurationMins": 10080, "resetsAt": int(RESET.timestamp()) + 9999}
    limits = {"limitId": "codex", "primary": window, "secondary": weekly}
    return {"rateLimits": limits, "rateLimitsByLimitId": {"codex": limits}}


def test_parse_claude_usage():
    obs = parse_claude_usage(claude_stream(7), NOW)
    assert obs.used == pytest.approx(.07) and obs.resets_at.replace(microsecond=0) == RESET
    assert obs.weekly_used == pytest.approx(.04)
    assert obs.weekly_resets_at == datetime(2026, 11, 15, 14, tzinfo=timezone.utc)


def test_parse_claude_usage_skips_scoped_weekly():
    stream = json.dumps({"usage_report": {"rate_limits": {"limits": [
        {"kind": "session", "percent": 9, "resets_at": "2026-11-10T06:00:00+00:00"},
        {"kind": "weekly_scoped", "percent": 80, "resets_at": "2026-11-15T14:00:00+00:00"},
    ]}}})
    obs = parse_claude_usage(stream, NOW)
    assert obs.used == pytest.approx(.09) and obs.weekly_used is None
    assert parse_claude_usage("not json\n{}", NOW) is None


def test_parse_codex_rate_limits():
    assert parse_codex_rate_limits(codex_result(40), NOW) == Observation(.4, RESET, NOW, .84, WEEK_RESET)
    assert parse_codex_rate_limits(codex_result(minutes=60), NOW) is None
    assert parse_codex_rate_limits(None, NOW) is None


def test_claude_client(monkeypatch):
    monkeypatch.setattr("t3_telemetry.live_limits.find_claude", lambda override=None: "/bin/claude")
    calls = []
    def run(argv, env, cwd, timeout):
        calls.append(argv)
        return 0, claude_stream(12), ""
    assert ClaudeUsageClient(run).fetch("claudeAgent", NOW).used == pytest.approx(.12)
    assert calls == [["/bin/claude", *CLAUDE_ARGS]] and "--no-session-persistence" in CLAUDE_ARGS


@pytest.mark.parametrize("result, expected", [
    ((1, "", "Not logged in · Please run /login"), "not signed in"),
    ((3, "", "boom"), "claude failed (exit 3)"),
    ((0, "{}", ""), "no 5h window reported"),
    (subprocess.TimeoutExpired("claude", 30), "claude timed out"),
    (FileNotFoundError(), "claude not installed"),
])
def test_claude_client_errors(monkeypatch, result, expected):
    monkeypatch.setattr("t3_telemetry.live_limits.find_claude", lambda override=None: "/bin/claude")
    def run(*args):
        if isinstance(result, BaseException):
            raise result
        return result
    assert ClaudeUsageClient(run).fetch("claudeAgent", NOW) == expected
    monkeypatch.setattr("t3_telemetry.live_limits.find_claude", lambda override=None: None)
    assert ClaudeUsageClient(run).fetch("claudeAgent", NOW) == "claude not installed"


@pytest.mark.parametrize("result, expected", [
    (codex_result(25), Observation(.25, RESET, NOW, .84, WEEK_RESET)),
    ({}, "no 5h window reported"),
    (subprocess.TimeoutExpired("codex", 30), "codex timed out"),
    (CodexRpcError("not logged in"), "not signed in"),
    (CodexRpcError("server busy"), "codex refused the request"),
    (FileNotFoundError(), "codex not installed"),
    (OSError(), "codex failed to start"),
])
def test_codex_client(monkeypatch, result, expected):
    monkeypatch.setattr("t3_telemetry.live_limits.find_codex", lambda override=None: "/bin/codex")
    calls = []
    def rpc(argv, env, cwd, timeout):
        calls.append(argv)
        if isinstance(result, BaseException):
            raise result
        return result
    assert CodexRateLimitsClient(rpc).fetch("codex", NOW) == expected
    assert calls == [["/bin/codex", "app-server"]]


def test_find_codex_prefers_newest_t3_managed(monkeypatch, isolated_home):
    from t3_telemetry.live_limits import find_codex

    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("t3_telemetry.live_limits.install_dirs", lambda: [])
    for version in ("0.156.1", "0.166.0", "0.99.0"):
        binary = isolated_home / ".t3" / "tools" / "codex" / version / "bin" / "codex"
        binary.parent.mkdir(parents=True)
        binary.write_text("")
    assert find_codex().endswith("/0.166.0/bin/codex")


def test_codex_rpc_reads_replies_that_arrive_in_one_write():
    """Both replies in one chunk: the second must not hide in a read buffer until the timeout."""
    import sys
    import time as _time

    server = (
        "import sys, json, time\n"
        "for _ in range(3): sys.stdin.readline()\n"
        "sys.stdout.write(json.dumps({'id': 1, 'result': {}}) + '\\n' + "
        "json.dumps({'id': 2, 'result': {'ok': True}}) + '\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(10)\n"
    )
    started = _time.monotonic()
    result = real_codex_rpc([sys.executable, "-c", server], {}, ".", 5)
    assert result == {"ok": True}
    assert _time.monotonic() - started < 3


def test_live_clients_set_noop_browser(monkeypatch):
    from t3_telemetry.live_limits import NOOP_BROWSER

    monkeypatch.setenv("BROWSER", "/usr/bin/open")
    monkeypatch.setattr("t3_telemetry.live_limits.find_claude", lambda override=None: "/bin/claude")
    monkeypatch.setattr("t3_telemetry.live_limits.find_codex", lambda override=None: "/bin/codex")

    seen = []

    def run_claude(argv, env, cwd, timeout):
        seen.append(("claude", env["BROWSER"]))
        return 0, claude_stream(12), ""

    def run_codex(argv, env, cwd, timeout):
        seen.append(("codex", env["BROWSER"]))
        return codex_result(25)

    assert isinstance(ClaudeUsageClient(run_claude).fetch("claudeAgent", NOW), Observation)
    assert isinstance(CodexRateLimitsClient(run_codex).fetch("codex", NOW), Observation)
    assert seen == [("claude", NOOP_BROWSER), ("codex", NOOP_BROWSER)]


def test_parse_codex_rate_limits_follows_the_main_limit_over_sub_limits():
    result = codex_result(10)
    sub = {"limitId": "codex_other", "primary": {"usedPercent": 70, "windowDurationMins": 300,
                                                 "resetsAt": int(RESET.timestamp())}}
    result["rateLimitsByLimitId"]["codex_other"] = sub
    assert parse_codex_rate_limits(result, NOW).used == pytest.approx(.1)
    # A sub-limit stands in only when the main limit has no 5h window.
    assert parse_codex_rate_limits({"rateLimits": None, "rateLimitsByLimitId": {"x": sub}}, NOW).used == .7


def test_tools_are_found_and_started_without_a_login_path(monkeypatch, tmp_path):
    """launchd runs the hub poller with PATH=/usr/bin:/bin:/usr/sbin:/sbin."""
    from t3_telemetry.live_limits import find_claude, find_codex, tool_env

    npm, brew = tmp_path / "npm" / "bin", tmp_path / "brew" / "bin"
    npm.mkdir(parents=True)
    brew.mkdir(parents=True)
    (npm / "codex").write_text("#!/usr/bin/env node\n")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("t3_telemetry.live_limits.install_dirs", lambda: [npm, brew])
    assert find_codex() == str(npm / "codex")
    assert find_claude() is None
    env = tool_env(str(npm / "codex"))
    assert env["PATH"].split(":") == ["/usr/bin", "/bin", str(npm), str(brew)]
    assert env["BROWSER"]
