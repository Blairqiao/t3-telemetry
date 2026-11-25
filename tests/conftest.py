import pytest

_PATH_VARS = ("T3_TELEMETRY_STORE", "T3_TELEMETRY_T3_DIR", "T3CODE_HOME",
              "CLAUDE_CONFIG_DIR", "CODEX_HOME", "ANTIGRAVITY_CLI_DIR", "ANTIGRAVITY_APP_DIRS")


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    """Keep tests away from the real ~/.claude, ~/.codex, ~/.t3 and telemetry store."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    for name in _PATH_VARS:
        monkeypatch.delenv(name, raising=False)
    return home


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("network access in tests")

    monkeypatch.setattr("urllib.request.urlopen", reject)


@pytest.fixture(autouse=True)
def no_agy(monkeypatch):
    """Fail loudly if a test would run the real agy, claude or codex CLI, or touch a keychain."""
    class SubprocessInTests(BaseException):  # BaseException: the poller's catch-all must not hide it
        pass

    def reject(*args, **kwargs):
        raise SubprocessInTests("agy/claude/codex subprocess in tests")

    monkeypatch.setattr("t3_telemetry.agy_quota.subprocess_runner", reject)
    monkeypatch.setattr("t3_telemetry.agy_quota._unlock_keychain", reject)
    monkeypatch.setattr("t3_telemetry.live_limits.claude_runner", reject)
    monkeypatch.setattr("t3_telemetry.live_limits.codex_rpc", reject)
