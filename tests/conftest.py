import json
from pathlib import Path
from typing import Any

import pytest

from t3_telemetry import prices

_PATH_VARS = ("T3_TELEMETRY_STORE", "T3_TELEMETRY_T3_DIR", "T3CODE_HOME",
              "CLAUDE_CONFIG_DIR", "CODEX_HOME", "ANTIGRAVITY_CLI_DIR", "ANTIGRAVITY_APP_DIRS")


def _litellm_entry(
    inp: float,
    out: float,
    cache_read: float,
    cache_write: float,
    *,
    above: tuple[int, float, float, float, float] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "input_cost_per_token": inp / 1_000_000,
        "output_cost_per_token": out / 1_000_000,
        "cache_read_input_token_cost": cache_read / 1_000_000,
        "cache_creation_input_token_cost": cache_write / 1_000_000,
    }
    if above is not None:
        k, a_in, a_out, a_cr, a_cw = above
        suffix = f"_above_{k}k_tokens"
        entry[f"input_cost_per_token{suffix}"] = a_in / 1_000_000
        entry[f"output_cost_per_token{suffix}"] = a_out / 1_000_000
        entry[f"cache_read_input_token_cost{suffix}"] = a_cr / 1_000_000
        entry[f"cache_creation_input_token_cost{suffix}"] = a_cw / 1_000_000
    return entry


def authored_test_rate_document() -> dict[str, dict[str, Any]]:
    """Small authored rate catalog for tests (never reads a developer's real rates)."""
    return {
        "claude-fable-5-2": _litellm_entry(8, 40, 0.2, 10),
        "claude-fable-5-1": _litellm_entry(10, 50, 0.25, 12.5),
        "claude-fable-5": _litellm_entry(10, 50, 0.25, 12.5),
        "claude-opus-5-5": _litellm_entry(4, 20, 0.2, 5),
        "claude-opus-5": _litellm_entry(5, 25, 0.5, 6.25),
        "claude-opus-4-5": _litellm_entry(5, 25, 0.5, 6.25),
        "claude-opus-4-6": _litellm_entry(5, 25, 0.5, 6.25),
        "claude-sonnet-5-5": _litellm_entry(2, 10, 0.1, 2.5),
        "claude-sonnet-5": _litellm_entry(2, 10, 0.2, 2.5),
        "claude-sonnet-4-5": _litellm_entry(3, 15, 0.3, 3.75),
        "claude-sonnet-4-6": _litellm_entry(3, 15, 0.3, 3.75),
        "claude-haiku-5-5": _litellm_entry(0.1, 0.5, 0.01, 0.125, above=(100, 0.5, 2.5, 0.05, 0.625)),
        "claude-haiku-4-5": _litellm_entry(1, 5, 0.1, 1.25),
        "gpt-6.2-astra": _litellm_entry(8, 40, 0.4, 10, above=(272, 16, 60, 0.8, 10)),
        "gpt-6-astra": _litellm_entry(10, 50, 1, 12.5, above=(272, 20, 75, 1, 12.5)),
        "gpt-6.3-astra": _litellm_entry(8, 40, 0.8, 10),
        "gpt-6.2-sol": _litellm_entry(2, 10, 0.1, 2.5, above=(272, 4, 15, 0.2, 5)),
        "gpt-6.1-sol": _litellm_entry(2, 10, 0.1, 2.5, above=(272, 4, 15, 0.2, 5)),
        "gpt-6.1-terra": _litellm_entry(1, 5, 0.05, 1.25, above=(272, 2, 7.5, 0.05, 1.25)),
        "gpt-6-luna": _litellm_entry(0.1, 0.5, 0.01, 0.125, above=(272, 0.2, 0.75, 0.01, 0.125)),
        "gemini-4-carbon": _litellm_entry(2, 10, 0.1, 2.5),
        "gemini-4-argon": _litellm_entry(2, 10, 0.1, 2.5),
        "gemini-4-neon": _litellm_entry(3, 15, 0.15, 3.75),
        "gemini-4-hydrogen": _litellm_entry(1.5, 7.5, 0.075, 1.875),
        "gemini-3.8-flash": _litellm_entry(0.75, 3.75, 0.075, 0.9375),
        "gemini-3.6-flash": _litellm_entry(0.75, 3.75, 0.075, 0.9375),
        "gemini-3.5-flash-lite": _litellm_entry(0.3, 2.5, 0.03, 0.375),
        "gemini-3.1-pro-preview": _litellm_entry(2, 12, 0.2, 2.5, above=(200, 4, 18, 0.4, 5)),
        "gemini-3-flash-preview": _litellm_entry(0.5, 3, 0.05, 0.625),
        "gemini-2.5-pro": _litellm_entry(1.25, 10, 0.125, 1.5625, above=(200, 2.5, 15, 0.25, 3.125)),
        "gemini-2.5-flash": _litellm_entry(0.3, 2.5, 0.03, 0.375),
    }


def write_rate_catalog(
    t3_userdata: Path,
    document: dict[str, Any],
    *,
    fetched_at_ms: int = 1_795_000_000_000,
) -> Path:
    t3_userdata.mkdir(parents=True, exist_ok=True)
    path = t3_userdata / prices.RATES_FILENAME
    path.write_text(
        json.dumps({"fetchedAtMs": fetched_at_ms, "document": document}),
        encoding="utf-8",
    )
    prices.clear_rate_cache()
    return path


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    """Keep tests away from the real ~/.claude, ~/.codex, ~/.t3 and telemetry store."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    for name in _PATH_VARS:
        monkeypatch.delenv(name, raising=False)
    return home


@pytest.fixture(autouse=True)
def isolated_rates(isolated_home, tmp_path_factory):
    """Install a small authored rate catalog so tests never read a developer's real rates."""
    prices.clear_rate_cache()
    base = Path(isolated_home) if isolated_home is not None else tmp_path_factory.mktemp("rates")
    path = write_rate_catalog(base / ".t3" / "userdata", authored_test_rate_document())
    prices.set_active_catalog(prices.RateCatalog.from_file(path))
    yield path
    prices.set_active_catalog(None)
    prices.clear_rate_cache()


@pytest.fixture
def rate_catalog_writer(isolated_rates):
    """Helper fixture to replace the isolated T3 userdata rate catalog in a test."""
    def _write(document: dict[str, Any], *, fetched_at_ms: int = 1_795_000_000_000) -> Path:
        path = write_rate_catalog(
            isolated_rates.parent,
            document,
            fetched_at_ms=fetched_at_ms,
        )
        prices.set_active_catalog(prices.RateCatalog.from_file(path))
        return path

    return _write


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
