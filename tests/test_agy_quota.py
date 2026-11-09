import json
from datetime import datetime, timezone
from urllib.parse import parse_qs

import pytest

from t3_telemetry.agy_quota import AgyQuotaClient, QUOTA_URL, account_token_path, offline_mode, parse_quota_summary
from t3_telemetry.limits import Observation

NOW = datetime(2026, 11, 9, 18, tzinfo=timezone.utc)
RESET = "2026-11-09T23:50:01Z"


def summary(remaining=1):
    return {"groups": [{"displayName": "Claude and GPT models", "buckets": [
        {"bucketId": "3p-weekly", "window": "weekly", "resetTime": RESET, "remainingFraction": 1},
        {"bucketId": "3p-5h", "window": "5h", "resetTime": RESET, "remainingFraction": remaining},
    ]}]}


def test_parse_quota_summary():
    data = summary()
    assert parse_quota_summary(data, NOW) == Observation(0.0, datetime.fromisoformat(RESET.replace("Z", "+00:00")), NOW)
    del data["groups"][0]["buckets"][1]["remainingFraction"]
    assert parse_quota_summary(data, NOW).used == 1.0
    data = summary(.8)
    data["groups"].append({"buckets": [{"bucketId": "other-5h", "resetTime": RESET, "remainingFraction": .3}]})
    assert parse_quota_summary(data, NOW).used == pytest.approx(.7)
    assert parse_quota_summary({"groups": [{"buckets": [{"window": "weekly", "resetTime": RESET}]}]}, NOW) is None


def test_account_token_path(tmp_path):
    assert str(account_token_path(tmp_path, "antigravity_gemini_main")).endswith(
        "f3c3562a9fbf96915c33c1cefe626637858de223c1f66b706a3e65d8e9b23b67/antigravity-acp/acp_token.json")


def token_file(tmp_path):
    path = account_token_path(tmp_path, "account")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"client_id": "id", "client_secret": "secret", "refresh_token": "refresh-private",
                                "token_uri": "https://example.test/token", "project_id": "project"}))
    return path


def test_fetch_and_cache_and_unauthorized(tmp_path):
    token_file(tmp_path)
    calls = []
    status = [200]
    def post(url, body, headers):
        calls.append((url, body, headers))
        if url != QUOTA_URL:
            return 200, json.dumps({"access_token": "access-private", "expires_in": 3600}).encode()
        return status[0], json.dumps(summary()).encode()
    client = AgyQuotaClient(tmp_path, post, clock=lambda: 100)
    assert isinstance(client.fetch("account", NOW), Observation)
    assert parse_qs(calls[0][1].decode())["grant_type"] == ["refresh_token"]
    assert json.loads(calls[1][1]) == {"project": "project"}
    assert isinstance(client.fetch("account", NOW), Observation)
    assert len(calls) == 3
    status[0] = 401
    assert client.fetch("account", NOW) == "sign-in expired"
    status[0] = 200
    assert isinstance(client.fetch("account", NOW), Observation)
    assert len(calls) == 6


def test_fetch_errors(tmp_path):
    client = AgyQuotaClient(tmp_path, lambda *args: (400, b""))
    assert client.fetch("account", NOW) == "not signed in"
    path = token_file(tmp_path)
    path.write_text("{")
    assert client.fetch("account", NOW) == "not signed in"
    path.unlink()
    token_file(tmp_path)
    assert client.fetch("account", NOW) == "sign-in expired"
    client.http_post = lambda *args: (503, b"")
    assert client.fetch("account", NOW) == "quota fetch failed (HTTP 503)"
    def quota_error(url, body, headers):
        return (503, b"") if url == QUOTA_URL else (200, b'{"access_token":"private","expires_in":3600}')
    client.http_post = quota_error
    assert client.fetch("account", NOW) == "quota fetch failed (HTTP 503)"
    def fail(*args):
        raise OSError("refresh-private access-private")
    client.http_post = fail
    assert client.fetch("account", NOW) == "network unavailable"
    client.http_post = lambda *args: (200, b'{}')
    assert client.fetch("account", NOW) == "no 5h window reported"


def test_offline_mode(monkeypatch):
    monkeypatch.delenv("T3_TELEMETRY_OFFLINE", raising=False)
    assert offline_mode(True)
    assert not offline_mode(False)
    for value in ("1", "TRUE", "Yes"):
        monkeypatch.setenv("T3_TELEMETRY_OFFLINE", value)
        assert offline_mode(False)
    monkeypatch.setenv("T3_TELEMETRY_OFFLINE", "0")
    assert not offline_mode(False)


def test_poller_results_and_failures(tmp_path):
    from t3_telemetry.agy_quota import AgyQuotaPoller

    (tmp_path / "settings.json").write_text(json.dumps({"providerInstances": {
        "enabled": {"driver": "antigravity"},
        "disabled": {"driver": "antigravity", "enabled": False},
        "other": {"driver": "codex"},
    }}))
    observation = Observation(.4, NOW, NOW)
    class Client:
        value = observation
        calls = []
        def fetch(self, instance, now):
            self.calls.append(instance)
            if isinstance(self.value, Exception):
                raise self.value
            return self.value
    client = Client()
    poller = AgyQuotaPoller(tmp_path, client=client)
    assert poller.instances() == ["enabled"]
    assert poller.result("enabled") is None
    poller.poll_once()
    assert poller.version == 1 and poller.result("enabled").observation == observation
    assert poller.result("enabled").error is None
    client.value = "network unavailable"
    poller.poll_once()
    assert poller.version == 2 and poller.result("enabled").observation == observation
    assert poller.result("enabled").error == "network unavailable"
    client.value = RuntimeError("sensitive")
    poller.poll_once()
    assert poller.result("enabled").error == "quota fetch failed"
    assert client.calls == ["enabled"] * 3


def test_poller_start_stop(tmp_path):
    import time
    from t3_telemetry.agy_quota import AgyQuotaPoller

    poller = AgyQuotaPoller(tmp_path, interval=.01)
    poller.stop()  # Safe before start.
    start = time.monotonic()
    poller.start()
    poller.stop()
    assert time.monotonic() - start < 1
    assert not poller._thread.is_alive()
