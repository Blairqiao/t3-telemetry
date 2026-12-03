import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from t3_telemetry.agy_quota import AgyQuotaClient, USAGE_ARGS, load_agy_config, offline_mode, parse_quota_summary
from t3_telemetry.limits import Observation

NOW = datetime(2026, 11, 9, 18, tzinfo=timezone.utc)
RESET = "2026-11-09T23:50:01Z"
RESET_DT = datetime.fromisoformat(RESET.replace("Z", "+00:00"))


def summary(remaining=1):
    return {"groups": [{"displayName": "Gemini Models", "buckets": [
        {"bucketId": "gemini-weekly", "window": "weekly", "resetTime": RESET, "remainingFraction": 1},
        {"bucketId": "gemini-5h", "window": "5h", "resetTime": RESET, "remainingFraction": remaining},
    ]}]}


def agy_usage(gemini=0.95, third_party=1):
    """The shape of `agy -p /usage --output-format json` (trimmed)."""
    return {"status": "SUCCESS", "response": "...", "command": {"name": "usage", "data": {"groups": [
        {"name": "Gemini Models", "buckets": [
            {"id": "gemini-weekly", "window": "weekly", "remaining_fraction": .78, "reset_time": RESET},
            {"id": "gemini-5h", "window": "5h", "remaining_fraction": gemini, "reset_time": RESET}]},
        {"name": "Claude and GPT models", "buckets": [
            {"id": "3p-5h", "window": "5h", "remaining_fraction": third_party, "reset_time": RESET}]},
    ]}}}


def test_parse_quota_summary():
    data = summary()
    assert parse_quota_summary(data, NOW) == Observation(0.0, RESET_DT, NOW, 0.0, RESET_DT)
    del data["groups"][0]["buckets"][1]["remainingFraction"]
    assert parse_quota_summary(data, NOW).used == 1.0
    data = summary(.8)
    data["groups"][0]["buckets"].append({"bucketId": "gemini-alt-5h", "resetTime": RESET, "remainingFraction": .3})
    assert parse_quota_summary(data, NOW).used == pytest.approx(.7)
    data["groups"][0]["buckets"][0]["remainingFraction"] = .4
    assert parse_quota_summary(data, NOW).weekly_used == pytest.approx(.6)
    assert parse_quota_summary({"groups": [{"buckets": [{"window": "weekly", "resetTime": RESET}]}]}, NOW) == Observation(0.0, NOW, NOW, 1.0, RESET_DT)


def test_parse_agy_snake_case():
    obs = parse_quota_summary(agy_usage(gemini=.6)["command"]["data"], NOW)
    assert obs.used == pytest.approx(.4) and obs.resets_at == RESET_DT
    assert obs.weekly_used == pytest.approx(.22) and obs.weekly_resets_at == RESET_DT


def test_argon_bucket_counts_toward_the_shared_gemini_quota():
    data = agy_usage(gemini=.6)["command"]["data"]
    data["groups"][0]["buckets"].append(
        {"id": "gemini-argon-wtu-weekly", "window": "weekly", "remaining_fraction": .1, "reset_time": RESET})
    assert parse_quota_summary(data, NOW).weekly_used == pytest.approx(.9)


def test_third_party_group_is_excluded():
    data = agy_usage(gemini=.6, third_party=0)["command"]["data"]
    data["groups"][1]["buckets"].append({
        "id": "3p-weekly", "window": "weekly", "remaining_fraction": 0, "reset_time": RESET
    })
    obs = parse_quota_summary(data, NOW)
    assert obs.used == pytest.approx(.4)
    assert obs.weekly_used == pytest.approx(.22)


def settings(t3, *instances):
    t3.mkdir(parents=True, exist_ok=True)
    (t3 / "settings.json").write_text(json.dumps({"providerInstances": {
        i: {"driver": "antigravity"} for i in instances}}))


def recording_runner(result):
    calls = []
    def run(argv, env, cwd, timeout):
        calls.append((argv, env["HOME"]))
        if isinstance(result, BaseException):
            raise result
        return result
    return run, calls


def test_fetch_runs_agy_with_mapped_home(tmp_path, monkeypatch):
    settings(tmp_path / "t3", "main", "secondary")
    second = tmp_path / "agy-2"
    second.mkdir()
    unlocked = []
    monkeypatch.setattr("t3_telemetry.agy_quota._unlock_keychain", unlocked.append)
    run, calls = recording_runner((0, json.dumps(agy_usage(gemini=.25)), ""))
    client = AgyQuotaClient(tmp_path / "t3", run, homes={"main": Path.home(), "secondary": second}, binary="/bin/agy")
    assert client.fetch("main", NOW) == Observation(.75, RESET_DT, NOW, pytest.approx(.22), RESET_DT)
    assert client.fetch("secondary", NOW).used == pytest.approx(.75)
    assert calls == [(["/bin/agy", *USAGE_ARGS], str(Path.home())), (["/bin/agy", *USAGE_ARGS], str(second))]
    assert unlocked == [second]  # Only the isolated HOME's keychain.


def test_home_defaults_only_for_a_single_account(tmp_path):
    run, calls = recording_runner((0, json.dumps(agy_usage()), ""))
    settings(tmp_path, "only")
    client = AgyQuotaClient(tmp_path, run, homes={}, binary="/bin/agy")
    assert isinstance(client.fetch("only", NOW), Observation) and calls[0][1] == str(Path.home())
    settings(tmp_path, "a", "b")
    assert client.fetch("a", NOW) == "no agy HOME configured"
    assert len(calls) == 1


@pytest.mark.parametrize("result, expected", [
    ((1, "", "Authentication required. Please visit the URL to log in"), "not signed in"),
    ((2, "boom", ""), "agy failed (exit 2)"),
    ((0, "not json", ""), "unexpected agy output"),
    ((0, json.dumps({"status": "SUCCESS", "command": "usage"}), ""), "unexpected agy output"),
    ((0, json.dumps({"command": {"data": {"groups": []}}}), ""), "no quota window reported"),
    (subprocess.TimeoutExpired("agy", 30), "agy timed out"),
    (FileNotFoundError(), "agy not installed"),
    (PermissionError(), "agy failed to start"),
])
def test_fetch_errors(tmp_path, result, expected):
    settings(tmp_path, "only")
    run, _ = recording_runner(result)
    assert AgyQuotaClient(tmp_path, run, homes={}, binary="/bin/agy").fetch("only", NOW) == expected


def test_fetch_missing_home_and_binary(tmp_path, monkeypatch):
    settings(tmp_path, "only")
    run, calls = recording_runner((0, "{}", ""))
    client = AgyQuotaClient(tmp_path, run, homes={"only": tmp_path / "nope"}, binary="/bin/agy")
    assert client.fetch("only", NOW) == "agy HOME missing"
    monkeypatch.setattr("t3_telemetry.agy_quota.find_agy", lambda override=None: None)
    assert AgyQuotaClient(tmp_path, run, homes={}).fetch("only", NOW) == "agy not installed"
    assert calls == []


def test_load_agy_config(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    monkeypatch.setenv("T3_TELEMETRY_CONFIG", str(cfg))
    assert load_agy_config() == ({}, None)
    cfg.write_text('[antigravity]\nbinary = "~/bin/agy"\n[antigravity.homes]\n'
                   'main = "~"\nsecondary = "~/.config/agent-ping/homes/agy-2"\nbad = 3\n')
    homes, binary = load_agy_config()
    assert homes == {"main": Path.home(), "secondary": Path.home() / ".config/agent-ping/homes/agy-2"}
    assert binary == "~/bin/agy"  # Expanded later by find_agy.
    cfg.write_text("not = [toml")
    assert load_agy_config() == ({}, None)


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


@pytest.mark.parametrize("camel_case", [False, True])
@pytest.mark.parametrize("third_party", [False, True])
def test_exhausted_weekly_with_disabled_five_hour(tmp_path, camel_case, third_party):
    data = agy_usage()["command"]["data"]
    gemini = data["groups"][0]["buckets"]
    gemini[0]["remaining_fraction"] = 0
    # Even a disabled bucket with a reset must not contribute a reading.
    gemini[1].update(disabled=True, remaining_fraction=0)
    if not third_party:
        data["groups"] = data["groups"][:1]
    if camel_case:
        keys = {"id": "bucketId", "reset_time": "resetTime", "remaining_fraction": "remainingFraction"}
        for group in data["groups"]:
            group["buckets"] = [{keys.get(k, k): v for k, v in b.items()} for b in group["buckets"]]
    run, _ = recording_runner((0, json.dumps({"command": {"data": data}}), ""))
    client = AgyQuotaClient(tmp_path, run, homes={"main": Path.home()}, binary="/bin/agy")
    obs = client.fetch("main", NOW)
    assert obs == Observation(0.0, NOW, NOW, 1.0, RESET_DT)


@pytest.mark.parametrize("group,expected", [
    ({"name": "Gemini Models", "buckets": [{"id": "gemini-argon-wtu-weekly"}]}, "gemini"),
    ({"displayName": "CLAUDE and GPT models"}, "3p"),
    ({"name": "Gemini", "buckets": [{"bucketId": "3p-5h"}]}, "3p"),
    ({"name": "Gemini Models (preview)"}, "gemini"),
    ({"name": "Gemini"}, "gemini"),
    ({"buckets": [{"id": "gemini-5h"}]}, "gemini"),
    ({"name": "  Other / Special Models "}, "other-special-models"),
    ({"buckets": [None, {"id": 123}]}, "unknown"),
])
def test_agy_pool(group, expected):
    from t3_telemetry.agy_quota import agy_pool

    assert agy_pool(group) == expected


def test_parse_all_agy_buckets_and_fetch(tmp_path):
    from t3_telemetry.agy_quota import parse_quota_buckets

    payload = agy_usage(gemini=1)
    data = payload["command"]["data"]
    gemini, third_party = data["groups"]
    gemini["buckets"][0]["remaining_fraction"] = 0.840200662612915
    gemini["buckets"].extend([
        {"id": "gemini-disabled-5h", "disabled": True, "reset_time": RESET},
        {"id": "gemini-invalid-5h", "reset_time": "invalid"},
    ])
    third_party["buckets"].append({
        "id": "3p-weekly", "window": "weekly", "remaining_fraction": 1, "reset_time": RESET,
    })
    data["groups"].append({"name": "Gemini 4 Argon", "buckets": [{
        "id": "gemini-argon-wtu-weekly", "window": "weekly", "remaining_fraction": 0.8669726848602295,
        "reset_time": RESET,
    }]})
    readings = parse_quota_buckets(data, "agy-main", NOW)
    assert [(r.pool, r.win, r.bucket_id) for r in readings] == [
        ("gemini", "weekly", "gemini-weekly"),
        ("gemini", "5h", "gemini-5h"),
        ("3p", "5h", "3p-5h"),
        ("3p", "weekly", "3p-weekly"),
    ]  # the less-used Argon weekly bucket shares gemini/weekly and would collide in the store
    assert readings[0].used == pytest.approx(1 - 0.840200662612915, abs=1e-12)
    assert all(r.source == "agy_poll" and r.instance_id == "agy-main"
               and r.observed_at == NOW and r.resets_at == RESET_DT for r in readings)
    run, _ = recording_runner((0, json.dumps(payload), ""))
    client = AgyQuotaClient(tmp_path, run, homes={"agy-main": Path.home()}, binary="/bin/agy")
    assert client.fetch("agy-main", NOW).readings == tuple(readings)
    data["groups"][-1]["buckets"][0]["remaining_fraction"] = 0.5
    assert [r.bucket_id for r in parse_quota_buckets(data, "agy-main", NOW)][0] == "gemini-argon-wtu-weekly"


def test_poller_callback_runs_for_successes_outside_lock(tmp_path):
    from t3_telemetry.agy_quota import AgyQuotaPoller

    observation = Observation(0.4, RESET_DT, NOW)

    class Client:
        def fetch(self, instance, now):
            return "unavailable" if instance == "failed" else observation

    calls = []

    def on_result(instance, obs):
        assert poller.result(instance).observation == obs
        calls.append((instance, obs))
        if instance == "first":
            raise RuntimeError("store unavailable")

    client = Client()
    poller = AgyQuotaPoller(tmp_path, client=client,
                           live={i: client for i in ("first", "failed", "last")}, on_result=on_result)
    poller.poll_once()
    assert calls == [("first", observation), ("last", observation)]
    assert poller.version == 1


def test_fetch_sets_noop_browser(tmp_path, monkeypatch):
    from t3_telemetry.agy_quota import NOOP_BROWSER

    monkeypatch.setenv("BROWSER", "/usr/bin/open")
    settings(tmp_path, "only")
    seen_env = {}

    def run(argv, env, cwd, timeout):
        seen_env.update(env)
        return 0, json.dumps(agy_usage()), ""

    client = AgyQuotaClient(tmp_path, run, homes={"only": Path.home()}, binary="/bin/agy")
    assert isinstance(client.fetch("only", NOW), Observation)
    assert seen_env["BROWSER"] == NOOP_BROWSER


def test_poller_pauses_while_display_asleep_and_resumes_on_wake(tmp_path):
    import threading
    import time
    from t3_telemetry.agy_quota import AgyQuotaPoller

    settings(tmp_path, "only")
    asleep = True
    polled = threading.Event()
    calls = []

    class Client:
        def fetch(self, instance, now):
            calls.append(instance)
            polled.set()
            return Observation(0.2, RESET_DT, NOW)

    poller = AgyQuotaPoller(
        tmp_path,
        client=Client(),
        interval=60.0,
        display_asleep=lambda: asleep,
        sleep_check_interval=0.01,
    )
    poller.start()
    try:
        time.sleep(0.05)
        assert calls == []
        assert poller.version == 0
        asleep = False
        assert polled.wait(timeout=1.0)
        assert calls == ["only"]
    finally:
        poller.stop()


def test_poller_treats_display_check_error_as_awake(tmp_path):
    import threading
    from t3_telemetry.agy_quota import AgyQuotaPoller

    settings(tmp_path, "only")
    polled = threading.Event()

    class Client:
        def fetch(self, instance, now):
            polled.set()
            return Observation(0.2, RESET_DT, NOW)

    def broken_check():
        raise RuntimeError("cg unavailable")

    poller = AgyQuotaPoller(
        tmp_path,
        client=Client(),
        interval=60.0,
        display_asleep=broken_check,
        sleep_check_interval=0.01,
    )
    poller.start()
    try:
        assert polled.wait(timeout=1.0)
    finally:
        poller.stop()


def test_is_display_asleep_non_darwin(monkeypatch):
    from t3_telemetry.agy_quota import is_display_asleep

    monkeypatch.setattr("t3_telemetry.agy_quota.sys.platform", "linux")
    assert is_display_asleep() is False


def test_is_on_battery(monkeypatch):
    import t3_telemetry.agy_quota as quota

    monkeypatch.setattr(quota.sys, "platform", "linux")
    assert not quota.is_on_battery()
    monkeypatch.setattr(quota.sys, "platform", "darwin")

    class Estimate:
        value = -2.0
        def __call__(self):
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    class Library:
        IOPSGetTimeRemainingEstimate = Estimate()

    lib = Library()
    monkeypatch.setattr(quota, "_iokit_loaded", False)
    monkeypatch.setattr(quota, "_iokit_lib", None)
    monkeypatch.setattr(quota.ctypes.util, "find_library", lambda name: "IOKit")
    monkeypatch.setattr(quota.ctypes.cdll, "LoadLibrary", lambda path: lib)
    assert not quota.is_on_battery()
    for value in (3600.0, -1.0):
        lib.IOPSGetTimeRemainingEstimate.value = value
        assert quota.is_on_battery()
    lib.IOPSGetTimeRemainingEstimate.value = RuntimeError()
    assert not quota.is_on_battery()


def test_poller_effective_interval(tmp_path):
    from t3_telemetry.agy_quota import AgyQuotaPoller

    battery = False
    poller = AgyQuotaPoller(tmp_path, interval=10, unfocused_interval=30, idle_interval=40,
                            on_battery=lambda: battery)
    assert poller.effective_interval() == 10
    poller.set_active(False)
    assert poller.effective_interval() == 10  # focused: someone is reading the numbers
    poller.set_active(True)
    poller.set_focused(False)
    assert poller.effective_interval() == 30
    poller.set_active(False)
    assert poller.effective_interval() == 40
    battery = True
    assert poller.effective_interval() == 80
    poller.set_focused(True)
    poller.set_active(True)
    assert poller.effective_interval() == 20
    poller._on_battery = lambda: 1 / 0
    assert poller.effective_interval() == 10


@pytest.mark.parametrize("state", ["focused", "active"])
def test_poller_wakes_when_state_restored(tmp_path, state):
    import threading
    import time
    from t3_telemetry.agy_quota import AgyQuotaPoller

    first = threading.Event()
    second = threading.Event()
    calls = []
    poller = AgyQuotaPoller(tmp_path, interval=0.05, unfocused_interval=10, idle_interval=10,
                            on_battery=lambda: False)
    def poll():
        calls.append(1)
        (first if len(calls) == 1 else second).set()
    poller.poll_once = poll
    setter = getattr(poller, "set_" + state)
    if state == "active":
        # Idle stretches the interval only while unfocused; leave unfocused alone fast.
        poller.unfocused_interval = 0.05
        poller.set_focused(False)
    setter(False)
    poller.start()
    try:
        assert first.wait(1)
        time.sleep(0.1)
        assert not second.is_set()
        setter(True)
        assert second.wait(0.5)
    finally:
        poller.stop()


def test_poller_skips_rounds_while_another_poller_keeps_the_store_current(tmp_path):
    import threading
    from t3_telemetry.agy_quota import AgyQuotaPoller

    hub_running = True
    checked = threading.Event()
    polled = threading.Event()

    def defer():
        checked.set()
        return hub_running

    poller = AgyQuotaPoller(tmp_path, interval=0.02, on_battery=lambda: False, defer=defer,
                            display_asleep=lambda: False)
    poller.poll_once = polled.set
    poller.start()
    try:
        assert checked.wait(1)
        assert not polled.wait(0.1)
        hub_running = False
        assert polled.wait(1)
    finally:
        poller.stop()
    assert not AgyQuotaPoller(tmp_path, defer=lambda: 1 / 0).deferred()
