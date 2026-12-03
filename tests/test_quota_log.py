import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from t3_telemetry.limits import Observation
from t3_telemetry.quota_log import (
    QuotaReading, ingest_quota_files, mark_quota_poll, quota_poll_running, readings_from_observation,
    record_observation,
)
from t3_telemetry.store import TelemetryStore, utc_iso


NOW = datetime(2026, 11, 18, 12, tzinfo=timezone.utc)
FIVE_HOUR_RESET = NOW + timedelta(hours=5)
WEEKLY_RESET = NOW + timedelta(days=7)


def test_readings_from_observation_keeps_both_windows_and_precision():
    obs = Observation(0.123456789012345, FIVE_HOUR_RESET, NOW, 0.0, WEEKLY_RESET)
    readings = readings_from_observation("codex", obs, "live")
    assert readings == [
        QuotaReading("codex", "all", "5h", obs.used, FIVE_HOUR_RESET, NOW, "live"),
        QuotaReading("codex", "all", "weekly", 0.0, WEEKLY_RESET, NOW, "live"),
    ]
    assert replace(obs, readings=tuple(readings)) == obs


def test_readings_from_observation_skips_expired_placeholder():
    obs = Observation(0.0, NOW, NOW, 0.2, WEEKLY_RESET)
    assert readings_from_observation("agy", obs, "agy_poll", "gemini") == [
        QuotaReading("agy", "gemini", "weekly", 0.2, WEEKLY_RESET, NOW, "agy_poll"),
    ]


@pytest.mark.parametrize("weekly_used,weekly_reset", [(None, None), (0.2, None), (None, WEEKLY_RESET)])
def test_readings_from_observation_requires_both_weekly_fields(weekly_used, weekly_reset):
    obs = Observation(0.1, FIVE_HOUR_RESET, NOW, weekly_used, weekly_reset)
    assert [r.win for r in readings_from_observation("codex", obs, "live")] == ["5h"]


def _claude_line():
    record = {
        "providerSessionId": "provider-session:provider-instance:claudeAgent:thread:abc:def",
        "event": {"payload": {"type": "rate_limit_event", "rate_limit_info": {"unifiedWindows": {
            "five_hour": {"utilization": 0.04, "resetsAt": FIVE_HOUR_RESET.timestamp()},
            "seven_day": {"utilization": 0.22, "resetsAt": WEEKLY_RESET.timestamp()},
        }}}},
    }
    return f"[{utc_iso(NOW)}] NTIVE: {json.dumps(record)}\n"


def _rollout_line(observed, used=24.0, weekly=13.0):
    return json.dumps({"timestamp": utc_iso(observed), "type": "event_msg", "payload": {
        "type": "token_count", "rate_limits": {
            "primary": {"used_percent": used, "window_minutes": 300, "resets_at": FIVE_HOUR_RESET.timestamp()},
            "secondary": {"used_percent": weekly, "window_minutes": 10080, "resets_at": WEEKLY_RESET.timestamp()},
        },
    }}) + "\n"


def test_ingest_quota_files_backfills_and_resumes_after_reopen(tmp_path):
    t3_dir = tmp_path / "t3"
    codex_dir = tmp_path / "codex"
    log = t3_dir / "logs/provider/events.claude.log"
    rollout = codex_dir / "2026/11/18/rollout-example.jsonl"
    for path in (log, rollout):
        path.parent.mkdir(parents=True)
    log.write_text(_claude_line())
    invalid = json.loads(_rollout_line(NOW))
    invalid["timestamp"] = 10 ** 30
    rollout.write_text(_rollout_line(NOW) + json.dumps(invalid) + "\n"
                       + _rollout_line(NOW + timedelta(seconds=1)))
    db_path = tmp_path / "store.db"
    store = TelemetryStore(db_path)
    assert ingest_quota_files(store, t3_dir, [codex_dir]) == 6
    assert [(r["instance_id"], r["pool"], r["win"], r["source"], r["used"]) for r in store.quota_readings()] == [
        ("claudeAgent", "all", "5h", "t3_log", 0.04),
        ("claudeAgent", "all", "weekly", "t3_log", 0.22),
        ("codex", "all", "5h", "codex_rollout", 0.24),
        ("codex", "all", "5h", "codex_rollout", 0.24),
        ("codex", "all", "weekly", "codex_rollout", 0.13),
        ("codex", "all", "weekly", "codex_rollout", 0.13),
    ]
    store.close()

    store = TelemetryStore(db_path)
    assert ingest_quota_files(store, t3_dir, [codex_dir]) == 0
    offset = rollout.stat().st_size
    appended = _rollout_line(NOW + timedelta(seconds=2), 25.0)
    with rollout.open("a") as file:
        file.write(appended[:-1])
    assert ingest_quota_files(store, t3_dir, [codex_dir]) == 0
    assert store.get_quota_file(rollout)[2] == offset
    with rollout.open("a") as file:
        file.write("\n")
    assert ingest_quota_files(store, t3_dir, [codex_dir]) == 2
    assert store.get_quota_file(rollout)[2] == rollout.stat().st_size

    rollout.write_text(_rollout_line(NOW + timedelta(seconds=3), 26.0))
    assert ingest_quota_files(store, t3_dir, [codex_dir]) == 2
    assert store.get_quota_file(rollout)[2] == rollout.stat().st_size
    assert len(store.quota_readings()) == 10
    store.close()


def test_record_observation_prefers_attached_buckets(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    bucket = QuotaReading("agy-main", "argon", "weekly", 0.12, WEEKLY_RESET, NOW, "agy_poll", "argon-weekly")
    obs = Observation(0.8, FIVE_HOUR_RESET, NOW, readings=(bucket,))
    assert record_observation(store, "agy-main", obs) == 1
    assert record_observation(store, "codex", Observation(0.24, FIVE_HOUR_RESET, NOW)) == 1
    assert [(r["instance_id"], r["pool"], r["win"], r["source"], r["bucket_id"]) for r in store.quota_readings()] == [
        ("agy-main", "argon", "weekly", "agy_poll", "argon-weekly"),
        ("codex", "all", "5h", "live", None),
    ]
    store.close()


def test_live_readings_with_jittered_resets_dedupe(tmp_path):
    """Claude's /usage reports one reset a second or so apart from poll to poll."""
    from t3_telemetry.quota_log import whole_second

    store = TelemetryStore(tmp_path / "store.db")
    jitters = (0.98, 0.02, -0.4, 0.61)
    for minute, jitter in enumerate(jitters):
        record_observation(store, "claudeAgent", Observation(
            0.07, FIVE_HOUR_RESET + timedelta(seconds=jitter), NOW + timedelta(minutes=minute),
            0.4, WEEKLY_RESET + timedelta(seconds=-jitter),
        ))
    rows = store.quota_readings()
    assert [(row["win"], row["resets_at"]) for row in rows] == [
        ("5h", utc_iso(FIVE_HOUR_RESET + timedelta(seconds=1))), ("weekly", utc_iso(WEEKLY_RESET - timedelta(seconds=1))),
    ]
    assert whole_second(FIVE_HOUR_RESET + timedelta(seconds=0.4)) == FIVE_HOUR_RESET
    store.close()


def test_quota_poll_heartbeat_goes_stale(tmp_path):
    store = TelemetryStore(tmp_path / "store.db")
    assert not quota_poll_running(store, NOW) and not quota_poll_running(None, NOW)
    mark_quota_poll(store, NOW)
    assert quota_poll_running(store, NOW + timedelta(minutes=2))
    assert not quota_poll_running(store, NOW + timedelta(minutes=4))
    assert not quota_poll_running(store, NOW - timedelta(minutes=1))  # a clock that went backwards
    store.close()


def test_tracker_heartbeat_goes_stale_after_a_minute(tmp_path):
    from t3_telemetry.quota_log import mark_tracker, tracker_running

    store = TelemetryStore(tmp_path / "store.db")
    assert not tracker_running(store, NOW)
    mark_tracker(store, NOW)
    assert tracker_running(store, NOW + timedelta(seconds=50))
    assert not tracker_running(store, NOW + timedelta(seconds=70))
    store.close()
