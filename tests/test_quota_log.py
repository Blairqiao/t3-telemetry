from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from t3_telemetry.limits import Observation
from t3_telemetry.quota_log import QuotaReading, readings_from_observation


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
