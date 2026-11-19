"""Normalize provider quota observations for durable storage."""

from dataclasses import dataclass
from datetime import datetime, timezone

from t3_telemetry.limits import Observation

POOL_ALL = "all"
WINDOWS = ("5h", "weekly")
SOURCES = ("agy_poll", "live", "t3_log", "codex_rollout")


@dataclass(frozen=True, slots=True)
class QuotaReading:
    instance_id: str
    pool: str
    win: str
    used: float
    resets_at: datetime
    observed_at: datetime
    source: str
    bucket_id: str | None = None


def readings_from_observation(instance_id: str, obs: Observation, source: str,
                              pool: str = POOL_ALL) -> list[QuotaReading]:
    readings = []
    observed_at = obs.observed_at.astimezone(timezone.utc)
    if obs.resets_at > obs.observed_at:
        readings.append(QuotaReading(instance_id, pool, "5h", obs.used,
                                     obs.resets_at.astimezone(timezone.utc), observed_at, source))
    if obs.weekly_used is not None and obs.weekly_resets_at is not None:
        readings.append(QuotaReading(instance_id, pool, "weekly", obs.weekly_used,
                                     obs.weekly_resets_at.astimezone(timezone.utc), observed_at, source))
    return readings
