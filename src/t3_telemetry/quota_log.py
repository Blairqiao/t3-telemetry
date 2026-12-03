"""Normalize provider quota observations for durable storage."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from t3_telemetry.limits import (
    Observation,
    _CODEX_MARKERS_B,
    _T3_MARKERS_B,
    parse_codex_rollout_line,
    parse_t3_log_line,
)
from t3_telemetry.store import TelemetryStore, utc_iso

POOL_ALL = "all"
WINDOWS = ("5h", "weekly")
SOURCES = ("agy_poll", "live", "t3_log", "codex_rollout")
# --quota-poll stamps this each round; other processes reading the same store skip their
# own CLI polls while it is fresh instead of running every CLI twice a minute.
POLL_HEARTBEAT_KEY = "quota_poll_heartbeat"
POLL_HEARTBEAT_MAX_AGE = timedelta(minutes=3)
# --headless stamps this after each session sync, every few seconds.
TRACKER_HEARTBEAT_KEY = "tracker_heartbeat"
TRACKER_HEARTBEAT_MAX_AGE = timedelta(minutes=1)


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
    host: str | None = None  # None: polled on this machine; else the host a synced reading came from


def whole_second(moment: datetime) -> datetime:
    """Round to the nearest second: live clients report one reset with sub-second jitter."""
    moment = moment.astimezone(timezone.utc)
    return (moment + timedelta(microseconds=500_000)).replace(microsecond=0)


def readings_from_observation(instance_id: str, obs: Observation, source: str,
                              pool: str = POOL_ALL) -> list[QuotaReading]:
    readings = []
    observed_at = obs.observed_at.astimezone(timezone.utc)
    if obs.resets_at > obs.observed_at:
        readings.append(QuotaReading(instance_id, pool, "5h", obs.used,
                                     whole_second(obs.resets_at), observed_at, source))
    if obs.weekly_used is not None and obs.weekly_resets_at is not None:
        readings.append(QuotaReading(instance_id, pool, "weekly", obs.weekly_used,
                                     whole_second(obs.weekly_resets_at), observed_at, source))
    return readings


def record_observation(store: TelemetryStore, instance_id: str, obs: Observation) -> int:
    """Persist the attached buckets or derive the windows reported by a live client."""
    return store.insert_quota_readings(obs.readings or readings_from_observation(instance_id, obs, "live"))


def _ingest_quota_file(store: TelemetryStore, path: Path, source: str) -> int:
    try:
        stat = path.stat()
        size, mtime = stat.st_size, stat.st_mtime_ns
        previous = store.get_quota_file(path)
        if previous and previous[:2] == (size, mtime):
            return 0
        offset = previous[2] if previous and size >= previous[2] else 0
        markers = _T3_MARKERS_B if source == "t3_log" else _CODEX_MARKERS_B
        readings = []
        with path.open("rb") as file:
            file.seek(offset)
            while offset < size:
                raw = file.readline(size - offset)
                if not raw.endswith(b"\n"):
                    break
                offset += len(raw)
                if not any(m in raw for m in markers):
                    continue
                line = raw.decode("utf-8", errors="replace")
                try:
                    if source == "t3_log":
                        parsed = parse_t3_log_line(line)
                    else:
                        obs = parse_codex_rollout_line(line)
                        parsed = ("codex", obs) if obs is not None else None
                    if parsed is not None:
                        instance_id, obs = parsed
                        readings.extend(readings_from_observation(instance_id, obs, source))
                except (OSError, OverflowError, ValueError):
                    # An out-of-range timestamp can fail before the parser returns an observation.
                    continue
    except OSError:
        return 0

    inserted = store.insert_quota_readings(readings, min_gap_seconds=0)
    # Write the checkpoint after insertion so a retry can safely replay the batch.
    store.set_quota_file(path, size, mtime, offset)
    return inserted


def ingest_quota_files(store: TelemetryStore, t3_dir: Path, codex_dirs: list[Path]) -> int:
    """Backfill quota history and resume reading file tails from persisted offsets."""
    logs = (t3_dir / "logs" / "provider").glob("events.*")
    inserted = sum(_ingest_quota_file(store, path, "t3_log") for path in logs)
    for root in codex_dirs:
        inserted += sum(_ingest_quota_file(store, path, "codex_rollout")
                        for path in root.rglob("rollout-*.jsonl"))
    return inserted


def mark_quota_poll(store: TelemetryStore, now: datetime | None = None) -> None:
    store.set_meta(POLL_HEARTBEAT_KEY, utc_iso(now or datetime.now(timezone.utc)))


def quota_poll_running(store: TelemetryStore | None, now: datetime | None = None) -> bool:
    """Whether a --quota-poll or --headless process stamped this store within ``POLL_HEARTBEAT_MAX_AGE``."""
    return _heartbeat_fresh(store, POLL_HEARTBEAT_KEY, POLL_HEARTBEAT_MAX_AGE, now)


def mark_tracker(store: TelemetryStore, now: datetime | None = None) -> None:
    store.set_meta(TRACKER_HEARTBEAT_KEY, utc_iso(now or datetime.now(timezone.utc)))


def tracker_running(store: TelemetryStore | None, now: datetime | None = None) -> bool:
    """Whether a --headless process synced session files into this store within the last minute."""
    return _heartbeat_fresh(store, TRACKER_HEARTBEAT_KEY, TRACKER_HEARTBEAT_MAX_AGE, now)


def _heartbeat_fresh(store: TelemetryStore | None, key: str, max_age: timedelta,
                     now: datetime | None) -> bool:
    if store is None:
        return False
    try:
        stamp = store.get_meta(key)
    except Exception:
        return False
    if not stamp:
        return False
    try:
        last = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return False
    age = (now or datetime.now(timezone.utc)) - last
    return timedelta(0) <= age <= max_age
