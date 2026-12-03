"""Current 5-hour and weekly rate-limit windows per provider account.

Sources, newest observation wins per account:

- Claude: ``rate_limit_event`` messages in T3's provider logs
  (``<t3-dir>/logs/provider/events.*.log``), which carry the five-hour
  utilization and reset time. Claude Code's own transcripts only record the
  window when a request is rejected, so they add a 100% reading at most.
- Codex: ``rate_limits`` on ``token_count`` events in rollout files, and
  ``account/rateLimits/updated`` notifications in T3's provider logs.
- Antigravity: ``agy -p /usage`` per account, run in the background by
  ``agy_quota.AgyQuotaPoller`` (one HOME per account, see that module).
- Live: the same poller asks Claude Code and Codex directly
  (``live_limits``), because files go quiet between requests while the
  server-side window keeps running. The newer of a file and a live reading wins.

Each reading carries the weekly window too when the source reports one
(Claude ``seven_day`` / ``weekly_all``, Codex's 10080-minute window, agy's
``weekly`` buckets). A newer reading without one keeps the previous weekly
window while that window is still running.

A 5h window lasts five hours, so a file not modified in the last five hours can't
describe the current one and is skipped. Files are read incrementally: each
refresh parses only the bytes appended since the last one.

Usage inside one window only grows, but the sources disagree briefly: agy's
server alternates between a fresh and a stale replica, and Claude's live
``/usage`` and its log events round the same window a point apart. A row
therefore shows the highest reading of its window from the last
``HOLD`` minutes instead of whichever reading arrived last.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator

from t3_telemetry import paths
from t3_telemetry.providers import FAMILY_LABELS, provider_key

if TYPE_CHECKING:
    from t3_telemetry.agy_quota import AgyQuotaPoller
    from t3_telemetry.store import TelemetryStore
    from t3_telemetry.quota_log import QuotaReading

WINDOW = timedelta(hours=5)
WINDOW_MINUTES = 300
WEEK_MINUTES = 7 * 24 * 60
# How long a higher reading of the same window outranks a lower, newer one.
HOLD = timedelta(minutes=15)
# Sources report the same window reset a few seconds or milliseconds apart.
SAME_RESET = timedelta(seconds=120)
OFFLINE_NOTE = "off (--offline)"
FETCHING_NOTE = "fetching…"

# Cheap substring checks before a line is parsed as JSON.
_T3_MARKERS = ('"rate_limit_event"', '"account/rateLimits/updated"')
_CODEX_MARKER = '"rate_limits"'
_CLAUDE_MARKER = '"rate_limit_info"'
_T3_MARKERS_B = (b'"rate_limit_event"', b'"account/rateLimits/updated"')
_CODEX_MARKERS_B = (b'"rate_limits"',)
_CLAUDE_MARKERS_B = (b'"rate_limit_info"',)
_INSTANCE_RE = re.compile(r"provider-instance:([^:]+):")
_LINE_TS_RE = re.compile(r"^\[([^\]]+)\]")
# Never buffer more than this from one file in one refresh.
_MAX_READ = 64 * 1024 * 1024
# Instances shown even before any reading, when their harness is installed.
_DEFAULT_INSTANCES = (("claudeAgent", "claude"), ("codex", "codex"))


@dataclass(frozen=True, slots=True)
class Observation:
    used: float  # fraction of the 5h window used, 0..1
    resets_at: datetime
    observed_at: datetime
    weekly_used: float | None = None  # fraction of the weekly window used, 0..1
    weekly_resets_at: datetime | None = None
    readings: tuple["QuotaReading", ...] = field(default=(), compare=False)

    def with_weekly_from(self, other: "Observation | None") -> "Observation":
        """Keep ``other``'s weekly window when this reading has none and that one is still running."""
        if (self.weekly_used is not None or other is None or other.weekly_used is None
                or other.weekly_resets_at is None or other.weekly_resets_at <= self.observed_at):
            return self
        return replace(self, weekly_used=other.weekly_used, weekly_resets_at=other.weekly_resets_at)


@dataclass(frozen=True, slots=True)
class LimitRow:
    instance_id: str
    provider: str
    label: str
    used: float | None = None
    resets_at: datetime | None = None
    observed_at: datetime | None = None
    note: str | None = None
    weekly_used: float | None = None
    weekly_resets_at: datetime | None = None

    def is_current(self, now: datetime) -> bool:
        return self.used is not None and self.resets_at is not None and self.resets_at > now

    def weekly_current(self, now: datetime) -> bool:
        return self.weekly_used is not None and self.weekly_resets_at is not None and self.weekly_resets_at > now

    def to_dict(self, now: datetime) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "provider": self.provider,
            "label": self.label,
            "used_percent": round(self.used * 100, 1) if self.is_current(now) else None,
            "resets_at": _iso(self.resets_at),
            "observed_at": _iso(self.observed_at),
            "state": self.state(now),
            "weekly_used_percent": round(self.weekly_used * 100, 1) if self.weekly_current(now) else None,
            "weekly_resets_at": _iso(self.weekly_resets_at),
            "note": self.note,
        }

    def state(self, now: datetime) -> str:
        if self.note:
            return "unavailable"
        if self.used is None:
            return "no_data"
        return "current" if self.is_current(now) else "reset"


def _iso(value: datetime | None) -> str | None:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z") if value else None


def _parse_ts(value: Any) -> datetime | None:
    if isinstance(value, (int, float)):
        # Seconds, or milliseconds for anything past the year 33658.
        return datetime.fromtimestamp(value / 1000 if value > 1e12 else value, tz=timezone.utc)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def utc_since(moment: datetime) -> str:
    """The store's timestamp format, for ``observed_at >= ?`` queries."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _fraction(value: Any, scale: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(0.0, min(1.0, value / scale))


def _five_hour_window(limits: Any, minutes_key: str, used_key: str, resets_key: str,
                      minutes: int = WINDOW_MINUTES) -> tuple[float, datetime] | None:
    """Pick the 300-minute (or ``minutes``) window out of a Codex ``primary``/``secondary`` pair."""
    if not isinstance(limits, dict):
        return None
    for name in ("primary", "secondary"):
        w = limits.get(name)
        if isinstance(w, dict) and w.get(minutes_key) == minutes:
            used = _fraction(w.get(used_key), 100.0)
            resets = _parse_ts(w.get(resets_key))
            if used is not None and resets is not None:
                return used, resets
    return None


def _codex_observation(limits: Any, minutes_key: str, used_key: str, resets_key: str,
                       observed: datetime) -> Observation | None:
    """The 5h window of a Codex ``rateLimits`` object, plus its weekly window when present."""
    found = _five_hour_window(limits, minutes_key, used_key, resets_key)
    if found is None:
        return None
    weekly = _five_hour_window(limits, minutes_key, used_key, resets_key, WEEK_MINUTES)
    return Observation(found[0], found[1], observed,
                       weekly[0] if weekly else None, weekly[1] if weekly else None)


def _claude_weekly(info: dict) -> tuple[float | None, datetime | None]:
    windows = info.get("unifiedWindows")
    window = windows.get("seven_day") if isinstance(windows, dict) else None
    if isinstance(window, dict):
        used = _fraction(window.get("utilization"), 1.0)
        resets = _parse_ts(window.get("resetsAt"))
        if used is not None and resets is not None:
            return used, resets
    return None, None


def parse_t3_log_line(line: str) -> tuple[str, Observation] | None:
    """Return ``(instance_id, observation)`` for a rate-limit event in a T3 provider log."""
    if not any(m in line for m in _T3_MARKERS):
        return None
    start = line.find("{")
    if start < 0:
        return None
    try:
        record = json.loads(line[start:])
    except ValueError:
        return None
    if not isinstance(record, dict):
        return None
    event = record.get("event")
    payload = event.get("payload") if isinstance(event, dict) else None
    if not isinstance(payload, dict):
        return None
    m = _INSTANCE_RE.search(str(record.get("providerSessionId") or ""))
    instance = m.group(1) if m else str(record.get("provider") or "")
    ts = _LINE_TS_RE.match(line)
    observed = _parse_ts(ts.group(1)) if ts else None

    weekly_used = weekly_resets = None
    if payload.get("type") == "rate_limit_event":
        info = payload.get("rate_limit_info")
        if not isinstance(info, dict):
            return None
        weekly_used, weekly_resets = _claude_weekly(info)
        windows = info.get("unifiedWindows")
        window = windows.get("five_hour") if isinstance(windows, dict) else None
        if isinstance(window, dict):
            used = _fraction(window.get("utilization"), 1.0)
            resets = _parse_ts(window.get("resetsAt"))
        elif info.get("rateLimitType") == "five_hour":
            used = 1.0 if info.get("status") == "rejected" else _fraction(info.get("utilization"), 1.0)
            resets = _parse_ts(info.get("resetsAt"))
        else:
            return None
    elif payload.get("method") == "account/rateLimits/updated":
        params = payload.get("params")
        observed = _parse_ts(payload.get("emittedAtMs")) or observed
        if observed is None or not instance:
            return None
        obs = _codex_observation(params.get("rateLimits") if isinstance(params, dict) else None,
                                 "windowDurationMins", "usedPercent", "resetsAt", observed)
        return (instance, obs) if obs else None
    else:
        return None
    if used is None or resets is None or observed is None or not instance:
        return None
    return instance, Observation(used, resets, observed, weekly_used, weekly_resets)


def parse_codex_rollout_line(line: str) -> Observation | None:
    """A ``token_count`` event in a Codex rollout file."""
    if _CODEX_MARKER not in line:
        return None
    try:
        record = json.loads(line)
    except ValueError:
        return None
    if not isinstance(record, dict) or record.get("type") != "event_msg":
        return None
    payload = record.get("payload")
    if not isinstance(payload, dict) or payload.get("type") != "token_count":
        return None
    observed = _parse_ts(record.get("timestamp"))
    if observed is None:
        return None
    return _codex_observation(payload.get("rate_limits"), "window_minutes", "used_percent", "resets_at", observed)


def parse_claude_transcript_line(line: str) -> Observation | None:
    """A request Claude Code recorded as rejected by the five-hour limit."""
    if _CLAUDE_MARKER not in line:
        return None
    try:
        record = json.loads(line)
    except ValueError:
        return None
    if not isinstance(record, dict):
        return None
    params = record.get("apiErrorParams")
    info = params.get("rate_limit_info") if isinstance(params, dict) else None
    if not isinstance(info, dict) or info.get("rateLimitType") != "five_hour" or info.get("status") != "rejected":
        return None
    resets = _parse_ts(info.get("resetsAt"))
    observed = _parse_ts(record.get("timestamp"))
    if resets is None or observed is None:
        return None
    return Observation(1.0, resets, observed)


def read_settings_instances(t3_dir: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads((t3_dir / "settings.json").read_text())
    except (OSError, ValueError):
        return {}
    instances = data.get("providerInstances") if isinstance(data, dict) else None
    return {k: v for k, v in instances.items() if isinstance(v, dict)} if isinstance(instances, dict) else {}


class LimitsReader:
    """Keeps per-file read offsets so repeated refreshes stay cheap."""

    def __init__(self, t3_dir: Path, *, codex_home: Path | None = None, claude_home: Path | None = None,
                 agy: "AgyQuotaPoller | None" = None, store: "TelemetryStore | None" = None,
                 host: str | None = None) -> None:
        self.t3_dir = Path(t3_dir)
        self.host = paths.local_host(host)
        self.agy = agy
        self.store = store
        self.codex_home = codex_home or paths.codex_home()
        self.claude_home = claude_home or paths.claude_home()
        self._offsets: dict[Path, int] = {}
        self._latest: dict[str, Observation] = {}
        # (instance, "5h" | "weekly") -> observed_at -> (used, resets_at), pruned to recent readings.
        self._held_readings: dict[tuple[str, str], dict[datetime, tuple[float, datetime]]] = {}

    # -- file scanning -------------------------------------------------
    def _recent(self, files: Iterable[Path], cutoff: float) -> list[Path]:
        out = []
        for path in files:
            try:
                if path.stat().st_mtime >= cutoff:
                    out.append(path)
            except OSError:
                continue
        return out

    def _new_lines(self, path: Path, markers: tuple[bytes, ...] | None = None) -> Iterator[str]:
        try:
            size = path.stat().st_size
            offset = self._offsets.get(path, 0)
            if size < offset:  # truncated or replaced by rotation
                offset = 0
            if size == offset:
                return
            with path.open("rb") as fh:
                if size - offset > _MAX_READ:
                    offset = size - _MAX_READ
                fh.seek(offset)
                remaining = size - offset
                last_complete = offset
                while remaining > 0:
                    raw = fh.readline(remaining)
                    if not raw or not raw.endswith(b"\n"):
                        break
                    last_complete += len(raw)
                    remaining -= len(raw)
                    if markers is None or any(m in raw for m in markers):
                        yield raw[:-1].decode("utf-8", errors="replace").rstrip("\r")
                self._offsets[path] = last_complete
        except OSError:
            return

    def _remember(self, instance: str, win: str, observed_at: datetime, used: float | None,
                  resets_at: datetime | None) -> None:
        if used is None or resets_at is None:
            return
        history = self._held_readings.setdefault((instance, win), {})
        history[observed_at] = (used, resets_at)
        newest = max(history)
        for stamp in [stamp for stamp in history if stamp < newest - HOLD]:
            del history[stamp]

    def _remember_observation(self, instance: str, obs: Observation) -> None:
        self._remember(instance, "5h", obs.observed_at, obs.used, obs.resets_at)
        self._remember(instance, "weekly", obs.observed_at, obs.weekly_used, obs.weekly_resets_at)

    def _held(self, instance: str, win: str, observed_at: datetime, used: float | None,
              resets_at: datetime | None) -> float | None:
        """The highest reading of this window from the ``HOLD`` before ``observed_at``."""
        if used is None or resets_at is None:
            return used
        history = self._held_readings.get((instance, win), {})
        peaks = (value for stamp, (value, resets) in history.items()
                 if observed_at - HOLD <= stamp <= observed_at and abs(resets - resets_at) <= SAME_RESET)
        return max(used, max(peaks, default=used))

    def _steady(self, instance: str, obs: Observation) -> Observation:
        self._remember_observation(instance, obs)
        used = self._held(instance, "5h", obs.observed_at, obs.used, obs.resets_at)
        weekly = self._held(instance, "weekly", obs.observed_at, obs.weekly_used, obs.weekly_resets_at)
        if used == obs.used and weekly == obs.weekly_used:
            return obs
        return replace(obs, used=used, weekly_used=weekly)

    def _note(self, instance: str, obs: Observation | None) -> None:
        if obs is None:
            return
        self._remember_observation(instance, obs)
        prev = self._latest.get(instance)
        if prev is None or obs.observed_at >= prev.observed_at:
            self._latest[instance] = obs.with_weekly_from(prev)
        else:
            self._latest[instance] = prev.with_weekly_from(obs)

    def _origin(self, row: Any) -> str | None:
        """None for a reading taken on this machine, else the host it was synced from."""
        host = row["host"] if "host" in row.keys() else None
        return None if host is None or host == self.host else host

    def _codex_rollouts(self, now: datetime) -> list[Path]:
        # Rollouts sit in sessions/YYYY/MM/DD by local start date. A session that started
        # a day or two ago can still be appending, so look back a few days.
        local = now.astimezone()
        files: list[Path] = []
        for back in range(3):
            day = local - timedelta(days=back)
            files.extend((self.codex_home / "sessions" / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}").glob("rollout-*.jsonl"))
        return files

    def _refresh_from_store(self, now: datetime) -> None:
        if self.store is None:
            return
        since = utc_since(now - timedelta(days=7))
        try:
            rows = self.store.latest_quota_readings(since)
        except Exception:
            return
        # Per (instance, pool, win), this machine's latest reading and each other host's.
        candidates: dict[tuple[str, str, str], dict[str | None, tuple[datetime, float, datetime]]] = {}
        for row in rows:
            obs_at = _parse_ts(row["observed_at"])
            resets_at = _parse_ts(row["resets_at"])
            if obs_at is None or resets_at is None or resets_at <= obs_at:
                continue
            origin = self._origin(row)
            key = (row["instance_id"], row["pool"], row["win"])
            held = candidates.setdefault(key, {}).get(origin)
            if held is None or obs_at > held[0]:
                candidates[key][origin] = (obs_at, float(row["used"]), resets_at)
        # Another host's account may differ from this one's under the same instance id, so
        # its readings stand in only while this machine has no current reading of its own.
        by_instance: dict[str, dict[str, dict[str, tuple[datetime, float, datetime]]]] = {}
        origins: dict[tuple[str, str, str], str | None] = {}
        for (instance, pool, win), by_origin in candidates.items():
            local = by_origin.get(None)
            if local is not None and local[2] > now:
                origin = None
            else:
                origin = max(by_origin, key=lambda o: by_origin[o][0])
            origins[instance, pool, win] = origin
            by_instance.setdefault(instance, {}).setdefault(pool, {})[win] = by_origin[origin]
        chosen: dict[str, dict[str, str | None]] = {}
        for instance, pools in by_instance.items():
            provider = provider_key(instance, instance)
            preferred = ("gemini", "all") if provider == "antigravity" else ("all",)
            pool_order = [p for p in preferred if p in pools] + [p for p in sorted(pools) if p not in preferred]
            win_5h = None
            win_weekly = None
            pool_of_5h = pool_of_weekly = None
            for pool in pool_order:
                if win_5h is None and "5h" in pools[pool]:
                    win_5h = pools[pool]["5h"]
                    pool_of_5h = pool
                if win_weekly is None and "weekly" in pools[pool]:
                    win_weekly = pools[pool]["weekly"]
                    pool_of_weekly = pool
                if win_5h is not None and win_weekly is not None:
                    break
            if win_5h is not None:
                obs_at, used, resets_at = win_5h
                w_used = win_weekly[1] if win_weekly is not None else None
                w_resets = win_weekly[2] if win_weekly is not None else None
                self._note(instance, Observation(used, resets_at, obs_at, weekly_used=w_used, weekly_resets_at=w_resets))
                chosen[instance] = {"5h": pool_of_5h, "weekly": pool_of_weekly}
        # Earlier readings inside the hold window, so a reader that just started (or one
        # following another host's poller through the store) holds the same peak.
        try:
            recent = self.store.quota_readings(utc_since(now - HOLD))
        except Exception:
            return
        for row in recent:
            pools = chosen.get(row["instance_id"])
            if pools is None or pools.get(row["win"]) != row["pool"]:
                continue
            if origins.get((row["instance_id"], row["pool"], row["win"])) != self._origin(row):
                continue
            obs_at = _parse_ts(row["observed_at"])
            resets_at = _parse_ts(row["resets_at"])
            if obs_at is not None and resets_at is not None and resets_at > obs_at:
                self._remember(row["instance_id"], row["win"], obs_at, float(row["used"]), resets_at)

    def refresh(self, now: datetime | None = None) -> None:
        now = now or datetime.now(timezone.utc)
        cutoff = (now - WINDOW).timestamp()
        for path in self._recent((self.t3_dir / "logs" / "provider").glob("events.*"), cutoff):
            for line in self._new_lines(path, _T3_MARKERS_B):
                found = parse_t3_log_line(line)
                if found:
                    self._note(*found)
        for path in self._recent(self._codex_rollouts(now), cutoff):
            for line in self._new_lines(path, _CODEX_MARKERS_B):
                self._note("codex", parse_codex_rollout_line(line))
        for path in self._recent((self.claude_home / "projects").glob("*/*.jsonl"), cutoff):
            for line in self._new_lines(path, _CLAUDE_MARKERS_B):
                self._note("claudeAgent", parse_claude_transcript_line(line))
        self._refresh_from_store(now)

    # -- rows ----------------------------------------------------------
    def rows(self) -> list[LimitRow]:
        settings = read_settings_instances(self.t3_dir)
        order: dict[str, str] = {}  # instance -> provider key
        for instance, provider in _DEFAULT_INSTANCES:
            installed = (self.claude_home if provider == "claude" else self.codex_home).exists()
            live = self.agy.result(instance) if self.agy else None
            if installed or instance in self._latest or (live is not None and live.observation is not None):
                order[instance] = provider
        for instance, cfg in settings.items():
            provider = provider_key(str(cfg.get("driver") or ""), instance)
            if provider is None or (cfg.get("enabled") is False and instance not in self._latest):
                continue
            order.setdefault(instance, provider)
        for instance in self._latest:
            provider = provider_key(instance, instance)
            if provider is not None:
                order.setdefault(instance, provider)

        family_count: dict[str, int] = {}
        for provider in order.values():
            family_count[provider] = family_count.get(provider, 0) + 1

        rows = []
        for instance, provider in order.items():
            name = settings.get(instance, {}).get("displayName")
            label = str(name) if name else FAMILY_LABELS[provider]
            if not name and family_count[provider] > 1 and instance not in dict(_DEFAULT_INSTANCES):
                label = f"{label} ({instance})"
            if provider == "antigravity":
                obs = self._latest.get(instance)
                result = self.agy.result(instance) if self.agy else None
                if result is not None and result.observation is not None:
                    if obs is None or result.observation.observed_at >= obs.observed_at:
                        obs = result.observation.with_weekly_from(obs)
                    else:
                        obs = obs.with_weekly_from(result.observation)
                if obs is not None:
                    obs = self._steady(instance, obs)
                    rows.append(LimitRow(instance, provider, label, obs.used, obs.resets_at, obs.observed_at,
                                         weekly_used=obs.weekly_used, weekly_resets_at=obs.weekly_resets_at))
                elif self.agy is None:
                    rows.append(LimitRow(instance, provider, label, note=OFFLINE_NOTE))
                elif result is None:
                    rows.append(LimitRow(instance, provider, label, note=FETCHING_NOTE))
                else:
                    rows.append(LimitRow(instance, provider, label, note=result.error))
                continue
            obs = self._latest.get(instance)
            live = self.agy.result(instance) if self.agy else None
            if live is not None and live.observation is not None:
                if obs is None or live.observation.observed_at >= obs.observed_at:
                    obs = live.observation.with_weekly_from(obs)
                else:
                    obs = obs.with_weekly_from(live.observation)
            if obs is not None:
                obs = self._steady(instance, obs)
            rows.append(LimitRow(instance, provider, label,
                                 obs.used if obs else None,
                                 obs.resets_at if obs else None,
                                 obs.observed_at if obs else None,
                                 weekly_used=obs.weekly_used if obs else None,
                                 weekly_resets_at=obs.weekly_resets_at if obs else None))
        rank = {"claude": 0, "codex": 1, "antigravity": 2}
        return sorted(rows, key=lambda r: rank.get(r.provider, 9))  # stable within a family

    def read(self, now: datetime | None = None) -> list[LimitRow]:
        self.refresh(now)
        return self.rows()
