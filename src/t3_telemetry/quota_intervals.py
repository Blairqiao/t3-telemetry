"""Attribute stored telemetry to subscription quota accounts and pools."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
from math import isclose
from pathlib import Path
import re
from sqlite3 import Row

from t3_telemetry.limits import read_settings_instances
from t3_telemetry.prices import KINDS, get_active_catalog, step_cost
from t3_telemetry.quota_log import POOL_ALL, QuotaReading
from t3_telemetry.store import TelemetryStore

EFFORT_SUFFIX = re.compile(r"-(minimal|low|medium|high|xhigh|tiered)$")
PoolKey = tuple[str, str, str]
# Sources report the same window reset a few seconds or milliseconds apart.
RESET_TOLERANCE = timedelta(seconds=120)


def base_model(model: str | None) -> str | None:
    name = (model or "").strip().lower()
    if not name or name.startswith("<"):
        return None
    return EFFORT_SUFFIX.sub("", name) or None


def pool_for(provider: str, model: str | None) -> str:
    if provider != "antigravity":
        return POOL_ALL
    name = base_model(model) or ""
    # Argon shares the Gemini models quota (its separate weekly cap was retired 2026-11-23).
    if name.startswith(("claude-", "gpt-")):
        return "3p"
    return "gemini"


def argon_split_until(readings: list[Row]) -> dict[str, datetime]:
    """Each account's last reading of the retired Argon weekly cap."""
    until: dict[str, datetime] = {}
    for row in readings:
        if row["pool"] == "argon":
            observed = _parse_utc(row["observed_at"])
            until[row["instance_id"]] = max(observed, until.get(row["instance_id"], observed))
    return until


def session_accounts(
    store: TelemetryStore, t3_dir: Path, *, agy_homes: dict[str, Path],
    home: Path, cli_dir: Path,
) -> dict[str, str]:
    agy_ids = [key for key, config in read_settings_instances(t3_dir).items()
               if config.get("driver") == "antigravity"]
    agy_hashes = {hashlib.sha256(key.encode()).hexdigest(): key for key in agy_ids}
    resolved_home = home.resolve()
    cli_account = next((key for key, path in agy_homes.items()
                        if path.expanduser().resolve() == resolved_home), None)
    if cli_account is None and len(agy_ids) == 1:
        cli_account = agy_ids[0]
    cli_dir = cli_dir.resolve()

    sessions = store.sessions_by_key()
    files = store.session_files()
    bindings = store.bindings()
    threads = store.t3_threads()
    defaults = {"claude": "claudeAgent", "codex": "codex"}
    def thread_instance(session_key: str, provider: str) -> str | None:
        thread = threads.get(bindings.get(session_key))
        instance = thread["provider_instance_id"] if thread is not None else None
        if instance and (
            (provider == "antigravity" and instance.startswith("antigravity"))
            or (provider == "codex" and instance.startswith("codex"))
        ):
            return instance
        return None

    direct = {}
    for key, source in files.items():
        session = sessions.get(key)
        if session is None:
            continue
        account = defaults.get(session.provider)
        if session.provider == "antigravity":
            path = Path(source)
            account = next((agy_hashes[part] for part in path.parts if part in agy_hashes), None)
            if account is None and path.resolve().is_relative_to(cli_dir):
                account = cli_account
        elif session.provider == "codex":
            account = thread_instance(key, "codex") or account
        if account is not None:
            direct[key] = account

    for key, session in sessions.items():
        if key in files:
            continue
        instance = thread_instance(key, session.provider)
        if instance is not None:
            direct[key] = instance

    accounts = direct.copy()
    for key, session in sessions.items():
        if key in files or key in direct:
            continue
        parent = session.parent_session_key
        for _ in range(5):
            if parent in direct:
                accounts[key] = direct[parent]
                break
            if parent not in sessions:
                break
            parent = sessions[parent].parent_session_key
        if key not in accounts and session.provider in defaults:
            accounts[key] = defaults[session.provider]
    return accounts


@dataclass(frozen=True, slots=True)
class Interval:
    instance_id: str
    pool: str
    win: str
    start: datetime
    end: datetime
    delta: float
    tokens: dict[tuple[str, str], int]
    cost: dict[str, float]
    unpriced: frozenset[str]
    precise: bool


def _parse_utc(text: str) -> datetime:
    stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp.astimezone(timezone.utc)


def group_readings(readings: list[Row]) -> dict[PoolKey, list[QuotaReading]]:
    groups = defaultdict(list)
    for row in readings:
        key = row["instance_id"], row["pool"], row["win"]
        groups[key].append(QuotaReading(*key, row["used"], _parse_utc(row["resets_at"]),
                                        _parse_utc(row["observed_at"]), row["source"]))
    return groups


def unique_observations(readings: list[QuotaReading]) -> list[QuotaReading]:
    by_time = {}
    for reading in readings:
        prior = by_time.get(reading.observed_at)
        if prior is None or reading.used > prior.used:
            by_time[reading.observed_at] = reading
    return sorted(by_time.values(), key=lambda reading: reading.observed_at)


@dataclass(frozen=True, slots=True)
class _Usage:
    ts: datetime
    model: str
    counts: tuple[int, int, int, int]
    cost: float
    unpriced: bool


PoolUsage = dict[tuple[str, str], tuple[list[datetime], list[_Usage]]]


_EMPTY_TOKENS: dict[tuple[str, str], int] = {}
_EMPTY_COSTS: dict[str, float] = {}
_EMPTY_UNPRICED: frozenset[str] = frozenset()


def pool_usage_from_iter(
    step_tuples,
    accounts: dict[str, str],
    *,
    extra_pools: dict[str, tuple[str, ...]] | None = None,
    argon_split_until: dict[str, datetime] | None = None,
) -> tuple[PoolUsage, int, bool]:
    """Stream minimal step tuples into PoolUsage, returning (usage, unmapped_steps, has_steps)."""
    extras_by_model = defaultdict(set)
    for pool, models in (extra_pools or {}).items():
        for model in models:
            extras_by_model[model].add(pool)

    catalog = get_active_catalog()
    usage = defaultdict(list)
    unmapped = 0
    has_steps = False
    for (raw_ts, raw_provider, session_key, _eid, raw_model,
         inp, cache_read, cache_write, out, _thinking, raw_speed, raw_cw1h) in step_tuples:
        has_steps = True
        account = accounts.get(session_key)
        if account is None:
            unmapped += 1
            continue
        model = base_model(raw_model)
        if model is None:
            continue
        ts = _parse_utc(raw_ts)
        speed = raw_speed or "standard"
        cache_write_1h = raw_cw1h or 0
        cost = catalog.step_cost(
            model,
            inp,
            cache_read,
            cache_write,
            out,
            speed=speed,
            cache_write_1h=cache_write_1h,
        )
        counts = (cache_read, cache_write, inp, out)
        pool = pool_for(raw_provider, model)
        split_until = (argon_split_until or {}).get(account)
        if pool == "gemini" and "argon" in model and split_until is not None and ts <= split_until:
            pool = "argon"
        extra = extras_by_model.get(model)
        if not extra:
            usage[account, pool].append(_Usage(ts, model, counts, cost.total, cost.unpriced_tokens > 0))
        else:
            rec = _Usage(ts, model, counts, cost.total, cost.unpriced_tokens > 0)
            usage[account, pool].append(rec)
            for ep in extra:
                if ep != pool:
                    usage[account, ep].append(rec)

    prepared: PoolUsage = {}
    for key, records in usage.items():
        records.sort(key=lambda record: record.ts)
        prepared[key] = ([record.ts for record in records], records)
    return prepared, unmapped, has_steps


def pool_usage(
    steps: list[Row], accounts: dict[str, str], *,
    extra_pools: dict[str, tuple[str, ...]] | None = None,
    argon_split_until: dict[str, datetime] | None = None,
) -> PoolUsage:
    """Each (account, pool)'s priced steps, oldest first, with their timestamps for bisecting.

    ``argon_split_until`` maps an account to its last separate Argon reading;
    Argon steps before it drew on the retired Argon cap, not the Gemini pool.
    """
    extras_by_model = defaultdict(set)
    for pool, models in (extra_pools or {}).items():
        for model in models:
            extras_by_model[model].add(pool)

    catalog = get_active_catalog()
    usage = defaultdict(list)
    for step in steps:
        account = accounts.get(step["session_key"])
        model = base_model(step["model"])
        if account is None or model is None:
            continue
        ts = _parse_utc(step["ts"])
        cache_read = step["cache_read_tokens"]
        cache_write = step["cache_creation_tokens"]
        keys = step.keys()
        speed = (step["speed"] if "speed" in keys else None) or "standard"
        cache_write_1h = (step["cache_write_1h"] if "cache_write_1h" in keys else 0) or 0
        cost = catalog.step_cost(
            model,
            step["input_tokens"],
            cache_read,
            cache_write,
            step["output_tokens"],
            speed=speed,
            cache_write_1h=cache_write_1h,
        )
        counts = (cache_read, cache_write, step["input_tokens"], step["output_tokens"])
        pool = pool_for(step["provider"], model)
        split_until = (argon_split_until or {}).get(account)
        if pool == "gemini" and "argon" in model and split_until is not None and ts <= split_until:
            pool = "argon"
        pools = {pool} | extras_by_model[model]
        for pool in pools:
            usage[account, pool].append(_Usage(ts, model, counts, cost.total, cost.unpriced_tokens > 0))

    prepared: PoolUsage = {}
    for key, records in usage.items():
        records.sort(key=lambda record: record.ts)
        prepared[key] = ([record.ts for record in records], records)
    return prepared


def build_intervals(
    readings: list[Row], steps: list[Row], accounts: dict[str, str], *,
    lag: timedelta = timedelta(0), min_delta: float = 0.02,
    extra_pools: dict[str, tuple[str, ...]] | None = None,
    argon_split_until: dict[str, datetime] | None = None,
    usage: PoolUsage | None = None,
    groups: dict[PoolKey, list[QuotaReading]] | None = None,
    min_end_by_win: dict[str, datetime] | None = None,
) -> list[Interval]:
    """Quota deltas between consecutive readings, with the steps that ran in between.

    Pass ``usage`` from ``pool_usage`` to reuse priced steps across calls (``steps``,
    ``extra_pools`` and ``argon_split_until`` are then ignored), and ``groups`` from
    ``group_readings`` to skip re-parsing ``readings``.
    """
    if groups is None:
        groups = group_readings(readings)
    if usage is None:
        usage = pool_usage(steps, accounts, extra_pools=extra_pools, argon_split_until=argon_split_until)

    intervals = []
    for (account, pool, win), group in groups.items():
        if not group:
            continue
        precise = all(row.source == "agy_poll" for row in group)
        times, records = usage.get((account, pool), ((), ()))
        observations = unique_observations(group)
        min_end = min_end_by_win.get(win) if min_end_by_win is not None else None
        start = observations[0]
        for idx in range(1, len(observations)):
            end = observations[idx]
            if abs(end.resets_at - start.resets_at) > RESET_TOLERANCE:
                start = end
                continue
            delta = end.used - start.used
            if delta < -1e-9:
                continue
            if precise and delta > 1e-9 and idx + 1 < len(observations):
                nxt = observations[idx + 1]
                nxt2 = observations[idx + 2] if idx + 2 < len(observations) else None
                if (abs(nxt.resets_at - end.resets_at) <= RESET_TOLERANCE
                        and nxt.used < end.used - 1e-9
                        and (nxt2 is None
                             or abs(nxt2.resets_at - end.resets_at) > RESET_TOLERANCE
                             or nxt2.used <= end.used + 1e-9)):
                    continue
            if not precise and delta < min_delta and not isclose(delta, min_delta):
                continue
            if min_end is not None and end.observed_at < min_end:
                start = end
                continue
            first = bisect_right(times, start.observed_at - lag)
            last = bisect_right(times, end.observed_at - lag)
            if first == last:
                intervals.append(Interval(account, pool, win, start.observed_at, end.observed_at,
                                          max(0.0, delta), _EMPTY_TOKENS, _EMPTY_COSTS, _EMPTY_UNPRICED, precise))
            else:
                tokens = defaultdict(int)
                costs = defaultdict(float)
                unpriced = set()
                for record in records[first:last]:
                    for kind, count in zip(KINDS, record.counts):
                        if count:
                            tokens[record.model, kind] += count
                    if record.unpriced:
                        unpriced.add(record.model)
                    elif record.cost:
                        costs[record.model] += record.cost
                intervals.append(Interval(account, pool, win, start.observed_at, end.observed_at,
                                          max(0.0, delta), dict(tokens), dict(costs),
                                          frozenset(unpriced) if unpriced else _EMPTY_UNPRICED, precise))
            start = end
    return intervals
